"""Live HTML5 overlay keyed over the card's input on the GPU, played back to the card.

The capture goes to the GPU once and stays there: `packed_to_cuda` unpacks the card's UYVY,
the mixer's downstream keyer (`mixer_keyer`) draws the overlay over it by the page's own alpha,
and `cuda_to_v210` packs the result for the card. The overlay is a mixer browser source
(live_overlay_source.py): dma-browser paints the page offscreen and its frames arrive as DMA-BUFs
that are imported into CUDA without a copy. No frame is converted or composited on the CPU.

The keyer is clocked by the capture: each captured frame is drawn at once with the newest overlay
paint at or before it. Both are stamped on CLOCK_MONOTONIC (`realtime` for the capture, the browser
for its paints), so they line up. The capture is 8-bit 4:2:2 (`uyvy422`) on an `nv12` canvas.

Needs a CUDA build with HAVE_NVCC=1 HAVE_DRM=1 HAVE_GL=1 and a running dma-browser.

    PYTHONPATH=. python3 demos/decklink-overlay/live_demo.py \\
        --device "DeckLink SDI 4K" --output-device "DeckLink SDI 4K" --seconds 20

    # without a card: a test pattern in, the composite to /tmp/live_overlay.mov
    PYTHONPATH=. python3 demos/decklink-overlay/live_demo.py --test-source \\
        --record /tmp/live_overlay.mov --seconds 5
"""

import argparse
import time
from fractions import Fraction

import live_overlay_source as overlay
from pyplumber import AVPlumber
from pyplumber import node as n
from pyplumber.mixer.backends.cuda import CudaMixerBackend
from pyplumber.mixer.color import Color
from pyplumber.mixer.dmabuf_inputs import dmabuf_cuda_input_nodes

GROUP, OVERLAY_GROUP = "live", "overlay"
SDR = Color.parse("sdr")


class CudaPipeline:
    """Upload, overlay source, keyer and SDI packing on one CUDA device."""
    hwaccel = "cuda"

    def __init__(self, engine):
        self.engine = engine
        self.backend = CudaMixerBackend()
        engine.executeCommandsFromString(f'hwaccel.init {{"name": "{self.hwaccel}", "type": "cuda"}}')

    def upload(self, src, dst):
        self.engine.addNode(n.PackedToCuda({"group": GROUP, "name": "upload", "src": src, "dst": dst,
                                            "hwaccel": self.hwaccel, "storage": "nv12",
                                            "frame_color": SDR.tags}))

    def overlay(self, socket, fps):
        nodes, edge = dmabuf_cuda_input_nodes(n, prefix="overlay", socket=socket, fps=fps,
                                              drm_hwaccel=None, cuda_hwaccel=self.hwaccel,
                                              source_group=OVERLAY_GROUP,
                                              processing_group=OVERLAY_GROUP,
                                              hold=True, preserve_alpha=True)
        for node in nodes:
            self.engine.addNode(node)
        # Chromium's alpha is premultiplied; the keyer must not multiply it again. The frames may
        # be texture-backed imports, which only the compositor reads, so they are tagged, not filtered.
        self.engine.addNode(n.OneToMany({"group": OVERLAY_GROUP, "name": "overlay_tags", "src": edge,
                                         "dst": ["overlay_tagged"], "drop": True,
                                         "frame_color": {**SDR.tags, "alpha_mode": "premultiplied"}}))
        return "overlay_tagged"

    def keyer(self, params):
        self.engine.addNode(self.backend.compositor({"hwaccel": self.hwaccel, "sw_format": "nv12",
                                                     **params}, keyer=True))

    def pack(self, src, dst, *, width, height, fps):
        self.engine.addNode(n.CudaToV210({"group": GROUP, "src": src, "dst": dst, "width": width,
                                          "height": height, "fps": fps,
                                          "timebase": str(1 / Fraction(fps))}))


PIPELINES = {"cuda": CudaPipeline}


def add_capture(engine, args):
    """The card (or a test pattern) as uyvy422 frames and s16 stereo audio, unpaced."""
    if args.test_source:
        engine.addNode(n.Input({"group": GROUP, "name": "capture", "dst": "captured", "format": "lavfi",
                                "url": f"testsrc2=size={args.size}:rate={args.rate},format=uyvy422[out0];"
                                       "sine=frequency=440:sample_rate=48000,pan=stereo|c0=c0|c1=c0,"
                                       "aformat=sample_fmts=s16[out1]"}))
    else:
        engine.addNode(n.DeckLinkInput({"group": GROUP, "name": "capture", "device": args.device,
                                        "dst": "captured", "raw_format": "uyvy422"}))
    engine.addNode(n.Demux({"group": GROUP, "src": "captured",
                            "routing": {"v:0": "video_packets", "a:0": "audio_packets"}}))
    engine.addNode(n.DecVideo({"group": GROUP, "name": "decode_video", "src": "video_packets",
                               "dst": "video_frames"}))
    engine.addNode(n.DecAudio({"group": GROUP, "name": "decode_audio", "src": "audio_packets",
                               "dst": "audio_frames"}))
    # Stamp both on CLOCK_MONOTONIC, the clock the browser stamps its paints with, as one team so
    # the audio keeps its place against the picture. 1/120000 counts a frame at 60 or 60000/1001
    # and an audio block of 800 or 1024 samples exactly; with it the tolerances are given in seconds.
    for kind, master in (("video", True), ("audio", False)):
        engine.addNode(n.Realtime({"group": GROUP, "name": f"clock_{kind}", "src": f"{kind}_frames",
                                   "dst": f"{kind}_clocked", "set_pts": True, "team": "@capture",
                                   "master": master, "time_base": "1/120000",
                                   "negative_time_tolerance": 0.25, "discontinuity_threshold": 1.0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--device", help="card to capture from")
    source.add_argument("--test-source", action="store_true",
                        help="a lavfi test pattern and tone instead of a card")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output-device", help="card to play out to")
    target.add_argument("--record", help="write the composite to this .mov instead")
    parser.add_argument("--backend", choices=sorted(PIPELINES), default="cuda")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--rate", default="60/1", help="output rate, an exact SMPTE mode rate")
    parser.add_argument("--size", default="1920x1080", help="canvas and output size")
    parser.add_argument("--service", default=overlay.SERVICE, help="dma-browser REST API")
    parser.add_argument("--socket-dir", default=overlay.SOCKET_DIR)
    parser.add_argument("--page", default=str(overlay.PAGE), help="overlay page file or URL")
    args = parser.parse_args()
    width, height = (int(v) for v in args.size.split("x"))

    socket = overlay.open_overlay(url=overlay.page_url(args.page, float(Fraction(args.rate))),
                                  width=width, height=height, fps=args.rate, service=args.service,
                                  socket_dir=args.socket_dir)
    engine = None
    errors = []
    try:
        engine = AVPlumber()
        engine.on_exception = lambda *error: errors.append(error)
        # GPU frames hold device memory: keep the queues short, as the mixer does.
        engine.edges.planCapacity("*", 4)
        pipeline = PIPELINES[args.backend](engine)
        add_capture(engine, args)
        pipeline.upload("video_clocked", "program")
        key = pipeline.overlay(socket, args.rate)
        full = {"dst_x": 0, "dst_y": 0, "dst_w": width, "dst_h": height}
        pipeline.keyer({"group": GROUP, "name": "keyer", "src": ["program", key], "dst": "keyed",
                        "width": width, "height": height, "fps": args.rate, "clock_input": 0,
                        "layers": [{"input": 0, **full}, {"input": 1, **full, "z": 1, "blend": True}],
                        "active_inputs": 0b11})
        # The card's mode is matched against a 1/fps time base and an exact rate.
        engine.addNode(n.ForceFPS({"group": GROUP, "src": "keyed", "dst": "keyed_fps", "fps": args.rate}))
        pipeline.pack("keyed_fps", "video_out", width=width, height=height, fps=args.rate)
        engine.addNode(n.EncAudio({"group": GROUP, "src": "audio_clocked", "dst": "audio_out",
                                   "codec": "pcm_s16le"}))
        engine.addNode(n.Mux({"group": GROUP, "src": ["video_out", "audio_out"], "dst": "muxed"}))
        if args.record:
            engine.addNode(n.Output({"group": GROUP, "format": "mov", "url": args.record, "src": "muxed"}))
        else:
            engine.addNode(n.DeckLinkOutput({"group": GROUP, "device": args.output_device, "src": "muxed"}))
        engine.group(OVERLAY_GROUP).startNodes()
        engine.group(GROUP).startNodes()
        started = time.monotonic()
        while time.monotonic() - started < args.seconds:
            assert not errors, errors
            time.sleep(0.1)
        assert not errors, errors
        print(f"PASS live overlay ({args.backend}): {args.seconds:.0f}s, HTML5 keyed over "
              f"{'a test pattern' if args.test_source else args.device} at {args.rate}, "
              f"{'recorded to ' + args.record if args.record else 'played out to ' + args.output_device}",
              flush=True)
    finally:
        if engine is not None:
            engine.shutdown()
        overlay.close_overlay(service=args.service)


if __name__ == "__main__":
    main()
