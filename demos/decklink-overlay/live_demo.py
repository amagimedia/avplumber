"""Live, mixer-style HTML5 overlay over the card's input, rendered offscreen.

live_overlay_source.py runs headless Chromium and writes the animated lower third as raw RGBA into a
FIFO; the graph takes it as a `rawvideo` source and composites it over the card's live input, then
plays the result back to the card (or writes it to a file with --record). Nothing is pre-rendered and
no screen is captured: the browser renders offscreen, and the frames travel over a POSIX pipe.

    PYTHONPATH=. python3 demos/decklink-overlay/live_demo.py \
        --device "UltraStudio 4K Mini" --output-device "UltraStudio 4K Mini" --seconds 20

    # check the composite without a card, then look at /tmp/live_overlay.mov
    PYTHONPATH=. python3 demos/decklink-overlay/live_demo.py --device "UltraStudio 4K Mini" \
        --record /tmp/live_overlay.mov --seconds 5
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from pyplumber import AVPlumber
from pyplumber import node as n

HERE = Path(__file__).parent
FIFO_DEFAULT = "/tmp/avplumber-overlay.raw"


def prepare_fifo(path):
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    os.mkfifo(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True, help="card to capture from")
    parser.add_argument("--output-device", help="card to play out to (omit with --record)")
    parser.add_argument("--record", help="write the composited result here instead of playing out")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--rate", default="60/1", help="playout rate, an exact mode rate")
    parser.add_argument("--overlay-fps", type=int, default=30)
    parser.add_argument("--fifo", default=FIFO_DEFAULT)
    parser.add_argument("--no-source", action="store_true",
                        help="attach to a FIFO another live_overlay_source.py is writing")
    args = parser.parse_args()
    if not args.output_device and not args.record:
        parser.error("give --output-device or --record")

    source = None
    engine = None
    errors = []
    try:
        if not args.no_source:
            prepare_fifo(args.fifo)
            source = subprocess.Popen([
                sys.executable, str(HERE / "live_overlay_source.py"),
                "--fifo", args.fifo, "--seconds", "0", "--fps", str(args.overlay_fps),
            ])
        engine = AVPlumber()
        engine.on_exception = lambda *error: errors.append(error)
        engine.edges.planCapacity("*", 256)
        group = {"group": "live"}
        engine.addNode(n.DeckLinkInput({**group, "name": "sdi_in", "device": args.device,
                                        "dst": "captured", "raw_format": "yuv422p10"}))
        engine.addNode(n.Demux({**group, "src": "captured",
                                "routing": {"v:0": "video_packets", "a:0": "audio_packets"}}))
        engine.addNode(n.DecVideo({**group, "name": "decode_video", "src": "video_packets",
                                   "dst": "video_frames"}))
        engine.addNode(n.DecAudio({**group, "name": "decode_audio", "src": "audio_packets",
                                   "dst": "audio_frames"}))
        engine.addNode(n.ForceFPS({**group, "src": "video_frames", "dst": "video_fps",
                                   "fps": args.rate}))
        engine.addNode(n.RescaleVideo({**group, "src": "video_fps", "dst": "video_1080",
                                       "dst_width": 1920, "dst_height": 1080,
                                       "dst_pixel_format": "yuv422p10le"}))
        # The offscreen overlay, straight from the FIFO: rgba frames at --overlay-fps.
        engine.addNode(n.Input({**group, "name": "overlay_in", "dst": "overlay_packets",
                                "format": "rawvideo", "url": args.fifo,
                                "options": {"pixel_format": "rgba",
                                            "video_size": "1920x1080",
                                            "framerate": str(args.overlay_fps)}}))
        engine.addNode(n.Demux({**group, "src": "overlay_packets",
                                "routing": {"v:0": "overlay_stream"}}))
        engine.addNode(n.DecVideo({**group, "name": "decode_overlay", "src": "overlay_stream",
                                   "dst": "overlay_frames"}))
        # The node wires source i to the i-th input pad a filter graph exposes, in the order they
        # appear, so the overlay's branch comes first here and the live video is the overlay's main.
        engine.addNode(n.FilterVideo({**group, "name": "composite",
                                      "src": ["overlay_frames", "video_1080"],
                                      "dst": "video_composite",
                                      "graph": "[0:v]format=rgba,colorkey=0x00FF00:0.20:0.05[ov];"
                                               "[1:v][ov]overlay=0:0:eof_action=repeat,"
                                               "format=yuv422p10le"}))
        engine.addNode(n.EncVideo({**group, "src": "video_composite", "dst": "video_out",
                                   "codec": "v210"}))
        engine.addNode(n.EncAudio({**group, "src": "audio_frames", "dst": "audio_out",
                                   "codec": "pcm_s16le"}))
        engine.addNode(n.Mux({**group, "src": ["video_out", "audio_out"], "dst": "muxed"}))
        if args.record:
            engine.addNode(n.Output({**group, "format": "mov", "url": args.record, "src": "muxed"}))
        else:
            engine.addNode(n.DeckLinkOutput({**group, "device": args.output_device,
                                             "src": "muxed"}))
        engine.group("live").startNodes()
        started = time.monotonic()
        while time.monotonic() - started < args.seconds:
            assert not errors, errors
            time.sleep(0.1)
        assert not errors, errors
        print(f"PASS live overlay: {args.seconds:.0f}s, offscreen HTML5 over {args.rate}, "
              f"{'recorded to ' + args.record if args.record else 'played out to ' + args.output_device}",
              flush=True)
    finally:
        if engine is not None:
            engine.shutdown()
        if source is not None:
            source.terminate()
            try:
                source.wait(timeout=5)
            except subprocess.TimeoutExpired:
                source.kill()


if __name__ == "__main__":
    main()
