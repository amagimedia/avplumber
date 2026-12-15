"""Remote GPU smoke: a source group restarts while a compositor holds the source's pictures.

Two decoded sources pass the mixer's colour filter (tonemap_cuda in auto mode, which forwards
frames already in the canvas's colour unchanged) into one clocked compositor. One source's group
(decoder and colour filter) is restarted a few times, then its input is released. The decoder's
frames context must stay alive until the compositor lets go of the last picture of its pool: the
filter puts its own frames context on forwarded frames and once dropped the decoder's doing so,
which was then freed under them, and dropping the last picture crashed in cuda_buffer_free() on
the frame_retirement thread (deps/ffmpeg/9/0031).

Run on an NVIDIA host: python3 tests/cuda/smoke_source_restart_frames.py [--clip <h264 or hevc file>]
Without --clip a short H.264 clip is encoded with the ffmpeg on PATH (h264_nvenc).
The graph runs in a child process whose allocator overwrites freed memory, so that a read of a
freed frames context fails every time instead of when the memory happens to be reused.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

RESTARTS, FPS = 3, 25
# pyplumber.mixer.backends.cuda: every source, whatever its colour, onto an SDR canvas
GRAPH = "tonemap_cuda=transfer_in=auto:transfer_out=sdr:format=nv12:tonemap=clip:sdr_white=203:hdr_peak=1000:desat=0"
POISON = "glibc.malloc.perturb=165:glibc.malloc.tcache_count=0"


def child(clip):
    from _harness import finish, make_avp, wait_for
    from pyplumber import node as api
    from pyplumber.composition import compositor as make_compositor

    avp, errors = make_avp("restart_gpu", capacity=3)
    nodes = []

    def source(i):
        group = f"input_{i}"
        return [
            api.InputRec({"name": group, "group": group, "url": clip, "loop": True, "loop_continuous_ts": True,
                          "routing": {"?v:0": f"packets_{i}"}}),
            api.DecVideo({"name": f"decode_{i}", "group": group, "src": f"packets_{i}", "dst": f"decoded_{i}",
                          "hwaccel": "restart_gpu", "pixel_format": "?cuda", "options": {"threads": 1}}),
            api.Realtime({"name": f"realtime_{i}", "group": group, "src": f"decoded_{i}", "dst": f"paced_{i}",
                          "set_pts": True, "time_base": "1/120000", "negative_time_tolerance": 0.25,
                          "discontinuity_threshold": 1.0}),
            api.FilterVideo({"name": f"color_{i}", "group": group, "src": f"paced_{i}", "dst": f"color_{i}",
                             "hwaccel": "restart_gpu", "threads": 1, "defer_preliminary_init": True, "graph": GRAPH}),
        ]

    def ticks():
        try:
            return avp.node("compose").getObject("status")["playout"]["frames"]
        except RuntimeError:   # the group is still creating its nodes
            return 0

    def wait_ticks(more, label):
        target = ticks() + more   # the count is published every 60 ticks
        wait_for(lambda: ticks() >= target, label, errors=errors, timeout=40)

    try:
        # Source 1 keeps running, as a show's other sources do: the playout never finishes.
        nodes += [
            make_compositor({
                "name": "compose", "group": "mix", "src": ["color_0", "color_1"], "dst": "composed",
                "hwaccel": "restart_gpu", "width": 640, "height": 360, "sw_format": "nv12", "color": "sdr",
                "fps": f"{FPS}/1", "latency_ms": 80.0, "active_inputs": 3,
                "layers": [{"input": i, "dst_x": 320 * i, "dst_y": 0, "dst_w": 320, "dst_h": 180} for i in (0, 1)],
            }, timing="clock", api=api),
            api.NullSink({"name": "sink", "group": "mix", "src": "composed"}),
            *source(0), *source(1),
        ]
        for node in nodes:
            avp.addNode(node)
        for group in ("mix", "input_0", "input_1"):
            avp.group(group).startNodes()
        wait_ticks(120, "the first composed ticks")
        for n in range(RESTARTS):
            avp.group("input_0").restartNodes()
            wait_ticks(120, f"ticks after restart {n + 1}")
        # The pictures the compositor still holds of the restarted source go to frame_retirement.
        avp.executeCommandsFromString("node.object.set compose active_inputs 2")
        wait_ticks(60, "ticks after the input's release")
        assert not errors, errors
        print(f"PASS: {RESTARTS} restarts of a source group under a compositor holding its pictures, "
              f"then the input's release", flush=True)
    finally:
        finish(avp, nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clip", type=Path, help="H.264 or HEVC file NVDEC decodes")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(str(args.clip))
        return
    with tempfile.TemporaryDirectory() as directory:
        clip = args.clip
        if clip is None:
            clip = Path(directory) / "clip.ts"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                            f"testsrc2=size=320x180:rate={FPS}", "-t", "4", "-pix_fmt", "yuv420p",
                            "-c:v", "h264_nvenc", "-g", str(FPS), "-bf", "0", str(clip)], check=True)
        tunables = ":".join(filter(None, [os.environ.get("GLIBC_TUNABLES"), POISON]))
        result = subprocess.run([sys.executable, "-X", "faulthandler", __file__, "--child", "--clip", str(clip)],
                                env=os.environ | {"GLIBC_TUNABLES": tunables}, timeout=300)
    # A crash after the verdict counts too: the last pictures are dropped at teardown.
    assert result.returncode == 0, f"the mixer process died with status {result.returncode}"


if __name__ == "__main__":
    main()
