"""Remote GPU smoke: the live `input` node, on an interlaced (MBAFF or PAFF) H.264 transport stream.

The stream is read from its file and as a live UDP feed (an FFmpeg sending it in real time), through
``input -> demux -> dec_video`` and ``input(routing) -> dec_video``, decoded on NVDEC. Checks:

- file: every picture, then EOF with ``eof_mode`` drain, none with ``eof_mode`` none;
- UDP feed: the file's pictures, with the file's timestamps (``input`` keeps the source's);
- routing: the same pictures as through ``demux``;
- ``request-eof`` on a live feed: what is buffered drains, then EOF, with no error;
- a feed that never starts: the open fails after ``initial_timeout``.

Writes the pictures' digests and the ``streams``/``programs`` objects to ``--output``, so the runs
of two builds can be compared. ``--old-input`` leaves out what ``input`` gained with FormatInput
(routing, ``request-eof``), to run against an engine from before it.

    python3 tests/cuda/smoke_input_live.py <interlaced.ts> [--output result.json] [--old-input]
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import time

# Pictures a decoder that sees no EOF still holds back for reordering (B-frames, field pairs).
REORDER_HELD = 4
EXIT = "Immediate exit requested"   # the read timeout's interrupt, at the end of a live feed

from _harness import drain, finish, make_avp, nv12_planes, start
from pyplumber import node as api

HWACCEL = "input_live_gpu"
PORT = 23456
# A UDP reader that keeps up with a 1080i feed: a large socket buffer and FIFO, no failure on overrun.
UDP_URL = f"udp://127.0.0.1:{PORT}?fifo_size=1000000&overrun_nonfatal=1&buffer_size=16777216"


def play(url, *, routed=False, params=None, limit=None, timeout=60, on_picture=None):
    """(pictures as (pts in seconds, luma digest), EOF seen, errors, streams, programs)."""
    avp, errors = make_avp(HWACCEL, capacity=4)
    reader = {"name": "input", "url": url, "initial_timeout": 10, "timeout": 3, **(params or {})}
    if routed:
        head = [api.Input({**reader, "routing": {"?v:0": "video_packets"}})]
    else:
        head = [api.Input({**reader, "dst": "packets"}),
                api.Demux({"name": "demux", "src": "packets", "routing": {"?v:0": "video_packets"},
                           "wait_for_keyframe": False})]
    nodes = head + [
        api.DecVideo({"name": "decode", "src": "video_packets", "dst": "decoded",
                      "pixel_format": "?cuda", "hwaccel": HWACCEL, "options": {"threads": 1}}),
        api.FilterVideo({"name": "download", "src": "decoded", "dst": "pictures", "hwaccel": HWACCEL,
                         "graph": "hwdownload,format=nv12"}),
    ]
    pictures, state, streams, programs = [], {}, None, None
    try:
        edge = start(avp, nodes, "probe", "pictures")
        for frame in drain(edge, errors, timeout=timeout, limit=limit, state=state):
            pts = frame.pts
            pictures.append((Fraction(pts.timestamp) * pts.timebase.num / pts.timebase.den,
                             hashlib.sha1(nv12_planes(frame)[0].tobytes()).hexdigest()))
            if streams is None:   # at the first picture: the node is open, and not yet gone after EOF
                node = avp.node("input")
                streams, programs = node.getObject("streams"), node.getObject("programs")
            if on_picture:
                on_picture(avp, len(pictures))
    except Exception as e:  # an open that fails surfaces here or in errors
        errors.append(("exception", str(e)))
    finally:
        finish(avp, nodes)
    return pictures, state.get("eof", False), errors, streams, programs


def send(path, delay=1.0):
    """An FFmpeg sending *path* in real time to the UDP port, *delay* seconds from now."""
    return subprocess.Popen(["sh", "-c", f"sleep {delay}; exec ffmpeg -v error -re -i '{path}' -map 0 -c copy "
                             f"-f mpegts 'udp://127.0.0.1:{PORT}?pkt_size=1316'"])


def prefix(pictures, of, held=0):
    """Whether *pictures* are the first ones of *of*, all but at most *held* of them."""
    return pictures == of[:len(pictures)] and len(pictures) >= len(of) - held


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {label}{': ' + detail if detail else ''}", flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--old-input", action="store_true", help="an engine whose input has no routing or request-eof")
    args = parser.parse_args()
    clip, results, ok = str(args.clip), {}, True

    file_pictures, eof, errors, streams, programs = play(clip)
    video = next(s for s in streams if s["type"] == "V")
    ok &= check("file drain", eof and not errors and len(file_pictures) > 0,
                f"{len(file_pictures)} pictures, EOF {eof}, field_order {video.get('field_order')}, errors {errors}")
    ok &= check("interlaced sample", str(video.get("field_order")).lower() in ("tt", "bb", "tb", "bt"),
                str(video.get("field_order")))
    results.update(streams=streams, programs=programs, file=[[str(t), d] for t, d in file_pictures])

    pictures, eof, errors, *_ = play(clip, params={"eof_mode": "none"}, timeout=30)
    # No EOF reaches the decoder: it keeps the pictures it holds for reordering.
    ok &= check("file eof_mode none", not eof and prefix(pictures, file_pictures, REORDER_HELD) and not errors,
                f"{len(pictures)} pictures, EOF {eof}")

    if not args.old_input:
        pictures, eof, errors, *_ = play(clip, routed=True)
        ok &= check("file routing", eof and pictures == file_pictures and not errors,
                    f"{len(pictures)} pictures, EOF {eof}, errors {errors}")

    for routed in ([False] if args.old_input else [False, True]):
        sender = send(clip)
        pictures, eof, errors, *_ = play(UDP_URL, routed=routed)
        sender.wait()
        label = "udp " + ("routing" if routed else "demux")
        # A live feed has no end: its reads time out, and the decoder keeps what it holds for reordering.
        ok &= check(label, prefix(pictures, file_pictures, REORDER_HELD) and all(EXIT in e[-1] for e in errors),
                    f"{len(pictures)} of {len(file_pictures)} pictures, EOF {eof}, errors {errors}")
        if not routed:
            results["udp"] = [[str(t), d] for t, d in pictures]

    if not args.old_input:
        asked = {}

        def request_eof(avp, count):
            if count == 60:
                asked["at"] = time.monotonic()
                avp.executeCommandsFromString("node.object.set input request-eof true")
        sender = send(clip)
        pictures, eof, errors, *_ = play(UDP_URL, on_picture=request_eof)
        sender.kill()
        sender.wait()
        drained = time.monotonic() - asked["at"] if "at" in asked else None
        ok &= check("udp request-eof", eof and not errors and 60 <= len(pictures) < len(file_pictures) and
                    # The cut falls inside the reordering window: the packet being read when it came may be
                    # lost or end short, so the last pictures can differ (as with input_rec's request-eof).
                    pictures[:-REORDER_HELD] == file_pictures[:len(pictures) - REORDER_HELD],
                    f"EOF {eof} after {len(pictures)} pictures, {drained and round(drained, 2)} s after the request, errors {errors}, "
                    f"first difference {next((i for i, (a, b) in enumerate(zip(pictures, file_pictures)) if a != b), None)}")

    started = time.monotonic()
    pictures, eof, errors, *_ = play(UDP_URL, params={"initial_timeout": 2}, timeout=10)
    waited = time.monotonic() - started
    ok &= check("no feed", not pictures and bool(errors) and waited < 9,
                f"{len(pictures)} pictures, failed after {waited:.1f} s: {errors[:1]}")

    if args.output:
        args.output.write_text(json.dumps(results, indent=1, default=str))
    print("ALL PASS" if ok else "SOME FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
