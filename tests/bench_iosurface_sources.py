"""Local capacity test for the macOS IOSurface source path (CPU graph, Metal display side).

    PYTHONPATH=. python3 tests/bench_iosurface_sources.py --sources 8 --seconds 5
    PYTHONPATH=. python3 tests/bench_iosurface_sources.py --sweep 4,8,16 --seconds 5

Builds N `iosurface_source` -> `null_sink` pairs, runs tests/cpp/iosurface_bench_producer.cpp
against them (one thread per source, copying each frame into a pooled IOSurface like the Electron
addon), and reports per-source received frames versus the expected fps * seconds and the
producer's drops. This measures the new zero-copy source path, not the CUDA mixer, which cannot
run on macOS.
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

from pyplumber import AVPlumber
from pyplumber import node as n

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = pathlib.Path("/tmp/avp-bench-build")


def build_producer():
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        raise SystemExit("no C++ compiler available")
    BUILD.mkdir(parents=True, exist_ok=True)
    binary = BUILD / "iosurface_bench_producer"
    subprocess.run([
        compiler, "-std=c++17", "-D__STDC_CONSTANT_MACROS", "-O2", "-g",
        "-I", str(ROOT / "src"), "-I", str(ROOT / "deps/include"),
        str(ROOT / "tests/cpp/iosurface_bench_producer.cpp"), "-o", str(binary),
        "-framework", "IOSurface", "-framework", "CoreFoundation", "-pthread",
    ], check=True)
    return binary


def run_once(producer, args, sources):
    sockets = [f"/tmp/avp-bench-{os.getpid()}-{i}.sock" for i in range(sources)]
    for path in sockets:
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
    errors = []
    avp = AVPlumber()
    avp.on_exception = lambda *error: errors.append(error)
    group = {"group": "bench"}
    for i, socket in enumerate(sockets):
        avp.addNode(n.IOSurfaceSource({**group, "name": f"src{i}", "socket": socket,
                                       "dst": f"out{i}"}))
        avp.addNode(n.NullSink({**group, "name": f"sink{i}", "src": f"out{i}"}))
    avp.group("bench").startNodes()
    started = time.monotonic()
    try:
        result = subprocess.run(
            [str(producer), str(args.width), str(args.height), str(args.fps),
             str(args.seconds), *sockets],
            capture_output=True, text=True, timeout=args.seconds + 120)
        elapsed = time.monotonic() - started
        received = [avp.node(f"src{i}").getObject("frame_stats")["received"]
                    for i in range(sources)]
    finally:
        avp.shutdown()
        for path in sockets:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
    expected = args.fps * args.seconds
    return {
        "sources": sources,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "seconds": args.seconds,
        "expected_per_source": expected,
        "received": received,
        "min_received": min(received) if received else 0,
        "max_received": max(received) if received else 0,
        "producer": result.stdout.strip(),
        "elapsed": round(elapsed, 2),
        "errors": len(errors),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", type=int, default=8)
    parser.add_argument("--sweep", default="",
                        help="comma-separated source counts; overrides --sources")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()

    producer = build_producer()
    counts = ([int(value) for value in args.sweep.split(",") if value.strip()]
              if args.sweep else [args.sources])
    for count in counts:
        result = run_once(producer, args, count)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
