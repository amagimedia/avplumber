"""Browser input round trip on macOS: addon -> iosurface_source -> iosurface_sink -> Metal viewer.

    ./build.sh
    PYTHONPATH=. python3 demos/iosurface-browser/roundtrip.py --seconds 15

The Node addon publishes a synthetic BGRA pattern (`publisher.js`; `main.js` does a real Electron
page). The source receives the IOSurfaces without copying, the sink hands them to the viewer, and
both stages acknowledge their frames. Use --no-viewer to check the graph headlessly.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from pyplumber import AVPlumber
from pyplumber import node as n

HERE = Path(__file__).parent
VIEWER = HERE.parent / "iosurface-monitor" / "viewer"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--source-socket", default="/tmp/avplumber-page.sock")
    parser.add_argument("--monitor-socket", default="/tmp/avplumber-monitor.sock")
    parser.add_argument("--no-viewer", action="store_true")
    args = parser.parse_args()

    node = shutil.which("node")
    if node is None:
        parser.error("node is required to run publisher.js")
    if not args.no_viewer and not VIEWER.exists():
        parser.error(f"{VIEWER} is missing: run {HERE.parent / 'iosurface-monitor' / 'build.sh'}")
    for path in (args.source_socket, args.monitor_socket):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

    errors = []
    avp = AVPlumber()
    avp.on_exception = lambda *error: errors.append(error)
    group = {"group": "roundtrip"}
    avp.addNode(n.IOSurfaceSource({**group, "name": "page", "socket": args.source_socket,
                                   "dst": "page_frames"}))
    avp.addNode(n.IOSurfaceSink({**group, "name": "monitor", "src": "page_frames",
                                 "socket": args.monitor_socket, "socket_mode": 0o600}))
    avp.group("roundtrip").startNodes()

    viewer = None
    publisher = None
    try:
        if not args.no_viewer:
            viewer = subprocess.Popen([str(VIEWER), "--socket", args.monitor_socket,
                                       str(args.seconds)])
        publisher = subprocess.Popen([node, str(HERE / "publisher.js"), args.source_socket,
                                      str(args.seconds), str(args.width), str(args.height)],
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        started = time.monotonic()
        while time.monotonic() - started < args.seconds - 1:
            assert not errors, errors
            time.sleep(0.2)
        print("source stats:", avp.node("page").getObject("frame_stats"), flush=True)
        assert not errors, errors
        print("PASS iosurface round trip", flush=True)
    finally:
        if publisher is not None:
            try:
                out, err = publisher.communicate(timeout=10)
                print("publisher:", out.strip(), err.strip()[:200], flush=True)
            except subprocess.TimeoutExpired:
                publisher.kill()
        if viewer is not None:
            try:
                viewer.wait(timeout=10)
            except subprocess.TimeoutExpired:
                viewer.terminate()
        avp.shutdown()
        for path in (args.source_socket, args.monitor_socket):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    main()
