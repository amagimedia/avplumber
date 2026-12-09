"""SDI in, zero-copy IOSurface out: a local window shows the capture without a pixel copy.

`iosurface_sink` serves the viewer over a Unix socket: each frame is a `SurfaceInfo` plus an
IOSurface Mach right, and the viewer acknowledges it after the GPU presents it. This is the macOS
counterpart of the Linux dma-buf hand-off. `--file` keeps the legacy mode that copies each frame
once into a global IOSurface and publishes its ID for the viewer to poll.

    ./build.sh                       # once
    PYTHONPATH=. python3 monitor.py --device "UltraStudio 4K Mini" --seconds 20

The card is read through libavdevice's decklink input, so the FFmpeg avplumber links against must be
built with `--enable-decklink`.
"""

import argparse
import os
import subprocess
import time
from pathlib import Path

from pyplumber import AVPlumber
from pyplumber import node as n

HERE = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", default="30/1")
    parser.add_argument("--socket", default="/tmp/avplumber-iosurface.sock",
                        help="socket the sink serves and the viewer connects to")
    parser.add_argument("--file", action="store_true",
                        help="use the legacy publish-file hand-off instead of the socket")
    parser.add_argument("--publish", default="/tmp/avplumber-iosurface.id",
                        help="publish file for --file")
    parser.add_argument("--no-viewer", action="store_true",
                        help="only publish the surface (attach the viewer yourself)")
    args = parser.parse_args()

    viewer_path = HERE / "viewer"
    if not args.no_viewer and not viewer_path.exists():
        parser.error(f"{viewer_path} is missing: run {HERE / 'build.sh'} first")
    if args.file:
        try:
            os.unlink(args.publish)
        except FileNotFoundError:
            pass

    viewer = None
    avp = None
    errors = []
    try:
        if not args.no_viewer:
            command = ([str(viewer_path), args.publish, str(args.seconds)] if args.file else
                       [str(viewer_path), "--socket", args.socket, str(args.seconds)])
            viewer = subprocess.Popen(command)

        avp = AVPlumber()
        avp.on_exception = lambda *error: errors.append(error)
        avp.edges.planCapacity("*", 256)
        group = {"group": "monitor"}
        # A card waits for its signal, so the reads never time out; on signal loss it repeats the
        # last frame instead of ending the capture.
        avp.addNode(n.Input({**group, "name": "sdi_in", "dst": "captured",
                             "format": "decklink", "url": args.device,
                             "timeout": -1, "initial_timeout": -1,
                             "options": {"raw_format": "yuv422p10", "signal_loss_action": "repeat"}}))
        avp.addNode(n.Demux({**group, "src": "captured", "routing": {"v:0": "video_packets"}}))
        avp.addNode(n.DecVideo({**group, "name": "decode_video", "src": "video_packets",
                                "dst": "video_frames"}))
        avp.addNode(n.ForceFPS({**group, "src": "video_frames", "dst": "video_fps", "fps": args.fps}))
        # The sink wants bgra; swscale does the conversion for the surface.
        avp.addNode(n.RescaleVideo({**group, "src": "video_fps", "dst": "video_bgra",
                                    "dst_width": args.width, "dst_height": args.height,
                                    "dst_pixel_format": "bgra"}))
        if args.file:
            avp.addNode(n.IOSurfaceSink({**group, "src": "video_bgra", "path": args.publish}))
        else:
            avp.addNode(n.IOSurfaceSink({**group, "src": "video_bgra", "socket": args.socket,
                                         "socket_mode": 0o600}))

        avp.group("monitor").startNodes()
        started = time.monotonic()
        while time.monotonic() - started < args.seconds:
            assert not errors, errors
            time.sleep(0.1)
        assert not errors, errors
        destination = args.publish if args.file else args.socket
        print(f"PASS iosurface monitor: {args.seconds:.0f}s, {args.width}x{args.height} "
              f"published on {destination}", flush=True)
    finally:
        if avp is not None:
            avp.shutdown()
        if viewer is not None:
            try:
                viewer.wait(timeout=10)
            except subprocess.TimeoutExpired:
                viewer.terminate()


if __name__ == "__main__":
    main()
