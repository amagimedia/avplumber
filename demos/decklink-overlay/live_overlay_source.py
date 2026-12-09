"""The HTML5 overlay as a mixer browser source: one dma-browser window, frames as DMA-BUFs.

The page (demos/decklink-overlay/overlay.html) is drawn on a transparent background, so its alpha
is real and nothing is keyed by colour. dma-browser renders it offscreen and hands each paint to
`ipc_dmabuf_source` over a Unix socket without a copy; live_demo.py imports the frames into CUDA
the way the mixer imports its browser sources. dma-browser is a service of its own (see
deps/dma-browser/README.md), started before this script, on the host that runs the graph.

Run alone, the script opens the window, prints the socket the frames arrive on and closes the
window again on Ctrl-C or after --seconds:

    live_overlay_source.py --seconds 20

and in a graph:

    ipc_dmabuf_source { "socket": "/tmp/dma-page/decklink_overlay.sock", "fps": "60" }
"""

import argparse
import time
from pathlib import Path

from pyplumber.mixer.dmabuf_inputs import open_browser_windows, rest_request, wait_for_sockets

SERVICE = "http://127.0.0.1:9009"   # dma-browser's REST API, as the mixer's --dmabuf-rest
SOCKET_DIR = "/tmp/dma-page"        # where it puts each window's socket, as --dmabuf-socket-dir
WINDOW = "decklink_overlay"
PAGE = Path(__file__).with_name("overlay.html")


def page_url(page=PAGE, fps=60, loop_seconds=4):
    """The page's URL; dma-browser loads it itself, so a file must be on the browser's host."""
    url = str(page)
    return (url if "://" in url else Path(url).resolve().as_uri()) + f"?fps={fps}&loop={loop_seconds}"


def open_overlay(*, url, width, height, fps, service=SERVICE, window=WINDOW, socket_dir=SOCKET_DIR,
                 timeout=20.0):
    """Open (or reuse) the overlay window and return the socket its frames arrive on."""
    open_browser_windows(service, [window], url, width, height, fps)
    socket = f"{socket_dir}/{window}.sock"
    wait_for_sockets([socket], timeout)
    return socket


def close_overlay(*, service=SERVICE, window=WINDOW):
    rest_request(service, "POST", "/window/close", {"id": window})


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--service", default=SERVICE, help="dma-browser REST API")
    parser.add_argument("--socket-dir", default=SOCKET_DIR)
    parser.add_argument("--window", default=WINDOW)
    parser.add_argument("--page", default=str(PAGE), help="page file or URL")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", default="60", help="paint rate")
    parser.add_argument("--seconds", type=float, default=0.0, help="0 keeps the window until Ctrl-C")
    args = parser.parse_args()

    socket = open_overlay(url=page_url(args.page, args.fps), width=args.width, height=args.height,
                          fps=args.fps, service=args.service, window=args.window,
                          socket_dir=args.socket_dir)
    print(f"overlay window {args.window}: frames on {socket}", flush=True)
    try:
        started = time.monotonic()
        while args.seconds <= 0 or time.monotonic() - started < args.seconds:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        close_overlay(service=args.service, window=args.window)


if __name__ == "__main__":
    main()
