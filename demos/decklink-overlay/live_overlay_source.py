"""Offscreen HTML5 overlay frames from headless Chromium, written as raw RGBA to a FIFO.

Chromium renders demos/decklink-overlay/overlay.html offscreen and Page.startScreencast delivers PNG
frames over the DevTools protocol. Each frame is decoded and written to --fifo as 1920x1080 rgba,
paced onto a --fps grid by the wallclock, so an avplumber `input` node can take them as a normal
`rawvideo` source and composite them over live video. Nothing is pre-rendered and no screen is
captured. The page is drawn on --key-color because this Chrome crashes when compositing a transparent
page in headless mode; the graph's colorkey makes that colour transparent.

    live_overlay_source.py --fifo /tmp/overlay.raw --seconds 20

and in the graph:

    input { "format": "rawvideo", "url": "/tmp/overlay.raw",
            "options": { "pixel_format": "rgba", "video_size": "1920x1080", "framerate": "30" } }
"""

import argparse
import base64
import io
import json
import os
import random
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import websocket
from PIL import Image

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class DevTools:
    def __init__(self, url):
        self.ws = websocket.create_connection(url, max_size=None)
        self.next_id = 0

    def send(self, method, **params):
        self.next_id += 1
        self.ws.send(json.dumps({"id": self.next_id, "method": method, "params": params}))
        return self.next_id

    def recv(self):
        return json.loads(self.ws.recv())


def open_target(port, url, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/json/new?{urllib.parse.quote(url, safe='')}",
                method="PUT")
            with urllib.request.urlopen(request, timeout=2) as response:
                return json.load(response)["webSocketDebuggerUrl"]
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("Chromium's DevTools endpoint did not come up")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fifo", default="/tmp/avplumber-overlay.raw",
                        help="FIFO the raw rgba frames are written to")
    parser.add_argument("--seconds", type=float, default=0.0, help="0 runs until stopped")
    parser.add_argument("--fps", type=int, default=30, help="rate frames are stamped at")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--page", default=str(Path(__file__).with_name("overlay.html")))
    parser.add_argument("--key-color", default="00ff00",
                        help="page background, keyed out by the graph's colorkey")
    parser.add_argument("--chrome-binary", default=CHROME)
    args = parser.parse_args()

    page_url = Path(args.page).as_uri() + f"?fps={args.fps}&loop=4&bg={args.key_color}"
    port = free_port()
    profile = f"/tmp/avplumber-overlay-profile-{random.randint(0, 1 << 30)}"
    chrome = subprocess.Popen([
        args.chrome_binary, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
        "--no-first-run", "--no-default-browser-check", "--mute-audio",
        f"--window-size={args.width},{args.height}", f"--force-device-scale-factor=1",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    writer = None
    try:
        devtools = DevTools(open_target(port, page_url))
        devtools.send("Page.enable")
        devtools.send("Page.startScreencast", format="png", maxWidth=args.width,
                      maxHeight=args.height, everyNthFrame=1)

        writer = open(args.fifo, "wb", buffering=0)   # blocks until the reader opens it
        started = time.monotonic()
        period = 1.0 / args.fps
        written = 0
        received = 0
        emitted = 0
        raw = None
        while args.seconds <= 0 or time.monotonic() - started < args.seconds:
            try:
                message = devtools.recv()
            except websocket.WebSocketConnectionClosedException:
                break   # Chromium went away
            if message.get("method") != "Page.screencastFrame":
                continue
            payload = message["params"]
            devtools.send("Page.screencastFrameAck", sessionId=payload["sessionId"])
            received += 1
            image = Image.open(io.BytesIO(base64.b64decode(payload["data"]))).convert("RGBA")
            if image.size != (args.width, args.height):
                image = image.resize((args.width, args.height), Image.Resampling.BILINEAR)
            raw = image.tobytes()
            # Pace onto the wallclock: skip frames that arrive early, repeat one that arrives late
            # (at most a few, so a stall does not cause a burst later).
            due = int((time.monotonic() - started) / period)
            try:
                for _ in range(min(due - written, 3)):
                    writer.write(raw)
                    written += 1
                    emitted += 1
            except BrokenPipeError:
                break       # the graph closed its end: it is stopping
        elapsed = time.monotonic() - started
        print(f"PASS overlay source: {received} screencast frames, {emitted} frames written "
              f"in {elapsed:.1f}s ({emitted / max(elapsed, 1e-9):.1f} fps)", flush=True)
    finally:
        if writer is not None:
            writer.close()
        chrome.terminate()
        try:
            chrome.wait(timeout=5)
        except subprocess.TimeoutExpired:
            chrome.kill()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
