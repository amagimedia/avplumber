"""Shared browser capture for the mixer application API.

One ``dma-browser`` window supplies DRM PRIME frames over a Unix socket.
The helpers manage windows and import their frames into CUDA on the mixer clock.
Applications declare browser sources through ``pyplumber.mixer.build_application``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request
from typing import List, Tuple

from .config import default_browser_frame_queue, paint_rate, rate_text

SCHEME = "dmabuf://"
# The mixer keeps all but one of a window's frame queue out of the browser (ipc_dmabuf_source
# `hold_frames`): a frame it has finished with goes back only when the next one arrives. Chromium's
# capture pool keeps two idle buffers, destroys the rest and allocates when it has none, so its size
# follows how many frames the consumer holds; held constant, the pool stays on a fixed set of
# buffers, the frames a stall held go back one per new frame instead of in a bunch, and no import
# is ever released or registered again on air. The one frame of slack keeps the browser service
# (which drops a paint at `ringSize` frames out) delivering.
HOLD_SLACK = 1


class BrowserStartupUnsettled(RuntimeError):
    """Sent over the child startup pipe before graph teardown."""

    prefix = "Browser show failed its startup stability check: "


# A registration keeps its buffer's GPU memory after Chromium has dropped the buffer. When the
# mixer stalls for longer than a frame each window is handed a buffer it has not shown before
# and stops using an old one: 57 dead registrations, 0.6 GB, for one 250 ms stall of a 40-window
# show (2026-11-18, L4). Kept for ever they fill the GPU's memory after a few stalls, and with
# it full the next stall is never recovered from. A page that paints twice a second comes back
# to each of its buffers within five seconds, so half a minute only ever finds dead ones.
IMPORT_IDLE_MS = 30_000


def hold_frames(frame_queue: int) -> int:
    """Frames a window keeps out with the mixer: its *frame_queue* less one."""
    return max(0, frame_queue - HOLD_SLACK)


def is_dmabuf_url(url: str) -> bool:
    return url.startswith(SCHEME)


def window_id(url: str) -> str:
    name = url[len(SCHEME):]
    if not name or "/" in name:
        raise ValueError(f"dmabuf input needs a window id: {url!r}")
    return name


def dmabuf_cuda_input_nodes(api, *, prefix: str, socket: str,
                            # Unused (geometry comes from each frame); kept for downstream callers.
                            width: int | None = None, height: int | None = None, fps,
                            drm_hwaccel: str | None, cuda_hwaccel: str, source_group: str,
                            processing_group: str, hold: bool = False,
                            preserve_alpha: bool = False, browser_frame_queue: int | None = None,
                            event_loop: str | None = None) -> Tuple[list, str]:
    """Return the node list and the final CUDA edge for one browser socket.

    With *hold*, a ``repeat_last_frame`` node re-emits the last frame at *fps*
    while the page is not painting, so static pages keep feeding the mixer.
    *preserve_alpha* retains alpha-bearing DRM formats for blended scene items. Chromium's
    alpha is premultiplied; the consumer tags it (the mixer does in its colour node).
    Geometry and format come from each frame, and ``smooth_timestamps`` already stamps
    in 1/*fps*, so the chain has no format or time-base nodes of its own. *fps* is the canvas
    rate (config.parse_rate); the chain runs at its whole paint_rate, the rate the window paints
    at: 30 on a 30000/1001 canvas. Numbering 30 paints on a 29.97 grid drifted 1 ms a second and
    resynced every ~20 s; on their own 30 grid the compositor, which slots every input by its
    timestamp, drops one paint every 33 s at the same tick on every host.
    *event_loop* names the loop that runs ``smooth_timestamps`` (``"default"`` when omitted).
    """
    if browser_frame_queue is None:
        browser_frame_queue = default_browser_frame_queue(fps)
    paint = rate_text(paint_rate(fps))
    drm_edge, raw_edge, cuda_edge = (f"{prefix}_{s}" for s in ("drm", "cuda_raw", "cuda"))
    source = {"socket": socket, "dst": drm_edge, "group": source_group, "name": f"{prefix}_receive",
              "auto_restart": "group", "fps": paint}
    if drm_hwaccel:
        source["hwaccel"] = drm_hwaccel
    if hold_frames(browser_frame_queue):
        source["hold_frames"] = hold_frames(browser_frame_queue)
    nodes = [
        api.IpcDmabufSource(source),
        # The compositor samples the mapped DMA-BUF directly. With the hold above the browser
        # recycles a fixed set of buffers, so a registration in use is never released: a
        # release takes the CUDA library's context lock exclusively and stalls every other
        # thread in the context. Three registrations beyond the frame queue cover Chromium's
        # own idle and delivering buffers and a fourth one that dies (a resize or reload) until
        # it is evicted, so a full pool never churns. Start-up allocations are purged before
        # going on air. A registration nothing has used for IMPORT_IDLE_MS is released.
        api.DrmPrimeToCuda({"hwaccel": cuda_hwaccel, "drop_alpha": not preserve_alpha, "src": drm_edge,
                            "dst": raw_edge, "group": processing_group, "name": f"{prefix}_to_cuda",
                            "auto_restart": "group",
                            "max_imports": browser_frame_queue + 4,
                            "import_ttl_ms": IMPORT_IDLE_MS}),
        # Number paints on the paint grid instead of rounding each arrival time to it.
        # A browser paints on its own clock, arriving up to ~7 ms early or late; rounding
        # an arrival near the middle of a slot flipped between two slots, putting two
        # paints in one tick and none in the next (one discard plus one repeat, up to
        # 4 per second on an unlucky browser). smooth_timestamps gives each paint the
        # previous slot plus one and resyncs only when the average drift passes 20 ms.
        # A paint gap longer than 100 ms (a page that stopped painting) resyncs at once,
        # so the next paint is not stamped late and discarded as stale.
        # round_up: number the first paint (and any resync) to the next paint tick,
        # not the nearest, so a paint always precedes the tick it is shown at.
        api.SmoothTimestamps({
            "fps": paint, "discontinuity_threshold": 0.1, "round_up": True,
            "src": raw_edge, "dst": cuda_edge, "group": processing_group,
            "name": f"{prefix}_smooth", "auto_restart": "panic",
            **({} if event_loop is None else {"event_loop": event_loop})}),
    ]
    if hold:
        held_edge = f"{prefix}_held"
        nodes.append(api.RepeatLastFrame({"src": cuda_edge, "dst": held_edge, "fps": paint,
                                          "group": processing_group, "name": f"{prefix}_hold",
                                          "auto_restart": "group"}))
        return nodes, held_edge
    return nodes, cuda_edge


def iosurface_browser_input_nodes(api, *, prefix: str, socket: str, fps,
                                  source_group: str, processing_group: str, hold: bool = False,
                                  event_loop: str | None = None,
                                  socket_mode: int = 0o600) -> Tuple[list, str]:
    """The macOS counterpart of :func:`dmabuf_cuda_input_nodes`: the IOSurface browser publisher
    connects to ``iosurface_source``'s socket and hands over BGRA surfaces zero-copy as
    VideoToolbox frames; ``smooth_timestamps`` numbers the paints on the paint grid."""
    paint = rate_text(paint_rate(fps))
    surface_edge, frame_edge = f"{prefix}_surface", f"{prefix}_frames"
    nodes = [
        api.IOSurfaceSource({"socket": socket, "dst": surface_edge, "group": source_group,
                             "name": f"{prefix}_receive", "auto_restart": "group",
                             "fps": paint, "zero_copy": True, "socket_mode": socket_mode}),
        api.SmoothTimestamps({
            "fps": paint, "discontinuity_threshold": 0.1, "round_up": True,
            "src": surface_edge, "dst": frame_edge, "group": processing_group,
            "name": f"{prefix}_smooth", "auto_restart": "panic",
            **({} if event_loop is None else {"event_loop": event_loop})}),
    ]
    if hold:
        held_edge = f"{prefix}_held"
        nodes.append(api.RepeatLastFrame({"src": frame_edge, "dst": held_edge, "fps": paint,
                                          "group": processing_group, "name": f"{prefix}_hold",
                                          "auto_restart": "group"}))
        return nodes, held_edge
    return nodes, frame_edge


def electron_binary() -> str | None:
    """The Electron runtime for the headless IOSurface capture, if one is installed."""
    configured = os.environ.get("AVP_ELECTRON")
    if configured:
        return configured
    root = Path(__file__).resolve().parents[2]
    for relative in ("demos/iosurface-browser/node_modules/.bin/electron",
                     "demos/mixer/desktop/node_modules/.bin/electron"):
        binary = root / relative
        if binary.exists():
            return str(binary)
    return None


def open_iosurface_windows(windows, options) -> list:
    """Launch one headless Electron capture per browser source (macOS).

    Each process renders its page in an offscreen BrowserWindow and connects to the
    ``iosurface_source`` socket ``<dmabuf_socket_dir>/<id>.sock`` (retrying until the graph has
    created it). A source with audio also gets ``AVP_SURFACE_AUDIO_SOCKET``: the process listens
    on ``<id>-audio.sock`` and publishes the page's PCM for ``build_browser_audio``.
    Returns the processes; ``stop_iosurface_windows`` ends them.
    """
    log = logging.getLogger(__name__)
    binary = electron_binary()
    if binary is None:
        log.warning("iosurface browser capture: Electron is not installed (npm install in "
                    "demos/iosurface-browser, or set AVP_ELECTRON); start the publisher yourself")
        return []
    root = Path(__file__).resolve().parents[2]
    os.makedirs(options.dmabuf_socket_dir, exist_ok=True)
    processes = []
    for window in windows:
        env = {**os.environ,
               "AVP_SURFACE_SOCKET": f"{options.dmabuf_socket_dir}/{window['id']}.sock",
               "AVP_SURFACE_URL": window["url"],
               "AVP_SURFACE_WIDTH": str(window["width"]),
               "AVP_SURFACE_HEIGHT": str(window["height"]),
               "AVP_SURFACE_FPS": str(window["fps"])}
        if window.get("audio"):
            env["AVP_SURFACE_AUDIO_SOCKET"] = f"{options.dmabuf_socket_dir}/{window['id']}-audio.sock"
        output = subprocess.DEVNULL
        log_path = os.environ.get("AVP_MIXER_BROWSER_LOG")
        if log_path:
            output = open(f"{log_path}-{window['id']}.log", "w")
        processes.append(subprocess.Popen(
            [binary, "."], cwd=root / "demos/iosurface-browser", env=env,
            stdout=output, stderr=subprocess.STDOUT))
    return processes


def stop_iosurface_windows(processes) -> None:
    for process in processes:
        try:
            process.terminate()
        except Exception:
            pass
    for process in processes:
        try:
            process.wait(timeout=3)
        except Exception:
            try:
                process.kill()
            except Exception:
                pass


def rest_request(base_url: str, method: str, path: str, body=None, timeout: float = 60):
    """A TimeoutError means the service may still be carrying the request out."""
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(f"{base_url}{path}", data=data, method=method,
                                     headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read(2048).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Browser {method} {path}: HTTP {exc.code}: {detail or exc.reason}") from exc
    except TimeoutError as exc:
        raise TimeoutError(f"Browser {method} {path}: no answer within {timeout:g} s") from exc
    return json.loads(payload) if payload else None


def open_browser_windows(base_url: str, ids: List[str], page_url: str, width: int, height: int,
                         fps, browser_frame_queue: int | None = None) -> None:
    """Ensure the named windows match the requested page and capture settings."""
    if browser_frame_queue is None:
        browser_frame_queue = default_browser_frame_queue(fps)
    open_windows(base_url, [{"id": name, "url": page_url, "width": width, "height": height, "fps": paint_rate(fps),
                            "ringSize": browser_frame_queue, "holdLastFrame": True}
                            for name in ids])


def open_windows(base_url: str, windows: List[dict]) -> None:
    """Reuse matching windows; recreate only pages whose capture settings changed.

    Each open waits for its page load and a browser worker process opens one page at a time,
    so the changed pages open concurrently with one request in flight per worker."""
    started = time.monotonic()
    status = rest_request(base_url, "GET", "/status") or {}
    existing = {w["id"]: w for w in status.get("windows", [])}
    changed = []
    for spec in windows:
        wanted = {"audio": False, **spec}
        current = existing.get(spec["id"])
        if current and current.get("stats", {}).get("quarantinedFrameCount", 0):
            raise RuntimeError(f"Browser {spec['id']} has quarantined DMA-BUF frames; restart its browser worker")
        if not current or any(current.get(key) != value for key, value in wanted.items()):
            changed.append((wanted, current is not None))

    if changed:
        # The show's page count lets the service spread pages evenly over the fewest workers.
        try:
            rest_request(base_url, "POST", "/workers/plan", {"windows": len(windows)})
        except RuntimeError:   # an older service without the endpoint fills workers in order
            pass

    def reopen(wanted, exists):
        if exists:
            rest_request(base_url, "POST", "/window/close", {"id": wanted["id"]})
        opened = rest_request(base_url, "POST", "/window/open", wanted)
        ignored = [key for key in ("ringSize", "holdLastFrame") if key in wanted
                   and (opened or {}).get(key) != wanted[key]]
        if ignored:
            raise RuntimeError(f"Browser service did not apply {', '.join(ignored)}; "
                               "update dma-browser before starting the mixer")

    # A single-process browser service reports no workers: one request at a time.
    with ThreadPoolExecutor(max_workers=len(status.get("workers") or [None])) as pool:
        for opening in [pool.submit(reopen, *change) for change in changed]:
            opening.result()
    logging.getLogger(__name__).info("Browser windows ready: %d of %d opened in %.1f s",
                                     len(changed), len(windows), time.monotonic() - started)


def refresh_windows(base_url: str, ids: List[str]) -> None:
    """Reload pages so ones that only paint on load paint again into a connected chain."""
    for name in ids:
        rest_request(base_url, "POST", "/window/refresh", {"id": name})


def paint_windows(base_url: str, ids: List[str], enabled: bool) -> None:
    """Pause capture during GPU warm-up; resuming also invalidates static pages."""
    for name in ids:
        rest_request(base_url, "POST", "/window/paint", {"id": name, "enabled": enabled})


def wait_for_sockets(paths: List[str], timeout_sec: float) -> None:
    deadline = time.monotonic() + timeout_sec
    missing = set(paths)
    while missing and time.monotonic() < deadline:
        missing = {path for path in missing if not os.path.exists(path)}
        if missing:
            time.sleep(0.25)
    if missing:
        raise RuntimeError(f"DMA-BUF sockets did not appear: {sorted(missing)}")
