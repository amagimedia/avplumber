"""Managed mixer runtime: apply a show JSON and own the child process.

No project catalog — clients keep show files on disk. This module only prepares a show
(thumbnails, browser stubs, placeholder clip) and restarts via SetupRuntime.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from .config import parse
from .gui.setup_runtime import SetupRuntime
from .gui.storage import write_atomic

log = logging.getLogger(__name__)

META_KEYS = frozenset({"id", "title", "updated_at"})
VIDEO_PLACEHOLDER_NAME = "placeholder.mp4"
VIDEO_PLACEHOLDER_REL = Path("pending") / VIDEO_PLACEHOLDER_NAME
BROWSER_PLACEHOLDER_URL = (
    "data:text/html;base64,"
    "PGh0bWw+PGJvZHkgc3R5bGU9Im1hcmdpbjowO2JhY2tncm91bmQ6IzExMSI+PC9ib2R5PjwvaHRtbD4="
)

DEFAULT_PROFILE: dict[str, Any] = {
    "nvenc": {
        "budget_pct": 100,
        "max_outputs": 32,
        "pct_per_fps": {
            "h264": {"p1": 0.2, "p3": 0.22, "p5": 0.47, "p7": 0.55},
            "hevc": {"p1": 0.15, "p3": 0.3, "p5": 0.45},
        },
        "bitrate_kbps": [250, 20000],
        "defaults": {
            "sdr": {"codec": "h264_nvenc", "preset": "p7", "bitrate_kbps": 6000},
            "hdr": {"codec": "hevc_nvenc", "preset": "p3", "bitrate_kbps": 8000},
            "sdr_clean": {"codec": "h264_nvenc", "preset": "p3", "bitrate_kbps": 6000},
            "aux": {"codec": "h264_nvenc", "preset": "p1", "bitrate_kbps": 4000},
            "extra": {"codec": "h264_nvenc", "preset": "p1", "bitrate_kbps": 4000},
        },
    },
}


def show_from_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Strip client meta; remaining keys are the mixer show."""
    return {k: v for k, v in doc.items() if k not in META_KEYS}


def rewrite_browser_placeholders(show: dict[str, Any]) -> dict[str, Any]:
    """Replace about:blank browser stubs with a data: page dma-browser accepts."""
    sources = show.get("sources")
    if not isinstance(sources, list):
        return show
    rewritten = False
    out_sources = []
    for source in sources:
        if not isinstance(source, dict) or source.get("kind") != "browser":
            out_sources.append(source)
            continue
        url = source.get("url") or ""
        if url == "" or url.startswith("about:blank") or url == "about:blank":
            out_sources.append({**source, "url": BROWSER_PLACEHOLDER_URL})
            rewritten = True
        else:
            out_sources.append(source)
    if not rewritten:
        return show
    out = dict(show)
    out["sources"] = out_sources
    return out


def browser_ids(show: dict[str, Any]) -> list[str]:
    return [s["id"] for s in show.get("sources", [])
            if isinstance(s, dict) and s.get("kind") == "browser" and s.get("id")]


def check_browser_capacity(browser_url: str, show: dict[str, Any]) -> None:
    """Fail before restarting the mixer when dma-browser cannot open the show's pages."""
    needed = browser_ids(show)
    if not needed or not browser_url:
        return
    from .dmabuf_inputs import rest_request
    status = rest_request(browser_url, "GET", "/status") or {}
    max_windows = status.get("maxWindows")
    windows = {w.get("id") for w in status.get("windows", []) if w.get("id")}
    if not isinstance(max_windows, int) or max_windows < 1:
        return
    new_ids = [sid for sid in needed if sid not in windows]
    free = max_windows - len(windows)
    if len(new_ids) <= free:
        return
    raise RuntimeError(
        f"dma-browser needs {len(new_ids)} free window slot(s) for {len(needed)} browser source(s); "
        f"{free} free ({len(windows)}/{max_windows} in use). "
        f"Lower browser pads, free unused windows, or raise DMA_BROWSER_MAX_WINDOWS.")


def with_source_thumbnails(show: dict[str, Any]) -> dict[str, Any]:
    """Ensure `source_thumbnails` AUX banks exist (Sources tab / WebRTC crops)."""
    from .thumbnail import encode_options, reserve_buses

    out = dict(show)
    out["aux_buses"] = reserve_buses(out, 0, encode_options(True))
    return out


def prepare_show(doc: dict[str, Any]) -> dict[str, Any]:
    """Strip meta, rewrite browser stubs, reserve thumbnail banks, parse; returns the show."""
    show = with_source_thumbnails(rewrite_browser_placeholders(show_from_document(doc)))
    parse(show)
    return show


def pending_media_root(media_dir: Path) -> Path:
    media_dir = Path(media_dir).resolve()
    if media_dir.name == "managed":
        return media_dir.parent
    return media_dir


def video_placeholder_path(media_dir: Path) -> Path:
    return pending_media_root(media_dir) / VIDEO_PLACEHOLDER_REL


def ensure_video_placeholder(media_dir: Path) -> Path | None:
    """Create a short noise+beep H.264 clip under pending/ if missing."""
    path = video_placeholder_path(media_dir)
    if path.exists() and path.stat().st_size > 0:
        return path
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        log.warning("ffmpeg not found; cannot create video placeholder at %s", path)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.mp4")
    encoders = (
        ["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-preset", "p4", "-b:v", "1M"],
        ["-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-q:v", "5"],
    )
    lavfi_v = "nullsrc=size=1280x720:rate=30,geq=random(1)*255:128:128"
    lavfi_a = "sine=frequency=1000:sample_rate=48000"
    last_err = ""
    for venc in encoders:
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", lavfi_v,
            "-f", "lavfi", "-i", lavfi_a,
            "-t", "5", "-shortest",
            *venc,
            "-c:a", "aac", "-b:a", "128k",
            str(tmp),
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            tmp.replace(path)
            log.info("Created video placeholder %s", path)
            return path
        except (OSError, subprocess.CalledProcessError) as exc:
            last_err = str(exc)
            with suppress(OSError):
                tmp.unlink()
            if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
                last_err = exc.stderr.strip() or last_err
    log.warning("Could not create video placeholder at %s: %s", path, last_err)
    return None


class ManagedSetupRuntime(SetupRuntime):
    """SetupRuntime that applies client-supplied show JSON (no on-disk project catalog)."""

    def __init__(self, media_dir, bridge, *, profile=None, mixer_args=(), browser_url="http://127.0.0.1:9009",
                 janus_api=None, mixer_command=None, instance_type="managed"):
        media = Path(media_dir).resolve()
        media.mkdir(parents=True, exist_ok=True)
        ensure_video_placeholder(media)
        super().__init__(
            media, media / "active.json", bridge, profile or DEFAULT_PROFILE, mixer_args,
            browser_url, janus_api, instance_type=instance_type, mixer_command=mixer_command,
            config_name="mixer.json")
        self.show_id: str | None = None
        self.phase_started_at = int(time.time() * 1000)
        if self.recipe_path.exists():
            with suppress(OSError, ValueError, json.JSONDecodeError, TypeError):
                stored = json.loads(self.recipe_path.read_text())
                self.show_id = stored.get("id") if isinstance(stored.get("id"), str) else None
                if isinstance(stored.get("setup"), dict):
                    self.settings = self.normalize_settings(stored.get("setup"))

    def _status(self, phase, message):
        super()._status(phase, message)
        self.phase_started_at = int(time.time() * 1000)

    def status(self) -> dict[str, Any]:
        base = super().status()
        base.update(
            show_id=self.show_id,
            phase_started_at=self.phase_started_at,
        )
        return base

    def make_recipe(self, settings):
        show = prepare_show(settings)
        meta = {k: settings[k] for k in ("id", "title") if k in settings and settings[k]}
        return {**meta, **show}

    def plan(self, recipe):
        show = rewrite_browser_placeholders(show_from_document(recipe))
        parse(show)
        return show, [], {}

    def _validate_capacity(self, show, settings=None):
        super()._validate_capacity(show, settings)
        check_browser_capacity(self.browser_url, show)

    def prepare(self, recipe, progress) -> Path:
        show, _, _ = self.plan(recipe)
        check_browser_capacity(self.browser_url, show)
        write_atomic(self.config_path, json.dumps(show, indent=2) + "\n")
        progress(1, 1)
        return self.config_path

    def apply(self, settings=None):
        self.phase_started_at = int(time.time() * 1000)
        return super().apply(settings)

    def apply_show(self, body: dict[str, Any]) -> dict[str, Any]:
        show = prepare_show(body)
        check_browser_capacity(self.browser_url, show)
        show_id = body.get("id") if isinstance(body.get("id"), str) else None
        recipe = {**({k: body[k] for k in ("id", "title") if k in body and body[k]}), **show}
        self.show_id = show_id
        self.apply(recipe)
        return self.status()

    def starting_reason(self) -> str | None:
        with self.lock:
            if self.phase == "running" and self.process is not None and self.process.poll() is None:
                return None
            if self.phase == "idle" and self.process is None:
                return self.message or "No show applied yet"
            return self.message or f"Mixer {self.phase}"


class FakeManagedRuntime:
    """In-memory apply for `python -m pyplumber.rest --fake` and OpenAPI export."""

    def __init__(self):
        self.phase = "idle"
        self.message = "POST /show/apply with a show document to start."
        self.revision = 1
        self.show_id: str | None = None
        self.phase_started_at = int(time.time() * 1000)
        self.settings = None

    def status(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "message": self.message,
            "revision": self.revision,
            "show_id": self.show_id,
            "phase_started_at": self.phase_started_at,
            "settings": self.settings,
            "instance_type": "fake",
            "profile": DEFAULT_PROFILE,
            "aux_buses": [],
            "janus_api": False,
            "scene_edits": {},
        }

    def apply_show(self, body: dict[str, Any]) -> dict[str, Any]:
        prepare_show(body)
        self.show_id = body.get("id") if isinstance(body.get("id"), str) else None
        self.phase = "running"
        self.message = "Mixer ready."
        self.revision += 1
        self.phase_started_at = int(time.time() * 1000)
        return self.status()

    def starting_reason(self) -> str | None:
        if self.phase == "running":
            return None
        return self.message or f"Mixer {self.phase}"
