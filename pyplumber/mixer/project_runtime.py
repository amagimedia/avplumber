"""Named show projects on top of SetupRuntime: save/load JSON, apply restarts the mixer.

A project document is a mixer show (`canvas` / `sources` / `scenes` / …) plus optional
`title`. Apply validates with `config.parse`, writes `mixer.json`, and uses SetupRuntime's
prepare → stop → start pipeline. Project files live under `{media_dir}/projects/{id}.json`.
"""

from __future__ import annotations

import json
import re
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from .config import parse
from .gui.setup_runtime import SetupRuntime
from .gui.storage import write_atomic

PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
META_KEYS = frozenset({"id", "title", "updated_at"})

# Capacity profile for managed mode: NVENC defaults only. Base SetupRuntime.validate is parse();
# demos/mixer overlays measured instance limits — this path stays independent of demos/.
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


def check_project_id(project_id: str) -> str:
    if not PROJECT_ID_RE.match(project_id or ""):
        raise ValueError(
            "project id must be 1–64 characters: start with alphanumeric, then alnum, '.', '_' or '-'")
    return project_id


def show_from_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Strip project meta; remaining keys are the mixer show."""
    return {k: v for k, v in doc.items() if k not in META_KEYS}


def validate_show(doc: dict[str, Any]) -> dict[str, Any]:
    """Return the show dict after `parse`; raises ConfigError / ValueError."""
    show = show_from_document(doc)
    parse(show)
    return show


class ProjectSetupRuntime(SetupRuntime):
    """SetupRuntime that exposes a projects directory and tracks which project is on air."""

    def __init__(self, media_dir, bridge, *, profile=None, mixer_args=(), browser_url="http://127.0.0.1:9009",
                 janus_api=None, mixer_command=None, instance_type="managed"):
        media = Path(media_dir).resolve()
        media.mkdir(parents=True, exist_ok=True)
        (media / "projects").mkdir(parents=True, exist_ok=True)
        super().__init__(
            media, media / "active.json", bridge, profile or DEFAULT_PROFILE, mixer_args,
            browser_url, janus_api, instance_type=instance_type, mixer_command=mixer_command,
            config_name="mixer.json")
        self.active_project_id: str | None = None
        self.phase_started_at = int(time.time() * 1000)
        if self.recipe_path.exists():
            with suppress(OSError, ValueError, json.JSONDecodeError, TypeError):
                stored = json.loads(self.recipe_path.read_text())
                self.active_project_id = stored.get("id")
                if isinstance(stored.get("setup"), dict):
                    self.settings = self.normalize_settings(stored.get("setup"))

    def projects_dir(self) -> Path:
        return self.media_dir / "projects"

    def project_path(self, project_id: str) -> Path:
        return self.projects_dir() / f"{check_project_id(project_id)}.json"

    def list_projects(self) -> list[dict[str, Any]]:
        rows = []
        for path in sorted(self.projects_dir().glob("*.json")):
            with suppress(OSError, ValueError, json.JSONDecodeError, TypeError):
                doc = json.loads(path.read_text())
                rows.append({
                    "id": doc.get("id") or path.stem,
                    "title": doc.get("title") or doc.get("id") or path.stem,
                    "updated_at": doc.get("updated_at") or int(path.stat().st_mtime * 1000),
                })
        return rows

    def get_project(self, project_id: str) -> dict[str, Any]:
        path = self.project_path(project_id)
        if not path.exists():
            raise FileNotFoundError(project_id)
        doc = json.loads(path.read_text())
        doc.setdefault("id", project_id)
        return doc

    def put_project(self, project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        check_project_id(project_id)
        if body.get("id") not in (None, project_id):
            raise ValueError("body.id must match the path id")
        show = validate_show(body)
        now = int(time.time() * 1000)
        doc = {
            "id": project_id,
            "title": body.get("title") or project_id,
            "updated_at": now,
            **show,
        }
        write_atomic(self.project_path(project_id), json.dumps(doc, indent=2) + "\n")
        return doc

    def delete_project(self, project_id: str) -> None:
        path = self.project_path(project_id)
        if not path.exists():
            raise FileNotFoundError(project_id)
        if project_id == self.active_project_id and self.phase == "running":
            raise RuntimeError("cannot delete the project that is on air; apply another project first")
        path.unlink()

    def _status(self, phase, message):
        super()._status(phase, message)
        self.phase_started_at = int(time.time() * 1000)

    def status(self) -> dict[str, Any]:
        base = super().status()
        base.update(
            active_project_id=self.active_project_id,
            phase_started_at=self.phase_started_at,
        )
        return base

    def make_recipe(self, settings):
        show = validate_show(settings)
        meta = {k: settings[k] for k in ("id", "title") if k in settings and settings[k]}
        return {**meta, **show}

    def plan(self, recipe):
        show = show_from_document(recipe)
        parse(show)
        return show, [], {}

    def prepare(self, recipe, progress) -> Path:
        show, _, _ = self.plan(recipe)
        write_atomic(self.config_path, json.dumps(show, indent=2) + "\n")
        progress(1, 1)
        return self.config_path

    def apply(self, settings=None):
        # SetupRuntime sets phase="preparing" under the lock without _status(); stamp the clock here.
        self.phase_started_at = int(time.time() * 1000)
        return super().apply(settings)

    def apply_project(self, project_id: str) -> dict[str, Any]:
        doc = self.get_project(project_id)
        validate_show(doc)
        # Persist id/title on the recipe so resume() knows which project is active.
        recipe = {"id": project_id, "title": doc.get("title") or project_id, **show_from_document(doc)}
        self.active_project_id = project_id
        self.apply(recipe)
        return self.status()

    def starting_reason(self) -> str | None:
        """None while mixer routes may run; otherwise a short reason for 503 engine_not_ready."""
        with self.lock:
            if self.phase == "running" and self.process is not None and self.process.poll() is None:
                return None
            if self.phase == "idle" and self.process is None:
                return self.message or "No project applied yet"
            return self.message or f"Mixer {self.phase}"


class FakeProjectRuntime:
    """In-memory projects + instant apply for `python -m pyplumber.rest --fake` and OpenAPI export."""

    def __init__(self):
        self._projects: dict[str, dict[str, Any]] = {}
        self.phase = "idle"
        self.message = "Choose a project and apply to start the mixer."
        self.revision = 1
        self.active_project_id: str | None = None
        self.phase_started_at = int(time.time() * 1000)
        self.settings = None
        seed = {
            "id": "demo",
            "title": "Demo",
            "updated_at": self.phase_started_at,
            "canvas": {"width": 1920, "height": 1080, "fps": 30, "working_format": "nv12"},
            "sources": [{"id": "cam1", "kind": "video", "path": "/tmp/cam1.mp4"}],
            "scenes": [{
                "id": "cam1_full",
                "items": [{"source": "cam1", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}, "fit": "cover"}],
            }],
            "renditions": [{
                "id": "program", "target": "janus", "port": 5004,
                "codec": "h264_nvenc", "profile": "baseline", "preset": "p7", "bitrate_kbps": 6000,
            }],
            "initial_scene": "cam1_full",
        }
        self._projects["demo"] = seed
        # Pretend demo is already on air so --fake still answers /mixer without an Apply first.
        self.active_project_id = "demo"
        self.phase = "running"
        self.message = "Mixer ready."

    def list_projects(self) -> list[dict[str, Any]]:
        return [{"id": p["id"], "title": p.get("title") or p["id"], "updated_at": p.get("updated_at", 0)}
                for p in sorted(self._projects.values(), key=lambda d: d["id"])]

    def get_project(self, project_id: str) -> dict[str, Any]:
        check_project_id(project_id)
        if project_id not in self._projects:
            raise FileNotFoundError(project_id)
        return dict(self._projects[project_id])

    def put_project(self, project_id: str, body: dict[str, Any]) -> dict[str, Any]:
        check_project_id(project_id)
        if body.get("id") not in (None, project_id):
            raise ValueError("body.id must match the path id")
        validate_show(body)
        now = int(time.time() * 1000)
        doc = {"id": project_id, "title": body.get("title") or project_id, "updated_at": now,
               **show_from_document(body)}
        self._projects[project_id] = doc
        return dict(doc)

    def delete_project(self, project_id: str) -> None:
        check_project_id(project_id)
        if project_id not in self._projects:
            raise FileNotFoundError(project_id)
        if project_id == self.active_project_id and self.phase == "running":
            raise RuntimeError("cannot delete the project that is on air; apply another project first")
        del self._projects[project_id]

    def status(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "message": self.message,
            "revision": self.revision,
            "active_project_id": self.active_project_id,
            "phase_started_at": self.phase_started_at,
            "settings": self.settings,
            "instance_type": "fake",
            "profile": DEFAULT_PROFILE,
            "aux_buses": [],
            "janus_api": False,
            "scene_edits": {},
        }

    def apply_project(self, project_id: str) -> dict[str, Any]:
        doc = self.get_project(project_id)
        validate_show(doc)
        self.active_project_id = project_id
        self.phase = "running"
        self.message = "Mixer ready."
        self.revision += 1
        self.phase_started_at = int(time.time() * 1000)
        return self.status()

    def starting_reason(self) -> str | None:
        if self.phase == "running":
            return None
        return self.message or f"Mixer {self.phase}"
