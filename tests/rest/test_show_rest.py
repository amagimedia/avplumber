"""Show REST: validate / apply / status over FakeManagedRuntime (no project catalog)."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from pyplumber.mixer.managed_runtime import (
    BROWSER_PLACEHOLDER_URL,
    FakeManagedRuntime,
    ManagedSetupRuntime,
    prepare_show,
)
from pyplumber.mixer.rest import ClientBridge, mixer_router
from pyplumber.mixer.show_rest import show_router
from pyplumber.rest import create_app
from pyplumber.rest.fake import FakeEngine

MIN_SHOW = {
    "title": "Blank",
    "id": "blank",
    "canvas": {"width": 1920, "height": 1080, "fps": 30, "working_format": "nv12"},
    "sources": [{"id": "cam0", "kind": "video", "path": "/tmp/cam0.mp4"}],
    "scenes": [{
        "id": "cam0_full",
        "items": [{"source": "cam0", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}, "fit": "cover"}],
    }],
    "renditions": [{
        "id": "program", "target": "janus", "port": 5004,
        "codec": "h264_nvenc", "profile": "baseline", "preset": "p7", "bitrate_kbps": 6000,
    }],
    "initial_scene": "cam0_full",
}


@pytest.fixture
def api():
    engine = FakeEngine()
    managed = FakeManagedRuntime()
    app = create_app(
        engine,
        [mixer_router(ClientBridge(engine), starting=managed.starting_reason), show_router(managed)],
        starting=managed.starting_reason,
    )
    return TestClient(app), managed


def test_status_idle_blocks_mixer(api):
    client, _ = api
    assert client.get("/api/v1/mixer/status").status_code == 503
    status = client.get("/api/v1/show/status").json()
    assert status["phase"] == "idle"
    assert status["show_id"] is None


def test_validate_apply_status(api):
    client, managed = api
    assert client.post("/api/v1/show/validate", json=MIN_SHOW).json()["ok"] is True
    applied = client.post("/api/v1/show/apply", json=MIN_SHOW)
    assert applied.status_code == 202, applied.text
    status = client.get("/api/v1/show/status").json()
    assert status["phase"] == "running"
    assert status["show_id"] == "blank"
    assert status["phase_started_at"] > 0
    assert client.get("/api/v1/mixer/status").status_code == 200
    assert managed.show_id == "blank"
    thumbs = [b for b in prepare_show(MIN_SHOW).get("aux_buses", [])
              if (b.get("layout") or {}).get("preset") == "source_thumbnails"]
    assert thumbs and thumbs[0]["id"] == "thumbnails1"


def test_validate_rejects_bad_show(api):
    client, _ = api
    bad = {**MIN_SHOW, "sources": []}
    assert client.post("/api/v1/show/validate", json=bad).status_code == 422


def test_prepare_rewrites_about_blank_browser_urls():
    doc = {
        **MIN_SHOW,
        "sources": [{
            "id": "browser0", "kind": "browser", "url": "about:blank",
            "width": 1920, "height": 1080, "color": "sdr", "independent": True,
        }],
        "scenes": [{
            "id": "browser0_full",
            "items": [{"source": "browser0", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}, "fit": "cover"}],
        }],
        "initial_scene": "browser0_full",
    }
    show = prepare_show(doc)
    assert show["sources"][0]["url"] == BROWSER_PLACEHOLDER_URL
    assert show["sources"][0]["url"].startswith("data:text/html")


def test_managed_setup_runtime_persists(tmp_path):
    class _Bridge:
        port = 7777

        def command(self, line, timeout=None):
            raise RuntimeError("no engine")

    runtime = ManagedSetupRuntime(tmp_path, _Bridge())
    recipe = runtime.make_recipe(MIN_SHOW)
    planned, _, _ = runtime.plan(recipe)
    assert "id" not in planned
    runtime.prepare(recipe, progress=lambda *_: None)
    written = json.loads((tmp_path / "mixer.json").read_text())
    assert written["sources"][0]["id"] == "cam0"
    assert "title" not in written
