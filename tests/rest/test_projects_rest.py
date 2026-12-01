"""Projects REST: save / validate / apply / status over FakeProjectRuntime."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pyplumber.mixer.project_runtime import FakeProjectRuntime, ProjectSetupRuntime, validate_show
from pyplumber.mixer.projects_rest import projects_router
from pyplumber.mixer.rest import ClientBridge, mixer_router
from pyplumber.rest import create_app
from pyplumber.rest.fake import FakeEngine

MIN_SHOW = {
    "title": "Blank",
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
    projects = FakeProjectRuntime()
    # Start idle so Apply and mixer gating are testable.
    projects.phase = "idle"
    projects.message = "Choose a project and apply to start the mixer."
    projects.active_project_id = None
    app = create_app(
        engine,
        [mixer_router(ClientBridge(engine), starting=projects.starting_reason), projects_router(projects)],
        starting=projects.starting_reason,
    )
    return TestClient(app), projects


def test_list_and_get_seed_project(api):
    client, _ = api
    listed = client.get("/api/v1/projects").json()
    assert any(p["id"] == "demo" for p in listed["projects"])
    demo = client.get("/api/v1/projects/demo").json()
    assert demo["id"] == "demo"
    assert demo["sources"]


def test_put_validate_apply_status(api):
    client, projects = api
    assert client.get("/api/v1/mixer/status").status_code == 503
    put = client.put("/api/v1/projects/blank", json=MIN_SHOW)
    assert put.status_code == 200, put.text
    assert put.json()["id"] == "blank"
    assert client.post("/api/v1/projects/validate", json=MIN_SHOW).json()["ok"] is True
    applied = client.post("/api/v1/projects/blank/apply")
    assert applied.status_code == 202, applied.text
    status = client.get("/api/v1/projects/status").json()
    assert status["phase"] == "running"
    assert status["active_project_id"] == "blank"
    assert status["phase_started_at"] > 0
    assert client.get("/api/v1/mixer/status").status_code == 200
    assert projects.active_project_id == "blank"


def test_put_rejects_bad_show(api):
    client, _ = api
    bad = {**MIN_SHOW, "sources": []}
    assert client.put("/api/v1/projects/bad", json=bad).status_code == 422


def test_delete_active_project_conflicts(api):
    client, _ = api
    client.put("/api/v1/projects/blank", json=MIN_SHOW)
    client.post("/api/v1/projects/blank/apply")
    assert client.delete("/api/v1/projects/blank").status_code == 409


def test_delete_missing(api):
    client, _ = api
    assert client.delete("/api/v1/projects/nope").status_code == 404


def test_project_setup_runtime_persists(tmp_path):
    class _Bridge:
        port = 7777

        def command(self, line, timeout=None):
            raise RuntimeError("no engine")

    runtime = ProjectSetupRuntime(tmp_path, _Bridge())
    doc = runtime.put_project("blank", MIN_SHOW)
    assert (tmp_path / "projects" / "blank.json").exists()
    assert runtime.get_project("blank")["title"] == "Blank"
    show = validate_show(doc)
    assert "title" not in show
    assert show["sources"][0]["id"] == "cam0"
    recipe = runtime.make_recipe({"id": "blank", "title": "Blank", **show})
    planned, _, _ = runtime.plan(recipe)
    assert "id" not in planned
    runtime.prepare(recipe, progress=lambda *_: None)
    written = json.loads((tmp_path / "mixer.json").read_text())
    assert written["sources"][0]["id"] == "cam0"
    assert "title" not in written
