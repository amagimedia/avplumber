"""REST routes for named mixer projects: `/projects` for `pyplumber.rest.create_app`.

These routes do not talk to the engine control port. They own the show document and the
apply/restart lifecycle (`ProjectSetupRuntime` or `FakeProjectRuntime`). Mount them without
`refused_while(starting)` so clients can poll status while the mixer is coming up.
"""

from __future__ import annotations

from typing import Annotated, Any, Protocol

from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict, Field

from pyplumber.rest.errors import ApiError

from .config import ConfigError, parse
from .project_runtime import check_project_id, validate_show


class ProjectStore(Protocol):
    def list_projects(self) -> list[dict[str, Any]]: ...
    def get_project(self, project_id: str) -> dict[str, Any]: ...
    def put_project(self, project_id: str, body: dict[str, Any]) -> dict[str, Any]: ...
    def delete_project(self, project_id: str) -> None: ...
    def status(self) -> dict[str, Any]: ...
    def apply_project(self, project_id: str) -> dict[str, Any]: ...


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ProjectSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    title: str
    updated_at: int = Field(description="Unix epoch milliseconds")


class ProjectList(BaseModel):
    model_config = ConfigDict(extra="forbid")
    projects: list[ProjectSummary]


class ProjectStatus(BaseModel):
    """Apply/restart progress. Poll while phase is preparing or starting."""
    model_config = ConfigDict(extra="allow")
    phase: str = Field(description="idle | preparing | starting | running | error")
    message: str
    revision: int
    active_project_id: str | None = None
    phase_started_at: int = Field(description="Unix epoch ms when the current phase began")


class ProjectDocument(BaseModel):
    """A named show: mixer config fields plus optional title. Extra keys are show fields; `parse` is authority."""
    model_config = ConfigDict(extra="allow")
    title: str | None = None
    id: str | None = None
    canvas: dict[str, Any]
    sources: list[dict[str, Any]] = Field(min_length=1)
    scenes: list[dict[str, Any]] = Field(min_length=1)


class ValidateResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool = True
    source_count: int
    scene_count: int
    initial_scene: str | None = None


ProjectId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$",
                                 description="Project id used in the path and on disk")]


def _not_found(project_id: str) -> ApiError:
    return ApiError(404, "not_found", f"No project '{project_id}'")


def _map_store_error(exc: Exception) -> None:
    if isinstance(exc, FileNotFoundError):
        raise _not_found(str(exc) or "missing") from None
    if isinstance(exc, ConfigError):
        raise ApiError(422, "invalid_request", str(exc)) from None
    if isinstance(exc, ValueError):
        raise ApiError(422, "invalid_request", str(exc)) from None
    if isinstance(exc, RuntimeError):
        raise ApiError(409, "conflict", str(exc)) from None
    raise exc


def projects_router(store: ProjectStore) -> APIRouter:
    router = APIRouter(prefix="/projects", tags=["projects"])

    @router.get("/status", response_model=ProjectStatus)
    def project_status():
        """Whether a project is idle, applying, on air, or failed."""
        return store.status()

    @router.get("", response_model=ProjectList)
    def list_projects():
        return {"projects": store.list_projects()}

    @router.get("/{project_id}", response_model=dict)
    def get_project(project_id: ProjectId):
        try:
            return store.get_project(project_id)
        except Exception as exc:
            _map_store_error(exc)

    @router.put("/{project_id}", response_model=dict)
    def put_project(project_id: ProjectId, body: ProjectDocument):
        """Create or replace a project document without restarting the mixer."""
        try:
            check_project_id(project_id)
            return store.put_project(project_id, body.model_dump(exclude_none=True))
        except Exception as exc:
            _map_store_error(exc)

    @router.delete("/{project_id}", status_code=204, response_class=Response)
    def delete_project(project_id: ProjectId):
        try:
            store.delete_project(project_id)
        except Exception as exc:
            _map_store_error(exc)
        return Response(status_code=204)

    @router.post("/{project_id}/apply", status_code=202, response_model=ProjectStatus)
    def apply_project(project_id: ProjectId):
        """Validate the saved project, stop the running show if any, and start it. Returns 202 with
        the current status; poll GET /projects/status until phase is running or error."""
        try:
            return store.apply_project(project_id)
        except Exception as exc:
            _map_store_error(exc)

    @router.post("/validate", response_model=ValidateResult)
    def validate_project(body: ProjectDocument):
        """Dry-run parse of a project body; does not write or restart."""
        try:
            show = validate_show(body.model_dump(exclude_none=True))
            cfg = parse(show)
            return {
                "ok": True,
                "source_count": len(cfg.sources),
                "scene_count": len(cfg.scenes),
                "initial_scene": cfg.initial_scene,
            }
        except Exception as exc:
            _map_store_error(exc)

    return router
