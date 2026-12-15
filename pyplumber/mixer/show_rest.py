"""REST routes for applying a mixer show document: `/show` for `pyplumber.rest.create_app`.

These routes do not talk to the engine control port and do not own a project catalog.
The client (e.g. avplumber-qt) stores show JSON on disk; the gateway only validates and
restarts the child mixer through `ManagedSetupRuntime` / `FakeManagedRuntime`.
"""

from __future__ import annotations

from typing import Any, Protocol

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from pyplumber.rest.errors import ApiError

from .config import ConfigError, parse
from .managed_runtime import prepare_show


class ShowController(Protocol):
    def status(self) -> dict[str, Any]: ...
    def apply_show(self, body: dict[str, Any]) -> dict[str, Any]: ...


class ShowStatus(BaseModel):
    """Apply/restart progress. Poll while phase is preparing or starting."""
    model_config = ConfigDict(extra="allow")
    phase: str = Field(description="idle | preparing | starting | running | error")
    message: str
    revision: int
    show_id: str | None = Field(None, description="Optional id from the last applied show body")
    phase_started_at: int = Field(description="Unix epoch ms when the current phase began")


class ShowDocument(BaseModel):
    """A mixer show. Extra keys are show fields; `parse` is authority. Optional id/title are labels only."""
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


def _map_error(exc: Exception) -> None:
    if isinstance(exc, ConfigError):
        raise ApiError(422, "invalid_request", str(exc)) from None
    if isinstance(exc, ValueError):
        raise ApiError(422, "invalid_request", str(exc)) from None
    if isinstance(exc, RuntimeError):
        raise ApiError(409, "conflict", str(exc)) from None
    raise exc


def show_router(controller: ShowController) -> APIRouter:
    router = APIRouter(prefix="/show", tags=["show"])

    @router.get("/status", response_model=ShowStatus)
    def show_status():
        """Whether the managed mixer is idle, applying, on air, or failed."""
        return controller.status()

    @router.post("/apply", status_code=202, response_model=ShowStatus)
    def apply_show(body: ShowDocument):
        """Validate the show body, stop the running mixer if any, and start it. Returns 202; poll
        GET /show/status until phase is running or error."""
        try:
            return controller.apply_show(body.model_dump(exclude_none=True))
        except Exception as exc:
            _map_error(exc)

    @router.post("/validate", response_model=ValidateResult)
    def validate_show_body(body: ShowDocument):
        """Dry-run parse of a show body; does not write or restart."""
        try:
            show = prepare_show(body.model_dump(exclude_none=True))
            cfg = parse(show)
            return {
                "ok": True,
                "source_count": len(cfg.sources),
                "scene_count": len(cfg.scenes),
                "initial_scene": cfg.initial_scene,
            }
        except Exception as exc:
            _map_error(exc)

    return router
