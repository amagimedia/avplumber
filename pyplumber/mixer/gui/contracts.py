"""Structural interfaces for applications embedding the shared mixer GUI.

Applications implement these methods without inheriting from the demo or from
SetupRuntime. Input discovery, credentials and preparation stay in the caller.
"""
from typing import Any, Protocol


class GpuTelemetry(Protocol):
    def snapshot(self) -> list[dict[str, Any]]:
        """Return the shared GPU/NVENC sample used by /api/state."""
        ...


class SetupController(Protocol):
    def page(self) -> bytes:
        """Return the application's setup HTML."""
        ...

    def status(self) -> dict[str, Any]:
        """Include phase, message and revision; idle/starting gate mixer polling."""
        ...

    def apply(self, settings: dict[str, Any] | None = None) -> None:
        """Validate application settings and schedule their application; None: the saved setup again."""
        ...

    def edit_scene(self, scene_id: str, flatten: bool | None = None, add: dict[str, Any] | None = None,
                   remove: str | None = None) -> Any:
        """Apply an operator's edit of a scene to the running show live (mixer.scene_edit), then keep
        it with the saved setup; raise ValueError with the reason when it cannot be live, keeping
        nothing. Return {"scene", "edits", "applied", "warnings"}."""
        ...

    def remember_aux(self, bus_id: str | None, fields: dict[str, Any]) -> None:
        """Persist an accepted AUX change, or do nothing if persistence is unneeded."""
        ...

    def source_banks(self) -> list[list[str | None]] | None:
        """The persisted source banks, None before any were saved."""
        ...

    def remember_banks(self, banks: list[list[str | None]]) -> None:
        """Persist the source banks with the show's settings."""
        ...
