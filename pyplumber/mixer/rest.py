"""The mixer's REST routes: `/mixer` for `pyplumber.rest.create_app`.

Each route is one of the mixer's control commands (`mixer.*`) with a typed request. They go
through a `MixerBridge`, so a gateway that shares the control page's bridge also shares its
ordering of takes and its cached state. Requests are strict: a field the model does not name is
refused, never passed on.
"""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any, Callable, Literal

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyplumber.composition.motion import FADE_CURVES, MOVE_UNMATCHED
from pyplumber.rest.client import ControlClient
from pyplumber.rest.errors import ApiError, Starting, refused_while

from .audio_gain import DB_MAX, DB_MIN
from .audio_processors import DUCKER_RANGES
from .config import ALPHA_MODES, MAX_KEY_FADE_SECONDS
from .dsk import GEOMETRY as DSK_GEOMETRY
from .gui.bridge import SOURCE_COMMAND_TIMEOUT_S, MixerBridge
from .scene_edits import CUSTOM as SCENE_EDIT_CUSTOM, PLACES as SCENE_EDIT_PLACES

log = logging.getLogger(__name__)

Curve = Literal[FADE_CURVES]   # a tuple subscript: Literal["linear", "ease-in", ...]
Unmatched = Literal[MOVE_UNMATCHED]
Scene = Annotated[str, Field(min_length=1, description="A scene id, one of `GET /mixer/scenes`")]
Color = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$", description="Opaque RGB, `#RRGGBB`")]
Seconds = Annotated[float, Field(gt=0)]
KeyFadeSeconds = Annotated[float, Field(ge=0, le=MAX_KEY_FADE_SECONDS, description="0 cuts")]
ShowTick = Annotated[int, Field(description="Reach Program no earlier than this show tick (two hosts, one frame); "
                                            "the engine needs AVP_CLOCK_ORIGIN=tai")]


class ClientBridge(MixerBridge):
    """A bridge whose commands go to `client` instead of a control connection of its own: the fake
    engine (`pyplumber.rest.fake`) and tests. Ordering of takes and state caching are MixerBridge's."""

    def __init__(self, client: ControlClient, mixer: str = "mixer", timeout: float = 10.0):
        # MixerBridge.__init__ opens connections and starts their event loop; none is needed here.
        self.mixer, self.timeout, self.transition, self._client = mixer, timeout, None, client
        self._init_sharing()

    def command(self, line: str, timeout: float | None = None) -> str | None:
        return self._client.command(line, timeout)

    def source_command(self, line: str) -> str | None:
        return self._client.command(line, SOURCE_COMMAND_TIMEOUT_S)


class Request(BaseModel):
    # strict: "1" is not a number and true is not 1, as the mixer's own checks have it.
    model_config = ConfigDict(extra="forbid", strict=True)


class Reply(BaseModel):
    """The fields a client can rely on; the mixer reports more (timing, telemetry), passed through."""
    model_config = ConfigDict(extra="allow")


# --- Program and Preview ---

class Lever(Reply):
    position: float
    engaged: bool


class Status(Reply):
    pgm_scene: str
    pvw_scene: str = Field(description="Shown to the operator; after a take, the scene that left Program")
    pvw_slot_scene: str = Field("", description="Loaded in the Preview slot, so a take of it is instant; empty while cold")
    transition: Literal["idle", "cut", "crossfade", "wipe", "move"]
    transition_on_air: bool | None = None
    transition_progress: float | None = None
    transition_paused: bool | None = None
    transition_manual: bool | None = Field(None, description="The lever runs the transition")
    transition_duration_ms: int | None = None
    lever: Lever | None = None
    now_pts_ms: int | None = Field(None, description="The engine's wallclock now, in ms: the clock `at_ms` of "
                                                     "`POST /mixer/sources/{id}/resume_at` is on")


class StartupWarmUp(Reply):
    missed_deadlines: int
    output_drops: int


class StartupCounters(StartupWarmUp):
    frames: int


class Startup(Reply):
    """How going on air went. Registered after the show is released; 404 `not_available` before that
    or without a mixer application. `released_at` is the on-air moment (Unix seconds); on-air
    compositor counters start from zero after that."""
    settled: bool = Field(description="False when the stable window never completed before the timeout")
    reason: str = Field("", description="What kept the window from settling; empty when settled")
    waited_sec: float
    outputs: int = Field(description="Janus (or held) outputs released together")
    warm_up: StartupWarmUp = Field(description="Totals discarded by the counter reset at release")
    counters: dict[str, StartupCounters] = Field(default_factory=dict,
                                                 description="Per compositor at release, before reset")
    stable_sec: float
    timeout_sec: float
    released_at: float = Field(description="Unix time when outputs were released")
    browser_windows: dict[str, Any] | None = Field(
        None, description="dma-browser window stats at release, when the show has browser sources")


class Scenes(BaseModel):
    scenes: list[str]


class Preview(Request):
    scene: Scene


class Zoom(Request):
    """Glide one person's layer from Program's framing to the scene's instead of cutting, when both
    scenes draw one layer of the same source; otherwise the cut is plain and the status `zoom` says why."""
    duration_sec: float = Field(ge=0.1, le=10)
    curve: Curve = "ease-in-out"


class Cut(Request):
    type: Literal["cut"]
    scene: Scene
    zoom: Zoom | None = None
    at_show_tick: ShowTick | None = None


class Fade(Request):
    type: Literal["fade"]
    scene: Scene
    duration_sec: Seconds | None = Field(None, description="Default 1")
    curve: Curve | None = Field(None, description="Default linear")
    color: Color | None = Field(None, description="Dip through this colour instead of mixing")
    at_show_tick: ShowTick | None = None


class Wipe(Request):
    type: Literal["wipe"]
    scene: Scene
    wipe_file: str = Field(min_length=1, description="The clip's path on the engine's host; the show's are in the settings' `wipes`")
    duration_sec: Seconds | None = Field(None, description="Default: the clip's length")


class Move(Request):
    """Layers of a source in both scenes glide from Program's placement to the scene's; it fades
    when it cannot glide, and the status `move` says why."""
    type: Literal["move"]
    scene: Scene
    duration_sec: Seconds | None = Field(None, description="Default 1")
    curve: Curve | None = Field(None, description="Default linear")
    unmatched: Unmatched | None = Field(None, description="What sources in only one scene do; default fade")
    at_show_tick: ShowTick | None = None


Take = Annotated[Cut | Fade | Wipe | Move, Field(discriminator="type")]


class TakeResult(BaseModel):
    superseded: bool = Field(description="A newer take arrived before this one reached the mixer, which took that one instead")


class LeverPosition(Request):
    """The lever arm (T-bar). From the end it rests at it mixes to Preview, the other end completes,
    its start cancels. Positions sent faster than the mixer takes them collapse to the newest."""
    position: float = Field(ge=0, le=1)
    duration_sec: Seconds | None = Field(None, description="The mix's length, for AUTO to run it on from the lever")
    curve: Curve | None = None
    color: Color | None = None
    wipe_file: str | None = Field(None, description="Wipe with this cached clip instead of mixing, its frame following the lever")
    move: bool | None = Field(None, description="The lever's take is a move")
    unmatched: Unmatched | None = None
    t_ms: float | None = Field(None, description="When the controller sampled the position, on its own clock: paces positions against network jitter")
    seq: int | None = Field(None, description="Numbered per `client`; a position older than one already received is dropped")
    client: str | None = None


# --- Keys (DSK) and fade to black ---

class Key(Reply):
    id: str
    source: str
    on: bool
    rate: float | None = Field(description="The key's own fade length, null while it follows `all_rate`")
    all_rate: float


class Keys(BaseModel):
    keys: list[Key]


class KeyChange(Request):
    """Put the key on or off air (`on`, over `fade_seconds`), set its own rate (`rate`; null: it
    follows the rate of all keys again), or change what it draws (`source`, `swap`, `label`, and
    the same geometry fields as a scene item: `dst` / `position`+`scale`, `fit`, `crop`, `pad`,
    `rotation`, `pivot`, `flip_h`/`flip_v`, `opacity`, `filter`). A rate changes nothing on air.
    Geometry and source changes are not saved to the show file."""
    on: bool | None = None
    fade_seconds: KeyFadeSeconds | None = Field(None, description="Default: the key's rate, or else the rate of all keys")
    curve: Curve | None = None
    rate: KeyFadeSeconds | None = None
    source: str | None = Field(None, min_length=1, description="A source from the keyer's pool (`settings.dsk_sources`)")
    swap: Literal["ready", "cut"] | None = Field(None, description="Default ready: an on-air key keeps the old source until the new one has a frame")
    timeout_ms: float | None = Field(None, ge=0, le=5000, description="How long a ready swap may wait for a frame; default 2000")
    label: str | None = Field(None, description="Name in the Keys panel")
    dst: Any | None = None
    position: Any | None = None
    scale: Any | None = None
    fit: str | None = None
    crop: Any | None = Field(None, description="Null removes a crop")
    pad: Any | None = Field(None, description="Null removes a pad")
    rotation: float | None = None
    pivot: Any | None = None
    flip_h: bool | None = None
    flip_v: bool | None = None
    opacity: float | None = Field(None, ge=0, le=1)
    filter: str | None = None

    @model_validator(mode="after")
    def _one_change(self):
        rate = "rate" in self.model_fields_set
        on = self.on is not None
        layout = any(f in self.model_fields_set for f in ("source", "swap", "timeout_ms", "label", *DSK_GEOMETRY))
        if rate + on + layout != 1:
            raise ValueError("give exactly one of on, rate, or a source/geometry/label change")
        if rate and (self.fade_seconds is not None or self.curve is not None):
            raise ValueError("fade_seconds and curve belong to on")
        if layout and (self.fade_seconds is not None or self.curve is not None):
            raise ValueError("fade_seconds and curve belong to on")
        return self


class KeyGroupChange(Request):
    """Several keys on one program frame: `on`, `toggle` (each against what is on air), or `prepare`:
    the keys that switch with the following background takes, on the take's clock (an empty list
    clears the selection; `fade_seconds` and `curve` do not apply to it)."""
    keys: list[str]
    on: bool | None = None
    toggle: bool = False
    prepare: bool = False
    fade_seconds: KeyFadeSeconds | None = Field(None, description="Default: the rate of all keys")
    curve: Curve | None = None

    @model_validator(mode="after")
    def _one_change(self):
        if (self.on is not None) + self.toggle + self.prepare != 1:
            raise ValueError("give exactly one of on, toggle and prepare")
        if not self.prepare and not self.keys:
            raise ValueError("keys must name at least one key")
        return self


class KeyRate(Request):
    seconds: KeyFadeSeconds


class Ftb(Reply):
    on: bool


class FtbChange(Request):
    """Fade the keyed Program (not the clean feed) to black, or back."""
    on: bool | None = None
    toggle: bool = False
    fade_seconds: KeyFadeSeconds | None = Field(None, description="Default: the show's fade length")
    curve: Curve | None = None

    @model_validator(mode="after")
    def _one_change(self):
        if (self.on is not None) + self.toggle != 1:
            raise ValueError("give either on or toggle")
        return self


# --- Scene items (upstream keys) and live scene edits ---

ItemId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$",
                              description="A named item id in its scene; never `/`")]
Opacity = Annotated[float, Field(ge=0, le=1)]
AlphaModeName = Literal[ALPHA_MODES]
SceneEditPlace = Literal[tuple(SCENE_EDIT_PLACES) + (SCENE_EDIT_CUSTOM,)]


class ItemChange(Request):
    """Turn a named scene item on or off (`on`, over `fade_seconds`), set its `opacity` (0..1), or
    `reset` it to what the show describes. The state belongs to `<scene>/<item>`, so it shows alike
    on Program, Preview and AUX. `bus` (`pgm` or `pvw`) names the scene on that bus instead of the
    path's scene."""
    on: bool | None = None
    opacity: Opacity | None = None
    fade_seconds: KeyFadeSeconds | None = Field(None, description="Default: the show's key fade; 0 cuts")
    curve: Curve | None = None
    reset: bool = False
    bus: Literal["pgm", "pvw"] | None = Field(None, description="Act on the scene on this bus; omit `scene` from the command")

    @model_validator(mode="after")
    def _one_change(self):
        if self.reset:
            if self.on is not None or self.opacity is not None or self.fade_seconds is not None or self.curve is not None:
                raise ValueError("reset takes no on, opacity, fade_seconds or curve")
            return self
        if self.on is None and self.opacity is None:
            raise ValueError("give on, opacity or reset")
        if self.on is None and (self.fade_seconds is not None or self.curve is not None):
            raise ValueError("fade_seconds and curve belong to on")
        return self


class ItemResult(Reply):
    scene: str
    item: str
    key: str
    on: bool
    opacity: float
    nodes: int
    level: float | None = None
    bus: Literal["pgm", "pvw"] | None = None


class SceneKeys(Reply):
    """Every scene's named items with their live on/opacity/level. `revision` counts scene edits
    applied while the show runs."""
    revision: int
    scenes: dict[str, list[dict[str, Any]]]


class SceneEditBox(Request):
    x: int
    y: int
    w: int
    h: int


class SceneEditAdd(Request):
    source: str = Field(min_length=1, description="A scene id or a show source with alpha")
    place: SceneEditPlace = "full"
    box: SceneEditBox | None = Field(None, description="Required when `place` is `custom`")
    id: ItemId | None = None
    on: bool | None = None


class SceneEdit(Request):
    """One live change of one scene: Flatten on or off, an item added, or an item removed.
    Nothing on air is interrupted; a refusal is 409 before anything is sent. Poll
    `GET /mixer/scenes/edits/status` while `state` is `applying`."""
    flatten: bool | None = None
    add: SceneEditAdd | None = None
    remove: ItemId | None = None
    dry_run: bool = False

    @model_validator(mode="after")
    def _one_op(self):
        if sum(k in self.model_fields_set for k in ("flatten", "add", "remove")) != 1:
            raise ValueError("give exactly one of flatten, add and remove")
        return self


class SceneEditResult(Reply):
    edit: int | None = None
    scene: str
    state: str | None = None
    dry_run: bool | None = None
    changes: bool | None = None


class SceneEditStatus(Reply):
    revision: int
    busy: bool
    last: dict[str, Any] | None = None
    slots: dict[str, Any]


class AlphaMode(Request):
    mode: AlphaModeName = Field(description="How the source's colour relates to its alpha, from its next frame on")


class AlphaSources(BaseModel):
    sources: list[dict[str, Any]]


# --- AUX buses ---

class AuxBus(Reply):
    id: str
    mode: Literal["follow", "external"] = Field(
        "follow", description="`follow`: the bus draws `layout` with `scenes`, changed by `PUT …/scenes`, `…/layout` and "
                              "`…/page`. `external`: the client sets the picture with `PUT …/composition`, and those refuse")
    revision: str = Field(description="Changes with every assignment or layout change; `PUT …/scenes` names the one it edits")
    scenes: list[str | None]
    layout: dict[str, Any] = Field(description="Of an external bus: what it was built with and draws until its first composition")
    composition: dict[str, Any] | None = Field(
        None, description="External buses: the composition last set; null while the bus still draws `layout`")


class AuxBuses(BaseModel):
    buses: list[AuxBus]


class AuxChanged(Reply):
    revision: str
    scenes: list[str | None]
    layout: dict[str, Any]
    layouts: list[dict[str, Any]] = Field(description="The layouts the bus offers")


class AuxScenes(Request):
    scenes: list[Scene | None] = Field(description="Every slot's scene, by slot index, as the bus reports them; null clears one")
    expected_revision: str


class AuxLayout(Request):
    layout: dict[str, Any] = Field(description='One of the bus\'s `layouts`: `{"preset": …}` or `{"cells": […]}`')


class AuxPage(Request):
    page: int | None = Field(None, ge=0)
    step: int | None = Field(None, description="Relative, wrapping around")

    @model_validator(mode="after")
    def _one_change(self):
        if (self.page is None) == (self.step is None):
            raise ValueError("give either page or step")
        return self


class AuxComposition(Request):
    """Direct compositor composition for an AUX bus with `mode: external`."""
    composition: dict[str, Any] = Field(
        description='`{"layers":[…],"active_inputs":…}` as `node.object.set … composition` expects; both keys are required')


class AuxCompositionResult(Reply):
    bus: str
    node: str = Field(description="The bus's compositor node, as `GET /engine/nodes` names it")


# --- Sources ---

class SourceInfo(BaseModel):
    """One show pad. `url` / `loop` are present when known (settable kinds after set or from the
    show config; browser after open or navigate). Absent for VMM and for pads not yet observed."""
    id: str
    kind: str
    url: str | None = None
    loop: bool | None = None


class Sources(BaseModel):
    sources: list[SourceInfo]


class SourceSet(Request):
    """Kinds: `video`, `ndi`, `v210`, `nv12`, `p010`, `mxl`. Not `browser` or VMM (409).

    Stop the source's group, set URL and loop, restart. Raw and MXL keep the geometry and format
    they were built with. MXL needs `url` `mxl://<domain>?id=<flow>` and `loop` false. A browser
    page uses `POST …/navigate` instead.

    The engine opens the URL on its host. A mixer built with `MixerOptions.source_urls` refuses
    one outside the protocols and directories listed there (409 `engine_rejected`); include
    `"mxl"` to allow MXL reader URLs."""
    url: Annotated[str, Field(min_length=1)]
    loop: bool


class SourceSetResult(Reply):
    id: str
    url: str
    loop: bool


class SourcePrepare(Request):
    """Kinds: `video` only (needs `MixerOptions.playback_control`). Not NDI, raw, MXL, browser or VMM.

    Load a URL, pause on the cue-in frame. Answers when that frame is shown: as long as the URL
    takes to open, up to about 20 s. Other requests do not wait for it."""
    url: Annotated[str, Field(min_length=1)]
    loop: bool
    cue_in_ms: int = Field(0, ge=0, description="Seek to this offset after pause, in milliseconds")


class SourcePrepareResult(Reply):
    id: str
    url: str
    loop: bool
    cue_in_ms: int
    duration_ms: int | None = Field(None, description="ffprobe length when known; null for live / unprobeable")


class SourceMedia(Request):
    """Kinds: `video` only (needs `MixerOptions.playback_control`). Not NDI, raw, MXL, browser or VMM.

    play / pause / seek / stop / restart. Playhead stays client-estimated."""
    action: Literal["play", "pause", "seek", "stop", "restart"]
    position_ms: int | None = Field(None, ge=0, description="Required for seek; ignored otherwise")

    @model_validator(mode="after")
    def _seek_needs_position(self):
        if self.action == "seek" and self.position_ms is None:
            raise ValueError("seek needs position_ms")
        if self.action != "seek" and self.position_ms is not None:
            raise ValueError("position_ms is only valid with action seek")
        return self


class SourceMediaResult(Reply):
    id: str
    action: str
    position_ms: int | None = None


class SourceResumeAt(Request):
    """Kinds: `video` only (needs `MixerOptions.playback_control`). Not NDI, raw, MXL, browser or VMM.

    Schedule resume of the source's pause team at a time on the engine's clock."""
    at_ms: int = Field(ge=0, description="The engine's wallclock in ms: the clock of `now_pts_ms` in `GET /mixer/status`")


class SourceResumeAtResult(Reply):
    id: str
    at_ms: int


class BrowserNavigate(Request):
    """Kinds: `browser` only. Not video, NDI, raw, MXL or VMM (use `PUT …/sources/{id}` for those).

    Load a page in an existing window; size stays as the show opened it. Needs a show with
    browser sources (dma-browser); otherwise 404 `not_available`."""
    url: Annotated[str, Field(min_length=1)]


class BrowserNavigateResult(Reply):
    id: str
    url: str


class BrowserRefreshResult(Reply):
    id: str


# --- Audio ---

GainDb = Annotated[float, Field(ge=DB_MIN, le=DB_MAX)]


class Gain(BaseModel):
    id: str
    gain_db: float


class Gains(BaseModel):
    gains: list[Gain]


class GainsChange(Request):
    gains: dict[str, GainDb] = Field(min_length=1, description="Source id to its volume in dB, independent of audio-follow-video")


class Processor(Reply):
    output: str
    id: str
    enabled: bool
    gain_db: float = Field(description="The gain reduction applied now")


class Processors(BaseModel):
    processors: list[Processor]


def _ranged(name: str):
    low, high = DUCKER_RANGES[name]
    return Annotated[float | None, Field(ge=low, le=high)]


class ProcessorChange(Request):
    enabled: bool | None = None
    threshold_db: _ranged("threshold_db") = None
    depth_db: _ranged("depth_db") = None
    attack_ms: _ranged("attack_ms") = None
    hold_ms: _ranged("hold_ms") = None
    release_ms: _ranged("release_ms") = None

    @model_validator(mode="after")
    def _something(self):
        if not self.model_dump(exclude_defaults=True):
            raise ValueError("nothing to set")
        return self


def mixer_router(bridge: MixerBridge, *, on_aux_change: Callable[[str, dict], None] | None = None,
                 starting: Starting | None = None) -> APIRouter:
    """`/mixer` for the mixer `bridge` controls.

    `on_aux_change(bus, result)` is called after an accepted AUX change, for an application that
    persists them (`SetupController.remember_aux`). An exception from it is logged: the change is
    on the bus already, and the request answers with it.

    `starting`: as `create_app`'s, for an application that restarts the mixer: the routes answer
    503 `engine_not_ready` while it gives a reason.
    """
    router = APIRouter(prefix="/mixer", tags=["mixer"], dependencies=refused_while(starting))

    def send(command: str, request: Request | None = None, **fields):
        """`bridge.take` is looked up on each call: an application may have wrapped it."""
        body = request.model_dump(exclude_defaults=True, exclude={"type"}) if request else {}
        try:
            return bridge.take({"command": command, **body, **fields})
        except json.JSONDecodeError:
            raise
        except ValueError as exc:   # the mixer answered {"error": …}: an edit against a stale revision
            raise ApiError(409, "conflict", str(exc)) from None

    def ask(line: str, empty: str):
        return json.loads(bridge.command(line) or empty)

    # --- Program and Preview ---

    @router.get("/status", response_model=Status)
    def status():
        """What is on Program and Preview, and the transition on air."""
        return bridge.status()

    @router.get("/startup", response_model=Startup)
    def startup():
        """How this mixer went on air: settled or timed out, warm-up counters, release time.
        404 `not_available` while the show is still preheating or without a mixer application."""
        return ask("mixer.startup", "null")

    @router.get("/scenes", response_model=Scenes)
    def scenes():
        return {"scenes": ask(f"mixer.scenes {bridge.mixer}", "[]")}

    @router.get("/settings", response_model=dict[str, Any])
    def settings():
        """What the show fixed when it was built: canvas, sources, keys, AUX buses, wipes, outputs."""
        return bridge.settings()

    @router.put("/preview", status_code=204)
    def preview(request: Preview):
        send("preview", request)

    @router.post("/takes", response_model=TakeResult)
    def take(request: Take):
        """Take a scene to Program. Takes reach the mixer one at a time, in arrival order, and a
        newer one supersedes the one still waiting. While a transition is on air, a take acts on
        it as a vision switcher's buttons do: a cut completes it."""
        return {"superseded": send(request.type, request) is False}

    @router.post("/transition/interrupt", status_code=204)
    def interrupt():
        """Drop an armed or running transition and keep the picture on Program."""
        send("interrupt")

    @router.put("/lever", status_code=204)
    def lever(request: LeverPosition):
        send("lever", request)

    # --- Keys (DSK) and fade to black ---

    @router.get("/keys", response_model=Keys)
    def keys():
        """The downstream keys as the last program frame rendered them."""
        return {"keys": bridge.keys()["dsk"]}

    @router.patch("/keys", response_model=Keys)
    def change_keys(request: KeyGroupChange):
        return {"keys": send("dsk", request)}

    @router.put("/keys/rate", response_model=Keys)
    def set_keys_rate(request: KeyRate):
        """The fade length of every key without a rate of its own."""
        return {"keys": send("dsk", all_rate=request.seconds)}

    @router.patch("/keys/{key}", response_model=Keys)
    def change_key(key: str, request: KeyChange):
        if "rate" in request.model_fields_set:
            return {"keys": send("dsk", key=key, rate=request.rate)}   # null is a value here
        layout = any(f in request.model_fields_set for f in ("source", "swap", "timeout_ms", "label", *DSK_GEOMETRY))
        if layout:
            # exclude_unset: crop/pad null clears them; exclude_defaults would drop those Nones
            body = request.model_dump(exclude_unset=True)
            try:
                return {"keys": bridge.take({"command": "dsk", **body, "key": key})}
            except json.JSONDecodeError:
                raise
            except ValueError as exc:
                raise ApiError(409, "conflict", str(exc)) from None
        return {"keys": send("dsk", request, key=key)}

    @router.get("/ftb", response_model=Ftb)
    def ftb():
        return bridge.keys()["ftb"]

    @router.put("/ftb", response_model=Ftb)
    def change_ftb(request: FtbChange):
        return send("ftb", request)

    # --- Scene items and live scene edits ---

    @router.get("/scene-keys", response_model=SceneKeys)
    def scene_keys():
        """Named scene items (upstream keys) with their live on/opacity/level per scene."""
        return ask("mixer.scene_keys_status", '{"revision":0,"scenes":{}}')

    @router.patch("/scenes/{scene}/items/{item}", response_model=ItemResult)
    def change_item(scene: str, item: ItemId, request: ItemChange):
        """Turn a named item on or off, set its opacity, or reset it. With `bus`, the path's scene
        is ignored and the scene on Program or Preview is used instead."""
        body = request.model_dump(exclude_defaults=True)
        if "bus" in body:
            return send("item", item=item, **body)
        return send("item", scene=scene, item=item, **body)

    @router.get("/scenes/edits/status", response_model=SceneEditStatus)
    def scene_edit_status():
        """The last live scene edit: applying, applied or failed, and free flatten slots."""
        return bridge.scene_edit_status()

    @router.get("/scenes/{scene}/edit-options", response_model=dict[str, Any])
    def scene_edit_options(scene: str):
        """What may be flattened, added or removed on this scene while the show runs."""
        return bridge.scene_edit_options({"scene": scene})

    @router.post("/scenes/{scene}/edits", response_model=SceneEditResult, response_model_exclude_none=True)
    def scene_edit(scene: str, request: SceneEdit):
        """Apply one live scene edit (flatten / add / remove). Answers when the edit is planned and
        applying (`state: applying`); poll `GET /mixer/scenes/edits/status` for the outcome. A
        refusal before anything is sent is 409 `engine_rejected`."""
        body = request.model_dump(exclude_defaults=True)
        try:
            return bridge.scene_edit({"scene": scene, **body})
        except json.JSONDecodeError:
            raise

    @router.get("/alpha", response_model=AlphaSources)
    def alpha_status():
        """Alpha inputs and how each relates colour to alpha (mode, layout, GPU stats)."""
        return {"sources": ask("mixer.alpha_status", "[]")}

    @router.put("/alpha/{source}", response_model=dict[str, Any])
    def set_alpha(source: str, request: AlphaMode):
        """Override how this alpha source's colour relates to its alpha, from its next frame on.
        Not written to the show file."""
        return json.loads(bridge.command(
            "mixer.alpha " + json.dumps({"source": source, "mode": request.mode})) or "{}")

    # --- AUX buses ---

    def aux(command: str, bus: str, request: Request):
        result = send(command, request, bus=bus)
        if on_aux_change:
            try:
                on_aux_change(bus, result)
            except Exception:   # the bus is live; only what the application does with it failed
                log.exception("on_aux_change failed for aux %s", bus)
        return result

    @router.get("/aux", response_model=AuxBuses)
    def aux_buses():
        return {"buses": ask("mixer.aux_status", "[]")}

    @router.put("/aux/{bus}/scenes", response_model=AuxChanged)
    def assign_aux_scenes(bus: str, request: AuxScenes):
        """Answers 409 `conflict` when the bus changed since `expected_revision`: read it again."""
        return aux("aux", bus, request)

    @router.put("/aux/{bus}/layout", response_model=AuxChanged)
    def set_aux_layout(bus: str, request: AuxLayout):
        return aux("aux_layout", bus, request)

    @router.put("/aux/{bus}/page", response_model=AuxChanged)
    def turn_aux_page(bus: str, request: AuxPage):
        """Show a page of a bus whose layout pages through the sources."""
        return aux("aux_page", bus, request)

    @router.put("/aux/{bus}/composition", response_model=AuxCompositionResult)
    def set_aux_composition(bus: str, request: AuxComposition):
        """Set the picture of an external-mode AUX bus (no follower; does not freeze mixer.scene).

        200 means the composition was handed to the bus's compositor, which stages it until its
        inputs have frames: `GET /mixer/aux` reports `composition_pending` meanwhile and
        `composition_error` when the previous picture was kept. A composition the compositor
        itself refuses (an input the bus does not have, too many layers) is in the engine's log only."""
        return send("aux_composition", request, bus=bus)

    # --- Sources ---

    @router.get("/sources", response_model=Sources, response_model_exclude_none=True)
    def list_sources():
        """Every show source pad: `id`, `kind`, and `url`/`loop` when known. Use `kind` to pick
        `PUT …/sources/{id}` (video, ndi, raw, mxl), `POST …/navigate` (browser), or prepare/media
        (video with playback_control)."""
        return ask("mixer.sources", '{"sources":[]}')

    @router.put("/sources/{source_id}", response_model=SourceSetResult)
    def set_source(source_id: str, request: SourceSet):
        """Repoint URL/loop. Kinds: video, ndi, v210, nv12, p010, mxl — not browser or VMM."""
        return send("source.set", request, id=source_id, mixer=bridge.mixer)

    @router.post("/sources/{source_id}/prepare", response_model=SourcePrepareResult)
    def prepare_source(source_id: str, request: SourcePrepare):
        """Cue-in pause. Kinds: video only (playback_control). Not NDI, raw, MXL, browser or VMM."""
        return send("source.prepare", request, id=source_id, mixer=bridge.mixer)

    @router.post("/sources/{source_id}/media", response_model=SourceMediaResult,
                 response_model_exclude_none=True)
    def source_media(source_id: str, request: SourceMedia):
        """play / pause / seek / stop / restart. Kinds: video only (playback_control)."""
        return send("source.media", request, id=source_id, mixer=bridge.mixer)

    @router.post("/sources/{source_id}/resume_at", response_model=SourceResumeAtResult,
                 response_model_exclude_none=True)
    def resume_source_at(source_id: str, request: SourceResumeAt):
        """Timed cue-in resume. Kinds: video only (playback_control)."""
        return send("source.resume_at", request, id=source_id, mixer=bridge.mixer)

    @router.post("/sources/{source_id}/navigate", response_model=BrowserNavigateResult)
    def navigate_browser(source_id: str, request: BrowserNavigate):
        """Load a URL in a browser window (dma-browser). Kinds: browser only."""
        return send("browser.navigate", request, id=source_id, mixer=bridge.mixer)

    @router.post("/sources/{source_id}/refresh", response_model=BrowserRefreshResult)
    def refresh_browser(source_id: str):
        """Reload the current page. Kinds: browser only."""
        return send("browser.refresh", id=source_id, mixer=bridge.mixer)

    # --- Audio ---

    @router.get("/audio/gains", response_model=Gains)
    def audio_gains():
        return {"gains": bridge.audio_gain()}

    @router.patch("/audio/gains", response_model=Gains)
    def set_audio_gains(request: GainsChange):
        return {"gains": send("audio_gain", request)}

    @router.get("/audio/processors", response_model=Processors)
    def audio_processors():
        return {"processors": bridge.audio_processors()}

    @router.patch("/audio/processors/{output}/{processor}", response_model=Processors)
    def set_audio_processor(output: str, processor: str, request: ProcessorChange):
        return {"processors": send("audio_processor", request, output=output, id=processor)}

    return router
