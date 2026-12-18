"""AVPlumber's control protocol: the connection, and the mixer commands sent over it."""

from __future__ import annotations

import asyncio
import inspect
import json
from dataclasses import dataclass
from typing import Any, Callable

from pyplumber.composition.nodes import source_mask_param as source_mask_param


class AvpProtocolError(RuntimeError):
    pass


class AvpConnection:
    """One serialized connection to AVPlumber's line-oriented TCP protocol."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self._lock = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return self.writer is not None

    async def connect(self) -> None:
        """A connection that cannot be made is a ConnectionError, whatever the reason: the system
        reports no route, an unknown host name or its own connect timeout as other OSErrors, and a
        caller must be able to tell them from an OSError that is not about the connection."""
        await self.disconnect()
        try:
            try:
                # queues.json is one line and exceeds asyncio's 64 KiB default on larger mixers.
                self.reader, self.writer = await asyncio.open_connection(
                    self.host, self.port, limit=4 * 1024 * 1024)
            except ConnectionError:
                raise
            except OSError as exc:
                raise ConnectionError(f"no connection to {self.host}:{self.port}: {exc}") from exc
            code, status, _ = await self._read_response()
            if code != 100:
                raise AvpProtocolError(f"unexpected greeting: {code} {status}")
        except BaseException:
            # A startup timeout can cancel the greeting. Its unread reply must never
            # become the next command's answer on a half-connected socket.
            await self.disconnect()
            raise

    async def disconnect(self) -> None:
        if self.writer is not None:
            self.writer.close()
            try:
                await self.writer.wait_closed()
            except Exception:
                pass
        self.reader = None
        self.writer = None

    async def command(self, command: str, timeout: float = 5.0) -> str | None:
        """`timeout` bounds one exchange. The default suits the small mixer commands; a reply
        that grows with the show (queues.json is ~160 KB and one line at 48 sources) needs more
        while the machine is busy starting up."""
        async with self._lock:
            if self.reader is None or self.writer is None:
                raise ConnectionError("not connected")
            request = asyncio.create_task(asyncio.wait_for(self._exchange(command), timeout))
            try:
                return await asyncio.shield(request)
            except asyncio.CancelledError:
                # Finish an already-sent transaction before releasing the lock.
                # A newer TUI worker can then reuse the connection safely.
                try:
                    await request
                except Exception:
                    pass  # _exchange disconnects on transport failure.
                raise

    async def _exchange(self, command: str) -> str | None:
        try:
            self.writer.write(command.encode("utf-8") + b"\n")
            await self.writer.drain()
            code, status, content = await self._read_response()
        except (Exception, asyncio.CancelledError):
            await self.disconnect()
            raise
        if not 200 <= code < 300:
            raise AvpProtocolError(f"{code} {status}")
        return content

    async def _read_response(self) -> tuple[int, str, str | None]:
        if self.reader is None:
            raise ConnectionError("not connected")
        line = await self.reader.readline()
        if not line:
            raise EOFError("AVPlumber closed the control connection")
        code_text, _, status = line.decode("utf-8").rstrip("\n").partition(" ")
        content = None
        if int(code_text) == 201:
            lines = []
            while True:
                line = await self.reader.readline()
                if not line:
                    raise EOFError("AVPlumber closed a multiline response")
                if line in (b"\n", b"\r\n"):
                    break
                lines.append(line.decode("utf-8"))
            content = "".join(lines)
        return int(code_text), status, content


@dataclass(frozen=True)
class MixerStatus:
    pgm_scene: str = ""
    pvw_scene: str = ""        # shown to the operator; after a take, the scene that left program
    pvw_slot_scene: str = ""   # loaded in the PVW slot, so a take of it is instant; "" while cold
    transition: str = "idle"


def mixer_command(command: str, mixer: str, **payload) -> str:
    payload.setdefault("mixer", mixer)
    return f"mixer.{command} {json.dumps(payload, separators=(',', ':'))}"


def parse_mixer_status(content: str) -> MixerStatus:
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("mixer.status response must be an object")
    return MixerStatus(
        pgm_scene=str(data.get("pgm_scene", "")),
        pvw_scene=str(data.get("pvw_scene", "")),
        pvw_slot_scene=str(data.get("pvw_slot_scene", "")),
        transition=str(data.get("transition", "idle")),
    )


def parse_scene_list(content: str) -> list[str]:
    data = json.loads(content)
    if not isinstance(data, list):
        raise ValueError("mixer.scenes response must be a list")
    return [str(scene) for scene in data]


class BlockingConnection:
    """AVPlumber's control protocol for a caller without an event loop (a script, a test, the
    in-process MixerApplication.control()): each command opens its own connection, so it needs no
    loop or thread kept running. Not for a caller inside a running event loop (asyncio.run)."""

    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self.host, self.port, self.timeout = host, port, timeout

    def command(self, command: str, timeout: float | None = None) -> str | None:
        async def exchange():
            connection = AvpConnection(self.host, self.port)
            await connection.connect()
            try:
                return await connection.command(command, self.timeout if timeout is None else timeout)
            finally:
                await connection.disconnect()
        return asyncio.run(exchange())


class _Unset:
    def __repr__(self) -> str:
        return "UNSET"


# A field left out of the request, so that the handler's own default applies (None may mean
# something: dsk's {"rate": null} makes a key follow all_rate again).
UNSET: Any = _Unset()


def _given(fields: dict) -> dict:
    return {k: v for k, v in fields.items() if v is not UNSET}


def _json_reply(content: str | None) -> Any:
    """A command's JSON answer (a dict or list); None for one that answers nothing."""
    return json.loads(content) if content and content.strip() else None


class MixerControl:
    """Every ``mixer.*`` control command as a method named after it (``mixer.wipe.warmup`` is
    ``wipe_warmup``), taking the command's own arguments and answering its parsed reply. A method
    only formats its command: what a command does and checks is its handler's (src/avplumber.cpp,
    or the module registering it). tests/mixer/test_control_parity.py keeps one method per command.

    *send* is a transport's command function: ``BlockingConnection(...).command`` or
    ``MixerBridge.command`` answer at once, ``AvpConnection.command`` (async) makes every method
    answer an awaitable. In the mixer's own process, MixerApplication.control() gives one.

    Optional arguments left out are left out of the request: the handler's default applies."""

    def __init__(self, send: Callable[[str], Any], mixer: str = "mixer"):
        self._transport, self.mixer = send, mixer

    def _send(self, line: str, parse: Callable[[str | None], Any] = _json_reply) -> Any:
        reply = self._transport(line)
        if inspect.isawaitable(reply):
            async def parsed():
                return parse(await reply)
            return parsed()
        return parse(reply)

    def _engine(self, command: str, **fields) -> Any:
        """A command of the engine's mixer, src/avplumber.cpp: a JSON object naming the mixer."""
        return self._send(mixer_command(command, self.mixer, **_given(fields)))

    def _show(self, command: str, request: dict | None = None) -> Any:
        """A command the show's Python registers: a JSON object, or no argument."""
        return self._send(f"mixer.{command}" + ("" if request is None else " " + json.dumps(_given(request))))

    # --- the engine's mixer (src/avplumber.cpp) ----------------------------------------------

    def init(self, config: dict) -> None:
        return self._send(f"mixer.init {self.mixer} {json.dumps(config)}")

    def source(self, name: str, fanout: str, input_index: int) -> None:
        return self._send(f"mixer.source {self.mixer} {name} {fanout} {input_index}")

    def routed_source(self, name: str, router: str, input_index: int, route_label_a: str, route_label_b: str) -> None:
        return self._engine("routed_source", name=name, router=router, input_index=input_index,
                            route_label_a=route_label_a, route_label_b=route_label_b)

    def init_routes(self) -> None:
        return self._engine("init_routes")

    def scene(self, name: str, definition: dict) -> None:
        return self._send(f"mixer.scene {self.mixer} {name} {json.dumps(definition)}")

    def source_picture(self, name: str, reference: dict, metadata_key: str, mapped: list = UNSET) -> None:
        return self._engine("source_picture", name=name, reference=reference, metadata_key=metadata_key, mapped=mapped)

    def measurements(self, encoder: str) -> None:
        return self._engine("measurements", encoder=encoder)

    def prewarm(self, scenes: list[str]) -> None:
        return self._engine("prewarm", scenes=scenes)

    def preview(self, scene: str) -> None:
        return self._engine("preview", scene=scene)

    def interrupt(self) -> None:
        return self._engine("interrupt")

    def cut(self, scene: str, *, zoom: dict | None = UNSET, at_show_tick: int = UNSET) -> None:
        """*zoom*: {"duration_sec", "curve"?}, the layers' zoom into the scene."""
        return self._engine("cut", scene=scene, zoom=zoom, at_show_tick=at_show_tick)

    def fade(self, scene: str, *, duration_sec: float = UNSET, curve: str = UNSET, color: str | None = UNSET,
             at_show_tick: int = UNSET) -> None:
        return self._engine("fade", scene=scene, duration_sec=duration_sec, curve=curve, color=color,
                            at_show_tick=at_show_tick)

    def move(self, scene: str, *, duration_sec: float = UNSET, curve: str = UNSET, unmatched: str = UNSET,
             at_show_tick: int = UNSET) -> None:
        return self._engine("move", scene=scene, duration_sec=duration_sec, curve=curve, unmatched=unmatched,
                            at_show_tick=at_show_tick)

    def lever(self, position: float, *, duration_sec: float = UNSET, curve: str = UNSET, color: str | None = UNSET,
              wipe_file: str | None = UNSET, span_ms: float | None = UNSET, move: bool = UNSET,
              unmatched: str = UNSET) -> None:
        return self._engine("lever", position=position, duration_sec=duration_sec, curve=curve, color=color,
                            wipe_file=wipe_file, span_ms=span_ms, move=move, unmatched=unmatched)

    def wipe(self, scene: str, wipe_file: str, *, duration_sec: float = UNSET, hold: dict | None = UNSET) -> None:
        """Without *duration_sec* the mixer probes the clip's. *hold*: {"at": progress, "sec": seconds},
        the clip held on that frame and the take ending that much later (src/avplumber.cpp mixer.wipe)."""
        return self._engine("wipe", scene=scene, wipe_file=wipe_file, duration_sec=duration_sec, hold=hold)

    def wipe_warmup(self, wipe_file: str, *, timeout_ms: int = UNSET) -> None:
        return self._engine("wipe.warmup", wipe_file=wipe_file, timeout_ms=timeout_ms)

    def status(self) -> dict:
        """The whole status object (parse_mixer_status keeps the take fields of it alone)."""
        return self._send(f"mixer.status {self.mixer}")

    def scenes(self) -> list[str]:
        return self._send(f"mixer.scenes {self.mixer}", parse_scene_list)

    # --- the show (pyplumber/mixer) ------------------------------------------------------------

    def startup(self) -> dict | None:
        return self._show("startup")

    def settings(self) -> dict:
        return self._show("settings")

    def debug_overlay(self, enabled: bool = UNSET, output: str = UNSET) -> dict:
        """Without *enabled* it only reports; without *output* it switches every output."""
        return self._show("debug_overlay", {"enabled": enabled, "output": output})

    def input(self, source: str, op: str, *, url: str = UNSET) -> dict:
        """*op*: "stop", "start" or "swap" (to the file *url*); pyplumber/mixer/input_slots.py."""
        return self._show("input", {"source": source, "op": op, "url": url})

    def input_status(self) -> list:
        return self._show("input_status")

    def scene_edit(self, scene: str, *, flatten: bool = UNSET, add: Any = UNSET, remove: Any = UNSET,
                   dry_run: bool = UNSET) -> dict:
        """One of *flatten*, *add* or *remove* (pyplumber/mixer/live_scenes.py)."""
        return self._show("scene_edit", {"scene": scene, "flatten": flatten, "add": add, "remove": remove,
                                         "dry_run": dry_run})

    def scene_edit_status(self) -> dict:
        return self._show("scene_edit_status")

    def scene_edit_options(self, scene: str, *, place: Any = UNSET, box: Any = UNSET) -> dict:
        return self._show("scene_edit_options", {"scene": scene, "place": place, "box": box})

    def flatten(self, scene: str, flatten: bool = UNSET) -> dict:
        return self._show("flatten", {"scene": scene, "flatten": flatten})

    def flat_status(self) -> list:
        return self._show("flat_status")

    def item(self, scene: str = UNSET, item: str = UNSET, *, bus: str = UNSET, on: bool = UNSET,
             opacity: float = UNSET, fade_seconds: float = UNSET, curve: str = UNSET, reset: bool = UNSET,
             resync: bool = UNSET, nodes: list[str] = UNSET) -> dict:
        """A scene item (*scene* or the scene on *bus*, "pgm" or "pvw"): on, opacity or reset; or resync."""
        return self._show("item", {"scene": scene, "item": item, "bus": bus, "on": on, "opacity": opacity,
                                   "fade_seconds": fade_seconds, "curve": curve, "reset": reset, "resync": resync,
                                   "nodes": nodes})

    def scene_keys_status(self) -> dict:
        return self._show("scene_keys_status")

    def alpha(self, source: str, mode: str) -> dict:
        return self._show("alpha", {"source": source, "mode": mode})

    def alpha_status(self) -> list:
        return self._show("alpha_status")

    def dsk(self, key: str = UNSET, *, on: bool = UNSET, toggle: bool = UNSET, keys: list[str] = UNSET,
            prepare: bool = UNSET, fade_seconds: float = UNSET, curve: str = UNSET, rate: float | None = UNSET,
            all_rate: float = UNSET, source: str = UNSET, swap: str = UNSET, timeout_ms: int = UNSET,
            label: str = UNSET, **layer) -> Any:
        """A key on or off (or *keys* at once, or *prepare* them for the next take), a key's *rate* or
        *all_rate*, or what a key draws: *source*, *label* and its layer fields (dsk.GEOMETRY) as
        keyword arguments (pyplumber/mixer/dsk.py)."""
        return self._show("dsk", {"key": key, "on": on, "toggle": toggle, "keys": keys, "prepare": prepare,
                                  "fade_seconds": fade_seconds, "curve": curve, "rate": rate, "all_rate": all_rate,
                                  "source": source, "swap": swap, "timeout_ms": timeout_ms, "label": label, **layer})

    def dsk_status(self) -> list:
        return self._show("dsk_status")

    def ftb(self, on: bool = UNSET, *, toggle: bool = UNSET, fade_seconds: float = UNSET, curve: str = UNSET) -> dict:
        return self._show("ftb", {"on": on, "toggle": toggle, "fade_seconds": fade_seconds, "curve": curve})

    def ftb_status(self) -> dict:
        return self._show("ftb_status")

    def aux(self, bus: str, scenes: list, expected_revision: str) -> dict:
        return self._show("aux", {"bus": bus, "scenes": scenes, "expected_revision": expected_revision})

    def aux_layout(self, bus: str, layout: Any) -> dict:
        return self._show("aux_layout", {"bus": bus, "layout": layout})

    def aux_page(self, bus: str, *, page: int = UNSET, step: int = UNSET) -> dict:
        return self._show("aux_page", {"bus": bus, "page": page, "step": step})

    def aux_status(self) -> list:
        return self._show("aux_status")

    def aux_layouts(self) -> dict:
        return self._show("aux_layouts")

    def aux_composition(self, bus: str, composition: dict) -> dict:
        """Direct compositor composition for an external-mode AUX bus (pyplumber/mixer/aux.py)."""
        return self._show("aux_composition", {"bus": bus, "composition": composition})

    def sources(self) -> dict:
        """Every show pad: id, kind, and url/loop when known (pyplumber/mixer/source_control.py)."""
        return self._show("sources")

    def source_set(self, id: str, url: str, loop: bool) -> dict:
        """Repoint a settable pad's URL and loop (video, ndi, raw, mxl)."""
        return self._show("source.set", {"id": id, "url": url, "loop": loop})

    def source_prepare(self, id: str, url: str, loop: bool, *, cue_in_ms: int = UNSET) -> dict:
        """Load a video URL and pause on the cue-in frame (needs playback_control)."""
        return self._show("source.prepare", {"id": id, "url": url, "loop": loop, "cue_in_ms": cue_in_ms})

    def source_media(self, id: str, action: str, *, position_ms: int = UNSET) -> dict:
        """play / pause / seek / stop / restart on a playback-controlled video pad."""
        return self._show("source.media", {"id": id, "action": action, "position_ms": position_ms})

    def source_resume_at(self, id: str, at_ms: int) -> dict:
        """Schedule resume of a paused video pad at the engine's wallclock *at_ms*."""
        return self._show("source.resume_at", {"id": id, "at_ms": at_ms})

    def browser_navigate(self, id: str, url: str) -> dict:
        """Load a page in an existing browser window (pyplumber/mixer/browser_control.py)."""
        return self._show("browser.navigate", {"id": id, "url": url})

    def browser_refresh(self, id: str) -> dict:
        """Reload the current page of a browser pad."""
        return self._show("browser.refresh", {"id": id})

    def audio_gain(self, gains: dict[str, float]) -> list:
        return self._show("audio_gain", {"gains": gains})

    def audio_gain_status(self) -> list:
        return self._show("audio_gain_status")

    def audio_processor(self, output: str, id: str, **params) -> list:
        """*params*: enabled and the ducker's ranges (audio_processors.DUCKER_RANGES)."""
        return self._show("audio_processor", {"output": output, "id": id, **params})

    def audio_processor_status(self) -> list:
        return self._show("audio_processor_status")
