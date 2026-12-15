"""An engine that answers the control protocol from memory: no graph, no GPU.

`python -m pyplumber.rest --fake` serves the REST API over it, for writing a client away from
a mixer host, and the gateway's tests run on it. It keeps what a client can observe through the
API (Program and Preview, keys, an AUX bus of each mode, gains) and records every line it was sent.
It does not model time: a take is on Program at once, a key is on or off without a fade, and a
source scheduled to resume is playing at once.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from types import SimpleNamespace

from pyplumber.mixer.browser_control import BrowserController
from pyplumber.mixer.config import ConfigError
from pyplumber.mixer.control import AvpProtocolError
from pyplumber.mixer.source_control import SETTABLE_KINDS, SourceController, source_pads


class _Refused(Exception):
    """The engine's `500 ERROR: <text>`."""


class FakeEngine:
    """A `pyplumber.rest.ControlClient`. `sent` lists the lines received, oldest first."""

    def __init__(self, mixer: str = "mixer", scenes=("cam1", "cam2", "cam3", "wide"), keys=("logo", "lower_third"),
                 audio_sources=("cam1", "cam2")):
        self.mixer, self.scenes = mixer, list(scenes)
        self.sent: list[str] = []
        self.pgm, self.pvw, self.lever = self.scenes[0], "", 0.0
        self.keys = {key: {"id": key, "source": f"{key}_page", "on": False, "rate": None, "label": "",
                           "opacity": 1.0} for key in keys}
        self.all_rate, self.prepared, self.ftb_on = 0.4, [], False
        # Named items of the first scene (upstream keys): what mixer.item / scene_keys_status show.
        self.item_defs = {self.scenes[0]: ("bug", "pip")}
        self.items = {f"{scene}/{item}": {"on": True, "opacity": 1.0}
                      for scene, names in self.item_defs.items() for item in names}
        self.scene_edit_revision, self.scene_edit_busy, self.scene_edit_last = 0, False, None
        self.scene_edit_id = 0
        # Alpha inputs the client may override (GPU path); mode starts as auto.
        self.alpha = {self.scenes[0]: {"source": self.scenes[0], "kind": "video", "alpha_label": "rgba",
                                       "layout": "yuva", "mode": "auto", "mode_override": None}}
        layouts = [{"preset": "pgm_pvw_grid"}, {"preset": "source_pages", "page": 0}]
        self.aux = {"id": "mv", "revision": uuid.uuid4().hex, "layout": layouts[0], "scenes": self.scenes[:2],
                    "layouts": layouts, "mode": "follow"}
        # An external bus: its picture is the composition a client sets, not the layout it was built with.
        self.external = {"id": "monitor", "revision": uuid.uuid4().hex, "layout": layouts[0], "scenes": self.scenes[:2],
                         "layouts": layouts[:1], "mode": "external", "composition": None}
        self.gains = {source: 0.0 for source in audio_sources}
        # Show source pads a client may repoint: scenes double as source ids in this fake. The
        # mixer's own controller checks and answers the source commands, over a graph of no nodes.
        self.sources = {scene: {"id": scene, "url": f"fake://{scene}", "loop": False, "kind": "video"}
                        for scene in self.scenes}
        self.sources["mxl1"] = {"id": "mxl1", "url": "mxl:///var/mxl/domain?id=flow-a", "loop": False, "kind": "mxl"}
        self.sources["web"] = {"id": "web", "url": "https://example.test/", "loop": False, "kind": "browser"}
        pads = source_pads(
            [SimpleNamespace(id=scene, kind="video", has_audio=False) for scene in self.scenes]
            + [SimpleNamespace(id="mxl1", kind="mxl", has_audio=False),
               SimpleNamespace(id="web", kind="browser", has_audio=False)],
            playback_control=True)
        hints = {sid: {"url": src["url"], "loop": src["loop"]}
                 for sid, src in self.sources.items() if src["kind"] in SETTABLE_KINDS}
        browser_urls = {sid: src["url"] for sid, src in self.sources.items() if src["kind"] == "browser"}
        self._source_control = SourceController(
            _NoGraph(), pads, mixer=mixer, run_command=lambda _line: None, probe=lambda _url: 60_000,
            hints=hints, browser_urls=browser_urls)
        self._browser_control = BrowserController(
            dmabuf_rest="http://127.0.0.1:9", browser_ids=("web",), mixer=mixer,
            navigate=lambda _base, window_id, url: self.sources[window_id].__setitem__("url", url),
            refresh=lambda _base, _ids: None, urls=browser_urls)
        self.processor = {"output": "program", "id": "duck", "type": "ducker", "enabled": True, "threshold_db": -40.0,
                          "depth_db": -20.0, "attack_ms": 10.0, "hold_ms": 300.0, "release_ms": 800.0, "gain_db": 0.0}
        self._lock = threading.Lock()
        self._commands = {
            "version": lambda _arg: "avplumber fake engine (pyplumber.rest.fake)\n",
            "nodes.json": lambda _arg: self._nodes(),
            "node.param.get": lambda arg: self._node(arg.split()[0])["params"],
            "node.object.get": lambda arg: {"node": self._node(arg.split()[0])["name"], "object": arg.split()[1]},
            "queues.json": lambda _arg: [{"name": f"{scene}_video", "capacity": 15, "occupied": 0} for scene in self.scenes],
            "mixer.status": lambda arg: self._for_mixer(arg, self._status),
            "mixer.startup": lambda _arg: self._startup(),
            "mixer.scenes": lambda arg: self._for_mixer(arg, lambda: self.scenes),
            "mixer.settings": lambda _arg: self._settings(),
            "mixer.preview": lambda arg: self._preview(self._scene(json.loads(arg))),
            **{f"mixer.{take}": lambda arg: self._take(self._scene(json.loads(arg))) for take in ("cut", "fade", "wipe", "move")},
            "mixer.interrupt": lambda _arg: None,
            "mixer.lever": lambda arg: setattr(self, "lever", json.loads(arg)["position"]),
            "mixer.dsk": lambda arg: self._dsk(json.loads(arg)),
            "mixer.dsk_status": lambda _arg: self._keys(),
            "mixer.ftb": lambda arg: self._ftb(json.loads(arg)),
            "mixer.ftb_status": lambda _arg: {"on": self.ftb_on},
            "mixer.aux": lambda arg: self._aux_scenes(self._bus(json.loads(arg))),
            "mixer.aux_layout": lambda arg: self._aux_layout(self._bus(json.loads(arg))),
            "mixer.aux_page": lambda arg: self._aux_page(self._bus(json.loads(arg))),
            "mixer.aux_composition": lambda arg: self._aux_composition(self._bus(json.loads(arg), "external")),
            "mixer.aux_status": lambda _arg: [{key: value for key, value in bus.items() if key != "layouts"}
                                              for bus in (self.aux, self.external)],
            "mixer.aux_layouts": lambda _arg: {bus["id"]: bus["layouts"] for bus in (self.aux, self.external)},
            "mixer.audio_gain": lambda arg: self._audio_gain(json.loads(arg)),
            "mixer.audio_gain_status": lambda _arg: self._gains(),
            "mixer.audio_processor": lambda arg: self._audio_processor(json.loads(arg)),
            "mixer.audio_processor_status": lambda _arg: [self.processor],
            "mixer.sources": lambda _arg: self._source_control.list(),
            "mixer.source.set": lambda arg: self._source("set", json.loads(arg)),
            "mixer.source.prepare": lambda arg: self._source_prepare(json.loads(arg)),
            "mixer.source.media": lambda arg: self._source_media(json.loads(arg)),
            "mixer.source.resume_at": lambda arg: self._source("resume_at", json.loads(arg), paused=False),
            "mixer.browser.navigate": lambda arg: self._browser_control.navigate(json.loads(arg)),
            "mixer.browser.refresh": lambda arg: self._browser_control.refresh(json.loads(arg)),
            "mixer.item": lambda arg: self._item(json.loads(arg)),
            "mixer.scene_keys_status": lambda _arg: self._scene_keys(),
            "mixer.scene_edit": lambda arg: self._scene_edit(json.loads(arg)),
            "mixer.scene_edit_status": lambda _arg: self._scene_edit_status(),
            "mixer.scene_edit_options": lambda arg: self._scene_edit_options(json.loads(arg)),
            "mixer.alpha": lambda arg: self._alpha(json.loads(arg)),
            "mixer.alpha_status": lambda _arg: list(self.alpha.values()),
        }

    def command(self, line: str, timeout: float | None = None) -> str | None:
        name, _, arg = line.partition(" ")
        with self._lock:
            self.sent.append(line)
            handler = self._commands.get(name)
            if handler is None:
                raise AvpProtocolError(f"400 Unknown command: {name}")
            try:
                reply = handler(arg.strip())
            except (_Refused, ConfigError) as exc:   # ConfigError: a mixer controller's refusal
                raise AvpProtocolError(f"500 ERROR: {exc}") from None
        return reply if reply is None or isinstance(reply, str) else json.dumps(reply) + "\n"

    # --- engine ---

    def _nodes(self):
        return [*({"name": f"input_{scene}", "type": "input", "working": True,
                   "params": {"name": f"input_{scene}", "type": "input", "url": f"fake://{scene}", "dst": f"{scene}_video"}}
                  for scene in self.scenes),
                {"name": "comp_a", "type": "mixer_compositor", "working": True,
                 "params": {"name": "comp_a", "type": "mixer_compositor", "src": [f"{scene}_video" for scene in self.scenes]}}]

    def _node(self, name):
        node = next((node for node in self._nodes() if node["name"] == name), None)
        if node is None:
            raise _Refused(f"node not found: {name}")
        return node

    # --- Program and Preview ---

    def _for_mixer(self, name, answer):
        if name != self.mixer:
            raise _Refused(f"unknown mixer: {name}")
        return answer()

    def _status(self):
        return {"pgm_scene": self.pgm, "pvw_scene": self.pvw, "pvw_slot_scene": self.pvw, "transition": "idle",
                "transition_on_air": False, "transition_paused": False, "transition_manual": False,
                "transition_progress": 0.0, "transition_duration_ms": 0, "now_pts_ms": int(time.monotonic() * 1000),
                "lever": {"position": self.lever, "origin": 0.0, "engaged": 0 < self.lever < 1}}

    def _startup(self):
        """A settled show: the fake has no preheat, so going on air is immediate."""
        return {"settled": True, "reason": "", "waited_sec": 0.0, "outputs": 1,
                "warm_up": {"missed_deadlines": 0, "output_drops": 0}, "counters": {},
                "stable_sec": 10.0, "timeout_sec": 60.0, "released_at": time.time(),
                "browser_windows": None}

    def _settings(self):
        return {"source_count": len(self.scenes), "canvas": {"width": 1920, "height": 1080, "fps": 30, "working_format": "nv12"},
                "dsk_keys": [{"id": key["id"], "source": key["source"]} for key in self.keys.values()],
                "dsk_sources": [f"{key}_page" for key in self.keys],
                "scene_keys": {scene: [{"id": item, "source": item, "opacity": 1.0} for item in items]
                               for scene, items in self.item_defs.items()},
                "live_scenes": {"revision": self.scene_edit_revision},
                "aux_buses": [{"id": self.aux["id"]}, {"id": self.external["id"]}], "audio_sources": list(self.gains),
                "audio_processors": [{key: value for key, value in self.processor.items() if key != "gain_db"}], "wipes": []}

    def _scene(self, request):
        self._for_mixer(request.get("mixer"), lambda: None)
        if request.get("scene") not in self.scenes:
            raise _Refused(f"unknown scene: {request.get('scene')}")
        return request["scene"]

    def _preview(self, scene):
        self.pvw = scene

    def _take(self, scene):
        if scene != self.pgm:
            self.pgm, self.pvw = scene, self.pgm   # the scene that left Program is the one previewed

    # --- keys ---

    def _keys(self):
        return [{**key, "all_rate": self.all_rate} for key in self.keys.values()]

    def _dsk(self, request):
        if "all_rate" in request:
            self.all_rate = request["all_rate"]
            return self._keys()
        layout = any(f in request for f in ("source", "swap", "timeout_ms", "label",
                                            "dst", "position", "scale", "fit", "crop", "pad",
                                            "rotation", "pivot", "flip_h", "flip_v", "opacity", "filter"))
        if layout:
            key = request.get("key")
            if key not in self.keys:
                raise _Refused("dsk needs a known key")
            for field in ("source", "label", "opacity", "dst", "position", "scale", "fit", "crop", "pad",
                          "rotation", "pivot", "flip_h", "flip_v", "filter"):
                if field in request:
                    self.keys[key][field] = request[field]
            return self._keys()
        names = request.get("keys", [request.get("key")])
        if any(name not in self.keys for name in names):
            raise _Refused("dsk needs a known key and a boolean on")
        if "rate" in request:
            self.keys[request["key"]]["rate"] = request["rate"]
        elif request.get("prepare"):
            self.prepared = names
        else:
            for name in names:
                self.keys[name]["on"] = not self.keys[name]["on"] if request.get("toggle") else request["on"]
        return self._keys()

    def _ftb(self, request):
        self.ftb_on = not self.ftb_on if request.get("toggle") else request["on"]
        return {"on": self.ftb_on}

    # --- the AUX bus ---

    def _bus(self, request, mode="follow"):
        """*request*, for a bus of *mode*: each mode refuses the other's commands, as the mixer does."""
        bus = next((bus for bus in (self.aux, self.external) if bus["id"] == request.get("bus")), None)
        if bus is None:
            raise _Refused(f"Unknown aux bus {request.get('bus')!r}")
        if bus["mode"] != mode:
            raise _Refused(f"aux {bus['id']}: this command needs mode {mode} (the bus is {bus['mode']})")
        return request

    def _aux_changed(self, **changes):
        self.aux.update(changes, revision=uuid.uuid4().hex)
        return {key: value for key, value in self.aux.items() if key != "id"}

    def _aux_scenes(self, request):
        if request.get("expected_revision") != self.aux["revision"]:
            return {"error": "Assignments changed; refresh before editing", "conflict": True}
        if len(request["scenes"]) != len(self.aux["scenes"]) or any(s is not None and s not in self.scenes for s in request["scenes"]):
            raise _Refused(f"aux mv: scenes must list all {len(self.aux['scenes'])} assignments (null clears one)")
        return self._aux_changed(scenes=request["scenes"])

    def _aux_layout(self, request):
        if request["layout"].get("preset") not in ("pgm_pvw_grid", "source_pages"):
            raise _Refused("aux layout must be one of the bus's layouts")
        return self._aux_changed(layout={"page": 0, **request["layout"]} if request["layout"]["preset"] == "source_pages" else request["layout"])

    def _aux_page(self, request):
        if self.aux["layout"].get("preset") != "source_pages":
            raise _Refused("aux mv shows no source pages")
        pages = 2
        page = request["page"] if "page" in request else (self.aux["layout"]["page"] + request["step"]) % pages
        if not 0 <= page < pages:
            raise _Refused(f"aux_page needs a page from 0 to {pages - 1} or a step")
        return self._aux_changed(layout={**self.aux["layout"], "page": page})

    def _aux_composition(self, request):
        composition = request.get("composition")
        if not isinstance(composition, dict) or not isinstance(composition.get("layers"), list):
            raise _Refused("aux composition needs a layers list")
        if "active_inputs" not in composition:
            raise _Refused("aux composition needs active_inputs")
        self.external["composition"] = composition
        return {"bus": self.external["id"], "node": f"aux_{self.external['id']}_comp"}

    # --- audio ---

    def _gains(self):
        return [{"id": source, "gain_db": gain} for source, gain in self.gains.items()]

    def _audio_gain(self, request):
        if any(source not in self.gains for source in request["gains"]):
            raise _Refused("audio_gain: unknown source id")
        self.gains.update(request["gains"])
        return self._gains()

    def _audio_processor(self, request):
        if (request.get("output"), request.get("id")) != (self.processor["output"], self.processor["id"]):
            raise _Refused("audio_processor: unknown output or processor id")
        self.processor.update({key: value for key, value in request.items() if key not in ("output", "id")})
        return [self.processor]

    # --- sources ---

    def _source(self, command, request, **changes):
        """The mixer's own checks and answer; then what a client can observe of the pad."""
        reply = getattr(self._source_control, command)(request)
        self.sources[reply["id"]].update({key: reply[key] for key in ("url", "loop") if key in reply}, **changes)
        return reply

    def _source_prepare(self, request):
        return self._source("prepare", request, paused=True, position_ms=request.get("cue_in_ms", 0))

    def _source_media(self, request):
        action = request.get("action")
        return self._source("media", request, **{
            "play": {"paused": False}, "pause": {"paused": True}, "stop": {"paused": True, "position_ms": 0},
            "restart": {"paused": False, "position_ms": 0}, "seek": {"position_ms": request.get("position_ms")},
        }.get(action, {}))

    # --- scene items and live edits ---

    def _item_key(self, request):
        if "bus" in request:
            if "scene" in request or request["bus"] not in ("pgm", "pvw"):
                raise _Refused("mixer.item: bus is pgm or pvw, in place of scene")
            scene = self.pgm if request["bus"] == "pgm" else (self.pvw or self.pgm)
            return f"{scene}/{request.get('item')}", scene, request.get("bus")
        return f"{request.get('scene')}/{request.get('item')}", request.get("scene"), None

    def _item(self, request):
        key, scene, bus = self._item_key(request)
        if key not in self.items:
            raise _Refused(f"mixer.item: scene '{scene}' has no item with id '{request.get('item')}'")
        state = self.items[key]
        if request.get("reset"):
            state.update(on=True, opacity=1.0)
        else:
            if "on" in request:
                state["on"] = request["on"]
            if "opacity" in request:
                state["opacity"] = float(request["opacity"])
            if "on" not in request and "opacity" not in request:
                raise _Refused("mixer.item needs on, opacity or reset")
        row = {"scene": scene, "item": request["item"], "key": key, "on": state["on"],
               "opacity": state["opacity"], "nodes": 1, "level": 1.0 if state["on"] else 0.0}
        if bus:
            row["bus"] = bus
        return row

    def _scene_keys(self):
        scenes = {}
        for scene, names in self.item_defs.items():
            scenes[scene] = []
            for item in names:
                state = self.items[f"{scene}/{item}"]
                scenes[scene].append({"id": item, "source": item, "on": state["on"],
                                      "opacity": state["opacity"], "level": 1.0 if state["on"] else 0.0})
        return {"revision": self.scene_edit_revision, "scenes": scenes}

    def _scene_edit(self, request):
        scene = request.get("scene")
        if scene not in self.scenes:
            raise _Refused(f"unknown scene '{scene}'")
        op = {k: request[k] for k in ("flatten", "add", "remove") if k in request}
        if len(op) != 1:
            raise _Refused("mixer.scene_edit needs one of flatten, add or remove")
        if self.scene_edit_busy:
            raise _Refused("another scene edit is being applied; try again when it lands")
        if request.get("dry_run"):
            return {"scene": scene, "dry_run": True, "changes": True}
        if "add" in op:
            add = op["add"]
            item_id = add.get("id") or f"added_{len(self.item_defs.get(scene, ()))}"
            names = list(self.item_defs.get(scene, ())) + [item_id]
            self.item_defs[scene] = tuple(names)
            self.items[f"{scene}/{item_id}"] = {"on": add.get("on", True), "opacity": 1.0}
        elif "remove" in op:
            item_id = op["remove"]
            key = f"{scene}/{item_id}"
            if key not in self.items:
                raise _Refused(f"scene '{scene}' has no item '{item_id}'")
            self.item_defs[scene] = tuple(i for i in self.item_defs.get(scene, ()) if i != item_id)
            del self.items[key]
        self.scene_edit_id += 1
        self.scene_edit_revision += 1
        self.scene_edit_last = {"edit": self.scene_edit_id, "scene": scene, "op": op, "state": "applied",
                                "error": "", "warnings": []}
        return {"edit": self.scene_edit_id, "scene": scene, "state": "applied"}

    def _scene_edit_status(self):
        return {"revision": self.scene_edit_revision, "busy": self.scene_edit_busy,
                "last": dict(self.scene_edit_last) if self.scene_edit_last else None,
                "slots": {"total": 2, "free": 2}}

    def _scene_edit_options(self, request):
        scene = request.get("scene")
        if scene not in self.scenes:
            raise _Refused(f"unknown scene '{scene}'")
        return {"scene": scene, "flatten": {"allowed": True, "reason": ""},
                "add": [{"source": s, "allowed": True, "reason": ""} for s in self.scenes if s != scene],
                "remove": [{"id": i, "allowed": True, "reason": ""} for i in self.item_defs.get(scene, ())]}

    def _alpha(self, request):
        source, mode = request.get("source"), request.get("mode")
        if source not in self.alpha:
            raise _Refused(f"mixer.alpha: '{source}' is not an alpha input with a conversion "
                           f"(one of: {', '.join(self.alpha) or 'none'})")
        if mode not in ("auto", "straight", "premultiplied"):
            raise _Refused(f"mixer.alpha: mode must be one of auto, straight, premultiplied")
        self.alpha[source]["mode"] = mode
        self.alpha[source]["mode_override"] = mode
        return self.alpha[source]


class _NoGraph:
    """What `SourceController` asks of an AVPlumber instance, for input chains that have no nodes:
    every group is stopped and empty, and a node keeps the parameters it is given."""

    def __init__(self):
        self._parameters: dict[str, dict] = {}

    def group(self, _name):
        return SimpleNamespace(sortedNodes=[], stopNodes=lambda: None)

    def node(self, name):
        return SimpleNamespace(parameters=self._parameters.setdefault(name, {}))

    def executeCommandsFromString(self, line):
        command, _, rest = line.partition(" ")
        if command == "node.param.set":
            name, key, value = rest.split(" ", 2)
            self.node(name).parameters[key] = json.loads(value)
