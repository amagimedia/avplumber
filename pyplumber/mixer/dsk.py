"""Downstream keyer: alpha sources keyed over the finished program.

The keyer runs after transitions and wipes, so a clean feed still carries every
scene and M/E transition and only the keys are missing. It is one compositor
pass clocked by the program (``clock_input``): each program frame renders at
once over every key's frame stamped for that tick, so keying adds no playout
latency and a late browser paint never stalls the program. A key cuts or fades
on and off, each on its own, or with the background transition (Next Transition);
with none visible, the program frame passes through without any GPU work. The
keyer also fades the keyed program to black (FTB): an internal key holding one
black frame over the whole canvas. The clean feed is never faded.

A key is a slot: a layer of the shared layer model (placed, cropped, rotated and faded like a
scene item) that names one source of the keyer's pool. The keyer subscribes once per pool source
(``dsk_src_<n>``, as an AUX bus subscribes once per source), so keys may share a source, a
flattened scene used by several keys renders once, and ``mixer.dsk {"key", "source"}`` switches a
key to another source without a new graph. Keys that no key names cost their source nothing.
The pool is the show's (dsk.sources, or every source with alpha) without its flattened scenes, then
every flatten slot's pad: a key may draw any scene flattened, at start or while the show runs.
Inputs: 0 the program, 1..P the pool, P+1 the fade to black. Layers and mask bits: 0 the program,
1..K the keys in show order, K+1 the fade to black.
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Dict, Optional

from .config import ConfigError, fade_curve, key_fade_seconds, parse_item, slot_pad
from .control import source_mask_param
from .janus import keyframe_command
from .layer_model import item_layer

# What a key's layer may be changed by while the show runs (layer_model.parse_item's fields).
GEOMETRY = ("dst", "position", "scale", "fit", "crop", "pad", "rotation", "pivot", "flip_h", "flip_v", "opacity", "filter")
SWAPS = ("ready", "cut")
DEFAULT_SWAP_TIMEOUT_MS = 1000   # an on-air key switches to a source that sends nothing after this long
# Frames the keyer queues per source before it holds the oldest: a flattened scene renders into a
# small pool (flatten.POOL_FRAMES) that every consumer's queue takes from.
KEY_QUEUE, FLATTENED_KEY_QUEUE = 6, 2
MAX_VIEWPORTS = 16   # rectangles the keyer composes separately before one launch over the canvas


def item_doc(item) -> dict:
    """*item* as a show document writes it, for parse_item to read back with changes."""
    def rect(r):
        return {"x": r.x, "y": r.y, "w": r.w, "h": r.h}
    doc = {"source": item.source, "fit": item.fit}
    if item.position is not None:
        doc["position"], doc["scale"] = list(item.position), list(item.scale)
    else:
        doc["dst"] = rect(item.dst)
    if item.crop:
        doc["crop"] = rect(item.crop)
    if item.pad:
        doc["pad"] = {"l": item.pad.l, "t": item.pad.t, "r": item.pad.r, "b": item.pad.b}
    if item.rotation:
        doc["rotation"] = item.rotation
    if item.pivot is not None:
        doc["pivot"] = list(item.pivot)
    for key in ("flip_h", "flip_v"):
        if getattr(item, key):
            doc[key] = True
    if item.filter:
        doc["filter"] = item.filter
    if item.opacity < 1:
        doc["opacity"] = item.opacity
    return doc


class DownstreamKeyer:
    def __init__(self, avp, api, mixer, cfg, *, group):
        self.avp, self.api, self.mixer, self.cfg, self.group = avp, api, mixer, cfg, group
        self.node_name = "dsk_comp"
        self.keys = cfg.dsk_keys
        self.items = {k.id: k.item for k in self.keys}   # what each key draws now, under self.lock
        self.labels = {k.id: k.label for k in self.keys}
        self.layer = {k.id: i + 1 for i, k in enumerate(self.keys)}
        # Pads (config.MixerConfig.pad_of), not ids: a flattened scene arrives on its slot's.
        self.pool = [*(s for s in cfg.dsk_sources if cfg.source(s).kind != "scene"),
                     *(slot_pad(k) for k in range(len(cfg.flatten_slots)))]
        self.inputs = {pad: p + 1 for p, pad in enumerate(self.pool)}
        self.edges = [f"dsk_src_{p}" for p in range(len(self.pool))]   # by index: source ids are not edge-safe
        self.on = {k.id: k.on for k in self.keys}
        # Shared by every controller: a key change without fade_seconds takes the key's own fade, or,
        # while that is None (the key follows All), all_rate, which starts at the config's.
        self.all_rate = cfg.dsk_fade_seconds
        self.rates: Dict[str, Optional[float]] = {k.id: None for k in self.keys}
        self.ftb_input, self.ftb_edge, self.ftb_on = len(self.pool) + 1, "dsk_ftb", False   # nothing feeds the edge
        self.ftb_layer = len(self.keys) + 1
        self.lock = threading.Lock()
        for source, edge in zip(self.pool, self.edges):
            # The keyer subscribes to the shared source like an aux bus: the source never waits for
            # it. It keeps subscribed what some key names, on air or not, so a key comes on with the
            # next program frame; a pool source no key names is not subscribed.
            mixer.add_aux_destination(source, edge)

    def rebind(self, cfg) -> None:
        """The show as a live scene edit left it (live_scenes.py): its keys and pool are the same,
        what a flattened scene draws and which slot it is in may not be."""
        with self.lock:
            self.cfg = cfg

    def _mask(self, on: dict):
        return source_mask_param(1 | sum(1 << self.layer[k.id] for k in self.keys if on[k.id])
                                 | (1 << self.ftb_layer if self.ftb_on else 0))

    def _input(self, source: str) -> Optional[int]:
        """The keyer's input of *source* (an id), None when no key may draw it: a source of the
        show's pool, or a flattened scene in a flatten slot."""
        if self.cfg.source_or_none(source) is None:
            return None
        pad = self.cfg.pad_of(source)
        return self.inputs.get(pad) if pad != source or source in self.cfg.dsk_sources else None

    def _source(self, input: int) -> Optional[str]:
        """The source id drawn on keyer input *input* now."""
        pad = self.pool[input - 1] if 0 < input <= len(self.pool) else None
        if pad is None:
            return None
        k = next((k for k in range(len(self.cfg.flatten_slots)) if slot_pad(k) == pad), None)
        return pad if k is None else self.cfg.flatten_slots[k].scene or None

    def _key_row(self, key: str, item) -> dict:
        """The keyer's layer row for *key* drawing *item*."""
        return {"input": self._input(item.source), **item_layer(self.cfg, item, self.layer[key], scene_id="dsk"), "blend": True}

    def _layers(self) -> list:
        w, h = self.cfg.canvas_w, self.cfg.canvas_h
        layers = [{"dst_x": 0, "dst_y": 0, "dst_w": w, "dst_h": h}]
        layers += [self._key_row(k.id, self.items[k.id]) for k in self.keys]
        # The fade to black covers everything, the keys included.
        layers.append({"input": self.ftb_input, "dst_x": 0, "dst_y": 0, "dst_w": w, "dst_h": h,
                       "z": self.ftb_layer, "blend": True})
        return layers

    def build(self, program: str, *, clean: bool) -> dict:
        """Key *program*; return the edge of each feed. A clean edge exists only when asked for."""
        feeds = {"dirty": "program_dirty"}
        keyed = program
        if clean:
            keyed, feeds["clean"] = "dsk_program", "program_clean"
            # Only the clean feed drops when its edge is full: its renditions may be stopped or
            # slow, and the split must not wait for them with the keyer's frame. The keyer waits.
            self.avp.addNode(self.api.Split({"name": "split_clean", "src": program, "dst": [feeds["clean"], keyed],
                                             "drop": [feeds["clean"]], "group": self.group, "on_error": "panic"}))
        for edge in self.edges:
            # A real paint can supersede a held copy at the same timestamp.
            # Retain both until the keyer drains them and selects the newest.
            self.avp.edges.planCapacity(edge, 2)
        layers = self._layers()
        slots = {slot_pad(k) for k in range(len(self.cfg.flatten_slots))}
        flattened = [pad in slots for pad in self.pool]
        self.avp.addNode(self.mixer.canvas_compositor({
            "name": self.node_name, "src": [keyed, *self.edges, self.ftb_edge], "dst": feeds["dirty"],
            "mixer": self.mixer.name, "ftb_input": self.ftb_input, "ftb_layer": self.ftb_layer,
            "subscriptions": ["", *self.edges, ""], "clock_input": 0,
            "fps": f"{self.mixer.fps_num}/{self.mixer.fps_den}",
            # A key that is a flattened scene is drawn as its content rectangles, up to 16 layers;
            # any key may be switched to one.
            "max_layers": len(layers) + (16 * len(self.keys) if any(flattened) else 0),
            "layers": layers, "active_inputs": self._mask(self.on),
            "key_sources": [self._input(k.source) for k in self.keys],
            "key_queue": [KEY_QUEUE, *(FLATTENED_KEY_QUEUE if f else KEY_QUEUE for f in flattened), KEY_QUEUE],
            # A flattened scene on demand is rendered for whoever takes its frames: the keyer takes
            # them only while a key of it shows, fades or waits for the next take. One drawn every
            # tick anyway stays subscribed and held like any other source, so its key cuts on with
            # the next program frame.
            "demand_inputs": [1 + i for i, (s, f) in enumerate(zip(self.pool, flattened))
                              if f and self.mixer.flattened_on_demand(s)],
            # Every key is composed within its rectangles over a copy of the program while that is
            # cheaper than one launch over the canvas (the same picture either way).
            "bounded_keys": True, "max_viewports": min(MAX_VIEWPORTS, len(self.keys) + 1),
            # Program frames carry the scene compositor's per-frame layer metadata;
            # a distinct key keeps it from rearranging the keyer's layers.
            "metadata_key": "dsk_layers_v1",
            "group": self.group,
        }, keyer=True, api=self.api))
        return feeds

    def set(self, request) -> dict | list:
        """Put *key* on or off air. fade_seconds defaults to the key's own rate or else all_rate, curve
        to the config's; 0 seconds cuts. {"key", "rate"} sets that key's own rate (0: the key cuts; None:
        it follows all_rate again) and {"all_rate"} the rate of every key without its own; neither
        changes anything on air. Only a key that changes takes this fade: the keyer never restarts
        another key's, and a command that leaves *key* as it is (a cut included) lets its
        running fade finish. The group form, keys=[...], changes all named keys on one
        program frame, by default over all_rate; its explicit cuts also finish running envelopes. toggle=True
        resolves against native targets, not a controller's potentially stale copy.
        prepare=True selects the keys that switch with each following background take, on its
        clock (an empty list clears the selection); fade_seconds and curve do not apply to it.
        {"key", "source", "swap"?, "timeout_ms"?}, {"key", <layer fields>} and {"key", "label"}
        change what a key draws (edit())."""
        if isinstance(request, dict) and any(f in request for f in ("source", "swap", "timeout_ms", "label", *GEOMETRY)):
            return self.edit(request)
        key, on = request.get("key"), request.get("on")
        if "all_rate" in request:
            if len(request) != 1:
                raise ConfigError("dsk all_rate takes no other fields")
            self.all_rate = key_fade_seconds(request["all_rate"], "dsk all_rate")
            return self.state()
        if "rate" in request:
            if not isinstance(key, str) or key not in self.rates:
                raise ConfigError("dsk rate needs a known key")
            self.rates[key] = None if request["rate"] is None else key_fade_seconds(request["rate"], "dsk rate")
            return self.state()
        keys = request.get("keys", [key])
        prepare = request.get("prepare", False)
        toggle = request.get("toggle", False)
        if not isinstance(prepare, bool) or not isinstance(toggle, bool):
            raise ConfigError("dsk prepare and toggle must be booleans")
        if (not isinstance(keys, list) or any(not isinstance(k, str) or k not in self.on for k in keys)
                or len(set(keys)) != len(keys) or (not prepare and not keys)
                or (not prepare and not toggle and not isinstance(on, bool))):
            raise ConfigError("dsk needs a known key and a boolean on")
        own = self.rates.get(key) if isinstance(key, str) else None   # None for the group form too
        seconds = key_fade_seconds(request.get("fade_seconds", self.all_rate if own is None else own), "dsk fade_seconds")
        curve = fade_curve(request.get("curve", self.cfg.dsk_fade_curve), "dsk curve")
        duration_ms = round(seconds * 1000)
        with self.lock:
            self.state()  # another controller or a prepared take may have changed the targets
            if "keys" in request or prepare or toggle:
                affected = source_mask_param(sum(1 << self.layer[k] for k in keys))
                targets = {**self.on, **{k: not self.on[k] if toggle else on for k in keys}}
                value = {"inputs": affected} if prepare else {"inputs": affected, "duration_ms": duration_ms, "curve": curve,
                                                              "active_inputs": self._mask(targets), "toggle": toggle}
                self.avp.executeCommandsFromString(f"node.object.set {self.node_name} " +
                    ("prepare_inputs " if prepare else "key_changes ") + json.dumps(value))
                if not prepare:
                    self.on = targets
                    if not duration_ms:
                        self._keyframe()
                return self.state()
            changed = self.on[key] != on
            mask = self._mask({**self.on, key: on})
            # self.on changes only once the keyer took the command, so a rejected one reports nothing switched.
            if duration_ms:
                self.avp.executeCommandsFromString(f"node.object.set {self.node_name} fade_inputs " + json.dumps(
                    {"active_inputs": mask, "duration_ms": duration_ms, "curve": curve}))
            else:
                self.avp.executeCommandsFromString(f"node.object.set {self.node_name} active_inputs {json.dumps(mask)}")
                # Like an M/E cut: a key cut changes the picture at once, so the preview receiver
                # should not wait for the next periodic keyframe. A fade changes it gradually.
                if changed and self.mixer.keyframe_node:
                    self._keyframe()
            self.on[key] = on
            return self.state()

    def edit(self, request) -> dict | list:
        """Change what *key* draws, on air or not, without a new graph:
        {"key", "source": <pool source>, "swap"?: "ready" | "cut", "timeout_ms"?: 0..5000} switches its
        source (an on-air key keeps the old one until the new one has a frame, at most timeout_ms);
        {"key", <any of GEOMETRY>} changes its layer as a scene item's fields would (the fields given
        replace the key's; "dst" replaces "position" and "scale" and the other way round; "crop" or
        "pad" null removes it); {"key", "label"} its name in the Keys panel. One request may combine
        them. Not saved to the show: Setup is where keys are kept."""
        key = request.get("key")
        if key not in self.items:
            raise ConfigError("dsk needs a known key")
        unknown = set(request) - {"key", "source", "swap", "timeout_ms", "label", *GEOMETRY}
        if unknown:
            raise ConfigError(f"dsk: {', '.join(sorted(unknown))} cannot be combined with a source, layer or label change")
        label = request.get("label", self.labels[key])
        if not isinstance(label, str):
            raise ConfigError("dsk label must be a string")
        swap, timeout_ms = request.get("swap", "ready"), request.get("timeout_ms", DEFAULT_SWAP_TIMEOUT_MS)
        if swap not in SWAPS or type(timeout_ms) not in (int, float) or not 0 <= timeout_ms <= 5000:
            raise ConfigError(f"dsk swap must be one of {', '.join(SWAPS)} and timeout_ms 0 to 5000")
        with self.lock:
            item = previous = self.items[key]
            source = request.get("source", item.source)
            if self._input(source) is None:
                raise ConfigError(self._not_in_pool(source))
            geometry = {f: request[f] for f in GEOMETRY if f in request}
            if geometry or source != item.source:
                doc = {**item_doc(item), "source": source}
                if "dst" in geometry:
                    doc.pop("position", None)
                    doc.pop("scale", None)
                if "position" in geometry or "scale" in geometry:
                    doc.pop("dst", None)
                    doc.setdefault("position", [item.dst.x, item.dst.y])
                doc.update(geometry)
                doc = {k: v for k, v in doc.items() if v is not None}
                cfg = self.cfg
                item = parse_item(doc, f"dsk key '{key}'", {s.id: s for s in cfg.sources},
                                  canvas=(cfg.canvas_w, cfg.canvas_h, cfg.working_format), force_blend=True,
                                  alpha_layer=cfg.alpha_layer)
            # A new source alone moves the layer too: a position/scale key takes the source's size,
            # fit "cover" its crop, a YUVA source an even place. The input differs whenever the
            # source does and is the keyer's to choose per frame, so it is not a change of the row.
            row = self._key_row(key, item)
            relaid = {**row, "input": None} != {**self._key_row(key, previous), "input": None}
            self.items[key] = item
            try:
                if source != previous.source:
                    # The row goes with the swap: the keyer draws it from the frame it draws the new
                    # source, so an on-air key never shows the old source in the new one's place.
                    self.avp.executeCommandsFromString(f"node.object.set {self.node_name} key_sources " + json.dumps(
                        {"slot": self.layer[key], "input": self._input(source), "swap": swap, "timeout_ms": timeout_ms,
                         **({"layer": row} if relaid else {})}))
                elif relaid:
                    self.avp.executeCommandsFromString(f"node.object.set {self.node_name} layers " + json.dumps(self._layers()))
            except Exception:
                self.items[key] = previous   # the keyer refused it: it draws what it drew
                raise
            self.labels[key] = label
        return self.state()

    def _not_in_pool(self, source) -> str:
        """Why *source* cannot be a key's source, naming what would make it one."""
        if any(scene.id == source for scene in self.cfg.scenes):
            return (f"dsk: scene '{source}' is not flattened and used: turn its Flatten on and use it in a scene (Scene card), "
                    "or name it in dsk.sources in the show")
        offered = [s for s in self.cfg.dsk_sources if self._input(s) is not None]
        return f"dsk: '{source}' is not one of the keyer's sources ({', '.join(offered)})"

    def ftb(self, request) -> dict:
        """Fade the keyed program to black or back: on, or toggle=True; fade_seconds (0 cuts)
        and curve default to the config's fade ones."""
        on, toggle = request.get("on"), request.get("toggle", False)
        if not isinstance(toggle, bool) or (not toggle and not isinstance(on, bool)):
            raise ConfigError("ftb needs a boolean on, or toggle")
        seconds = key_fade_seconds(request.get("fade_seconds", self.cfg.fade_seconds), "ftb fade_seconds")
        curve = fade_curve(request.get("curve", "linear"), "ftb curve")
        with self.lock:
            self._rendered()
            self.ftb_on = not self.ftb_on if toggle else on
            self.avp.executeCommandsFromString(f"node.object.set {self.node_name} key_changes " + json.dumps(
                {"inputs": source_mask_param(1 << self.ftb_layer), "active_inputs": self._mask(self.on),
                 "duration_ms": round(seconds * 1000), "curve": curve}))
            if not seconds:
                self._keyframe()
            return self.ftb_status()

    def _rendered(self) -> dict:
        """The keyer's rows by layer (its `input`)."""
        try:
            rows = {row["input"]: row for row in self.avp.node(self.node_name).getObject("keys")}
        except Exception:
            return {}  # startup/older module: visibility is unknown, never infer it from the target
        if "on" in rows.get(self.ftb_layer, {}):
            self.ftb_on = rows[self.ftb_layer]["on"]
        return rows

    def ftb_status(self) -> dict:
        """The fade to black as the last program frame rendered it."""
        ftb = dict(self._rendered().get(self.ftb_layer, {}))
        for name in ("input", "next_take", "slot", "source_input", "pending_input", "error"):
            ftb.pop(name, None)
        return {"on": self.ftb_on, **ftb}

    def _combo_items(self, scene_id: str) -> list:
        """The named items of a flattened scene a key draws, each with the target its flatten node
        holds (layer_fades, the state mixer.item sets): what the Keys panel toggles."""
        scene = next(s for s in self.cfg.scenes if s.id == scene_id)
        named = [item for item in scene.items if item.id]
        if not named:
            return []
        try:
            fades = {row["key"]: row for row in self.avp.node(self.mixer.flatten_node(scene_id)).getObject("layer_fades")}
        except Exception:
            fades = {}   # not started yet: the show's description
        rows = []
        for item in named:
            fade = fades.get(f"{scene_id}/{item.id}", {})
            rows.append({"id": item.id, "source": item.source, "on": bool(fade.get("target", item.on))})
        return rows

    def state(self) -> list:
        """One row per key in slot order: what it draws and how it is placed, and how the last
        program frame showed it (the keyer's tally: on_air, phase, available...). `source` is what
        the key draws: while an on-air swap waits, the source it still shows, and `pending_source`
        the one it waits for; `error` why its source's frames cannot be drawn;
        `items`, for a key that draws a combo (a flattened scene), its named items and whether each
        is in (mixer.item takes one in or out without touching the key)."""
        rendered = self._rendered()
        rows = []
        for k in self.keys:
            native = dict(rendered.get(self.layer[k.id], {}))
            native.pop("input", None)
            shown = native.pop("source_input", None)
            pending = native.pop("pending_input", None)
            if "on" in native:
                self.on[k.id] = native["on"]
            item = self.items[k.id]
            source = (self._source(shown) or item.source) if pending is not None and shown is not None else item.source
            combo = self.cfg.source(source).kind == "scene"
            rows.append({"id": k.id, "source": source, "on": self.on[k.id], "rate": self.rates[k.id],
                         "all_rate": self.all_rate, **native,
                         **({"label": self.labels[k.id]} if self.labels[k.id] else {}),
                         **({"pending_source": self._source(pending)} if pending is not None else {}),
                         **({"items": self._combo_items(source)} if combo else {})})
        return rows

    def _keyframe(self):
        if not self.mixer.keyframe_node:
            return
        try:
            self.avp.executeCommandsFromString(keyframe_command(self.mixer.keyframe_node))
        except Exception as exc:
            logging.getLogger(__name__).warning("dsk: keyframe trigger failed: %s", exc)


def register_dsk_commands(avp, keyer):
    avp.registerControlCommand("mixer.dsk", lambda arg: json.dumps(keyer.set(json.loads(arg))) + "\n", True)
    avp.registerControlCommand("mixer.ftb", lambda arg: json.dumps(keyer.ftb(json.loads(arg))) + "\n", True)
    avp.registerControlCommand("mixer.dsk_status", lambda _arg: json.dumps(keyer.state()) + "\n", True, True)   # polled: not logged
    avp.registerControlCommand("mixer.ftb_status", lambda _arg: json.dumps(keyer.ftb_status()) + "\n", True, True)
