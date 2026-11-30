"""On, off, fades and opacity of named scene items: ``mixer.item``.

An item's state belongs to the scene item, ``<scene>/<item>``, not to the compositor that happens
to draw the scene: the two scene slots swap Program and Preview on every take, and AUX cells,
multiviews and flattened scenes draw the same scenes. So this module is the one writer: it keeps
the state and sends every compositor of the mixer the same command, and each keeps the whole map
(``layer_fades``, src/mixer/primitives/layer_fades.hpp) whether or not it draws that scene now.
The downstream keyer is not among them: a key's own on/off is the keyer's.

A command may name the bus instead of the scene (``{"bus": "pgm"}``): it acts on the scene on that
bus at that moment, so an upstream key switched on Program stays on with its scene after a take.
"""
from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional

from .config import ConfigError, fade_curve, key_fade_seconds, scene_keys

# mixer.item {"bus"}: the bus, and the scene mixer.status names as on it. Preview is the scene the
# operator sees there (after a take, the one that left Program), not only one loaded warm.
BUSES = {"pgm": "pgm_scene", "pvw": "pvw_scene"}


class ItemStates:
    def __init__(self, avp, mixer, cfg):
        self.avp, self.mixer, self.cfg = avp, mixer, cfg
        # What the show describes, per key: the state of an item nothing has commanded yet.
        self.described = {f"{scene.id}/{item.id}": item for scene in cfg.scenes for item in scene.items if item.id}
        self.state: Dict[str, Dict[str, Any]] = {}   # commanded: {"on": bool, "opacity": float}
        self.lock = threading.Lock()
        self.revision = 0   # scene edits applied while the show runs (live_scenes.py)

    def rebind(self, cfg) -> None:
        """The show as a live scene edit left it (live_scenes.py): an item it no longer has loses its
        commanded state, on every compositor too, so one added later under its key starts as described."""
        with self.lock:
            described = {f"{scene.id}/{item.id}": item for scene in cfg.scenes for item in scene.items if item.id}
            for key in [key for key in self.state if key not in described]:
                del self.state[key]
                self._send({"key": key, "reset": True})
            self.cfg, self.described = cfg, described
            self.revision += 1

    def _on(self, key: str) -> bool:
        return self.state.get(key, {}).get("on", self.described[key].on)

    def _send(self, command: Dict[str, Any], nodes: Optional[List[str]] = None) -> List[str]:
        """*command* to every compositor, or to *nodes* only; the names of those that took it. A
        compositor of all that cannot take it is skipped (resync brings it up to date); one of
        *nodes* that cannot raises, as the caller named it because it must have the state.
        executeCommandsFromString only logs a refused command, so a node is asked first: one that
        is missing or not created (a bus not built yet, or stopped) raises reading its item
        states, and one that answers takes a command set() checked."""
        took = []
        for node in self.mixer.compositors if nodes is None else nodes:
            try:
                self.avp.node(node).getObject("layer_fades")
            except Exception:
                if nodes is not None:
                    raise
                continue
            self.avp.executeCommandsFromString(f"node.object.set {node} layer_fades {json.dumps(command)}")
            took.append(node)
        return took

    def on_air(self) -> Dict[str, str]:
        """The scenes on the buses now, {"pgm_scene", "pvw_scene", ...}, as the mixer's output
        selector reads them from the orchestrator's state."""
        return self.avp.node(self.mixer._n("out_sel")).getObject("scenes")

    def _bus_scene(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """*request* with its ``bus`` resolved to the scene on that bus at this moment. The state
        it then changes is that scene's, as with ``scene``: it stays with the scene through takes,
        wherever the scene is drawn next, and does not move to the scene that comes to the bus."""
        if "bus" not in request:
            return request
        if "scene" in request or request["bus"] not in BUSES:
            raise ConfigError("mixer.item: bus is pgm or pvw, in place of scene")
        scene = self.on_air().get(BUSES[request["bus"]], "")
        if not scene:
            raise ConfigError(f"mixer.item: no scene is on {request['bus'].upper()}")
        return {**request, "scene": scene}

    def set(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """{"scene", "item", "on"?, "opacity"?, "fade_seconds"?, "curve"?} or {"scene", "item",
        "reset": true}; {"bus": "pgm" | "pvw"} in place of `scene` names the scene on that bus.
        `on` fades the item in or out over `fade_seconds` (the show's key fade unless given; 0
        cuts); `opacity` (0..1) applies at once, a slider sends steps; `reset` returns the item to
        what the show describes. {"resync": true} sends every compositor the whole state again,
        without fades, for one that started after a command; with {"nodes": [...]} only those
        (compositors just started: one drawing a fade already must not have it cut)."""
        bus = request.get("bus")
        request = self._bus_scene(request)
        if request.get("resync"):
            with self.lock:
                nodes: List[str] = []
                for key, state in self.state.items():
                    nodes = self._send({"key": key, "seconds": 0, **state}, request.get("nodes"))
                return {"resync": True, "keys": len(self.state), "nodes": len(nodes)}
        key = f"{request.get('scene')}/{request.get('item')}"
        if key not in self.described:
            raise ConfigError(f"mixer.item: scene '{request.get('scene')}' has no item with id '{request.get('item')}'")
        with self.lock:
            if request.get("reset"):
                self.state.pop(key, None)
                nodes = self._send({"key": key, "reset": True})
                return {**self._row(key, nodes), **({"bus": bus} if bus else {})}
            command: Dict[str, Any] = {"key": key}
            if "on" in request:
                if not isinstance(request["on"], bool):
                    raise ConfigError("mixer.item: on must be a boolean")
                seconds = key_fade_seconds(request.get("fade_seconds", self.cfg.dsk_fade_seconds), "mixer.item fade_seconds")
                curve = fade_curve(request.get("curve", self.cfg.dsk_fade_curve), "mixer.item curve")
                # Only a change is sent: a compositor's first command for a key fades from the
                # other state, so one that repeats the state would fade in what is already there.
                if request["on"] != self._on(key):
                    command.update(on=request["on"], seconds=seconds, curve=curve)
            if "opacity" in request:
                opacity = request["opacity"]
                if isinstance(opacity, bool) or not isinstance(opacity, (int, float)) or not 0 <= opacity <= 1:
                    raise ConfigError("mixer.item: opacity must be within 0..1")
                command["opacity"] = float(opacity)
            if len(command) == 1 and "on" not in request:
                raise ConfigError("mixer.item needs on, opacity or reset")
            nodes = self._send(command) if len(command) > 1 else list(self.mixer.compositors)
            self.state.setdefault(key, {}).update({k: command[k] for k in ("on", "opacity") if k in command})
            return {**self._row(key, nodes), **({"bus": bus} if bus else {})}

    def _row(self, key: str, nodes: List[str]) -> Dict[str, Any]:
        scene, item = key.split("/", 1)
        described = self.described[key]
        state = self.state.get(key, {})
        row = {"scene": scene, "item": item, "key": key, "on": self._on(key),
               "opacity": described.opacity * state.get("opacity", 1.0), "nodes": len(nodes)}
        for node in nodes[:1]:   # any compositor: they hold the same map
            try:
                level = next((r.get("level") for r in self.avp.node(node).getObject("layer_fades") if r["key"] == key), None)
            except Exception:
                level = None
            row["level"] = level if level is not None else (1.0 if row["on"] else 0.0)
        return row

    def rows(self, scene_id: str) -> List[Dict[str, Any]]:
        """The named items of a scene as mixer.flat_status lists them."""
        with self.lock:
            return [{"id": key.split("/", 1)[1], "source": item.source, **{k: v for k, v in self._row(key, self.mixer.compositors[:1]).items()
                                                                          if k in ("on", "opacity", "level")}}
                    for key, item in self.described.items() if key.split("/", 1)[0] == scene_id]

    def scene_keys_status(self) -> Dict[str, Any]:
        """``mixer.scene_keys_status`` (polled): every scene's upstream keys (config.scene_keys)
        with their state now: on, opacity and level, the same on every bus that draws the scene.
        `revision` counts the scene edits applied while the show runs (live_scenes.py)."""
        try:   # one read of the map for every key: each compositor holds all of it
            levels = {row["key"]: row.get("level") for node in self.mixer.compositors[:1]
                      for row in self.avp.node(node).getObject("layer_fades")}
        except Exception:   # not started yet: the description answers
            levels = {}
        scenes = {}
        with self.lock:
            for scene, rows in scene_keys(self.cfg).items():
                scenes[scene] = []
                for row in rows:
                    key = f"{scene}/{row['id']}"
                    if row["id"]:
                        on = self._on(key)
                        row = {**row, "on": on, "opacity": row["opacity"] * self.state.get(key, {}).get("opacity", 1.0),
                               "level": levels.get(key) if levels.get(key) is not None else (1.0 if on else 0.0)}
                    scenes[scene].append(row)
        return {"revision": self.revision, "scenes": scenes}


def register_item_commands(avp, mixer, cfg) -> ItemStates:
    """``mixer.item`` and ``mixer.scene_keys_status`` (polled, not logged); returns their state."""
    items = ItemStates(avp, mixer, cfg)
    avp.registerControlCommand("mixer.item", lambda arg: json.dumps(items.set(json.loads(arg))) + "\n", True)
    avp.registerControlCommand("mixer.scene_keys_status", lambda _arg: json.dumps(items.scene_keys_status()) + "\n", True, True)
    return items
