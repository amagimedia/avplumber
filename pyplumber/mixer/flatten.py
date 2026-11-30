"""Flattened scenes: a scene the mixer renders once per tick into one alpha layer of its own size,
which every use then draws as a single layer.

Flattening is a property of the scene (``"flatten": true``); a flattened scene is named by its
scene id wherever a source is expected: a downstream key's source (which turns flattening on), an
item of another scene, an AUX cell. A combo, several alpha inputs each with its own transform keyed
as one, is a flattened scene used as a key.

This module derives what the show's flattened scenes are (size, origin, members, latency), checks
that scenes do not contain themselves, and answers ``mixer.flat_status``.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from . import config
from .layer_model import item_bounds

# How deep flattened scenes may nest. One: a flattened scene's members are plain sources. Each
# further level needs its own head start (flatten_lead_ms) and a start order.
MAX_DEPTH = 1
# Frames a flatten node may have out at once: one being drawn, the last one handed on (kept to hand
# on again while nothing changes), one queued and one held per consumer, two in a keyer's queue.
# Past it a tick is skipped and counted, not allocated.
POOL_FRAMES = 9
# A scene's `pin`. "hot": rendered every tick, so a key on it shows from the very next frame.
# Anything else: rendered while a key, a slot, an AUX bus or another flattened scene takes its
# frames; its members stay subscribed, so the first tick asked for is drawn from current frames.
# "off" and "warm" are kept for a state that lets the members go as well.
PINS = ("", "off", "warm", "hot")


@dataclass(frozen=True)
class Flattened:
    id: str                       # the scene's id, and its id as a source
    width: int
    height: int
    origin: Tuple[int, int]       # where its canvas starts on the scene's coordinates
    members: Tuple[str, ...]      # the sources its items draw, each once
    latency_ms: float             # its playout buffer: the canvas's less one lead per level
    level: int = 1
    label: str = ""
    pin: str = ""
    built: bool = True            # False: flattened by its setting, used by nothing, so not rendered


def lead_ms(fps, latency_ms=None) -> float:
    """How far ahead of its consumers a flattened scene draws a tick: half a frame, between 4 and
    20 ms. The frame for tick N is then in their queues before they draw tick N, so a flattened
    scene adds no frame of latency; its members lose that much slack to arrive. The lead is what a
    late wake-up of the node's thread may take before a key repeats a frame (the keyer never
    waits), so it is as long as the members can spare: with half a frame they keep a frame or
    more of the canvas's default buffer. A shorter *latency_ms* (canvas.latency_ms) shortens the
    lead to what leaves the node one frame of buffer, down to a quarter of a frame (4 to 10 ms)."""
    period = 1000.0 / float(fps)
    latency = latency_ms if latency_ms is not None else config.default_latency_ms(fps)
    least = min(max(period / 4, 4.0), 10.0)
    return max(least, min(max(period / 2, 4.0), 20.0, latency - period))


def check_nesting(uses: Mapping[str, Sequence[str]], flattened: Iterable[str], max_depth: int = MAX_DEPTH) -> Dict[str, int]:
    """*uses* maps every scene to the scenes its items draw. Refuses a scene that contains itself,
    naming the path, and flattened scenes nested deeper than *max_depth*; returns each flattened
    scene's level (1 for one that only unflattened scenes or keys use). Every path that edits a
    scene calls this."""
    state: Dict[str, int] = {}

    def visit(scene: str, path: List[str]) -> None:
        if state.get(scene) == 2:
            return
        if state.get(scene) == 1:
            cycle = path[path.index(scene):] + [scene]
            raise config.ConfigError("a scene cannot contain itself: " + " -> ".join(cycle))
        state[scene] = 1
        for used in uses.get(scene, ()):
            visit(used, path + [scene])
        state[scene] = 2

    for scene in uses:
        visit(scene, [])
    flattened = set(flattened)
    levels: Dict[str, int] = {}

    def level(scene: str) -> int:
        if scene not in levels:
            parents = [p for p, used in uses.items() if scene in used and p in flattened]
            levels[scene] = 1 + max((level(p) for p in parents), default=0)
        return levels[scene]

    for scene in sorted(flattened):
        if level(scene) > max_depth:
            parent = next(p for p, used in uses.items() if scene in used and p in flattened)
            raise config.ConfigError(
                f"flattened scene '{scene}' is used inside flattened scene '{parent}': flattened scenes nest "
                f"{max_depth} deep at most in this version")
    return levels


def content_bounds(items, canvas_w: int, canvas_h: int) -> config.Rect:
    """The even rectangle of the program canvas that holds every item: a flattened scene's own
    canvas when it declares no size, so a lower third costs a lower third's memory and work (and
    where a scene drawn inline in another sits, scene_refs.Show.frame)."""
    boxes = [item_bounds(item) for item in items]
    x0 = max(0, math.floor(min(b[0] for b in boxes)) & ~1)
    y0 = max(0, math.floor(min(b[1] for b in boxes)) & ~1)
    x1 = min(canvas_w, (math.ceil(max(b[2] for b in boxes)) + 1) & ~1)
    y1 = min(canvas_h, (math.ceil(max(b[3] for b in boxes)) + 1) & ~1)
    if x1 <= x0 or y1 <= y0:
        raise config.ConfigError("a flattened scene's (or a scene used in another's) items lie outside the canvas")
    return config.Rect(x0, y0, x1 - x0, y1 - y0)


def declared_size(size, where: str) -> Tuple[int, int]:
    """A scene's `size` [width, height]: its own canvas when flattened or used in another scene."""
    if (not isinstance(size, (list, tuple)) or len(size) != 2 or
            any(not isinstance(v, int) or isinstance(v, bool) or v < 2 or v % 2 for v in size)):
        raise config.ConfigError(f"{where}: size must be [width, height], both even")
    return tuple(size)


def derive(show, scene, *, size, canvas: Tuple[int, int], fps, latency_ms, level: int, built: bool) -> Flattened:
    """What flattening *scene* (parsed; scenes it draws inline expanded by *show*, a
    scene_refs.Show) means on this canvas. Its members are the sources of the expanded layers."""
    from .scene_refs import expand
    where = f"flattened scene '{scene.id}'"
    leaves = expand(show, scene, sized=False)
    if any(leaf.layer.get("debug") for leaf in leaves):
        raise config.ConfigError(f"{where}: an item with debug needs a scene slot's overlay")
    if size is not None:
        size = declared_size(size, where)
        bounds = config.Rect(0, 0, size[0], size[1])
    else:
        bounds = content_bounds(scene.items, *canvas)
    period = 1000.0 / float(fps)
    lead = lead_ms(fps, latency_ms)
    budget = (latency_ms if latency_ms is not None else config.default_latency_ms(fps)) - level * lead
    if budget < period - 1e-6:
        raise config.ConfigError(
            f"{where}: its playout buffer would be {budget:.1f} ms, below one frame ({period:.1f} ms): raise "
            f"canvas.latency_ms (each nesting level takes {lead:.1f} ms of it at this canvas.fps)")
    return Flattened(scene.id, bounds.w, bounds.h, (bounds.x, bounds.y), tuple(dict.fromkeys(leaf.source for leaf in leaves)),
                     budget, level, scene.label, scene.pin, built)


def flat_layers(cfg, flat: Flattened) -> List[Dict[str, Any]]:
    """The flatten node's layers: the scene's items on its own canvas, each reading its member.
    A flatten node has an input per declared source (its slot's, graph.add_flatten_slot), so a
    member's input is its pad index."""
    from . import scene_refs
    scene = next(s for s in cfg.scenes if s.id == flat.id)
    return [{**leaf.layer, "input": cfg.pad_index(leaf.source)}
            for leaf in scene_refs.expand(scene_refs.of(cfg), scene, origin=flat.origin)]


def start_flatten(mixer, cfg, k: int) -> None:
    """Flatten slot *k* of *mixer* draws the scene *cfg* puts in it: before build with the graph,
    once built a node created and started now (a scene flattened while the show runs)."""
    flat = next(f for f in cfg.flattened if f.id == cfg.flatten_slots[k].scene)
    mixer.set_flatten_scene(k, flat.id, flat_layers(cfg, flat), size=(flat.width, flat.height), latency_ms=flat.latency_ms,
                            pool_frames=POOL_FRAMES, on_demand=flat.pin != "hot",
                            # Items added while the show runs are more layers of the same node.
                            max_layers=cfg.max_compositor_layers)


def flat_status(avp, mixer, cfg, items) -> List[Dict[str, Any]]:
    """One row per flattened scene, built or not: what it is and what it costs. `state`: "off" (not
    built), "always" (drawn every tick: pinned hot, or an item of a scene of this show), else
    "rendering" or "idle" (no consumer: no draw). `renders` counts the ticks it drew, `reused` those
    it handed its last frame on unchanged, `idle_ticks` those it passed without a consumer."""
    rows = []
    for flat in cfg.flattened:
        row: Dict[str, Any] = {"id": flat.id, "scene": flat.id, "label": flat.label, "width": flat.width, "height": flat.height,
                               "origin": list(flat.origin), "built": flat.built, "items": items.rows(flat.id),
                               "state": "always" if flat.built else "off", "latency_ms": flat.latency_ms, "level": flat.level}
        if flat.built:
            try:
                status = avp.node(mixer.flatten_node(flat.id)).getObject("status")
            except Exception:   # not started yet: the description still answers
                status = {}
            playout, timing = status.get("playout", {}), status.get("playout", {}).get("timing", {})
            drawn = status.get("flatten", {})
            row.update({"renders": drawn.get("rendered", 0), "missed_deadlines": playout.get("missed_deadlines", 0),
                        "draw_mean_ms": timing.get("draw", {}).get("mean_ms", 0.0),
                        "draw_p95_ms": timing.get("draw", {}).get("p95_ms", 0.0),
                        "output_drops": status.get("output_drops", 0), **drawn,
                        "state": "always" if not drawn.get("on_demand") else "idle" if drawn.get("idle") else "rendering"})
        rows.append(row)
    return rows


def register_flatten_commands(avp, mixer, cfg):
    """``mixer.flat_status`` (polled), ``mixer.item`` and its status (items.py); returns the items'
    state, whose ``cfg`` is the show as live scene edits left it (live_scenes.py, which answers
    ``mixer.flatten``, the per-scene switch)."""
    from .items import register_item_commands
    items = register_item_commands(avp, mixer, cfg)
    avp.registerControlCommand("mixer.flat_status", lambda _arg: json.dumps(flat_status(avp, mixer, items.cfg, items)) + "\n",
                               True, True)
    return items
