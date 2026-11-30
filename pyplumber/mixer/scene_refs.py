"""Scenes inside scenes: an item of a scene may name another scene where it would name a source.

The child is drawn by its own ``flatten`` setting, which a use never changes:

* flatten off (inline): its items become layers of the scene that uses it, mapped through that
  item's placement (box, pad, fit, crop, flips, rotation about the pivot, opacity, filter). A
  compositor only ever sees an ordinary, longer layer list, so cuts, transitions, AUX cells and
  multiviews of the parent need nothing new, and there is no added latency.
* flatten on: the child is a source of its own (flatten.py), one layer in the parent.

This module is the one walk every consumer of scene layers goes through: the slots
(config.scene_layers), flatten nodes (flatten.flat_layers), AUX cells and the pad counts.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .layer_model import cover_crop, item_box, item_layer


class _Config:
    """pyplumber.mixer.config, looked up when used (config imports this module while it loads)."""
    def __getattr__(self, name):
        from . import config as module
        return getattr(module, name)


config = _Config()

@dataclass(frozen=True)
class Leaf:
    source: str                   # a source id; a flattened scene counts as one
    layer: Dict[str, Any]         # its compositor layer on the canvas of the scene expanded
    path: Tuple[str, ...]         # the scenes from the one expanded down to the one this item is in


class Show:
    """What an expansion reads: scenes and sources by id, and the program canvas (width, height,
    working format). Built from a parsed show (`of`), or while one is parsed, children first."""
    def __init__(self, scenes: Dict[str, Any], sources: Dict[str, Any], canvas: Tuple[int, int, str],
                 pads: Optional[Dict[str, str]] = None):
        self.scenes, self.sources, self.canvas = scenes, sources, canvas
        self._pads = pads or {}   # a built flattened scene's id -> its flatten slot's pad
        self._frames: Dict[str, Any] = {}

    def pad(self, source_id: str) -> str:
        """The mixer source a layer of *source_id* reads (config.MixerConfig.pad_of)."""
        return self._pads.get(source_id, source_id)

    def source(self, source_id: str):
        """item_layer's lookup, as on MixerConfig."""
        return self.sources[source_id]

    def is_inline(self, name: str) -> bool:
        """Whether an item naming *name* draws a scene's items inline: a source of that name, a
        flattened scene included, is that source."""
        return name not in self.sources and name in self.scenes

    def frame(self, scene) -> Any:
        """The child's natural canvas in its own item coordinates: its declared `size` at (0, 0),
        else the even bounds of its items on the program canvas, as a flattened scene's (C3.2), so
        that turning flatten on or off never moves the picture."""
        if scene.id not in self._frames:
            from . import flatten
            self._frames[scene.id] = (config.Rect(0, 0, *scene.size) if scene.size is not None
                                      else flatten.content_bounds(scene.items, *self.canvas[:2]))
        return self._frames[scene.id]


def of(cfg) -> Show:
    return Show({s.id: s for s in cfg.scenes}, {s.id: s for s in cfg.sources},
                (cfg.canvas_w, cfg.canvas_h, cfg.working_format),
                {slot.scene: config.slot_pad(k) for k, slot in enumerate(cfg.flatten_slots) if slot.scene})


def uses(docs: Sequence[Dict[str, Any]], names: Sequence[str], source_ids: Iterable[str]) -> Dict[str, List[str]]:
    """Scene -> the scenes its items name, from the show document. A name that is a source is
    that source."""
    names_set, source_ids = set(names), set(source_ids)
    return {name: [it["source"] for it in sc["items"]
                   if isinstance(it, dict) and it.get("source") in names_set and it.get("source") not in source_ids]
            for name, sc in zip(names, docs)}


def children_first(names: Sequence[str], uses_: Mapping[str, Sequence[str]]) -> List[str]:
    """*names* with every scene after the scenes it uses, otherwise in document order (stable
    error messages; a show without scenes in scenes keeps its order). *uses_* has no cycle."""
    order: List[str] = []
    done = set()
    while len(order) < len(names):
        name = next(n for n in names if n not in done and all(u in done for u in uses_.get(n, ())))
        order.append(name)
        done.add(name)
    return order


def check(uses_: Mapping[str, Sequence[str]], flattened: Iterable[str], *, max_depth: int) -> Dict[str, int]:
    """Refuses a scene that contains itself, scenes nested deeper than *max_depth*, and a flattened
    scene drawn inside another flattened scene through scenes drawn inline; returns each flattened
    scene's level (flatten.check_nesting). Every path that changes what a scene contains calls it."""
    from . import flatten
    flattened = set(flattened)
    levels = flatten.check_nesting(uses_, flattened)   # cycles, and flattened scenes used directly
    longest: Dict[str, List[str]] = {}

    def chain(scene: str) -> List[str]:
        if scene not in longest:
            longest[scene] = [scene] + max((chain(u) for u in uses_.get(scene, ())), key=len, default=[])
        return longest[scene]

    for scene in uses_:
        if len(chain(scene)) - 1 > max_depth:
            raise config.ConfigError(f"scenes nest {len(chain(scene)) - 1} deep: {' -> '.join(chain(scene))}; "
                                     f"canvas.scene_max_depth is {max_depth}")
    # A flattened scene reached through inline scenes is drawn by the outer flatten node's members:
    # it would need its own lead and start order, which only one level of flattening has here.
    for outer in sorted(flattened):
        stack = [(u, [outer, u]) for u in uses_.get(outer, ())]
        while stack:
            scene, path = stack.pop()
            if scene in flattened:
                if len(path) > 2:
                    raise config.ConfigError(
                        f"flattened scene '{scene}' is drawn inside flattened scene '{outer}' through "
                        f"{' -> '.join(path)}: flattened scenes nest {flatten.MAX_DEPTH} deep at most in this version")
                continue
            stack.extend((u, path + [u]) for u in uses_.get(scene, ()))
    return levels


# --- geometry ------------------------------------------------------------------------------------

def chroma_align(working_format: str) -> Tuple[int, int]:
    """compositor_layers.hpp's chromaXAlign/chromaYAlign of the canvas format."""
    return {"nv12": (2, 2), "p010le": (2, 2), "nv16": (2, 1), "p210le": (2, 1)}.get(working_format, (1, 1))


def place(width: int, height: int, crop, box, fit: bool, ax: int, ay: int):
    """compositor_geometry.hpp place(): where every compositor puts a *width* x *height* frame in
    *box*, as (crop, destination) Rects, or None. An inline child's frame must land where the same
    child flattened lands, and the compositor's rule has no Python binding, so it is repeated here,
    rounding included (av_rescale: half away from zero); tests/mixer/test_scene_refs.py compiles
    the C++ and compares the two over a sweep."""
    R = config.Rect
    if width <= 0 or height <= 0 or box.w <= 0 or box.h <= 0:
        return None
    cx, cy, cw, ch = (crop.x, crop.y, crop.w, crop.h) if crop is not None else (0, 0, 0, 0)
    right = cx + cw if cw > 0 else width
    bottom = cy + ch if ch > 0 else height
    cx = _aligned(min(max(cx, 0), width), ax)
    cy = _aligned(min(max(cy, 0), height), ay)
    cw = _aligned(min(max(right, cx), width) - cx, ax)
    ch = _aligned(min(max(bottom, cy), height) - cy, ay)
    if cw <= 0 or ch <= 0:
        return None
    w, h = box.w, box.h
    if fit:
        if cw * h >= ch * w:
            h = _rescale(ch, w, cw)
        else:
            w = _rescale(cw, h, ch)
    w, h = _aligned(w, ax), _aligned(h, ay)
    if w <= 0 or h <= 0:
        return None
    return R(cx, cy, cw, ch), R(_aligned(box.x + (box.w - w) // 2, ax), _aligned(box.y + (box.h - h) // 2, ay), w, h)


def _aligned(value: int, alignment: int) -> int:
    return value - value % alignment


def _rescale(a: int, b: int, c: int) -> int:
    return (a * b + c // 2) // c


def _round(v: float) -> int:
    return math.floor(v + 0.5)


def _rotate(x: float, y: float, px: float, py: float, degrees: float) -> Tuple[float, float]:
    """Clockwise on the canvas (y down), as the compositor and layer_model.item_bounds turn."""
    s, c = math.sin(math.radians(degrees)), math.cos(math.radians(degrees))
    return px + (x - px) * c - (y - py) * s, py + (x - px) * s + (y - py) * c


def _normal(degrees: float) -> float:
    """In (-180, 180], as compositor_affine normalizes."""
    d = math.fmod(degrees, 360.0)
    return d - 360.0 if d > 180.0 else d + 360.0 if d <= -180.0 else d


def _hull(layer: Dict[str, Any]) -> Tuple[float, float, float, float]:
    x, y, w, h = layer["dst_x"], layer["dst_y"], layer["dst_w"], layer["dst_h"]
    if not layer.get("rotation_deg"):
        return x, y, x + w, y + h
    px, py = layer.get("pivot_x", x + w / 2), layer.get("pivot_y", y + h / 2)
    corners = [_rotate(cx, cy, px, py, layer["rotation_deg"]) for cx, cy in ((x, y), (x + w, y), (x, y + h), (x + w, y + h))]
    return min(c[0] for c in corners), min(c[1] for c in corners), max(c[0] for c in corners), max(c[1] for c in corners)


def _number(v: float):
    """An integer where the value is one, so integral geometry keeps the integer layer fields."""
    return int(round(v)) if abs(v - round(v)) < 1e-9 else v


class _Placement:
    """Where a parent's item puts its inline child: the child canvas region `crop` drawn into `dst`
    (on the canvas the parent is expanded onto), then flipped about dst's centre and turned about
    the pivot, as the compositor does with the same child flattened."""

    def __init__(self, show: Show, item, frame, origin: Tuple[int, int], parent_id: str, path: Tuple[str, ...], sized: bool):
        where = " -> ".join(path + (item.source,))
        self.sized = sized
        ax, ay = chroma_align(show.canvas[2])
        box, crop, fit = item_box(item), item.crop, item.fit
        if fit == "cover":
            crop, fit = cover_crop(frame.w, frame.h, box, crop), "stretch"
        placed = place(frame.w, frame.h, crop, box, fit == "contain", ax, ay)
        self.where, self.show, self.align = where, show, (ax, ay)
        self.empty = placed is None
        if placed is None:
            return
        self.crop, d = placed
        self.dst = config.Rect(d.x - origin[0], d.y - origin[1], d.w, d.h)
        self.sx, self.sy = d.w / self.crop.w, d.h / self.crop.h
        # Boxes are whole (chroma) pixels, so even a scale meant to be even differs a little
        # between the axes: what that moves a layer by is checked per layer (apply).
        self.skew = abs(self.sx - self.sy)
        self.rotation = item.rotation
        self.pivot = ((item.pivot[0] - origin[0], item.pivot[1] - origin[1]) if item.pivot is not None
                      else (self.dst.x + d.w / 2, self.dst.y + d.h / 2))
        self.flip_h, self.flip_v = item.flip_h, item.flip_v
        self.opacity = item.opacity
        self.key = f"{parent_id}/{item.id}" if item.id else ""
        self.off = not item.on
        self.filter = config.layer_filter(item.filter) if item.filter else None

    def _refuse(self, what: str):
        raise config.ConfigError(f"scene {self.where}: {what}; drawn inline this cannot be expressed as layers "
                                 f"(\"flatten\": true on '{self.where.rsplit(' -> ', 1)[-1]}' draws it as one picture)")

    def _drawn(self, leaf: Leaf, layer: Dict[str, Any]) -> None:
        """A contain layer as the stretch of what contain draws, from its source's declared size."""
        if layer.get("fit") != "contain" or not self.sized:
            return
        src = self.show.source(leaf.source)
        crop = config.Rect(**layer["crop"]) if "crop" in layer else None
        box = config.Rect(layer["dst_x"], layer["dst_y"], layer["dst_w"], layer["dst_h"])
        placed = place(src.width, src.height, crop, box, True, *self.align) if src.width and src.height else None
        if placed is None:
            self._refuse(f"'{leaf.source}' fits its box by its size, which is not declared")
        crop, dst = placed
        layer.update(dst_x=dst.x, dst_y=dst.y, dst_w=dst.w, dst_h=dst.h, fit="stretch",
                     crop={"x": crop.x, "y": crop.y, "w": crop.w, "h": crop.h})

    def _trim(self, leaf: Leaf, layer: Dict[str, Any]) -> bool:
        """Keeps the layer to the child canvas region the parent shows, as a flattened child's
        frame is; False when nothing of it is left."""
        c = self.crop
        x0, y0, x1, y1 = _hull(layer)
        if x0 >= c.x and y0 >= c.y and x1 <= c.x + c.w and y1 <= c.y + c.h:
            return True
        if x1 <= c.x or y1 <= c.y or x0 >= c.x + c.w or y0 >= c.y + c.h:
            return False
        if layer.get("rotation_deg"):
            self._refuse(f"'{leaf.source}' is turned and crosses the edge of the part of the scene shown")
        if not self.sized:
            return True
        self._drawn(leaf, layer)
        src = self.show.source(leaf.source)
        crop = layer.get("crop") or ({"x": 0, "y": 0, "w": src.width, "h": src.height} if src.width and src.height else None)
        if crop is None:
            self._refuse(f"'{leaf.source}' crosses the edge of the part of the scene shown and its size is not declared")
        x, y, w, h = layer["dst_x"], layer["dst_y"], layer["dst_w"], layer["dst_h"]
        vx0, vy0 = max(x, c.x), max(y, c.y)
        vx1, vy1 = min(x + w, c.x + c.w), min(y + h, c.y + c.h)
        kx, ky = crop["w"] / w, crop["h"] / h
        # The source part that lands in the visible part (mirrored in a flipped layer's box).
        left = (x + w - vx1) if layer.get("flip_h") else (vx0 - x)
        top = (y + h - vy1) if layer.get("flip_v") else (vy0 - y)
        layer["crop"] = {"x": _number(crop["x"] + left * kx), "y": _number(crop["y"] + top * ky),
                         "w": _number((vx1 - vx0) * kx), "h": _number((vy1 - vy0) * ky)}
        layer.update(dst_x=vx0, dst_y=vy0, dst_w=vx1 - vx0, dst_h=vy1 - vy0, fit="stretch")
        return True

    def apply(self, leaf: Leaf, path: Tuple[str, ...]) -> Optional[Leaf]:
        if self.empty:
            return None
        layer = dict(leaf.layer)
        if not self._trim(leaf, layer):
            return None
        # An uneven scale of a turned layer is a shear, which a layer cannot draw, and fits a
        # contain layer to another shape than the flattened child shows. Both are let through where
        # the difference stays within a pixel over the layer (the rounding of the parent's box).
        w, h = layer["dst_w"], layer["dst_h"]
        if layer.get("rotation_deg"):
            px, py = layer.get("pivot_x", layer["dst_x"] + w / 2), layer.get("pivot_y", layer["dst_y"] + h / 2)
            reach = max(math.dist((px, py), corner) for corner in ((layer["dst_x"], layer["dst_y"]), (layer["dst_x"] + w, layer["dst_y"]),
                                                                    (layer["dst_x"], layer["dst_y"] + h), (layer["dst_x"] + w, layer["dst_y"] + h)))
            if self.skew * reach > 1:
                self._refuse(f"'{leaf.source}' is turned inside a box stretched unevenly (a shear)")
        if self.skew * max(w, h) > 1:
            self._drawn(leaf, layer)
        c, d = self.crop, self.dst
        X = lambda v: d.x + (v - c.x) * self.sx
        Y = lambda v: d.y + (v - c.y) * self.sy
        # Each edge is rounded on its own: layers that abut in the child still abut, at any scale.
        x0, x1 = _round(X(layer["dst_x"])), _round(X(layer["dst_x"] + layer["dst_w"]))
        y0, y1 = _round(Y(layer["dst_y"])), _round(Y(layer["dst_y"] + layer["dst_h"]))
        if x1 <= x0 or y1 <= y0:
            return None
        pivot = (X(layer["pivot_x"]), Y(layer["pivot_y"])) if "pivot_x" in layer else None
        rotation = layer.get("rotation_deg", 0.0)
        # The parent's flips mirror the box about dst's centre and the picture in it; a mirror
        # turns the other way.
        if self.flip_h:
            x0, x1 = 2 * d.x + d.w - x1, 2 * d.x + d.w - x0
            pivot = pivot and (2 * d.x + d.w - pivot[0], pivot[1])
        if self.flip_v:
            y0, y1 = 2 * d.y + d.h - y1, 2 * d.y + d.h - y0
            pivot = pivot and (pivot[0], 2 * d.y + d.h - pivot[1])
        for key, flip in (("flip_h", self.flip_h), ("flip_v", self.flip_v)):
            if flip and layer.pop(key, False) is False:
                layer[key] = True
        if self.flip_h != self.flip_v:
            rotation = -rotation
        layer.update(dst_x=x0, dst_y=y0, dst_w=x1 - x0, dst_h=y1 - y0)
        if self.rotation:
            # Two turns are one, by the sum, about the point both leave where it is; the box stays.
            q = pivot or ((x0 + x1) / 2, (y0 + y1) / 2)
            total = _normal(rotation + self.rotation)
            if not rotation:
                pivot = self.pivot
            elif abs(total) < 1e-9:   # they cancel: what is left is a shift of the box
                qx, qy = _rotate(*q, *self.pivot, self.rotation)
                dx, dy = _round(qx - q[0]), _round(qy - q[1])
                layer.update(dst_x=x0 + dx, dst_y=y0 + dy)
                pivot = None
            else:
                qx, qy = _rotate(*q, *self.pivot, self.rotation)
                rqx, rqy = _rotate(*q, 0.0, 0.0, total)
                bx, by = qx - rqx, qy - rqy          # (I - R) P = q' - R q
                s, co = math.sin(math.radians(total)), math.cos(math.radians(total))
                det = (1 - co) ** 2 + s ** 2
                pivot = (((1 - co) * bx - s * by) / det, (s * bx + (1 - co) * by) / det)
            rotation = total
        if rotation:
            layer["rotation_deg"] = rotation
        else:
            layer.pop("rotation_deg", None)
        if pivot is not None and rotation:
            layer["pivot_x"], layer["pivot_y"] = pivot
        else:
            layer.pop("pivot_x", None)
            layer.pop("pivot_y", None)
        opacity = layer.get("opacity", 1.0) * self.opacity
        if opacity < 1:
            layer["opacity"] = opacity
        if self.filter is not None:
            for key in config.layer_filter("auto"):
                layer.pop(key, None)
            layer.update(self.filter)
        if self.key:
            _add_key(layer, self.key, self.off)
        return Leaf(leaf.source, layer, path)


def _add_key(layer: Dict[str, Any], key: str, off: bool) -> None:
    """The layer answers to *key* too (an item of a scene it is drawn inside). One key keeps the
    plain `fade_key` and `off`; more go in `fade_keys`, outermost first, each with its own
    described state: one `off` cannot say "the parent on, the child off" once either is commanded."""
    keys = layer.pop("fade_keys", None)
    if keys is None:
        keys = [{"key": layer.pop("fade_key"), **({"off": True} if layer.pop("off", False) else {})}] if "fade_key" in layer else []
    keys = [{"key": key, **({"off": True} if off else {})}, *keys]
    if len(keys) == 1:
        layer["fade_key"] = key
        if off:
            layer["off"] = True
    else:
        layer["fade_keys"] = keys


def expand(show: Show, scene, *, origin: Tuple[int, int] = (0, 0), sized: bool = True,
           _path: Tuple[str, ...] = ()) -> List[Leaf]:
    """*scene*'s layers on a canvas starting at *origin* of its coordinates, in z order: an item
    of a source is its layer, an item of an inline scene that scene's layers placed by the item.
    *sized* False: what is drawn where, without what needs source sizes (cover crops, fitting by
    size), which a show knows only once its videos are probed (config.with_probed_sizes): enough
    for members, pads, layer counts and the refusals of what layers cannot express."""
    path = _path + (scene.id,)
    leaves: List[Leaf] = []
    for item in scene.items:
        if not show.is_inline(item.source):
            drawn = item if sized or item.fit != "cover" else replace(item, fit="stretch")
            leaves.append(Leaf(item.source, item_layer(show, drawn, len(leaves), scene_id=scene.id, origin=origin), path))
            continue
        child = show.scenes[item.source]
        frame = show.frame(child)
        if item.on is False and not item.id:
            continue
        placement = _Placement(show, item, frame, origin, scene.id, path, sized)
        for leaf in expand(show, child, origin=(frame.x, frame.y), sized=sized, _path=path):
            # An unnamed item described off never draws: nothing could turn it on.
            if leaf.layer.get("off") and "fade_key" not in leaf.layer:
                continue
            mapped = placement.apply(leaf, leaf.path)
            if mapped is not None:
                leaves.append(mapped)
    for z, leaf in enumerate(leaves):
        leaf.layer["z"] = z
    return leaves


def scene_layers(show: Show, scene) -> Dict[str, Dict[str, Any]]:
    """Compositor layers keyed by mixer source name, in z order: the k-th layer of one source in
    the expanded scene reads its k-th alias (config.alias_name) of its pad (a flattened scene's is
    its flatten slot's)."""
    seen: Dict[str, int] = {}
    layers: Dict[str, Dict[str, Any]] = {}
    for leaf in expand(show, scene):
        seen[leaf.source] = seen.get(leaf.source, 0) + 1
        layers[config.alias_name(show.pad(leaf.source), seen[leaf.source])] = leaf.layer
    return layers


def contains_scenes(show: Show, scene) -> bool:
    return any(show.is_inline(item.source) for item in scene.items)


def leaf_sources(show: Show, scene) -> List[str]:
    """The source of each layer *scene* draws, in z order (one pad per occurrence)."""
    if not contains_scenes(show, scene):
        return [item.source for item in scene.items]
    return [leaf.source for leaf in expand(show, scene, sized=False)]


def check_budgets(cfg) -> None:
    """Scenes drawn inside scenes add layers to every compositor that draws the outer one, and
    pads to every slot: both are checked once expanded, naming what added them. A show without
    scenes in scenes is not checked here (its limits are where they were)."""
    show = of(cfg)
    nested = [scene for scene in cfg.scenes if contains_scenes(show, scene)]
    if not nested:
        return
    for scene in nested:
        layers = len(leaf_sources(show, scene))
        if layers > cfg.max_compositor_layers:
            inside = ", ".join(f"{item.source} ({len(leaf_sources(show, show.scenes[item.source]))} layers)"
                               for item in scene.items if show.is_inline(item.source))
            raise config.ConfigError(f"scene '{scene.id}' draws {layers} layers with the scenes inside it ({inside}); "
                                     f"max_compositor_layers is {cfg.max_compositor_layers}")
    pads = sum(n for source, n in cfg.alias_counts.items() if cfg.source(source).kind != "scene") + \
        sum(slot.aliases for slot in cfg.flatten_slots)
    if pads > config.MAX_SOURCES:
        widest = max(nested, key=lambda scene: len(leaf_sources(show, scene)))
        raise config.ConfigError(f"the show needs {pads} compositor pads, one per source and per further use of it in one "
                                 f"scene, above {config.MAX_SOURCES}; scene '{widest.id}' draws the most layers with the scenes "
                                 "inside it")
