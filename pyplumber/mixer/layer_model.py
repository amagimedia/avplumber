"""One layer model for everything the mixer places: scene items, upstream keys, downstream keys
and the members of a flattened scene (a combo).

An item names a source and how it is drawn: its box (``dst``, or ``position`` with ``scale``),
``fit``, ``crop``, ``pad``, ``rotation`` about a ``pivot``, flips, ``filter``, ``blend`` and
``opacity``. `parse_item` reads one from a show document and `item_layer` turns it into the layer
description a compositor takes. A field the document leaves out leaves nothing in the layer, so a
show written before a field existed keeps its layer JSON and composition revisions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from .config import Rect


class _Config:
    """pyplumber.mixer.config, looked up when used: config imports this module while it loads, and
    this module must load whichever of the two is imported first."""
    def __getattr__(self, name):
        from . import config as module
        return getattr(module, name)


config = _Config()


@dataclass(frozen=True)
class Pad:
    """A transparent margin inside an item's box, in pixels."""
    l: int = 0
    t: int = 0
    r: int = 0
    b: int = 0


@dataclass(frozen=True)
class Item:
    source: str
    dst: Rect                     # the box; `position` and `scale` are another way to write it
    fit: str = "contain"
    crop: Optional[Rect] = None
    blend: bool = False           # honour source alpha, e.g. transparent browser graphics
    rotation: float = 0.0         # degrees, clockwise, about `pivot` (the box's centre when None)
    pivot: Optional[Tuple[float, float]] = None   # scene-canvas pixels
    debug: bool = False           # draw the compositor's debug overlay over this item, from its source's metadata
    flip_h: bool = False          # mirrored left to right in its box, before the rotation
    flip_v: bool = False          # mirrored top to bottom (both flips: a half turn)
    filter: str = ""              # SCALE_FILTERS name; "" draws bilinear without naming it
    id: str = ""                  # what mixer.item calls it, unique in its scene
    on: bool = True               # False: defined but not drawn until mixer.item turns it on
    opacity: float = 1.0          # in (0, 1]
    pad: Optional[Pad] = None
    position: Optional[Tuple[int, int]] = None      # as written, for editors: the box's top-left corner
    scale: Optional[Tuple[float, float]] = None     # as written, for editors: of the crop or the source


def blend_default(source) -> bool:
    """Whether an item of *source* blends unless it says otherwise: a source declared with alpha,
    a flattened scene or a browser page is drawn for its alpha. Pages are mostly graphics with a
    transparent background, so they key over the layers beneath; an item with "blend": false
    draws a page opaque (over black where it is transparent), on the hardware-filtered path."""
    return source.alpha or source.kind in ("scene", "browser")


def yuva_stored(alpha_layer: str, source) -> bool:
    """Whether *source*'s frames are alpha layers in the canvas's own format, with chroma and its
    alpha at chroma resolution: a flattened scene, or a source declared with alpha when the
    show's resolved canvas.alpha_layer (*alpha_layer*) is "yuva". (A source that ends on the
    fallback chain is packed after all; placing it on the chroma grid costs it nothing.)"""
    return source.kind == "scene" or bool(source.alpha) and alpha_layer == "yuva"


def natural_size(source, crop) -> Optional[Tuple[int, int]]:
    """What an item of *source* shows at 1:1: its crop, else the source's size when known."""
    if crop is not None:
        return crop.w, crop.h
    return (source.width, source.height) if source.width and source.height else None


def _pair(value, where: str, what: str) -> Sequence[Any]:
    """[x, y], {"x", "y"} or, for a scale, one number for both."""
    if isinstance(value, dict) and set(value) == {"x", "y"}:
        value = [value["x"], value["y"]]
    if config._finite_number(value) and what == "scale":
        value = [value, value]
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(map(config._finite_number, value)):
        raise config.ConfigError(f"{where}: {what} must be [x, y]" + (" or one number" if what == "scale" else ""))
    return value


def _pad(value, where: str) -> Optional[Pad]:
    if value is None:
        return None
    sides = [value] * 4 if isinstance(value, int) and not isinstance(value, bool) else (
        [value.get(k, 0) for k in "ltrb"] if isinstance(value, dict) and set(value) <= set("ltrb") else None)
    if sides is None or any(not isinstance(v, int) or isinstance(v, bool) or v < 0 for v in sides):
        raise config.ConfigError(f"{where}: pad must be a number of pixels or {{l, t, r, b}}, none negative")
    return Pad(*sides)


def parse_item(it: Any, where: str, sources: Dict[str, Any], *, canvas: Tuple[int, int, str],
               force_blend: bool = False, placements: Optional[Dict[str, Any]] = None, alpha_layer: str = "bgra") -> Item:
    """One item of a show document. *sources* maps the ids an item may name to their Source;
    *canvas* is (width, height, working format). *force_blend*: a downstream key, which always
    blends. *placements*: by source id, the box of an item that gives none: a flattened scene
    sits where it was authored. *alpha_layer*: the show's resolved canvas.alpha_layer."""
    C = config
    if not isinstance(it, dict) or it.get("source") not in sources:
        raise C.ConfigError(f"{where}: unknown source '{it.get('source') if isinstance(it, dict) else it}'")
    source = sources[it["source"]]
    fit = it.get("fit", "contain")
    if fit not in C.FITS:
        raise C.ConfigError(f"{where}: fit must be one of {C.FITS}")
    crop = C._rect(it["crop"], where + ".crop") if "crop" in it else None
    blend = it.get("blend", blend_default(source))
    if not isinstance(blend, bool):
        raise C.ConfigError(f"{where}: blend must be a boolean")
    if blend and not source.has_alpha:
        # The compositor would draw it opaque anyway: said here, not left to look like a key.
        raise C.ConfigError(f"{where}: blend needs a source with alpha, and '{source.id}' has none "
                            "(declare \"alpha\" on it, or leave blend out)")
    rotation, pivot = C._rotation(it, where)
    debug = it.get("debug", False)
    if not isinstance(debug, bool):
        raise C.ConfigError(f"{where}: debug must be a boolean")
    flips = {key: it.get(key, False) for key in ("flip_h", "flip_v")}
    if not all(isinstance(v, bool) for v in flips.values()):
        raise C.ConfigError(f"{where}: flip_h and flip_v must be booleans")
    scale_filter = it.get("filter", "")
    if scale_filter not in ("", *C.SCALE_FILTERS):
        raise C.ConfigError(f"{where}: filter must be one of {C.SCALE_FILTERS}")
    item_id = it.get("id", "")
    if item_id != "" and (C.protocol_name(item_id, f"{where}: id") and "/" in item_id):
        raise C.ConfigError(f"{where}: id must not contain '/'")
    on = it.get("on", True)
    if not isinstance(on, bool):
        raise C.ConfigError(f"{where}: on must be a boolean")
    opacity = it.get("opacity", 1.0)
    if not C._finite_number(opacity) or not 0 < opacity <= 1:
        raise C.ConfigError(f"{where}: opacity must be above 0 and at most 1 (on: false leaves an item out)")
    pad = _pad(it.get("pad"), where)
    position = scale = None
    size = natural_size(source, crop)
    if "position" in it or "scale" in it:
        if "dst" in it or "position" not in it:
            raise C.ConfigError(f"{where}: give dst, or position with an optional scale")
        if size is None:
            raise C.ConfigError(f"{where}: position needs the size of '{source.id}' (declare width and height, or give dst)")
        (px, py), (sx, sy) = _pair(it["position"], where, "position"), _pair(it.get("scale", 1), where, "scale")
        position, scale = (int(px), int(py)), (float(sx), float(sy))
        if not all(v > 0 for v in scale):
            raise C.ConfigError(f"{where}: scale must be positive")
        dst = C.Rect(position[0], position[1], max(1, round(size[0] * scale[0])), max(1, round(size[1] * scale[1])))
    elif "dst" in it:
        dst = C._rect(it["dst"], where + ".dst")
    elif placements and source.id in placements:
        dst = placements[source.id]
    else:
        raise C.ConfigError(f"{where}: dst, or position, required")
    if pad and (pad.l + pad.r >= dst.w or pad.t + pad.b >= dst.h):
        raise C.ConfigError(f"{where}: pad leaves nothing of the {dst.w}x{dst.h} box")
    if yuva_stored(alpha_layer, source) and size == (dst.w, dst.h) and not pad and not rotation and not any(flips.values()):
        # A copy of an alpha layer keeps its chroma samples and their alpha as they are, so it sits
        # on the chroma grid: at an odd offset every chroma sample would be resampled by half a
        # sample, a soft edge where the same graphic drawn directly has a sharp one. One pixel of
        # position is not visible.
        dst = C.Rect(dst.x & ~1, dst.y & ~1 if canvas[2] in ("nv12", "p010le") else dst.y, dst.w, dst.h)
    return Item(str(it["source"]), dst, fit, crop, blend or force_blend, rotation, pivot, debug, **flips,
                filter=scale_filter, id=item_id, on=on, opacity=float(opacity), pad=pad, position=position, scale=scale)


def cover_crop(src_w: int, src_h: int, dst, crop):
    """The centred region of the (cropped) source with the box's aspect."""
    base = crop or config.Rect(0, 0, src_w, src_h)
    if base.w * dst.h > base.h * dst.w:           # source wider than the box: trim the sides
        w = max(2, (base.h * dst.w // dst.h) & ~1)
        return config.Rect(base.x + (base.w - w) // 2, base.y, w, base.h)
    h = max(2, (base.w * dst.h // dst.w) & ~1)    # taller: trim top and bottom
    return config.Rect(base.x, base.y + (base.h - h) // 2, base.w, h)


def item_box(item: Item):
    """Where the item draws: its box without the pad."""
    if not item.pad:
        return item.dst
    p = item.pad
    return config.Rect(item.dst.x + p.l, item.dst.y + p.t, item.dst.w - p.l - p.r, item.dst.h - p.t - p.b)


def item_bounds(item: Item) -> Tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of what the item may cover: its box, or the hull of the rotated box with
    the pixel its soft edge reaches past the quad."""
    box = item_box(item)
    corners = [(box.x, box.y), (box.x + box.w, box.y), (box.x, box.y + box.h), (box.x + box.w, box.y + box.h)]
    if not item.rotation:
        return box.x, box.y, box.x + box.w, box.y + box.h
    px, py = item.pivot if item.pivot is not None else (box.x + box.w / 2, box.y + box.h / 2)
    s, c = math.sin(math.radians(item.rotation)), math.cos(math.radians(item.rotation))
    corners = [(px + (x - px) * c - (y - py) * s, py + (x - px) * s + (y - py) * c) for x, y in corners]
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    return min(xs) - 1, min(ys) - 1, max(xs) + 1, max(ys) + 1


def item_layer(cfg, item: Item, z: int, *, scene_id: str, origin: Tuple[int, int] = (0, 0)) -> Dict[str, Any]:
    """The compositor layer of *item*, drawn at order *z*. *origin*: where the canvas it is drawn
    on starts in the item's coordinates (a flattened scene's own canvas). An item with an `id`
    carries it as ``fade_key`` "<scene>/<item>", the name its on/off and fade state is kept under
    wherever the scene is drawn. It is never a ``move_id``: a move pairs layers by source, and
    naming an item for control must not turn a layer that glides into one that fades."""
    box = item_box(item)
    layer: Dict[str, Any] = {"dst_x": box.x - origin[0], "dst_y": box.y - origin[1],
                             "dst_w": box.w, "dst_h": box.h, "z": z}
    if item.blend:
        layer["blend"] = True
    crop = item.crop
    if item.fit == "cover":
        src = cfg.source(item.source)
        if not (src.width and src.height):
            raise config.ConfigError(f"scene '{scene_id}': cover of '{src.id}' needs its size (see with_probed_sizes)")
        crop = cover_crop(src.width, src.height, box, crop)
        layer["fit"] = "stretch"
    else:
        layer["fit"] = item.fit
    if crop is not None:
        layer["crop"] = {"x": crop.x, "y": crop.y, "w": crop.w, "h": crop.h}
    if item.rotation:   # only when set: unrotated compositions keep their JSON and revision
        layer["rotation_deg"] = item.rotation
        if item.pivot is not None:
            layer["pivot_x"], layer["pivot_y"] = item.pivot[0] - origin[0], item.pivot[1] - origin[1]
    if item.debug:      # only when set, like rotation
        layer["debug"] = True
    for key in ("flip_h", "flip_v"):
        if getattr(item, key):
            layer[key] = True
    layer.update(config.layer_filter(item.filter))   # only when set, like rotation
    if item.opacity < 1:
        layer["opacity"] = item.opacity
    if not item.on:
        layer["off"] = True
    if item.id:
        layer["fade_key"] = f"{scene_id}/{item.id}"
    return layer
