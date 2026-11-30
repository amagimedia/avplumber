"""AUX bus layouts as data: cells of the canvas, each drawing the preview ("pvw"), the program
("pgm"), an assigned scene ("slot") or one source ("source"), and the compositions a bus's
mixer_pvw_follow node sets for them. Code finds cells by role, never by position or count."""
from __future__ import annotations

from .config import ConfigError, layer_filter, scene_layers
from .control import source_mask_param
from . import scene_refs, thumbnail

PRESETS = ("pgm_pvw_grid", "source_pages")
ROLES = {"pvw": (), "pgm": (), "slot": ("slot",), "source": ("source",)}   # role: its keys besides the rect
RECT = ("x", "y", "w", "h")


def _even(value):
    return int(value) // 2 * 2


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def grid_cells(cfg):
    """The pgm_pvw_grid preset: PVW and PGM over eight scene slots, in canvas pixels."""
    w, h = cfg.canvas_w, cfg.canvas_h
    xs = [_even(w * i // 4) for i in range(5)]
    ys = [_even(h * i // 4) for i in range(5)]
    cells = [{"role": "pvw", "x": 0, "y": 0, "w": xs[2], "h": ys[2]},
             {"role": "pgm", "x": xs[2], "y": 0, "w": w - xs[2], "h": ys[2]}]
    for i in range(8):
        col, row = i % 4, 2 + i // 4
        cells.append({"role": "slot", "slot": i, "x": xs[col], "y": ys[row],
                      "w": xs[col + 1] - xs[col], "h": ys[row + 1] - ys[row]})
    return cells


def page_grid(cfg):
    """Tiles of one source page: 2 by 6 on a portrait canvas, 4 by 3 on a landscape one."""
    w, h = cfg.canvas_w, cfg.canvas_h
    cols, rows = (2, 6) if h > w else (4, 3)
    cw, ch = w // cols, h // rows
    tw = _even(cw - 4)
    th = _even(tw * 9 / 16)
    if th > ch - 4:
        th = _even(ch - 4)
        tw = _even(th * 16 / 9)
    return [{"x": _even(c * cw + (cw - tw) / 2), "y": _even(r * ch + (ch - th) / 2), "w": tw, "h": th}
            for r in range(rows) for c in range(cols)]


def page_count(cfg):
    return -(-len(cfg.sources) // len(page_grid(cfg)))


def _cell(cfg, cell, where):
    if not isinstance(cell, dict) or cell.get("role") not in ROLES:
        raise ConfigError(f"{where}: role must be one of {', '.join(ROLES)}")
    keys = (*ROLES[cell["role"]], *RECT)
    if set(cell) != {"role", *keys}:
        raise ConfigError(f"{where}: a {cell['role']} cell has role, {', '.join(keys)}")
    if (not all(_integer(cell[k]) and cell[k] >= 0 and cell[k] % 2 == 0 for k in RECT) or not cell["w"] or
            not cell["h"] or cell["x"] + cell["w"] > cfg.canvas_w or cell["y"] + cell["h"] > cfg.canvas_h):
        raise ConfigError(f"{where}: x, y, w and h must be even pixels, w and h positive, "
                          f"inside the {cfg.canvas_w}x{cfg.canvas_h} canvas")
    if "slot" in cell and not (_integer(cell["slot"]) and cell["slot"] >= 0):
        raise ConfigError(f"{where}: slot must be a slot index")
    if "source" in cell and not (_integer(cell["source"]) and 0 <= cell["source"] < len(cfg.sources)):
        raise ConfigError(f"{where}: source must be a source index from 0 to {len(cfg.sources) - 1}")
    return {"role": cell["role"], **{k: cell[k] for k in keys}}


def parse_layout(cfg, spec):
    """*spec* validated and normalized: {"preset": "pgm_pvw_grid"}, {"preset": "source_pages",
    "page"} (0 when it names none) or {"cells": [...]}, whose slot cells number 0 to n-1."""
    if isinstance(spec, dict) and set(spec) == {"cells"} and isinstance(spec["cells"], list) and spec["cells"]:
        cells = [_cell(cfg, c, f"aux cell {i}") for i, c in enumerate(spec["cells"])]
        slots = sorted(c["slot"] for c in cells if c["role"] == "slot")
        if slots != list(range(len(slots))):
            raise ConfigError("aux slot cells must number 0 to n-1, each once")
        return {"cells": cells}
    preset = spec.get("preset") if isinstance(spec, dict) else None
    if preset == "pgm_pvw_grid" and set(spec) == {"preset"}:
        return {"preset": preset}
    if preset == thumbnail.PRESET and set(spec) <= {"preset", "page", "size", "linear_light"}:
        page = spec.get("page", 0)
        if not (_integer(page) and 0 <= page < thumbnail.BANKS):
            raise ConfigError(f"source_thumbnails page must be 0 to {thumbnail.BANKS - 1}")
        if type(spec.get("linear_light", False)) is not bool:
            raise ConfigError("source_thumbnails linear_light must be true or false")
        # Like size, named only when it is not the default, so a stored bank compares equal.
        linear_light = {"linear_light": True} if spec.get("linear_light") else {}
        if "size" not in spec:
            return {"preset": preset, "page": page, **linear_light}
        try:
            return {"preset": preset, "page": page, "size": thumbnail.check_size(spec["size"]), **linear_light}
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
    if preset == "source_pages" and set(spec) <= {"preset", "page"}:
        page = spec.get("page", 0)
        if not (_integer(page) and 0 <= page < page_count(cfg)):
            raise ConfigError(f"source_pages page must be a page from 0 to {page_count(cfg) - 1}")
        return {"preset": preset, "page": page}
    raise ConfigError('aux layout is {"preset": "pgm_pvw_grid"}, {"preset": "source_pages", "page"} '
                      'or {"cells": [{"role", "x", "y", "w", "h"}, ...]}')


def same_kind(a, b):
    """Whether two layouts are one choice for the operator: the same preset (a page is runtime
    state), or the same cells."""
    return a.get("preset", a.get("cells")) == b.get("preset", b.get("cells"))


def layout_cells(cfg, spec, page=0):
    """The cells of a normalized *spec*; a source_pages layout shows *page*."""
    if "cells" in spec:
        return spec["cells"]
    if spec["preset"] == "pgm_pvw_grid":
        return grid_cells(cfg)
    if spec["preset"] == thumbnail.PRESET:
        return thumbnail.cells(cfg, spec.get("page", 0), thumbnail.size_of(spec), spec.get("linear_light", False))
    grid = page_grid(cfg)
    first = page * len(grid)
    return [{"role": "source", "source": first + i, **rect} for i, rect in enumerate(grid[:len(cfg.sources) - first])]


def count(cells, role):
    return sum(c["role"] == role for c in cells)


def draws_program(cfg, specs):
    return any(count(layout_cells(cfg, spec), "pgm") for spec in specs)


PROGRAM_SENTINEL = "program"  # AUX pgm cell → one id meaning the program mix, not on-air sources


def _scene_source_ids(cfg, scene):
    """Logical Source.id values drawn by *scene* (aliases stripped to the physical source id; a
    flattened scene by its slot's pad)."""
    return list(dict.fromkeys(name.split("#", 1)[0] for name in scene_layers(cfg, scene)))


def base_sources(cfg, cells, scenes):
    """Unique Source.id / program sentinel for slot, source and pgm cells (not pvw)."""
    definitions = {s.id: s for s in cfg.scenes}
    ids = []
    for cell in cells:
        if cell["role"] == "source":
            ids.append(cfg.sources[cell["source"]].id)
        elif cell["role"] == "slot" and scenes[cell["slot"]]:
            ids.extend(_scene_source_ids(cfg, definitions[scenes[cell["slot"]]]))
        elif cell["role"] == "pgm":
            ids.append(PROGRAM_SENTINEL)
    return list(dict.fromkeys(ids))


def pvw_sources(cfg, cells):
    """Map scene id → Source.id list for that scene in every pvw cell; empty when none."""
    if not count(cells, "pvw"):
        return {}
    return {scene.id: _scene_source_ids(cfg, scene) for scene in cfg.scenes}


def _layout(layers):
    return {"layers": layers, "active_inputs": source_mask_param(sum(1 << i for i in {l["input"] for l in layers}))}


def _tile(index, rect, z, cfg=None):
    """Input (pad) *index* contained in *rect*: a face sheet's camera picture (the reference its source
    declares), else its whole frame. Bilinear unless the cell asks for a filter: thumbnail banks
    do (thumbnail.cells), and for its average in linear light when they are set to. An area or
    multisample layer moves the whole bus to the compositor's filter entry, which made 18 extra
    AUX at 60 fps run the L4 at its power cap (2026-11-17), so monitoring pages stay bilinear."""
    layer = {"input": index, "dst_x": rect["x"], "dst_y": rect["y"], "dst_w": rect["w"], "dst_h": rect["h"],
             "fit": "contain", "z": z, **layer_filter(rect.get("filter", "")),
             **({"linear_light": True} if rect.get("linear_light") else {})}
    source = cfg.pad_source(index) if cfg is not None and index < cfg.pad_count else None
    reference = (source.picture or {}).get("reference") if source is not None else None
    if reference:
        layer["crop"] = {k: reference[k] for k in ("x", "y", "w", "h")}
    return layer


def _cell_layers(cfg, scene, cell, first_z):
    """One layer per scene item, drawn into *cell*, z from *first_z* in item order. Bilinear
    whatever filter the item asks of program and preview, for the reason _tile gives."""
    filter_keys = layer_filter("auto").keys()
    return [{**{k: v for k, v in layer.items() if k not in filter_keys},
             "input": cfg.pad_index(name), "z": first_z + z,
             "tile": {k: cell[k] for k in RECT},
             "scene_canvas": {"w": cfg.canvas_w, "h": cfg.canvas_h}}
            for z, (name, layer) in enumerate(scene_layers(cfg, scene).items())]


def _scene_layer_count(show, scene):
    """Layers *scene* draws, the scenes drawn inside it included, from the unsized expansion: no
    source size needed, so it holds before config.with_probed_sizes."""
    return len(scene_refs.leaf_sources(show, scene))


def _reserved(cfg, show=None):
    """z values each pvw cell reserves: the largest scene's layer count. *show* is
    scene_refs.of(cfg) when the caller has built it already."""
    show = show or scene_refs.of(cfg)
    return max(_scene_layer_count(show, s) for s in cfg.scenes)


def pvw_layouts(cfg, cells):
    """Every scene's layers in each pvw cell, keyed by scene id: what the follower draws for that
    preview, below base_composition(). Empty layouts when no cell draws the preview."""
    pvw = [c for c in cells if c["role"] == "pvw"]
    # Once per call: it expands every scene, so per scene and cell it made this quadratic.
    reserved = _reserved(cfg)
    return {scene.id: _layout([layer for k, cell in enumerate(pvw)
                               for layer in _cell_layers(cfg, scene, cell, k * reserved)])
            for scene in cfg.scenes}


def base_composition(cfg, cells, scenes):
    """What the preview does not change: slot and source cells in list order, then the pgm cells,
    so the program is drawn over any cell it overlaps; z from above the pvw cells' reserve. *scenes*
    is indexed by slot."""
    definitions = {s.id: s for s in cfg.scenes}
    first = _reserved(cfg) * count(cells, "pvw")
    layers = []
    for cell in [c for c in cells if c["role"] in ("slot", "source")] + [c for c in cells if c["role"] == "pgm"]:
        if cell["role"] != "slot":
            layers.append(_tile(cfg.pad_count if cell["role"] == "pgm" else cfg.pad_index(cfg.sources[cell["source"]].id),
                                cell, first + len(layers), cfg))
        elif scenes[cell["slot"]]:
            layers.extend(_cell_layers(cfg, definitions[scenes[cell["slot"]]], cell, first + len(layers)))
    return _layout(layers)


def layer_count(cfg, cells, scenes):
    """Layers of the largest composition the follower sets: the largest scene in every pvw cell,
    then the base (one per source and pgm cell, an assigned slot's scene in its own).

    Counted, not built: check_assignments runs inside config.parse, before the videos are probed,
    and building the layers (base_composition) refuses what needs their sizes (a cover item, a
    contain layer in a box an inline scene scales unevenly). The count may exceed the built
    layers by one a contain fit rounds to nothing, never fall short; _reserved relies on the same
    bound, so do not switch it to base_composition."""
    show = scene_refs.of(cfg)
    base = sum(1 if c["role"] != "slot" else _scene_layer_count(show, show.scenes[scenes[c["slot"]]])
               for c in cells if c["role"] in ("source", "pgm") or (c["role"] == "slot" and scenes[c["slot"]]))
    return _reserved(cfg, show) * count(cells, "pvw") + base


def check_assignments(cfg, cells, scenes, max_layers):
    """*scenes*, by slot index, must cover every slot cell, name known scenes, and fit *max_layers*."""
    if not isinstance(scenes, (list, tuple)) or len(scenes) < count(cells, "slot"):
        raise ConfigError(f"the layout needs at least {count(cells, 'slot')} scene assignments (null clears a slot)")
    definitions = {s.id for s in cfg.scenes}
    if any(s is not None and (not isinstance(s, str) or s not in definitions) for s in scenes):
        raise ConfigError("aux assignment references an unknown scene")
    layers = layer_count(cfg, cells, scenes)
    if layers > max_layers:
        raise ConfigError(f"the layout needs {layers} layers including {_reserved(cfg) * count(cells, 'pvw')} "
                          f"reserved for PVW; the bus's max_layers is {max_layers}")
