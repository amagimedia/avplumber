"""A scene as an item of another scene, through the show document and the graph: drawn inline when
its flatten is off, as its flattened layer when on (a use never changes it), parsed children first
whatever the document order, cycles and depth refused naming the path, budgets counted after the
expansion, and shows without scenes in scenes left exactly as they were."""
import glob
import json
from pathlib import Path

import pytest

from pyplumber.mixer import aux_layout, flatten
from pyplumber.mixer import config as mixer_config
from pyplumber.mixer.application import MixerOptions, build_application
from pyplumber.mixer.layer_model import item_layer
from test_audio_routing import _api
import test_flatten

ROOT = Path(__file__).resolve().parents[2]
CANVAS = {"width": 1920, "height": 1080, "fps": 50}
SOURCES = test_flatten.SOURCES + [{"id": "cam2", "kind": "video", "path": "/media/cam2.mp4", "width": 1920, "height": 1080}]
FULL = {"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}
PACK = {"id": "pack", "items": [{"id": "lt", "source": "lt", "dst": {"x": 32, "y": 764, "w": 1016, "h": 172}},
                                {"id": "bug", "source": "bug", "position": [1584, 32], "rotation": 8}]}
TWO = {"id": "two", "items": [{"source": "cam", "dst": {"x": 0, "y": 270, "w": 960, "h": 540}},
                              {"source": "cam2", "dst": {"x": 960, "y": 270, "w": 960, "h": 540}}]}
STUDIO = {"id": "studio", "items": [FULL, {"id": "mon", "source": "two", "dst": {"x": 1100, "y": 120, "w": 640, "h": 360},
                                           "rotation": -4, "opacity": 0.9}, {"id": "pack", "source": "pack"}]}


def doc(*scenes, canvas=None, **extra):
    return {"canvas": {**CANVAS, **(canvas or {})}, "sources": SOURCES, "scenes": list(scenes),
            "renditions": [{"id": "record", "target": "program.ts"}], **extra}


def box(x, y, w, h):
    return {"x": x, "y": y, "w": w, "h": h}


def item(source, **extra):
    return {"source": source, "dst": box(0, 0, 64, 36), **extra}


def scene_layers(cfg, scene_id):
    return mixer_config.scene_layers(cfg, next(s for s in cfg.scenes if s.id == scene_id))


def test_the_document_order_does_not_matter():
    first = mixer_config.parse(doc(STUDIO, PACK, TWO))
    last = mixer_config.parse(doc(TWO, PACK, STUDIO))
    assert scene_layers(first, "studio") == scene_layers(last, "studio")
    assert [s.id for s in first.scenes] == ["studio", "pack", "two"] and [s.id for s in first.sources] == [s["id"] for s in SOURCES]
    # An inline scene is never a source: no pad, no input chain, no picker entry.
    assert "pack" not in first.alias_counts and not first.flattened


def test_an_inline_child_and_the_same_child_flattened_put_the_picture_in_the_same_place():
    inline = mixer_config.parse(doc(STUDIO, PACK, TWO))
    flat = mixer_config.parse(doc(STUDIO, {**PACK, "flatten": True}, TWO))
    layers = scene_layers(inline, "studio")
    assert list(layers) == ["cam", "cam#2", "cam2", "lt", "bug"]
    assert [layers[k]["z"] for k in layers] == [0, 1, 2, 3, 4]
    pack = flat.flattened[0]
    assert pack.id == "pack" and pack.members == ("lt", "bug") and pack.built
    flat_layers = scene_layers(flat, "studio")
    # The flattened pack is read from its flatten slot's pad.
    assert list(flat_layers) == ["cam", "cam#2", "cam2", "~flat0"] and flat.pad_of("pack") == "~flat0"
    # The flattened pack sits on its content bounds, 1:1, which is where its items sit inline.
    origin, size = pack.origin, (pack.width, pack.height)
    placed = flat_layers["~flat0"]
    assert (placed["dst_x"], placed["dst_y"], placed["dst_w"], placed["dst_h"]) == (*origin, *size)
    for name in ("lt", "bug"):
        on_its_canvas = next(l for l in flatten.flat_layers(flat, pack) if l["input"] == flat.pad_index(name))
        assert (on_its_canvas["dst_x"] + origin[0], on_its_canvas["dst_y"] + origin[1]) == (layers[name]["dst_x"], layers[name]["dst_y"])
    # The group's item answers to mixer.item in both forms: per layer inline, on the one layer flattened.
    assert layers["lt"]["fade_keys"] == [{"key": "studio/pack"}, {"key": "pack/lt"}] and placed["fade_key"] == "studio/pack"


def test_a_flattened_scene_draws_scenes_inline_and_its_members_are_their_sources():
    gfx = {"id": "gfx", "flatten": True, "items": [{"id": "pk", "source": "pack"},
                                                   {"source": "ticker", "dst": box(0, 968, 1920, 80)}]}
    cfg = mixer_config.parse(doc({"id": "pgm", "items": [FULL]}, gfx, PACK, dsk={"keys": [{"id": "GFX", "source": "gfx"}]}))
    gfx_flat = cfg.flattened[0]
    assert gfx_flat.members == ("lt", "bug", "ticker")
    layers = flatten.flat_layers(cfg, gfx_flat)
    assert [l["input"] for l in layers] == [cfg.pad_index(m) for m in ("lt", "bug", "ticker")] and [l["z"] for l in layers] == [0, 1, 2]
    assert layers[0]["fade_keys"] == [{"key": "gfx/pk"}, {"key": "pack/lt"}]
    assert (layers[0]["dst_x"], layers[0]["dst_y"]) == (32 - gfx_flat.origin[0], 764 - gfx_flat.origin[1])


def test_an_inline_child_may_hold_a_flattened_scene():
    corner = {"id": "corner", "items": [{"source": "pack", "dst": box(0, 0, 960, 540)}, FULL]}
    cfg = mixer_config.parse(doc({"id": "pgm", "items": [{"source": "corner"}]}, corner, {**PACK, "flatten": True}))
    layers = scene_layers(cfg, "pgm")
    assert list(layers) == ["~flat0", "cam"] and layers["~flat0"]["blend"] is True


@pytest.mark.parametrize("scenes,message", [
    ([{"id": "a", "items": [item("a")]}], "a scene cannot contain itself: a -> a"),
    ([{"id": "a", "items": [item("b")]}, {"id": "b", "items": [item("a")]}], "a scene cannot contain itself: a -> b -> a"),
    ([{"id": "a", "items": [item("b")]}, {"id": "b", "flatten": True, "items": [item("c")]}, {"id": "c", "items": [item("a")]}],
     "a scene cannot contain itself: a -> b -> c -> a"),
    ([{"id": "f1", "flatten": True, "items": [item("mid")]}, {"id": "mid", "items": [item("f2")]},
      {"id": "f2", "flatten": True, "items": [item("lt")]}],
     "flattened scene 'f2' is drawn inside flattened scene 'f1' through f1 -> mid -> f2"),
    ([{"id": "s0", "items": [item("s1")]}, {"id": "s1", "items": [item("s2")]}, {"id": "s2", "items": [item("s3")]},
      {"id": "s3", "items": [item("s4")]}, {"id": "s4", "items": [item("s5")]}, {"id": "s5", "items": [item("lt")]}],
     r"scenes nest 5 deep: s0 -> s1 -> s2 -> s3 -> s4 -> s5; canvas.scene_max_depth is 4"),
])
def test_cycles_and_depth_are_refused_naming_the_path(scenes, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        mixer_config.parse(doc(*scenes))


def test_the_depth_limit_is_a_canvas_setting():
    chain = [{"id": f"s{k}", "items": [item(f"s{k + 1}")]} for k in range(5)] + [{"id": "s5", "items": [item("lt")]}]
    cfg = mixer_config.parse(doc(*chain, canvas={"scene_max_depth": 5}))
    assert cfg.scene_max_depth == 5 and list(scene_layers(cfg, "s0")) == ["lt"]
    for bad in (0, 9, "4", True, 2.0):
        with pytest.raises(mixer_config.ConfigError, match="canvas.scene_max_depth must be a whole number from 1 to 8"):
            mixer_config.parse(doc(*chain, canvas={"scene_max_depth": bad}))


def test_budgets_count_the_expanded_layers_and_pads():
    many = {"id": "many", "items": [item("lt", dst=box(2 * k, 0, 2, 2)) for k in range(100)]}
    with pytest.raises(mixer_config.ConfigError, match=r"scene 'pgm' draws 201 layers with the scenes inside it "
                                                       r"\(many \(100 layers\), many \(100 layers\)\); max_compositor_layers is 200"):
        mixer_config.parse(doc({"id": "pgm", "items": [FULL, {"source": "many"}, {"source": "many"}]}, many, max_compositor_layers=200))
    with pytest.raises(mixer_config.ConfigError, match="the show needs .* compositor pads.*above 256; scene 'pgm'"):
        mixer_config.parse(doc({"id": "pgm", "items": [{"source": "many"}] * 3}, many))


def test_a_scene_and_its_aux_cells_reserve_the_expanded_layers():
    cfg = mixer_config.parse(doc(STUDIO, PACK, TWO))
    assert aux_layout._reserved(cfg) == 5
    cell = {"x": 0, "y": 0, "w": 960, "h": 540}
    cells = aux_layout._cell_layers(cfg, cfg.scenes[0], cell, 10)
    indices = {s.id: i for i, s in enumerate(cfg.sources)}
    assert [c["input"] for c in cells] == [indices[s] for s in ("cam", "cam", "cam2", "lt", "bug")]
    assert [c["z"] for c in cells] == list(range(10, 15)) and all(c["tile"] == cell for c in cells)



UNSIZED = {"id": "cam", "kind": "video", "path": "/media/unsized.mp4"}   # its size known once probed
MONITOR = [{"id": "monitor", "target": "janus", "port": 15000}]


def _aux_show(*scenes, assigned):
    return {**doc(*scenes), "sources": [UNSIZED],
            "aux_buses": [{"id": "mv", "scenes": list(assigned), "renditions": MONITOR}]}


def _probed(cfg):
    return mixer_config.with_probed_sizes(cfg, probe=lambda location: (1920, 1080))


def test_an_aux_scene_whose_inline_child_needs_source_sizes_parses_before_probing():
    # The PiP's 500x300 box rounds to an uneven scale, so its contain layer is resolved from the
    # probed size; the AUX budget is checked inside parse, before probing, from counts alone.
    child = {"id": "c", "items": [{"source": "cam", "dst": box(0, 0, 1920, 1080)}]}
    parent = {"id": "p", "items": [{"source": "cam", "dst": box(0, 0, 1920, 1080)},
                                   {"source": "c", "dst": box(100, 100, 500, 300)}]}
    cfg = mixer_config.parse(_aux_show(parent, child, assigned=["p"]))
    pip = mixer_config.scene_layers(_probed(cfg), next(s for s in cfg.scenes if s.id == "p"))["cam#2"]
    assert ((pip["dst_x"], pip["dst_y"], pip["dst_w"], pip["dst_h"], pip["fit"]) == (100, 110, 500, 280, "stretch"))
    # So does a cover item of the unsized video.
    cover = {"id": "c", "items": [{"source": "cam", "dst": box(0, 0, 960, 1080), "fit": "cover"}]}
    assert mixer_config.parse(_aux_show(cover, assigned=["c"])).aux_buses[0].scenes[0] == "c"


@pytest.mark.parametrize("assigned", [["studio", "pack", None, "two"], ["studio"] * 8, []])
def test_aux_layer_count_equals_the_built_layers(assigned):
    """layer_count counts from the unsized expansion; on a probed show it must match what
    base_composition builds, so the two cannot drift apart."""
    cfg = _probed(mixer_config.parse({**doc(STUDIO, PACK, TWO), "aux_buses": [{"id": "mv", "renditions": MONITOR}]}))
    cells = aux_layout.grid_cells(cfg)
    scenes = assigned + [None] * (8 - len(assigned))
    built = len(aux_layout.base_composition(cfg, cells, scenes)["layers"])
    assert aux_layout.layer_count(cfg, cells, scenes) == aux_layout._reserved(cfg) * aux_layout.count(cells, "pvw") + built


def test_pvw_layouts_reserve_the_largest_expanded_scene_per_cell():
    cfg = mixer_config.parse(doc(STUDIO, PACK, TWO))
    cells = [{"role": "pvw", **box(0, 0, 960, 540)}, {"role": "pvw", **box(960, 0, 960, 540)}]
    layers = aux_layout.pvw_layouts(cfg, cells)["two"]["layers"]
    assert [l["z"] for l in layers] == [0, 1, 5, 6]



def _old_scene_layers(cfg, scene):
    """scene_layers as it was before scenes could hold scenes (item order, occurrence aliases)."""
    seen, layers = {}, {}
    for z, it in enumerate(scene.items):
        seen[it.source] = seen.get(it.source, 0) + 1
        layers[mixer_config.alias_name(cfg.pad_of(it.source), seen[it.source])] = item_layer(cfg, it, z, scene_id=scene.id)
    return layers


@pytest.mark.parametrize("path", sorted(glob.glob(str(ROOT / "demos/mixer*/config.example*.json"))))
def test_shows_without_scenes_in_scenes_are_byte_identical(path):
    cfg = mixer_config.with_probed_sizes(mixer_config.load(path), probe=lambda location: (1920, 1080))
    for scene in cfg.scenes:
        assert json.dumps(mixer_config.scene_layers(cfg, scene)) == json.dumps(_old_scene_layers(cfg, scene))
    for flat in cfg.flattened:
        scene = next(s for s in cfg.scenes if s.id == flat.id)
        old = [{**item_layer(cfg, it, z, scene_id=scene.id, origin=flat.origin), "input": cfg.pad_index(it.source)}
               for z, it in enumerate(scene.items)]
        assert json.dumps(flatten.flat_layers(cfg, flat)) == json.dumps(old)
    old_counts = {s.id: max([1] + [sum(it.source == s.id for it in sc.items) for sc in cfg.scenes]) for s in cfg.sources}
    assert cfg.alias_counts == old_counts
    assert aux_layout._reserved(cfg) == max(len(s.items) for s in cfg.scenes)


def test_a_flattened_scene_reached_through_an_inline_child_is_drawn_every_tick(native_boundary):
    """`pack` is drawn only through `mid`, drawn inline by `top`: still every tick, key or not (taken
    for on demand, nothing would subscribe to it)."""
    nodes, builder = native_boundary
    mid = {"id": "mid", "items": [{"source": "cam", "dst": box(0, 0, 960, 540)}, {"id": "pack", "source": "pack"}]}
    top = {"id": "top", "items": [FULL, {"id": "mid", "source": "mid", "dst": box(0, 0, 1920, 1080)}]}
    for extra in ({}, {"dsk": {"keys": [{"id": "GFX", "source": "pack"}]}}):
        document = doc(top, mid, {**PACK, "flatten": True}, **extra)
        app = build_application(mixer_config.parse(document), MixerOptions(), api=_api(nodes, builder))
        scene = next(json.loads(e.split(" ", 3)[3]) for e in app.avp.events if e.startswith("mixer.scene mixer top "))
        assert "~flat0" in scene["sources"]
        assert "consumers" not in app.avp.nodes["mixer_flat0"]
        if extra:
            assert app.avp.nodes["dsk_comp"]["demand_inputs"] == []


def test_scene_info_names_labels_descriptions_flatten_and_nesting_only_where_there_are_any():
    """What a control surface shows about a scene: its words, its flatten (and the keys that force
    it on), the scenes it draws and those it is drawn in, and its items. Plain scenes add nothing to
    the settings."""
    plain = {"id": "plain", "items": [FULL]}
    cfg = mixer_config.parse(doc(plain, {**STUDIO, "label": "Studio", "description": "Camera, monitor, pack"},
                                 {**PACK, "flatten": True}, TWO,
                                 dsk={"keys": [{"id": "gfx", "source": "pack"}]}))
    info = cfg.settings()["scene_info"]
    assert "plain" not in info
    assert info["studio"] == {"label": "Studio", "description": "Camera, monitor, pack",
                              "uses": [{"scene": "two", "flattened": False}, {"scene": "pack", "flattened": True}],
                              "items": [{"source": "cam"}, {"id": "mon", "source": "two"}, {"id": "pack", "source": "pack"}]}
    assert info["pack"] == {"flatten": True, "keyed_by": ["gfx"], "used_by": ["studio"],
                            "items": [{"id": "lt", "source": "lt"}, {"id": "bug", "source": "bug"}]}
    assert info["two"] == {"used_by": ["studio"], "items": [{"source": "cam"}, {"source": "cam2"}]}
    assert "scene_info" not in mixer_config.parse(doc(plain)).settings()
    with pytest.raises(mixer_config.ConfigError, match="description"):
        mixer_config.parse(doc({**plain, "description": 3}))


def test_scene_sources_lists_leaf_pads_for_every_scene_including_plain():
    """Control surfaces filter sources by scene; plain scenes are omitted from scene_info, so
    settings.scene_sources carries every scene's pads (nested scenes expanded to members, not
    flatten slots)."""
    plain = {"id": "plain", "items": [FULL]}
    cfg = mixer_config.parse(doc(plain, STUDIO, {**PACK, "flatten": True}, TWO))
    pads = cfg.settings()["scene_sources"]
    assert pads["plain"] == ["cam"]
    assert pads["two"] == ["cam", "cam2"]
    assert pads["studio"] == ["cam", "cam2", "lt", "bug"]
    assert pads["pack"] == ["lt", "bug"]
    assert mixer_config.parse(doc(plain)).settings()["scene_sources"] == {"plain": ["cam"]}
