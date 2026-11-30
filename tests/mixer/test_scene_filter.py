"""A scene item's resampling filter: parsed from the show, sent to the program/preview compositors
as the layer's `filter` (compositor_layers.hpp parseFilterFromJson), kept off AUX multiview
cells, and asked for by the demo's grid scenes and the generic mixer's (CLI and make_config.py)."""
import json

import pytest

from demos.mixer.demo_recipe import LAYOUTS, scenes as demo_scenes
from pyplumber.mixer import config as mixer_config
from pyplumber.mixer.application import MixerOptions, build_application
from pyplumber.mixer.aux_layout import base_composition, grid_cells, pvw_layouts
from pyplumber.mixer.cli import _define_scenes
from pyplumber.mixer.tools import make_config
from test_audio_routing import _api
from test_graph import CONFIG


def _show(**extra):
    item = {**CONFIG["scenes"][0]["items"][0], **extra}
    return mixer_config.parse({"canvas": CONFIG["canvas"], "sources": [CONFIG["sources"][0]],
                               "scenes": [{"id": "full", "items": [item]}],
                               "renditions": [{"id": "record", "target": "program.ts"}]})


@pytest.mark.parametrize("name", [*mixer_config.SCALE_FILTERS, None])
def test_scene_item_filter_reaches_the_layer(name):
    cfg = _show(**({"filter": name} if name else {}))
    layer = mixer_config.scene_layers(cfg, cfg.scenes[0])["cam"]
    assert {k: layer[k] for k in ("filter", "samples") if k in layer} == ({"filter": name, "samples": 4} if name else {})


@pytest.mark.parametrize("value", ["lanczos", "Auto", 1, True, None, ["auto"]])
def test_bad_scene_item_filter_is_rejected(value):
    with pytest.raises(mixer_config.ConfigError, match=r"items\[0\]: filter must be one of"):
        _show(filter=value)


def test_scene_item_filter_reaches_the_compositors(native_boundary):
    nodes, builder = native_boundary
    app = build_application(_show(filter="auto"), MixerOptions(), api=_api(nodes, builder))
    command = next(e for e in app.avp.events if e.startswith("mixer.scene mixer full "))
    layer = json.loads(command.split(" ", 3)[3])["sources"]["cam"]
    assert (layer["filter"], layer["samples"]) == ("auto", 4)
    initial = app.avp.nodes["mixer_comp_a"]["layers"][0]   # program's compositor, before any scene command
    assert (initial["filter"], initial["samples"]) == ("auto", 4)


def test_aux_cells_of_a_filtered_scene_stay_bilinear():
    """A filtered layer moves a whole compositor to its filter entry; AUX multiview stays off it."""
    cfg = _show(filter="area")
    cells = grid_cells(cfg)
    layers = (pvw_layouts(cfg, cells)["full"]["layers"] +
              base_composition(cfg, cells, ["full"] * 8)["layers"])
    assert layers and not any({"filter", "samples"} & set(layer) for layer in layers)


def test_demo_grid_scenes_ask_for_auto_and_the_others_do_not():
    sources = [{"id": f"s{i}", "kind": "video"} for i in range(63)] + [{"id": "page", "kind": "browser"}]
    weights = {layout: 1 for layout in LAYOUTS}
    result = demo_scenes(sources, 1920, 1080, len(LAYOUTS) * 2, weights, seed=7)
    for scene in result:
        filters = {item.get("filter") for item in scene["items"]}
        assert filters == ({"area"} if scene["id"].startswith("grid_") else {None}), scene["id"]
    assert {scene["id"].rsplit("_", 1)[0] for scene in result} == set(LAYOUTS)


@pytest.mark.parametrize("input_count, routed", [(5, False), (17, True)])
def test_generic_cli_grid_layers_are_area_filtered(input_count, routed):
    """tools/layouts.py grid pages, which the generic CLI and make_config.py both draw from."""
    class Mixer:
        def __init__(self):
            self.scenes = {}

        def add_scene(self, name, sources, routes):
            self.scenes[name] = sources

    mixer = Mixer()
    _define_scenes(mixer, input_count, routed)
    for name, sources in mixer.scenes.items():
        expected = mixer_config.layer_filter("area" if name.startswith("grid_") else "")
        for layer in sources.values():
            assert {key: layer[key] for key in ("filter", "samples") if key in layer} == expected, name


def test_generated_show_grid_items_are_area_filtered():
    doc = make_config.generate(["--canvas", "1920x1080", "a=/m/a.mp4", "b=/m/b.mp4", "c=/m/c.mp4"])
    cfg = mixer_config.parse(doc)
    for scene in cfg.scenes:
        grid = scene.id.startswith("grid_")
        assert {item.filter for item in scene.items} == {"area" if grid else ""}, scene.id
        layers = mixer_config.scene_layers(cfg, scene).values()
        assert all(layer.get("filter") == ("area" if grid else None) for layer in layers), scene.id
