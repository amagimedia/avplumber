"""Downstream keys as slots over a pool of alpha sources (pyplumber/mixer/dsk.py); the C++ slot
state (key_slots.hpp) is tests/mixer/test_key_slots.cpp, run by test_items.py."""
import json

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer.application import MixerOptions, build_application
from test_audio_routing import _api

CANVAS = {"width": 1920, "height": 1080, "fps": 50}
SOURCES = [
    {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
    {"id": "page", "kind": "browser", "color": "sdr", "url": "https://example.org/lt", "width": 1920, "height": 1080},
    {"id": "ndi_gfx", "kind": "ndi", "name": "HOST (graphics)", "alpha": True, "color": "sdr", "width": 1920, "height": 1080},
    {"id": "prores", "kind": "video", "path": "/media/lower3rd.mov", "alpha": True, "color": "sdr", "width": 1920, "height": 1080},
    {"id": "logo", "kind": "video", "path": "/media/logo.png", "alpha": True, "color": "sdr", "width": 400, "height": 200},
    {"id": "bug", "kind": "video", "path": "/media/shapes.mov", "alpha": True, "color": "sdr", "width": 320, "height": 240},
]
# A combo built only from non-browser alpha inputs, each with its own transform.
COMBO = {"id": "graphics", "flatten": True, "items": [
    {"id": "lt", "source": "prores", "dst": {"x": 0, "y": 700, "w": 1920, "h": 380}, "crop": {"x": 0, "y": 700, "w": 1920, "h": 380}},
    {"id": "logo", "source": "logo", "position": [1600, 40], "scale": 0.5, "opacity": 0.8},
    {"id": "bug", "source": "bug", "dst": {"x": 40, "y": 40, "w": 160, "h": 120}, "rotation": 10, "flip_h": True}]}
FULL = {"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}
KEYS = [
    {"id": "lower", "source": "page", "dst": {"x": 0, "y": 800, "w": 1920, "h": 280}, "crop": {"x": 0, "y": 800, "w": 1920, "h": 280}},
    {"id": "lower2", "source": "page", "dst": {"x": 0, "y": 0, "w": 960, "h": 540}, "label": "Page small"},   # shares the page
    {"id": "ndi", "source": "ndi_gfx", "on": True},
    {"id": "clip", "source": "prores", "dst": {"x": 100, "y": 100, "w": 960, "h": 540}, "fit": "contain", "filter": "area"},
    {"id": "still", "source": "logo", "position": [1500, 900], "opacity": 0.5},
    {"id": "bug", "source": "bug", "position": [20, 20], "scale": 0.5, "rotation": -5, "pad": 4},
    {"id": "combo", "source": "graphics"},
    {"id": "combo_small", "source": "graphics", "dst": {"x": 960, "y": 540, "w": 960, "h": 540}},   # shares the combo
]


def show(keys=KEYS, **dsk):
    return {"canvas": CANVAS, "sources": SOURCES, "scenes": [FULL, COMBO], "initial_scene": "full",
            "renditions": [{"id": "record", "target": "program.ts"}], "dsk": {"keys": keys, **dsk}}


@pytest.fixture
def built(native_boundary, tmp_path, monkeypatch):
    from pyplumber.mixer import dmabuf_inputs
    from test_graph import fake_browser_rest
    (tmp_path / "page.sock").touch()
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    nodes, builder = native_boundary
    app = build_application(mixer_config.parse(show()), MixerOptions(dmabuf_socket_dir=str(tmp_path)), api=_api(nodes, builder))
    return app.avp.nodes


def test_keys_of_every_alpha_kind_share_one_keyer_input_per_source(built):
    cfg = mixer_config.parse(show())
    # The pool: every source with alpha, in source order, the flattened scene after the declared ones.
    assert cfg.dsk_sources == ("page", "ndi_gfx", "prores", "logo", "bug", "graphics")
    keyer = built["dsk_comp"]
    assert keyer["src"][1:] == [*(f"dsk_src_{p}" for p in range(6)), "dsk_ftb"]
    assert keyer["subscriptions"] == ["", *keyer["src"][1:-1], ""]
    # Slot -> input: the two page keys and the two combo keys draw one input each.
    assert keyer["key_sources"] == [layer.get("input") for layer in keyer["layers"][1:-1]] == [1, 1, 2, 3, 4, 5, 6, 6]
    assert (keyer["ftb_input"], keyer["ftb_layer"]) == (7, len(KEYS) + 1)
    # The flattened scene renders into a small pool: the keyer queues two of its frames.
    assert keyer["key_queue"] == [6, 6, 6, 6, 6, 6, 2, 6]
    assert keyer["bounded_keys"] is True and keyer["max_viewports"] == 9
    assert keyer["max_layers"] == len(keyer["layers"]) + 16 * len(KEYS)
    # Each key is a layer of the shared model: crop, fit, filter, opacity, rotation, pad, and its
    # geometry from the source (the whole canvas, position at its size) or as authored (a combo).
    rect = lambda layer: (layer["dst_x"], layer["dst_y"], layer["dst_w"], layer["dst_h"])   # noqa: E731
    lower, small, ndi, clip, still, bug, combo, _ = keyer["layers"][1:-1]
    flat, = cfg.flattened
    assert lower["crop"] == {"x": 0, "y": 800, "w": 1920, "h": 280} and lower["blend"] is True
    assert (clip["fit"], clip["filter"]) == ("contain", "area")
    assert rect(ndi) == (0, 0, 1920, 1080) and rect(still) == (1500, 900, 400, 200) and still["opacity"] == 0.5
    assert bug["rotation_deg"] == -5 and bug["dst_w"] == 152   # the 160-wide box less its 4-pixel pad
    assert rect(combo) == (*flat.origin, flat.width, flat.height) and cfg.dsk_keys[1].label == "Page small"
    # One subscription per pool source, never one per key.
    edges = [p for n in built.values() if n.get("type") == "one_to_many" for p in n.get("dst", []) if p.startswith("dsk_src_")]
    assert sorted(edges) == sorted(keyer["src"][1:-1])


def keyer_of(cfg):
    """A DownstreamKeyer over *cfg*, built against recording fakes."""
    from pyplumber.mixer.dsk import DownstreamKeyer

    class Avp:
        def __init__(self):
            self.commands, self.nodes, self.rows = [], [], []
            self.edges = type("Edges", (), {"planCapacity": lambda *_: None})()

        def executeCommandsFromString(self, text):
            self.commands.append(text)

        def addNode(self, node):
            self.nodes.append(node)

        def node(self, _name):
            rows = self.rows
            return type("Node", (), {"getObject": lambda _self, _key: rows})()

    class Mixer:
        name, fps_num, fps_den, keyframe_node = "mixer", 50, 1, ""

        def __init__(self):
            self.routes = []

        def add_aux_destination(self, source, edge):
            self.routes.append((source, edge))

        def flattened_on_demand(self, _source):
            return True

        def canvas_compositor(self, params, **_):
            return params

    dsk = DownstreamKeyer(Avp(), None, Mixer(), cfg, group="out")
    dsk.build("program", clean=False)
    return dsk


@pytest.fixture
def keyer():
    return keyer_of(mixer_config.parse(show()))


def _sent(dsk, what):
    return [json.loads(c.split(" ", 3)[3]) for c in dsk.avp.commands if c.startswith(f"node.object.set dsk_comp {what} ")]


def _row_rect(row):
    return row["dst_x"], row["dst_y"], row["dst_w"], row["dst_h"]


def test_a_key_switches_source_live_through_its_slot(keyer):
    assert keyer.mixer.routes == [(s, f"dsk_src_{p}") for p, s in enumerate(keyer.pool)]
    keyer.set({"key": "ndi", "source": "prores"})
    # Sources of one size under a dst keep the key's row: nothing but the input is sent; the same
    # source again sends nothing.
    keyer.set({"key": "lower", "source": "graphics", "swap": "cut", "timeout_ms": 0})
    keyer.set({"key": "lower", "source": "graphics"})
    assert _sent(keyer, "key_sources") == [{"slot": 3, "input": 3, "swap": "ready", "timeout_ms": 1000},
                                           {"slot": 1, "input": 6, "swap": "cut", "timeout_ms": 0}]
    # A row that depends on the source travels with the swap: position takes the new source's size.
    keyer.set({"key": "still", "source": "bug"})
    swap = _sent(keyer, "key_sources")[-1]
    assert swap["slot"] == 5 and _row_rect(swap["layer"]) == (1500, 900, 320, 240) and swap["layer"]["opacity"] == 0.5
    assert swap["layer"] == keyer._layers()[5] and not _sent(keyer, "layers")
    # fit cover: the crop follows the new source's aspect (prores 16:9 and logo 2:1 into a 16:9 box).
    keyer.set({"key": "clip", "fit": "cover"})
    keyer.set({"key": "clip", "source": "logo"})
    swap = _sent(keyer, "key_sources")[-1]
    assert swap["layer"]["crop"] != _sent(keyer, "layers")[-1][4]["crop"] and swap["layer"] == keyer._layers()[4]


def test_a_flattened_source_is_placed_on_its_chroma_grid_by_the_switch():
    flat, = mixer_config.parse(show()).flattened
    odd = {"id": "odd", "source": "logo", "dst": {"x": 101, "y": 51, "w": flat.width, "h": flat.height}}
    dsk = keyer_of(mixer_config.parse(show(keys=[odd], sources=["graphics"])))
    dsk.set({"key": "odd", "source": "graphics", "swap": "cut"})
    assert _row_rect(_sent(dsk, "key_sources")[-1]["layer"]) == (100, 50, flat.width, flat.height)


@pytest.mark.parametrize("request_, message", [
    ({"key": "ndi", "source": "cam"}, "not one of the keyer's sources"),
    ({"key": "nope", "source": "page"}, "known key"),
    ({"key": "ndi", "source": "page", "swap": "dissolve"}, "swap must be"),
    ({"key": "ndi", "source": "page", "timeout_ms": 9000}, "timeout_ms"),
    ({"key": "ndi", "source": "page", "on": True}, "cannot be combined"),
    ({"key": "ndi", "label": 3}, "label must be a string"),
    ({"key": "ndi", "dst": {"x": 0, "y": 0, "w": 0, "h": 10}}, "positive w and h"),
    ({"key": "ndi", "source": "full"}, "scene 'full' is not flattened and used: turn its Flatten on"),
])
def test_invalid_key_edits_are_refused_before_anything_is_sent(keyer, request_, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        keyer.set(request_)
    assert not _sent(keyer, "key_sources") and not _sent(keyer, "layers")


def test_geometry_and_label_edits_resend_the_whole_layer_array(keyer):
    keyer.set({"key": "still", "dst": {"x": 10, "y": 20, "w": 200, "h": 100}, "fit": "contain", "label": "Logo"})
    keyer.set({"key": "lower", "position": [0, 900], "crop": None})   # position replaces dst; null removes a crop
    first, layers = _sent(keyer, "layers")
    assert len(layers) == len(KEYS) + 2 and first[5] == layers[5]
    assert {k: layers[5][k] for k in ("dst_x", "dst_y", "dst_w", "dst_h", "fit", "opacity")} == {
        "dst_x": 10, "dst_y": 20, "dst_w": 200, "dst_h": 100, "fit": "contain", "opacity": 0.5}
    assert _row_rect(layers[1]) == (0, 900, 1920, 1080) and "crop" not in layers[1]
    assert next(r for r in keyer.state() if r["id"] == "still")["label"] == "Logo"


def test_status_reports_the_slot_and_the_pending_source(keyer):
    # A live swap to prores that waits: the key still draws input 2 (ndi_gfx), and says so.
    keyer.avp.rows = [{"input": 3, "slot": 3, "on": True, "on_air": True, "phase": "on", "available": True,
                       "source_input": 2, "pending_input": 3, "error": None},
                      {"input": 9, "slot": 9, "on": False, "phase": "off", "available": True}]
    keyer.set({"key": "ndi", "source": "prores"})
    row = next(r for r in keyer.state() if r["id"] == "ndi")
    assert (row["source"], row["pending_source"], row["slot"]) == ("ndi_gfx", "prores", 3) and "source_input" not in row
    keyer.avp.rows[0] = {**keyer.avp.rows[0], "source_input": 3}
    del keyer.avp.rows[0]["pending_input"]
    row = next(r for r in keyer.state() if r["id"] == "ndi")
    assert row["source"] == "prores" and "pending_source" not in row
    assert keyer.ftb_status() == {"on": False, "phase": "off", "available": True}


def test_mask_bits_are_one_per_key_in_show_order_the_fade_to_black_last(keyer):
    keyer.set({"key": "lower", "on": True, "fade_seconds": 0})
    assert keyer.avp.commands[-1] == "node.object.set dsk_comp active_inputs " + json.dumps(1 | 1 << 1 | 1 << 3)
    keyer.set({"keys": ["clip", "still"], "prepare": True})
    assert _sent(keyer, "prepare_inputs")[-1] == {"inputs": 1 << 4 | 1 << 5}
    keyer.ftb({"on": True, "fade_seconds": 0})
    assert _sent(keyer, "key_changes")[-1]["inputs"] == 1 << 9


def test_the_pool_may_be_named_and_settings_offer_it_with_the_budget():
    settings = mixer_config.parse(show()).settings()
    assert [(s["id"], s["kind"]) for s in settings["dsk_sources"]][-1] == ("graphics", "scene")
    assert settings["dsk_max_keys"] == 16 and set(settings["dsk_budget"]) == {"estimate_ms", "budget_ms", "gpu_factor", "over"}
    # Key-only sources by kind: every pool source no scene draws (the combo's members are drawn by it).
    assert settings["dsk_only_sources"] == {"browser": 1, "ndi": 1, "scene": 1}
    assert mixer_config.parse(show(keys=KEYS[:1], sources=["logo"])).dsk_sources == ("logo", "page")   # a key's source joins
    for dsk, message in (({"sources": ["cam"]}, "'cam' is not a source with alpha"), ({"max_keys": 3}, "max_keys")):
        with pytest.raises(mixer_config.ConfigError, match=message):
            mixer_config.parse(show(**dsk))


def _setup_show(tmp_path, **changes):
    from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType
    import demos.mixer.prepare_demo as prepare_demo
    from demos.mixer.setup_runtime import DEFAULT_SETTINGS, recipe_for
    settings = {**DEFAULT_SETTINGS, "bit_depth": 8, "chroma": "420", "weights": [4, 0, 0, 0, 2, 0, 0, 0, 0, 2], **changes}
    show, _, _ = prepare_demo.plan(recipe_for(INSTANCE_PROFILES[InstanceType.TESLA_T4], settings), tmp_path)
    return mixer_config.parse(show)


def test_setup_keys_any_alpha_source_of_the_show_in_a_page_place(tmp_path):
    cfg = _setup_show(tmp_path, dsk=["ticker"], dsk_keys=[{"source": "alpha:0", "place": "bug_right", "on": True},
                                                          {"source": "browser:0", "place": "full", "on": False}])
    ticker, clip, page = cfg.dsk_keys
    assert ticker.source == "dsk_ticker"
    # The rows key sources the show has anyway: no source is added for them.
    assert clip.source == "alpha_000" and clip.on and clip.item.fit == "contain"
    assert page.source == "browser_000" and page.dst == mixer_config.Rect(0, 0, cfg.canvas_w, cfg.canvas_h) and not page.on
    assert [s.id for s in cfg.sources].count("alpha_000") == 1


def test_setup_combines_the_pages_into_one_blended_combo_keyed_again_by_scene_ref(tmp_path):
    """Each page is drawn for its alpha in the combo, as by its own key: opaque, its window is a black box."""
    from pyplumber.mixer import flatten
    pages = ["lower_third", "ticker", "bug_left", "bug_right"]
    cfg = _setup_show(tmp_path, dsk=pages, clean_feed=True, dsk_keys=[{"source": "combo:pages", "place": "full", "on": True},
                                                                      {"source": "scene:0", "place": "bug_right", "on": False}])
    combo, again = cfg.dsk_keys
    flat, = cfg.flattened
    assert combo.source == again.source == flat.id == "graphics" and combo.on and cfg.dsk_sources.count(flat.id) == 1
    assert again.item.fit == "contain" and not again.on and again.dst != combo.dst
    scene = next(s for s in cfg.scenes if s.id == "graphics")
    assert [item.id for item in scene.items] == pages and all(item.source == f"dsk_{item.id}" and item.blend for item in scene.items)
    assert all(layer.get("blend") is True for layer in flatten.flat_layers(cfg, flat))
    # A combo keyed whole costs what its pages cover.
    assert cfg.dsk_budget.keys[0].mpx < cfg.canvas_w * cfg.canvas_h / 1e6 / 2


def test_setup_scenes_blend_a_page_that_lies_over_another_layer(tmp_path):
    cfg = _setup_show(tmp_path, layout="balanced")
    kinds = {s.id: s.kind for s in cfg.sources}
    over = [item for scene in cfg.scenes for z, item in enumerate(scene.items)
            if z and kinds[item.source] == "browser" and scene.id.startswith(("pip_", "random_"))]
    assert over and all(item.blend for item in over)   # drawn opaque, a page's transparent body is a black box


@pytest.mark.parametrize("rows, message", [
    # Refused by the planner, with the Setup page's reason, before prepare looks for the sources.
    ([{"source": "alpha:9"}, {"source": "browser:99"}],
     "^A key uses Alpha clip 10, Browser 100, which this setup does not have: add the source or remove the key$"),
    ([{"source": "nope:0"}], "must be"),
    ([{"source": "alpha:0", "place": "middle"}], "must be"), ([{"source": "combo:pages"}], "with pages selected"),
    ([{"source": "alpha:0", "on": 1}], "must be"), ([{"source": "scene:0"}], "only one Setup makes is the pages combo"),
    ({"dsk": ["ticker"], "dsk_keys": [{"source": "combo:pages"}, {"source": "scene:1"}]},
     r"'scene:1' is not one of the show's 1 flattened scenes \(scene:0 to scene:0\)")])
def test_setup_key_rows_are_validated(tmp_path, rows, message):
    with pytest.raises((ValueError, mixer_config.ConfigError), match=message):
        _setup_show(tmp_path, **(rows if isinstance(rows, dict) else {"dsk_keys": rows}))
