"""Flattened scenes (pyplumber/mixer/flatten.py, config.py, graph.py): a source under the scene's id, drawn by its own node."""
import json
from types import SimpleNamespace

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer import flatten
from pyplumber.mixer.application import MixerOptions, build_application
from pyplumber.mixer.control import source_mask_param
from test_audio_routing import _api

CANVAS = {"width": 1920, "height": 1080, "fps": 50}
SOURCES = [
    {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
    {"id": "lt", "kind": "video", "path": "/media/lt.mov", "alpha": True, "color": "sdr", "width": 1016, "height": 172},
    {"id": "ticker", "kind": "video", "path": "/media/ticker.mov", "alpha": True, "color": "sdr", "width": 1920, "height": 80},
    {"id": "bug", "kind": "video", "path": "/media/bug.mov", "alpha": True, "color": "sdr", "width": 304, "height": 152},
]
GRAPHICS = {"id": "graphics", "flatten": True, "label": "Graphics", "items": [
    {"id": "ticker", "source": "ticker", "dst": {"x": 0, "y": 968, "w": 1920, "h": 80}},
    {"id": "lt", "source": "lt", "dst": {"x": 32, "y": 764, "w": 1016, "h": 172}},
    {"id": "bug_l", "source": "bug", "position": [32, 32], "scale": 0.5, "rotation": 8},
    {"id": "bug_r", "source": "bug", "dst": {"x": 1584, "y": 32, "w": 304, "h": 152}, "opacity": 0.8, "flip_h": True}]}
KEY = {"keys": [{"id": "GFX", "source": "graphics"}]}
FULL = {"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}


def doc(*scenes, **extra):
    return {"canvas": CANVAS, "sources": SOURCES, "scenes": [FULL, *scenes], "initial_scene": "full",
            "renditions": [{"id": "record", "target": "program.ts"}], **extra}


def _built(native_boundary, document):
    nodes, builder = native_boundary
    app = build_application(mixer_config.parse(document), MixerOptions(), api=_api(nodes, builder))
    return app, app.avp.nodes


def _scene_command(app, scene):
    return next(json.loads(e.split(" ", 3)[3]) for e in app.avp.events if e.startswith(f"mixer.scene mixer {scene} "))


@pytest.mark.parametrize("flatten_", [True, None])
def test_a_scene_a_key_names_is_flattened_into_a_source_under_its_own_id(flatten_):
    graphics = {k: v for k, v in GRAPHICS.items() if k != "flatten" or flatten_}
    cfg = mixer_config.parse(doc(graphics, dsk=KEY))
    flat, = cfg.flattened
    source = cfg.source("graphics")
    assert (source.kind, source.has_alpha, source.width, source.height) == ("scene", True, flat.width, flat.height)
    assert cfg.sources[-1] is source and cfg.scenes[1].flatten   # after the declared sources: their pads keep their order
    assert flat.members == ("ticker", "lt", "bug") and flat.built and flat.label == "Graphics"
    # Its own size: the items' bounds, even (the rotated bug widens them), keyed 1:1 where authored.
    assert (flat.origin, flat.width, flat.height) == ((0, 20), 1920, 1028)
    key, = cfg.dsk_keys
    assert (key.dst.x, key.dst.y, key.dst.w, key.dst.h) == (0, 20, 1920, 1028)


def test_an_item_of_a_flattened_scene_is_placed_on_its_size_and_the_chroma_grid():
    third = {"id": "third", "flatten": True, "size": [1280, 200], "items": [
        {"source": "lt", "dst": {"x": 0, "y": 14, "w": 1016, "h": 172}}]}

    def placed(dst, **canvas):
        over = {"id": "over", "items": [*FULL["items"], {"source": "third", **({"dst": dst} if dst else {})}]}
        cfg = mixer_config.parse({**doc(third, over), "canvas": {**CANVAS, **canvas}})
        assert (cfg.flattened[0].width, cfg.flattened[0].height, cfg.flattened[0].origin) == (1280, 200, (0, 0))
        item = cfg.scenes[2].items[1]
        layer = mixer_config.scene_layers(cfg, cfg.scenes[2])[cfg.pad_of("third")]
        assert item.blend and layer["blend"] is True   # drawn for its alpha unless the item says otherwise
        return item.dst.x, item.dst.y, item.dst.w, item.dst.h
    assert placed(None) == (0, 0, 1280, 200)   # no box: where the scene was authored
    assert placed({"x": 321, "y": 801, "w": 1280, "h": 200}) == (320, 800, 1280, 200)
    # 4:2:2 keeps every row; a scaled placement is resampled anyway and stays where it was put.
    assert placed({"x": 321, "y": 801, "w": 1280, "h": 200}, working_format="nv16")[1] == 801
    assert placed({"x": 321, "y": 801, "w": 640, "h": 100})[0] == 321
    with pytest.raises(mixer_config.ConfigError, match="dst, or position, required"):
        mixer_config.parse(doc({"id": "bare", "items": [{"source": "cam"}]}))


def test_layers_of_the_flatten_node_are_on_its_own_canvas_and_name_their_members():
    cfg = mixer_config.parse(doc(GRAPHICS, dsk=KEY))
    layers = flatten.flat_layers(cfg, cfg.flattened[0])
    # An input per declared source (its slot's): the bug twice is one input.
    assert [layer["input"] for layer in layers] == [2, 1, 3, 3]
    assert (layers[0]["dst_x"], layers[0]["dst_y"]) == (0, 968 - 20)
    assert [layer["fade_key"] for layer in layers] == ["graphics/ticker", "graphics/lt", "graphics/bug_l", "graphics/bug_r"]
    assert layers[3]["opacity"] == 0.8 and layers[3]["flip_h"] is True and layers[2]["rotation_deg"] == 8
    assert all(layer["blend"] for layer in layers)


def _flat(id_, source, **extra):
    return {"id": id_, "flatten": True, **extra, "items": [{"source": source, "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}]}


@pytest.mark.parametrize("scenes,message", [
    ([_flat("a", "a")], "a scene cannot contain itself: a -> a"),
    ([_flat("a", "b"), _flat("b", "c"), _flat("c", "a")], "a scene cannot contain itself: a -> b -> c -> a"),
    ([_flat("a", "b"), _flat("b", "lt")], "flattened scene 'b' is used inside flattened scene 'a'"),
    ([_flat("cam", "lt")], "a source is called that already"),
    ([{**_flat("a", "lt"), "flatten": "yes"}], "flatten must be a boolean"),
    ([_flat("a", "lt", size=[1281, 200])], "size must be \\[width, height\\], both even"),
    ([{**_flat("a", "lt"), "items": [{"source": "lt", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}, "debug": True}]}], "an item with debug"),
    ([_flat("a", "lt", pin="always")], "pin must be one of"),
])
def test_scenes_that_cannot_be_flattened_are_refused(scenes, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        mixer_config.parse(doc(*scenes))


def test_check_nesting_levels_and_depth():
    uses = {"pgm": ["gfx", "inner"], "gfx": ["inner"], "inner": []}
    assert flatten.check_nesting(uses, {"gfx", "inner"}, max_depth=2) == {"gfx": 1, "inner": 2}
    with pytest.raises(mixer_config.ConfigError, match="nest 1 deep"):
        flatten.check_nesting(uses, {"gfx", "inner"})


def test_the_flattened_scene_draws_a_lead_ahead_and_the_buffer_must_hold_a_frame():
    # Half a frame; a shorter canvas.latency_ms leaves one frame of buffer, down to a quarter frame.
    assert [round(flatten.lead_ms(fps), 2) for fps in (25, 30, 50, 60)] == [20.0, 16.67, 10.0, 8.33]
    assert [flatten.lead_ms(25, latency) for latency in (80, 55, 50, 45)] == [20.0, 15.0, 10.0, 10.0]
    cfg = mixer_config.parse(doc(GRAPHICS, dsk=KEY))
    assert cfg.flattened[0].latency_ms == pytest.approx(mixer_config.default_latency_ms(50) - 10.0)
    short = mixer_config.parse({**doc(GRAPHICS), "canvas": {**CANVAS, "latency_ms": 25}})
    assert short.flattened[0].latency_ms == pytest.approx(20.0)
    with pytest.raises(mixer_config.ConfigError, match="raise\\s+canvas.latency_ms"):
        mixer_config.parse({**doc(GRAPHICS), "canvas": {**CANVAS, "latency_ms": 22}})


def test_graph_renders_the_flattened_scene_in_its_own_compositor(native_boundary):
    over = {"id": "over", "items": [*FULL["items"], {"source": "graphics", "dst": {"x": 0, "y": 20, "w": 1920, "h": 1028}}]}
    app, nodes = _built(native_boundary, doc(GRAPHICS, over, dsk=KEY))
    # Flatten slot 0: an input per declared source, fed by the sources with alpha, not the camera.
    flat = nodes["mixer_flat0"]
    inputs = [f"mixer_flat0_in_{i}" for i in range(4)]
    assert flat["flatten"] is True and flat["subscriptions"] == flat["src"] == inputs
    assert (flat["width"], flat["height"]) == (1920, 1028) and [layer["input"] for layer in flat["layers"]] == [2, 1, 3, 3]
    assert flat["latency_ms"] == pytest.approx(mixer_config.default_latency_ms(50) - 10.0)
    assert flat["active_inputs"] == source_mask_param(0b1110)   # its members' inputs
    for i, source in enumerate(("cam", "lt", "ticker", "bug")):
        assert nodes[f"mixer_otm_{source}"].get("subscribed_outputs", {}).get(inputs[i]) == (inputs[i] if i else None)
    # Its fan-out takes it straight to both slots and the keyer: no colour stage, which would drop alpha planes.
    fan_out, keyer = nodes["mixer_otm_~flat0"], nodes["dsk_comp"]
    pool_edge = keyer["src"][keyer["key_sources"][0]]
    assert fan_out["src"] == "mixer_flat0_out" and fan_out["dst"][:2] == ["mixer_~flat0_a", "mixer_~flat0_b"] and pool_edge in fan_out["dst"]
    assert not any(n.get("src") == "mixer_flat0_out" and n["name"] != "mixer_otm_~flat0" for n in nodes.values())
    # pad 5: the scene shows the bug twice, so that source has two pads.
    assert any(e.startswith("mixer.source mixer ~flat0 mixer_otm_~flat0 5") for e in app.avp.events)
    # The keyer draws it where authored, from a two-frame queue; the scene draws one blended layer.
    assert keyer["layers"][1] == {"input": keyer["key_sources"][0], "dst_x": 0, "dst_y": 20, "dst_w": 1920, "dst_h": 1028,
                                  "z": 1, "blend": True, "fit": "stretch"}
    assert keyer["bounded_keys"] is True and keyer["key_queue"][keyer["key_sources"][0]] == 2
    assert _scene_command(app, "over")["sources"]["~flat0"]["blend"] is True


def test_spare_flatten_slots_are_pads_without_a_node(native_boundary):
    show = {**doc(dsk={"keys": [{"id": "LT", "source": "lt"}]}), "canvas": {**CANVAS, "flatten_spare": 2}}
    cfg = mixer_config.parse(show)
    assert cfg.flatten_slots == (mixer_config.FlattenSlot("", ("lt", "ticker", "bug")),) * 2
    assert cfg.pad_names()[-2:] == ["~flat0", "~flat1"] and cfg.settings()["inputs"][-2:] == [["", "scene"]] * 2
    _, nodes = _built(native_boundary, show)
    assert not any(name.startswith("mixer_flat") and nodes[name].get("flatten") for name in nodes)
    assert "mixer_flat0_in_0" not in nodes["mixer_otm_cam"]["dst"]
    assert {"mixer_flat0_in_1", "mixer_flat1_in_1"} <= set(nodes["mixer_otm_lt"]["dst"])
    # The keyer may draw a scene flattened into either slot later: both pads in its pool, on demand.
    keyer = nodes["dsk_comp"]
    assert keyer["key_queue"][-3:-1] == [2, 2] and keyer["demand_inputs"][-2:] == [len(keyer["src"]) - 3, len(keyer["src"]) - 2]
    with pytest.raises(mixer_config.ConfigError, match="must not start with '~'"):
        mixer_config.parse({**show, "scenes": [{**FULL, "id": "~x"}], "initial_scene": "~x"})


def test_a_flattened_scene_only_keys_use_is_rendered_on_demand(native_boundary):
    _, nodes = _built(native_boundary, doc(GRAPHICS, dsk=KEY))
    flat, keyer = nodes["mixer_flat0"], nodes["dsk_comp"]
    # Its consumers: the keyer's subscription and the slots' demand, which the orchestrator switches.
    pool_edge = keyer["src"][keyer["key_sources"][0]]
    assert flat["consumers"] == [pool_edge, "mixer_otm_~flat0_slots"]
    assert nodes["mixer_otm_~flat0"]["subscribed_outputs"][pool_edge] == pool_edge
    assert keyer["demand_inputs"] == [keyer["key_sources"][0]]   # only while a key of it shows


@pytest.mark.parametrize("scenes", [[{**GRAPHICS, "pin": "hot"}], [GRAPHICS, {"id": "over", "items": [{"source": "graphics"}]}]])
def test_a_pinned_or_drawn_flattened_scene_is_rendered_every_tick(native_boundary, scenes):
    _, nodes = _built(native_boundary, doc(*scenes, dsk=KEY))
    assert "consumers" not in nodes["mixer_flat0"] and nodes["dsk_comp"]["demand_inputs"] == []


def test_an_unused_flattened_scene_is_described_and_adds_nothing(native_boundary):
    cfg = mixer_config.parse(doc(GRAPHICS))
    assert not cfg.flattened[0].built and [s.id for s in cfg.sources] == [s["id"] for s in SOURCES]
    _, with_unused = _built(native_boundary, doc(GRAPHICS))
    assert not any("flat" in name for name in with_unused)
    assert with_unused["mixer_comp_a"]["src"] == [*(f"mixer_{s['id']}_a" for s in SOURCES), "mixer_bug#2_a"]


def _commands(native_boundary, monkeypatch, document):
    nodes, builder = native_boundary
    registered = {}
    api = _api(nodes, builder)
    monkeypatch.setattr(api.AVPlumber, "registerControlCommand",
                        lambda self, name, handler, *rest: registered.__setitem__(name, handler))
    app = build_application(mixer_config.parse(document), MixerOptions(), api=api)
    return app, lambda name, request="": json.loads(registered[name](request))


def test_flat_status_tells_how_a_built_scene_spends_its_ticks(native_boundary, monkeypatch):
    app, call = _commands(native_boundary, monkeypatch, doc(GRAPHICS, dsk=KEY))
    drawn = {"rects": "0,0,8,8", "pool_frames": 2, "pool_cap": 9, "pool_exhausted": 0, "rendered": 7, "reused": 40,
             "idle_ticks": 300, "idle": False, "on_demand": True}
    node = SimpleNamespace(getObject=lambda key: {"status": {"playout": {"frames": 347}, "flatten": drawn}, "layer_fades": []}[key])
    monkeypatch.setattr(app.avp, "node", lambda name: node, raising=False)
    row, = call("mixer.flat_status")
    assert (row["state"], row["renders"], row["reused"], row["idle_ticks"]) == ("rendering", 7, 40, 300)   # ticks drawn
    drawn.update(idle=True)
    assert call("mixer.flat_status")[0]["state"] == "idle"
    drawn.update(on_demand=False, idle=False)
    assert call("mixer.flat_status")[0]["state"] == "always"


def test_flat_status_describes_unbuilt_scenes_and_flatten_switches_live(native_boundary, monkeypatch):
    _, call = _commands(native_boundary, monkeypatch, doc(GRAPHICS))
    row, = call("mixer.flat_status")
    assert (row["id"], row["built"], row["state"], row["width"]) == ("graphics", False, "off", 1920)
    assert [item["id"] for item in row["items"]] == ["ticker", "lt", "bug_l", "bug_r"]
    assert call("mixer.flatten", '{"scene": "graphics"}') == {"scene": "graphics", "flatten": True}
    # Switched as a scene edit (live_scenes.py): nothing draws it, so it applies at once.
    assert call("mixer.flatten", '{"scene": "graphics", "flatten": false}')["state"] == "applying"
    while (status := call("mixer.scene_edit_status"))["busy"]:
        pass
    assert status["last"]["state"] == "applied"
    assert call("mixer.flatten", '{"scene": "graphics"}') == {"scene": "graphics", "flatten": False}
