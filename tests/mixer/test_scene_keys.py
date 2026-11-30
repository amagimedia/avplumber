"""Upstream keys: scene items that blend a source with alpha (layer_model.py, items.py, Setup's keyed scenes)."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from demos.mixer import demo_recipe, prepare_demo
from demos.mixer.setup_runtime import DEFAULT_SETTINGS, current_settings, recipe_for
from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType
from pyplumber.mixer import config
from pyplumber.mixer.items import register_item_commands
from test_webui import FakeBridge

FULL = {"x": 0, "y": 0, "w": 1920, "h": 1080}
SOURCES = [{"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
           {"id": "lt", "kind": "video", "path": "/media/lt.mov", "alpha": True, "width": 600, "height": 120},
           {"id": "page", "kind": "browser", "url": "http://page.test/", "width": 1920, "height": 1080, "color": "sdr"},
           {"id": "gfx", "kind": "ndi", "name": "HOST (GFX)", "alpha": True, "width": 1920, "height": 1080}]
CAM = {"source": "cam", "dst": FULL}


def show(*scenes):
    return config.parse({"canvas": {"width": 1920, "height": 1080, "fps": 50}, "sources": copy.deepcopy(SOURCES),
                         "scenes": list(scenes), "renditions": [{"id": "record", "target": "program.ts"}]})


def layers(cfg, scene="a"):
    return config.scene_layers(cfg, next(s for s in cfg.scenes if s.id == scene))


def test_a_source_with_alpha_or_a_page_blends_by_default_and_the_rest_keep_their_layer_json():
    drawn = layers(show({"id": "a", "items": [CAM, {"source": "page", "dst": FULL},
                                              {"source": "lt", "dst": {"x": 0, "y": 900, "w": 600, "h": 120}}]}))
    assert drawn == {"cam": {"dst_x": 0, "dst_y": 0, "dst_w": 1920, "dst_h": 1080, "z": 0, "fit": "contain"},
                     "page": {"dst_x": 0, "dst_y": 0, "dst_w": 1920, "dst_h": 1080, "z": 1, "blend": True, "fit": "contain"},
                     "lt": {"dst_x": 0, "dst_y": 900, "dst_w": 600, "dst_h": 120, "z": 2, "blend": True, "fit": "contain"}}
    # An item may still draw a page or an alpha source opaque, its fill over black.
    opaque = layers(show({"id": "a", "items": [{"source": "page", "dst": FULL, "blend": False},
                                               {"source": "lt", "position": [0, 0], "blend": False}]}))
    assert "blend" not in opaque["page"] and "blend" not in opaque["lt"]
    with pytest.raises(config.ConfigError, match=r"scenes\[0\].items\[0\]: blend needs a source with alpha, and 'cam' has none"):
        show({"id": "a", "items": [{**CAM, "blend": True}]})


def test_settings_list_each_scenes_keys_in_draw_order_a_flattened_scene_included():
    cfg = show({"id": "graphics", "flatten": True, "items": [{"id": "lt", "source": "lt", "position": [40, 900]}]},
               {"id": "news", "items": [CAM, {"id": "lt", "source": "lt", "position": [40, 900], "on": False},
                                        {"source": "page", "dst": FULL}, {"id": "gfx", "source": "gfx", "dst": FULL, "opacity": 0.5},
                                        {"id": "flat", "source": "graphics"}]},
               {"id": "plain", "items": [CAM]})
    key = lambda id_, source, label, z, on=True, opacity=1.0: {   # noqa: E731
        "id": id_, "source": source, "alpha_label": label, "on": on, "opacity": opacity, "z": z}
    assert cfg.settings()["scene_keys"] == {"graphics": [key("lt", "lt", "clip", 0)], "news": [
        key("lt", "lt", "clip", 1, on=False), key("", "page", "web", 2), key("gfx", "gfx", "ndi", 3, opacity=0.5),
        key("flat", "graphics", "scene", 4)]}
    assert all(layers(cfg, "news")[name]["blend"] is True for name in ("gfx", cfg.pad_of("graphics")))
    assert "scene_keys" not in show({"id": "a", "items": [CAM]}).settings()


TWO = ({"id": "x", "items": [CAM, {"id": "lt", "source": "lt", "position": [40, 900]}]},
       {"id": "y", "items": [CAM, {"id": "lt", "source": "gfx", "dst": FULL, "on": False}]})


class Mixer:
    """What ItemStates reads of the engine: the selector's scenes, the compositors' layer_fades."""
    def __init__(self, pgm="x", pvw="y"):
        self.scenes = {"pgm_scene": pgm, "pvw_scene": pvw, "pvw_slot_scene": pvw}
        self.sent, self.commands = [], {}
        self.compositors = ["mixer_comp_a", "mixer_comp_b", "aux_mv"]

    def _n(self, local):
        return f"mixer_{local}"

    def executeCommandsFromString(self, text):
        _, node, key, payload = text.split(" ", 3)
        self.sent.append((node, json.loads(payload)))

    def node(self, name):
        if name == "mixer_out_sel":
            return SimpleNamespace(getObject=lambda key: dict(self.scenes) if key == "scenes" else None)
        return SimpleNamespace(getObject=lambda key: [{"key": "y/lt", "level": 0.5}])

    def registerControlCommand(self, name, callback, *flags):
        self.commands[name] = (callback, flags)


def items_of(**scenes):
    engine = Mixer(**scenes)
    return register_item_commands(engine, engine, show(*TWO)), engine


def test_a_bus_names_the_scene_on_it_and_the_state_stays_with_that_scene():
    items, engine = items_of()
    row = items.set({"bus": "pgm", "item": "lt", "on": False, "fade_seconds": 0.5})
    assert (row["scene"], row["key"], row["on"]) == ("x", "x/lt", False)
    assert {payload["key"] for _, payload in engine.sent} == {"x/lt"} and len(engine.sent) == 3   # every compositor
    # A take: y on Program, x on Preview. The bus now names y; x keeps the state it was given.
    engine.scenes.update(pgm_scene="y", pvw_scene="x")
    assert items.set({"bus": "pvw", "item": "lt", "opacity": 0.5})["key"] == "x/lt"
    item, item_flags = engine.commands["mixer.item"]
    status, status_flags = engine.commands["mixer.scene_keys_status"]
    assert status_flags == (True, True) and item_flags == (True,)   # the status is polled: quiet
    assert json.loads(item(json.dumps({"bus": "pgm", "item": "lt", "on": True, "fade_seconds": 0})))["scene"] == "y"
    status = json.loads(status(""))
    assert status["revision"] == 0
    assert status["scenes"]["x"] == [{"id": "lt", "source": "lt", "alpha_label": "clip", "on": False, "opacity": 0.5, "z": 1,
                                      "level": 0.0}]
    assert status["scenes"]["y"] == [{"id": "lt", "source": "gfx", "alpha_label": "ndi", "on": True, "opacity": 1.0, "z": 1,
                                      "level": 0.5}]   # the level the compositors report, mid fade


@pytest.mark.parametrize("request_, pvw, message", [
    ({"bus": "aux", "item": "lt", "on": True}, "y", "bus is pgm or pvw"),
    ({"bus": "pgm", "scene": "x", "item": "lt", "on": True}, "y", "bus is pgm or pvw, in place of scene"),
    ({"bus": "pvw", "item": "bug", "on": True}, "y", "scene 'y' has no item with id 'bug'"),
    ({"bus": "pvw", "item": "lt", "on": True}, "", "no scene is on PVW"),
])
def test_bus_requests_that_cannot_be_resolved_are_refused(request_, pvw, message):
    items, engine = items_of(pvw=pvw)
    with pytest.raises(config.ConfigError, match=message):
        items.set(request_)
    assert not engine.sent


def test_the_bridge_passes_item_commands_on_and_polls_scene_keys_only_for_a_show_with_keys():
    settings = {"scene_keys": {"x": [{"id": "lt", "source": "lt", "alpha_label": "clip", "on": True, "opacity": 1.0, "z": 1}]}}
    status = {"revision": 0, "scenes": {"x": [{"id": "lt", "on": False, "level": 0.0}]}}
    bridge = FakeBridge({"mixer.scenes": '["x"]', "mixer.settings": json.dumps(settings), "mixer.status": "{}",
                         "mixer.scene_keys_status": json.dumps(status), "mixer.item": '{"key": "x/lt", "on": false}'})
    assert bridge.state()["scene_keys"] == status
    assert bridge.take({"command": "item", "bus": "pgm", "item": "lt", "on": False}) == {"key": "x/lt", "on": False}
    assert json.loads(bridge.sent[-1].split(" ", 1)[1]) == {"bus": "pgm", "item": "lt", "on": False}
    plain = FakeBridge({"mixer.scenes": '["x"]', "mixer.settings": "{}", "mixer.status": "{}"})
    assert "scene_keys" not in plain.state() and not any(line.startswith("mixer.scene_keys_status") for line in plain.sent)


# ---------- Setup: keyed scenes ----------

T4 = INSTANCE_PROFILES[InstanceType.TESLA_T4]
VIDEO = [{"id": f"cam_{i}", "kind": "video"} for i in range(3)]
PAGES = [{"id": f"browser_{i:03d}", "kind": "browser"} for i in range(2)]
CLIPS = [{"id": f"alpha_{i:03d}", "kind": "video", "alpha": "prores4444"} for i in range(2)]
CORNER = {"x": 1392, "y": 26, "w": 480, "h": 270}   # on the chroma grid of a 4:2:0 canvas


def keyed_scenes(keyed, sources=VIDEO + PAGES + CLIPS):
    return demo_recipe.scenes(sources, 1920, 1080, 4, {"alpha_overlay": 1}, 7, keyed=keyed)


LEFT = {**CORNER, "x": 48}


@pytest.mark.parametrize("keyed, keys", [
    # The default: one full-canvas key, the pages in turn, over the cameras in turn.
    (None, [[("browser_000", FULL)], [("browser_001", FULL)]]),
    ({"keys": 2, "placement": "corners", "sources": "alpha"}, [[("alpha_000", FULL), ("alpha_001", CORNER)]] * 2),
    ({"keys": 3, "placement": "mixed"}, [[("browser_000", FULL), ("browser_001", FULL), ("alpha_000", FULL)],
                                         [("alpha_001", FULL), ("browser_000", CORNER), ("browser_001", LEFT)]]),
    ({"keys": 2, "sources": ["alpha:1", "browser:0"]}, [[("alpha_001", FULL), ("browser_000", FULL)]] * 2)])
def test_keyed_scenes_lay_their_keys_by_number_placement_and_source(keyed, keys):
    for n, (scene, expected) in enumerate(zip(keyed_scenes(keyed), keys)):
        assert scene["items"] == [{"source": f"cam_{n}", "dst": FULL, "fit": "contain"}, *(
            {"id": f"key{i + 1}", "source": source, "dst": dst, "fit": "contain", "blend": True}
            for i, (source, dst) in enumerate(expected))]


@pytest.mark.parametrize("keyed, sources, message", [
    ({"share": "lots"}, None, "share is one of"), ({"keys": 4}, None, "keys must be 1 to 3"),
    ({"keys": True}, None, "keys must be 1 to 3"), ({"placement": "left"}, None, "placement one of"),
    ({"sources": "ndi"}, None, "sources is one of"), ({"sources": ["scene:0"]}, None, "sources is one of"),
    ({"sources": []}, None, "sources is one of"), ({"extra": 1}, None, "keyed_scenes must have"),
    ({"sources": ["alpha:2"]}, None, r"'alpha:2' is not one of the show's 2 alpha clips \(alpha:0 to alpha:1\)"),
    ({"sources": "alpha"}, VIDEO + PAGES, "alpha_overlay requires")])
def test_keyed_scene_settings_are_validated(keyed, sources, message):
    with pytest.raises(ValueError, match=message):
        keyed_scenes(keyed, sources or VIDEO + PAGES + CLIPS)


def balanced(**keyed):
    """A 1080p SDR show of the default mix with two pages and two alpha clips."""
    return {**DEFAULT_SETTINGS, "bit_depth": 8, "chroma": "420", "source_count": 12, "weights": [8, 0, 0, 0, 2, 0, 0, 0, 0, 2],
            "keyed_scenes": {**demo_recipe.DEFAULT_KEYED, **keyed}}


def test_setup_turns_keyed_scenes_into_the_recipes_layout_and_scenes(tmp_path):
    assert [recipe_for(T4, balanced(share=share))["layouts"].get("alpha_overlay") for share in ("none", "some", "many")] == \
        [None, 2, 6]
    saved = {k: v for k, v in DEFAULT_SETTINGS.items() if k != "keyed_scenes"}   # saved before keyed scenes
    assert current_settings(T4, saved)["keyed_scenes"] == demo_recipe.DEFAULT_KEYED
    recipe = recipe_for(T4, balanced(keys=2, placement="corners", sources="alpha"))
    assert recipe["keyed_scenes"] == {"keys": 2, "placement": "corners", "sources": "alpha"}
    show_doc, _, _ = prepare_demo.plan(recipe, tmp_path)
    keyed = [s for s in show_doc["scenes"] if s["id"].startswith("alpha_overlay_")]
    keys = config.parse(show_doc).settings()["scene_keys"]
    assert keyed and all([it.get("id") for it in s["items"]] == [None, "key1", "key2"] for s in keyed)
    assert {k["alpha_label"] for s in keyed for k in keys[s["id"]]} == {"clip"}


def test_every_key_of_a_generated_show_can_be_switched(tmp_path):
    """Every key a generated scene lists has an id for mixer.item, or its switch would be locked."""
    show_doc, _, _ = prepare_demo.plan(recipe_for(T4, {**balanced(), "scene_count": 40}), tmp_path)
    keys = config.parse(show_doc).settings()["scene_keys"]
    assert any(not s.startswith("alpha_overlay_") for s in keys)
    assert not {s: [k["source"] for k in ks if not k.get("id")] for s, ks in keys.items() if any(not k.get("id") for k in ks)}


@pytest.mark.parametrize("settings, missing", [({**balanced(sources="alpha"), "weights": [8, 0, 0, 0, 4, 0, 0, 0, 0, 0]}, "alpha:0"),
                                               (balanced(sources=["alpha:0", "browser:2"]), "browser:2")])
def test_setup_refuses_keyed_scenes_of_a_source_the_show_lacks(settings, missing):
    with pytest.raises(ValueError, match=f"Keyed scenes draw {missing}, which the show does not have"):
        recipe_for(T4, settings)
