"""The shared layer model (pyplumber/mixer/layer_model.py): what an item of a scene, a key or a
combo may say, and the compositor layer it becomes. A show without the newer fields must keep its
layer JSON byte for byte."""
import json

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer import layer_model

CANVAS = {"width": 1920, "height": 1080, "fps": 50}
SOURCES = [
    {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
    {"id": "page", "kind": "browser", "color": "sdr", "url": "https://example.org/", "width": 800, "height": 200},
    {"id": "logo", "kind": "video", "path": "/media/logo.mov", "alpha": True, "color": "sdr", "width": 300, "height": 100},
]


def show(items, **scene):
    return mixer_config.parse({"canvas": CANVAS, "sources": SOURCES, "scenes": [{"id": "s", "items": items, **scene}]})


def layers(items):
    cfg = show(items)
    return mixer_config.scene_layers(cfg, cfg.scenes[0])


def test_a_show_without_the_new_fields_keeps_its_layer_json():
    # What scene_layers produced before the layer model moved, key order included.
    items = [
        {"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}, "fit": "cover"},
        {"source": "page", "dst": {"x": 100, "y": 800, "w": 800, "h": 200}, "blend": True, "fit": "stretch"},
        {"source": "cam", "dst": {"x": 60, "y": 60, "w": 420, "h": 236}, "crop": {"x": 480, "y": 270, "w": 960, "h": 540},
         "rotation": 12.5, "pivot": [270, 178], "flip_h": True, "filter": "area", "debug": True},
    ]
    assert json.dumps(layers(items)) == json.dumps({
        "cam": {"dst_x": 0, "dst_y": 0, "dst_w": 1920, "dst_h": 1080, "z": 0, "fit": "stretch",
                "crop": {"x": 0, "y": 0, "w": 1920, "h": 1080}},
        "page": {"dst_x": 100, "dst_y": 800, "dst_w": 800, "dst_h": 200, "z": 1, "blend": True, "fit": "stretch"},
        "cam#2": {"dst_x": 60, "dst_y": 60, "dst_w": 420, "dst_h": 236, "z": 2, "fit": "contain",
                  "crop": {"x": 480, "y": 270, "w": 960, "h": 540}, "rotation_deg": 12.5, "pivot_x": 270.0, "pivot_y": 178.0,
                  "debug": True, "flip_h": True, **mixer_config.layer_filter("area")},
    })


def test_new_fields_are_emitted_only_when_set():
    layer = layers([{"source": "page", "dst": {"x": 0, "y": 0, "w": 800, "h": 200}, "id": "lt", "on": False, "opacity": 0.5}])["page"]
    assert layer["fade_key"] == "s/lt" and layer["off"] is True and layer["opacity"] == 0.5
    assert "move_id" not in layer   # naming an item must not change how a move pairs it
    plain = layers([{"source": "page", "dst": {"x": 0, "y": 0, "w": 800, "h": 200}, "on": True, "opacity": 1}])["page"]
    assert not {"fade_key", "off", "opacity"} & set(plain)


def test_position_and_scale_place_the_crop_or_the_source():
    item = show([{"source": "page", "position": [100, 50], "scale": 0.5}]).scenes[0].items[0]
    assert (item.dst.x, item.dst.y, item.dst.w, item.dst.h) == (100, 50, 400, 100)
    assert item.position == (100, 50) and item.scale == (0.5, 0.5)
    cropped = show([{"source": "cam", "position": {"x": 10, "y": 20}, "scale": {"x": 1, "y": 2},
                     "crop": {"x": 0, "y": 0, "w": 640, "h": 360}}]).scenes[0].items[0]
    assert (cropped.dst.w, cropped.dst.h) == (640, 720)


def test_pad_insets_the_box_and_cover_fills_what_is_left():
    layer = layers([{"source": "cam", "dst": {"x": 100, "y": 100, "w": 400, "h": 400}, "pad": {"l": 10, "t": 20, "r": 30, "b": 40},
                     "fit": "cover"}])["cam"]
    assert (layer["dst_x"], layer["dst_y"], layer["dst_w"], layer["dst_h"]) == (110, 120, 360, 340)
    assert layer["crop"]["h"] == 1080 and layer["crop"]["w"] == (1080 * 360 // 340) & ~1
    assert layers([{"source": "cam", "dst": {"x": 0, "y": 0, "w": 100, "h": 100}, "pad": 5}])["cam"]["dst_w"] == 90


def test_blend_defaults_to_the_source_having_alpha_and_for_pages():
    cfg = show([{"source": "logo", "dst": {"x": 0, "y": 0, "w": 300, "h": 100}},
                {"source": "page", "dst": {"x": 0, "y": 0, "w": 800, "h": 200}},
                {"source": "cam", "dst": {"x": 0, "y": 0, "w": 192, "h": 108}},
                {"source": "logo", "dst": {"x": 0, "y": 0, "w": 300, "h": 100}, "blend": False}])
    assert [item.blend for item in cfg.scenes[0].items] == [True, True, False, False]


@pytest.mark.parametrize("item,message", [
    ({"source": "nope", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}}, "unknown source 'nope'"),
    ({"source": "cam"}, "dst, or position, required"),
    ({"source": "cam", "dst": {"x": 0, "y": 0, "w": 2, "h": 2}, "position": [0, 0]}, "give dst, or position"),
    ({"source": "cam", "scale": 2}, "give dst, or position"),
    ({"source": "cam", "position": [0, 0], "scale": 0}, "scale must be positive"),
    ({"source": "cam", "position": [0], "scale": 1}, r"position must be \[x, y\]"),
    ({"source": "cam", "dst": {"x": 0, "y": 0, "w": 20, "h": 20}, "pad": 10}, "pad leaves nothing"),
    ({"source": "cam", "dst": {"x": 0, "y": 0, "w": 20, "h": 20}, "pad": -1}, "pad must be"),
    ({"source": "cam", "dst": {"x": 0, "y": 0, "w": 20, "h": 20}, "opacity": 0}, "opacity must be above 0"),
    ({"source": "cam", "dst": {"x": 0, "y": 0, "w": 20, "h": 20}, "opacity": 1.5}, "opacity must be above 0"),
    ({"source": "cam", "dst": {"x": 0, "y": 0, "w": 20, "h": 20}, "on": 1}, "on must be a boolean"),
    ({"source": "cam", "dst": {"x": 0, "y": 0, "w": 20, "h": 20}, "id": "a/b"}, "id must not contain '/'"),
    ({"source": "cam", "dst": {"x": 0, "y": 0, "w": 20, "h": 20}, "id": "a b"}, "without spaces"),
])
def test_bad_items_are_refused(item, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        show([item])


def test_a_position_needs_a_known_size():
    sources = [{"id": "clip", "kind": "video", "path": "/media/clip.mp4"}]
    with pytest.raises(mixer_config.ConfigError, match="position needs the size of 'clip'"):
        mixer_config.parse({"canvas": CANVAS, "sources": sources, "scenes": [{"id": "s", "items": [{"source": "clip", "position": [0, 0]}]}]})


def test_item_ids_are_unique_in_a_scene_and_free_across_scenes():
    box = {"x": 0, "y": 0, "w": 20, "h": 20}
    with pytest.raises(mixer_config.ConfigError, match="item ids must be unique"):
        show([{"source": "cam", "dst": box, "id": "a"}, {"source": "page", "dst": box, "id": "a"}])
    cfg = mixer_config.parse({"canvas": CANVAS, "sources": SOURCES, "scenes": [
        {"id": "x", "items": [{"source": "cam", "dst": box, "id": "lt"}]},
        {"id": "y", "items": [{"source": "page", "dst": box, "id": "lt"}]}]})
    assert [mixer_config.scene_layers(cfg, s)[s.items[0].source]["fade_key"] for s in cfg.scenes] == ["x/lt", "y/lt"]


def test_an_origin_moves_the_box_and_the_pivot():
    cfg = show([{"source": "cam", "dst": {"x": 100, "y": 60, "w": 200, "h": 100}, "rotation": 10, "pivot": [150, 80]}])
    layer = layer_model.item_layer(cfg, cfg.scenes[0].items[0], 0, scene_id="s", origin=(40, 20))
    assert (layer["dst_x"], layer["dst_y"], layer["pivot_x"], layer["pivot_y"]) == (60, 40, 110, 60)


def test_bounds_of_a_rotated_item_are_its_hull():
    cfg = show([{"source": "cam", "dst": {"x": 100, "y": 100, "w": 200, "h": 100}, "rotation": 90}])
    x0, y0, x1, y1 = layer_model.item_bounds(cfg.scenes[0].items[0])
    assert (round(x0), round(y0), round(x1), round(y1)) == (149, 49, 251, 251)   # the hull and its soft edge
