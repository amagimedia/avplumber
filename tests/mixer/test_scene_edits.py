"""Scene edits as data (pyplumber/mixer/scene_edits.py): what the Scene card stores and a restart applies."""
import copy

import pytest

from pyplumber.mixer import scene_edits


def show():
    return {"canvas": {"width": 1920, "height": 1080},
            "sources": [{"id": "cam", "kind": "video", "path": "cam.mp4"},
                        {"id": "page", "kind": "browser", "url": "http://127.0.0.1/", "width": 1920, "height": 1080}],
            "scenes": [{"id": "wide", "items": [{"id": "cam", "source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}},
                                                {"id": "bug", "source": "page", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]},
                       {"id": "gfx", "items": [{"source": "page", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}]}


def test_places_and_custom_boxes_are_even_boxes_inside_the_canvas():
    for place in scene_edits.PLACES:
        box = scene_edits.place_box(place, 1920, 1080)
        assert all(box[k] % 2 == 0 for k in "xywh") and box["w"] > 0 and box["h"] > 0
        assert box["x"] + box["w"] <= 1920 and box["y"] + box["h"] <= 1080, place
    assert scene_edits.place_box("lower_third", 1920, 1080) == {"x": 0, "y": 720, "w": 1920, "h": 360}
    box = {"x": 100, "y": 200, "w": 640, "h": 360}
    assert scene_edits.place_box("custom", 1920, 1080, box) == box
    for bad in ({"x": 1, "y": 0, "w": 2, "h": 2}, {"x": 1900, "y": 0, "w": 40, "h": 2}, {"x": 0, "y": 0, "w": 0, "h": 2}, None):
        with pytest.raises(ValueError, match="custom place"):
            scene_edits.place_box("custom", 1920, 1080, bad)
    with pytest.raises(ValueError, match="place must be one of"):
        scene_edits.place_box("middle", 1920, 1080)


def test_apply_op_adds_with_a_unique_id_and_apply_draws_it():
    doc = show()
    edits = scene_edits.apply_op({}, "wide", {"add": {"source": "page", "place": "ticker", "on": False}}, doc)
    assert edits == {"wide": {"added": [{"id": "key_page", "source": "page", "place": "ticker", "on": False}]}}
    applied = scene_edits.apply(copy.deepcopy(doc), edits)
    assert applied["scenes"][0]["items"][-1] == {"id": "key_page", "source": "page", "blend": True, "on": False,
                                                 "dst": {"x": 0, "y": 972, "w": 1920, "h": 108}}
    # A second add of the same source gets another id; a scene's id is scene_<id>.
    edits = scene_edits.apply_op(edits, "wide", {"add": {"source": "page", "place": "top_left"}}, applied)
    assert [e["id"] for e in edits["wide"]["added"]] == ["key_page", "key_page_1"]
    edits = scene_edits.apply_op(edits, "wide", {"add": {"source": "gfx", "place": "full"}}, applied)
    assert edits["wide"]["added"][-1]["id"] == "scene_gfx"
    # A scene "full" sits where it was authored, 1:1: an item without a box.
    assert scene_edits.apply(copy.deepcopy(doc), edits)["scenes"][0]["items"][-1] == {"id": "scene_gfx", "source": "gfx", "blend": True}


@pytest.mark.parametrize("scene, op, message", [
    ("wide", {"add": {"source": "page", "place": "full", "id": "bug"}}, "has an item 'bug' already"),
    ("wide", {"add": {"source": "page", "place": "full", "id": "a/b"}}, "an item id"),
    ("wide", {"remove": "nothing"}, "has no item"),
    ("gfx", {"remove": "only"}, "last item of scene 'gfx'"),
])
def test_bad_ops_are_refused(scene, op, message):
    doc = show()
    doc["scenes"][1]["items"][0]["id"] = "only"
    with pytest.raises(ValueError, match=message):
        scene_edits.apply_op({}, scene, op, doc)


def test_remove_takes_back_an_add_or_removes_an_item_of_the_show():
    doc = show()
    edits = scene_edits.apply_op({}, "wide", {"add": {"source": "page", "place": "full"}}, doc)
    doc2 = scene_edits.apply(copy.deepcopy(doc), edits)
    assert scene_edits.apply_op(edits, "wide", {"remove": "key_page"}, doc2) == {"wide": {}}
    edits = scene_edits.apply_op({}, "wide", {"remove": "bug"}, doc)
    assert edits == {"wide": {"removed": ["bug"]}}
    assert [i["id"] for i in scene_edits.apply(copy.deepcopy(doc), edits)["scenes"][0]["items"]] == ["cam"]


def test_edits_of_what_the_show_no_longer_has_are_dropped():
    doc = scene_edits.apply(show(), {"gone": {"flatten": True},
                                     "wide": {"added": [{"id": "x", "source": "gone", "place": "full"}]}})
    assert doc == scene_edits.apply(show(), {})


def test_edited_leaves_the_document_alone():
    doc = show()
    before = copy.deepcopy(doc)
    after = scene_edits.edited(doc, "gfx", {"flatten": True})
    assert doc == before and after["scenes"][1]["flatten"] is True
