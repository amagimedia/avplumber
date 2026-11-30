"""mixer.item (pyplumber/mixer/items.py): one writer of the scene items' on/off, fade and opacity
state, sending every compositor of the mixer the same command; and the C++ unit tests of the engine's
mixer primitives (src/mixer/primitives: layer fades, key slots, key and fill pairing)."""
import json
from types import SimpleNamespace

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer.items import ItemStates

BOX = {"x": 0, "y": 0, "w": 200, "h": 100}
SHOW = {
    "canvas": {"width": 1920, "height": 1080, "fps": 50},
    "sources": [{"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
                {"id": "lt", "kind": "video", "path": "/media/lt.mov", "alpha": True, "color": "sdr", "width": 200, "height": 100}],
    "scenes": [{"id": "x", "items": [{"source": "cam", "dst": BOX}, {"id": "lt", "source": "lt", "dst": BOX},
                                     {"id": "bug", "source": "lt", "dst": BOX, "on": False, "opacity": 0.8}]},
               {"id": "y", "items": [{"id": "lt", "source": "lt", "dst": BOX}]}],
    "dsk": {"fade_seconds": 0.4, "fade_curve": "ease-in", "keys": []},
}


class Engine:
    """As the engine: a command to a missing node is logged, never raised; looking the node up
    raises."""
    def __init__(self, missing=()):
        self.sent, self.refused, self.missing = [], [], set(missing)

    def executeCommandsFromString(self, text):
        _, node, key, payload = text.split(" ", 3)
        assert key == "layer_fades"
        (self.refused if node in self.missing else self.sent).append((node, json.loads(payload)))

    def node(self, name):
        if name in self.missing:
            raise RuntimeError(f"Node {name} doesn't exist.")
        return SimpleNamespace(getObject=lambda key: [{"key": "x/lt", "level": 0.25}])


def states(missing=()):
    engine = Engine(missing)
    mixer = SimpleNamespace(compositors=["mixer_comp_a", "mixer_comp_b", "aux_bus", "mixer_flat_gfx"])
    return ItemStates(engine, mixer, mixer_config.parse(SHOW)), engine


def test_a_change_goes_to_every_compositor_with_the_shows_key_fade():
    items, engine = states()
    row = items.set({"scene": "x", "item": "lt", "on": False})
    command = {"key": "x/lt", "on": False, "seconds": 0.4, "curve": "ease-in"}
    assert engine.sent == [(node, command) for node in ("mixer_comp_a", "mixer_comp_b", "aux_bus", "mixer_flat_gfx")]
    assert (row["key"], row["on"], row["nodes"], row["level"]) == ("x/lt", False, 4, 0.25)


def test_a_command_that_changes_nothing_sends_no_fade():
    items, engine = states()
    items.set({"scene": "x", "item": "lt", "on": True})          # described on
    items.set({"scene": "x", "item": "bug", "on": False})        # described off
    assert engine.sent == []
    items.set({"scene": "x", "item": "bug", "on": True, "fade_seconds": 0, "curve": "linear"})
    items.set({"scene": "x", "item": "bug", "on": True})
    assert [payload for _, payload in engine.sent[::4]] == [{"key": "x/bug", "on": True, "seconds": 0, "curve": "linear"}]


def test_opacity_is_sent_at_once_and_reported_times_the_described_one():
    items, engine = states()
    row = items.set({"scene": "x", "item": "bug", "opacity": 0.5})
    assert engine.sent[0][1] == {"key": "x/bug", "opacity": 0.5} and row["opacity"] == pytest.approx(0.4) and row["on"] is False


def test_reset_returns_an_item_to_the_show_and_resync_repeats_the_state_without_fades():
    items, engine = states(missing={"aux_bus"})
    assert items.set({"scene": "x", "item": "lt", "on": False})["nodes"] == 3   # the bus was not there yet
    assert engine.refused == []
    engine.missing.clear()
    engine.sent.clear()
    assert items.set({"resync": True}) == {"resync": True, "keys": 1, "nodes": 4}
    assert engine.sent[2] == ("aux_bus", {"key": "x/lt", "seconds": 0, "on": False})
    engine.sent.clear()
    assert items.set({"scene": "x", "item": "lt", "reset": True})["on"] is True
    assert engine.sent[0][1] == {"key": "x/lt", "reset": True}


def test_a_resync_of_named_nodes_goes_to_them_only_and_a_refusal_raises():
    items, engine = states(missing={"mixer_flat_gone"})
    items.set({"scene": "x", "item": "lt", "on": False})
    engine.sent.clear()
    # A fade running on the other compositors is not retargeted to a cut.
    assert items.set({"resync": True, "nodes": ["mixer_flat_gfx"]})["nodes"] == 1
    assert engine.sent == [("mixer_flat_gfx", {"key": "x/lt", "seconds": 0, "on": False})]
    with pytest.raises(RuntimeError, match="doesn't exist"):
        items.set({"resync": True, "nodes": ["mixer_flat_gone"]})
    assert engine.refused == []   # asked first: nothing was sent to it


def test_the_same_item_id_in_another_scene_is_another_key():
    items, engine = states()
    items.set({"scene": "y", "item": "lt", "on": False})
    assert {payload["key"] for _, payload in engine.sent} == {"y/lt"}
    assert [row["on"] for row in items.rows("x")] == [True, False] and items.rows("y")[0]["on"] is False


@pytest.mark.parametrize("request_,message", [
    ({"scene": "x", "item": "nope", "on": True}, "has no item with id 'nope'"),
    ({"scene": "x", "item": "lt"}, "needs on, opacity or reset"),
    ({"scene": "x", "item": "lt", "on": 1}, "on must be a boolean"),
    ({"scene": "x", "item": "lt", "opacity": 2}, "opacity must be within 0..1"),
    ({"scene": "x", "item": "lt", "on": False, "fade_seconds": 60}, "fade_seconds"),
    ({"scene": "x", "item": "lt", "on": False, "curve": "bounce"}, "curve"),
])
def test_bad_requests_are_refused_and_send_nothing(request_, message):
    items, engine = states()
    with pytest.raises(mixer_config.ConfigError, match=message):
        items.set(request_)
    assert engine.sent == []


@pytest.mark.parametrize("name, avutil", [("test_layer_fades", True), ("test_key_slots", False), ("test_alpha_pairing", False)])
def test_engine_primitives(cpp_test, name, avutil):
    cpp_test(name, avutil=avutil)
