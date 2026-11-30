"""Scene edits while the show runs (pyplumber/mixer/live_scenes.py): commands, order, refusals, undo, restart."""
import copy
import importlib
import json
from types import SimpleNamespace

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer import scene_edits, scene_refs
from pyplumber.mixer.application import MixerOptions, build_application
from test_audio_routing import _api
from test_prewarm import NativeEngine

FULL_BOX = {"x": 0, "y": 0, "w": 1920, "h": 1080}
SOURCES = [
    {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
    {"id": "cam2", "kind": "video", "path": "/media/cam2.mp4", "width": 1920, "height": 1080},
    {"id": "lt", "kind": "video", "path": "/media/lt.mov", "alpha": True, "color": "sdr", "width": 1016, "height": 172},
    {"id": "bug", "kind": "video", "path": "/media/bug.mov", "alpha": True, "color": "sdr", "width": 304, "height": 152},
]
GFX = {"id": "gfx", "flatten": True, "size": [1920, 1080], "items": [
    {"id": "lt", "source": "lt", "dst": {"x": 32, "y": 764, "w": 1016, "h": 172}}]}


def show(**canvas):
    return {"canvas": {"width": 1920, "height": 1080, "fps": 50, "flatten_spare": 2, **canvas}, "sources": SOURCES,
            "scenes": [{"id": "wide", "items": [{"id": "cam", "source": "cam", "dst": FULL_BOX}]},
                       {"id": "two", "items": [{"source": "cam2", "dst": FULL_BOX},
                                               {"id": "gfx", "source": "gfx"}]},
                       GFX,
                       {"id": "pip", "items": [{"source": "cam2", "dst": {"x": 0, "y": 0, "w": 960, "h": 540}}]},
                       {"id": "pack", "items": [{"id": "bug", "source": "bug", "dst": {"x": 1584, "y": 32, "w": 304, "h": 152}}]}],
            "initial_scene": "wide", "renditions": [{"id": "record", "target": "program.ts"}]}


class LiveEngine(NativeEngine):
    """Recompose, staged compositions, node start/delete, and mixer.scene refused while `taking`."""

    def __init__(self):
        super().__init__()
        self.handlers = {}
        self.pgm = "wide"
        self.recompose = {"id": 0, "state": "none", "scene": "", "revision": "", "error": ""}
        self.recompose_outcome = "applied"
        self.refuse_recompose = 0
        self.revisions = {}
        self.deleted = []
        self.taking = ""
        self.definitions = {}

    def registerControlCommand(self, name, handler, *_):
        self.handlers[name] = handler

    def call(self, name, request):
        return json.loads(self.handlers[name](json.dumps(request)))

    def addNode(self, node, early_create=False, start=False):
        super().addNode(node)
        if start:
            self.events.append("node.started " + node.parameters["name"])

    def executeCommandsFromString(self, commands):
        for line in commands.splitlines():
            parts = line.split(" ", 3)
            if parts[:2] == ["node.object.set", "mixer_out_sel"] and parts[2] == "recompose":
                if self.refuse_recompose:   # as the engine: logged, never raised
                    self.refuse_recompose -= 1
                elif self.pgm in json.loads(parts[3])["scenes"]:
                    self.recompose = {**self.recompose, "id": self.recompose["id"] + 1, "scene": self.pgm,
                                      "state": self.recompose_outcome}
            elif parts[0] == "mixer.scene" and parts[2] != self.taking:   # the taken one: logged, never raised
                self.definitions[parts[2]] = self.definitions.get(parts[2], 0) + 1
            elif parts[:1] == ["node.object.set"] and parts[2] == "composition":
                self.revisions[parts[1]] = json.loads(parts[3]).get("revision", "")
            elif line.startswith("node.delete "):
                self.deleted.append(line.split()[1])
        super().executeCommandsFromString(commands)

    def node(self, name):
        def get(key):
            if key == "scenes":
                return {"pgm_scene": self.pgm, "pvw_scene": "", "pvw_slot_scene": "", "recompose": dict(self.recompose),
                        "taking": self.taking, "definitions": dict(self.definitions)}
            if key == "status":
                return {"composition_revision": self.revisions.get(name, ""), "composition_pending": False}
            if key == "layer_fades":
                return []
            raise KeyError(key)
        return SimpleNamespace(getObject=get, isWorking=True)


@pytest.fixture
def live(native_boundary, monkeypatch):
    nodes, builder = native_boundary
    api = _api(nodes, builder)
    api.AVPlumber = LiveEngine
    from pyplumber.mixer import live_scenes
    monkeypatch.setattr(live_scenes, "POLL_SEC", 0)

    def build(doc=None, **canvas):
        app = build_application(mixer_config.parse(doc or show(**canvas)), MixerOptions(), api=api)
        return app.avp
    return build


def wait(avp):
    while (status := avp.call("mixer.scene_edit_status", {}))["busy"]:
        pass
    return status


def refused(avp, request, message):
    before = len(avp.events)
    with pytest.raises(mixer_config.ConfigError, match=message):
        avp.call("mixer.scene_edit", request)
    assert avp.events[before:] == []


def edit(avp, **request):
    before = len(avp.events)
    reply = avp.call("mixer.scene_edit", request)
    status = wait(avp)
    assert status["last"]["edit"] == reply["edit"]
    return status, avp.events[before:]


def scene_command(events, scene):
    return next((json.loads(e.split(" ", 3)[3]) for e in events if e.startswith(f"mixer.scene mixer {scene} ")), None)


@pytest.mark.parametrize("key", ["lt", "page"])
def test_a_key_added_and_removed_live(live, monkeypatch, key):
    from pyplumber.mixer import application
    monkeypatch.setattr(application, "open_windows", lambda url, windows: None)
    monkeypatch.setattr(application, "wait_for_sockets", lambda paths, timeout: None)
    page = {"id": "page", "kind": "browser", "color": "sdr", "url": "https://example.org/lt", "width": 1920, "height": 1080}
    avp = live(doc={**show(), "sources": [*SOURCES, page]})
    status, events = edit(avp, scene="wide", add={"source": key, "place": "lower_third", "on": False})
    assert status["last"]["state"] == "applied" and status["revision"] == 1
    # Redefined, then recomposed on the slots that hold it; a browser page is drawn for its alpha too.
    order = [e.split(" ", 3)[:3] for e in events if e.startswith(("mixer.scene ", "node.object.set mixer_out_sel"))]
    assert order == [["node.object.set", "mixer_out_sel", "scene_definitions"], ["mixer.scene", "mixer", "wide"],
                     ["node.object.set", "mixer_out_sel", "recompose"]]
    assert json.loads(next(e for e in events if " recompose " in e).split(" ", 3)[3]) == {"scenes": ["wide"], "timeout_ms": 1500}
    table = scene_command(events, "wide")["sources"]
    assert list(table) == ["cam", key] and table[key] == {**table[key], "off": True, "blend": True, "fade_key": f"wide/key_{key}"}
    keys = avp.call("mixer.scene_keys_status", {})
    assert keys["revision"] == 1 and [(k["id"], k["source"], k["on"]) for k in keys["scenes"]["wide"]] == [(f"key_{key}", key, False)]
    assert avp.call("mixer.item", {"scene": "wide", "item": f"key_{key}", "on": True})["on"] is True
    settings = json.loads(avp.handlers["mixer.settings"](""))
    assert settings["scene_keys"]["wide"][0]["id"] == f"key_{key}" and settings["live_scenes"]["revision"] == 1
    # Removed: its state is reset everywhere and mixer.item no longer knows it.
    status, events = edit(avp, scene="wide", remove=f"key_{key}")
    assert status["last"]["state"] == "applied" and list(scene_command(events, "wide")["sources"]) == ["cam"]
    assert any(e.startswith("node.object.set mixer_comp_a layer_fades ") and '"reset": true' in e for e in events)
    with pytest.raises(mixer_config.ConfigError, match=f"has no item with id 'key_{key}'"):
        avp.call("mixer.item", {"scene": "wide", "item": f"key_{key}", "on": True})


def test_flatten_on_and_off_live(live):
    avp = live()
    edit(avp, scene="two", add={"source": "pack", "place": "top_left"})   # pack drawn inline in two
    avp.call("mixer.item", {"scene": "pack", "item": "bug", "on": False, "fade_seconds": 1})
    avp.call("mixer.item", {"scene": "gfx", "item": "lt", "on": False, "fade_seconds": 1})
    status, events = edit(avp, scene="pack", flatten=True)
    assert status["last"]["state"] == "applied"
    # The node starts on a free slot, on demand, before the tables that read it.
    started = events.index("node.started mixer_flat1")
    assert started < next(i for i, e in enumerate(events) if e.startswith("mixer.scene mixer two "))
    assert "~flat1" in scene_command(events, "two")["sources"] and "bug" not in scene_command(events, "two")["sources"]
    assert avp.nodes["mixer_flat1"]["flatten"] is True and avp.nodes["mixer_flat1"]["consumers"]
    assert avp.call("mixer.scene_edit_status", {})["slots"] == {"total": 3, "free": 1}
    # Item states reach it as cuts, after its start; a fade running elsewhere goes on.
    cuts = [i for i, e in enumerate(events) if " layer_fades " in e and '"seconds": 0' in e]
    assert [events[i].split(" ", 3)[1] for i in cuts] == ["mixer_flat1"] * 2 and min(cuts) > started
    # Off: the parent goes back to inline layers first; the node goes once that landed.
    status, events = edit(avp, scene="pack", flatten=False)
    assert status["last"]["state"] == "applied" and "bug" in scene_command(events, "two")["sources"]
    assert events.index("node.delete mixer_flat1") > max(i for i, e in enumerate(events) if " recompose " in e)
    assert avp.call("mixer.scene_edit_status", {})["slots"]["free"] == 2


def test_scenes_added_flattened_or_inline_and_into_a_flattened_scene(live):
    avp = live()
    _, events = edit(avp, scene="wide", add={"source": "gfx", "place": "full"})
    assert list(scene_command(events, "wide")["sources"]) == ["cam", "~flat0"]   # gfx is flattened at start (slot 0)
    _, events = edit(avp, scene="wide", add={"source": "pack", "place": "bottom_right"})
    assert list(scene_command(events, "wide")["sources"]) == ["cam", "~flat0", "bug"]
    # Added to a flattened scene: its node only; the parent draws it as one layer, as before.
    _, events = edit(avp, scene="gfx", add={"source": "bug", "place": "top_right"})
    layers = json.loads(next(e for e in events if e.startswith("node.object.set mixer_flat0 composition ")).split(" ", 3)[3])
    assert [l["input"] for l in layers["layers"]] == [2, 3] and layers["revision"].startswith("edit")
    assert scene_command(events, "two") is None


@pytest.mark.parametrize("request_,message", [
    ({"scene": "pip", "add": {"source": "pip"}}, "cannot contain itself"),
    ({"scene": "gfx", "add": {"source": "two", "place": "full"}}, "cannot contain itself: two -> gfx -> two"),
    ({"scene": "wide", "add": {"source": "cam2", "place": "full"}}, "has no alpha"),
    ({"scene": "wide", "add": {"source": "nothing", "place": "full"}}, "not a source or scene"),
    ({"scene": "two", "add": {"source": "pip", "place": "full"}}, "draw 'cam2' 2 times; the show was built with 1 pad"),
    ({"scene": "gfx", "flatten": False}, "stays flattened: downstream key GFX draws it"),
    ({"scene": "gfx", "add": {"source": "pip", "place": "full"}}, "'cam2'.*flatten slot does not take"),
    ({"scene": "wide", "remove": "cam"}, "last item"),
])
def test_refused_edits_change_and_send_nothing(live, request_, message):
    avp = live(doc={**show(), "dsk": {"keys": [{"id": "GFX", "source": "gfx"}]}})
    refused(avp, request_, message)
    assert avp.call("mixer.scene_edit_status", {})["last"] is None


def test_no_free_flatten_slot_is_a_refusal(live):
    avp = live(flatten_spare=0)
    edit(avp, scene="two", add={"source": "pack", "place": "top_left"})
    refused(avp, {"scene": "pack", "flatten": True}, "needs a flatten slot and all 1 are taken")
    # A scene nothing draws flattens without a slot: only its setting until something draws it.
    status, events = edit(avp, scene="pip", flatten=True)
    assert status["last"]["state"] == "applied" and not [e for e in events if e.startswith("mixer.scene ")]


@pytest.mark.parametrize("outcome, refusals, retry, error", [
    ("applied", 3, None, None),                          # a take involving the scene is waited out
    ("failed", 0, 0, "program kept the scene"),
    ("applied", 1, 0, "refused"),
])
def test_a_failed_or_refused_recompose_undoes_the_edit(live, monkeypatch, outcome, refusals, retry, error):
    avp = live()
    if retry is not None:   # the module the application imported (an earlier test's may be the package's attribute)
        monkeypatch.setattr(importlib.import_module("pyplumber.mixer.live_scenes"), "TAKE_RETRY_SEC", retry)
    avp.recompose_outcome, avp.refuse_recompose = outcome, refusals
    status, events = edit(avp, scene="wide", add={"source": "lt", "place": "full"})
    if error is None:
        assert status["last"]["state"] == "applied"
        return
    assert status["last"]["state"] == "failed" and error in status["last"]["error"], status
    tables = [json.loads(e.split(" ", 3)[3]) for e in events if e.startswith("mixer.scene mixer wide ")]
    assert [list(t["sources"]) for t in tables] == [["cam", "lt"], ["cam"]]   # the edit, then the undo
    assert "wide" not in avp.call("mixer.scene_keys_status", {})["scenes"] and status["revision"] == 0


@pytest.mark.parametrize("taking,scene,message", [
    ("pip", "pip", "scene 'pip' is being taken; edit it again when the take lands"),
    ("two", "pack", "scene 'two' is being taken and draws 'pack'; edit it again when the take lands"),
])
def test_an_edit_of_a_scene_being_taken_is_refused(live, taking, scene, message):
    avp = live()
    edit(avp, scene="two", add={"source": "pack", "place": "top_left"})   # pack drawn inline in two
    avp.taking = taking
    refused(avp, {"scene": scene, "add": {"source": "lt", "place": "full"}}, message)
    avp.taking = "wide"   # a take of a scene the edit leaves alone
    assert edit(avp, scene=scene, add={"source": "lt", "place": "full"})[0]["last"]["state"] == "applied"


def test_a_take_beginning_before_the_definition_fails_the_edit_and_changes_nothing(live, monkeypatch):
    avp = live()
    live_scenes = importlib.import_module("pyplumber.mixer.live_scenes")
    run = live_scenes.LiveScenes._run

    def take_then_run(self, *args):   # an AUTO to the scene starts after the edit was checked
        avp.taking = "pip"
        run(self, *args)
    monkeypatch.setattr(live_scenes.LiveScenes, "_run", take_then_run)
    status, events = edit(avp, scene="pip", add={"source": "lt", "place": "full", "on": False})
    assert status["last"]["state"] == "failed" and "'pip' is being taken" in status["last"]["error"], status
    # Not sent back, nor recomposed; nothing describes the key.
    assert [e.split(" ", 3)[:3] for e in events if e.startswith("mixer.scene ")] == [["mixer.scene", "mixer", "pip"]]
    assert not [e for e in events if " recompose " in e]
    assert "pip" not in avp.call("mixer.scene_keys_status", {})["scenes"] and status["revision"] == 0


def test_one_edit_at_a_time(live, monkeypatch):
    avp = live()
    from pyplumber.mixer import live_scenes
    hold = __import__("threading").Event()
    monkeypatch.setattr(live_scenes.LiveScenes, "_converge", lambda *_: hold.wait(5) and [])
    avp.call("mixer.scene_edit", {"scene": "wide", "add": {"source": "lt", "place": "full"}})
    with pytest.raises(mixer_config.ConfigError, match="another scene edit is being applied"):
        avp.call("mixer.scene_edit", {"scene": "pip", "flatten": True})
    hold.set()
    assert wait(avp)["last"]["state"] == "applied"


def test_a_restart_builds_what_the_live_edits_left(live):
    avp = live()
    doc, edits = show(), {}
    for scene, op in (("two", {"add": {"source": "pack", "place": "top_left"}}), ("pack", {"flatten": True}),
                      ("wide", {"add": {"source": "lt", "place": "ticker", "on": False}}), ("gfx", {"add": {"source": "bug", "place": "top_right"}})):
        edits = scene_edits.apply_op(edits, scene, op, scene_edits.apply(copy.deepcopy(doc), edits))
        assert edit(avp, scene=scene, **op)[0]["last"]["state"] == "applied"
    restarted = mixer_config.parse(scene_edits.apply(copy.deepcopy(doc), edits))
    live_settings = json.loads(avp.handlers["mixer.settings"](""))
    assert {k: live_settings[k] for k in ("scene_keys", "scene_info")} == {k: restarted.settings()[k] for k in ("scene_keys", "scene_info")}
    two = next(s for s in restarted.scenes if s.id == "two")
    assert list(scene_refs.scene_layers(scene_refs.of(restarted), two)) == ["cam2", "~flat0", "~flat1"]
    assert [restarted.pad_of(s) for s in ("gfx", "pack")] == ["~flat0", "~flat1"]


def test_options_say_what_the_card_may_offer_and_why_not(live):
    avp = live(flatten_spare=0)
    options = avp.call("mixer.scene_edit_options", {"scene": "two"})
    why = {c["source"]: c["ok"] or c["why"] for c in options["candidates"]}
    assert "'cam2' 2 times" in why["pip"] and "cam" not in why   # cam: no alpha
    assert all(why[s] is True for s in ("lt", "bug", "pack", "wide"))
    assert "nest 1 deep at most" in options["flatten"]["why"]   # two draws gfx, flattened
    assert [i["ok"] for i in options["items"]] == [False, True]   # cam2 has no id; gfx may go
    gfx = avp.call("mixer.scene_edit_options", {"scene": "gfx"})
    why = {c["source"]: c["ok"] or c["why"] for c in gfx["candidates"]}
    assert "cannot contain itself" in why["two"] and "cannot take 'cam2'" in why["pip"]   # alpha-only slot
    assert gfx["flatten"]["ok"] is True and gfx["items"] == [{"id": "lt", "source": "lt", "on": True, "blend": True, "ok": False,
                                                              "why": "a scene draws at least one item"}]
