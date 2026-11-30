"""mixer.input (pyplumber/mixer/input_slots.py): a declared source stopped, started and swapped while
the show runs, as tests/mixer/source_churn.py does by hand; the commands it gives the engine."""
import json

import pytest

import subprocess

from pyplumber.mixer import config as mixer_config

from pyplumber.mixer.input_slots import InputSlots, raw_frame_bytes, register_input_commands

BOX = {"x": 0, "y": 0, "w": 200, "h": 100}
GFX = {"color": "sdr", "width": 200, "height": 100}


def show(media):
    return {
        "canvas": {"width": 1920, "height": 1080, "fps": 50},
        "sources": [
            {"id": "cam", "kind": "video", "path": f"{media}/cam.mp4", "width": 1920, "height": 1080, "has_audio": True},
            {"id": "lt", "kind": "video", "path": f"{media}/lt.mov", "alpha": True, **GFX},
            {"id": "kf", "kind": "video", "path": f"{media}/fill.mp4", "alpha": {"layout": "key_fill", "key": f"{media}/key.mp4"}, **GFX},
            {"id": "seq", "kind": "video", "path": f"{media}/seq_%04d.png", "alpha": True, **GFX},
            {"id": "logo", "kind": "video", "path": f"{media}/logo.png", "alpha": True, **GFX},
            {"id": "web", "kind": "browser", "url": "http://127.0.0.1/", "width": 1920, "height": 1080, "color": "sdr"},
            {"id": "ndi", "kind": "ndi", "name": "HOST (cam)", "width": 1920, "height": 1080, "color": "sdr"},
            {"id": "raw", "kind": "nv12", "path": f"{media}/raw.yuv", "width": 64, "height": 32, "color": "sdr"},
        ],
        # cam twice in one scene: two inputs of the scene slots; g flattened: a source of kind scene.
        "scenes": [{"id": "x", "items": [{"source": "cam", "dst": BOX}, {"source": "cam", "dst": BOX}]},
                   {"id": "g", "flatten": True, "items": [{"source": "lt", "dst": BOX}]},
                   {"id": "y", "items": [{"source": "g", "dst": BOX}]}],
    }


class Engine:
    """As the engine: commands are run one by one, and one that fails is logged, never raised."""
    def __init__(self):
        self.commands, self.handlers = [], {}

    def executeCommandsFromString(self, text):
        self.commands += text.splitlines()

    def registerControlCommand(self, name, handler, *_):
        self.handlers[name] = handler

    def call(self, name, request=None):
        return json.loads(self.handlers[name]("" if request is None else json.dumps(request)))


FORMATS = {}   # path -> what the probe tells of it


@pytest.fixture
def media(tmp_path):
    for name in ("cam.mp4", "cam2.mp4", "wide.mp4", "mute.mp4", "hlg.mp4", "lt.mov", "lt2.mov", "logo.png", "logo2.png",
                 "fill.mp4"):
        (tmp_path / name).write_bytes(b"x")
    frame = raw_frame_bytes("nv12", 64, 32)
    (tmp_path / "raw.yuv").write_bytes(bytes(frame * 2))
    (tmp_path / "raw2.yuv").write_bytes(bytes(frame * 3))
    (tmp_path / "short.yuv").write_bytes(bytes(frame - 1))
    hd = {"codec": "h264", "width": 1920, "height": 1080, "pix_fmt": "nv12", "color_transfer": "bt709", "audio": True}
    FORMATS.clear()
    FORMATS.update({f"{tmp_path}/cam.mp4": hd, f"{tmp_path}/cam2.mp4": hd,
                    f"{tmp_path}/wide.mp4": {**hd, "width": 3840, "height": 2160},
                    f"{tmp_path}/mute.mp4": {**hd, "audio": False},
                    f"{tmp_path}/hlg.mp4": {**hd, "color_transfer": "arib-std-b67"},
                    f"{tmp_path}/lt.mov": {"codec": "prores", "width": 200, "height": 100, "pix_fmt": "yuva444p12le"},
                    f"{tmp_path}/lt2.mov": {"codec": "prores", "width": 200, "height": 100, "pix_fmt": "yuva444p12le"},
                    f"{tmp_path}/logo.png": {"codec": "png", "width": 200, "height": 100, "pix_fmt": "rgba"},
                    f"{tmp_path}/logo2.png": {"codec": "png", "width": 200, "height": 100, "pix_fmt": "rgba"}})
    return tmp_path


def input_slots(media, *, aux=("aux_bank_comp",), flatten=("mixer_flat0",), probe=lambda path: FORMATS.get(path, {})):
    cfg = mixer_config.parse(show(media))
    engine = Engine()
    # As application.py builds them: one scene slot input per alias, cam's two first.
    inputs = [(0, 1), *((i,) for i in range(2, 2 + len(cfg.declared_sources) - 1))]
    slots = InputSlots(engine, cfg, program=["mixer_comp_a", "mixer_comp_b"], program_inputs=inputs, aux=aux,
                       flatten_nodes=lambda: flatten, probe=probe, drain_sec=0)
    register_input_commands(engine, slots)
    return engine, slots


def slots(media, **kwargs):
    return input_slots(media, **kwargs)[0]


def released(*inputs, comps=("mixer_comp_a", "mixer_comp_b")):
    return [f"node.object.set {comp} release_input {i}" for comp in comps for i in inputs]


def released_all(program, others):
    """A slot's program inputs on both scene slots, then its input on the AUX bank and the flatten node."""
    return [*released(*program), *released(others, comps=("aux_bank_comp", "mixer_flat0"))]


CAM_RELEASED = released_all((0, 1), 0)


@pytest.mark.parametrize("source,group,stop_commands", [
    ("cam", "input_0", CAM_RELEASED),                  # every compositor waiting for it lets go
    ("kf", "input_2", released_all((3,), 2)),         # a key and fill pair is one group
])
def test_stop_then_start(media, source, group, stop_commands):
    engine = slots(media)
    assert engine.call("mixer.input", {"source": source, "op": "stop"})["state"] == "stopped"
    assert engine.commands == [f"group.stop {group}", *stop_commands]
    engine.commands.clear()
    assert engine.call("mixer.input", {"source": source, "op": "stop"})["state"] == "stopped"
    assert engine.commands == []   # nothing to stop
    assert engine.call("mixer.input", {"source": source, "op": "start"})["state"] == "on"
    assert engine.commands == [f"group.start {group}"]


def test_the_sources_the_show_went_on_air_without_are_let_go_and_one_that_did_not_start_starts(media):
    engine, input_slots_ = input_slots(media)
    input_slots_.release_absent(["input_0", "input_6"], failed=["input_6"])
    assert engine.commands == [*CAM_RELEASED, *released_all((7,), 6)]
    rows = {r["source"]: r["state"] for r in engine.call("mixer.input_status")}
    assert (rows["cam"], rows["ndi"]) == ("on", "stopped")   # cam is silent, but running
    engine.commands.clear()
    assert engine.call("mixer.input", {"source": "ndi", "op": "start"})["state"] == "on"
    assert engine.commands == ["group.start input_6"]


@pytest.mark.parametrize("source,group,url", [("cam", "input_0", "cam2.mp4"), ("lt", "input_1", "lt2.mov"),
                                              ("logo", "input_4", "logo2.png")])
def test_swap_sets_the_url_and_restarts_the_group(media, source, group, url):
    engine = slots(media)
    row = engine.call("mixer.input", {"source": source, "op": "swap", "url": f"{media}/{url}"})
    assert engine.commands == [f'node.param.set {group} url "{media}/{url}"', f"group.restart {group}"]
    assert (row["url"], row["state"]) == (f"{media}/{url}", "on")


def test_a_stopped_slot_keeps_a_swapped_file_for_its_next_start(media):
    engine = slots(media)
    engine.call("mixer.input", {"source": "raw", "op": "stop"})
    engine.commands.clear()
    engine.call("mixer.input", {"source": "raw", "op": "swap", "url": f"{media}/raw2.yuv"})
    assert engine.commands == [f'node.param.set input_7 url "{media}/raw2.yuv"']
    assert {r["source"]: r for r in engine.call("mixer.input_status")}["raw"]["url"] == f"{media}/raw2.yuv"


@pytest.mark.parametrize("source,url,reason", [
    ("cam", "relative.mp4", "absolute path of an existing file"),
    ("cam", "/nonexistent/cam.mp4", "absolute path of an existing file"),
    ("cam", "rtmp://example.org/live", "absolute path of an existing file"),
    ("cam", "{media}/wide.mp4", "a swap keeps the format"),
    ("cam", "{media}/fill.mp4", "a swap keeps the format"),   # nothing tells its format
    ("cam", "{media}/hlg.mp4", "a swap keeps the format"),    # an HLG file into an SDR slot
    ("cam", "{media}/mute.mp4", "no audio stream; the slot plays its audio"),
    ("cam", "{media}/logo.png", "a clip slot takes a clip"),
    ("logo", "{media}/lt.mov", "a still slot takes a still"),
    ("lt", "{media}/cam.mp4", "a swap keeps the format"),
    ("raw", "{media}/short.yuv", "not whole 64x32 nv12 pictures"),
    ("kf", "{media}/cam.mp4", "key and fill pair is two files"),
    ("seq", "{media}/cam.mp4", "image sequence"),
    ("ndi", "{media}/cam.mp4", "live feed"),
])
def test_a_swap_is_refused_outside_its_slots_files_and_kinds(media, source, url, reason):
    engine = slots(media)
    with pytest.raises(mixer_config.ConfigError, match=reason):
        engine.call("mixer.input", {"source": source, "op": "swap", "url": url.format(media=media)})
    assert engine.commands == []
    assert {r["source"]: r for r in engine.call("mixer.input_status")}[source]["url"] != url.format(media=media)


def test_a_swap_whose_probe_times_out_is_refused(media):
    def probe(path):
        raise subprocess.TimeoutExpired("ffprobe", 30)
    engine = slots(media, probe=probe)
    with pytest.raises(mixer_config.ConfigError, match="ffprobe did not read the format within 30 s"):
        engine.call("mixer.input", {"source": "cam", "op": "swap", "url": f"{media}/cam2.mp4"})
    assert engine.commands == []


def test_probes_run_outside_the_lock_and_a_swap_meanwhile_refuses_the_other(media):
    engine, input_slots_ = input_slots(media)
    other = [{"source": "cam", "op": "swap", "url": f"{media}/cam2.mp4"}]
    def probe(path):
        assert not input_slots_.lock.locked()   # mixer.input_status and the other ops go on
        if other:   # another swap lands while this one probes
            engine.call("mixer.input", other.pop())
        return FORMATS.get(path, {})
    input_slots_.probe = probe
    with pytest.raises(mixer_config.ConfigError, match="swapped to .* meanwhile"):
        engine.call("mixer.input", {"source": "cam", "op": "swap", "url": f"{media}/cam2.mp4"})


@pytest.mark.parametrize("request_,reason", [
    *(({"source": "web", "op": op}, "capture service") for op in ("stop", "start", "swap")),
    *(({"source": "g", "op": op}, "flattened scene") for op in ("stop", "start", "swap")),
    ({"source": "nope", "op": "stop"}, "unknown source"),
    ({"source": "cam", "op": "pause"}, "op must be one of"),
    ({"source": "cam", "op": "stop", "url": "/x"}, "unknown field"),
])
def test_requests_are_checked_before_anything_runs(media, request_, reason):
    engine = slots(media)
    with pytest.raises(mixer_config.ConfigError, match=reason):
        engine.call("mixer.input", request_)
    assert engine.commands == []


def test_status_names_each_slots_state_location_and_operations(media):
    engine = slots(media)
    engine.call("mixer.input", {"source": "ndi", "op": "stop"})
    rows = {r["source"]: r for r in engine.call("mixer.input_status")}
    assert list(rows) == ["cam", "lt", "kf", "seq", "logo", "web", "ndi", "raw", "g"]
    assert rows["ndi"] == {"source": "ndi", "kind": "ndi", "alpha_label": "", "state": "stopped",
                           "url": "HOST (cam)", "ops": ["stop", "start"]}
    assert rows["cam"]["ops"] == ["stop", "start", "swap"] and rows["cam"]["url"] == f"{media}/cam.mp4"
    assert rows["kf"]["alpha_label"] == "k+f" and rows["kf"]["ops"] == ["stop", "start"]
    assert rows["web"]["ops"] == rows["g"]["ops"] == []
