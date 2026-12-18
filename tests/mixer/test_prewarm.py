"""Real Python graph/startup logic, with only the native engine substituted.

Frame correctness is tested by the native playout tests and GPU recordings;
these tests ensure READY cannot be published before the graph is warmed.
"""
import importlib
import json
import logging
from types import SimpleNamespace

import pytest

from pyplumber.mixer.cli import GraphOptions, build_application
from pyplumber.mixer import clipcache
from wipe_loader_sim import WipeLoaderSim




class NativeEngine:
    """The engine exposes node/edge readiness and records public commands."""
    def __init__(self):
        self.nodes = {}
        self.started = set()
        self.events = []
        self.missing = set()
        self.drained = set()
        self.ready = False
        self.shutdown_complete = False
        self.wipes = WipeLoaderSim()
        self.loaded_clips = self.wipes.loads   # what the running clip cache was told to load
        self.edges = SimpleNamespace(planCapacity=lambda *_: None)
        self.manager = SimpleNamespace(shouldWork=True)

    def addNode(self, node):
        self.nodes[node.parameters["name"]] = node.parameters

    def on_exception(self, name, kind, message):
        pass

    def executeCommandsFromString(self, commands):
        self.events.extend(commands.splitlines())
        self.wipes.executeCommandsFromString(commands)

    def group(self, name):
        loader = self.wipes.group(name)   # the wipe loader chain runs, ends and stops in the simulation
        def start():
            self.started.add(name)
            self.events.append("start " + name)
            if loader:
                loader.startNodes()
        def stop():
            self.events.append("stop " + name)
            if loader:
                loader.stopNodes()
        return SimpleNamespace(startNodes=start, stopNodes=stop)

    def node(self, name):
        if name in self.wipes.loader_nodes:
            return self.wipes.node(name)
        return SimpleNamespace(isWorking=self.nodes[name]["group"] in self.started, getObject=self.wipes.status)

    def getEdge(self, name, data_type=None):
        wipe_edge = self.wipes.getEdge(name)
        if wipe_edge:
            return wipe_edge
        # Readiness is supplied by the engine boundary, never by the builder.
        if name.endswith("_encoded"):
            assert data_type == "packet", "readiness must not create a VideoFrame edge before the encoder"
        self.events.append("inspect " + name)
        return SimpleNamespace(occupied=0 if name in self.missing | self.drained else 1,
                               enqueued_total=0 if name in self.missing else 1)

    def setReady(self):
        self.ready = True
        self.events.append("READY")

    def registerControlCommand(self, name, handler, _payload, _quiet=False):
        self.commands_registered = getattr(self, "commands_registered", {})
        self.commands_registered[name] = handler

    def enableControlServer(self, _port):
        pass

    def shutdown(self):
        self.shutdown_complete = True
        self.events.append("shutdown")


def application(native_boundary, fps=60, **kwargs):
    nodes, builder = native_boundary
    api = SimpleNamespace(**{
        name: getattr(nodes, name) for name in (
            "AssumeVideoFormat", "Bsf", "DecVideo", "Demux", "EncVideo",
            "FilterVideo", "ForceFPS", "ForceKeyFrame", "InputRec", "Mux",
            "Output", "PreheatVideoRouter", "Realtime", "Split", "MixerDelivery",
        )
    }, AVPlumber=NativeEngine, MixerGraphBuilder=builder)
    return build_application(GraphOptions(
        inputs=("camera-a.mp4", "camera-b.mp4"), output="program.ts",
        fps=fps, **kwargs,
    ), api=api)


def test_ready_requires_inputs_compositors_and_transition_prewarm(native_boundary):
    app = application(native_boundary)
    engine = app.avp
    assert not engine.ready
    app.start()
    events = engine.events
    # Decoded sources start once everything reading them runs, and give a frame before READY.
    for edge, group in zip(app.input_edges, app.input_groups):
        assert events.index("start output") < events.index("start " + group) < events.index("inspect " + edge) \
            < events.index("READY")
    transition_ready = events.index("inspect mixer_trans_out")
    assert events.index("node.object.set mixer_otm_scene_a outputs 2") < transition_ready
    assert events.index("node.object.set mixer_otm_scene_b outputs 2") < transition_ready
    for slot in ("a", "b"):
        restored = events.index(f"node.object.set mixer_otm_scene_{slot} outputs 1")
        assert transition_ready < restored < events.index("start output")
    assert events[-1] == "READY"
    assert engine.ready


@pytest.mark.parametrize("phase", ["input", "transition"])
def test_native_startup_error_aborts_without_waiting_for_frames(native_boundary, monkeypatch, phase):
    app = application(native_boundary)
    engine = app.avp
    edge = app.input_edges[0] if phase == "input" else "mixer_trans_out"
    engine.missing.add(edge)
    received = []
    original = engine.on_exception = lambda *args: received.append(args)
    failure = ("mixer_color_camera0", "filter_video", "unsupported CUDA storage")
    inspect = engine.getEdge
    def get_edge(name, data_type=None):
        if name == edge:
            engine.on_exception(*failure)
        return inspect(name, data_type)
    monkeypatch.setattr(engine, "getEdge", get_edge)
    monkeypatch.setattr("pyplumber.mixer.cli.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="mixer_color_camera0.*unsupported CUDA storage"):
        app.start()
    assert received == [failure]
    assert engine.on_exception is original
    assert not engine.ready


def test_static_browser_retries_its_first_paint_until_the_input_is_ready(native_boundary, monkeypatch):
    app = application(native_boundary)
    app.browser_windows = ("late", "ready")
    app.browser_input_edges = app.input_edges
    app.dmabuf_rest = "http://browser"
    app.avp.missing.add(app.input_edges[0])
    monkeypatch.setattr(app, "_browser_snapshot", lambda: {"late": {"txFrameCount": 5}})
    monkeypatch.setattr("pyplumber.mixer.application.paint_windows", lambda *args: None)
    now, refreshes = [0.0], []
    monkeypatch.setattr("pyplumber.mixer.application.time.monotonic", lambda: now[0])
    monkeypatch.setattr("pyplumber.mixer.application.time.sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    def refresh(url, ids):
        refreshes.append(list(ids))
        if len(refreshes) == 2:
            app.avp.missing.clear()
    monkeypatch.setattr("pyplumber.mixer.application.refresh_windows", refresh)
    app.start()
    assert refreshes == [["late", "ready"], ["late"]]
    assert app.avp.ready


@pytest.mark.parametrize("previous_frames", [0, 20])
def test_browser_delivery_waits_for_cuda_without_reloading(native_boundary, monkeypatch, previous_frames):
    app = application(native_boundary)
    app.browser_windows = ("moving",)
    app.browser_input_edges = (app.input_edges[0],)
    app.dmabuf_rest = "http://browser"
    app.avp.missing.add(app.input_edges[0])
    now, sent, refreshes = [0.0], [previous_frames], []
    monkeypatch.setattr("pyplumber.mixer.application.time.monotonic", lambda: now[0])
    monkeypatch.setattr(app, "_browser_snapshot", lambda: {"moving": {"txFrameCount": sent[0]}})
    monkeypatch.setattr("pyplumber.mixer.application.paint_windows", lambda *args: None)
    def sleep(seconds):
        now[0] += seconds
        if now[0] >= 3:
            app.avp.missing.clear()
    def refresh(url, ids):
        if ids:
            refreshes.append(list(ids))
            sent[0] += 1
    monkeypatch.setattr("pyplumber.mixer.application.time.sleep", sleep)
    monkeypatch.setattr("pyplumber.mixer.application.refresh_windows", refresh)
    app.start()
    assert refreshes == [["moving"]]
    assert now[0] >= 3
    assert app.avp.ready


def test_native_error_handler_restored_after_successful_start(native_boundary):
    app = application(native_boundary)
    received = []
    original = app.avp.on_exception = lambda *args: received.append(args)
    app.start()
    assert app.avp.on_exception is original
    failure = ("decoder", "dec_video", "later failure")
    app.avp.on_exception(*failure)
    assert received == [failure]
    assert app._startup_error is None


@pytest.mark.parametrize("failure", [False, True])
def test_browser_painting_resumes_after_output_warmup_or_failure(native_boundary, monkeypatch, failure):
    app = application(native_boundary)
    app.browser_windows = ("web",)
    monkeypatch.setattr(app, "_browser_snapshot", lambda: {})
    monkeypatch.setattr("pyplumber.mixer.application.refresh_windows", lambda *args: None)
    monkeypatch.setattr("pyplumber.mixer.application.paint_windows",
                        lambda url, ids, enabled: app.avp.events.append(f"paint {enabled}"))
    monkeypatch.setattr(app, "_purge_idle_imports",
                        lambda wait=False, **kwargs: app.avp.events.append(f"purge {kwargs.get('idle_ms', 500)}") or 0)
    inspect = app.avp.getEdge
    def get_edge(name, data_type=None):
        if failure and name == "mixer_trans_out":
            raise RuntimeError("warmup failed")
        return inspect(name, data_type)
    monkeypatch.setattr(app.avp, "getEdge", get_edge)
    if failure:
        with pytest.raises(RuntimeError, match="warmup failed"):
            app.start()
        assert not app.avp.ready
        assert app.avp.events[-1] == "paint True"
    else:
        app.start()
        events = app.avp.events
        assert events.index("paint False") < events.index("start output") < events.index("paint True") < events.index("READY")
        paused = events[events.index("paint False") + 1:events.index("paint True")]
        assert paused[0] == paused[-1] == "purge 0"
    assert app.avp.events.count("paint False") == app.avp.events.count("paint True") == 1


@pytest.mark.parametrize("failure", [False, True])
def test_a_failed_resume_of_painting_never_replaces_the_startup_error(native_boundary, monkeypatch, caplog, failure):
    app = application(native_boundary)
    app.browser_windows = ("web",)
    monkeypatch.setattr(app, "_browser_snapshot", lambda: {})
    monkeypatch.setattr("pyplumber.mixer.application.refresh_windows", lambda *args: None)
    def paint(url, ids, enabled):
        if enabled:
            raise OSError("browser service gone")
    monkeypatch.setattr("pyplumber.mixer.application.paint_windows", paint)
    inspect = app.avp.getEdge
    def get_edge(name, data_type=None):
        if failure and name == "mixer_trans_out":
            raise RuntimeError("warmup failed")
        return inspect(name, data_type)
    monkeypatch.setattr(app.avp, "getEdge", get_edge)
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError if failure else OSError,
                                                         match="warmup failed" if failure else "browser service gone"):
        app.start()
    assert ("browser service gone" in caplog.text) == failure and not app.avp.ready


def test_browser_pauses_while_another_input_is_still_starting(native_boundary, monkeypatch):
    app = application(native_boundary)
    app.start_sources_last = False   # every source starts with the page, as before decoded sources were held
    app.browser_windows = ("early",)
    app.browser_input_edges = (app.input_edges[0],)
    late = app.input_edges[1]
    app.avp.missing.add(late)
    now, paints = [0.0], []
    monkeypatch.setattr(app, "_browser_snapshot", lambda: {})
    monkeypatch.setattr("pyplumber.mixer.application.refresh_windows", lambda *args: None)
    monkeypatch.setattr("pyplumber.mixer.application.paint_windows",
                        lambda url, ids, enabled: paints.append((list(ids), enabled, now[0], late in app.avp.missing)))
    monkeypatch.setattr("pyplumber.mixer.application.time.monotonic", lambda: now[0])
    def sleep(seconds):
        now[0] += seconds
        if now[0] >= 2:
            app.avp.missing.clear()
    monkeypatch.setattr("pyplumber.mixer.application.time.sleep", sleep)
    app.start()
    assert paints[0] == (["early"], False, 0.0, True)
    assert paints[1][0:2] == (["early"], True)
    assert paints[1][2] >= 2 and paints[1][3] is False
    assert len(paints) == 2 and app.avp.ready


@pytest.mark.parametrize("failure", [False, True])
def test_ready_waits_for_aux_encoder_and_keeps_startup_error_handler(native_boundary, monkeypatch, failure):
    app = application(native_boundary)
    class Aux:
        def __iter__(self):
            return iter([SimpleNamespace(prefix="aux_test", node_name="aux_test_comp", listener=True, local=False,
                                         on_demand=False)])   # a held Janus bus

        def start(self, ready):
            app.avp.events.append("start aux_test")
            app.avp.started.add("aux_test")
            ready(next(iter(self)))
    app.aux_buses = Aux()
    app.avp.nodes["aux_test_comp"] = {"group": "aux_test"}   # the bus's compositor, asked for its counters
    original = app.avp.on_exception
    inspect = app.avp.getEdge
    def get_edge(name, data_type=None):
        if name == "aux_test_encoded" and failure:
            app.avp.missing.add(name)
            app.avp.on_exception("aux_test_encoder", "enc_video", "Cannot allocate memory")
        return inspect(name, data_type)
    monkeypatch.setattr(app.avp, "getEdge", get_edge)
    monkeypatch.setattr("pyplumber.mixer.cli.time.sleep", lambda _: None)
    if failure:
        with pytest.raises(RuntimeError, match="aux_test_encoder.*Cannot allocate memory"):
            app.start()
        assert not app.avp.ready
    else:
        app.start()
        events = app.avp.events
        # The bus's output is let go only once it encodes, after its counters start from zero, and
        # before the mixer says it is ready.
        assert events.index("inspect aux_test_encoded") < events.index("node.object.set aux_test_comp reset_counters true") \
            < events.index("node.object.set aux_test_rtp_output hold false") < events.index("READY")
    assert app.avp.on_exception == original


def test_unwatched_atlas_allows_program_to_go_on_air(native_boundary, monkeypatch):
    app = application(native_boundary)
    bus = SimpleNamespace(prefix="aux_atlas", node_name="aux_atlas_comp", local=True, on_demand=True, listener=None)
    class Buses(list):
        def start(self, ready):
            app.avp.group(bus.prefix).startNodes()
            ready(bus)
    app.aux_buses = Buses([bus])
    for name in (bus.node_name, "monitor_aux_atlas"):
        app.avp.nodes[name] = {"group": bus.prefix}

    def settle(compositors, window, timeout, ticking=(), **kwargs):
        assert bus.node_name in compositors
        assert ticking == [("mixer_comp_a", "mixer_comp_b")]
        return {"settled": True, "waited_sec": 0., "reason": "", "counters": {}}
    monkeypatch.setattr(app, "_wait_until_settled", settle)
    app.start()
    assert app.avp.ready
    assert "node.object.set aux_atlas_rtp_output hold false" not in app.avp.events


def test_cut_measurements_are_opt_in_and_enabled_after_encoder_start(native_boundary):
    app = application(native_boundary, cut_latency_encoder="program_encoder")
    app.start()
    command = 'mixer.measurements {"mixer": "mixer", "encoder": "program_encoder"}'
    assert app.avp.events.index("start output") < app.avp.events.index(command)
    assert app.avp.events.index(command) < app.avp.events.index("READY")
    ordinary = application(native_boundary)
    ordinary.start()
    assert not any(event.startswith("mixer.measurements ") for event in ordinary.avp.events)


def test_direct_cut_prewarm_is_opt_in_and_enabled_before_ready(native_boundary):
    app = application(native_boundary, prewarm_cut_scenes=("fullscreen_0", "fullscreen_1"))
    app.start()
    command = 'mixer.prewarm {"mixer": "mixer", "scenes": ["fullscreen_0", "fullscreen_1"]}'
    assert app.avp.events.index("start output") < app.avp.events.index(command)
    assert app.avp.events.index(command) < app.avp.events.index("READY")
    ordinary = application(native_boundary)
    ordinary.start()
    assert not any(event.startswith("mixer.prewarm ") for event in ordinary.avp.events)


def test_direct_cut_prewarm_wildcard_uses_the_current_catalogue(native_boundary):
    app = application(native_boundary, prewarm_cut_scenes=("*",))
    app.start()
    command = next(event for event in app.avp.events if event.startswith("mixer.prewarm "))
    assert json.loads(command.partition(" ")[2])["scenes"] == app.mixer.scenes()


def test_missing_transition_frame_never_publishes_ready(native_boundary, monkeypatch):
    app = application(native_boundary, preheat_timeout_sec=0.01)
    app.avp.missing.add("mixer_trans_out")
    # Advance only the clock boundary, without sleeping or native GPU work.
    ticks = iter(range(10000))
    monkeypatch.setattr("pyplumber.mixer.cli.time.monotonic", lambda: next(ticks))
    with pytest.raises(RuntimeError, match="preheat timed out"):
        app.start()
    assert not app.avp.ready
    assert "output" not in app.avp.started
    for slot in ("a", "b"):
        assert f"node.object.set mixer_otm_scene_{slot} outputs 1" in app.avp.events


def test_a_source_without_a_frame_stays_out_and_the_show_goes_on_air(native_boundary, monkeypatch):
    app = application(native_boundary, preheat_timeout_sec=0.01)
    silent = len(app.input_edges) - 1
    app.avp.missing.add(app.input_edges[silent])
    ticks = iter(range(10000))
    monkeypatch.setattr("pyplumber.mixer.cli.time.monotonic", lambda: next(ticks))
    app.start()
    assert app.avp.ready
    assert app.absent_inputs == (app.input_edges[silent],)
    for slot in ("a", "b"):   # no tick of a scene showing it waits for it
        assert f"node.object.set mixer_comp_{slot} release_input {silent}" in app.avp.events


def test_both_slots_share_rate_and_delay_without_second_resampler(native_boundary):
    app = application(native_boundary, mixer_latency_ms=50)
    for slot in ("a", "b"):
        node = app.avp.nodes[f"mixer_comp_{slot}"]
        assert node["fps"] == "60/1"
        assert node["latency_ms"] == 50
        assert "warmup_timeout_ms" not in node   # a cold load must not flip to a partial canvas
        gate = app.avp.nodes[f"mixer_pts_gate_{slot}"]
        assert gate["type"] == "mixer_pts_gate"
        assert gate["src"] == node["dst"]
        assert gate["fps"] == "60/1"
        assert app.avp.nodes[f"mixer_otm_scene_{slot}"]["src"] == gate["dst"]
    output = app.avp.nodes["mixer_pts_gate_output"]
    assert output["src"] == app.avp.nodes["mixer_wipe_sel"]["dst"]


def test_compositors_wake_for_every_frame_unless_told_how_often_to_look(native_boundary):
    nodes = application(native_boundary).avp.nodes
    assert all("input_poll_ms" not in nodes[f"mixer_comp_{slot}"] for slot in "ab")
    nodes = application(native_boundary, mixer_input_poll_ms=8).avp.nodes
    assert [nodes[f"mixer_comp_{slot}"]["input_poll_ms"] for slot in "ab"] == [8, 8]
    assert "input_poll_ms" not in nodes["mixer_wipe_overlay"]   # two inputs: nothing to save


def test_prewarm_does_not_rebuild_graph_or_change_requested_program(native_boundary):
    app = application(native_boundary)
    app.mixer.initialize_routes()
    initial_nodes = dict(app.avp.nodes)
    app.mixer.begin_transition_preheat()
    app.mixer.finish_transition_preheat()
    assert app.avp.nodes == initial_nodes
    assert app.mixer.current_scene == "fullscreen_0"
    preview = [event for event in app.avp.events if event.startswith("mixer.preview ")]
    assert json.loads(preview[-1].partition(" ")[2])["scene"] == "fullscreen_0"


def test_media_wipe_path_is_registered_without_starting_an_empty_clip(native_boundary):
    app = application(native_boundary, wipe_cache_mb=0)   # the decode-per-take chain
    app.start()
    engine = app.avp
    init = next(event for event in engine.events if event.startswith("mixer.init "))
    config = json.loads(init.split(" ", 2)[2])
    assert config["wipe_group"] == "mixer_wipe"
    assert config["wipe_input_node"] == "mixer_wipe_input"
    assert "wipe_overlay" not in config and "wipe_cache_store" not in config
    assert "mixer_wipe_cache" not in engine.nodes
    assert engine.nodes["mixer_wipe_input"]["group"] == "mixer_wipe"
    # The whole chain, clip conforming included, is started with the group, per take.
    assert engine.nodes["mixer_wipe_rt_fps"]["group"] == "mixer_wipe"
    assert engine.nodes["mixer_wipe_overlay"]["src"] == ["mixer_final_wipe_in", "mixer_wipe_rt_fps_out"]
    assert engine.nodes["mixer_wipe_overlay"]["active_inputs"] == 3
    assert "same_tick_input" not in engine.nodes["mixer_wipe_overlay"]
    pacer = engine.nodes["mixer_wipe_rt"]   # stamps the clip as it plays; a marker would end the compositor's input
    assert pacer["set_pts"] is True and not pacer.get("forward_eof")
    assert "mixer_wipe" not in engine.started and "mixer_wipe_load" not in engine.started
    # A VP8/VP9 WebM wipe keeps its alpha only through libvpx.
    assert engine.nodes["mixer_wipe_dec"]["codec_map"] == {"vp8": "libvpx", "vp9": "libvpx-vp9"}
    upload = engine.nodes["mixer_wipe_fmt"]
    assert upload["hwaccel"] == config["hwaccel"]
    assert upload["graph"].split(",")[-1] == "hwupload_cuda=pinned=1"


def test_cached_wipe_chain_runs_from_startup_parked_and_is_never_stopped(native_boundary):
    # A take arms the resident player and compositor instead of creating, starting and
    # stopping nodes: nothing churns CUDA allocations or threads under the program.
    app = application(native_boundary, wipe_cache_mb=256, wipe_file="/media/wipe.mov")
    app.start()
    engine = app.avp
    events = engine.events
    init = next(event for event in events if event.startswith("mixer.init "))
    config = json.loads(init.split(" ", 2)[2])
    assert config["wipe_input_node"] == "mixer_wipe_cache"
    assert config["wipe_overlay"] == "mixer_wipe_overlay"
    assert config["wipe_cache_store"] == "clips"
    assert "wipe_flush_edges" not in config
    # The player feeds the compositor directly, stamped on the output grid; the
    # compositor starts parked.
    assert "mixer_wipe_rt_fps" not in engine.nodes
    assert engine.nodes["mixer_wipe_cache"]["group"] == "mixer_wipe"
    assert engine.nodes["mixer_wipe_overlay"]["src"] == ["mixer_final_wipe_in", "mixer_wipe_cached"]
    assert engine.nodes["mixer_wipe_overlay"]["active_inputs"] == 0
    assert engine.nodes["mixer_wipe_overlay"]["same_tick_input"] == 0
    # Started with the mixer's own groups; the preload only starts the decode chain and
    # tells the running player which clip it delivers.
    player = events.index("start mixer_wipe")
    assert events.index("start mixer") < player < events.index("start output")
    load = events.index('node.object.set mixer_wipe_cache load "/media/wipe.mov"')
    assert player < load < events.index("start mixer_wipe_load") < events.index("stop mixer_wipe_load")
    assert events.index("stop mixer_wipe_load") < events.index("READY")
    assert "stop mixer_wipe" not in events
    assert not any(event.startswith("mixer.wipe.warmup") for event in events)
    assert engine.loaded_clips == ["/media/wipe.mov"]
    # The loader paces the clip but keeps its own timestamps, and passes the end-of-stream
    # marker on: the cache ends a load on that marker and on nothing else.
    pacer = engine.nodes["mixer_wipe_rt"]
    assert pacer["forward_eof"] is True and pacer["set_pts"] is False
    # clipcache.preload() stops, inspects and clears this chain by these names.
    loader = [name for name, node in engine.nodes.items() if node["group"] == "mixer_wipe_load"]
    assert loader == ["mixer_" + name for name in clipcache.LOADER_NODES]
    assert [engine.nodes[name].get("dst") or engine.nodes[name]["routing"]["v:0"] for name in loader] == [
        "mixer_" + edge for edge in (*clipcache.LOADER_EDGES, clipcache.CACHE_INPUT_EDGE)]
    assert engine.nodes["mixer_wipe_dec"]["dst"] == "mixer_" + clipcache.DECODED_EDGE
    assert engine.nodes["mixer_" + clipcache.CACHE_NODE]["src"] == "mixer_" + clipcache.CACHE_INPUT_EDGE


def test_a_held_wipe_request_reaches_the_engine_whole_and_no_hold_sends_none(native_boundary):
    # mixer.wipe "hold" (src/avplumber.cpp): the plateau's progress and length go as given; without
    # a hold the command is the one sent before holds existed, byte for byte.
    app = application(native_boundary, fps=50, wipe_cache_mb=256, wipe_file="/media/wipe.mov")
    app.start()
    events = app.avp.events
    app.mixer.wipe("fullscreen_1", "/media/wipe.mov", duration_sec=1.2, hold={"at": 0.35, "sec": 0.36})
    app.mixer.wipe("fullscreen_0", "/media/wipe.mov", duration_sec=1.2)
    held, plain = [e for e in events if e.startswith("mixer.wipe {")][-2:]
    assert json.loads(held.partition(" ")[2]) == {
        "mixer": "mixer", "scene": "fullscreen_1", "wipe_file": "/media/wipe.mov", "duration_sec": 1.2,
        "hold": {"at": 0.35, "sec": 0.36}}
    assert plain == ('mixer.wipe {"mixer": "mixer", "scene": "fullscreen_0", '
                     '"wipe_file": "/media/wipe.mov", "duration_sec": 1.2}')


@pytest.mark.parametrize("fps, delay_ms", [(25, 40), (30, 1000 / 30), (50, 40), (60, 1000 / 30)])
def test_a_scrubbed_wipe_clip_is_pushed_one_frame_before_the_overlay_deadline(native_boundary, fps, delay_ms):
    # As late as the overlay can still draw it: a lever wipe follows the T-bar as soon as a mix does.
    nodes = application(native_boundary, fps=fps, wipe_cache_mb=256).avp.nodes
    assert nodes["mixer_wipe_cache"]["scrub_delay_ms"] == pytest.approx(delay_ms)
    assert nodes["mixer_wipe_overlay"]["latency_ms"] - delay_ms == pytest.approx(1000 / fps)


def test_a_wipe_evicted_by_a_later_wipe_fails_the_start(native_boundary):
    app = application(native_boundary, wipe_cache_mb=256, wipe_file="/media/wipe.mov")
    app.wipe_files = ("/media/second.mov",)
    app.avp.wipes.budget_frames = 200   # either clip of 120 frames fits, both do not
    with pytest.raises(RuntimeError, match=r"/media/wipe\.mov.* 120 MiB.* 200 MiB"):
        app.start()
    assert app.avp.loaded_clips == ["/media/wipe.mov", "/media/second.mov"] and not app.avp.ready


def test_a_strict_wipe_cache_starts_without_a_failed_clip_and_names_it(native_boundary):
    app = application(native_boundary, wipe_cache_mb=256, wipe_file="/media/wipe.mov",
                      wipe_cache_format="nvjpeg", wipe_cache_fallback="none")
    node = app.avp.nodes["mixer_wipe_cache"]
    # The budget is the library's own size, bounded by the free VRAM the cache must leave.
    assert (node["fallback"], node["budget_mb"], node["vram_headroom_mb"]) == ("none", 0, 1024)
    app.wipe_files = ("/media/second.mov",)
    app.avp.wipes.script = [{"decoded": 120, "cached": 120},
                            {"decoded": 120, "cached": 0,
                             "failed": {"frame": 7, "error": "nvJPEG rejected the cached bitstream, status 3"}}]
    app.start()
    assert app.avp.ready
    assert app.avp.loaded_clips == ["/media/wipe.mov", "/media/second.mov"]   # never loaded twice
    assert app.wipe_cache_unavailable == {"/media/second.mov": "frame 7: nvJPEG rejected the cached bitstream, status 3"}


@pytest.mark.parametrize("cache_mb, store", [(0, None), (256, "clips")])
def test_mixer_init_names_the_wipe_cache_store_only_when_caching(native_boundary, cache_mb, store):
    # mixer.status reports the store it is given; without one it has no wipe_cache.
    app = application(native_boundary, wipe_cache_mb=cache_mb)
    app.start()
    init = next(event for event in app.avp.events if event.startswith("mixer.init "))
    assert json.loads(init.split(" ", 2)[2]).get("wipe_cache_store") == store


def test_mixer_init_names_the_canvas_a_dip_colour_is_converted_for(native_boundary):
    app = application(native_boundary)
    app.start()
    init = next(event for event in app.avp.events if event.startswith("mixer.init "))
    assert json.loads(init.split(" ", 2)[2])["color"] == "sdr"


def test_compatibility_import_keeps_the_real_builder(native_boundary):
    _, builder = native_boundary
    assert importlib.import_module("pyplumber.mixer").MixerGraphBuilder is builder


def test_stop_waits_for_the_engine_shutdown(native_boundary):
    app = application(native_boundary)
    app.start()
    app.stop()
    assert app.avp.shutdown_complete


def test_stop_asks_every_input_group_before_the_serial_shutdown(native_boundary):
    app = application(native_boundary)
    app.start()
    app.stop()
    events = app.avp.events
    stops = [events.index("stop " + group) for group in app.input_groups]
    assert len(stops) == 2 and max(stops) < events.index("shutdown") == len(events) - 1


def test_stop_after_a_panic_leaves_groups_to_the_running_shutdown(native_boundary):
    app = application(native_boundary)
    app.start()
    app.avp.manager.shouldWork = False
    app.stop()
    assert not any(event.startswith("stop ") for event in app.avp.events)
    assert app.avp.events[-1] == "shutdown"


def test_panic_ends_the_run_loop_and_the_process_fails(native_boundary, monkeypatch):
    import pyplumber.mixer.cli as mixer
    app = application(native_boundary)
    app.start = lambda: None
    sleeps = []
    def sleep(_seconds):
        sleeps.append(_seconds)
        app.avp.manager.shouldWork = len(sleeps) < 3
    monkeypatch.setattr(mixer.time, "sleep", sleep)
    monkeypatch.setattr(mixer, "build_application", lambda _options: app)
    with pytest.raises(SystemExit, match="auto_restart panic") as exit_:
        mixer.main(["--input", "a.mp4", "--output", "p.ts"])
    assert len(sleeps) == 3 and exit_.value.code
    assert app.avp.events[-1] == "shutdown"


def test_interrupt_stops_cleanly_without_failing(native_boundary, monkeypatch):
    import pyplumber.mixer.cli as mixer
    app = application(native_boundary)
    def interrupted(*_):
        raise KeyboardInterrupt
    monkeypatch.setattr(mixer, "build_application", lambda _options: app)
    app.start = interrupted
    mixer.main(["--input", "a.mp4", "--output", "p.ts"])
    assert app.avp.events[-1] == "shutdown"


def test_consumed_prewarm_frame_still_proves_readiness(native_boundary, monkeypatch):
    app = application(native_boundary, preheat_timeout_sec=0.01)
    app.avp.drained.add("mixer_trans_out")
    ticks = iter(range(10000))
    monkeypatch.setattr("pyplumber.mixer.cli.time.monotonic", lambda: next(ticks))
    app.start()
    assert app.avp.ready


def test_program_excludes_frames_from_before_prewarm_finished(native_boundary, monkeypatch):
    monkeypatch.setattr("time.monotonic_ns", lambda: 123456789000)
    app = application(native_boundary)
    assert app.avp.nodes["mixer_otm_final"]["outputs"] == 0
    app.start()
    assert "node.object.set mixer_otm_final enable_from 123457" in app.avp.events
    assert app.avp.events.index("inspect mixer_final_out") < app.avp.events.index("READY")


@pytest.mark.parametrize("count, lit", [(70, [0, 63, 64, 69]), (150, [0, 63, 64, 127, 128, 149])])
def test_pad_masks_above_64_travel_as_bit_strings(native_boundary, tmp_path, count, lit):
    """A show wider than 64 pads cannot put active_inputs in a JSON number, so the builder sends
    the least-significant-bit-first bit string mixer_compositor also parses."""
    doc = {
        "canvas": {"width": 320, "height": 180, "fps": 60},
        "sources": [{"id": f"s{i}", "kind": "video", "path": f"/m/{i}.mp4", "width": 320, "height": 180}
                    for i in range(count)],
        "scenes": [{"id": "wide", "items": [{"source": f"s{i}", "dst": {"x": 0, "y": 0, "w": 320, "h": 180}}
                                            for i in lit]}],
        "initial_scene": "wide",
    }
    path = tmp_path / "wide.json"
    path.write_text(json.dumps(doc))
    class ConfigEngine(NativeEngine):   # a config-driven show also registers demo commands
        def registerControlCommand(self, *args, **kwargs):
            pass

    nodes, builder = native_boundary
    api = SimpleNamespace(**{name: getattr(nodes, name) for name in (
        "AssumeVideoFormat", "Bsf", "DecVideo", "Demux", "EncVideo", "FilterVideo", "ForceFPS",
        "ForceKeyFrame", "InputRec", "Mux", "Output", "PreheatVideoRouter", "Realtime", "Split", "MixerDelivery")},
        AVPlumber=ConfigEngine, MixerGraphBuilder=builder)
    app = build_application(GraphOptions(config=str(path), output="program.ts"), api=api)

    masks = {slot: app.avp.nodes[f"mixer_comp_{slot}"]["active_inputs"] for slot in ("a", "b")}
    program = [m for m in masks.values() if m != 0]
    assert len(program) == 1
    mask = program[0]
    assert isinstance(mask, str), f"mask past bit 63 must not be a JSON number: {mask!r}"
    assert [i for i, bit in enumerate(mask) if bit == "1"] == lit
    assert len(app.avp.nodes["mixer_comp_a"]["src"]) == count


@pytest.mark.parametrize("fan_out, node_type", [(None, "one_to_many"), ("thread", "one_to_many"),
                                                ("event_loop", "one_to_many_nb")])
def test_a_source_is_fanned_out_by_a_thread_unless_the_canvas_names_the_event_loop(native_boundary, tmp_path,
                                                                                    fan_out, node_type):
    doc = {
        "canvas": {"width": 320, "height": 180, "fps": 60, **({"source_fan_out": fan_out} if fan_out else {})},
        "sources": [{"id": f"s{i}", "kind": "video", "path": f"/m/{i}.mp4", "width": 320, "height": 180}
                    for i in range(6)],
        "scenes": [{"id": "wide", "items": [{"source": "s0", "dst": {"x": 0, "y": 0, "w": 320, "h": 180}}]}],
        "initial_scene": "wide",
    }
    path = tmp_path / "show.json"
    path.write_text(json.dumps(doc))
    class ConfigEngine(NativeEngine):
        def registerControlCommand(self, *args, **kwargs):
            pass

    nodes, builder = native_boundary
    api = SimpleNamespace(**{name: getattr(nodes, name) for name in (
        "AssumeVideoFormat", "Bsf", "DecVideo", "Demux", "EncVideo", "FilterVideo", "ForceFPS",
        "ForceKeyFrame", "InputRec", "Mux", "Output", "PreheatVideoRouter", "Realtime", "Split", "MixerDelivery")},
        AVPlumber=ConfigEngine, MixerGraphBuilder=builder)
    engine = build_application(GraphOptions(config=str(path), output="program.ts"), api=api).avp.nodes
    for i in range(6):
        fan = engine[f"mixer_otm_s{i}"]
        assert fan["type"] == node_type
        # The loop that paces the source also hands its frames out: no thread wakes in between.
        assert fan.get("event_loop") == (engine[f"realtime_{i}"]["event_loop"] if node_type == "one_to_many_nb" else None)
        assert fan["drop"] is True


def test_source_fan_out_rejects_unknown_modes():
    from pyplumber.mixer import config as mixer_config
    doc = {"canvas": {"width": 320, "height": 180, "fps": 60, "source_fan_out": "fibre"},
           "sources": [{"id": "s0", "kind": "video", "path": "/m/0.mp4", "width": 320, "height": 180}],
           "scenes": [{"id": "wide", "items": [{"source": "s0", "dst": {"x": 0, "y": 0, "w": 320, "h": 180}}]}],
           "initial_scene": "wide"}
    with pytest.raises(mixer_config.ConfigError, match="source_fan_out must be one of thread, event_loop"):
        mixer_config.parse(doc)


def test_geometry_is_resolved_by_two_compositors_without_filter_branches(native_boundary):
    app = application(native_boundary)
    nodes = app.avp.nodes
    assert not any(name.startswith(("mixer_cs_", "layout_preheat_")) for name in nodes)
    for slot in ("a", "b"):
        compositor = nodes[f"mixer_comp_{slot}"]
        assert "scale" not in compositor   # kernels load at init; the parameter is gone
        assert compositor["src"] == [f"mixer_source_{i}_{slot}" for i in range(2)]
        for i in range(2):
            assert f"mixer_source_{i}_{slot}" in nodes[f"mixer_otm_source_{i}"]["dst"]
    layer = nodes["mixer_comp_a"]["layers"][0]
    assert layer == {"input": 0, "dst_x": 0, "dst_y": 0, "dst_w": 1080, "dst_h": 1920, "fit": "contain", "source_canvas": {"w": 1920, "h": 1080}}
    commands = [event for event in app.avp.events if event.startswith("mixer.source ")]
    assert commands == [f"mixer.source mixer source_{i} mixer_otm_source_{i} {i}" for i in range(2)]


def test_scene_geometry_is_sparse_and_filter_graphs_are_rejected(native_boundary):
    _, builder = native_boundary
    engine = NativeEngine()
    mixer = builder(engine)
    for i in range(4):
        mixer.add_source(f"camera{i}", f"decoded{i}", "input")
    with pytest.raises(ValueError, match="filter the source upstream"):
        mixer.add_scene("old", {"camera3": {"graph": "scale_cuda=w=640:h=360"}})
    mixer.add_scene("program", {"camera3": {"dst_x": 100, "dst_w": 640, "dst_h": 360}})
    mixer.set_initial_scene("program")
    mixer.build()
    assert engine.nodes["mixer_comp_a"]["layers"] == [
        {"input": 3, "dst_x": 100, "dst_w": 640, "dst_h": 360}]
    assert engine.nodes["mixer_comp_b"]["layers"] == []
    assert not any(name.startswith("mixer_cs_") for name in engine.nodes)


def test_startup_failure_is_reported_before_native_cleanup(monkeypatch):
    import os
    import pyplumber.mixer.cli as mixer
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    monkeypatch.setenv("AVP_MIXER_STARTUP_FD", str(write_fd))
    def start():
        raise RuntimeError("aux_test_encoder: invalid preset")
    def stop():
        # A real native stop can hang here; the parent must already have the failure.
        assert os.read(read_fd, 4000) == b"aux_test_encoder: invalid preset"
        assert "AVP_MIXER_STARTUP_FD" not in os.environ
    app = SimpleNamespace(start=start, stop=stop)
    monkeypatch.setattr(mixer, "parse_args", lambda _: SimpleNamespace(webui_url=""))
    monkeypatch.setattr(mixer, "build_application", lambda _: app)
    try:
        with pytest.raises(RuntimeError, match="aux_test_encoder: invalid preset"):
            mixer.main([])
    finally:
        os.close(read_fd)


def test_successful_start_closes_private_setup_pipe(monkeypatch):
    import os
    read_fd, write_fd = os.pipe()
    os.set_blocking(read_fd, False)
    monkeypatch.setenv("AVP_MIXER_STARTUP_FD", str(write_fd))
    from pyplumber.mixer.application import _startup_result
    _startup_result()
    try:
        assert os.read(read_fd, 4000) == b""
        assert "AVP_MIXER_STARTUP_FD" not in os.environ
    finally:
        os.close(read_fd)


def test_decoded_sources_start_after_outputs_and_are_released_while_held(native_boundary):
    app = application(native_boundary)
    seen = []
    app.after_sources = lambda application: seen.append(list(application.avp.events))
    app.start()
    events = app.avp.events
    first_source = min(events.index("start " + group) for group in app.input_groups)
    # Nothing waits for them meanwhile: the program compositors let go of every input first.
    released = [i for i, event in enumerate(events) if " release_input " in event]
    assert released and max(released) < first_source
    assert events.index("start output") < first_source
    # The step after the sources runs once each gave a frame, before the show is released.
    assert seen and all("inspect " + edge in seen[0] for edge in app.input_edges) and "READY" not in seen[0]


def test_a_failing_after_sources_step_never_fails_the_start(native_boundary):
    app = application(native_boundary)
    def fail(_application):
        raise RuntimeError("boom")
    app.after_sources = fail
    app.start()
    assert app.avp.ready
