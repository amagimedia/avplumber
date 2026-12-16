from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pyplumber.mixer.application import LIVE_READ_TIMEOUT_S, infer_output_format

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer import config as mc
from pyplumber.mixer.config import probe_video_stream   # conftest stubs the module's own for show builds
from pyplumber.mixer.color import Color
from pyplumber.mixer.graph import MixerGraphBuilder
from pyplumber.mixer.cli import DIRECT_INPUT_LIMIT, GraphOptions, build_application, parse_args
from wipe_loader_sim import WipeLoaderSim


class FakeNode:
    node_type = "unknown"

    def __init__(self, parameters):
        self.parameters = {"type": self.node_type, **parameters}


def node_type(name):
    return type(name, (FakeNode,), {"node_type": name})


class FakeGroup:
    def startNodes(self):
        pass

    def stopNodes(self):
        pass


class FakeEdges:
    def __init__(self):
        self.plans = []

    def planCapacity(self, pattern, capacity):
        self.plans.append((pattern, capacity))


class FakeAvp:
    def __init__(self):
        self.nodes = []
        self.commands = []
        self.wipes = WipeLoaderSim()
        self.control_port = None
        self.ready = False
        self.edges = FakeEdges()
        self.shut_down = False

    def on_exception(self, name, kind, message):
        pass

    def addNode(self, node):
        self.nodes.append(node)

    def executeCommandsFromString(self, commands):
        self.commands.append(commands)
        self.wipes.executeCommandsFromString(commands)

    def enableControlServer(self, port):
        self.control_port = port

    def node(self, name):
        return self.wipes.node(name)

    def getEdge(self, name, data_type=None):
        return self.wipes.getEdge(name)

    def registerControlCommand(self, name, handler, _payload, _quiet=False):
        self.commands_registered = getattr(self, "commands_registered", {})
        self.commands_registered[name] = handler

    def setReady(self):
        self.ready = True

    def shutdown(self):
        self.shut_down = True

    def group(self, name):
        return self.wipes.group(name) or FakeGroup()


class FakeMixer:
    instances = []
    canvas_compositor = MixerGraphBuilder.canvas_compositor
    _n = MixerGraphBuilder._n

    def __init__(self, avp, **parameters):
        self.avp = avp
        self.name = parameters.get("name", "mixer")
        self.parameters = parameters
        from pyplumber.mixer.backend import mixer_backend
        self.backend = mixer_backend(parameters.get("backend"))
        self.timeline = "mixer_timeline"
        self.routed_sources = []
        self.sources = []
        self.scenes = {}
        self.initial_scene = None
        self.aux_routes = []
        self.fps_num, self.fps_den = parameters.get("fps", (30, 1))
        self.latency_ms = parameters.get("latency_ms", 0)
        self.hwaccel = parameters.get("hwaccel")
        (self.canvas_w, self.canvas_h), self.working_format = parameters["canvas"], parameters["working_format"]
        self.color = Color.parse(parameters["color"])
        self.keyframe_node = parameters.get("keyframe_node")
        self.audio_router_node = parameters.get("audio_router_node")
        self.instances.append(self)

    def add_aux_destination(self, source, edge):
        self.aux_routes.append((source, edge))

    def add_source(self, name, **parameters):
        self.sources.append((name, parameters))

    def add_routed_source(self, name, **parameters):
        self.routed_sources.append((name, parameters))

    def add_scene(self, name, sources, *, routes=None):
        self.scenes[name] = {"sources": sources, "routes": routes}

    def add_flatten_slot(self, names, inputs, fed):
        self.flatten_slots = getattr(self, "flatten_slots", [])
        self.flatten_slots.append({"names": names, "inputs": inputs, "fed": set(fed), "scene": None})
        return len(self.flatten_slots) - 1

    def set_flatten_scene(self, k, name, layers, **parameters):
        self.flatten_slots[k]["scene"] = (name, layers, parameters)

    def flattened_on_demand(self, source):
        return True

    def set_initial_scene(self, name, slot):
        self.initial_scene = (name, slot)

    def build(self):
        return "mixer_final_out"

    def initialize_routes(self):
        pass

    def begin_transition_preheat(self):
        pass

    def finish_transition_preheat(self):
        pass

    def start_output(self):
        pass

    def warmup_wipe(self, wipe_file, timeout_ms=30000):
        self.warmed_wipe = (wipe_file, timeout_ms)

    def start_groups(self):
        pass


class FakeRtcpFeedbackListener:
    def __init__(self, **parameters):
        self.parameters = parameters
        self.started = False

    def start(self):
        self.started = True

    def stop(self):
        self.started = False


def fake_api():
    types = {
        "AssumeVideoFormat": "assume_video_format", "Bsf": "bsf", "ClipCache": "clip_cache", "CudaToV210": "cuda_to_v210",
        "AudioMixer": "audio_mixer",
        "CudaTransform": "cuda_transform", "DecAudio": "dec_audio", "DecVideo": "dec_video", "Demux": "demux",
        "DrmPrimeToCuda": "drm_prime_to_cuda", "EncAudio": "enc_audio", "EncVideo": "enc_video",
        "FilterAudio": "filter_audio", "FilterVideo": "filter_video",
        "ResampleAudioForwardChannels": "resample_audio_forward_channels",
        "ForceFPS": "force_fps", "ForceKeyFrame": "force_key_frame", "Input": "input", "InputRec": "input_rec",
        "IpcDmabufSink": "ipc_dmabuf_sink", "IpcDmabufSource": "ipc_dmabuf_source", "MixerCompositor": "mixer_compositor", "MixerKeyer": "mixer_keyer", "MixerDelivery": "mixer_delivery",
        "Mux": "mux", "MuxNb": "mux_nb", "OutputNb": "output_nb", "OneToMany": "one_to_many", "Output": "output",
        "Pause": "pause", "PreheatVideoRouter": "preheat_video_router",
        "RawVideoFileCuda": "raw_video_file_cuda", "Realtime": "realtime", "RepeatLastFrame": "repeat_last_frame",
        "ResampleAudio": "resample_audio",
        "SmoothTimestamps": "smooth_timestamps", "Split": "split", "PackedToCuda": "packed_to_cuda",
    }
    from pyplumber.node import BroadcastMpegtsOutput
    return SimpleNamespace(AVPlumber=FakeAvp, MixerGraphBuilder=FakeMixer, BroadcastMpegtsOutput=BroadcastMpegtsOutput,
                           RtcpFeedbackListener=FakeRtcpFeedbackListener,
                           **{name: node_type(kind) for name, kind in types.items()})


def test_the_application_offers_every_node_class_its_graph_is_built_from():
    # The graph tests build with fake_api(); a class named only there fails the real start.
    try:
        from pyplumber.mixer.application import load_avp_api
        real = load_avp_api()
    except ImportError:
        pytest.skip("the native module is not built")
    late = {"ClipCache"}   # imported where it is used
    assert set(vars(fake_api())) - late <= set(vars(real))


def test_graph_is_video_only_and_always_preheated():
    FakeMixer.instances.clear()
    application = build_application(
        GraphOptions(
            inputs=tuple(f"input-{index}.mp4" for index in range(17)),
            output="program.mp4",
        ),
        api=fake_api(),
    )
    mixer = FakeMixer.instances[-1]
    node_types = [node.parameters["type"] for node in application.avp.nodes]

    assert "preheat_video_router" not in node_types
    assert len(mixer.sources) == 17
    assert not mixer.routed_sources
    assert mixer.parameters["defer_initial_routes"] is True
    assert mixer.parameters["enable_wipe"] is True
    assert not any(
        forbidden in node_type_name
        for node_type_name in node_types
        for forbidden in ("audio", "vad", "infer", "face", "speaker")
    )
    assert mixer.initial_scene == ("fullscreen_0", "A")
    normalizers = [
        node.parameters
        for node in application.avp.nodes
        if node.parameters["type"] == "filter_video"
        and node.parameters["name"].startswith("normalize_")
    ]
    assert normalizers == []

    serialized_graph = repr([node.parameters for node in application.avp.nodes]).lower()
    assert "hwdownload" not in serialized_graph
    assert "hwupload" not in serialized_graph


def test_graph_has_stable_fullscreen_and_paged_scenes():
    FakeMixer.instances.clear()
    build_application(
        GraphOptions(inputs=("one", "two", "three"), output="program.flv"),
        api=fake_api(),
    )
    scenes = FakeMixer.instances[-1].scenes

    assert {f"fullscreen_{index}" for index in range(3)} <= scenes.keys()
    assert "grid_2_page_0" in scenes
    assert "grid_2_page_1" in scenes
    assert set(scenes["grid_2_page_1"]["sources"]) == {"source_2"}
    assert scenes["grid_2_page_1"]["routes"] == {}


def test_output_format_inference_is_explicit_when_ambiguous():
    assert infer_output_format("rtmp://example.invalid/live") == "flv"
    assert infer_output_format("srt://example.invalid:9000") == "mpegts"
    assert infer_output_format("program.mp4") == "mp4"
    assert infer_output_format("anything", "nut") == "nut"


def test_cli_accepts_ordered_repeatable_input_paths():
    options = parse_args([
        "--input",
        "/media/first clip.mp4",
        "--input",
        "/media/second.mp4",
        "--output",
        "program.mp4",
        "--fps",
        "60",
        "--loop-inputs",
    ])

    assert options.inputs == ("/media/first clip.mp4", "/media/second.mp4")
    assert options.fps == 60
    assert options.loop_inputs is True


def test_input_keeps_native_rate_and_outputs_use_configured_fps():
    FakeMixer.instances.clear()
    application = build_application(
        GraphOptions(
            inputs=("input.mp4",),
            output="program.ts",
            janus_output=True,
            fps=60,
        ),
        api=fake_api(),
    )
    nodes = {node.parameters["name"]: node.parameters for node in application.avp.nodes}

    assert "fps_0" not in nodes
    assert nodes["realtime_0"]["time_base"] == "1/120000" and "tick_period" not in nodes["realtime_0"]
    assert nodes["realtime_0"]["negative_time_tolerance"] == .25
    assert nodes["realtime_0"]["discontinuity_threshold"] == 1.0
    assert "center_phase" not in nodes["program_fps"]
    assert "normalize_0" not in nodes
    assert nodes["program_fps"]["fps"] == "60/1"
    assert nodes["program_encoder"]["options"]["g"] == 120
    assert nodes["janus_fps"]["fps"] == "60/1"
    # Janus GOP spans the default 3 s keyframe period (JanusVideoConfig.keyframe_interval_sec).
    assert nodes["janus_encoder"]["options"]["g"] == 180
    assert "level" not in nodes["janus_encoder"]["options"]
    assert FakeMixer.instances[-1].parameters["fps"] == (60, 1)
    # One source for a camera's realtime nodes: a timestamp jump under host sync moves them together.
    assert nodes["realtime_0"]["sync_source"] == "input_0"
    # Without host sync the outputs keep the compositor's own timestamps and keyframes.
    assert "show_time" not in nodes["program_mux"] and "show_keyframes" not in nodes["program_encoder"]


def test_broadcast_ts_network_rendition_uses_encoder_bitrate():
    for protocol in ("udp", "srt"):
        target = f"{protocol}://127.0.0.1:9010"
        app = build_application(GraphOptions(inputs=("input.mp4",), output=target, bitrate="12M"), api=fake_api())
        out = next(n.parameters for n in app.avp.nodes if n.parameters["name"] == "program_output")
        assert out["options"]["pcr_period"] == 20
        assert out["options"]["muxrate"] == 21_000_000
        if protocol == "udp":
            assert "bitrate=21000000" in out["url"] and not app.srt_destinations
        else:
            assert app.srt_destinations == (("program_output", target, 21_000_000),)


def test_srt_start_failure_closes_pacer(monkeypatch):
    from contextlib import contextmanager
    from pyplumber.mixer import application

    app = build_application(GraphOptions(inputs=("input.mp4",), output="srt://127.0.0.1:9010"), api=fake_api())
    lifecycle = []

    @contextmanager
    def sender(destination):
        lifecycle.append(destination)
        try:
            yield "udp://127.0.0.1:9123"
        finally:
            lifecycle.append("closed")

    def fail():
        raise RuntimeError("startup failed")

    monkeypatch.setattr(application, "srt_sender", sender)
    monkeypatch.setattr(app, "_start", fail)
    with pytest.raises(RuntimeError, match="startup failed"):
        app.start()
    assert lifecycle == ["srt://127.0.0.1:9010", "closed"]
    assert any('node.param.set program_output url "udp://127.0.0.1:9123?' in cmd
               and "bitrate=14000000" in cmd for cmd in app.avp.commands)


def test_host_sync_stamps_record_outputs_on_show_time(monkeypatch):
    """AVP_CLOCK_ORIGIN=tai: record outputs carry the show timeline and its keyframe grid, so two
    hosts write the same timestamps and keyframes for the same frame. Janus RTP is left alone."""
    monkeypatch.setenv("AVP_CLOCK_ORIGIN", "tai")
    application = build_application(
        GraphOptions(inputs=("input.mp4",), output="program.ts", janus_output=True, fps="30000/1001"),
        api=fake_api(),
    )
    nodes = {node.parameters["name"]: node.parameters for node in application.avp.nodes}
    assert nodes["program_mux"]["show_time"] is True
    assert nodes["program_encoder"]["show_keyframes"] == {"every": 60, "rate": "30000/1001"}
    assert nodes["program_encoder"]["options"]["forced-idr"] == 1 and nodes["program_encoder"]["options"]["g"] == 60
    assert "show_keyframes" not in nodes["janus_encoder"]
    # An MP4 would start months into its timeline: only MPEG-TS outputs take show time.
    mp4 = build_application(GraphOptions(inputs=("input.mp4",), output="program.mp4", fps=30), api=fake_api())
    assert "show_time" not in {n.parameters["name"]: n.parameters for n in mp4.avp.nodes}["program_mux"]


def test_host_sync_inputs_keep_the_source_timestamps(monkeypatch):
    """Two hosts join a live stream at different moments; started at zero, the same picture would
    carry different timestamps on each and land in different show ticks. A live feed is read by
    `input`, which always keeps them; a played-back file keeps them under host sync only."""
    def input_0(url):
        app = build_application(GraphOptions(inputs=(url,), output="program.ts", fps="30000/1001"), api=fake_api())
        return {n.parameters["name"]: n.parameters for n in app.avp.nodes}["input_0"]
    live, played = input_0("udp://127.0.0.1:6400"), input_0("clip.mp4")
    assert live["type"] == "input" and "keep_source_ts" not in live
    assert played["type"] == "input_rec" and "keep_source_ts" not in played
    monkeypatch.setenv("AVP_CLOCK_ORIGIN", "tai")
    live, played = input_0("udp://127.0.0.1:6400"), input_0("clip.mp4")
    assert live["type"] == "input" and "keep_source_ts" not in live
    assert played["keep_source_ts"] is True


def test_janus_only_output_builds_video_rtp_and_feedback():
    application = build_application(
        GraphOptions(inputs=("input.mp4",), janus_output=True),
        api=fake_api(),
    )
    nodes = {node.parameters["name"]: node.parameters for node in application.avp.nodes}

    assert nodes["janus_encoder"]["codec"] == "h264_nvenc"
    assert nodes["janus_rtp_output"]["format"] == "rtp"
    assert nodes["janus_rtp_output"]["options"]["payload_type"] == 96
    assert application.rtcp_feedback_listener is not None


def test_record_and_janus_outputs_split_program_video():
    application = build_application(
        GraphOptions(
            inputs=("input.mp4",),
            output="program.mp4",
            janus_output=True,
        ),
        api=fake_api(),
    )
    nodes = {node.parameters["name"]: node.parameters for node in application.avp.nodes}

    # Both flags become renditions of the one program, like a config document's.
    assert nodes["split_renditions"]["dst"] == ["program_rendition_program", "program_rendition_janus"]
    # Neither output is waited for: a stopped one drops on its own edge.
    assert nodes["split_renditions"]["drop"] is True
    assert nodes["program_encoder"]["codec"] == "h264_nvenc" and nodes["program_encoder"]["options"]["b"] == "8000k"


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_interrupted_or_failed_build_shuts_the_engine_down(error):
    engines = []
    class Engine(FakeAvp):
        def __init__(self):
            super().__init__()
            engines.append(self)
        def addNode(self, node):
            raise error("mid-build")
    api = fake_api()
    api.AVPlumber = Engine
    with pytest.raises(error):
        build_application(GraphOptions(inputs=("input.mp4",), output="program.mp4"), api=api)
    assert [engine.shut_down for engine in engines] == [True]
    application = build_application(GraphOptions(inputs=("input.mp4",), output="program.mp4"), api=fake_api())
    assert not application.avp.shut_down


def test_output_target_is_required():
    with pytest.raises(ValueError, match="--output or --janus-output"):
        build_application(GraphOptions(inputs=("input.mp4",)), api=fake_api())


def test_cpu_encoder_is_rejected():
    with pytest.raises(ValueError, match="NVENC"):
        build_application(
            GraphOptions(inputs=("input.mp4",), output="program.mp4", codec="libx264"),
            api=fake_api(),
        )


def test_large_catalogue_keeps_paging_without_geometry_filters():
    app = build_application(GraphOptions(inputs=tuple(f"source-{i}" for i in range(65)),
                                          output="program.ts"), api=fake_api())
    mixer = FakeMixer.instances[-1]
    assert not mixer.sources
    assert len(mixer.routed_sources) == 16
    assert app.routed_inputs
    nodes = {n.parameters["name"]: n.parameters for n in app.avp.nodes}
    assert len([name for name in nodes if name.startswith("normalize_")]) == 65
    # One cuda_transform per input fits the source into the canonical size with black bars; it
    # declares that size, which the router compares across its inputs.
    assert nodes["normalize_3"] == {
        "type": "cuda_transform", "name": "normalize_3", "src": "input_3_realtime", "dst": ["input_3_normalized"],
        "hwaccel": "mixer_gpu", "group": "input_3", "auto_restart": "group",
        "outputs": [{"dst": "input_3_normalized", "width": 1920, "height": 1080, "sw_format": "nv12",
                     "layers": [{"dst_x": 0, "dst_y": 0, "dst_w": 1920, "dst_h": 1080, "fit": "contain"}]}]}
    assert nodes["layout_preheat_router"]["src"] == [f"input_{i}_normalized" for i in range(65)]
    assert not _geometry_filters(nodes)
    assert mixer.scenes["fullscreen_64"]["routes"] == {"source_0": 64}
    assert mixer.scenes["grid_16_page_4"]["routes"] == {"source_0": 64}


@pytest.mark.parametrize("working_format,storage", [("nv12", "nv12"), ("nv16", "nv12"), ("p010le", "p010le"), ("p210le", "p010le")])
def test_a_large_catalogue_is_normalized_in_the_decoders_storage_at_the_working_depth(working_format, storage):
    # 4:2:0 as NVDEC decodes it: a source already at the canonical size is passed on undrawn, and
    # the routed slots' color graphs make 4:2:2 only for the slots that are on screen.
    app = build_application(GraphOptions(inputs=tuple(f"source-{i}" for i in range(33)), output="program.ts",
                                          working_format=working_format, codec="hevc_nvenc"), api=fake_api())
    outputs = [n.parameters["outputs"] for n in app.avp.nodes if n.parameters["name"].startswith("normalize_")]
    assert len(outputs) == 33 and all(len(o) == 1 and o[0]["sw_format"] == storage for o in outputs)


def test_dmabuf_input_builds_browser_chain_next_to_files(tmp_path):
    FakeMixer.instances.clear()
    (tmp_path / "page_00.sock").touch()
    application = build_application(
        GraphOptions(inputs=("camera.mp4", "dmabuf://page_00"), output="program.mp4",
                     dmabuf_socket_dir=str(tmp_path), dmabuf_size=(480, 270), fps=60),
        api=fake_api(),
    )
    nodes = {node.parameters.get("name"): node.parameters for node in application.avp.nodes}

    assert not any("drm" in c for c in application.avp.commands)   # DRM frames are imported by CUDA directly
    receive = nodes["input_1_receive"]
    assert receive["type"] == "ipc_dmabuf_source" and "hwaccel" not in receive
    assert receive["socket"] == str(tmp_path / "page_00.sock")
    assert receive["fps"] == "60/1" and receive["group"] == "input_1"
    assert nodes["input_1_to_cuda"]["type"] == "drm_prime_to_cuda"
    smooth = nodes["input_1_smooth"]
    assert (smooth["type"], smooth["src"], smooth["dst"]) == ("smooth_timestamps", "input_1_cuda_raw", "input_1_cuda")
    assert smooth["fps"] == "60/1" and smooth["discontinuity_threshold"] == 0.1
    # Frames carry their own geometry and smooth_timestamps stamps in 1/fps: no format or time-base nodes.
    assert nodes["input_1_to_cuda"]["src"] == "input_1_drm" and "input_1_timestamp" not in nodes
    hold = nodes["input_1_hold"]
    assert (hold["type"], hold["src"], hold["dst"], hold["fps"]) == ("repeat_last_frame", "input_1_cuda", "input_1_held", "60/1")
    assert "decode_1" not in nodes and "decode_0" in nodes
    assert nodes["decode_0"]["options"] == {"threads": 1}   # NVDEC decodes; a frame thread only reserves a surface
    sources = dict(FakeMixer.instances[-1].sources)
    assert sources["source_1"]["pre_otm_edge"] == "input_1_held"
    assert sources["source_0"]["pre_otm_edge"] == "input_0_realtime"


def test_file_inputs_do_not_touch_drm_or_sockets(tmp_path):
    FakeMixer.instances.clear()
    application = build_application(
        GraphOptions(inputs=("a.mp4",), output="p.mp4", dmabuf_socket_dir=str(tmp_path / "missing")),
        api=fake_api(),
    )
    assert not any("drm" in c for c in application.avp.commands)


def test_cli_parses_dmabuf_options():
    options = parse_args(["--input", "dmabuf://page_03", "--janus-output", "--dmabuf-size", "480x270",
                          "--dmabuf-open", "http://pages/smoke.html"])
    assert options.dmabuf_inputs == ["page_03"]
    assert options.dmabuf_size == (480, 270)
    assert options.dmabuf_open == "http://pages/smoke.html"
    with pytest.raises(ValueError):
        parse_args(["--input", "dmabuf://x", "--janus-output", "--dmabuf-size", "wide"])
    with pytest.raises(ValueError):
        GraphOptions(inputs=("dmabuf://", ), output="p.mp4").validate()


def test_a_browser_in_a_large_catalogue_is_normalized_like_a_file(tmp_path):
    (tmp_path / "page_00.sock").touch()
    inputs = tuple(f"{i}.mp4" for i in range(DIRECT_INPUT_LIMIT)) + ("dmabuf://page_00",)
    app = build_application(GraphOptions(inputs=inputs, output="p.mp4", dmabuf_socket_dir=str(tmp_path)),
                            api=fake_api())
    nodes = {n.parameters["name"]: n.parameters for n in app.avp.nodes}
    browser = nodes[f"normalize_{DIRECT_INPUT_LIMIT}"]
    # The transform reads the imported DMA-BUF frame and writes the canvas's YUV storage.
    assert (browser["type"], browser["src"]) == ("cuda_transform", f"input_{DIRECT_INPUT_LIMIT}_held")
    assert browser["outputs"] == [{**nodes["normalize_0"]["outputs"][0],
                                   "dst": f"input_{DIRECT_INPUT_LIMIT}_normalized"}]
    assert app.routed_inputs and app.browser_windows == ("page_00",)


def test_a_browser_in_a_large_catalogue_cannot_share_a_declared_hdr_input_color():
    # A routed slot shows any input, with the one --input-color; the direct path below the limit
    # declares each browser SDR on its own.
    inputs = tuple(f"{i}.mp4" for i in range(DIRECT_INPUT_LIMIT)) + ("dmabuf://page_00",)
    for color in ("", "sdr"):
        GraphOptions(inputs=inputs, output="p.mp4", input_color=color).validate()
    GraphOptions(inputs=inputs[1:], output="p.mp4", input_color="hlg").validate()
    for color in ("hlg", "pq"):
        with pytest.raises(ValueError, match="a browser page is SDR"):
            GraphOptions(inputs=inputs, output="p.mp4", input_color=color).validate()


def test_browser_holds_all_but_one_frame_and_keeps_its_imports():
    from pyplumber.mixer import dmabuf_inputs

    nodes, _ = dmabuf_inputs.dmabuf_cuda_input_nodes(
        fake_api(), prefix="input_0", socket="/tmp/page_00.sock", fps=30, drm_hwaccel=None,
        cuda_hwaccel="gpu", source_group="g", processing_group="g", browser_frame_queue=9)
    receive = next(n.parameters for n in nodes if n.parameters["name"] == "input_0_receive")
    importer = next(n.parameters for n in nodes if n.parameters["name"] == "input_0_to_cuda")
    assert receive["hold_frames"] == 8 and "return_queue" not in receive
    assert importer["max_imports"] == 13
    assert importer["import_ttl_ms"] == dmabuf_inputs.IMPORT_IDLE_MS > 0


def test_browser_chain_stays_on_its_whole_paint_rate_on_an_ntsc_canvas():
    """30 paints numbered on a 29.97 grid drifted and resynced every ~20 s; on their own 30 grid
    the compositor slots them by timestamp and drops one every 33 s, the same tick on every host."""
    from fractions import Fraction
    from pyplumber.mixer import dmabuf_inputs

    nodes, _ = dmabuf_inputs.dmabuf_cuda_input_nodes(
        fake_api(), prefix="input_0", socket="/tmp/page_00.sock", fps=Fraction(30000, 1001), drm_hwaccel=None,
        cuda_hwaccel="gpu", source_group="g", processing_group="g", hold=True)
    rates = {n.parameters["name"]: n.parameters.get("fps") for n in nodes}
    assert rates["input_0_receive"] == rates["input_0_smooth"] == rates["input_0_hold"] == "30/1"


def test_dmabuf_windows_are_closed_before_reopening(monkeypatch):
    from pyplumber.mixer import dmabuf_inputs

    calls = []

    def fake_rest(base_url, method, path, body=None):
        calls.append((method, path, body))
        if path == "/status":
            return {"windows": [{"id": "page_00"}]}
        return body

    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_rest)
    dmabuf_inputs.open_browser_windows("http://b", ["page_00", "page_01"], "http://p", 480, 270, 60)

    assert [c[:2] for c in calls] == [("GET", "/status"), ("POST", "/workers/plan"), ("POST", "/window/close"),
                                      ("POST", "/window/open"), ("POST", "/window/open")]
    assert calls[1][2] == {"windows": 2}   # the show's page count, before any page opens
    assert calls[2][2] == {"id": "page_00"}
    assert calls[4][2] == {"id": "page_01", "url": "http://p", "width": 480, "height": 270, "fps": 60,
                           "audio": False, "ringSize": 9, "holdLastFrame": True}


def test_unchanged_browser_windows_survive_reconfiguration(monkeypatch):
    from pyplumber.mixer import dmabuf_inputs

    unchanged = dict(id="page_00", url="http://p", width=480, height=270, fps=60, audio=False, ringSize=9,
                     holdLastFrame=True)
    calls = []

    def fake_rest(base_url, method, path, body=None):
        calls.append((method, path, body))
        if path == "/status":
            return {"windows": [unchanged, {**unchanged, "id": "page_01", "fps": 30}]}
        return body

    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_rest)
    dmabuf_inputs.open_browser_windows("http://b", ["page_00", "page_01", "page_02"], "http://p", 480, 270, 60)
    assert calls == [
        ("GET", "/status", None),
        ("POST", "/workers/plan", {"windows": 3}),
        ("POST", "/window/close", {"id": "page_01"}),
        ("POST", "/window/open", {**unchanged, "id": "page_01"}),
        ("POST", "/window/open", {**unchanged, "id": "page_02"}),
    ]


def test_changed_browser_windows_open_concurrently_one_per_worker(monkeypatch):
    import threading
    import time
    from pyplumber.mixer import dmabuf_inputs

    lock, in_flight, peak, order = threading.Lock(), [0], [0], []

    def fake_rest(base_url, method, path, body=None):
        if path == "/status":
            return {"windows": [{"id": "page_00"}], "workers": [{"index": 0}, {"index": 1}]}
        if path == "/workers/plan":
            return {"ok": True}
        with lock:
            order.append((path, body["id"]))
            in_flight[0] += 1
            peak[0] = max(peak[0], in_flight[0])
        time.sleep(0.02)
        with lock:
            in_flight[0] -= 1
        return body

    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_rest)
    dmabuf_inputs.open_browser_windows("http://b", [f"page_{i:02d}" for i in range(4)], "http://p", 480, 270, 60)
    assert peak[0] == 2
    assert sorted(order) == sorted([("/window/close", "page_00")] + [("/window/open", f"page_{i:02d}") for i in range(4)])
    assert order.index(("/window/close", "page_00")) < order.index(("/window/open", "page_00"))


def test_quarantined_browser_is_not_reused_or_recreated(monkeypatch):
    from pyplumber.mixer import dmabuf_inputs

    calls = []
    def fake_rest(base_url, method, path, body=None):
        calls.append(path)
        return {"windows": [{"id": "page_00", "stats": {"quarantinedFrameCount": 1}}]}

    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_rest)
    with pytest.raises(RuntimeError, match="quarantined DMA-BUF"):
        dmabuf_inputs.open_browser_windows("http://b", ["page_00"], "http://p", 480, 270, 60)
    assert calls == ["/status"]


def test_browser_ring_change_reopens_window_and_requires_support(monkeypatch):
    from pyplumber.mixer import dmabuf_inputs
    window = dict(id="page_00", url="http://p", width=480, height=270, fps=25, audio=False, ringSize=11,
                  holdLastFrame=True)
    calls = []
    def request(base, method, path, body=None):
        calls.append((path, body))
        return {"windows": [window]} if path == "/status" else body
    monkeypatch.setattr(dmabuf_inputs, "rest_request", request)
    dmabuf_inputs.open_browser_windows("http://b", ["page_00"], "http://p", 480, 270, 25, 6)
    assert calls[-2] == ("/window/close", {"id": "page_00"})
    assert calls[-1] == ("/window/open", {**window, "ringSize": 6})
    monkeypatch.setattr(dmabuf_inputs, "rest_request", lambda *_: {"windows": []})
    with pytest.raises(RuntimeError, match="did not apply ringSize"):
        dmabuf_inputs.open_browser_windows("http://b", ["page_00"], "http://p", 480, 270, 25, 6)
    # A service that predates holdLastFrame fails once instead of being recreated every start.
    monkeypatch.setattr(dmabuf_inputs, "rest_request", lambda base, method, path, body=None: (
        {"windows": []} if path == "/status" else {k: v for k, v in body.items() if k != "holdLastFrame"}))
    with pytest.raises(RuntimeError, match="did not apply holdLastFrame; update dma-browser"):
        dmabuf_inputs.open_browser_windows("http://b", ["page_00"], "http://p", 480, 270, 25, 6)


def test_browser_failure_precedes_native_initialization(monkeypatch):
    import pyplumber.mixer.cli as mixer

    def fail(*args):
        raise RuntimeError("browser unavailable")

    monkeypatch.setattr(mixer, "open_browser_windows", fail)
    monkeypatch.setattr(mixer, "_init_avp", lambda *args: pytest.fail("native threads started before browser preparation"))
    with pytest.raises(RuntimeError, match="browser unavailable"):
        build_application(GraphOptions(inputs=("dmabuf://page_00",), output="p.mp4", dmabuf_open="http://p"), api=fake_api())
    from pyplumber.mixer import application
    monkeypatch.setattr(application, "open_windows", fail)
    monkeypatch.setattr(application, "_init_avp", lambda *args: pytest.fail("native threads started before browser preparation"))
    cfg = SimpleNamespace(fps=60, latency_ms=None, input_poll_ms=None, source_fan_out="thread",
                          decoded_frames_ahead=None, raw_pool_frames=None, browser_frame_queue=11, max_compositor_layers=256, sources=[SimpleNamespace(
        kind="browser", id="page_00", location="http://p", width=480, height=270, fps=60, hold_last_frame=True,
        has_audio=False)])
    with pytest.raises(RuntimeError, match="browser unavailable"):
        application._build_from_config(GraphOptions(output="p.mp4"), cfg, fake_api(), ExitStack())


def test_startup_failure_shuts_down_application(monkeypatch):
    import pyplumber.mixer.cli as mixer

    stopped = []
    app = SimpleNamespace(stop=lambda: stopped.append(True))
    monkeypatch.setattr(mixer, "build_application", lambda options: app)
    def fail(*args):
        raise RuntimeError("preheat failed")
    app.start = fail
    with pytest.raises(RuntimeError, match="preheat failed"):
        mixer.main(["--input", "a.mp4", "--output", "out.mp4"])
    assert stopped == [True]


def test_browser_http_error_includes_worker_reason(monkeypatch):
    import io
    import urllib.error
    from pyplumber.mixer import dmabuf_inputs

    def unavailable(*args, **kwargs):
        raise urllib.error.HTTPError("http://b/window/open", 503, "Service Unavailable", {},
                                     io.BytesIO(b'{"error":"Electron worker 0 is not ready"}'))
    monkeypatch.setattr(dmabuf_inputs.urllib.request, "urlopen", unavailable)
    with pytest.raises(RuntimeError, match="HTTP 503.*Electron worker 0 is not ready"):
        dmabuf_inputs.rest_request("http://b", "POST", "/window/open", {"id": "page_00"})


def test_wipe_file_preloads_into_the_clip_cache_at_start(monkeypatch):
    FakeMixer.instances.clear()
    application = build_application(
        GraphOptions(inputs=("a.mp4",), output="p.mp4", wipe_file="/media/wipe.mov", wipe_cache_mb=256), api=fake_api())
    monkeypatch.setattr(application, "_wait_for_edges", lambda *a, **k: ())
    monkeypatch.setattr(application, "_wait_for_node", lambda *a, **k: None)
    application.start()
    # Caching opted in: the clip is armed on the loader and decoded once into the
    # running cache, so mixer.wipe.warmup (which only compiles the filter) is not used.
    armed = "\n".join(application.avp.commands)
    assert 'node.param.set mixer_wipe_input url "/media/wipe.mov"' in armed
    assert 'node.object.set mixer_wipe_cache load "/media/wipe.mov"' in armed
    assert 'mixer_wipe_cache url' not in armed
    assert not hasattr(FakeMixer.instances[-1], "warmed_wipe")
    assert application.avp.ready


def test_a_wipe_that_does_not_cache_whole_fails_the_start(monkeypatch):
    application = build_application(
        GraphOptions(inputs=("a.mp4",), output="p.mp4", wipe_file="/media/wipe.mov", wipe_cache_mb=256), api=fake_api())
    monkeypatch.setattr(application, "_wait_for_edges", lambda *a, **k: ())
    monkeypatch.setattr(application, "_wait_for_node", lambda *a, **k: None)
    application.avp.wipes.script = [{"decoded": 120, "cached": 2}] * 2
    with pytest.raises(RuntimeError, match="/media/wipe.mov: 2 frames cached, 120 frames decoded"):
        application.start()
    assert not application.avp.ready

    FakeMixer.instances.clear()
    plain = build_application(GraphOptions(inputs=("a.mp4",), output="p.mp4"), api=fake_api())
    monkeypatch.setattr(plain, "_wait_for_edges", lambda *a, **k: ())
    monkeypatch.setattr(plain, "_wait_for_node", lambda *a, **k: None)
    plain.start()
    assert not any("node.param.set" in c for c in plain.avp.commands)


CONFIG = {
    "canvas": {"width": 1920, "height": 1080, "fps": 60},
    "sources": [
        {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080},
        {"id": "page", "kind": "browser", "color": "sdr", "url": "https://example.org/", "width": 1920, "height": 1080},
    ],
    "wipes": [{"id": "swoosh", "path": "/media/swoosh.mov"}],
    "control": {"direct": False, "fade_seconds": 0.8},
    "scenes": [
        {"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}, "fit": "cover"}]},
        {"id": "pip", "items": [
            {"source": "page", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}},
            {"source": "cam", "dst": {"x": 1440, "y": 60, "w": 420, "h": 236}},
            {"source": "cam", "dst": {"x": 60, "y": 60, "w": 420, "h": 236},
             "crop": {"x": 480, "y": 270, "w": 960, "h": 540}}]},
    ],
    "initial_scene": "pip",
}


def fake_browser_rest(base, method, path, body=None):
    return body if path == "/window/open" else {"windows": []}


@pytest.mark.parametrize("budget", [None, 7])
def test_array_decode_is_explicit_per_source_and_preserves_linear_defaults(tmp_path, budget):
    camera = CONFIG["sources"][0]
    array = {**camera, "decode_storage": "cuarray"}
    if budget is not None:
        array["extra_hw_frames"] = budget
    linear = {**camera, "id": "linear", "path": "/media/linear.mp4"}
    path = tmp_path / "show.json"
    path.write_text(json.dumps({**CONFIG, "sources": [array, linear], "wipes": [],
                                "scenes": CONFIG["scenes"][:1], "initial_scene": "full"}))
    app = build_application(GraphOptions(config=str(path), output="p.mp4"), api=fake_api())
    nodes = {node.parameters.get("name"): node.parameters for node in app.avp.nodes}
    assert nodes["decode_0"]["pixel_format"] == "cuarray"
    assert nodes["decode_0"]["auto_restart"] == "off"
    assert nodes["decode_0"]["options"] == {
        "threads": 1, "hwaccel_flags": "unsafe_output+extra_hw_frames_only+private_stream",
        "extra_hw_frames": 3 if budget is None else budget}
    assert nodes["decode_1"]["pixel_format"] == "?cuda"
    assert nodes["decode_1"]["options"] == {"threads": 1}
    assert nodes["decode_1"]["auto_restart"] == "group"
    assert "codec" not in nodes["decode_0"] and "codec" not in nodes["decode_1"]
    assert ("*", 3) in app.avp.edges.plans


def test_decoder_pool_budget_reaches_cuarray_decoders_only(tmp_path):
    camera = CONFIG["sources"][0]
    path = tmp_path / "show.json"
    path.write_text(json.dumps({**CONFIG, "canvas": {**CONFIG["canvas"], "decoder_pool_budget_mib": 9216},
                                "sources": [{**camera, "decode_storage": "cuarray"},
                                            {**camera, "id": "linear", "path": "/media/linear.mp4"}],
                                "wipes": [], "scenes": CONFIG["scenes"][:1], "initial_scene": "full"}))
    app = build_application(GraphOptions(config=str(path), output="p.mp4"), api=fake_api())
    nodes = {node.parameters.get("name"): node.parameters for node in app.avp.nodes}
    assert nodes["decode_0"]["pool_budget_mib"] == 9216
    assert "pool_budget_mib" not in nodes["decode_1"]


@pytest.mark.parametrize("value", [0, -1, 1.5, "8G"])
def test_invalid_decoder_pool_budget_is_rejected(value):
    with pytest.raises(mixer_config.ConfigError, match="decoder_pool_budget_mib"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "decoder_pool_budget_mib": value}})


@pytest.mark.parametrize("field,value", [("decode_storage", "invalid"), ("extra_hw_frames", True),
                                        ("extra_hw_frames", -1), ("extra_hw_frames", 28), ("extra_hw_frames", 33)])
def test_invalid_decode_storage_or_budget_is_rejected(field, value):
    with pytest.raises(mixer_config.ConfigError, match=field):
        mixer_config.parse({**CONFIG, "sources": [{**CONFIG["sources"][0], field: value},
                                                  CONFIG["sources"][1]]})


def test_extra_hw_frames_is_bounded_by_what_a_cuarray_pool_can_hold():
    # 27 is the most that ever opens: a stream claiming no surface of its own still needs FFmpeg's
    # five working ones, and NVDEC registers 32 at most.
    assert mixer_config.MAX_EXTRA_HW_FRAMES == 27
    source = {**CONFIG["sources"][0], "decode_storage": "cuarray", "extra_hw_frames": 27}
    assert mixer_config.parse({**CONFIG, "sources": [source, CONFIG["sources"][1]]}).source("cam").extra_hw_frames == 27


@pytest.mark.parametrize("codec,stream,extra,pool", [
    # The live show's HEVC clips (NVENC -dpb_size 2: sps_max_dec_pic_buffering_minus1 2) with the L4
    # profile's 12: 21 surfaces, which the decoder logs as 18 (the log leaves out the three base
    # work surfaces); minus1 4 is 23, logged as 20.
    ("hevc", {"max_dec_pic_buffering": 3}, 12, 21),
    ("hevc", {"max_dec_pic_buffering": 5}, 12, 23),
    ("hevc", {"max_dec_pic_buffering": 16}, 12, 34),     # the largest HEVC DPB fails with 12 ...
    ("hevc", {"max_dec_pic_buffering": 16}, 10, 32),     # ... and opens with 10
    ("h264", {"refs": 2, "reorder": 4}, 12, 23),         # NVENC low delay, no VUI: the level-4.x reorder
    ("h264", {"refs": 4, "reorder": 2}, 12, 23),         # x264 B3 ref4, VUI
    ("h264", {"refs": 16, "reorder": 0}, 12, 33),        # 16 references, no reorder: fails with 12 ...
    ("h264", {"refs": 16, "reorder": 0}, 11, 32),        # ... and opens with 11
    ("h264", {"refs": 16, "reorder": 15}, 0, 36),        # 16 references at level 5.1 without VUI: never
    ("av1", {}, 12, 33),
    ("vp9", {}, 12, 25),
])
def test_nvdec_pool_model_follows_ffmpeg(codec, stream, extra, pool):
    surfaces = mixer_config.nvdec_pool_surfaces(mixer_config.nvdec_codec_surfaces(codec, **stream), extra)
    assert surfaces == pool
    assert (surfaces <= mixer_config.NVDEC_MAX_SURFACES) == (pool <= 32)


@pytest.mark.parametrize("level,reorder", [(40, 4), (41, 4), (42, 4), (50, 13), (51, 15), (52, 15), (31, 2), (99, 15)])
def test_h264_reorder_without_bitstream_restriction_follows_the_level_at_1080p(level, reorder):
    assert mixer_config.h264_level_reorder(level, 1920, 1080) == reorder


def _video_only_show(tmp_path, *sources, **canvas):
    path = tmp_path / "show.json"
    path.write_text(json.dumps({**CONFIG, "canvas": {**CONFIG["canvas"], **canvas}, "sources": list(sources),
                                "wipes": [], "scenes": CONFIG["scenes"][:1], "initial_scene": "full"}))
    return build_application(GraphOptions(config=str(path), output="p.mp4"), api=fake_api())


@pytest.mark.parametrize("limit", [None, 4])
def test_decoder_parking_reaches_cuarray_decoders_only(tmp_path, limit):
    camera = CONFIG["sources"][0]
    app = _video_only_show(tmp_path, {**camera, "decode_storage": "cuarray"},
                           {**camera, "id": "linear", "path": "/media/linear.mp4"},
                           **({} if limit is None else {"decoder_park_limit": limit}))
    nodes = {node.parameters.get("name"): node.parameters for node in app.avp.nodes}
    if limit is None:
        assert "park" not in nodes["decode_0"]
    else:
        assert (nodes["decode_0"]["park"], nodes["decode_0"]["park_limit"]) == (True, limit)
    assert "park" not in nodes["decode_1"]   # a linear decoder has no pool to park; the node refuses `park`
    with pytest.raises(mixer_config.ConfigError, match="decoder_park_limit"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "decoder_park_limit": 0}})


def test_a_deinterlaced_source_decodes_linear_and_filters_with_bwdif(tmp_path):
    camera = {**CONFIG["sources"][0], "deinterlace": True, "decoded_format": "nv12"}
    app = _video_only_show(tmp_path, camera)
    nodes = {node.parameters.get("name"): node.parameters for node in app.avp.nodes}
    assert nodes["decode_0"]["pixel_format"] == "?cuda"           # the CUDA deinterlacers read no CUarray
    assert nodes["source_filter_0"]["graph"] == mixer_config.DEINTERLACE_FILTER == \
        "bwdif_cuda=mode=send_frame:parity=auto:deint=interlaced"
    assert nodes["source_filter_0"]["src"] == "input_0_realtime"
    source = dict(FakeMixer.instances[-1].sources)["cam"]
    assert source["pre_otm_edge"] == "input_0_filtered" and source["pixel_format"] == "nv12"


@pytest.mark.parametrize("changes,message", [
    ({"deinterlace": "yes"}, "deinterlace must be a boolean"),
    ({"deinterlace": True}, "decoded_format"),
    ({"deinterlace": True, "decoded_format": "nv12", "decode_storage": "cuarray"}, "decode_storage cuda"),
    ({"deinterlace": True, "decoded_format": "nv12", "filter": "hflip_cuda", "filter_output_format": "nv12"},
     "decoded_format"),
])
def test_deinterlace_needs_a_linear_decoder_of_known_storage_and_no_other_filter(changes, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        mixer_config.parse({**CONFIG, "sources": [{**CONFIG["sources"][0], **changes}, CONFIG["sources"][1]]})
    with pytest.raises(mixer_config.ConfigError, match="deinterlace must be a boolean on a video source"):
        mixer_config.parse({**CONFIG, "sources": [CONFIG["sources"][0], {**CONFIG["sources"][1], "deinterlace": True}]})


def _raw_420_nodes(tmp_path, kind, color, *, source_options=None, process_source=None, **canvas):
    doc = {"canvas": {**CONFIG["canvas"], **canvas}, "sources": [{"id": "raw", "kind": kind,
           "path": str(tmp_path / "pattern.raw"), "width": 320, "height": 180, "color": color,
           **(source_options or {})}],
           "scenes": [{"id": "full", "items": [{"source": "raw", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}]}
    from pyplumber.mixer.application import build_application as build_mixer, MixerOptions
    app = build_mixer(mc.parse(doc), MixerOptions(output="p.mp4"), api=fake_api(),
                      process_source=process_source)
    nodes = {node.parameters["name"]: node.parameters for node in app.avp.nodes}
    chain = [name for name in nodes if name.endswith("_0") and nodes[name].get("group") == nodes["input_0"]["group"]]
    return app, nodes, chain


@pytest.mark.parametrize("kind,fmt,color", [("nv12", "nv12", "sdr"), ("p010", "p010le", "hlg")])
@pytest.mark.parametrize("upload", ["hwupload", "pinned", "direct", "resident"])
def test_raw_420_source_upload_path(tmp_path, kind, fmt, color, upload):
    app, nodes, chain = _raw_420_nodes(tmp_path, kind, color, raw_upload=upload)
    if upload in ("direct", "resident"):
        # One node reads each picture into page-locked memory and uploads it from there;
        # resident, a looped file's pictures stay in that memory.
        assert chain == ["input_0", "realtime_0"]
        assert nodes["input_0"].pop("resident", False) is (upload == "resident")
        assert nodes["input_0"] == {
            "name": "input_0", "type": "raw_video_file_cuda", "url": str(tmp_path / "pattern.raw"),
            "dst": "input_0_cuda", "hwaccel": "mixer_gpu", "group": nodes["realtime_0"]["group"],
            "pixel_format": fmt, "video_size": "320x180", "framerate": "60/1",
            "loop": True, "loop_continuous_ts": True, "frame_color": Color(color).tags}
        assert nodes["realtime_0"]["src"] == "input_0_cuda"
        assert dict(app.avp.edges.plans)["input_0_cuda"] == 1
        source = dict(FakeMixer.instances[-1].sources)["raw"]
        assert source["pre_otm_edge"] == "input_0_realtime" and source["pixel_format"] == fmt
        assert source["color_tagged"] is True
        return
    assert nodes["input_0"]["format"] == "rawvideo"
    assert nodes["input_0"]["options"] == {"pixel_format": fmt, "video_size": "320x180", "framerate": "60/1"}
    if upload == "hwupload":
        assert chain == ["input_0", "decode_0", "filter_0", "realtime_0", "upload_0"]
        assert nodes["input_0"]["routing"] == {"?v:0": "input_0_video_packets"} and "dst" not in nodes["input_0"]
        assert nodes["input_0"]["loop_continuous_ts"] is False   # setpts counts frames across loops instead
        assert nodes["decode_0"]["codec"] == "rawvideo"
        assert "hwaccel" not in nodes["decode_0"] and "options" not in nodes["decode_0"]
        assert nodes["filter_0"]["src"] == "input_0_decoded"
        assert nodes["filter_0"]["graph"] == "setpts=N*1/(60*TB)"
        assert nodes["realtime_0"]["src"] == "input_0_filtered"
        assert nodes["upload_0"]["src"] == "input_0_realtime"
        assert (nodes["upload_0"]["type"], nodes["upload_0"]["graph"]) == (
            "filter_video", "hwupload," + Color(color).setparams)
        # Neither graph does CPU slice work.
        assert nodes["filter_0"]["threads"] == nodes["upload_0"]["threads"] == 1
        assert not {"input_0_decoded", "input_0_cuda"} & dict(app.avp.edges.plans).keys()
        source = dict(FakeMixer.instances[-1].sources)["raw"]
        assert source["pre_otm_edge"] == "input_0_uploaded" and source["pixel_format"] == fmt
    else:
        # Rawvideo wraps the packets; the patched filter uploads on the shared device.
        assert chain == ["input_0", "decode_0", "upload_0", "realtime_0"]
        assert nodes["input_0"]["routing"] == {"v:0": "input_0_packed"} and "dst" not in nodes["input_0"]
        upload = nodes["upload_0"]
        assert nodes["decode_0"]["codec"] == "rawvideo"
        assert nodes["decode_0"]["pixel_format"] == fmt
        assert nodes["decode_0"]["src"] == "input_0_packed"
        assert "hwaccel" not in nodes["decode_0"]
        assert (upload["type"], upload["graph"]) == (
            "filter_video", "hwupload_cuda=pinned=1," + Color(color).setparams)
        assert (upload["src"], upload["dst"]) == ("input_0_decoded", "input_0_cuda")
        assert (upload["hwaccel"], upload["threads"]) == ("mixer_gpu", 1)
        assert nodes["realtime_0"]["src"] == "input_0_cuda"
        assert dict(app.avp.edges.plans)["input_0_cuda"] == 1
        source = dict(FakeMixer.instances[-1].sources)["raw"]
        assert source["pre_otm_edge"] == "input_0_realtime" and source["pixel_format"] == fmt
    assert source["color_tagged"] is True


@pytest.mark.parametrize("options,hook,tagged", [
    ({"filter": "setparams=color_trc=smpte2084", "filter_output_format": "nv12"}, False, False),
    ({}, True, False),
    ({"transform": {"width": 640, "height": 360, "sw_format": "nv12"}}, False, True),
])
def test_raw_color_guarantee_survives_only_known_processing(tmp_path, options, hook, tagged):
    _raw_420_nodes(tmp_path, "nv12", "sdr", source_options=options,
                   process_source=(lambda ctx: ctx.edge) if hook else None)
    source = dict(FakeMixer.instances[-1].sources)["raw"]
    assert source["color_tagged"] is tagged


def test_a_single_pass_raw_file_restarts_its_group_from_the_reading_node(tmp_path):
    _, nodes, chain = _raw_420_nodes(tmp_path, "nv12", "sdr", raw_upload="direct", source_options={"loop": False})
    assert chain == ["input_0", "realtime_0"]
    assert (nodes["input_0"]["loop"], nodes["input_0"]["loop_continuous_ts"]) == (False, False)
    assert nodes["input_0"]["auto_restart"] == "group"


def test_a_single_pass_raw_file_is_not_kept_in_memory(tmp_path):
    _, nodes, _ = _raw_420_nodes(tmp_path, "nv12", "sdr", raw_upload="resident", source_options={"loop": False})
    assert "resident" not in nodes["input_0"]


def test_raw_upload_rejects_unknown_modes():
    with pytest.raises(mixer_config.ConfigError, match="raw_upload must be one of hwupload, pinned, direct, resident"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "raw_upload": "pageable"}})
    assert mixer_config.parse(CONFIG).raw_upload == "hwupload"
    with pytest.raises(mixer_config.ConfigError, match="mxl_reader must be one of native, demuxer"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "mxl_reader": "ffmpeg"}})


def _video_source_nodes(**canvas):
    """The config-driven chain of one video file (the first CONFIG source), by node name,
    and the names of its group's nodes in creation order."""
    doc = {"canvas": {**CONFIG["canvas"], **canvas}, "sources": [CONFIG["sources"][0]],
           "scenes": [{"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}]}
    from pyplumber.mixer.application import build_application as build_mixer, MixerOptions
    app = build_mixer(mc.parse(doc), MixerOptions(output="p.mp4"), api=fake_api())
    nodes = {node.parameters["name"]: node.parameters for node in app.avp.nodes}
    chain = [name for name in nodes if name.endswith("_0") and nodes[name].get("group") == nodes["input_0"]["group"]]
    return nodes, chain


@pytest.mark.parametrize("ahead", [None, 1, 2])
def test_canvas_decoded_frames_ahead_bounds_the_queue_in_front_of_pacing(ahead):
    doc = {"canvas": {**CONFIG["canvas"], **({} if ahead is None else {"decoded_frames_ahead": ahead})},
           "sources": [CONFIG["sources"][0]],
           "scenes": [{"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}]}
    from pyplumber.mixer.application import build_application as build_mixer, MixerOptions
    app = build_mixer(mc.parse(doc), MixerOptions(output="p.mp4"), api=fake_api())
    nodes = {node.parameters["name"]: node.parameters for node in app.avp.nodes}
    assert nodes["realtime_0"]["src"] == "input_0_decoded"
    # Each frame waiting there is a decoder output surface held for nothing but slack.
    assert dict(app.avp.edges.plans).get("input_0_decoded") == ahead


@pytest.mark.parametrize("frames", [None, 10])
def test_canvas_raw_pool_frames_bounds_each_raw_source_pool(tmp_path, frames):
    canvas = {"raw_upload": "resident", **({} if frames is None else {"raw_pool_frames": frames})}
    _, nodes, _ = _raw_420_nodes(tmp_path, "nv12", "sdr", **canvas)
    assert nodes["input_0"].get("pool_frames") == frames


@pytest.mark.parametrize("bad", [0, -1, 1.5, "one", True])
def test_canvas_raw_pool_frames_rejects_what_is_not_a_count(bad):
    with pytest.raises(mixer_config.ConfigError, match="raw_pool_frames"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "raw_pool_frames": bad}})


@pytest.mark.parametrize("bad", [0, -1, 1.5, "one", True])
def test_canvas_decoded_frames_ahead_rejects_what_is_not_a_count(bad):
    with pytest.raises(mixer_config.ConfigError, match="decoded_frames_ahead"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "decoded_frames_ahead": bad}})


def test_config_sources_stamp_no_frame_metadata():
    nodes, _ = _video_source_nodes()
    assert nodes["input_0"]["frame_metadata"] == []


def test_playback_control_wires_pause_seek_and_frame_metadata_teams():
    """MixerOptions.playback_control replaces studio's install_playback_control monkeypatch."""
    doc = {"canvas": CONFIG["canvas"], "sources": [CONFIG["sources"][0]],
           "scenes": [{"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}]}
    from pyplumber.mixer.application import build_application as build_mixer, MixerOptions
    app = build_mixer(mc.parse(doc), MixerOptions(output="p.mp4", playback_control=True), api=fake_api())
    nodes = {node.parameters["name"]: node.parameters for node in app.avp.nodes}
    assert nodes["pause_0"]["team"] == "input_0_pause"
    assert nodes["pause_0"]["pass_on_seek"] is False
    assert nodes["pause_0"]["src"] == "input_0_decoded"
    assert nodes["realtime_0"]["src"] == "input_0_paused"
    assert nodes["realtime_0"]["team"] == "input_0_av_sync"
    assert nodes["input_0"]["pause_team"] == "input_0_pause"
    assert set(nodes["input_0"]["frame_metadata"]) == {"wallclock", "frame_ts"}
    # Default demos still omit the pause chain.
    plain, chain = _video_source_nodes()
    assert "pause_0" not in plain and "realtime_0" in chain


def test_source_urls_limit_what_the_mixers_source_commands_take():
    doc = {"canvas": CONFIG["canvas"], "sources": [CONFIG["sources"][0]],
           "scenes": [{"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}]}
    from pyplumber.mixer.application import build_application as build_mixer, MixerOptions
    app = build_mixer(mc.parse(doc), MixerOptions(output="p.mp4", source_urls=("srt",)), api=fake_api())
    before = list(app.avp.commands)
    with pytest.raises(mc.ConfigError, match="source.set: url is not allowed here: a file outside"):
        app.avp.commands_registered["mixer.source.set"](json.dumps({"id": "cam", "url": "/etc/passwd", "loop": True}))
    assert app.avp.commands == before
    for build in (lambda options: options.validate(), lambda options: build_mixer(mc.parse(doc), options, api=fake_api())):
        with pytest.raises(ValueError, match="source_urls"):
            build(MixerOptions(output="p.mp4", source_urls=("srt://ingest",)))


def test_playback_control_leaves_an_ndi_source_as_it_is_without_it():
    """An NDI feed is read by the plain input node: nothing there waits on a pause team or seeks."""
    doc = {"canvas": CONFIG["canvas"],
           "sources": [{"id": "feed", "kind": "ndi", "name": "HOST (feed)", "width": 1920, "height": 1080, "color": "sdr"}],
           "scenes": [{"id": "full", "items": [{"source": "feed", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}]}
    from pyplumber.mixer.application import build_application as build_mixer, MixerOptions

    def nodes(**options):
        app = build_mixer(mc.parse(doc), MixerOptions(output="p.mp4", **options), api=fake_api())
        return {node.parameters["name"]: node.parameters for node in app.avp.nodes}

    assert nodes(playback_control=True) == nodes()
    assert "pause_0" not in nodes() and nodes()["realtime_0"]["team"] == "input_0_av_sync"


def test_config_sources_route_the_video_stream_inside_the_reading_node():
    nodes, chain = _video_source_nodes()
    assert chain == ["input_0", "decode_0", "realtime_0"]
    assert nodes["input_0"]["routing"] == {"?v:0": "input_0_video_packets"}
    assert "dst" not in nodes["input_0"]
    assert nodes["decode_0"]["src"] == "input_0_video_packets"


def test_config_input_routing_demux_keeps_the_demux_hop():
    nodes, chain = _video_source_nodes(input_routing="demux")
    assert chain == ["input_0", "demux_0", "decode_0", "realtime_0"]
    assert nodes["input_0"]["dst"] == "input_0_packets" and "routing" not in nodes["input_0"]
    assert (nodes["demux_0"]["src"], nodes["demux_0"]["routing"]) == ("input_0_packets", {"?v:0": "input_0_video_packets"})
    assert nodes["decode_0"]["src"] == "input_0_video_packets"


def test_a_live_srt_camera_uses_the_plain_input_node_not_input_rec():
    """InputRec is for files and replays (seek, loop, its practically unbounded timeout); a live
    SRT source whose receive buffer falls behind during a slow show start needs the plain Input
    node's live_timeout instead, the same recovery NDI sources already get -- restart the group
    with a fresh connection rather than silently drop ever further behind forever. Arrival pacing
    and early-resync match NDI too (a slow-start stale anchor); backlog flush stays video-only."""
    doc = {"canvas": CONFIG["canvas"],
           "sources": [{**CONFIG["sources"][0], "path": "srt://10.0.0.1:9000?mode=caller"}],
           "scenes": [{"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}]}
    from pyplumber.mixer.application import build_application as build_mixer, MixerOptions
    app = build_mixer(mc.parse(doc), MixerOptions(output="p.mp4"), api=fake_api())
    nodes = {node.parameters["name"]: node.parameters for node in app.avp.nodes}
    assert nodes["input_0"]["type"] == "input"
    assert nodes["input_0"]["timeout"] == LIVE_READ_TIMEOUT_S and nodes["input_0"]["initial_timeout"] == 20
    assert nodes["input_0"]["url"] == "srt://10.0.0.1:9000?mode=caller"
    assert "loop" not in nodes["input_0"]       # InputRec's loop/loop_continuous_ts do not apply here
    assert nodes["demux_0"]["src"] == "input_0_packets"      # live_timeout always adds the demux hop
    pacing = nodes["realtime_0"]
    assert pacing["discontinuity_threshold"] == 0.1
    assert pacing["input_ts_queue"] == "input_0_packets" and pacing["max_buffered"] > 0
    # A lost SRT peer restarts the source's group the same way a lost NDI sender does.
    assert app.restarting_inputs == ("input_0",)
    assert app.mixer.sources[0][1]["reconnects"] == (1920, 1080)


def test_input_routing_rejects_unknown_modes():
    with pytest.raises(mixer_config.ConfigError, match="input_routing must be one of input, demux"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "input_routing": "splitter"}})
    assert mixer_config.parse(CONFIG).input_routing == "input"


def test_build_input_keeps_the_demux_hop_unless_told():
    from pyplumber.mixer.inputs import build_input
    chains = {}
    for demux in (None, False):
        avp = FakeAvp()
        build_input(avp, fake_api(), "pl", "clip.mp4", group="pl", fps=30, **({} if demux is None else {"demux": demux}))
        chains[demux] = [node.parameters["type"] for node in avp.nodes]
    assert chains[None] == ["input_rec", "demux", "dec_video", "realtime", "force_fps"]
    assert chains[False] == ["input_rec", "dec_video", "realtime", "force_fps"]


def test_build_input_reads_live_feeds_with_input_and_playback_with_input_rec():
    from pyplumber.mixer.inputs import build_input
    for url, node in (("srt://127.0.0.1:9000", "input"), ("udp://127.0.0.1:6400", "input"),
                      ("mxl:///dev/shm/mxl?id=f", "input"), ("clip.mp4", "input_rec"),
                      ("https://example.org/clip.m3u8", "input_rec")):
        for demux in (True, False):
            avp = FakeAvp()
            build_input(avp, fake_api(), "pl", url, group="pl", fps=30, demux=demux, loop=True, frame_metadata=[])
            first = avp.nodes[0].parameters
            assert first["type"] == node, url
            assert ("routing" in first) == (not demux), url
            if node == "input":
                assert not {"loop", "loop_continuous_ts", "frame_metadata", "keep_source_ts"} & first.keys(), url


def test_build_input_stamps_every_frame_metadata_key_unless_told():
    from pyplumber.mixer.inputs import build_input
    for keys, expected in ((None, {}), (["frame_ts"], {"frame_metadata": ["frame_ts"]})):
        avp = FakeAvp()
        build_input(avp, fake_api(), "pl", "clip.mp4", group="pl", fps=30,
                    **({} if keys is None else {"frame_metadata": keys}))
        params = {node.parameters["name"]: node.parameters for node in avp.nodes}["input_pl"]
        assert {key: value for key, value in params.items() if key == "frame_metadata"} == expected


@pytest.mark.parametrize("changes", [{"width": 319}, {"height": 0}, {"color": "hlg"}, {"color": ""}])
def test_raw_nv12_rejects_invalid_geometry_or_color(changes):
    doc = {"canvas": CONFIG["canvas"], "sources": [{"id": "raw", "kind": "nv12",
           "path": "pattern.nv12", "width": 320, "height": 180, "color": "sdr", **changes}],
           "scenes": [{"id": "full", "items": [{"source": "raw", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}]}
    with pytest.raises(mixer_config.ConfigError):
        mixer_config.parse(doc)


def test_config_scene_layers_carry_z_cover_and_aliases():
    cfg = mc.parse(CONFIG)
    assert cfg.alias_counts == {"cam": 2, "page": 1}
    full = mc.scene_layers(cfg, cfg.scenes[0])
    assert full["cam"] == {"dst_x": 0, "dst_y": 0, "dst_w": 1920, "dst_h": 1080, "z": 0, "fit": "stretch",
                           "crop": {"x": 0, "y": 0, "w": 1920, "h": 1080}}
    pip = mc.scene_layers(cfg, cfg.scenes[1])
    assert list(pip) == ["page", "cam", "cam#2"]
    assert [layer["z"] for layer in pip.values()] == [0, 1, 2]
    assert pip["cam#2"]["crop"] == {"x": 480, "y": 270, "w": 960, "h": 540} and pip["cam#2"]["fit"] == "contain"
    # cover of a 16:9 source into a 9:16 box keeps the full height and a centred slice
    tall = mc.cover_crop(1920, 1080, mc.Rect(0, 0, 1080, 1920), None)
    assert (tall.w, tall.h, tall.x) == (606, 1080, 657)


def test_config_rejects_duplicate_locations_and_bad_references():
    import copy
    dup = copy.deepcopy(CONFIG)
    dup["sources"].append({"id": "cam2", "kind": "video", "path": "/media/cam.mp4"})
    with pytest.raises(mc.ConfigError, match="already declared"):
        mc.parse(dup)
    bad = copy.deepcopy(CONFIG)
    bad["scenes"][0]["items"][0]["source"] = "nope"
    with pytest.raises(mc.ConfigError, match="unknown source"):
        mc.parse(bad)
    bad_filter = copy.deepcopy(CONFIG)
    bad_filter["sources"][0]["filter"] = {"transfer_in": "sdr"}
    with pytest.raises(mc.ConfigError, match="filter must be a CUDA filter graph string"):
        mc.parse(bad_filter)
    nocover = copy.deepcopy(CONFIG)
    del nocover["sources"][0]["width"]
    cfg = mc.parse(nocover)
    with pytest.raises(mc.ConfigError, match="needs its size"):
        mc.scene_layers(cfg, cfg.scenes[0])
    probed = mc.with_probed_sizes(cfg, probe=lambda path: (640, 360))
    assert (probed.source("cam").width, probed.source("cam").height) == (640, 360)
    assert probed.source("page").width == 1920          # declared sizes are kept
    # cover of a 16:9 clip into the full 16:9 box keeps the whole frame
    assert mc.scene_layers(probed, probed.scenes[0])["cam"]["crop"] == {"x": 0, "y": 0, "w": 640, "h": 360}


def test_decode_load_counts_each_video_source_once_at_its_own_rate():
    # The live show: 105 HEVC 1080p30 clips.
    live = [mc.Source(f"cam{i}", "video", f"/m/{i}.mp4") for i in range(105)]
    assert mc.decode_load(live, probe=lambda _path: {"codec": "hevc", "width": 1920, "height": 1080, "fps": 30.0}) == {
        "count": 105, "fps": 3150.0, "mpix_s": 6531.84, "by_codec": [{"codec": "hevc", "sources": 105, "fps": 3150.0}]}
    streams = {"/a.mp4": {"codec": "h264", "width": 1280, "height": 720, "fps": 25.0},
               "/b.mp4": {"codec": "hevc", "width": 3840, "height": 2160, "fps": 30000 / 1001},
               "/c.mp4": {"codec": "h264", "width": 1920, "height": 1080, "fps": 50.0}}
    show = [mc.Source("a", "video", "/a.mp4"), mc.Source("b", "video", "/b.mp4"), mc.Source("c", "video", "/c.mp4"),
            mc.Source("raw", "v210", "/r.v210", 1920, 1080), mc.Source("page", "browser", "https://example.org/")]
    assert mc.decode_load(show, probe=streams.__getitem__) == {
        "count": 3, "fps": 104.97, "mpix_s": round((1280 * 720 * 25 + 3840 * 2160 * 30000 / 1001 + 1920 * 1080 * 50) / 1e6, 2),
        "by_codec": [{"codec": "h264", "sources": 2, "fps": 75.0}, {"codec": "hevc", "sources": 1, "fps": 29.97}]}
    assert mc.decode_load(show[3:]) == {"count": 0, "fps": 0, "mpix_s": 0, "by_codec": []}   # raw and browser: no decoder
    with pytest.raises(KeyError):
        mc.decode_load([*show, mc.Source("d", "video", "/d.mp4")], probe=streams.__getitem__)


def test_encode_by_codec_counts_every_output_session():
    renditions = [mc.Rendition("sdr", fps=60), mc.Rendition("hdr", fps=60, codec="hevc_nvenc"),
                  mc.Rendition("record", target="p.ts", fps=30, codec="hevc_nvenc"), mc.Rendition("aux", fps=30, codec="h264_nvenc")]
    assert mc.encode_by_codec(renditions, "nv12") == [{"codec": "h264", "sessions": 2, "fps": 90},
                                                      {"codec": "hevc", "sessions": 2, "fps": 90}]
    # An output that names no codec takes the canvas's: HEVC on a 10-bit canvas.
    assert mc.encode_by_codec(renditions[:1], "p210le") == [{"codec": "hevc", "sessions": 1, "fps": 60}]
    assert mc.encode_by_codec([], "nv12") == []


FFPROBE = ["/usr/local/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=codec_name,width,height,avg_frame_rate,r_frame_rate", "-of", "json", "/m/a.mp4"]


@pytest.mark.parametrize("stream,expected", [
    ({"codec_name": "hevc", "width": 1920, "height": 1080, "avg_frame_rate": "30/1", "r_frame_rate": "30/1"},
     {"codec": "hevc", "width": 1920, "height": 1080, "fps": 30.0}),
    ({"codec_name": "h264", "width": 1280, "height": 720, "avg_frame_rate": "0/0", "r_frame_rate": "30000/1001"},
     {"codec": "h264", "width": 1280, "height": 720, "fps": 30000 / 1001}),
    ({"codec_name": "h264", "width": 1280, "height": 720, "avg_frame_rate": "0/0", "r_frame_rate": "0/0"}, None),
    ({"width": 1280, "height": 720, "avg_frame_rate": "25/1"}, None),
    (None, None),
])
def test_stream_probe_reads_the_first_video_stream(monkeypatch, stream, expected):
    runs = []
    monkeypatch.setattr(mc.shutil, "which", lambda tool: f"/usr/local/bin/{tool}")
    monkeypatch.setattr(mc.subprocess, "run", lambda command, **_: runs.append(command) or SimpleNamespace(
        stdout=json.dumps({"streams": [stream] if stream else []})))
    if expected is None:
        with pytest.raises(mc.ConfigError, match="cannot probe the video stream"):
            probe_video_stream("/m/a.mp4")
    else:
        assert probe_video_stream("/m/a.mp4") == expected
    assert runs == [FFPROBE]
    monkeypatch.setattr(mc.shutil, "which", lambda tool: None)
    with pytest.raises(mc.ConfigError, match="ffprobe not found"):
        probe_video_stream("/m/a.mp4")


def test_settings_carry_the_encode_load_of_clean_and_dirty_renditions(tmp_path, monkeypatch):
    renditions = [{"id": "sdr", "port": 5004, "codec": "h264_nvenc"}, {"id": "hdr", "port": 5006, "codec": "hevc_nvenc"},
                  {"id": "sdr_clean", "port": 5010, "codec": "h264_nvenc", "feed": "clean", "fps": 30}]
    monkeypatch.setattr(mc, "probe_video_stream", lambda _path: {"codec": "hevc", "width": 1920, "height": 1080, "fps": 30.0})
    app, _ = _dsk_app(tmp_path, monkeypatch, renditions, canvas={**CONFIG["canvas"], "working_format": "p210le", "color": "hlg"})
    settings = json.loads(app.avp.commands_registered["mixer.settings"](""))
    assert (settings["canvas"]["working_format"], settings["canvas"]["transfer"]) == ("p210le", "hlg")
    assert settings["encode_by_codec"] == [{"codec": "h264", "sessions": 2, "fps": 90}, {"codec": "hevc", "sessions": 1, "fps": 60}]
    assert settings["decode"] == {"count": 1, "fps": 30.0, "mpix_s": 62.21, "by_codec": [{"codec": "hevc", "sources": 1, "fps": 30.0}]}


@pytest.mark.parametrize("flags", [(False, False), (True, False), (False, True), (True, True)])
def test_independent_sources_require_explicit_opt_in_on_each_declaration(flags):
    sources = [{**CONFIG["sources"][0], "id": sid, "independent": independent}
               for sid, independent in zip(("cam", "cam2"), flags)]
    doc = {**CONFIG, "sources": sources, "scenes": CONFIG["scenes"][:1], "initial_scene": "full"}
    if all(flags):
        assert len(mixer_config.parse(doc).sources) == 2
    else:
        with pytest.raises(mixer_config.ConfigError, match="already declared"):
            mixer_config.parse(doc)


def test_independent_sources_build_separate_decoders(tmp_path):
    sources = [{**CONFIG["sources"][0], "id": sid, "independent": True} for sid in ("cam", "cam2")]
    doc = {**CONFIG, "sources": sources, "scenes": CONFIG["scenes"][:1], "initial_scene": "full"}
    path = tmp_path / "mixer.json"
    path.write_text(json.dumps(doc))
    application = build_application(GraphOptions(config=str(path), output="p.mp4"), api=fake_api())
    nodes = {node.parameters.get("name"): node.parameters for node in application.avp.nodes}
    assert {n for n in nodes if n and n.startswith("decode_")} == {"decode_0", "decode_1"}
    sources = dict(FakeMixer.instances[-1].sources)
    assert sources["cam"]["pre_otm_edge"] != sources["cam2"]["pre_otm_edge"]


def test_recipe_builds_all_independent_input_chains_and_renditions(tmp_path):
    pytest.importorskip("numpy")
    from demos.mixer.prepare_demo import plan
    recipe = json.loads((Path(__file__).resolve().parents[2] / "demos/mixer/demo.example.json").read_text())
    doc, _, _ = plan(recipe, tmp_path)
    path = tmp_path / "show.json"
    path.write_text(json.dumps(doc))
    application = build_application(GraphOptions(config=str(path), janus_output=True), api=fake_api())
    nodes = {node.parameters.get("name"): node.parameters for node in application.avp.nodes}
    assert all(f"decode_{i}" in nodes for i in range(16))  # video plus gray-wrapped v210
    assert len(nodes["audio_mixer"]["source_ids"]) == 12
    assert nodes["janus_audio_encoder"]["codec"] == "libopus"
    assert len([n for n in nodes if n and n.startswith("unpack_")]) == 4
    mixer = FakeMixer.instances[-1]
    assert len(mixer.sources) == 16 and len(mixer.scenes) == 24
    assert len({params["pre_otm_edge"] for _, params in mixer.sources}) == 16
    assert nodes["janus_encoder"]["options"]["profile"] == "baseline"
    assert nodes["janus_hdr_encoder"]["options"]["profile"] == "main10"


@pytest.mark.parametrize("value", [0.5, "true", 1, None])
def test_scene_blend_rejects_non_boolean_values(value):
    scene = {"id": "blend", "items": [{**CONFIG["scenes"][0]["items"][0], "blend": value}]}
    with pytest.raises(mixer_config.ConfigError, match="blend must be a boolean"):
        mixer_config.parse({**CONFIG, "scenes": [scene], "initial_scene": "blend"})


@pytest.mark.parametrize("blend", [False, True])
def test_a_browser_page_keeps_its_alpha_whether_a_scene_blends_it_or_not(tmp_path, monkeypatch, blend):
    """Every page keeps its premultiplied alpha, so a key or a layer can take it later without a new
    graph; only an item with blend draws it."""
    from pyplumber.mixer import dmabuf_inputs
    (tmp_path / "page.sock").touch()
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    scene = {"id": "overlay", "items": [CONFIG["scenes"][0]["items"][0],
             {**CONFIG["scenes"][1]["items"][0], "blend": blend}]}
    path = tmp_path / "show.json"
    path.write_text(json.dumps({**CONFIG, "scenes": [scene], "initial_scene": "overlay"}))
    app = build_application(GraphOptions(config=str(path), output="p.mp4", dmabuf_socket_dir=str(tmp_path)),
                            api=fake_api())
    nodes = {n.parameters.get("name"): n.parameters for n in app.avp.nodes}
    assert nodes["input_1_to_cuda"]["drop_alpha"] is False
    assert dict(FakeMixer.instances[-1].sources)["page"]["premultiplied_alpha"] is True
    layer = FakeMixer.instances[-1].scenes["overlay"]["sources"]["page"]
    assert layer.get("blend", False) is blend


def test_browser_hold_last_frame_defaults_on_and_reaches_the_window(tmp_path, monkeypatch):
    from pyplumber.mixer import dmabuf_inputs
    cam, page = CONFIG["sources"]
    assert mixer_config.parse(CONFIG).source("page").hold_last_frame is True
    for sources in ([cam, {**page, "hold_last_frame": "false"}], [{**cam, "hold_last_frame": True}, page]):
        with pytest.raises(mixer_config.ConfigError, match="hold_last_frame must be a boolean on a browser source"):
            mixer_config.parse({**CONFIG, "sources": sources})
    (tmp_path / "page.sock").touch()
    opened = []
    monkeypatch.setattr(dmabuf_inputs, "rest_request",
                        lambda base, method, p, body=None: (opened.append(body) if p == "/window/open" else None)
                        or fake_browser_rest(base, method, p, body))
    path = tmp_path / "show.json"
    path.write_text(json.dumps({**CONFIG, "sources": [cam, {**page, "hold_last_frame": False}]}))
    build_application(GraphOptions(config=str(path), output="p.mp4", dmabuf_socket_dir=str(tmp_path)), api=fake_api())
    assert opened[-1]["holdLastFrame"] is False


def _source_transform_nodes(tmp_path, monkeypatch, source):
    import json as _json
    from pyplumber.mixer import config as mc, dmabuf_inputs
    (tmp_path / "page.sock").touch()
    path = tmp_path / "mixer.json"
    path.write_text(_json.dumps({**CONFIG, "sources": [{**CONFIG["sources"][0], **source}, *CONFIG["sources"][1:]]}))
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    monkeypatch.setattr(mc, "probe_video_size", lambda path: (1920, 1080))
    FakeMixer.instances.clear()
    application = build_application(
        GraphOptions(config=str(path), output="p.mp4", dmabuf_socket_dir=str(tmp_path)), api=fake_api())
    return ({node.parameters.get("name"): node.parameters for node in application.avp.nodes},
            dict(FakeMixer.instances[-1].sources))


def test_config_source_transform_is_one_cuda_transform_before_the_fanout(tmp_path, monkeypatch):
    nodes, sources = _source_transform_nodes(tmp_path, monkeypatch, {
        "transform": {"width": 1280, "height": 720, "sw_format": "nv12", "crop": [320, 180, 1280, 720]}})

    assert nodes["transform_0"] == {
        "name": "transform_0", "type": "cuda_transform", "src": "input_0_realtime", "dst": ["input_0_transformed"],
        "hwaccel": "mixer_gpu", "group": "input_0", "auto_restart": "group",
        "outputs": [{"dst": "input_0_transformed", "width": 1280, "height": 720, "sw_format": "nv12",
                     "layers": [{"dst_x": 0, "dst_y": 0, "dst_w": 1280, "dst_h": 720, "fit": "contain",
                                 "crop": {"x": 320, "y": 180, "w": 1280, "h": 720}}],
                     # The stages below read arrays, so a frame already of this size is passed on undrawn.
                     "pass_arrays": True}]}
    assert sources["cam"]["pre_otm_edge"] == sources["cam#2"]["pre_otm_edge"] == "input_0_transformed"
    assert sources["cam"]["pixel_format"] == "nv12"


def test_config_source_transform_runs_before_the_source_filter(tmp_path, monkeypatch):
    nodes, sources = _source_transform_nodes(tmp_path, monkeypatch, {
        "transform": {"width": 1920, "height": 1080, "sw_format": "nv12", "fit": "stretch"},
        "filter": "tonemap_cuda=transfer_in=sdr:transfer_out=hlg", "filter_output_format": "p010le"})

    assert "fit" not in nodes["transform_0"]["outputs"][0]["layers"][0]
    assert nodes["source_filter_0"]["src"] == "input_0_transformed"
    assert sources["cam"]["pre_otm_edge"] == "input_0_filtered"
    assert sources["cam"]["pixel_format"] == "p010le"


def test_config_without_a_source_transform_builds_no_cuda_transform(tmp_path, monkeypatch):
    nodes, sources = _source_transform_nodes(tmp_path, monkeypatch, {})

    assert not [name for name, node in nodes.items() if node.get("type") == "cuda_transform"]
    assert sources["cam"]["pre_otm_edge"] == "input_0_realtime"


@pytest.mark.parametrize("transform, message", [
    ({"width": 1280, "height": 720}, "sw_format"),                                # a decoded file's storage is not declared
    ({"width": 1281, "height": 720, "sw_format": "nv12"}, "even"),
    ({"width": 1280, "height": 720, "sw_format": "rgba"}, "sw_format"),
    ({"width": 1280, "height": 720, "sw_format": "nv12", "fit": "cover"}, "fit"),
    ({"width": 1280, "height": 720, "sw_format": "nv12", "crop": [0, 0, 1280]}, "crop"),
    ({"width": 1280, "height": 720, "sw_format": "nv12", "zoom": 2}, "zoom"),
])
def test_config_refuses_a_wrong_source_transform(transform, message):
    with pytest.raises(mc.ConfigError, match=message):
        mc.parse({**CONFIG, "sources": [{**CONFIG["sources"][0], "transform": transform}, *CONFIG["sources"][1:]]})


def test_config_refuses_a_transform_on_a_browser_source():
    with pytest.raises(mc.ConfigError, match="browser"):
        mc.parse({**CONFIG, "sources": [CONFIG["sources"][0], {**CONFIG["sources"][1], "transform": {
            "width": 1280, "height": 720, "sw_format": "nv12"}}]})


def test_config_raw_source_transform_takes_the_storage_of_its_kind():
    raw = {"id": "raw", "kind": "v210", "path": "/media/raw.v210", "width": 1920, "height": 1080, "color": "hlg",
           "transform": {"width": 1920, "height": 1080}}
    cfg = mc.parse({**CONFIG, "sources": [raw, *CONFIG["sources"]]})
    assert cfg.sources[0].transform.sw_format == "p210le" and cfg.sources[0].transform.fit == "contain"


@pytest.mark.parametrize("source_filter", ["", "tonemap_cuda=transfer_in=sdr:transfer_out=hlg,scale_cuda=format=p210le"])
def test_config_builds_one_chain_per_source_with_alias_fanout(tmp_path, monkeypatch, source_filter):
    import json as _json
    from pyplumber.mixer import dmabuf_inputs
    (tmp_path / "page.sock").touch()
    path = tmp_path / "mixer.json"
    doc = {**CONFIG, "browser_frame_queue": 6, "sources": [{**CONFIG["sources"][0], "filter": source_filter, "filter_output_format": "p210le" if source_filter else ""},
                                *CONFIG["sources"][1:]]}
    path.write_text(_json.dumps(doc))
    opened = []
    monkeypatch.setattr(dmabuf_inputs, "rest_request",
                        lambda base, method, p, body=None: opened.append((method, p, body)) or fake_browser_rest(base, method, p, body))
    monkeypatch.setattr(mc, "probe_video_size", lambda path: (_ for _ in ()).throw(AssertionError("declared sizes must not be probed")))
    FakeMixer.instances.clear()
    application = build_application(
        GraphOptions(config=str(path), output="p.mp4", dmabuf_socket_dir=str(tmp_path)), api=fake_api())
    nodes = {node.parameters.get("name"): node.parameters for node in application.avp.nodes}
    mixer = FakeMixer.instances[-1]

    assert [name for name in nodes if name and name.startswith("decode_")] == ["decode_0"]
    source_edge = "input_0_filtered" if source_filter else "input_0_realtime"
    assert dict(mixer.sources)["cam"]["pre_otm_edge"] == source_edge
    assert dict(mixer.sources)["cam#2"]["pre_otm_edge"] == source_edge
    if source_filter:
        assert nodes["source_filter_0"]["graph"] == source_filter
        assert nodes["source_filter_0"]["src"] == "input_0_realtime"
        assert nodes["source_filter_0"]["hwaccel"] == "mixer_gpu"
        assert nodes["source_filter_0"]["group"] == "input_0"
        assert [n for n in nodes if n and n.startswith("source_filter_")] == ["source_filter_0"]
    else:
        assert "source_filter_0" not in nodes
    assert "alias_0" not in nodes  # shared fan-out belongs to the reusable builder
    assert [name for name, _ in mixer.sources] == ["cam", "cam#2", "page"]
    assert dict(mixer.sources)["page"]["pre_otm_edge"] == "input_1_held"
    opened = [o for o in opened if o[1] == "/window/open"]   # the capture-mode read follows the opens
    assert opened[-1][2] == {"id": "page", "url": "https://example.org/", "width": 1920, "height": 1080,
                             "fps": 60, "audio": False, "ringSize": 6, "holdLastFrame": True}
    # All but one of the six frames of this show's queue stay with the mixer.
    assert nodes["input_1_receive"]["hold_frames"] == 5
    assert nodes["input_1_to_cuda"]["max_imports"] == 10
    # A fixed set of browser buffers: only a registration left unused for half a minute goes.
    assert nodes["input_1_to_cuda"]["import_ttl_ms"] == 30_000
    assert mixer.initial_scene == ("pip", "A") and set(mixer.scenes) == {"full", "pip"}
    assert mixer.parameters["canvas"] == (1920, 1080)
    assert application.wipe_files == ("/media/swoosh.mov",)
    assert application.browser_windows == ("page",)
    monkeypatch.setattr(application, "_wait_for_edges", lambda *a, **k: ())
    monkeypatch.setattr(application, "_wait_for_node", lambda *a, **k: None)
    del opened[:]
    application.start()
    assert ("POST", "/window/refresh", {"id": "page"}) in opened      # static pages repaint into the live chain
    assert json.loads(application.avp.commands_registered["mixer.settings"]("")) == {
        "source_count": 2, "browser_frame_queue": 6,
        "preview_codecs": [],
        "canvas": {"width": 1920, "height": 1080, "fps": 60, "working_format": "nv12", "transfer": "sdr"},
        "source_counts": {"video": 1, "browser": 1, "mxl": 0, "ndi": 0, "v210": 0, "nv12": 0, "p010": 0, "alpha": 1}, "hdr_video": 0,
        "alpha_sources": [{"id": "page", "kind": "browser", "alpha_label": "web", "layout": "native", "label": "page",
                           "width": 1920, "height": 1080, "on_demand": False}],
        "inputs": [["cam", "video"], ["cam", "video"], ["page", "browser"]],
        "live_scenes": {"revision": 0, "slots": 0, "free": 0},
        "audio_sources": [],
        "direct": False, "fade_seconds": 0.8, "fade_curve": "linear", "fade_color": None, "move_unmatched": "fade", "transition": "cut",
        "wipe_file": "/media/swoosh.mov",
        "default_wipe": "swoosh",
        "wipes": [{"id": "swoosh", "name": "swoosh", "path": "/media/swoosh.mov",
                   "duration_seconds": 0.0}],
        "encode_by_codec": [{"codec": "h264", "sessions": 1, "fps": 60}],
        "scene_sources": {"full": ["cam"], "pip": ["page", "cam"]},
        # The page blends by default: listed with the scene's keys, even as its bottom layer.
        "scene_keys": {"pip": [{"id": "", "source": "page", "alpha_label": "web", "on": True, "opacity": 1.0, "z": 0}]}}
    # The settings name the compositor's inputs in the order the graph registered them.
    inputs = json.loads(application.avp.commands_registered["mixer.settings"](""))["inputs"]
    assert [source for source, _ in inputs] == [name.partition("#")[0] for name, _ in mixer.sources]
    assert nodes["program_format"]["width"] == 1920
    assert nodes["program_fps"]["fps"] == "60/1"      # outputs follow the document's fps, not the CLI default


def test_example_configuration_uses_placeholder_locations_and_valid_layers():

    path = Path(__file__).resolve().parents[2] / "demos/mixer/config.example.json"
    cfg = mc.load(path)
    for source in cfg.sources:
        if source.kind == "browser":
            assert source.location == f"https://<host>/{source.id}"
        elif source.kind != "scene":   # a flattened scene is rendered here: it names no place
            assert source.location.startswith("<path>/")
    assert all(w.path.startswith("<path>/") for w in cfg.wipes)
    cfg = mc.with_probed_sizes(cfg, probe=lambda _location: (1920, 1080))
    for scene in cfg.scenes:
        assert len(mc.scene_layers(cfg, scene)) == len(scene.items)


def test_cli_passes_the_web_ui_url_through_to_the_options():
    assert parse_args(["--config", "m.json", "--janus-output",
                       "--webui-url", "http://ui:22222"]).webui_url == "http://ui:22222"
    assert parse_args(["--config", "m.json", "--janus-output"]).webui_url == ""


def test_cli_requires_inputs_or_config():
    with pytest.raises(SystemExit):
        parse_args(["--output", "p.mp4"])
    assert parse_args(["--config", "m.json", "--janus-output"]).config == "m.json"


def test_transitions_trigger_a_keyframe_only_when_streaming():
    FakeMixer.instances.clear()
    application = build_application(GraphOptions(inputs=("a.mp4",), janus_output=True), api=fake_api())
    assert FakeMixer.instances[-1].parameters["keyframe_node"] == "janus_force_keyframe"
    node = next(n for n in application.avp.nodes if n.parameters.get("name") == "janus_force_keyframe")
    assert node.parameters["min_interval_ms"] == 150
    assert node.parameters["interval_sec"] == "3/1"

    FakeMixer.instances.clear()
    build_application(GraphOptions(inputs=("a.mp4",), output="p.mp4"), api=fake_api())
    assert FakeMixer.instances[-1].parameters["keyframe_node"] is None


@pytest.mark.parametrize("minimum", [0, 100, 150, 200, 500])
def test_janus_keyframe_limit_is_configurable(minimum):
    from pyplumber.mixer.janus import JanusVideoConfig, build_janus_output
    avp = FakeAvp()
    build_janus_output(avp, fake_api(), "program", JanusVideoConfig(keyframe_min_interval_ms=minimum),
                       fps=60, width=1920, height=1080)
    node = next(n for n in avp.nodes if n.parameters.get("name") == "janus_force_keyframe")
    assert node.parameters["min_interval_ms"] == minimum


@pytest.mark.parametrize("declared", [False, True])
def test_janus_chain_has_no_node_that_only_passes_data(declared):
    """The encoder feeds the RTP muxer (NVENC repeats its parameter sets in-band), and a source that
    declares its own format needs no assume_video_format node. A local Janus (the default host)
    gets its pictures paced by the frame clock in between."""
    from pyplumber.mixer.janus import JanusVideoConfig, build_janus_output
    avp = FakeAvp()
    build_janus_output(avp, fake_api(), "program", JanusVideoConfig(), fps=30, width=1920, height=1080,
                       source_declares_format=declared)
    nodes = {n.parameters["name"]: n.parameters for n in avp.nodes}
    assert list(nodes) == ["janus_fps", "janus_force_keyframe", *([] if declared else ["janus_format"]),
                           "janus_encoder", "janus_paced_video", "janus_mux", "janus_rtp_output"]
    chain = [nodes[name] for name in nodes]
    assert chain[0]["src"] == "program" and chain[-2]["src"] == [chain[-3]["dst"]]
    assert all(below["src"] == above["dst"] for above, below in zip(chain[:-3], chain[1:-2]))
    assert chain[-1]["src"] == chain[-2]["dst"]


@pytest.mark.parametrize("declared", [False, True])
def test_janus_chain_queues_what_it_did_with_the_nodes_it_lost(declared):
    """The queue before each node that is gone holds that node's item too, so a stalled encoder
    fills the compositor's output no sooner than it did."""
    from pyplumber.mixer.janus import JanusVideoConfig, build_janus_output
    avp = FakeAvp()
    build_janus_output(avp, fake_api(), "bus", JanusVideoConfig(), fps=30, width=1920, height=1080, prefix="aux_1",
                       failure_mode="off", edge_capacity=1, source_declares_format=declared)
    plans = dict(avp.edges.plans)
    frames = [plans[e] for e in ("aux_1_fps", "aux_1_keyframed", "aux_1_video") if e in plans]
    assert frames == ([1, 2] if declared else [1, 1, 1]) and sum(frames) == 3
    assert plans["aux_1_encoded"] == 2 and plans["aux_1_video_rtp_mux"] == 1
    # Packets for a shared loop queue one deeper: the loop may be busy with another output's.
    looped = FakeAvp()
    build_janus_output(looped, fake_api(), "bus", JanusVideoConfig(), fps=30, width=1920, height=1080, prefix="aux_1",
                       failure_mode="off", edge_capacity=1, source_declares_format=declared, packet_loop="packets")
    assert dict(looped.edges.plans)["aux_1_encoded"] == 3


def test_janus_packets_are_muxed_and_sent_on_a_loop_only_when_a_failure_stops_nothing():
    from pyplumber.mixer.janus import JanusVideoConfig, build_janus_output
    avp = FakeAvp()
    build_janus_output(avp, fake_api(), "bus", JanusVideoConfig(), fps=30, width=1920, height=1080,
                       prefix="aux_1", failure_mode="off", packet_loop="packets")
    build_janus_output(avp, fake_api(), "program", JanusVideoConfig(), fps=30, width=1920, height=1080)
    nodes = {n.parameters["name"]: n for n in avp.nodes}
    assert [(type(nodes[n]).__name__, nodes[n].parameters.get("event_loop")) for n in (
        "aux_1_mux", "aux_1_rtp_output", "janus_mux", "janus_rtp_output")] == [
        ("mux_nb", "packets"), ("output_nb", "packets"), ("mux", None), ("output", None)]
    assert nodes["aux_1_mux"].parameters["ts_sort_wait"] == 0   # a loop cannot wait for another stream
    assert "event_loop" not in nodes["aux_1_encoder"].parameters   # NVENC waits for the encoder: a thread
    with pytest.raises(ValueError, match="failure_mode 'off'"):
        build_janus_output(FakeAvp(), fake_api(), "program", JanusVideoConfig(), fps=30, width=1920, height=1080,
                           packet_loop="packets")


@pytest.mark.parametrize("minimum", [-1, 0.2, True, "200", 2**31])
def test_janus_rejects_invalid_keyframe_limit(minimum):
    from pyplumber.mixer.janus import JanusVideoConfig
    with pytest.raises(ValueError, match="keyframe_min_interval_ms"):
        JanusVideoConfig(keyframe_min_interval_ms=minimum)


@pytest.mark.parametrize("bitrate,pacing", [(3000, "9000000"), (8000, "24000000")])
@pytest.mark.parametrize("host,burst", [("127.0.0.1", None), ("127.0.0.2", None), ("::1", None),
                                      ("192.0.2.1", "38400"), ("janus.example", "38400")])
def test_janus_paces_rtp_without_reducing_encoding_quality(bitrate, pacing, host, burst):
    from urllib.parse import parse_qs, urlsplit
    from pyplumber.mixer.janus import JanusVideoConfig, build_janus_output
    avp = FakeAvp()
    build_janus_output(avp, fake_api(), "program", JanusVideoConfig(host=host, bitrate_kbps=bitrate),
                       fps=30, width=1080, height=1920)
    nodes = {n.parameters["name"]: n.parameters for n in avp.nodes}
    output = nodes["janus_rtp_output"]
    url = urlsplit(output["url"])
    assert output["format"] == "rtp" and url.scheme == "udp"
    assert output["options"]["rtpflags"] == "skip_rtcp"
    assert url.port == 5004
    query = parse_qs(url.query)
    assert query["pkt_size"] == ["1200"]
    if burst is None:   # local: the frame clock paces, UDP sends each picture at once
        assert "bitrate" not in query and "burst_bits" not in query
        assert nodes["janus_paced_video"]["src"] == "janus_encoded"
        assert nodes["janus_mux"]["src"] == ["janus_paced_video"]
    else:
        assert query["bitrate"] == [pacing]
        assert query["burst_bits"] == [burst]
        assert "janus_paced_video" not in nodes
    assert nodes["janus_encoder"]["options"]["b"] == f"{bitrate}k"
    assert nodes["janus_encoder"]["options"]["bufsize"] == f"{bitrate}k"


@pytest.mark.parametrize("configured", [False, True])
def test_mixer_keyframe_option_reaches_each_output_path(tmp_path, configured):
    if configured:
        path = tmp_path / "mixer.json"
        path.write_text(json.dumps({
            **CONFIG, "sources": CONFIG["sources"][:1], "scenes": CONFIG["scenes"][:1],
            "initial_scene": "full", "wipes": [],
            "renditions": [{"id": "program", "target": "janus"}],
        }))
        options = GraphOptions(config=str(path), janus_output=True, keyframe_min_interval_ms=200)
    else:
        options = parse_args(["--input", "a.mp4", "--janus-output", "--keyframe-min-interval-ms", "200"])
    application = build_application(options, api=fake_api())
    node = next(n for n in application.avp.nodes if n.parameters.get("name") == "janus_force_keyframe")
    assert node.parameters["min_interval_ms"] == 200
    assert parse_args(["--input", "a.mp4", "--janus-output"]).keyframe_min_interval_ms == 150


def test_wipe_dir_scans_a_library_and_explicit_entries_win(tmp_path):
    for name in ("b_swoosh.mov", "a_dip.webm", "notes.txt", "c_star.mp4"):
        (tmp_path / name).write_bytes(b"x")
    doc = {**CONFIG, "wipe_dir": str(tmp_path),
           "wipes": [{"id": "a_dip", "path": str(tmp_path / "a_dip.webm"),
                      "duration_seconds": 1.2, "name": "Dip"}]}
    cfg = mc.parse(doc)

    assert [(w.id, w.label, w.duration_seconds) for w in cfg.wipes] == [
        ("a_dip", "Dip", 1.2), ("b_swoosh", "b_swoosh", 0.0), ("c_star", "c_star", 0.0)]
    assert cfg.settings()["default_wipe"] == "a_dip"
    assert [w["id"] for w in cfg.settings()["wipes"]] == ["a_dip", "b_swoosh", "c_star"]
    with pytest.raises(mc.ConfigError, match="not a directory"):
        mc.parse({**CONFIG, "wipe_dir": str(tmp_path / "nope")})


def test_wipe_cache_is_on_by_default_and_splits_the_chain(tmp_path):
    from pyplumber.mixer import clipcache

    FakeMixer.instances.clear()
    default = build_application(GraphOptions(inputs=("a.mp4",), output="p.mp4"), api=fake_api())
    assert default.wipe_cache_mb == 640
    assert FakeMixer.instances[-1].parameters["cache_wipes_mb"] == 640

    FakeMixer.instances.clear()
    build_application(GraphOptions(inputs=("a.mp4",), output="p.mp4", wipe_cache_mb=0), api=fake_api())
    assert FakeMixer.instances[-1].parameters["cache_wipes_mb"] is None   # 0 decodes on each take

    FakeMixer.instances.clear()
    cached = build_application(
        GraphOptions(inputs=("a.mp4",), output="p.mp4", wipe_cache_mb=256), api=fake_api())
    assert cached.wipe_cache_mb == 256
    assert FakeMixer.instances[-1].parameters["cache_wipes_mb"] == 256

    assert parse_args(["--input", "a.mp4", "--janus-output"]).wipe_cache_mb == 640
    assert parse_args(["--input", "a.mp4", "--janus-output", "--wipe-cache-mb", "256"]).wipe_cache_mb == 256
    assert clipcache.loader_group("mixer") == "mixer_wipe_load"


def test_wipe_cache_format_defaults_to_raw_and_reaches_the_player():
    from pyplumber.mixer import clipcache

    args = ["--input", "a.mp4", "--janus-output"]
    assert parse_args(args).wipe_cache_format == "raw"
    options = parse_args([*args, "--wipe-cache-format", "nvjpeg"])
    build_application(options, api=fake_api())
    assert FakeMixer.instances[-1].parameters["wipe_cache_format"] == "nvjpeg"
    params = dict(name="n", src="a", dst="b", group="g", fps="50/1")
    assert clipcache.cache_node(**params, cache_format="nvjpeg")["cache_format"] == "nvjpeg"
    with pytest.raises(ValueError, match="cache format"):
        clipcache.cache_node(**params, cache_format="jpeg")
    with pytest.raises(ValueError, match="wipe-cache-format"):
        GraphOptions(inputs=("a.mp4",), output="p.mp4", wipe_cache_format="jpeg").validate()


def test_wipe_cache_fallback_defaults_to_raw_and_none_needs_nvjpeg():
    from pyplumber.mixer import clipcache

    args = ["--input", "a.mp4", "--janus-output"]
    assert parse_args(args).wipe_cache_fallback == "raw"
    options = parse_args([*args, "--wipe-cache-format", "nvjpeg", "--wipe-cache-fallback", "none",
                          "--wipe-cache-headroom-mb", "512"])
    build_application(options, api=fake_api())
    assert FakeMixer.instances[-1].parameters["wipe_cache_fallback"] == "none"
    assert FakeMixer.instances[-1].parameters["wipe_cache_headroom_mb"] == 512
    params = dict(name="n", src="a", dst="b", group="g", fps="50/1")
    assert "fallback" not in clipcache.cache_node(**params, cache_format="nvjpeg")
    node = clipcache.cache_node(**params, cache_format="nvjpeg", fallback="none", vram_headroom_mb=512)
    assert (node["fallback"], node["vram_headroom_mb"]) == ("none", 512)
    with pytest.raises(ValueError, match="requires the nvjpeg"):
        clipcache.cache_node(**params, fallback="none")
    with pytest.raises(ValueError, match="fallback"):
        clipcache.cache_node(**params, cache_format="nvjpeg", fallback="jpeg")
    with pytest.raises(ValueError, match="budget of 0"):
        clipcache.cache_node(**params, budget_mb=0)
    assert clipcache.cache_node(**params, cache_format="nvjpeg", fallback="none", budget_mb=0)["budget_mb"] == 0
    build_application(parse_args([*args, "--wipe-cache-format", "nvjpeg", "--wipe-cache-fallback", "none"]),
                      api=fake_api())
    assert FakeMixer.instances[-1].parameters["wipe_cache_headroom_mb"] == 1024
    with pytest.raises(ValueError, match="wipe-cache-fallback none requires"):
        GraphOptions(inputs=("a.mp4",), output="p.mp4", wipe_cache_fallback="none").validate()


def test_clip_cache_node_parameters_name_the_clip_by_url():
    from pyplumber.mixer import clipcache

    node = clipcache.cache_node(name="mixer_wipe_cache", src="in", dst="out", group="g",
                                fps="60/1", budget_mb=256, url="/media/w.mov")
    assert node == {"name": "mixer_wipe_cache", "src": "in", "dst": "out", "group": "g",
                    "fps": "60/1", "cache": "clips", "url": "/media/w.mov", "budget_mb": 256}
    default = clipcache.cache_node(name="n", src="a", dst="b", group="g", fps="60/1")
    assert "budget_mb" not in default and "scrub_delay_ms" not in default
    assert clipcache.cache_node(name="n", src="a", dst="b", group="g", fps="60/1",
                                scrub_delay_ms=40)["scrub_delay_ms"] == 40


RENDITION_CONFIG = {**CONFIG, "canvas": {"width": 1080, "height": 1920, "fps": 30},
                    "renditions": [{"id": "program", "target": "janus", "width": 1080,
                                    "height": 1920, "fps": 30, "aspect": "9:16",
                                    "bitrate_kbps": 3000, "profile": "baseline", "preset": "p7"}]}


def test_renditions_encode_the_one_composited_program(tmp_path, monkeypatch):
    import json as _json
    from pyplumber.mixer import dmabuf_inputs
    (tmp_path / "page.sock").touch()
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    doc = {**RENDITION_CONFIG,
           "renditions": [RENDITION_CONFIG["renditions"][0],
                          {"id": "square", "target": "/rec/square.mp4", "width": 1080,
                           "height": 1080, "fps": 30, "bitrate_kbps": 2000}]}
    path = tmp_path / "m.json"
    path.write_text(_json.dumps(doc))
    FakeMixer.instances.clear()
    app = build_application(GraphOptions(config=str(path), janus_output=True,
                                         dmabuf_socket_dir=str(tmp_path)), api=fake_api())
    nodes = {n.parameters.get("name"): n.parameters for n in app.avp.nodes}

    # The canvas-size rendition reads the program; the other size goes through the transform.
    assert nodes["split_renditions"]["dst"] == ["program_rendition_program", "program_transform"]
    assert nodes["scale_program"]["graph"] == Color().setparams   # SDR canvas to SDR output: tags only
    assert "defer_preliminary_init" not in nodes["scale_program"]
    transform = nodes["transform_renditions"]
    assert transform == {
        "type": "cuda_transform", "name": "transform_renditions", "src": "program_transform",
        "dst": ["program_sized_square"], "hwaccel": "mixer_gpu", "group": "output", "on_error": "panic",
        "outputs": [{"dst": ["program_sized_square"], "width": 1080, "height": 1080, "sw_format": "nv12",
                     "drop": True, "layers": [{"dst_x": 0, "dst_y": 0, "dst_w": 1080, "dst_h": 1080}]}]}
    # Colour follows the transform, on the smaller picture; the filter no longer scales.
    square = nodes["scale_square"]
    assert (square["src"], square["dst"], square["graph"]) == (
        "program_sized_square", "program_scaled_square", Color().setparams)
    assert square["defer_preliminary_init"] is True
    assert nodes["square_fps"]["src"] == "program_scaled_square"   # force_fps still makes the constant rate
    assert nodes["janus_encoder"]["options"]["preset"] == "p7"
    assert nodes["janus_encoder"]["options"]["profile"] == "baseline"
    assert nodes["janus_fps"]["fps"] == "30/1"
    assert FakeMixer.instances[-1].parameters["fps"] == (30, 1)


def _rendition_nodes(tmp_path, renditions, canvas=None):
    doc = {**CONFIG, "sources": CONFIG["sources"][:1], "scenes": CONFIG["scenes"][:1], "initial_scene": "full",
           "wipes": [], "canvas": canvas or CONFIG["canvas"], "renditions": renditions}
    path = tmp_path / "renditions.json"
    path.write_text(json.dumps(doc))
    app = build_application(GraphOptions(config=str(path), janus_output=True), api=fake_api())
    nodes = {n.parameters["name"]: n.parameters for n in app.avp.nodes}
    assert len(nodes) == len(app.avp.nodes)
    return nodes


def _geometry_filters(nodes):
    """filter_video graphs that scale or pad: geometry belongs to cuda_transform."""
    return [name for name, p in nodes.items() if p["type"] == "filter_video"
            and ("scale_cuda=w=" in p["graph"] or "pad_cuda" in p["graph"])]


def test_renditions_of_one_size_share_one_draw_and_replace_the_split(tmp_path):
    nodes = _rendition_nodes(tmp_path, [
        {"id": "low", "port": 5004, "width": 1280, "height": 720},
        {"id": "file", "target": "/rec/low.ts", "width": 1280, "height": 720},
        {"id": "tiny", "port": 5006, "width": 640, "height": 360}])
    # Every rendition is scaled, so the transform is the feed's only reader: no split.
    assert "split_renditions" not in nodes
    transform = nodes["transform_renditions"]
    assert transform["src"] == "program_measured"
    assert [(o["dst"], o["width"], o["height"]) for o in transform["outputs"]] == [
        (["program_sized_low", "program_sized_file"], 1280, 720), (["program_sized_tiny"], 640, 360)]
    assert all("fps" not in o for o in transform["outputs"])
    # What the graph manager orders the group by: every scale_<id> comes after the transform.
    assert transform["dst"] == ["program_sized_low", "program_sized_file", "program_sized_tiny"]
    assert [nodes[f"scale_{rid}"]["src"] for rid in ("low", "file", "tiny")] == [
        "program_sized_low", "program_sized_file", "program_sized_tiny"]
    assert not _geometry_filters(nodes)


def test_a_single_scaled_rendition_reads_the_feed_through_the_transform(tmp_path):
    nodes = _rendition_nodes(tmp_path, [{"id": "low", "port": 5004, "width": 1280, "height": 720}])
    assert "split_renditions" not in nodes
    assert nodes["transform_renditions"]["src"] == "program_measured"
    assert nodes["scale_low"]["src"] == "program_sized_low"
    assert nodes["janus_format"]["width"] == 1280 and nodes["janus_format"]["height"] == 720


def test_canvas_size_renditions_build_no_transform(tmp_path):
    nodes = _rendition_nodes(tmp_path, [{"id": "a", "port": 5004}, {"id": "b", "target": "/rec/b.ts"}])
    assert not [name for name, p in nodes.items() if p["type"] == "cuda_transform"]
    assert nodes["split_renditions"]["dst"] == ["program_rendition_a", "program_rendition_b"]
    assert all("defer_preliminary_init" not in nodes[name] for name in ("scale_a", "scale_b"))


def test_a_scaled_rendition_converts_color_after_the_transform(tmp_path):
    """HDR canvas, smaller SDR output: the transform scales in the canvas storage and the
    tone map then reads the smaller picture."""
    nodes = _rendition_nodes(
        tmp_path,
        [{"id": "hdr", "port": 5006, "codec": "hevc_nvenc", "profile": "main10"},
         {"id": "sdr", "port": 5004, "codec": "h264_nvenc", "color": "sdr", "tonemap": "mobius",
          "tonemap_param": 0.9, "width": 1280, "height": 720}],
        canvas={"width": 1920, "height": 1080, "fps": 60, "working_format": "p210le", "color": "hlg"})
    assert nodes["split_renditions"]["dst"] == ["program_rendition_hdr", "program_transform"]
    assert nodes["transform_renditions"]["outputs"] == [
        {"dst": ["program_sized_sdr"], "width": 1280, "height": 720, "sw_format": "p210le",
         "drop": True, "layers": [{"dst_x": 0, "dst_y": 0, "dst_w": 1280, "dst_h": 720}]}]
    sdr = nodes["scale_sdr"]
    assert sdr["src"] == "program_sized_sdr"
    assert sdr["graph"].startswith(Color("hlg").setparams + ",tonemap_cuda=transfer_in=auto:transfer_out=sdr:format=nv12")
    # Storage changes are colour-path work and stay in the filter.
    assert nodes["scale_hdr"]["graph"] == Color("hlg").setparams + ",scale_cuda=format=p010le"
    assert nodes["janus_sdr_format"]["width"] == 1280 and nodes["janus_sdr_format"]["real_pixel_format"] == "nv12"
    assert not _geometry_filters(nodes)


def test_clean_and_dirty_feeds_scale_through_their_own_transform(tmp_path, monkeypatch):
    low = {"width": 1280, "height": 720}
    _, nodes = _dsk_app(tmp_path, monkeypatch, [
        {"id": "sdr", "port": 5004, **low}, {"id": "full", "port": 5006},
        {"id": "sdr_clean", "port": 5010, "feed": "clean", **low}])
    assert nodes["split_renditions"]["dst"] == ["program_rendition_full", "program_transform"]
    assert nodes["transform_renditions"]["src"] == "program_transform"
    # The clean feed has one reader, the transform, which reads it directly.
    assert "split_renditions_clean" not in nodes
    clean = nodes["transform_renditions_clean"]
    assert clean["src"] == "program_clean" and clean["outputs"][0]["dst"] == ["program_sized_sdr_clean"]
    assert nodes["scale_sdr_clean"]["src"] == "program_sized_sdr_clean"


def _waits_for(nodes, edge):
    """Whether a node that others depend on waits for room in *edge*; False when the frame is dropped."""
    def writes(p):
        dst = p.get("dst") or []
        return edge in ([dst] if isinstance(dst, str) else dst)
    producer = next(p for p in nodes.values() if writes(p))
    if producer["type"] == "split":
        drop = producer.get("drop", False)
        return not (drop is True or (drop is not False and edge in drop))
    if producer["type"] == "cuda_transform":
        return not next(o for o in producer["outputs"] if edge in o["dst"]).get("drop", False)
    if producer["type"] == "one_to_many":
        return not producer.get("drop", False)
    # mixer_delivery waits, and holds back nothing else: only program_fps writes for it, and a
    # force_fps drops the frame a full edge has no room for (force_fps.cpp).
    assert producer["type"] == "mixer_delivery", producer
    assert nodes["program_fps"]["type"] == "force_fps" and nodes["program_fps"]["dst"] == producer["src"]
    return False


def _edges_a_stopped_rendition_fills(nodes, ids):
    """The edge each rendition's first node reads, and the one a shared transform reads."""
    edges = [nodes[f"scale_{rid}"]["src"] for rid in ids]
    return edges + [p["src"] for name, p in nodes.items() if (name or "").startswith("transform_renditions")]


def test_no_node_waits_for_a_record_or_janus_rendition(tmp_path):
    """Stopping a rendition's nodes leaves its edge full. Whatever writes that edge must drop the
    frame: a writer that waits holds back the program and every other rendition with it."""
    canvas_size = [{"id": "air", "port": 5004}, {"id": "rec", "target": "/rec/air.ts"}]
    scaled = [{"id": "low", "port": 5006, "width": 1280, "height": 720},
              {"id": "low_rec", "target": "/rec/low.ts", "width": 1280, "height": 720},
              {"id": "tiny", "target": "/rec/tiny.ts", "width": 640, "height": 360}]
    for renditions in (canvas_size, canvas_size + scaled, scaled, canvas_size[:1], scaled[:1]):
        nodes = _rendition_nodes(tmp_path, renditions)
        edges = _edges_a_stopped_rendition_fills(nodes, [r["id"] for r in renditions])
        assert [edge for edge in edges if _waits_for(nodes, edge)] == [], renditions
    nodes = _rendition_nodes(tmp_path, canvas_size + scaled)
    assert nodes["split_renditions"]["drop"] is True
    assert [o.get("drop") for o in nodes["transform_renditions"]["outputs"]] == [True, True]


@pytest.mark.parametrize("clean", [
    [{"id": "clean", "port": 5010, "feed": "clean"}],
    [{"id": "clean", "port": 5010, "feed": "clean", "width": 1280, "height": 720}],
    [{"id": "clean", "port": 5010, "feed": "clean"}, {"id": "clean_rec", "target": "/rec/clean.ts", "feed": "clean"}],
])
def test_a_stopped_clean_rendition_does_not_hold_back_the_keyer(tmp_path, monkeypatch, clean):
    renditions = [{"id": "sdr", "port": 5004}, *clean]
    _, nodes = _dsk_app(tmp_path, monkeypatch, renditions)
    # The split that feeds the keyer drops for the clean feed only, and keeps both in their order.
    assert nodes["split_clean"]["dst"] == ["program_clean", "dsk_program"]
    assert nodes["split_clean"]["drop"] == ["program_clean"]
    assert _waits_for(nodes, "dsk_program") and not _waits_for(nodes, "program_clean")
    edges = _edges_a_stopped_rendition_fills(nodes, [r["id"] for r in renditions])
    assert [edge for edge in edges if _waits_for(nodes, edge)] == []


def test_a_rendition_may_not_ask_for_more_than_the_composer_renders():
    with pytest.raises(mc.ConfigError, match="exceeds the canvas rate"):
        mc.parse({**RENDITION_CONFIG,
                  "renditions": [{**RENDITION_CONFIG["renditions"][0], "fps": 60}]})
    with pytest.raises(mc.ConfigError, match="is 9:16, not 16:9"):
        mc.parse({**RENDITION_CONFIG,
                  "renditions": [{**RENDITION_CONFIG["renditions"][0], "aspect": "16:9"}]})
    cfg = mc.parse(RENDITION_CONFIG)
    assert cfg.renditions[0].aspect == "9:16" and cfg.renditions[0].fps == 30


@pytest.mark.parametrize("size", [{"width": 853, "height": 480}, {"width": 854, "height": 481}])
def test_a_scaled_rendition_needs_an_even_size(size):
    # cuda_transform places a picture on the chroma grid: an odd size would lose its last
    # column or row to black.
    with pytest.raises(mc.ConfigError, match="even"):
        mc.parse({**RENDITION_CONFIG, "renditions": [{"id": "program", "target": "janus", **size}]})
    # A rendition at the canvas size is not scaled, whatever the canvas size is.
    odd = {**RENDITION_CONFIG, "canvas": {"width": 1081, "height": 1920, "fps": 30},
           "renditions": [{"id": "program", "target": "janus"}]}
    assert mc.parse(odd).renditions[0].width == 1081


@pytest.mark.parametrize("sdr_codec,sdr_profile", [("h264_nvenc", "baseline"), ("hevc_nvenc", "main")])
def test_hdr_and_sdr_janus_renditions_have_independent_feedback(tmp_path, sdr_codec, sdr_profile):
    doc = {**CONFIG, "sources": CONFIG["sources"][:1], "scenes": CONFIG["scenes"][:1],
           "initial_scene": "full", "wipes": [],
           "canvas": {"width": 1920, "height": 1080, "fps": 60, "working_format": "p010le",
                      "color": "hlg"},
           "renditions": [
               {"id": "hdr", "target": "janus", "port": 5006, "codec": "hevc_nvenc", "profile": "main10"},
               {"id": "sdr", "target": "janus", "port": 5004, "codec": sdr_codec,
                "profile": sdr_profile, "color": "sdr", "tonemap": "mobius", "tonemap_param": 0.9}]}
    path = tmp_path / "dual.json"
    path.write_text(json.dumps(doc))
    app = build_application(GraphOptions(config=str(path), janus_output=True), api=fake_api())
    nodes = {n.parameters["name"]: n.parameters for n in app.avp.nodes}
    assert len(nodes) == len(app.avp.nodes)
    assert nodes["janus_encoder"]["options"]["profile"] == "main10"
    assert nodes["janus_sdr_encoder"]["options"]["profile"] == sdr_profile
    assert nodes["janus_sdr_encoder"]["codec"] == sdr_codec
    settings = mixer_config.parse(doc).settings()
    assert [(o["rendition"], o["color"], o["mountpoint"]) for o in settings["program_outputs"]] == [
        ("hdr", "hdr", 2), ("sdr", "sdr", 1)]
    assert nodes["janus_sdr_encoder"]["options"]["color_trc"] == "bt709"
    assert nodes["janus_sdr_format"]["real_pixel_format"] == "nv12"
    assert "tonemap_cuda=transfer_in=auto:transfer_out=sdr" in nodes["scale_sdr"]["graph"]
    assert ":tonemap=mobius:sdr_white=203:hdr_peak=1000:desat=0:param=0.9" in nodes["scale_sdr"]["graph"]
    assert ":5006?" in nodes["janus_rtp_output"]["url"]
    assert ":5004?" in nodes["janus_sdr_rtp_output"]["url"]
    feedback = app.rtcp_feedback_listener
    feedback.start()
    assert all(listener.started for listener in feedback.listeners)
    for listener in feedback.listeners:
        listener.parameters["on_keyframe_request"](None)
    assert app.avp.commands[-2:] == [
        "node.object.set janus_force_keyframe trigger true",
        "node.object.set janus_sdr_force_keyframe trigger true"]
    feedback.stop()
    assert not any(listener.started for listener in feedback.listeners)


FLOW = "5fbec3b1-1b0f-417d-9059-8b94a47197ed"


@pytest.mark.parametrize("raw", [{"kind": "v210", "path": "/media/gen.v210"},
                                 {"kind": "mxl", "url": "/dev/shm/mxl", "flow": FLOW}])
def test_v210_sources_keep_422_through_a_p210_canvas(tmp_path, raw):
    """NVDEC only yields 4:2:0; generated v210 content and MXL flows are the 4:2:2 path. It must
    reach the P210 canvas untouched and be subsampled once, at the encoder; MXL out keeps 4:2:2.
    The file is read by the filter chain, the flow by the native reader (the default)."""
    doc = {**CONFIG, "wipes": [], "initial_scene": "full",
           "sources": [{"id": "gen", **raw, "width": 1920, "height": 1080, "color": "hlg"}, CONFIG["sources"][0]],
           "scenes": [{"id": "full", "items": [
               {"source": "gen", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}},
               {"source": "cam", "dst": {"x": 0, "y": 0, "w": 960, "h": 540}}]}],
           "canvas": {"width": 1920, "height": 1080, "fps": 60, "working_format": "p210le", "color": "hlg"},
           "renditions": [{"id": "hdr", "target": "janus"},
                          {"id": "sdr", "target": "/rec/sdr.mp4", "codec": "h264_nvenc", "tonemap": "hable"},
                          {"id": "flow", "target": "mxl", "url": "/dev/shm/mxl", "flow": FLOW, "codec": "h264_nvenc"}]}
    path = tmp_path / "gen.json"
    path.write_text(json.dumps(doc))
    FakeMixer.instances.clear()
    app = build_application(GraphOptions(config=str(path), janus_output=True), api=fake_api())
    nodes = {n.parameters["name"]: n.parameters for n in app.avp.nodes}
    sources = dict(FakeMixer.instances[-1].sources)
    if raw["kind"] == "mxl":
        # One node unpacks into the canvas's storage and stamps the tags; a recreated flow restarts it.
        assert "unpack_0" not in nodes and nodes["input_0"]["type"] == "raw_video_file_cuda"
        assert {k: nodes["input_0"][k] for k in ("url", "pixel_format", "storage", "frame_color", "auto_restart")} == {
            "url": f"mxl:///dev/shm/mxl?id={FLOW}", "pixel_format": "v210", "storage": "p210le",
            "frame_color": Color("hlg").tags, "auto_restart": "group"}
    else:
        assert nodes["unpack_0"]["type"] == "filter_video"
        assert "hwupload_cuda=v210_width=1920" in nodes["unpack_0"]["graph"]
        assert "color_trc=arib-std-b67" in nodes["unpack_0"]["graph"]
        # Gray rows of the 5120-byte v210 stride.
        assert nodes["decode_0"]["codec"] == "rawvideo"
        assert nodes["decode_0"]["options"] == {"video_size": "5120x1080", "pixel_format": "gray"}
    assert sources["gen"]["pixel_format"] == "p210le" and sources["gen"]["color"] == Color("hlg")
    assert sources["gen"]["color_tagged"] is True
    # MXL out: the canvas colour and storage need no conversion; packed on the GPU, no encoder.
    assert nodes["scale_flow"]["graph"] == Color("hlg").setparams
    assert [nodes[f"flow_{n}"]["type"] for n in ("fps", "pack", "mux", "output")] == [
        "force_fps", "cuda_to_v210", "mux", "output"]
    assert {k: nodes["flow_pack"][k] for k in ("src", "dst", "width", "height", "fps")} == {
        "src": "flow_fps", "dst": "flow_encoded", "width": 1920, "height": 1080, "fps": "60/1"}
    assert {k: nodes["flow_output"][k] for k in ("url", "format", "options")} == {
        "url": "/dev/shm/mxl", "format": "mxl", "options": {"video_flow_id": FLOW}}
    assert [e["codec"] for e in json.loads(app.avp.commands_registered["mixer.settings"](""))["encode_by_codec"]] == [
        "h264", "hevc"]   # NVENC sessions only
    assert sources["cam"]["pixel_format"] is None and sources["cam"]["color"] is None   # NVDEC, tags from the frames
    # HDR out: one chroma subsample to P010 for NVENC, no tone-map pass.
    assert nodes["scale_hdr"]["graph"] == Color("hlg").setparams + ",scale_cuda=format=p010le"
    assert nodes["janus_format"]["real_pixel_format"] == "p010le"
    assert nodes["scale_sdr"]["graph"].startswith(Color("hlg").setparams + ",tonemap_cuda=transfer_in=auto:transfer_out=sdr:format=nv12")


def test_cli_inputs_declare_browser_rgb_and_optional_file_color(tmp_path):
    (tmp_path / "page_00.sock").touch()
    FakeMixer.instances.clear()
    build_application(GraphOptions(inputs=("camera.mp4", "dmabuf://page_00"), output="program.ts",
                                   dmabuf_socket_dir=str(tmp_path), input_color="hlg"), api=fake_api())
    sources = dict(FakeMixer.instances[-1].sources)
    assert sources["source_0"]["color"] == "hlg" and not sources["source_0"]["packed_rgb"]
    assert sources["source_1"]["color"] == "sdr" and sources["source_1"]["packed_rgb"]
    FakeMixer.instances.clear()
    build_application(GraphOptions(inputs=("camera.mp4",), output="program.ts"), api=fake_api())
    assert dict(FakeMixer.instances[-1].sources)["source_0"]["color"] is None   # frame tags decide
    with pytest.raises(ValueError, match="input-color"):
        GraphOptions(inputs=("a.mp4",), output="o.ts", input_color="rec2020").validate()


@pytest.mark.parametrize("input_count", (32, 33))
@pytest.mark.parametrize("color", ("", "sdr", "hlg", "pq"))
def test_cli_input_color_survives_routing_threshold(input_count, color):
    app = build_application(GraphOptions(inputs=tuple(f"camera-{i}.mp4" for i in range(input_count)),
                                         output="program.ts", input_color=color), api=fake_api())
    sources = app.mixer.routed_sources if app.routed_inputs else app.mixer.sources
    assert app.routed_inputs == (input_count > 32)
    assert all(params["color"] == (color or None) for _, params in sources)


@pytest.mark.parametrize("wipe_color", ("", "sdr"))
def test_cli_wipe_color_reaches_builder(wipe_color):
    argv = ["--input", "camera.mp4", "--output", "program.ts", "--wipe-file", "wipe.mov"]
    if wipe_color:
        argv += ["--wipe-color", wipe_color]
    app = build_application(parse_args(argv), api=fake_api())
    assert app.mixer.parameters["wipe_color"] == (wipe_color or None)
    with pytest.raises(ValueError, match="HDR alpha"):
        GraphOptions(inputs=("camera.mp4",), output="program.ts", wipe_color="hlg").validate()


def test_cli_wipe_color_overrides_config(tmp_path):
    doc = {**CONFIG, "sources": CONFIG["sources"][:1], "scenes": CONFIG["scenes"][:1],
           "initial_scene": "full", "wipe_color": "hlg"}
    path = tmp_path / "mixer.json"
    path.write_text(json.dumps(doc))
    app = build_application(GraphOptions(config=str(path), output="program.ts", wipe_color="sdr"), api=fake_api())
    assert app.mixer.parameters["wipe_color"] == "sdr"


def test_pq_renditions_carry_hdr10_static_metadata(tmp_path):
    doc = {**CONFIG, "sources": CONFIG["sources"][:1], "scenes": CONFIG["scenes"][:1], "wipes": [],
           "initial_scene": "full",
           "canvas": {"width": 1920, "height": 1080, "fps": 60, "working_format": "p010le", "color": "hlg"},
           "renditions": [
               {"id": "pq", "target": "janus", "codec": "hevc_nvenc", "color": "pq", "max_fall": 300},
               {"id": "hlg", "target": "/rec/hlg.ts", "codec": "hevc_nvenc"},
               {"id": "pqfile", "target": "/rec/pq.ts", "codec": "hevc_nvenc", "color": "pq", "tonemap_peak": 40}]}
    path = tmp_path / "pq.json"
    path.write_text(json.dumps(doc))
    app = build_application(GraphOptions(config=str(path), janus_output=True), api=fake_api())
    nodes = {n.parameters["name"]: n.parameters for n in app.avp.nodes}
    md = nodes["janus_encoder"]["hdr_metadata"]
    assert md["primaries"][0] == [0.708, 0.292] and md["white_point"] == [0.3127, 0.3290]   # BT.2020 / D65
    assert (md["max_luminance"], md["min_luminance"], md["max_cll"], md["max_fall"]) == (1000, 0.0001, 1000, 300)
    assert nodes["janus_encoder"]["options"]["color_trc"] == "smpte2084"
    assert "hdr_metadata" not in nodes["hlg_encoder"]            # HLG signals nothing static
    assert nodes["pqfile_encoder"]["hdr_metadata"]["max_luminance"] == 4000
    assert nodes["pqfile_encoder"]["hdr_metadata"]["max_fall"] == 1600
    with pytest.raises(mixer_config.ConfigError, match="max_fall"):
        mixer_config.parse({**doc, "renditions": [{"id": "x", "codec": "hevc_nvenc", "color": "pq", "max_fall": 5000}]})
    with pytest.raises(mixer_config.ConfigError, match="wipe_color"):
        mixer_config.parse({**CONFIG, "wipe_color": "rec2020"})


def test_hdr_example_config_parses_and_builds(tmp_path, monkeypatch):
    """The shipped HDR example must stay valid: P210 HLG canvas, v210 + video + browser sources,
    HLG Janus, mobius SDR Janus and a PQ archive with HDR10 metadata."""
    path = Path(__file__).resolve().parents[2] / "demos/mixer/config.example.hdr.json"
    cfg = mixer_config.parse(json.loads(path.read_text()))
    assert cfg.working_format == "p210le" and cfg.out_color == Color("hlg")
    assert [r.id for r in cfg.renditions] == ["hdr", "sdr", "archive"]
    (tmp_path / "page.sock").touch()
    from pyplumber.mixer import dmabuf_inputs
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    FakeMixer.instances.clear()
    app = build_application(GraphOptions(config=str(path), janus_output=True, dmabuf_socket_dir=str(tmp_path)),
                            api=fake_api())
    nodes = {n.parameters.get("name"): n.parameters for n in app.avp.nodes}
    assert "hwupload_cuda=v210_width=1920" in nodes["unpack_0"]["graph"]
    assert nodes["scale_hdr"]["graph"] == Color("hlg").setparams + ",scale_cuda=format=p010le"
    assert ":tonemap=mobius:" in nodes["scale_sdr"]["graph"] and ":param=0.9" in nodes["scale_sdr"]["graph"]
    assert nodes["archive_encoder"]["hdr_metadata"]["max_cll"] == 1000
    assert nodes["archive_encoder"]["options"]["color_trc"] == "smpte2084"


def test_generated_hdr_show_has_hdr_and_sdr_renditions():
    import pyplumber.mixer.tools.make_config as make_config
    import io
    import contextlib
    args = ["--canvas", "1920x1080", "--fps", "60", "--color", "hlg", "--working-format", "p210le",
            "--program-port", "5006", "--sdr-port", "5004", "movie=/m/hdr.mp4", "clip=/m/hlg.mp4:hlg", "pat=/f/p.v210@1920x1080:hlg",
            "bunny=/m/bunny.mp4:sdr", "page=https://example.org/a@1920x1080"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        make_config.main(args)
    doc = json.loads(out.getvalue())
    cfg = mixer_config.parse(doc)
    assert cfg.working_format == "p210le" and cfg.out_color == Color("hlg")
    assert doc["canvas"]["color"] == "hlg"
    program, sdr = doc["renditions"]
    assert (program["codec"], program["profile"]) == ("hevc_nvenc", "main10") and "tonemap" not in program
    assert program["port"] == 5006
    assert (sdr["codec"], sdr["port"], sdr["tonemap"], sdr["tonemap_param"]) == ("h264_nvenc", 5004, "mobius", 0.9)
    kinds = {s["id"]: (s["kind"], s.get("color")) for s in doc["sources"]}
    assert kinds == {"movie": ("video", None), "clip": ("video", "hlg"), "pat": ("v210", "hlg"),
                     "bunny": ("video", "sdr"), "page": ("browser", "sdr")}
    assert next(s for s in doc["sources"] if s["id"] == "pat")["width"] == 1920
    with pytest.raises(SystemExit, match="v210 clips need"):
        make_config.source_spec("raw=/f/p.v210@1920x1080")
    with pytest.raises(SystemExit, match="--sdr-port needs"):
        make_config.main(["--sdr-port", "5004", "clip=/m/c.mp4"])
    with pytest.raises(SystemExit, match="distinct RTP/RTCP port pairs"):
        make_config.generate(["--color", "hlg", "--working-format", "p210le",
                              "--sdr-port", "5004", "clip=/m/c.mp4"])


def test_generated_ten_bit_sdr_show_uses_hevc_profile():
    from pyplumber.mixer.tools.make_config import generate
    doc = generate(["--working-format", "p210le", "clip=/media/clip.mp4:sdr"])
    rendition = doc["renditions"][0]
    assert (rendition["codec"], rendition["profile"]) == ("hevc_nvenc", "main10")
    assert mixer_config.parse(doc).out_color == Color("sdr")


def test_canvas_input_poll_reaches_the_builder(tmp_path, monkeypatch):
    from pyplumber.mixer import dmabuf_inputs
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    (tmp_path / "page.sock").touch()
    doc = {**CONFIG, "canvas": {**CONFIG["canvas"], "input_poll_ms": 8}}
    assert mixer_config.parse(doc).input_poll_ms == 8
    assert mixer_config.parse(CONFIG).input_poll_ms is None
    for bad in (-1, 2.5, "often", True):
        with pytest.raises(mixer_config.ConfigError, match="input_poll_ms"):
            mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "input_poll_ms": bad}})
    path = tmp_path / "show.json"
    path.write_text(json.dumps(doc))
    FakeMixer.instances.clear()
    build_application(GraphOptions(config=str(path), janus_output=True, dmabuf_socket_dir=str(tmp_path)),
                      api=fake_api())
    assert FakeMixer.instances[-1].parameters["input_poll_ms"] == 8


def test_aux_input_poll_ms_parses_and_validates():
    assert mixer_config.parse(CONFIG).aux_input_poll_ms is None
    doc = {**CONFIG, "canvas": {**CONFIG["canvas"], "aux_input_poll_ms": 8}}
    assert mixer_config.parse(doc).aux_input_poll_ms == 8
    for bad in (-1, 8.0, "8", True):
        with pytest.raises(mixer_config.ConfigError):
            mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "aux_input_poll_ms": bad}})


def test_canvas_latency_reaches_the_builder_unless_the_cli_overrides_it(tmp_path, monkeypatch):
    from pyplumber.mixer import dmabuf_inputs
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    (tmp_path / "page.sock").touch()
    doc = {**CONFIG, "canvas": {**CONFIG["canvas"], "latency_ms": 50}}
    assert mixer_config.parse(doc).latency_ms == 50.0
    assert mixer_config.parse(CONFIG).latency_ms is None
    with pytest.raises(mixer_config.ConfigError, match="six frames"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "fps": 60, "latency_ms": 100}})
    with pytest.raises(mixer_config.ConfigError, match="latency_ms"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "latency_ms": "soon"}})
    path = tmp_path / "show.json"
    path.write_text(json.dumps(doc))
    FakeMixer.instances.clear()
    build_application(GraphOptions(config=str(path), janus_output=True, dmabuf_socket_dir=str(tmp_path)),
                      api=fake_api())
    assert FakeMixer.instances[-1].parameters["latency_ms"] == 50.0
    FakeMixer.instances.clear()
    build_application(GraphOptions(config=str(path), janus_output=True, dmabuf_socket_dir=str(tmp_path),
                                   mixer_latency_ms=20.0), api=fake_api())
    assert FakeMixer.instances[-1].parameters["latency_ms"] == 20.0


@pytest.mark.parametrize("count", [33, 45, 64, 65, 96, 128, 129, 150, 192, 193, 194, 255, 256, 257])
def test_source_mask_capacity(count):
    sources = [{"id": f"s{i}", "kind": "video", "path": f"/m/{i}.mp4", "width": 16, "height": 16} for i in range(count)]
    doc = {**CONFIG, "initial_scene": "s", "sources": sources, "scenes": [{"id": "s", "items": [{"source": "s0", "dst": {"x": 0, "y": 0, "w": 16, "h": 16}}]}]}
    if count > mixer_config.MAX_SOURCES:
        with pytest.raises(mixer_config.ConfigError, match=f"at most {mixer_config.MAX_SOURCES} sources"):
            mixer_config.parse(doc)
    else:
        assert len(mixer_config.parse(doc).sources) == count


def test_mobius_knee_must_leave_shoulder_room():
    doc = {**CONFIG, "renditions": [{"id": "sdr", "codec": "h264_nvenc", "tonemap": "mobius", "tonemap_param": 1.0}]}
    with pytest.raises(mixer_config.ConfigError, match="below 1.0"):
        mixer_config.parse(doc)


@pytest.mark.parametrize("fmt", ["yuv420p", "yuv444p10le", "yuv422p10le"])
def test_planar_working_formats_are_rejected_up_front(fmt):
    # The compositor cannot promote 8-bit sources or draw the RGBA wipe onto planar canvases.
    with pytest.raises(ValueError, match="working-format"):
        GraphOptions(inputs=("a.mp4",), output="o.ts", working_format=fmt).validate()
    with pytest.raises(mixer_config.ConfigError, match="working_format"):
        mixer_config.parse({**CONFIG, "canvas": {**CONFIG["canvas"], "working_format": fmt}})


def test_fractional_janus_rate_uses_one_second_gop():
    from pyplumber.mixer.janus import JanusVideoConfig, build_janus_output
    avp = FakeAvp()
    build_janus_output(avp, fake_api(), "program", JanusVideoConfig(keyframe_interval_sec=1), fps=60000, fps_den=1001,
                       width=1920, height=1080)
    nodes = {n.parameters["name"]: n.parameters for n in avp.nodes}
    assert nodes["janus_fps"]["fps"] == "60000/1001"
    assert nodes["janus_encoder"]["options"]["g"] == 60


def test_control_section_carries_the_defaults_the_surfaces_start_from():
    import copy
    doc = copy.deepcopy(CONFIG)
    del doc["control"]
    del doc["canvas"]["fps"]
    cfg = mc.parse(doc)
    # An undeclared canvas rate is 30, and a pick cuts directly to program.
    assert (cfg.fps, cfg.direct, cfg.fade_seconds, cfg.transition) == (30, True, 0.5, "cut")
    assert cfg.settings()["transition"] == "cut"
    assert cfg.fade_curve == cfg.settings()["fade_curve"] == "linear"
    assert cfg.fade_color is cfg.settings()["fade_color"] is None   # a fade mixes unless the show picks a dip
    chosen = mc.parse({**doc, "control": {"transition": "wipe", "fade_seconds": 1.5, "direct": False,
                                          "fade_curve": "ease-in-out", "fade_color": "#FFFFFF"}})
    assert (chosen.transition, chosen.fade_seconds, chosen.direct) == ("wipe", 1.5, False)
    assert chosen.settings()["fade_curve"] == "ease-in-out"
    assert chosen.settings()["fade_color"] == "#ffffff"
    for bad in ("smooth", "", None, 1):
        with pytest.raises(mc.ConfigError, match="control.fade_curve must be one of linear, ease-in"):
            mc.parse({**doc, "control": {"fade_curve": bad}})
    for bad in ("black", "#fff", "#00000080", "000000", 0):
        with pytest.raises(mc.ConfigError, match="control.fade_color must be a #RRGGBB colour or null"):
            mc.parse({**doc, "control": {"fade_color": bad}})
    with pytest.raises(mc.ConfigError, match="control.transition must be"):
        mc.parse({**doc, "control": {"transition": "dissolve"}})
    with pytest.raises(mc.ConfigError, match="needs a wipe library"):
        mc.parse({**{k: v for k, v in doc.items() if k != "wipes"}, "control": {"transition": "wipe"}})
    with pytest.raises(mc.ConfigError, match="fade_seconds must be positive"):
        mc.parse({**doc, "control": {"fade_seconds": 0}})


def test_generated_grids_show_every_distinct_source_before_any_repeat():
    import pyplumber.mixer.tools.make_config as make_config
    import io
    import contextlib
    args = [f"clip{i}=/media/clip{i}.mp4" for i in range(4)] + ["dup=/media/clip0.mp4"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        make_config.main(args)
    doc = json.loads(out.getvalue())
    assert [s["id"] for s in doc["sources"]] == ["clip0", "clip1", "clip2", "clip3"]
    four_box = next(s for s in doc["scenes"] if s["id"] == "grid_4_page_0")
    assert [i["source"] for i in four_box["items"]] == ["clip0", "clip1", "clip2", "clip3"]
    assert doc["canvas"]["fps"] == 30 and doc["control"]["transition"] == "cut"
    assert doc["renditions"][0]["bitrate_kbps"] == 2700 and doc["renditions"][0]["aspect"] == "9:16"


@pytest.mark.parametrize("override,expected", [(None, 384), (512, 512)])
def test_compositor_layer_budget_json_and_cli(tmp_path, monkeypatch, override, expected):
    from pyplumber.mixer import dmabuf_inputs
    (tmp_path / "page.sock").touch()
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    path = tmp_path / "show.json"
    path.write_text(json.dumps({**CONFIG, "max_compositor_layers": 384}))
    args = ["--config", str(path), "--output", "p.mp4", "--dmabuf-socket-dir", str(tmp_path)]
    if override is not None:
        args += ["--max-compositor-layers", str(override)]
    build_application(parse_args(args), api=fake_api())
    assert FakeMixer.instances[-1].parameters["max_compositor_layers"] == expected


@pytest.mark.parametrize("value", [0, -1, True, 1.5, "512", 2**31])
def test_invalid_compositor_layer_budget(value):
    with pytest.raises(mixer_config.ConfigError, match="max_compositor_layers"):
        mixer_config.parse({**CONFIG, "max_compositor_layers": value})


DSK_KEYS = {"keys": [{"id": "bug", "source": "page", "dst": {"x": 1700, "y": 40, "w": 160, "h": 90}, "on": True},
                     {"id": "strap", "source": "page"}]}


def _dsk_app(tmp_path, monkeypatch, renditions, canvas=CONFIG["canvas"], dsk=DSK_KEYS):
    from pyplumber.mixer import dmabuf_inputs
    (tmp_path / "page.sock").touch()
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    path = tmp_path / "show.json"
    path.write_text(json.dumps({**CONFIG, "canvas": canvas, "dsk": dsk, "renditions": renditions}))
    FakeMixer.instances.clear()
    app = build_application(GraphOptions(config=str(path), janus_output=True, dmabuf_socket_dir=str(tmp_path)),
                            api=fake_api())
    return app, {n.parameters.get("name"): n.parameters for n in app.avp.nodes}


def test_dsk_keys_the_program_after_the_mixer_with_one_small_program_clocked_pass(tmp_path, monkeypatch):
    app, nodes = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    keyer = nodes["dsk_comp"]
    assert keyer["type"] == "mixer_keyer"
    # One input per source of the keyer's pool (here the page both keys share), then the fade
    # to black: nothing feeds it; the keyer holds a black frame there.
    assert keyer["src"] == ["mixer_final_out", "dsk_src_0", "dsk_ftb"]
    assert keyer["subscriptions"] == ["", "dsk_src_0", ""]
    assert keyer["ftb_input"] == 2 and keyer["ftb_layer"] == 3 and keyer["mixer"] == "mixer"
    assert keyer["key_sources"] == [1, 1]   # both keys draw the page's one input
    assert [(edge, size) for edge, size in app.avp.edges.plans if edge.startswith("dsk_")] == [("dsk_src_0", 2)]
    assert keyer["clock_input"] == 0 and "latency_ms" not in keyer
    assert keyer["max_layers"] == 4 and keyer["metadata_key"] == "dsk_layers_v1"
    assert keyer["layers"][3] == {"input": 2, "dst_x": 0, "dst_y": 0, "dst_w": 1920, "dst_h": 1080, "z": 3, "blend": True}
    assert keyer["layers"][0] == {"dst_x": 0, "dst_y": 0, "dst_w": 1920, "dst_h": 1080}
    assert keyer["layers"][1] == {"input": 1, "dst_x": 1700, "dst_y": 40, "dst_w": 160, "dst_h": 90, "z": 1, "blend": True,
                                  "fit": "stretch"}
    assert keyer["layers"][2]["dst_w"] == 1920 and keyer["layers"][2]["blend"] is True
    assert keyer["active_inputs"] == 0b011   # program plus the key declared on (mask bits are layers)
    assert FakeMixer.instances[-1].aux_routes == [("page", "dsk_src_0")]
    # Keys need their alpha even when no scene blends the page.
    assert nodes["input_1_to_cuda"]["drop_alpha"] is False
    # No clean rendition: no split, the only encoder reads the keyed program.
    assert "split_clean" not in nodes
    assert nodes["scale_sdr"]["src"] == "program_measured"


def test_dsk_composes_every_key_within_its_rectangle(tmp_path, monkeypatch):
    _, nodes = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    assert nodes["dsk_comp"]["bounded_keys"] is True and nodes["dsk_comp"]["max_viewports"] == 3
    # The old per-key opt-in is accepted and changes nothing.
    keys = [{**key, "bounded": i == 1} for i, key in enumerate(DSK_KEYS["keys"])]
    _, nodes = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}], dsk={**DSK_KEYS, "keys": keys})
    assert nodes["dsk_comp"]["bounded_keys"] is True


def test_dsk_clean_and_dirty_renditions_each_keep_sdr_and_hdr(tmp_path, monkeypatch):
    renditions = [{"id": "sdr", "port": 5004, "codec": "h264_nvenc"}, {"id": "hdr", "port": 5006, "codec": "hevc_nvenc"},
                  {"id": "sdr_clean", "port": 5010, "codec": "h264_nvenc", "feed": "clean"},
                  {"id": "hdr_clean", "port": 5012, "codec": "hevc_nvenc", "feed": "clean"}]
    hlg = {**CONFIG["canvas"], "working_format": "p210le", "color": "hlg"}
    app, nodes = _dsk_app(tmp_path, monkeypatch, renditions, canvas=hlg)
    assert nodes["split_clean"]["src"] == "mixer_final_out"
    assert nodes["split_clean"]["dst"] == ["program_clean", "dsk_program"]
    assert nodes["dsk_comp"]["src"][0] == "dsk_program"
    assert nodes["split_renditions"]["src"] == "program_measured"
    assert nodes["split_renditions_clean"]["src"] == "program_clean"
    assert nodes["scale_hdr_clean"]["src"] == "program_rendition_hdr_clean"
    settings = json.loads(app.avp.commands_registered["mixer.settings"](""))
    assert settings["dsk_keys"] == [{"id": "bug", "source": "page"}, {"id": "strap", "source": "page"}]
    assert settings["preview_codecs"] == ["h264", "h265"]
    assert [(o["bus"], o["label"], o["port"]) for o in settings["preview_outputs"]] == [
        ("clean_sdr_clean", "Program clean · SDR", 5010), ("clean_hdr_clean", "Program clean · HDR", 5012)]


KEYFRAME = "node.object.set janus_force_keyframe trigger true"


def test_dsk_command_cuts_keys_on_and_off(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    handler = app.avp.commands_registered["mixer.dsk"]
    assert json.loads(handler(json.dumps({"key": "strap", "on": True, "fade_seconds": 0}))) == [
        {"id": "bug", "source": "page", "on": True, "rate": None, "all_rate": 0.4},
        {"id": "strap", "source": "page", "on": True, "rate": None, "all_rate": 0.4}]
    # A cut is exactly the pre-fade command, and asks the preview encoder for a keyframe like an M/E cut.
    assert app.avp.commands[-2:] == ["node.object.set dsk_comp active_inputs 7", KEYFRAME]
    handler(json.dumps({"key": "bug", "on": False, "fade_seconds": 0}))
    assert app.avp.commands[-2:] == ["node.object.set dsk_comp active_inputs 5", KEYFRAME]
    # A key that is already off changes nothing on screen: no keyframe.
    count = len(app.avp.commands)
    handler(json.dumps({"key": "bug", "on": False, "fade_seconds": 0}))
    assert KEYFRAME not in app.avp.commands[count:]
    # Without fade_seconds a key change fades over the show default (0.4 s).
    handler(json.dumps({"key": "bug", "on": True}))
    assert app.avp.commands[-1] == 'node.object.set dsk_comp fade_inputs {"active_inputs": 7, "duration_ms": 400, "curve": "linear"}'
    with pytest.raises(mixer_config.ConfigError):
        handler(json.dumps({"key": "nope", "on": True}))


def test_each_key_takes_its_own_rate_unless_the_command_names_one(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    handler = app.avp.commands_registered["mixer.dsk"]
    sent = len(app.avp.commands)
    rows = json.loads(handler(json.dumps({"key": "bug", "rate": 1.5})))
    assert [(row["rate"], row["all_rate"]) for row in rows] == [(1.5, 0.4), (None, 0.4)]
    assert len(app.avp.commands) == sent, "a rate changes nothing on air"
    handler(json.dumps({"key": "bug", "on": False}))
    assert app.avp.commands[-1] == 'node.object.set dsk_comp fade_inputs {"active_inputs": 1, "duration_ms": 1500, "curve": "linear"}'
    handler(json.dumps({"key": "strap", "rate": 0}))
    handler(json.dumps({"key": "strap", "on": True}))
    assert app.avp.commands[-2:] == ["node.object.set dsk_comp active_inputs 5", KEYFRAME]   # a 0 rate cuts
    handler(json.dumps({"key": "strap", "on": False, "fade_seconds": 0.5}))
    assert app.avp.commands[-1] == 'node.object.set dsk_comp fade_inputs {"active_inputs": 1, "duration_ms": 500, "curve": "linear"}'
    for bad in ({"key": "nope", "rate": 1}, {"key": "bug", "rate": 11}, {"keys": ["bug"], "rate": 1}):
        with pytest.raises(mixer_config.ConfigError):
            handler(json.dumps(bad))
    assert json.loads(app.avp.commands_registered["mixer.dsk_status"](""))[0]["rate"] == 1.5


def test_keys_without_their_own_rate_follow_the_all_rate(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}],
                      dsk={**DSK_KEYS, "fade_seconds": 1.2})
    handler = app.avp.commands_registered["mixer.dsk"]
    status = lambda: json.loads(app.avp.commands_registered["mixer.dsk_status"](""))   # noqa: E731
    assert [(row["rate"], row["all_rate"]) for row in status()] == [(None, 1.2), (None, 1.2)]
    sent = len(app.avp.commands)
    rows = json.loads(handler(json.dumps({"all_rate": 0.8})))
    assert [(row["rate"], row["all_rate"]) for row in rows] == [(None, 0.8), (None, 0.8)]
    assert len(app.avp.commands) == sent, "the All rate changes nothing on air"
    handler(json.dumps({"key": "strap", "on": True}))
    assert app.avp.commands[-1] == 'node.object.set dsk_comp fade_inputs {"active_inputs": 7, "duration_ms": 800, "curve": "linear"}'
    # A key's own rate wins over All, also when All changes later; null makes it follow All again.
    handler(json.dumps({"key": "strap", "rate": 2}))
    handler(json.dumps({"all_rate": 0.5}))
    handler(json.dumps({"key": "strap", "on": False}))
    assert app.avp.commands[-1] == 'node.object.set dsk_comp fade_inputs {"active_inputs": 3, "duration_ms": 2000, "curve": "linear"}'
    assert [(row["rate"], row["all_rate"]) for row in status()] == [(None, 0.5), (2, 0.5)]
    handler(json.dumps({"key": "strap", "rate": None}))
    handler(json.dumps({"key": "strap", "on": True}))
    assert app.avp.commands[-1] == 'node.object.set dsk_comp fade_inputs {"active_inputs": 7, "duration_ms": 500, "curve": "linear"}'
    # The group form fades over All by default; an All rate of 0 cuts.
    handler(json.dumps({"key": "bug", "rate": 3}))
    handler(json.dumps({"keys": ["bug", "strap"], "toggle": True}))
    assert json.loads(app.avp.commands[-1].split(" key_changes ")[1])["duration_ms"] == 500
    handler(json.dumps({"all_rate": 0}))
    handler(json.dumps({"key": "strap", "on": True}))
    assert app.avp.commands[-2:] == ["node.object.set dsk_comp active_inputs 5", KEYFRAME]
    sent = list(app.avp.commands)
    for bad in ({"all_rate": 11}, {"all_rate": None}, {"all_rate": "1"}, {"all_rate": 1, "key": "bug"},
                {"key": "nope", "rate": None}):
        with pytest.raises(mixer_config.ConfigError):
            handler(json.dumps(bad))
    assert app.avp.commands == sent
    assert status()[0]["all_rate"] == 0


def test_dsk_cut_without_a_preview_encoder_sends_no_keyframe(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    app.mixer.keyframe_node = None
    app.avp.commands_registered["mixer.dsk"](json.dumps({"key": "strap", "on": True, "fade_seconds": 0}))
    assert app.avp.commands[-1] == "node.object.set dsk_comp active_inputs 7"


def test_dsk_command_fades_keys_with_a_curve(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    handler = app.avp.commands_registered["mixer.dsk"]
    rows = json.loads(handler(json.dumps({"key": "strap", "on": True, "fade_seconds": 0.75, "curve": "ease-out"})))
    assert rows[1] == {"id": "strap", "source": "page", "on": True, "rate": None, "all_rate": 0.4}
    assert app.avp.commands[-1] == ('node.object.set dsk_comp fade_inputs '
                                    '{"active_inputs": 7, "duration_ms": 750, "curve": "ease-out"}')
    handler(json.dumps({"key": "bug", "on": False, "fade_seconds": 2}))
    # A fade changes the picture gradually, so it asks for no keyframe.
    assert app.avp.commands[-1] == ('node.object.set dsk_comp fade_inputs '
                                    '{"active_inputs": 5, "duration_ms": 2000, "curve": "linear"}')
    assert KEYFRAME not in app.avp.commands


@pytest.mark.parametrize("request_, message", [
    ({"fade_seconds": 10.5}, "dsk fade_seconds must be a number of seconds from 0 to 10"),
    ({"fade_seconds": -1}, "fade_seconds"),
    ({"fade_seconds": True}, "fade_seconds"),
    ({"fade_seconds": "1"}, "fade_seconds"),
    ({"curve": "bounce"}, "dsk curve must be one of linear, ease-in, ease-out, ease-in-out"),
])
def test_dsk_command_rejects_bad_fades_before_changing_anything(tmp_path, monkeypatch, request_, message):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    sent = list(app.avp.commands)
    with pytest.raises(mixer_config.ConfigError, match=message):
        app.avp.commands_registered["mixer.dsk"](json.dumps({"key": "strap", "on": True, **request_}))
    assert app.avp.commands == sent
    assert json.loads(app.avp.commands_registered["mixer.dsk_status"](""))[1]["on"] is False


def test_dsk_command_the_keyer_rejects_switches_nothing(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])

    def reject(commands):
        raise RuntimeError("mixer_keyer: fade_inputs duration_ms must be 0 to 10000")
    monkeypatch.setattr(app.avp, "executeCommandsFromString", reject)
    with pytest.raises(RuntimeError):
        app.avp.commands_registered["mixer.dsk"](json.dumps({"key": "strap", "on": True, "fade_seconds": 1}))
    assert [row["on"] for row in json.loads(app.avp.commands_registered["mixer.dsk_status"](""))] == [True, False]


def test_ftb_fades_the_keyed_program_and_keeps_the_keys(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    ftb = app.avp.commands_registered["mixer.ftb"]
    ftb(json.dumps({"on": True, "fade_seconds": 1}))
    # Only the fade-to-black input changes; the mask it carries keeps the key that is on (bit 1).
    assert app.avp.commands[-1] == ('node.object.set dsk_comp key_changes '
                                    '{"inputs": 8, "active_inputs": 11, "duration_ms": 1000, "curve": "linear"}')
    # A key command meanwhile keeps the fade to black in its mask.
    app.avp.commands_registered["mixer.dsk"](json.dumps({"key": "strap", "on": True, "fade_seconds": 0}))
    assert app.avp.commands[-2] == "node.object.set dsk_comp active_inputs 15"
    ftb(json.dumps({"toggle": True, "fade_seconds": 0}))
    assert app.avp.commands[-2:] == ['node.object.set dsk_comp key_changes '
                                     '{"inputs": 8, "active_inputs": 7, "duration_ms": 0, "curve": "linear"}', KEYFRAME]
    assert json.loads(app.avp.commands_registered["mixer.ftb_status"](""))["on"] is False
    with pytest.raises(mixer_config.ConfigError):
        ftb(json.dumps({"fade_seconds": 1}))


def test_dsk_config_fade_is_the_command_default(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}],
                      dsk={**DSK_KEYS, "fade_seconds": 1.2, "fade_curve": "ease-in"})
    settings = json.loads(app.avp.commands_registered["mixer.settings"](""))
    assert (settings["dsk_fade_seconds"], settings["dsk_fade_curve"]) == (1.2, "ease-in")
    handler = app.avp.commands_registered["mixer.dsk"]
    handler(json.dumps({"key": "strap", "on": True}))
    assert app.avp.commands[-1] == ('node.object.set dsk_comp fade_inputs '
                                    '{"active_inputs": 7, "duration_ms": 1200, "curve": "ease-in"}')
    handler(json.dumps({"key": "strap", "on": False, "fade_seconds": 0}))   # the page's empty field: a cut
    assert app.avp.commands[-2:] == ["node.object.set dsk_comp active_inputs 3", KEYFRAME]


@pytest.mark.parametrize("curve,sent", [("linear", None), ("ease-in", "ease-in"), ("ease-in-out", "ease-in-out")])
def test_mixer_fade_sends_a_curve_only_when_it_is_not_linear(curve, sent):
    from pyplumber.mixer.graph import MixerGraphBuilder
    mixer = MixerGraphBuilder.__new__(MixerGraphBuilder)   # fade() only needs the engine and the name
    mixer.avp, mixer.name = FakeAvp(), "mixer"
    mixer.fade("cam", duration_sec=0.5, curve=curve)
    command = mixer.avp.commands[-1]
    assert command.startswith("mixer.fade ")
    assert json.loads(command[len("mixer.fade "):]) == {
        "mixer": "mixer", "scene": "cam", "duration_sec": 0.5, **({"curve": sent} if sent else {})}


@pytest.mark.parametrize("color,sent", [(None, None), ("#000000", "#000000"), ("#FFA500", "#ffa500")])
def test_mixer_fade_dips_only_when_given_a_color(color, sent):
    from pyplumber.mixer.graph import MixerGraphBuilder
    mixer = MixerGraphBuilder.__new__(MixerGraphBuilder)
    mixer.avp, mixer.name = FakeAvp(), "mixer"
    mixer.fade("cam", duration_sec=0.5, curve="ease-in", color=color)
    assert json.loads(mixer.avp.commands[-1][len("mixer.fade "):]) == {
        "mixer": "mixer", "scene": "cam", "duration_sec": 0.5, "curve": "ease-in", **({"color": sent} if sent else {})}


def test_mixer_fade_rejects_a_color_it_cannot_dip_through():
    from pyplumber.mixer.graph import MixerGraphBuilder
    mixer = MixerGraphBuilder.__new__(MixerGraphBuilder)
    mixer.avp, mixer.name = FakeAvp(), "mixer"
    with pytest.raises(mixer_config.ConfigError, match="fade color must be a #RRGGBB colour"):
        mixer.fade("cam", color="#00000080")
    assert mixer.avp.commands == []


def test_mixer_fade_rejects_an_unknown_curve():
    from pyplumber.mixer.graph import MixerGraphBuilder
    mixer = MixerGraphBuilder.__new__(MixerGraphBuilder)
    mixer.avp, mixer.name = FakeAvp(), "mixer"
    with pytest.raises(mixer_config.ConfigError, match="fade curve must be one of"):
        mixer.fade("cam", curve="bounce")
    assert mixer.avp.commands == []


@pytest.mark.parametrize("dsk,message", [
    ({"keys": [{"id": "k", "source": "cam"}]}, "source must have alpha"),
    ({"keys": [{"id": f"k{i}", "source": "page"} for i in range(5)], "budget_ms": 0.5}, "estimated at"),
    ({"keys": [{"id": "k", "source": "page"}, {"id": "k", "source": "page"}]}, "duplicate"),
    ({"keys": [{"id": "k", "source": "page", "on": 1}]}, "on must be a boolean"),
    ({"keys": [{"id": "k", "source": "page", "bounded": "lower"}]}, "bounded must be a boolean"),
    ({"fade_seconds": 11, "keys": []}, "dsk.fade_seconds must be a number of seconds from 0 to 10"),
    ({"fade_seconds": -0.1, "keys": []}, "dsk.fade_seconds"),
    ({"fade_curve": "Linear", "keys": []}, "dsk.fade_curve must be one of"),
])
def test_dsk_config_rejects_invalid_keys(dsk, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        mixer_config.parse({**CONFIG, "dsk": dsk})


@pytest.mark.parametrize("graphics", [
    {"kind": "ndi", "name": "HOST (graphics)", "width": 1920, "height": 1080, "color": "sdr"},
    {"kind": "video", "path": "lower_third.mov"},
])
def test_a_source_with_alpha_is_a_dsk_key_and_one_without_is_not(graphics):
    """A key needs alpha: a browser page's, or that of an alpha video or NDI source (graphics)."""
    def keyed(alpha):
        return mixer_config.parse({**CONFIG, "sources": [*CONFIG["sources"], {"id": "gfx", **graphics, "alpha": alpha}],
                                   "dsk": {"keys": [{"id": "k", "source": "gfx"}]}})
    assert keyed(True).dsk_keys[0].source == "gfx"
    with pytest.raises(mixer_config.ConfigError, match="source must have alpha"):
        keyed(False)


@pytest.mark.parametrize("doc,message", [
    ({**CONFIG, "sources": [{**CONFIG["sources"][0], "id": "cam 1"}, CONFIG["sources"][1]]}, r"sources\[0\]: id must be"),
    ({**CONFIG, "scenes": [{**CONFIG["scenes"][0], "id": "full\nmixer.cut"}, CONFIG["scenes"][1]]}, r"scenes\[0\]: id must be"),
])
def test_source_and_scene_ids_are_single_protocol_words(doc, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        mixer_config.parse(doc)


def test_builder_rejects_names_the_control_protocol_would_split():
    from pyplumber.mixer.graph import MixerGraphBuilder
    mixer = MixerGraphBuilder.__new__(MixerGraphBuilder)
    mixer._built = False
    with pytest.raises(ValueError, match="source name"):
        mixer.add_source("cam 1", "cam_edge", "cam_group")
    with pytest.raises(ValueError, match="scene name"):
        mixer.define_scene("full\nmixer.cut", {})


def test_rendition_feed_is_clean_or_dirty():
    with pytest.raises(mixer_config.ConfigError, match="feed must be one of"):
        mixer_config.parse({**CONFIG, "renditions": [{"id": "x", "feed": "keyed"}]})


def _decode_doc(tmp_path, **source):
    """A portrait show with one 1920x1080 clip and one raw source."""
    doc = {"canvas": {"width": 1080, "height": 1920, "fps": 25},
           "sources": [{"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080, **source},
                       {"id": "raw", "kind": "nv12", "path": str(tmp_path / "raw.nv12"), "width": 320, "height": 180,
                        "color": "sdr"}],
           "scenes": [{"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": 1080, "h": 1920}},
                                               {"source": "raw", "dst": {"x": 0, "y": 0, "w": 540, "h": 304}}]}]}
    path = tmp_path / "show.json"
    path.write_text(json.dumps(doc))
    return doc, path


def test_clips_decode_on_the_gpu_and_raw_sources_upload_after_pacing(tmp_path):
    _, path = _decode_doc(tmp_path)
    app = build_application(GraphOptions(config=str(path), output="p.mp4"), api=fake_api())
    plans = dict(app.avp.edges.plans)   # decoded frames keep the default edge capacity
    assert "input_0_decoded" not in plans and "input_1_decoded" not in plans
    nodes = {n.parameters.get("name"): n.parameters for n in app.avp.nodes}
    decode = nodes["decode_0"]
    assert (decode["hwaccel"], decode["pixel_format"]) == ("mixer_gpu", "?cuda")
    assert "codec_map" not in decode and decode["options"] == {"threads": 1}
    assert nodes["upload_1"]["graph"] == "hwupload," + Color().setparams


def test_cli_file_inputs_keep_the_default_decoded_frames():
    app = build_application(GraphOptions(inputs=("a.mp4", "b.mp4"), output="p.mp4"), api=fake_api())
    plans = dict(app.avp.edges.plans)
    assert "input_0_decoded" not in plans and "input_1_decoded" not in plans
    assert plans["*"] == 3


@pytest.mark.parametrize("dpb_size", [0, 1, 4])
def test_rendition_dpb_size_reaches_janus_and_record_encoders(tmp_path, dpb_size):
    doc, path = _decode_doc(tmp_path)
    doc["renditions"] = [{"id": "sdr", "port": 5004, "dpb_size": dpb_size},
                         {"id": "rec", "target": str(tmp_path / "rec.mp4"), "dpb_size": dpb_size}]
    path.write_text(json.dumps(doc))
    app = build_application(GraphOptions(config=str(path), janus_output=True), api=fake_api())
    nodes = {n.parameters.get("name"): n.parameters for n in app.avp.nodes}
    for encoder in ("janus_encoder", "rec_encoder"):
        assert nodes[encoder]["options"].get("dpb_size") == (dpb_size or None)
        assert "refs" not in nodes[encoder]["options"]


@pytest.mark.parametrize("dpb_size", [-1, 17])
def test_rendition_dpb_size_is_bounded(dpb_size):
    with pytest.raises(mixer_config.ConfigError, match="dpb_size"):
        mixer_config.parse({**CONFIG, "renditions": [{"id": "sdr", "dpb_size": dpb_size}]})


def test_dsk_group_is_one_native_command_and_preparation_does_not_change_targets(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    handler = app.avp.commands_registered["mixer.dsk"]
    start = len(app.avp.commands)
    handler(json.dumps({"keys": ["bug", "strap"], "on": False, "fade_seconds": 1}))
    assert app.avp.commands[start:] == [
        'node.object.set dsk_comp key_changes {"inputs": 6, "duration_ms": 1000, "curve": "linear", "active_inputs": 1, "toggle": false}']
    # Next Transition keys switch at the background transition's rate: a key rate does not apply.
    handler(json.dumps({"keys": ["strap"], "prepare": True}))
    assert app.avp.commands[-1] == 'node.object.set dsk_comp prepare_inputs {"inputs": 4}'
    rows = json.loads(app.avp.commands_registered["mixer.dsk_status"](""))
    assert not any(row["on"] for row in rows)
    handler(json.dumps({"keys": [], "prepare": True}))  # clear next-take selection
    for keys in (["unknown"], ["bug", "bug"], "bug", []):
        before = list(app.avp.commands)
        with pytest.raises(mixer_config.ConfigError):
            handler(json.dumps({"keys": keys, "on": True}))
        assert app.avp.commands == before


def test_dsk_tally_is_rendered_state_independent_of_requested_target(tmp_path, monkeypatch):
    app, _ = _dsk_app(tmp_path, monkeypatch, [{"id": "sdr", "port": 5004}])
    native = [{"input": 1, "on": False, "on_air": True, "phase": "fading-out", "opacity": .7,
               "next_take": True, "pending": False, "pts_ns": 1000},
              {"input": 2, "on": True, "on_air": False, "phase": "off", "opacity": 0,
               "next_take": False, "pending": True, "pts_ns": 1000}]
    monkeypatch.setattr(app.avp, "node", lambda _: SimpleNamespace(getObject=lambda _: native))
    rows = json.loads(app.avp.commands_registered["mixer.dsk_status"](""))
    assert rows[0]["on"] is False and rows[0]["on_air"] is True and rows[0]["phase"] == "fading-out"
    assert rows[1]["on"] is True and rows[1]["on_air"] is False and rows[1]["pending"] is True


def test_scene_item_rotation_reaches_the_layer():
    item = {**CONFIG["scenes"][0]["items"][0], "rotation": 12.5, "pivot": [960, 540]}
    cfg = mixer_config.parse({**CONFIG, "scenes": [{"id": "rot", "items": [item]}], "initial_scene": "rot"})
    layer = mc.scene_layers(cfg, cfg.scenes[0])["cam"]
    assert layer["rotation_deg"] == 12.5 and layer["pivot_x"] == 960 and layer["pivot_y"] == 540
    plain = {**CONFIG["scenes"][0]["items"][0], "rotation": 30}
    cfg = mixer_config.parse({**CONFIG, "scenes": [{"id": "rot", "items": [plain]}], "initial_scene": "rot"})
    layer = mc.scene_layers(cfg, cfg.scenes[0])["cam"]
    assert layer["rotation_deg"] == 30 and "pivot_x" not in layer


def test_unrotated_scene_layers_are_unchanged():
    cfg = mc.parse(CONFIG)
    for scene in cfg.scenes:
        for layer in mc.scene_layers(cfg, scene).values():
            assert not {"rotation_deg", "pivot_x", "pivot_y"} & set(layer)


@pytest.mark.parametrize("extra", [{"rotation": float("nan")}, {"rotation": "12"}, {"rotation": True},
                                   {"pivot": [1]}, {"pivot": [1, "2"]}, {"pivot": {"x": 1, "y": 2}}])
def test_bad_rotation_is_rejected(extra):
    scene = {"id": "rot", "items": [{**CONFIG["scenes"][0]["items"][0], **extra}]}
    with pytest.raises(mixer_config.ConfigError, match="rotation|pivot"):
        mixer_config.parse({**CONFIG, "scenes": [scene], "initial_scene": "rot"})
