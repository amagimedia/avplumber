"""The Metal backend selection and its node mapping (no native module needed)."""
import os
from types import SimpleNamespace

from pyplumber.mixer.backend import mixer_backend
from pyplumber.mixer.backends.metal import MetalMixerBackend


def test_metal_backend_is_selectable():
    backend = mixer_backend("metal")
    assert isinstance(backend, MetalMixerBackend)
    assert backend.name == "metal"
    assert backend.hardware_format == "metal"


def test_metal_backend_returns_metal_nodes():
    calls = []
    api = SimpleNamespace(
        MetalCompositor=lambda params: calls.append(("compositor", params)) or "compositor",
        MetalRectOverlay=lambda params: calls.append(("overlay", params)) or "overlay",
    )
    backend = MetalMixerBackend()
    assert backend.compositor({"name": "c"}, api=api) == "compositor"
    assert backend.source_compositor({}, api=api) == "overlay"
    assert calls == [("compositor", {"name": "c"}), ("overlay", {})]


def test_metal_backend_builds_the_keyer_and_uploads_wipes():
    from pyplumber import node
    from pyplumber.mixer.color import Color
    backend = MetalMixerBackend()
    keyer = backend.compositor({"name": "k"}, keyer=True)
    assert isinstance(keyer, node.MetalKeyer)
    assert keyer.parameters["type"] == "metal_keyer"
    # CPU alpha decode; the MetalUpload node that follows makes the VideoToolbox frames.
    assert backend.wipe_upload(None) == "format=bgra"
    assert backend.wipe_upload(Color.parse("sdr")) == (
        "setparams=color_trc=bt709:color_primaries=bt709:colorspace=bt709:range=tv,format=bgra")


def test_metal_backend_returns_a_transition_node():
    from pyplumber import node
    transition = MetalMixerBackend().transition({"name": "t", "src": ["a", "b"], "dst": "out"})
    assert isinstance(transition, node.MetalTransition)
    assert transition.parameters["type"] == "metal_transition"


def test_tap_monitor_uses_the_iosurface_sink_on_metal(tmp_path):
    from pyplumber.mixer.color import Color
    from pyplumber.mixer.dmabuf_outputs import tap_monitor

    calls = []
    api = SimpleNamespace(
        IOSurfaceSink=lambda params: calls.append(params) or params,
        OneToMany=lambda params: params,
        FilterVideo=lambda params: params,
    )
    avp = SimpleNamespace(addNode=lambda node: None,
                          edges=SimpleNamespace(planCapacity=lambda *args: None))
    primary = tap_monitor(avp, api, MetalMixerBackend(), str(tmp_path), "program", "src",
                          Color.parse("sdr"), "bgra", "g", "hw")
    assert primary == "monitor_program_through"
    assert calls and calls[0]["socket"].endswith("program.sock")
    assert "hwaccel" not in calls[0]


def test_tap_monitor_without_through_reads_the_program_directly(tmp_path):
    """A monitor-only show has no output behind the tap: an unwired through edge would block it."""
    from pyplumber.mixer.color import Color
    from pyplumber.mixer.dmabuf_outputs import tap_monitor

    nodes, calls = [], []
    api = SimpleNamespace(
        IOSurfaceSink=lambda params: calls.append(params) or params,
        OneToMany=lambda params: nodes.append(params) or params,
        FilterVideo=lambda params: params,
    )
    avp = SimpleNamespace(addNode=lambda node: None,
                          edges=SimpleNamespace(planCapacity=lambda *args: None))
    primary = tap_monitor(avp, api, MetalMixerBackend(), str(tmp_path), "program", "src",
                          Color.parse("sdr"), "bgra", "g", "hw", through=False)
    assert primary is None
    assert nodes == []
    assert calls[0]["src"] == "src"
    assert "subscription" not in calls[0]


def test_metal_default_codec_takes_the_bgra_canvas():
    from pyplumber.mixer.color import default_codec
    # h264_videotoolbox accepts NV12 only; the metal canvas is BGRA VideoToolbox frames.
    assert default_codec("bgra", "metal") == "hevc_videotoolbox"
    assert default_codec("p010le", "metal") == "hevc_videotoolbox"
    assert default_codec("nv12", "cuda") == "h264_nvenc"


def test_a_metal_browser_source_with_audio_gets_its_audio_socket(tmp_path, monkeypatch):
    """The publisher owns the audio socket; the mixer connects to it as a client."""
    from pyplumber.mixer import dmabuf_inputs
    monkeypatch.delenv("AVP_MIXER_BROWSER_LOG", raising=False)
    monkeypatch.setattr(dmabuf_inputs, "electron_binary", lambda: "/bin/true")
    envs = []
    monkeypatch.setattr(dmabuf_inputs.subprocess, "Popen",
                        lambda argv, **kwargs: envs.append(kwargs["env"]) or SimpleNamespace())
    options = SimpleNamespace(dmabuf_socket_dir=str(tmp_path / "sockets"))
    windows = [{"id": "page0", "url": "about:blank", "width": 640, "height": 360, "fps": 30, "audio": True},
               {"id": "page1", "url": "about:blank", "width": 640, "height": 360, "fps": 30, "audio": False}]
    dmabuf_inputs.open_iosurface_windows(windows, options)
    sockets = str(tmp_path / "sockets")
    assert envs[0]["AVP_SURFACE_SOCKET"] == f"{sockets}/page0.sock"
    assert envs[0]["AVP_SURFACE_AUDIO_SOCKET"] == f"{sockets}/page0-audio.sock"
    assert "AVP_SURFACE_AUDIO_SOCKET" not in envs[1]
    assert os.path.isdir(sockets)   # the publisher creates its socket here


def test_metal_browser_inputs_use_the_iosurface_source():
    from pyplumber.mixer.dmabuf_inputs import iosurface_browser_input_nodes
    calls = []
    api = SimpleNamespace(
        IOSurfaceSource=lambda params: calls.append(("source", params)) or "src",
        SmoothTimestamps=lambda params: calls.append(("smooth", params)) or "smooth",
        RepeatLastFrame=lambda params: calls.append(("hold", params)) or "hold",
    )
    nodes, edge = iosurface_browser_input_nodes(
        api, prefix="input_0", socket="/tmp/m/page.sock", fps=30,
        source_group="g", processing_group="g", hold=True)
    assert [kind for kind, _ in calls] == ["source", "smooth", "hold"]
    assert nodes == ["src", "smooth", "hold"]
    assert edge == "input_0_held"
    source = calls[0][1]
    assert source["zero_copy"] is True and source["socket"] == "/tmp/m/page.sock"
    assert calls[1][1]["src"] == "input_0_surface" and calls[1][1]["dst"] == "input_0_frames"
    assert calls[2][1]["src"] == "input_0_frames" and calls[2][1]["dst"] == "input_0_held"
