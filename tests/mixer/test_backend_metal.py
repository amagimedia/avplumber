"""The Metal backend selection and its node mapping (no native module needed)."""
from types import SimpleNamespace

import pytest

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


def test_metal_backend_builds_the_keyer_and_defers_wipes():
    from pyplumber import node
    backend = MetalMixerBackend()
    keyer = backend.compositor({"name": "k"}, keyer=True)
    assert isinstance(keyer, node.MetalKeyer)
    assert keyer.parameters["type"] == "metal_keyer"
    with pytest.raises(NotImplementedError):
        backend.wipe_upload("sdr")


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
