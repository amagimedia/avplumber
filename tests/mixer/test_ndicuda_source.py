"""The ndicuda:// source: make_ndicuda_source_input builds the compressed NDI HX chain.

This is the integration of the generic ``source_input`` hook with the real consumer binding
(amagi_avplumber_nodes.ndi_hx.mixer). It lives in the core tree so it can reuse ``fake_api`` and
``build_application``; it skips when the avplumber-nodes package is not importable.
"""
import pytest

ndi_hx = pytest.importorskip("amagi_avplumber_nodes.ndi_hx.mixer")

from pyplumber.mixer import build_application, config  # noqa: E402
from pyplumber.node import InternalNode  # noqa: E402

from test_graph import CONFIG, fake_api  # noqa: E402


def _show():
    return config.parse({
        "canvas": CONFIG["canvas"],
        "sources": [{"id": "gfx", "kind": "ndi", "name": "ndicuda://GFX",
                     "width": 1920, "height": 1080, "color": "sdr", "alpha": True}],
        "scenes": [{"id": "full", "items": [{"source": "gfx", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}],
        "initial_scene": "full",
        "renditions": [{"id": "record", "target": "program.ts"}],
    })


def test_the_ndicuda_source_builds_the_compressed_hx_chain():
    app = build_application(_show(), api=fake_api(),
                            source_input=ndi_hx.make_ndicuda_source_input(InternalNode))
    nodes = {n.parameters["name"]: n.parameters for n in app.avp.nodes}

    # Input: the Advanced SDK source emits compressed packets straight to the decoder, no demux.
    assert nodes["input_0"]["type"] == "ndi_hx_source"
    assert nodes["input_0"]["source"] == "GFX"          # the ndicuda:// scheme is stripped

    # Decode on the GPU, then alpha-split the double-height frame after pacing, as the mixer does.
    assert nodes["decode_0"]["type"] == "dec_video"
    assert nodes["decode_0"]["src"] == "input_0_video_packets"
    assert nodes["realtime_0"]["type"] == "realtime"
    assert nodes["realtime_0"]["src"] == "input_0_decoded"

    upload = nodes["alpha_upload_0"]
    assert upload["type"] == "ndi_hx_alpha_split_cuda"
    assert upload["src"] == nodes["realtime_0"]["dst"]   # split on the paced frame

    # No CPU decode override, no PackedToCuda, and no demux backlog queue for this source.
    decode = nodes["decode_0"]
    assert "hwaccel_only_for_codecs" not in decode
    assert "input_ts_queue" not in nodes["realtime_0"]
    assert not any(name.startswith("ndi_upload_") for name in nodes)

    # The source's shared edge is the alpha layer the split produced.
    assert app.input_edges == (upload["dst"],)


def test_a_non_ndicuda_source_keeps_the_default_chain():
    show = config.parse({
        "canvas": CONFIG["canvas"],
        "sources": [{"id": "clk", "kind": "ndi", "name": "HOST (clock)",
                     "width": 1920, "height": 1080, "color": "sdr"}],
        "scenes": [{"id": "full", "items": [{"source": "clk", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}],
        "initial_scene": "full",
        "renditions": [{"id": "record", "target": "program.ts"}],
    })
    app = build_application(show, api=fake_api(),
                            source_input=ndi_hx.make_ndicuda_source_input(InternalNode))
    nodes = {n.parameters["name"]: n.parameters for n in app.avp.nodes}
    # The hook returns None for a plain NDI name, so the default libndi input is used.
    assert nodes["input_0"]["type"] == "input"
    assert "ndi_hx_source" not in {n.parameters["type"] for n in app.avp.nodes}