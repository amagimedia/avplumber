"""Key and fill pairs as one alpha input (alpha.layout key_fill)."""
import json

import pytest

from pyplumber.mixer import alpha, config
from test_alpha_input import NDI, Engine, chain, nodes_of, show

PAIR = {"path": "/media/lower_fill.mp4", "alpha": {"layout": "key_fill", "key": "/media/lower_key.mp4"}}


def test_a_key_and_fill_pair_is_two_video_files_a_gpu_decodes():
    source = show(PAIR).source("alpha0")
    spec = source.alpha_params
    assert (spec.layout, spec.key, spec.key_range, spec.pairing, spec.still) == ("key_fill", "/media/lower_key.mp4", "auto", "auto", False)
    assert (source.has_alpha, source.alpha_label, source.alpha_layout, source.cpu_decoded) == (True, "k+f", "key_fill", False)
    for bad, message in (
            ({"alpha": {"layout": "key_fill"}}, "alpha.key"),
            ({"alpha": {"layout": "key_fill", "key": ""}}, "alpha.key must be the path"),
            ({"alpha": {"layout": "key_fill", "key": {"flow": "x"}}}, "alpha.key must be the path"),
            ({"alpha": {"layout": "key_fill", "key": "key_%04d.png"}}, "no image sequences"),
            ({"alpha": {**PAIR["alpha"], "key_range": "wide"}}, "alpha.key_range must be one of"),
            ({"alpha": {**PAIR["alpha"], "decode_threads": 4}}, "do not apply to a key and fill pair"),
            ({"alpha": {**PAIR["alpha"], "decoder": "libvpx-vp9"}}, "do not apply to a key and fill pair"),
            ({"alpha": {**PAIR["alpha"], "still": True}}, "do not apply to a key and fill pair")):
        with pytest.raises(config.ConfigError, match=message):
            show({"path": "/media/lower_fill.mp4", **bad})
    # A pair of live feeds has no graph yet: said by name, not built and left to fail on air.
    with pytest.raises(config.ConfigError, match="a key and fill pair of ndi feeds is not supported"):
        show({**NDI, "alpha": {"layout": "key_fill", "key": "HOST (key)"}})


def test_the_pair_is_two_gpu_chains_on_one_clock_into_one_alpha_layer(native_boundary, tmp_path, monkeypatch):
    cfg = show(PAIR, {"path": "/media/cam2.mp4"})
    app, nodes = nodes_of(cfg, native_boundary, tmp_path, monkeypatch)   # nodes_of's probe refuses every file here
    layer = nodes["alpha_layer_2"]
    assert layer["type"] == "cuda_alpha_layer" and layer["src"] == ["input_2_realtime", "input_2_key_realtime"]
    assert {k: layer[k] for k in ("dst", "layout", "pairing", "key_range", "storage", "alpha_mode", "source", "fps", "tolerance", "group")} == {
        "dst": "input_2_bgra", "layout": "key_fill", "pairing": "pts", "key_range": "limited", "storage": "bgra",
        "alpha_mode": "auto", "source": "alpha0", "fps": "60/1", "tolerance": alpha.PAIR_TOLERANCE_S, "group": "input_2"}
    fill, key = (chain(nodes, nodes[name]) for name in ("realtime_2", "realtime_2_key"))
    for side in (fill, key):
        # Each side: input, [demux,] the GPU's decoder, pacing. No filter, no upload, no conversion.
        assert {n["type"] for n in side} <= {"input", "input_rec", "demux", "dec_video", "realtime"}, [n["type"] for n in side]
        assert all(n["group"] == "input_2" for n in side)
    decode, decode_key = nodes["decode_2"], nodes["decode_2_key"]
    for decoder in (decode, decode_key):
        assert decoder["pixel_format"] == "?cuda" and "hwaccel_only_for_codecs" not in decoder and "codec" not in decoder
    assert (nodes["input_2"]["url"], nodes["input_2_key"]["url"]) == ("/media/lower_fill.mp4", "/media/lower_key.mp4")
    assert all(nodes[name]["loop"] and nodes[name]["loop_continuous_ts"] for name in ("input_2", "input_2_key"))
    # One clock offset for both, the fill's: the two frames of an instant leave with one timestamp.
    assert nodes["realtime_2"]["team"] == nodes["realtime_2_key"]["team"] == "input_2_pair"
    assert nodes["realtime_2_key"]["master"] is False and nodes["realtime_2"].get("master", True)
    # Nothing in the show converts on the CPU or uploads for it, and the opaque file beside it is untouched.
    assert not any(n["type"] in ("host_to_cuda", "packed_to_cuda", "filter_video") and "2" in n["name"].split("_") for n in nodes.values())
    assert "team" not in nodes["realtime_3"] and "decode_3_key" not in nodes
    (stored,) = [s for s in app.mixer._sources if s.name == "alpha0"]
    assert (stored.pixel_format, stored.packed_rgb, stored.premultiplied_alpha) == ("bgra", True, True)


def test_declared_pairing_range_and_the_yuva_layer_reach_the_node(native_boundary, tmp_path, monkeypatch):
    cfg = show({**PAIR, "alpha": {**PAIR["alpha"], "key_range": "full", "pairing": "latest", "mode": "premultiplied"}},
               canvas={"alpha_layer": "yuva"})
    _app, nodes = nodes_of(cfg, native_boundary, tmp_path, monkeypatch)
    layer = nodes["alpha_layer_2"]
    assert (layer["pairing"], layer["key_range"], layer["alpha_mode"], layer["storage"]) == ("latest", "full", "premultiplied", "yuva")
    assert "tolerance" not in layer and layer["canvas_format"] == cfg.working_format and layer["dst"] == f"input_2_{cfg.working_format}"


def test_the_settings_count_both_decoders_and_no_cpu_decode():
    cfg = show(PAIR, {"path": "/media/logo.mov", "alpha": True})
    probed = []

    def probe(path):
        probed.append(path)
        return {"codec": "prores" if path.endswith(".mov") else "h264", "width": 1920, "height": 1080, "fps": 50.0}
    load = config.decode_load(cfg.sources, probe=probe)
    assert "/media/lower_key.mp4" in probed and "/media/lower_fill.mp4" in probed
    # The camera, the fill and the key on the GPU; only the ProRes clip on the CPUs.
    assert (load["count"], load["fps"], load["cpu_decode"]["count"]) == (3, 150.0, 1)
    row = next(r for r in cfg.settings()["alpha_sources"] if r["id"] == "alpha0")
    assert (row["alpha_label"], row["layout"]) == ("k+f", "key_fill")


def test_alpha_status_shows_how_the_pair_was_matched_and_mixer_alpha_switches_it():
    cfg = show(PAIR)
    pairing = {"paired": 500, "dropped_fill": 0, "dropped_key": 1, "waiting_key": 3, "waiting_fill": 0, "resets": 0,
               "skew_max_us": 0, "held_fill": 0, "held_key": 0}
    avp = Engine({"alpha_layer_2": {"frames": 500, "convert_us": 61, "storage": "bgra", "pixel_format": "nv12",
                                     "key_format": "nv12", "alpha_mode": "auto", "pairing": pairing}})
    inputs = alpha.AlphaInputs(avp, cfg, {"alpha0": alpha.layer_node(2)})
    row = next(r for r in inputs.status() if r["source"] == "alpha0")
    assert (row["alpha_label"], row["layout"], row["format"], row["key_format"], row["storage"]) == ("k+f", "key_fill", "nv12", "nv12", "bgra")
    assert row["pairing"] == pairing and (row["frames"], row["convert_us"], row["upload_us"]) == (500, 61, 0)
    # A shaped fill (already multiplied by its key) is switched like any alpha input's mode.
    assert inputs.set({"source": "alpha0", "mode": "premultiplied"})["mode_override"] == "premultiplied"
    assert avp.commands == ['node.object.set alpha_layer_2 conversion ' + json.dumps({"alpha_mode": "premultiplied"})]
