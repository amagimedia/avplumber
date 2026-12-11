"""Alpha inputs (pyplumber/mixer/alpha.py): schema, graph, settings, mixer.alpha and the Setup alpha clips."""
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from pyplumber.mixer import alpha, build_application, config
from test_graph import CONFIG, fake_api

NDI = {"id": "gfx", "kind": "ndi", "name": "HOST (graphics)", "width": 1920, "height": 1080, "color": "sdr"}


def show(*sources, canvas=None, dsk=None):
    """A show of the camera, a browser page and *sources*, the first of them over the camera, blended when it has alpha."""
    sources = [{"id": f"alpha{i}", "kind": "video", "width": 1920, "height": 1080, **s} for i, s in enumerate(sources)]
    scene = {"id": "keyed", "items": [CONFIG["scenes"][0]["items"][0],
                                      *([{"source": sources[0]["id"], "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080},
                                         # blend on a source without alpha is an error
                                         **({"blend": True} if "alpha" in sources[0] else {})}] if sources else [])]}
    return config.parse({"canvas": {**CONFIG["canvas"], **(canvas or {})}, "sources": [*CONFIG["sources"], *sources],
                         "scenes": [scene], "renditions": [{"id": "record", "target": "program.ts"}],
                         **({"dsk": dsk} if dsk else {})})


# What a probe of the tests' (absent) media tells, by suffix: ProRes 4444, PNG pictures; nothing for the rest.
PROBED = {".mov": "yuva444p12le", ".png": "rgba", ".tga": "bgra"}


def nodes_of(cfg, native_boundary, tmp_path, monkeypatch, probed=None):
    """The built show's application and nodes by name; *probed* overrides PROBED by file name."""
    from pyplumber.mixer import MixerOptions, dmabuf_inputs
    from test_graph import fake_browser_rest
    (tmp_path / "page.sock").touch()
    monkeypatch.setattr(dmabuf_inputs, "rest_request", fake_browser_rest)
    alpha_files = {s.location for s in cfg.sources if s.alpha}

    def probe(path):
        assert path in alpha_files, f"{path} has no alpha: nothing may probe its layout"
        return {**PROBED, **(probed or {})}.get(Path(path).name, PROBED.get(Path(path).suffix, ""))
    monkeypatch.setattr(alpha, "probe_pix_fmt", probe)
    api = fake_api()
    api.MixerGraphBuilder = native_boundary[1]
    app = build_application(cfg, MixerOptions(dmabuf_socket_dir=str(tmp_path)), api=api)
    return app, {n.parameters["name"]: n.parameters for n in app.avp.nodes}


def chain(nodes, last):
    """Every node from *last* up to its input, following src edges."""
    by_dst = {}
    for node in nodes.values():
        for dst in ([node["dst"]] if isinstance(node.get("dst"), str) else node.get("dst") or []):
            by_dst[dst] = node
        for dst in (node.get("routing") or {}).values():
            by_dst[dst] = node
    found, edge = [], last["src"]
    found.append(last)
    while edge in by_dst:
        found.append(by_dst[edge])
        edge = by_dst[edge].get("src")
    return found


def test_alpha_true_is_every_default_and_the_object_form_is_validated():
    spec = show({"path": "logo.mov", "alpha": True}).source("alpha0").alpha_params
    assert spec == config.AlphaSpec() == show({"path": "logo.mov", "alpha": {}}).source("alpha0").alpha_spec
    assert (spec.mode, spec.layout, spec.decoder, spec.decode_threads, spec.still) == ("auto", "native", "auto", 0, False)
    declared = show({"path": "logo.mov", "colorspace": "smpte170m", "color_range": "full", "alpha": {
        "mode": "premultiplied", "decoder": "libvpx-vp9", "decode_threads": 6, "still": True}}).source("alpha0")
    assert declared.alpha and declared.alpha_spec == config.AlphaSpec(
        mode="premultiplied", decoder="libvpx-vp9", decode_threads=6, still=True, colorspace="smpte170m", color_range="pc")
    # The frames a compositor reads are SDR graphics whatever matrix the file is read with.
    assert declared.color == config.Color()
    assert show({"path": "cam.mp4"}).source("alpha0").alpha_spec is None
    for bad, message in (
            ({"alpha": "yes"}, "alpha must be true or an object"),
            ({"alpha": {"mode": "shaped"}}, "alpha.mode must be one of auto, straight, premultiplied"),
            ({"alpha": {"layout": "stacked"}}, "alpha.layout must be one of"),
            ({"alpha": {"opacity": 1}}, "unknown keys opacity"),
            ({"alpha": {"key": "key.mov"}}, "alpha.key"),
            ({"alpha": {"layout": "key_fill"}}, "alpha.key"),
            ({"alpha": {"decode_threads": 17}}, "alpha.decode_threads"),
            ({"alpha": {"decode_threads": True}}, "alpha.decode_threads"),
            ({"alpha": {"still": "yes"}}, "alpha.still"),
            ({"alpha": {"decoder": "lib vpx"}}, "alpha.decoder"),
            ({"alpha": True, "color": "hlg"}, "SDR only"),
            ({"alpha": True, "color_trc": "smpte2084"}, "SDR only"),
            ({"alpha": True, "colorspace": "ycgco"}, "colorspace"),
            ({"alpha": True, "decode_storage": "cuarray"}, "would drop its alpha"),
            ({"alpha": True, "filter": "hflip_cuda", "filter_output_format": "nv12"}, "would drop its alpha"),
            ({"alpha": True, "deinterlace": True, "decoded_format": "nv12"}, "would drop its alpha")):
        with pytest.raises(config.ConfigError, match=message):
            show({"path": "logo.mov", **bad})
    for kind_bad, message in (({**CONFIG["sources"][1], "id": "p2", "alpha": True}, "a browser page has alpha as it is"),
                              ({**NDI, "alpha": {"decode_threads": 2}}, "on a video source"),
                              ({**NDI, "alpha": {"still": True}}, "only on a video source")):
        with pytest.raises(config.ConfigError, match=message):
            show(kind_bad)


def test_an_image_sequence_is_an_alpha_source_at_its_own_rate(native_boundary, tmp_path, monkeypatch):
    assert config.is_sequence_path("a_%d.tga") and config.is_sequence_path("a_%05d.png") and not config.is_sequence_path("50%.png")
    cfg = show({"path": "/media/lower_%04d.png", "alpha": True, "fps": 25}, {"path": "/media/bug_%03d.tga", "alpha": True},
               {"path": "/media/clip.mov", "alpha": True, "fps": 25})
    seq, default, clip = (cfg.source(f"alpha{i}") for i in range(3))
    assert (seq.fps, default.fps, clip.fps) == (25, 60, 0)     # a clip's rate is its file's
    assert (seq.alpha_label, seq.alpha_layout, seq.alpha_params.still, seq.cpu_decoded) == ("seq", "seq", False, True)
    with pytest.raises(config.ConfigError, match="alpha.still does not go with an image sequence"):
        show({"path": "lower_%04d.png", "alpha": {"still": True}})
    with pytest.raises(config.ConfigError, match="fps"):
        show({"path": "lower_%04d.png", "alpha": True, "fps": "fast"})
    _app, nodes = nodes_of(cfg, native_boundary, tmp_path, monkeypatch)
    assert (nodes["input_2"]["format"], nodes["input_2"]["options"]) == ("image2", {"framerate": "25/1"})
    assert nodes["input_3"]["options"] == {"framerate": "60/1"} and "format" not in nodes["input_4"]
    assert nodes["input_2"]["loop"] and nodes["input_2"]["loop_continuous_ts"]
    assert (nodes["alpha_upload_2"]["type"], nodes["alpha_upload_3"]["type"]) == ("host_to_cuda", "host_to_cuda")
    # The CPU decodes it at the source's rate, whatever rate a probe assumes for pictures.
    load = config.decode_load(cfg.sources[2:3], probe=lambda _path: {"codec": "png", "width": 1920, "height": 1080, "fps": 25.0})
    assert load["cpu_decode"]["fps"] == 25.0
    load = config.decode_load(cfg.sources[3:4], probe=lambda _path: {"codec": "targa", "width": 1920, "height": 1080, "fps": 25.0})
    assert load["cpu_decode"]["fps"] == 60.0


def test_a_picture_file_is_a_still_unless_the_source_says_otherwise():
    assert show({"path": "/media/Logo.PNG", "alpha": True}).source("alpha0").alpha_params.still
    assert not show({"path": "/media/logo.png", "alpha": {"still": False}}).source("alpha0").alpha_params.still
    assert not show({"path": "/media/logo.mov", "alpha": True}).source("alpha0").alpha_params.still
    assert show({"path": "/media/logo.mov", "alpha": {"still": True}}).source("alpha0").alpha_params.still
    assert not show({**NDI, "alpha": True}).source("gfx").alpha_params.still


def test_decode_threads_are_shared_out_between_the_shows_cpu_decoders():
    one = show({"path": "a.mov", "alpha": True})
    assert config.alpha_decode_threads(one.source("alpha0"), one.sources, cpus=16) == 4
    many = show(*({"path": f"{i}.mov", "alpha": True} for i in range(6)), {"path": "logo.png", "alpha": True},
                {"path": "own.mov", "alpha": {"decode_threads": 8}})
    # Seven decoders on 16 CPUs: two threads each; a still decodes once and takes no share.
    assert config.alpha_decode_threads(many.source("alpha0"), many.sources, cpus=16) == 2
    assert config.alpha_decode_threads(many.source("alpha0"), many.sources, cpus=2) == 1
    assert config.alpha_decode_threads(many.source("alpha7"), many.sources, cpus=2) == 8
    params = alpha.decoder_params(many.source("alpha0"), many, cpus=16)
    # WebM's VP8/VP9 alpha is read by libvpx alone: the codec map unless the source names a decoder.
    # A clip is decoded into page-locked memory, which the GPU reads itself (host_to_cuda).
    # Its blocks are made at open: two threads, four frames queued ahead and two in flight.
    assert params == {"hwaccel_only_for_codecs": [], "options": {"threads": 2, "thread_type": "frame+slice"},
                      "pinned_frames": {"blocks": 8, "name": "alpha0"}, "codec_map": {"vp8": "libvpx", "vp9": "libvpx-vp9"}}
    budgeted = replace(many, pinned_frames_budget_mib=2048)
    assert alpha.decoder_params(many.source("alpha0"), budgeted, cpus=16)["pinned_frames"]["budget_mib"] == 2048
    # Not on the fallback chain, whose filter graph reads the frames on the CPU, nor a still's one picture.
    assert "pinned_frames" not in alpha.decoder_params(many.source("alpha0"), many, cpus=16, native=False)
    assert "pinned_frames" not in alpha.decoder_params(many.source("alpha6"), many, cpus=16)
    assert alpha.decoded_ahead(many.source("alpha0"), many, params) == 4
    vp9 = show({"path": "a.webm", "alpha": {"decoder": "libvpx-vp9"}})
    named = alpha.decoder_params(vp9.source("alpha0"), vp9, cpus=8)
    assert named["codec"] == "libvpx-vp9" and "codec_map" not in named


def test_probe_pix_fmt_uses_the_alpha_decoder(monkeypatch):
    """VP9's native decoder reports yuv420p: the probe asks libvpx-vp9. Other codecs probe once."""
    calls = []

    def run(cmd, **_kw):
        calls.append(cmd)
        if "-codec:v" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="yuva420p\n" if cmd[cmd.index("-codec:v") + 1] == "libvpx-vp9" else "")
        name = cmd[-1]
        return subprocess.CompletedProcess(cmd, 0, stdout={"a.webm": "vp9,yuv420p\n", "b.mov": "prores,yuva444p12le\n"}[name])
    monkeypatch.setattr(alpha.shutil, "which", lambda _name: "/usr/bin/ffprobe")
    monkeypatch.setattr(subprocess, "run", run)
    assert alpha.probe_pix_fmt("a.webm") == "yuva420p" and "libvpx-vp9" in calls[-1]
    calls.clear()
    assert alpha.probe_pix_fmt("b.mov") == "yuva444p12le" and len(calls) == 1


FORBIDDEN = ("format=", "scale", "hwupload", "hwdownload")


@pytest.mark.parametrize("source", [
    {"path": "/media/lower.mov", "alpha": True},
    {"path": "/media/lower.mov", "alpha": {"mode": "premultiplied", "decode_threads": 3}, "colorspace": "smpte170m"},
    {"path": "/media/logo.png", "alpha": True},
    {**NDI, "alpha": True},
])
def test_no_alpha_chain_has_a_cpu_conversion_or_an_upload_filter(source, native_boundary, tmp_path, monkeypatch):
    cfg = show(source, dsk={"keys": [{"id": "k", "source": source.get("id", "alpha0")}]})
    sid = source.get("id", "alpha0")
    app, nodes = nodes_of(cfg, native_boundary, tmp_path, monkeypatch)
    index = [s.id for s in cfg.sources].index(sid)
    upstream = chain(nodes, nodes[f"mixer_otm_{sid}"])
    types = [n["type"] for n in upstream]
    assert "filter_video" not in types and types.count("host_to_cuda") == 1
    assert not [n for n in upstream if any(word in str(n.get("graph", "")) for word in FORBIDDEN)]
    upload, decode = nodes[f"alpha_upload_{index}"], nodes[f"decode_{index}"]
    spec = cfg.source(sid).alpha_params
    assert nodes["mixer_delivery"]["on_change_sources"] == ([sid] if spec.still else [])
    assert upload in upstream and decode in upstream
    assert (upload["storage"], upload["alpha_mode"], upload["source"], upload["hwaccel"]) == ("bgra", spec.mode, sid, "mixer_gpu")
    # After pacing, so a seek still walks up to the decoder; the frames it makes are SDR graphics.
    assert upload["src"] == f"input_{index}_realtime" and upload["frame_color"] == config.Color().tags
    assert upload.get("source_color") == ({"colorspace": "smpte170m"} if spec.colorspace else None)
    assert decode["hwaccel_only_for_codecs"] == []
    (mixed,) = [s for s in app.mixer._sources if s.name == sid]
    assert mixed.packed_rgb and mixed.premultiplied_alpha and mixed.pixel_format == "bgra"
    assert nodes[f"mixer_otm_{sid}"]["frame_color"]["alpha_mode"] == "premultiplied"
    if source.get("kind") == "ndi":
        assert nodes[f"input_{index}"]["options"]["color_format"] == "bgra" and decode["options"] == {"threads": 1}
        return
    threads = spec.decode_threads or config.alpha_decode_threads(cfg.source(sid), cfg.sources, alpha.os.cpu_count() or 1)
    if spec.still:
        # One picture: read once, nothing restarts, and the same GPU frame is repeated behind an EOF guard.
        assert decode["options"]["threads"] == 1 and nodes[f"input_{index}"]["loop"] is False
        assert all("auto_restart" not in nodes[name] for name in (f"input_{index}", f"decode_{index}", f"alpha_upload_{index}"))
        guard, hold = nodes[f"alpha_still_{index}"], nodes[f"alpha_hold_{index}"]
        assert (guard["type"], guard["ignore_eof"], guard["src"]) == ("assume_video_format", True, upload["dst"])
        assert (guard["width"], guard["height"], guard["real_pixel_format"]) == (1920, 1080, "bgra")
        assert (hold["type"], hold["src"], hold["dst"], hold["fps"]) == ("repeat_last_frame", guard["dst"], f"input_{index}_bgra", "60/1")
        assert types.index("repeat_last_frame") < types.index("assume_video_format") < types.index("host_to_cuda")
    else:
        assert decode["options"] == {"threads": threads, "thread_type": "frame+slice"}
        assert (f"input_{index}_decoded", threads + alpha.DECODE_AHEAD_MARGIN) in app.avp.edges.plans
        assert upload["auto_restart"] == "group" and upload["dst"] == f"input_{index}_bgra"


UNREAD = [("/media/logo16.png", "rgba64be"), ("/media/paletted.png", "pal8"), ("/media/cineform.mov", "gbrap12le"),
          ("/media/scene.exr", "gbrapf32le"), ("/media/unprobed.mkv", "")]


@pytest.mark.parametrize("path,pix_fmt", UNREAD)
@pytest.mark.parametrize("mode", ["auto", "premultiplied"])
def test_a_layout_without_a_reader_keeps_the_fallback_chain(path, pix_fmt, mode, native_boundary, tmp_path, monkeypatch, caplog):
    """No GPU reader (or no probe): swscale to RGBA and FFmpeg's upload, reported, also on a YUVA canvas."""
    from pyplumber.mixer import application
    cfg = show({"path": path, "alpha": {"mode": mode}}, {"path": "/media/lower.mov", "alpha": True},
               canvas={"alpha_layer": "yuva"}, dsk={"keys": [{"id": "k", "source": "alpha0"}]})
    with caplog.at_level("WARNING", logger="mixer"):
        app, nodes = nodes_of(cfg, native_boundary, tmp_path, monkeypatch, probed={Path(path).name: pix_fmt})
    upstream = chain(nodes, nodes["mixer_otm_alpha0"])
    filters = [n for n in upstream if n["type"] == "filter_video"]
    assert [n["graph"] for n in filters] == [application.ALPHA_UPLOAD] == ["format=rgba,hwupload_cuda=pinned=1"]
    assert "host_to_cuda" not in [n["type"] for n in upstream] and filters[0]["name"] == "alpha_upload_2"
    assert nodes["decode_2"]["hwaccel_only_for_codecs"] == []
    if cfg.source("alpha0").alpha_params.still:
        # One picture, uploaded once and held like any still; the filter is told its rate.
        rate = nodes["alpha_rate_2"]
        assert (rate["type"], rate["src"], rate["fps"], filters[0]["src"]) == ("force_fps", "input_2_realtime", "60/1", rate["dst"])
        assert nodes["alpha_still_2"]["real_pixel_format"] == "rgba" and nodes["alpha_hold_2"]["dst"] == "input_2_rgba"
        assert "auto_restart" not in filters[0]
    else:
        assert filters[0]["src"] == "input_2_realtime" and filters[0]["auto_restart"] == "group" and "alpha_rate_2" not in nodes
    (mixed,) = [s for s in app.mixer._sources if s.name == "alpha0"]
    assert mixed.packed_rgb and mixed.pixel_format == "rgba" and mixed.premultiplied_alpha is (mode == "premultiplied")
    assert not mixed.color_tagged and mixed.color == config.Color()
    assert f"alpha input alpha0: pixel format {pix_fmt or 'unknown (not probed)'} has no GPU conversion" in caplog.text
    # The clip beside it has a reader: it is not on the fallback, and is the canvas's alpha layer.
    assert nodes["alpha_upload_3"]["type"] == "host_to_cuda" and "alpha1" not in caplog.text
    inputs = alpha.AlphaInputs(Engine({"alpha_upload_3": {"pixel_format": "yuva444p12le", "storage": "yuva"}}), cfg,
                               {"alpha0": "alpha_upload_2", "alpha1": "alpha_upload_3"}, {"alpha0": 4}, {"alpha0": pix_fmt})
    rows = {row["source"]: row for row in inputs.status()}
    assert rows["alpha0"] == {"source": "alpha0", "kind": "video", "alpha_label": "still" if path.endswith((".png", ".exr")) else "clip",
                              "layout": "fallback", "format": pix_fmt, "storage": "rgba", "mode": mode, "mode_override": None,
                              "decode_threads": 4}
    assert rows["alpha1"]["layout"] == "native" and rows["alpha1"]["format"] == "yuva444p12le"
    with pytest.raises(ValueError, match="'alpha0' plays through the fallback chain"):
        inputs.set({"source": "alpha0", "mode": "straight"})


def test_the_reader_families_by_name():
    for name in ("rgba", "bgra", "argb", "abgr", "rgb0", "0bgr", "yuva444p12le", "yuva444p10le", "yuva420p", "yuva422p10be",
                 "yuv420p", "yuvj444p", "yuv422p16le", "uyvy422"):
        assert alpha.is_native_layout(name), name
    for name in ("", "pal8", "rgba64be", "rgba64le", "ya8", "gbrap", "gbrap12le", "gbrapf32le", "rgb24", "gray", "rgb565le",
                 "nv12", "yuv410p", "cuda", "rgbaf32le", "yuva444p12le,extra"):
        assert not alpha.is_native_layout(name), name
    probes = []
    ndi = show({**NDI, "alpha": True}).source("gfx")
    assert alpha.fallback_layout(ndi, probe=probes.append) is None and not probes   # a sender is asked for BGRA
    clip = show({"path": "a.mov", "alpha": True}).source("alpha0")
    assert alpha.fallback_layout(clip, probe=lambda _path: "argb") is None
    assert alpha.fallback_layout(clip, probe=lambda _path: "pal8") == "pal8"
    assert alpha.fallback_layout(clip, probe=lambda _path: "") == ""


def test_a_source_without_alpha_keeps_its_chain(native_boundary, tmp_path, monkeypatch):
    cfg = show({"path": "/media/b.mp4"}, {**NDI})
    _app, nodes = nodes_of(cfg, native_boundary, tmp_path, monkeypatch)
    beside_alpha = show({"path": "/media/b.mp4"}, {**NDI}, {"path": "/media/lower.mov", "alpha": True},
                        {"path": "/media/logo16.png", "alpha": True})
    _app, mixed = nodes_of(beside_alpha, native_boundary, tmp_path, monkeypatch, probed={"logo16.png": "rgba64be"})
    opaque = [name for name in nodes if name.endswith(("_0", "_2", "_3")) or "cam" in name]
    assert opaque and all(nodes[name] == mixed[name] for name in opaque)
    assert not [name for name in nodes if name.startswith("alpha_")]
    assert nodes["decode_2"]["options"] == {"threads": 1} and "hwaccel_only_for_codecs" not in nodes["decode_2"]
    assert "color_format" not in nodes["input_3"]["options"]
    assert (nodes["ndi_upload_3"]["storage"], nodes["ndi_upload_3"]["dst"]) == ("nv12", "input_3_nv12")


def test_the_yuva_alpha_layer_is_the_canvas_own_storage_and_colour(native_boundary, tmp_path, monkeypatch):
    with pytest.raises(config.ConfigError, match="canvas.alpha_layer must be one of auto, bgra, yuva"):
        show(canvas={"alpha_layer": "rgba"})
    cfg = show({"path": "/media/lower.mov", "alpha": True}, canvas={"alpha_layer": "yuva", "working_format": "p010le", "color": "pq"})
    app, nodes = nodes_of(cfg, native_boundary, tmp_path, monkeypatch)
    upload = nodes["alpha_upload_2"]
    assert (upload["storage"], upload["canvas_format"], upload["canvas_color"]) == ("yuva", "p010le", "pq")
    assert upload["frame_color"] == cfg.out_color.tags and upload["dst"] == "input_2_p010le"
    (mixed,) = [s for s in app.mixer._sources if s.name == "alpha0"]
    assert not mixed.packed_rgb and mixed.color_tagged and mixed.color == cfg.out_color and mixed.pixel_format == "p010le"
    assert "mixer_color_alpha0" not in nodes


@pytest.mark.parametrize("working_format,expected", [("nv12", "bgra"), ("nv16", "bgra"), ("p010le", "yuva"), ("p210le", "yuva")])
def test_auto_stores_alpha_inputs_as_yuva_on_10_bit_canvases(working_format, expected, native_boundary, tmp_path, monkeypatch):
    """auto (the default): yuva on 10-bit canvases, bgra on 8-bit; an explicit storage is kept on any."""
    lower = {"path": "/media/lower.mov", "alpha": True}
    cfg = show(lower, canvas={"working_format": working_format})
    assert cfg.alpha_layer == expected == show(lower, canvas={"working_format": working_format, "alpha_layer": "auto"}).alpha_layer
    for explicit in ("bgra", "yuva"):
        assert show(lower, canvas={"working_format": working_format, "alpha_layer": explicit}).alpha_layer == explicit
    _app, nodes = nodes_of(cfg, native_boundary, tmp_path, monkeypatch)
    upload = nodes["alpha_upload_2"]
    assert upload["storage"] == expected and upload["dst"] == f"input_2_{working_format if expected == 'yuva' else 'bgra'}"


@pytest.mark.parametrize("working_format,alpha_layer,placed", [
    ("p010le", "auto", (100, 50)), ("p210le", "auto", (100, 51)), ("nv16", "yuva", (100, 51)), ("nv12", "yuva", (100, 50)),
    ("nv12", "auto", (101, 51)), ("p010le", "bgra", (101, 51))])
def test_a_yuva_stored_alpha_source_sits_on_the_chroma_grid_at_1_to_1(working_format, alpha_layer, placed):
    """Stored as YUVA and placed 1:1, a scene item or key moves to the chroma grid; bgra stays put."""
    canvas = {"working_format": working_format, "alpha_layer": alpha_layer}
    graphic = {"id": "gfx", "kind": "video", "path": "/media/lower.mov", "alpha": True, "width": 640, "height": 120}
    odd = {"source": "gfx", "dst": {"x": 101, "y": 51, "w": 640, "h": 120}}
    scene = {"id": "keyed", "items": [CONFIG["scenes"][0]["items"][0], odd]}
    cfg = config.parse({"canvas": {**CONFIG["canvas"], **canvas}, "sources": [*CONFIG["sources"], graphic], "scenes": [scene],
                        "renditions": [{"id": "record", "target": "program.ts"}],
                        "dsk": {"keys": [{"id": "k", **odd}]}})
    item = cfg.scenes[0].items[1]
    assert (item.dst.x, item.dst.y) == placed == (cfg.dsk_keys[0].item.dst.x, cfg.dsk_keys[0].item.dst.y)
    scaled = config.parse({"canvas": {**CONFIG["canvas"], **canvas}, "sources": [*CONFIG["sources"], graphic],
                           "scenes": [{"id": "s", "items": [{**odd, "dst": {"x": 101, "y": 51, "w": 320, "h": 60}}]}],
                           "renditions": [{"id": "record", "target": "program.ts"}]})
    assert (scaled.scenes[0].items[0].dst.x, scaled.scenes[0].items[0].dst.y) == (101, 51)   # scaled: its taps are computed


def test_every_browser_page_keeps_its_alpha(native_boundary, tmp_path, monkeypatch):
    app, nodes = nodes_of(show(), native_boundary, tmp_path, monkeypatch)
    assert nodes["input_1_to_cuda"]["drop_alpha"] is False
    (page,) = [s for s in app.mixer._sources if s.name == "page"]
    assert page.packed_rgb and page.premultiplied_alpha


def test_settings_list_alpha_sources_and_split_cpu_decoding_from_the_gpu():
    cfg = show({"path": "a.mov", "alpha": True}, {"path": "b.png", "alpha": True}, {**NDI, "alpha": True}, {"path": "c.mp4"})
    settings = cfg.settings()
    assert settings["source_counts"]["alpha"] == 4 and settings["source_counts"]["video"] == 4
    assert [(s["id"], s["kind"], s["alpha_label"], s["layout"]) for s in settings["alpha_sources"]] == [
        ("page", "browser", "web", "native"), ("alpha0", "video", "clip", "native"),
        ("alpha1", "video", "still", "still"), ("gfx", "ndi", "ndi", "native")]
    assert settings["alpha_sources"][1] == {"id": "alpha0", "kind": "video", "alpha_label": "clip", "layout": "native",
                                            "label": "alpha0", "width": 1920, "height": 1080, "on_demand": False}
    streams = {"/media/cam.mp4": {"codec": "hevc", "width": 1920, "height": 1080, "fps": 50.0},
               "a.mov": {"codec": "prores", "width": 1920, "height": 1080, "fps": 50.0},
               "c.mp4": {"codec": "h264", "width": 1280, "height": 720, "fps": 25.0}}
    # The still is decoded once and is in neither load (it is not probed at all).
    load = config.decode_load(cfg.sources, probe=streams.__getitem__)
    assert (load["count"], load["fps"], [c["codec"] for c in load["by_codec"]]) == (2, 75.0, ["h264", "hevc"])
    assert load["cpu_decode"] == {"count": 1, "fps": 50.0, "mpix_s": 103.68,
                                  "by_codec": [{"codec": "prores", "sources": 1, "fps": 50.0}]}
    assert "cpu_decode" not in config.decode_load(show().sources, probe=streams.__getitem__)


class Engine:
    """avplumber as mixer.alpha sees it: nodes with stats, and commands."""

    def __init__(self, stats):
        self.stats, self.commands, self.registered = stats, [], {}

    def node(self, name):
        engine = self

        class Node:
            def getObject(self, key):
                assert key == "stats"
                if engine.stats[name] is None:
                    raise RuntimeError("Node not created")
                return engine.stats[name]
        return Node()

    def executeCommandsFromString(self, text):
        self.commands.append(text)

    def registerControlCommand(self, name, callback, *flags):
        self.registered[name] = (callback, flags)


def test_alpha_status_and_the_live_mode_switch():
    cfg = show({"path": "a.mov", "alpha": True}, {"path": "b.png", "alpha": True})
    stats = {"pixel_format": "yuva444p12le", "storage": "bgra", "frames": 7, "copy_us": 2100, "upload_us": 700,
             "convert_us": 130, "alpha_mode": "auto", "premultiplied_source": False}
    engine = Engine({"alpha_upload_2": stats, "alpha_upload_3": {**stats, "pixel_format": "rgba", "frames": 1}})
    inputs = alpha.AlphaInputs(engine, cfg, {"alpha0": "alpha_upload_2", "alpha1": "alpha_upload_3"}, {"alpha0": 4})
    alpha.register_alpha_commands(engine, inputs)
    status, flags = engine.registered["mixer.alpha_status"]
    assert flags == (True, True)   # polled: not logged
    rows = json.loads(status(""))
    assert rows[0] == {"source": "page", "kind": "browser", "alpha_label": "web", "layout": "native"}
    assert rows[1] == {"source": "alpha0", "kind": "video", "alpha_label": "clip", "layout": "native",
                       "format": "yuva444p12le", "storage": "bgra", "mode": "auto", "mode_override": None,
                       "premultiplied_source": False, "frames": 7, "copy_us": 2100, "upload_us": 700, "convert_us": 130,
                       "decode_threads": 4}
    assert rows[2]["format"] == "rgba" and "decode_threads" not in rows[2]
    # A still's upload node ends with its file: its last stats stand.
    engine.stats["alpha_upload_3"] = None   # pyright: ignore[reportArgumentType]  # a node that has ended
    assert json.loads(status(""))[2]["format"] == "rgba"
    switch = engine.registered["mixer.alpha"][0]
    row = json.loads(switch(json.dumps({"source": "alpha0", "mode": "premultiplied"})))
    assert engine.commands == ['node.object.set alpha_upload_2 conversion {"alpha_mode": "premultiplied"}']
    assert row["mode_override"] == "premultiplied" and row["mode"] == "auto"
    for bad, message in (({"source": "page", "mode": "straight"}, "'page' is not an alpha input with a conversion"),
                         ({"source": "alpha0", "mode": "shaped"}, "mode must be one of")):
        with pytest.raises(ValueError, match=message):
            inputs.set(bad)
    assert len(engine.commands) == 1


# ---- Setup: the "Alpha clip" source type (demos/mixer) ----

def setup_modules():
    from demos.mixer import prepare_demo, setup_runtime
    from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType
    return setup_runtime, prepare_demo, INSTANCE_PROFILES[InstanceType.GEFORCE]


def alpha_setup(setup_runtime, **changes):
    return {**setup_runtime.desktop_preset(24), "weights": [10, 0, 0, 0, 4, 4, 0, 0, 0, 2], "source_count": 20,
            "dsk": [], "clean_feed": False, "graphics_pack": "off", **changes}


def test_setup_offers_alpha_clips_as_the_tenth_source_type():
    setup_runtime, _prepare, profile = setup_modules()
    recipe = setup_runtime.recipe_for(profile, alpha_setup(setup_runtime, alpha_format="qtrle"))
    assert recipe["inputs"][9] == {"id": "alpha", "kind": "generated", "color": "sdr", "chroma": "444", "alpha": "qtrle", "weight": 2}
    assert recipe["layouts"]["alpha_overlay"] == 2
    # Settings saved before alpha clips: nine weights and no format.
    old = {k: v for k, v in alpha_setup(setup_runtime).items() if k != "alpha_format"}
    migrated = setup_runtime.recipe_for(profile, {**old, "weights": old["weights"][:9], "source_count": 18})["setup"]
    assert migrated["weights"] == [10, 0, 0, 0, 4, 4, 0, 0, 0, 0] and migrated["alpha_format"] == "prores4444"
    with pytest.raises(ValueError, match="alpha_format must be one of prores4444, qtrle, png_still, png_seq, tga_seq, key_fill"):
        setup_runtime.recipe_for(profile, alpha_setup(setup_runtime, alpha_format="vp9_alpha"))
    with pytest.raises(ValueError, match="Provide 10 integer source weights"):
        setup_runtime.recipe_for(profile, alpha_setup(setup_runtime, weights=[1] * 11))


def _desktop_gpus():
    from demos.mixer.gpu_spec import GpuSpec
    # An RTX 5080 with a show's worth of VRAM free, one with little, and a Turing card (T4 reference).
    return [GpuSpec("RTX 5080", "12.0", 16303, 11200, 2, 2, True), GpuSpec("RTX 5080", "12.0", 16303, 3000, 2, 2, True),
            GpuSpec("RTX 2060", "7.5", 6144, 5000, 1, 1, True)]


@pytest.mark.parametrize("mode", ["8:420", "8:422", "10:420", "10:422"])
def test_alpha_clips_are_the_cpu_decode_limit_on_every_canvas_and_gpu(mode):
    """for_mode keeps the CPU limit on every canvas; a detected desktop GPU keeps the desktop's figures."""
    from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType, geforce_profile
    setup_runtime, _prepare, desktop = setup_modules()
    bit_depth, chroma = int(mode[:-4]), mode[-3:]
    for profile in [*INSTANCE_PROFILES.values(), *map(geforce_profile, _desktop_gpus())]:
        limits = setup_runtime.for_mode(profile, bit_depth, chroma)
        assert limits["alpha_clips"] == profile["alpha_clips"]
        assert "scaled_from" not in profile or profile["alpha_clips"] == INSTANCE_PROFILES[InstanceType.GEFORCE]["alpha_clips"]
        for fps in (25, 30, 50, 60):
            limit = limits["alpha_clips"][fps]
            assert limit > 0
            assert setup_runtime.source_counts(limits, limit, [0] * 9 + [1], fps)[9] == limit
            with pytest.raises(ValueError, match=f"Alpha clips is limited to {limit}; enable another source type"):
                setup_runtime.source_counts(limits, limit + 1, [0] * 9 + [1], fps)
    # More than the limit asked for beside other sources: the rest of the show takes the difference.
    counts = setup_runtime.source_counts(desktop, 20, [10, 0, 0, 0, 0, 0, 0, 0, 0, 10], fps=50)
    assert (counts[9], counts[0], sum(counts)) == (2, 18, 20)
    with pytest.raises(ValueError, match="Alpha clips is limited to 0"):
        setup_runtime.source_counts({**desktop, "alpha_clips": {}}, 2, [0] * 9 + [1], fps=25)


def test_a_show_above_its_canvas_keeps_its_alpha_clips_and_their_keys():
    """92 sources asked on a desktop 8-bit 4:2:2 canvas: lowered to its limit, the clips to the CPU's."""
    from demos.mixer.instance_profiles import geforce_profile
    setup_runtime, _prepare, _profile = setup_modules()
    profile = geforce_profile(_desktop_gpus()[0])
    keys = [{"source": "alpha:0", "place": "lower_third", "on": False}, {"source": "alpha:1", "place": "bug_right", "on": False}]
    settings = {**setup_runtime.desktop_preset(96, profile), "fps": 25, "bit_depth": 8, "chroma": "422", "source_count": 92,
                "weights": [40, 0, 0, 20, 16, 8, 0, 0, 0, 8], "dsk_keys": keys, "graphics_pack": "off"}
    recipe = setup_runtime.recipe_for(profile, settings)
    saved = recipe["setup"]
    assert saved["source_count"] == setup_runtime.source_limit(profile, 25, 8, "422") - len(saved["dsk"]) < 92
    assert saved["weights"] == settings["weights"] and recipe["dsk_keys"] == keys
    assert recipe["inputs"][9]["weight"] == profile["alpha_clips"][25] == 4


@pytest.mark.parametrize("fmt, suffix", [("prores4444", ".mov"), ("qtrle", ".mov"), ("png_still", ".png"),
                                         # A sequence is a directory, named with its pictures' pattern.
                                         ("png_seq", "/%04d.png"), ("tga_seq", "/%04d.tga")])
def test_the_generated_show_has_alpha_sources_and_lays_them_over_video(fmt, suffix, tmp_path, monkeypatch):
    setup_runtime, prepare_demo, profile = setup_modules()
    recipe = setup_runtime.recipe_for(profile, alpha_setup(setup_runtime, alpha_format=fmt))
    doc, jobs, allocation = prepare_demo.plan(recipe, tmp_path, ffmpeg="ffmpeg-of-the-image")
    assert allocation["alpha"] == 2
    clips = [s for s in doc["sources"] if s.get("alpha")]
    assert [(s["id"], s["kind"], s["width"], s["height"]) for s in clips] == [("alpha_000", "video", 1920, 1080), ("alpha_001", "video", 1920, 1080)]
    assert [s["path"] for s in clips] == [str(tmp_path / "assets" / "alpha_v1_2s" / f"alpha_00{i}_{pattern}_{fmt}{suffix}")
                                          for i, pattern in enumerate(("lower3rd", "shapes"))]
    cfg = config.parse(doc)
    assert all(cfg.source(s["id"]).has_alpha and cfg.source(s["id"]).alpha_params.still == (fmt == "png_still") for s in clips)
    # Rendered by alpha_test_media, one job a clip, in the format asked for.
    rendered = []
    monkeypatch.setattr(prepare_demo, "render_alpha", lambda *args: rendered.append(args))
    for path, writer in jobs.items():
        if "alpha_v1" in str(path):
            writer(path)
    assert [(args[1], args[2], args[3], args[4]) for args in rendered] == [
        (fmt, "lower3rd", 2, "ffmpeg-of-the-image"), (fmt, "shapes", 2, "ffmpeg-of-the-image")]
    # An overlay scene lays a source with alpha (a page or a clip) over one without, blended.
    overlays = [scene for scene in doc["scenes"] if scene["id"].startswith("alpha_overlay")]
    with_alpha = {s["id"] for s in doc["sources"] if s["kind"] == "browser" or s.get("alpha")}
    assert overlays and all(scene["items"][1].get("blend") and scene["items"][1]["source"] in with_alpha
                            and scene["items"][0]["source"] not in with_alpha for scene in overlays)
    assert {scene["items"][1]["source"] for scene in overlays} & {"alpha_000", "alpha_001"}
    # A Setup row names a clip by its place among them.
    ids = [s["id"] for s in doc["sources"]]
    assert setup_runtime.alpha_ref(1) == "alpha:1" and setup_runtime.resolve_alpha_ref("alpha:1", ids) == "alpha_001"
    for bad in ("alpha:2", "alpha:x", "page:0"):
        with pytest.raises(ValueError, match="alpha clips"):
            setup_runtime.resolve_alpha_ref(bad, ids)


def test_alpha_test_media_writes_one_clip_in_a_setup_format(tmp_path, monkeypatch):
    from demos.mixer import alpha_test_media
    ran = []
    monkeypatch.setattr(alpha_test_media, "master", lambda ffmpeg, out, pattern, frames: ran.append((pattern, frames)) or out / "m.nut")
    monkeypatch.setattr(alpha_test_media, "_run", lambda cmd, **kw: ran.append(cmd))
    alpha_test_media.render_one("ffmpeg", tmp_path / "logo.png", "png_still", "lower3rd", 2)
    assert ran[0] == ("lower3rd", 50)
    assert ran[1][-7:] == ["-frames:v", "1", "-c:v", "png", "-pix_fmt", "rgba", str(tmp_path / "logo.png")]
    # A sequence is written into the directory asked for, under its pictures' pattern.
    alpha_test_media.render_one("ffmpeg", tmp_path / "bug", "tga_seq", "shapes", 1)
    assert (tmp_path / "bug").is_dir() and ran[3][-1] == str(tmp_path / "bug" / "%04d.tga")
    # A key and fill pair is two files, each one call: ordinary video of the colour, and of the alpha as luma.
    monkeypatch.setattr(alpha_test_media, "encoders", lambda ffmpeg: {"libx264"})
    for part, graph in (("fill", "format=rgba,format=yuv420p"), ("key", "format=rgba,alphaextract,format=yuv420p")):
        alpha_test_media.render_one("ffmpeg", tmp_path / f"{part}.mp4", f"key_fill:{part}", "lower3rd", 1)
        assert ran[-1][-5:] == ["-vf", graph, "-c:v", "libx264", str(tmp_path / f"{part}.mp4")]
    assert set(setup_modules()[1].ALPHA_FORMATS) - {"key_fill"} <= set(alpha_test_media.FORMATS)


def test_setup_makes_a_key_and_fill_pair_of_two_files(tmp_path, monkeypatch):
    setup_runtime, prepare_demo, profile = setup_modules()
    recipe = setup_runtime.recipe_for(profile, alpha_setup(setup_runtime, alpha_format="key_fill"))
    doc, jobs, _allocation = prepare_demo.plan(recipe, tmp_path, ffmpeg="ffmpeg-of-the-image")
    clip = next(s for s in doc["sources"] if s.get("alpha"))
    stem = str(tmp_path / "assets" / "alpha_v1_2s" / "alpha_000_lower3rd_key_fill")
    assert (clip["path"], clip["alpha"]) == (stem + "_fill.mp4", {"layout": "key_fill", "key": stem + "_key.mp4"})
    assert config.parse(doc).source("alpha_000").alpha_label == "k+f"
    rendered = []
    monkeypatch.setattr(prepare_demo, "render_alpha", lambda *args: rendered.append((args[0].name, args[1], args[2])))
    for path, writer in jobs.items():
        if "alpha_000" in str(path):
            writer(path)
    assert rendered == [("alpha_000_lower3rd_key_fill_fill.mp4", "key_fill:fill", "lower3rd"),
                        ("alpha_000_lower3rd_key_fill_key.mp4", "key_fill:key", "lower3rd")]
