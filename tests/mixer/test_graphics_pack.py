"""The broadcast graphics pack (demos/mixer/graphics_pack) and the Alpha DSK demo preset built on it.
ALPHA_DEMO_VPX_FFMPEG names an FFmpeg with libvpx to also write and check the WebM variants."""
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PIL")

from demos.mixer import graphics_pack, prepare_demo   # noqa: E402
from demos.mixer import setup_runtime as demo_setup   # noqa: E402
from demos.mixer.graphics_pack import catalog, graphics, media   # noqa: E402
from demos.mixer.graphics_pack.graphics import Tick   # noqa: E402
from demos.mixer.instance_profiles import INSTANCE_PROFILES, InstanceType   # noqa: E402
from pyplumber.mixer import config as mixer_config   # noqa: E402
from pyplumber.mixer.config import CANVAS_RATES, MAX_SOURCES, parse_rate, rate_weight   # noqa: E402
from pyplumber.mixer.gui.setup_runtime import SetupRuntime   # noqa: E402
from pyplumber.mixer.thumbnail import PER_BANK   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "demos" / "mixer_alpha" / "demo.alpha-dsk.json"
NO_FFMPEG = "/nonexistent/ffmpeg"   # plans with the baseline formats (catalog.BASELINE)
GEFORCE, L4, T4 = (INSTANCE_PROFILES[t] for t in (InstanceType.GEFORCE, InstanceType.NVIDIA_L4_CUARRAY, InstanceType.TESLA_T4))
WHOLE_RATES = (25, 30, 50, 60)


def recipe(**changes):
    return {**json.loads(RECIPE.read_text()), **changes}


def at_rate(fps, **changes):
    r = recipe(**changes)
    return {**r, "canvas": {**r["canvas"], "fps": fps}}


def planned(tmp_path, **changes):
    doc, jobs, _ = prepare_demo.plan(recipe(**changes), tmp_path, ffmpeg=NO_FFMPEG)
    return doc, jobs, mixer_config.parse(doc)


def scene(doc, scene_id):
    return next(s for s in doc["scenes"] if s["id"] == scene_id)


def key(doc, key_id):
    return next(k for k in doc["dsk"]["keys"] if k["id"] == key_id)


# ---------- the show ----------

def test_the_preset_show(tmp_path):
    """More than four keys, a stinger wipe, a flattened combo keyed and reused, an upstream key,
    scenes inside scenes inline and flattened, and every scene and source labelled."""
    doc, _, cfg = planned(tmp_path)
    keys = doc["dsk"]["keys"]
    assert len(keys) == 7 and all(k.get("label") for k in keys) and all(k["id"].startswith("pack_") for k in keys)
    assert [k.id for k in cfg.dsk_keys if k.on] == ["pack_combo", "pack_ticker"]
    # Graphics sit at their own size: a corner, not the whole frame; the combo sits where it was authored.
    for k in keys:
        if k["id"] != "pack_combo":
            assert "position" in k and "dst" not in k
    sponsor = key(doc, "pack_sponsor")
    assert sponsor["rotation"] == -6 and sponsor["scale"] == 0.75
    assert not cfg.dsk_budget.over
    # The stinger is a media wipe, selected first, never a live source.
    assert [w["id"] for w in doc["wipes"]] == ["stinger", "diagonal", "panels"]
    stinger = doc["wipes"][0]
    assert stinger["path"].endswith("/media_wipes/graphics_pack_v3_25fps_full_stinger_r2_prores4444.mov")
    assert stinger["duration_seconds"] == 2 and stinger["name"] == "Stinger (ProRes 4444 10-bit)"
    assert cfg.default_wipe == "stinger" and cfg.transition == "cut"
    assert all(s["path"] != stinger["path"] and "stinger" not in s["id"] for s in doc["sources"])
    assert all(k["source"] != stinger["path"] and "stinger" not in k["id"] for k in doc["dsk"]["keys"])
    # The graphics package: one flattened combo, keyed and reused as a scene layer, rendered once.
    package = scene(doc, "gfx_package")
    assert package["flatten"] and package["label"].startswith("Graphics package (combo")
    assert {i["id"] for i in package["items"]} == {"l3", "logo", "live", "clock"}
    assert key(doc, "pack_combo")["source"] == "gfx_package"
    assert any(i["source"] == "gfx_package" for i in scene(doc, "gfx_cam_package")["items"])
    assert cfg.settings()["scene_info"]["gfx_package"]["keyed_by"] == ["pack_combo"]
    assert [f.id for f in cfg.flattened if f.built] == ["gfx_studio_wide_flat", "gfx_package"]
    alpha = {s.id for s in cfg.sources if s.has_alpha}
    upstream = [i for i in scene(doc, "gfx_l3_upstream")["items"] if i["source"] in alpha]
    assert upstream and upstream[0]["id"] == "l3"
    info = cfg.settings()["scene_info"]
    assert info["gfx_pip_inline"]["uses"] == [{"scene": "gfx_studio_wide", "flattened": False}]
    assert info["gfx_pip_flat"]["uses"] == [{"scene": "gfx_studio_wide_flat", "flattened": True}]
    assert info["gfx_studio_wide"]["used_by"] == ["gfx_pip_inline", "gfx_two_box"]
    assert [i["source"] for i in scene(doc, "gfx_two_box")["items"]].count("gfx_studio_wide") == 2
    # The same items, one flattened: a use never changes a scene's flatten.
    assert scene(doc, "gfx_studio_wide")["items"] == scene(doc, "gfx_studio_wide_flat")["items"]
    assert not scene(doc, "gfx_studio_wide")["flatten"]
    assert all(s.label and s.description for s in cfg.scenes if s.id.startswith("gfx_"))
    assert "scene re-entry, flattened" in scene(doc, "gfx_pip_flat")["label"]
    assert "gfx_studio_wide_flat" in scene(doc, "gfx_pip_flat")["description"]
    cards = [i for i in scene(doc, "gfx_formats")["items"] if i["source"].startswith("card_")]
    assert {i["source"] for i in cards} == {f"card_{f}" for f in catalog.GALLERY if f in catalog.BASELINE}
    assert "PNG sequence" in scene(doc, "gfx_formats")["description"]
    # The six cameras are the generic demo's NVDEC clips, named as such; every graphic is a file with alpha.
    assert [s.id for s in cfg.sources if s.kind == "video" and not s.has_alpha] == [f"sdr420_{i:03d}" for i in range(6)]
    assert "camera 1 (sdr420_000, NVDEC video)" in scene(doc, "gfx_cam_full")["description"]
    # The preset's own scenes come first: one full screen per camera, the first on program at start.
    assert doc["initial_scene"] == doc["scenes"][0]["id"] and not doc["initial_scene"].startswith("gfx_")


def test_fewer_cameras_are_cycled_and_the_gallery_is_optional(tmp_path):
    doc, _, cfg = planned(tmp_path, source_count=2, inputs=[{**recipe()["inputs"][0], "weight": 2}],
                          graphics_pack={"gallery": False})
    grid = scene(doc, "gfx_cam_grid")["items"]
    assert [i["source"] for i in grid] == ["sdr420_000", "sdr420_001", "sdr420_000", "sdr420_001"]
    assert not any(s["id"].startswith("card_") for s in doc["sources"])
    assert "gfx_formats" not in {s["id"] for s in doc["scenes"]}


def test_formats_this_ffmpeg_cannot_write_are_left_out_never_mislabelled(tmp_path):
    _, _, info, skipped = media.plan(tmp_path, str, graphics_pack.PACK_VERSION, fps=25, short=True, gallery=True,
                                     ffmpeg=NO_FFMPEG)
    assert {e["format"] for e in info.values()} <= catalog.BASELINE
    assert any(s.startswith("ProRes 4444 12-bit: ") for s in skipped)
    assert any(s.startswith("WebM VP9 alpha: ") for s in skipped)
    # The score and weather bugs fall back, and their labels follow the file.
    assert info["gfx_bug_score"]["label"] == "ProRes 4444 10-bit"
    assert info["gfx_bug_weather"]["label"] == "PNG sequence"


def test_scene_edits_flatten_add_and_remove_and_a_cycle_names_its_path(tmp_path):
    doc, _, cfg = planned(tmp_path, scene_edits={
        "gfx_studio_wide": {"flatten": True},
        "gfx_cam_full": {"added": [{"id": "scene_gfx_package", "source": "gfx_package", "place": "pip_top_right"}]}})
    assert next(s for s in cfg.scenes if s.id == "gfx_studio_wide").flatten
    assert scene(doc, "gfx_cam_full")["items"][-1]["source"] == "gfx_package"
    with pytest.raises(mixer_config.ConfigError,
                       match="cannot contain itself: gfx_studio_wide -> gfx_pip_inline -> gfx_studio_wide"):
        planned(tmp_path, scene_edits={"gfx_studio_wide": {"added": [{"id": "x", "source": "gfx_pip_inline", "place": "full"}]}})


class _Runtime(SetupRuntime):
    def plan(self, recipe):
        return prepare_demo.plan(recipe, self.media_dir, ffmpeg=NO_FFMPEG)


class _LiveMixer:
    """The bridge as Setup's scene edits meet it: mixer.scene_edit refused with the mixer's words,
    or applied (mixer.scene_edit_status)."""
    def __init__(self):
        self.requests, self.refuse, self.changed = [], None, 0

    def scene_edit(self, request):
        from pyplumber.mixer.control import AvpProtocolError
        if self.refuse:
            raise AvpProtocolError(f"500 ERROR: ConfigError: {self.refuse}")
        self.requests.append(request)
        return {"edit": len(self.requests), "state": "applying"}

    def scene_edit_status(self):
        return {"revision": len(self.requests), "last": {"edit": len(self.requests), "state": "applied", "warnings": []}}

    def show_changed(self):
        self.changed += 1


def test_setup_applies_a_scene_edit_live_then_keeps_it_and_keeps_nothing_refused(tmp_path):
    (tmp_path / "recipe.json").write_text(json.dumps(recipe()))
    mixer = _LiveMixer()
    runtime = _Runtime(tmp_path / "media", tmp_path / "recipe.json", bridge=mixer, profile={})
    runtime.config_path.parent.mkdir(parents=True, exist_ok=True)
    runtime.config_path.write_text(json.dumps(runtime.plan(recipe())[0]))   # the running show
    assert runtime.edit_scene("gfx_studio_wide", flatten=True)["edits"] == {"flatten": True}
    reply = runtime.edit_scene("gfx_cam_full", add={"source": "gfx_studio_wide", "place": "pip_bottom_left"})
    assert reply["applied"] and reply["edits"] == {
        "added": [{"id": "scene_gfx_studio_wide", "source": "gfx_studio_wide", "place": "pip_bottom_left"}]}
    # The mixer got the stored id, so a restart names the item as the running show does.
    assert mixer.requests[-1] == {"scene": "gfx_cam_full", "add": {"source": "gfx_studio_wide", "place": "pip_bottom_left",
                                                                   "id": "scene_gfx_studio_wide"}}
    show = json.loads(runtime.config_path.read_text())
    assert scene(show, "gfx_cam_full")["items"][-1]["id"] == "scene_gfx_studio_wide" and scene(show, "gfx_studio_wide")["flatten"]
    before = (tmp_path / "recipe.json").read_text(), runtime.config_path.read_text()
    # The planner refuses a cycle before the mixer is asked; the mixer refuses what it cannot do live.
    with pytest.raises(mixer_config.ConfigError, match="cannot contain itself"):
        runtime.edit_scene("gfx_studio_wide", add={"source": "gfx_pip_inline", "place": "full"})
    mixer.refuse = "a scene would draw 'cam_1' 2 times; the show was built with 1 pad for it"
    with pytest.raises(ValueError, match="2 times; the show was built with 1 pad"):
        runtime.edit_scene("gfx_cam_full", remove="scene_gfx_studio_wide")
    assert ((tmp_path / "recipe.json").read_text(), runtime.config_path.read_text()) == before
    mixer.refuse = None
    assert runtime.edit_scene("gfx_cam_full", remove="scene_gfx_studio_wide")["edits"] == {}
    assert runtime.status()["scene_edits"] == {"gfx_studio_wide": {"flatten": True}, "gfx_cam_full": {}}
    assert mixer.changed == 3


# ---------- pictures at every rate ----------

@pytest.mark.parametrize("fps", CANVAS_RATES)
@pytest.mark.parametrize("scale", (1.0, 0.25))
def test_every_graphic_is_a_whole_number_of_frames_of_its_seconds_at_its_rate(fps, scale):
    rate = Fraction(parse_rate(fps))
    for name, spec in {**catalog.SPECS, "card": catalog.CARD}.items():
        clip = spec.clip_rate(fps)
        # The slow graphics at exactly half a 50 or 60 fps canvas: each picture twice, 2:2.
        assert clip == (rate / 2 if rate_weight(rate) >= 50 and not spec.full_rate else rate), name
        if name == "ticker":
            continue   # its loop is its text over its step, not its seconds (the ticker's test)
        frames = spec.frames(fps, scale)
        if not spec.seconds:
            assert frames == 1
            continue
        exact = spec.seconds * scale * clip
        assert abs(frames - exact) < 1 if clip.denominator > 1 or exact % 1 else frames == exact, name
        assert spec.loop_seconds(fps, scale) == Fraction(frames) / clip
    assert catalog.SPECS["ticker"].clip_rate(fps) == catalog.SPECS["l3_guest"].clip_rate(fps) == rate


@pytest.mark.parametrize("fps", CANVAS_RATES)
@pytest.mark.parametrize("scale", (1.0, 0.25))
def test_the_stinger_is_clear_at_both_ends_covers_its_cut_and_lasts_its_frames_exactly(fps, scale):
    stinger = graphics.GRAPHICS["stinger"]
    frames, rate, draw = stinger.pictures(fps, scale, "ProRes 4444 10-bit - stinger")
    assert (frames % 2 == 0 or scale != 1) and rate == Fraction(parse_rate(fps))   # a full-length cut between two pictures
    assert not draw(0)[..., 3].any() and not draw(frames - 1)[..., 3].any()
    for n in (frames // 2 - 1, frames // 2, frames // 2 + 1):   # the wipe's cut, under the cover
        assert draw(n)[..., 3].min() == 255, n
        # Captioned only while it covers the whole frame.
        assert (draw(n) != np.asarray(stinger.draw(Tick(n, frames, 2)))).any()
    assert not (draw(0) != np.asarray(stinger.draw(Tick(0, frames, 2)))).any()
    # The wipe lasts its pictures over its rate: 2.002 s at the NTSC rates.
    assert stinger.spec.loop_seconds(fps, scale) == Fraction(frames) / rate


@pytest.mark.parametrize("fps", CANVAS_RATES)
@pytest.mark.parametrize("scale", (1.0, catalog.SHORT))
def test_the_ticker_moves_the_same_whole_number_of_pixels_on_every_picture_last_to_first_included(fps, scale):
    ticker = graphics.GRAPHICS["ticker"]
    frames, rate, _ = ticker.pictures(fps, scale, "")
    step = graphics.ticker_step(rate, scale)
    # The HTML ticker's speed: 4 px a picture up to 30 fps, 2 above; the short mode 4 times as far.
    assert step * scale == (4 if rate <= 30 else 2)
    # One copy of the text per loop, a whole number of steps long.
    assert step * frames == graphics.ticker_parts()[2].width
    assert ticker.loop_seconds(fps, scale) == Fraction(frames) / rate
    rows = slice(14, 64)                       # the text band, clear of the caption at the bottom
    picture = lambda n: np.asarray(ticker.draw(Tick(n % frames, frames, catalog.SPECS["ticker"].seconds)))[rows]
    for n in (0, 1, frames // 2, frames - 2, frames - 1):
        a, b = picture(n), picture(n + 1)
        assert (b[:, 200:1900 - step] == a[:, 200 + step:1900]).all(), (fps, n)
        assert (b[:, 200:1900] != a[:, 200:1900]).any(), (fps, n)


def test_a_graphic_placed_between_pixels_is_resampled_and_keeps_its_colour():
    box = graphics.plate((8, 4), (200, 100, 50, 255), radius=0)
    whole, between = graphics.blank((16, 4)), graphics.blank((16, 4))
    graphics.put(whole, box, 3.0004, 0)   # a rounding error away from pixel 3: copied as it is
    graphics.put(between, box, 3.25, 0)
    assert np.array_equal(np.asarray(whole)[:, 3:11], np.asarray(box))
    row = np.asarray(between)[1]
    assert row[:, 3].tolist()[2:13] == [0, 191, 255, 255, 255, 255, 255, 255, 255, 63, 0]   # 3/4 and 1/4 of a pixel
    # No dark fringe on the soft edges: the colour is the box's, up to the rounding of a quarter-opaque pixel.
    assert np.abs(row[3:12, :3].astype(int) - (200, 100, 50)).max() <= 2


@pytest.mark.parametrize("fps", WHOLE_RATES)
def test_the_clock_shows_each_second_for_exactly_its_rate_in_pictures(fps):
    spec = catalog.SPECS["bug_clock"]
    frames, rate = spec.frames(fps), spec.clip_rate(fps)
    seconds = [int(Tick(n, frames, spec.seconds).s) for n in range(frames)]
    assert seconds == [s for s in range(6) for _ in range(int(rate))]


def test_the_guest_lower_third_keeps_its_timing_in_seconds_at_every_rate():
    # In from its first second, clear from 5 s to the end of its 6 s loop, at every rate.
    guest = graphics.GRAPHICS["l3_guest"]
    for fps in CANVAS_RATES:
        frames, rate, _ = guest.pictures(fps, 1.0, "")
        clear = [n for n in range(int(rate), frames) if not np.asarray(guest.draw(Tick(n, frames, 6)))[..., 3].any()]
        assert clear == list(range(clear[0], frames)) and abs(clear[0] / rate - 5) <= Fraction(1, 10), fps


# ---------- the show at every rate, in the Setup budgets ----------

def generic_with_pack(profile, total, fps, pack="on", **changes):
    return demo_setup.recipe_for(profile, {**demo_setup.desktop_preset(total, profile), "fps": fps, "graphics_pack": pack,
                                           "source_thumbnails": True, **changes})


@pytest.mark.parametrize("fps", CANVAS_RATES)
@pytest.mark.parametrize("total", (96, 192))
def test_the_pack_fits_the_desktop_shows_inside_their_total_at_every_rate(tmp_path, fps, total):
    built = generic_with_pack(GEFORCE, total, fps)
    doc, _, _ = prepare_demo.plan(built, tmp_path, ffmpeg=NO_FFMPEG)
    cfg = mixer_config.parse(doc)
    pack = [s for s in doc["sources"] if s["id"].startswith(("gfx_", "card_"))]
    assert len(pack) == graphics_pack.cost(fps, False).sources
    # Beside the show's own sources and pages within the instance's limit; at the limit, out of the
    # show's total, so the 192-input show keeps its three thumbnail banks.
    assert len(doc["sources"]) == built["source_count"] + 4 + len(pack) <= demo_setup.source_limit(GEFORCE, fps)
    if total == 192 and rate_weight(parse_rate(fps)) <= 30:
        assert len(doc["sources"]) == 192 and -(-len(doc["sources"]) // PER_BANK) == 3
    assert len(doc["sources"]) + len(cfg.flattened) <= MAX_SOURCES
    assert not cfg.dsk_budget.over
    ids = [k["id"] for k in doc["dsk"]["keys"]]
    assert len(ids) == len(set(ids))
    # With the key pages on air the pack's keys wait for the operator: the pages sit in the same places.
    assert not any(k.get("on") for k in doc["dsk"]["keys"] if k["id"].startswith("pack_"))
    assert len([s for s in doc["scenes"] if s["id"].startswith("gfx_")]) == graphics_pack.cost(fps, False).scenes
    assert len(doc["scenes"]) <= GEFORCE["max_scenes"]
    assert doc["wipes"][0]["id"] == "stinger" and cfg.default_wipe == "stinger"


@pytest.mark.parametrize("fps", CANVAS_RATES)
def test_the_wipe_library_fits_the_mixer_wipe_cache_at_every_rate(tmp_path, fps, capsys):
    doc, _, _ = prepare_demo.plan(at_rate(fps), tmp_path, ffmpeg=NO_FFMPEG)
    rate = Fraction(parse_rate(fps))
    stinger = catalog.SPECS["stinger"]
    sizes = {"stinger": stinger.size[0] * stinger.size[1] * 4 * stinger.frames(fps)}
    sizes.update({w: 960 * 540 * 4 * -(-2 * rate // 1) for w in prepare_demo.WIPE_NAMES})
    budget = prepare_demo.MixerOptions.wipe_cache_mb * 1048576
    kept = [w["id"] for w in doc["wipes"]]
    assert sum(sizes[w] for w in kept) <= budget
    assert graphics_pack.cost(fps, True).wipe_bytes == sizes["stinger"]
    # At 59.94 and 60 the stinger takes the place of the second generic wipe, and the log says so.
    assert kept == (["stinger", "diagonal"] if rate_weight(rate) == 60 else ["stinger", "diagonal", "panels"])
    assert ("Wipe left out: Sliding panels" in capsys.readouterr().out) == (rate_weight(rate) == 60)


def test_a_wipe_cache_too_small_for_the_first_wipe_is_an_error_naming_the_figures():
    wipes = [({"id": "stinger", "name": "Stinger"}, 300 << 20), ({"id": "diagonal", "name": "Diagonal"}, 100 << 20)]
    with pytest.raises(ValueError, match="wipe stinger takes 300 MiB decoded, above the 256 MiB wipe cache"):
        prepare_demo.fit_wipes(wipes, 256 << 20)
    assert [w["id"] for w in prepare_demo.fit_wipes(wipes, 400 << 20)] == ["stinger", "diagonal"]


def test_the_preset_and_a_generic_show_get_the_same_pack_from_one_builder(tmp_path):
    preset, _, _ = prepare_demo.plan(recipe(), tmp_path, ffmpeg=NO_FFMPEG)
    generic = recipe(source_count=12, inputs=[{**recipe()["inputs"][0], "weight": 12}], scene_count=40,
                     layouts={"fullscreen": 1, "grid_4": 1})
    other, _, _ = prepare_demo.plan(generic, tmp_path, ffmpeg=NO_FFMPEG)
    part = lambda doc, what, prefix: [x for x in doc[what] if x["id"].startswith(prefix)]
    for what, prefix in (("sources", ("gfx_", "card_")), ("scenes", "gfx_")):
        assert part(preset, what, prefix) == part(other, what, prefix)
    assert preset["dsk"] == other["dsk"] and preset["wipes"] == other["wipes"]


@pytest.mark.parametrize("orientation, mode, reason", [
    ("portrait", (8, "420"), "landscape"),
    ("landscape", (10, "420"), "8-bit SDR"),
    ("landscape", (10, "422"), "8-bit SDR"),
])
def test_the_pack_is_refused_with_the_reason_on_a_canvas_it_does_not_go_on(orientation, mode, reason):
    settings = {**demo_setup.alpha_dsk_preset(GEFORCE), "orientation": orientation, "bit_depth": mode[0], "chroma": mode[1]}
    assert reason in demo_setup.pack_refusal(orientation, *mode)
    with pytest.raises(ValueError, match=reason):
        demo_setup.recipe_for(GEFORCE, settings)
    # One rule: Setup's table of refusals is the predicate's, which the planner applies too.
    assert demo_setup.pack_status()["refused"][f"{orientation} {mode[0]}:{mode[1]}"] == demo_setup.pack_refusal(orientation, *mode)
    width, height = (1080, 1920) if orientation == "portrait" else (1920, 1080)
    assert graphics_pack.supports({"width": width, "height": height, "working_format": demo_setup.working_format(*mode)})
    assert {k for k, v in demo_setup.pack_status()["refused"].items() if v is None} == {"landscape 8:420", "landscape 8:422"}


def test_a_pack_that_leaves_no_room_for_a_source_is_refused_naming_the_pack():
    # Room for 20 sources at 25 fps: the pack's 11 graphics leave 9, with its gallery's 27 none.
    small = {**GEFORCE, "sources": {**GEFORCE["sources"], 25: 20}}
    settings = {**demo_setup.alpha_dsk_preset(GEFORCE), "fps": 25}
    assert demo_setup.recipe_for(small, {**settings, "graphics_pack": "on"})["source_count"] == 6
    with pytest.raises(ValueError, match="^The graphics pack with its format gallery needs room for at least one source at 25 fps: "
                                         "its 27 graphics take all 20 this instance has$"):
        demo_setup.recipe_for(small, settings)
    with pytest.raises(ValueError, match="its 11 graphics take all 9 this instance has beside the key pages$"):
        demo_setup.recipe_for({**small, "sources": {25: 13}}, {**settings, "graphics_pack": "on", "dsk": list(demo_setup.DSK_PAGES)})


@pytest.mark.parametrize("profile", (GEFORCE, L4, T4), ids=("geforce", "l4", "t4"))
@pytest.mark.parametrize("fps", WHOLE_RATES)
@pytest.mark.parametrize("pack", ("on", "gallery"))
def test_the_pack_reserves_its_decodes_and_cpu_and_the_show_stays_within_every_limit(profile, fps, pack):
    cost = graphics_pack.cost(fps, pack == "gallery")
    cpu = profile["alpha_clips"][fps]
    # A mix of every 8-bit 4:2:0 kind, alpha clips included, asked for more than fits.
    weights = [60, 0, 0, 0, 30, 20, 0, 0, 0, 40]
    settings = {**demo_setup.desktop_preset(192, profile), "fps": fps, "graphics_pack": pack, "dsk": [],
                "weights": weights, "source_count": sum(weights), "scene_count": 100}
    if cost.cpu_units > cpu:
        with pytest.raises(ValueError, match="needs 2 alpha clip units of CPU decoding"):
            demo_setup.recipe_for(profile, settings)
        return
    built = demo_setup.recipe_for(profile, settings)
    counts = [s["weight"] for s in built["inputs"]]
    assert counts[0] + cost.nvdec <= profile["nvdec_decodes"][fps]
    assert counts[9] + cost.cpu_units <= cpu
    assert built["source_count"] + cost.sources <= demo_setup.source_limit(profile, fps)
    assert built["graphics_pack"] == {"gallery": pack == "gallery"}


def test_a_key_row_on_an_alpha_clip_the_pack_takes_the_room_of_is_refused_by_the_planner():
    # Four alpha clips at 25 fps on the GeForce; the pack's CPU decoding leaves three.
    settings = {**demo_setup.desktop_preset(96, GEFORCE), "fps": 25, "dsk": [], "clean_feed": False, "source_count": 50,
                "weights": [10, 0, 0, 0, 0, 0, 0, 0, 0, 40], "dsk_keys": [{"source": "alpha:3", "place": "full", "on": True}]}
    assert demo_setup.show_counts(demo_setup.recipe_for(GEFORCE, {**settings, "graphics_pack": "off"}))[9] == 4
    with pytest.raises(ValueError, match="^A key uses Alpha clip 4, which this setup does not have: add the source or remove the key$"):
        demo_setup.recipe_for(GEFORCE, {**settings, "graphics_pack": "on"})


def test_the_scene_count_leaves_room_for_the_pack_scenes(tmp_path, caplog):
    maximum = GEFORCE["max_scenes"] - graphics_pack.cost(25, True).scenes
    assert demo_setup.recipe_for(GEFORCE, {**demo_setup.alpha_dsk_preset(GEFORCE), "scene_count": maximum})["scene_count"] == maximum
    # Above it the scenes are lowered to it, as the Setup page lowers its field, and the log says so.
    runtime = demo_setup.SetupRuntime(tmp_path, tmp_path / "demo.json", SimpleNamespace(port=7777), InstanceType.TESLA_T4)
    maximum = T4.get("max_scenes", 192) - graphics_pack.cost(25, True).scenes
    with caplog.at_level("INFO", logger="setup"):
        built = runtime.make_recipe({**demo_setup.alpha_dsk_preset(T4), "scene_count": maximum + 1})
    assert built["scene_count"] == built["setup"]["scene_count"] == maximum
    assert f"scene_count lowered from {maximum + 1} to {maximum}" in caplog.text


def test_setup_offers_the_demo_preset_and_saved_demo_settings_load_as_it(tmp_path):
    built = demo_setup.recipe_for(T4, demo_setup.alpha_dsk_preset(T4))
    assert built["graphics_pack"] == {"gallery": True} and built["clean_feed"] and built["canvas"]["working_format"] == "nv12"
    assert "graphics_pack" not in demo_setup.recipe_for(T4, demo_setup.DEFAULT_SETTINGS)
    # Saved as the former fixed show: the pack with its gallery, the rest as saved; nine weights still load.
    old = {**demo_setup.alpha_dsk_preset(T4), "show": "alpha_dsk", "scene_count": 1, "weights": [6, *[0] * 8]}
    old.pop("graphics_pack")
    loaded = demo_setup.current_settings(T4, old)
    assert loaded["graphics_pack"] == "gallery" and "show" not in loaded and len(loaded["weights"]) == 10
    assert demo_setup.recipe_for(T4, old)["graphics_pack"] == {"gallery": True}
    generic = {**demo_setup.DEFAULT_SETTINGS, "weights": [8, 4, 2, 0, 2, 0, 0, 0, 0, 0]}
    generic.pop("graphics_pack")
    assert demo_setup.current_settings(T4, generic)["graphics_pack"] == "off"
    status = demo_setup.pack_status()
    assert status["cost"]["60000/1001"]["gallery"] == vars(graphics_pack.cost("60000/1001", True))


# ---------- storage ----------

@pytest.mark.parametrize("fps, name", [(25, "25fps"), ("30000/1001", "29.97fps"), ("60000/1001", "59.94fps"), (60, "60fps")])
def test_media_is_stored_by_version_rate_and_length_and_found_again(tmp_path, fps, name):
    sources, jobs, info, _ = media.plan(tmp_path, str, 2, fps=fps, short=False, gallery=False, ffmpeg=NO_FFMPEG)
    folder = f"graphics_pack_v2_{name}_full"
    assert all(Path(s["path"]).is_relative_to(tmp_path / "assets" / folder) for s in sources)
    assert info["wipe_stinger"]["path"] == str(tmp_path / "media_wipes" / f"{folder}_stinger_r2_prores4444.mov")
    again = media.plan(tmp_path, str, 2, fps=fps, short=False, gallery=False, ffmpeg=NO_FFMPEG)[1]
    assert list(again) == list(jobs)
    short = media.plan(tmp_path, str, 2, fps=fps, short=True, gallery=False, ffmpeg=NO_FFMPEG)[1]
    assert not set(short) & set(jobs)
    bumped = media.plan(tmp_path, str, 3, fps=fps, short=False, gallery=False, ffmpeg=NO_FFMPEG)[1]
    assert all("graphics_pack_v3_" in str(p) for p in bumped)


def test_prepare_removes_the_media_of_other_pack_versions_only(tmp_path, monkeypatch):
    # Version 3: the 29.97 and 59.94 fps files of version 2 were drawn at 19001/317 fps.
    keep = [tmp_path / "assets" / f"graphics_pack_v3_{r}_full" for r in ("25fps", "59.94fps")]
    assert keep[1].name == media.folder_name(graphics_pack.PACK_VERSION, "60000/1001", False)
    old = [tmp_path / "assets" / "graphics_pack_v1_25fps_full",
           tmp_path / "assets" / "graphics_pack_v2_59.94fps_short", tmp_path / "assets" / "graphics_pack_v2_29.97fps_full",
           tmp_path / "media_wipes" / "graphics_pack_v1_25fps_full_stinger_r2_prores4444.mov",
           tmp_path / "media_wipes" / "graphics_pack_v2_59.94fps_short_stinger_r2_prores4444.mov"]
    stingers = [p for p in old if p.suffix == ".mov"]
    for path in keep + [p for p in old if p not in stingers]:
        path.mkdir(parents=True)
    stingers[0].parent.mkdir()
    for path in stingers:
        path.write_bytes(b"x")
    (tmp_path / "media_wipes" / "synthetic_v2_diagonal_960x540_25fps.mov").write_bytes(b"x")
    assert graphics_pack.stale(tmp_path) == sorted(old)
    # prepare removes them before it writes anything.
    monkeypatch.setattr(prepare_demo, "plan", lambda *args, **kwargs: ({"sources": [], "scenes": []}, {}, {}))
    monkeypatch.setattr(prepare_demo.shutil, "which", lambda name: name)
    prepare_demo.prepare({}, tmp_path)
    assert all(p.exists() for p in keep) and not any(p.exists() for p in old)
    assert (tmp_path / "media_wipes" / "synthetic_v2_diagonal_960x540_25fps.mov").exists()


# ---------- generated files ----------

ALPHA_PIX = ("yuva", "rgba", "bgra", "argb", "abgr", "gbrap", "ya8", "ya16", "pal8")


def probe(path, entries="stream=pix_fmt,width,height,r_frame_rate:stream_tags=alpha_mode"):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-count_packets",
                          "-show_entries", "stream=nb_read_packets", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["streams"][0]


def frame_times(path):
    """Each decoded picture's time in seconds, exact."""
    out = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                     "stream=time_base:frame=pts", "-of", "json", str(path)],
                                    capture_output=True, text=True, check=True).stdout)
    base = Fraction(out["streams"][0]["time_base"])
    return [frame["pts"] * base for frame in out["frames"]]


def decoded(path, ffmpeg, size, decoder=(), frames=None):
    """The RGBA pictures of *path*, the first *frames* (None: all)."""
    count = ["-frames:v", str(frames)] if frames else []
    raw = subprocess.run([ffmpeg, "-v", "error", *decoder, "-i", str(path), *count, "-f", "rawvideo",
                          "-pix_fmt", "rgba", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 4)


@pytest.fixture
def ffmpeg():
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("requires FFmpeg and ffprobe")
    return shutil.which("ffmpeg")


def write(tmp_path, ffmpeg, fps, graphic_ids):
    """The graphics *graphic_ids* (source or wipe ids) written in short mode at *fps*: {id: info}."""
    _, jobs, info, _ = media.plan(tmp_path, str, graphics_pack.PACK_VERSION, fps=fps, short=True, gallery=False,
                                  ffmpeg=ffmpeg)
    wanted = {info[i]["path"].replace("/%04d.png", "").replace("/%04d.tga", "") for i in graphic_ids}
    for path, writer in jobs.items():
        if str(path) in wanted:
            prepare_demo.ensure_asset(path, writer)
    return {i: info[i] for i in graphic_ids}


@pytest.mark.parametrize("fps", ["60", "60000/1001", "30000/1001"])
def test_a_graphic_has_its_rates_exact_timestamps_and_moves_evenly_and_a_slow_one_runs_at_half(tmp_path, ffmpeg, fps):
    """Exact at 59.94 and 29.97 too: 60000/1001, never Matroska's millisecond 19001/317."""
    rate = Fraction(parse_rate(fps))
    written = write(tmp_path, ffmpeg, fps, ["gfx_ticker", "gfx_l3_news"])
    ticker = Path(written["gfx_ticker"]["path"])
    assert Fraction(probe(ticker)["r_frame_rate"]) == rate
    times = frame_times(ticker)
    assert len(times) == written["gfx_ticker"]["frames"] and set(np.diff(times)) == {1 / rate}
    pictures = decoded(ticker, ffmpeg, catalog.TICKER_SIZE)[:, 14:64]
    step = graphics.ticker_step(rate, catalog.SHORT)   # written in short mode
    assert step * len(pictures) == graphics.ticker_parts()[2].width
    for a, b in zip(pictures, [*pictures[1:], pictures[0]]):   # the loop's last picture to its first too
        assert (b[:, 200:1900 - step] == a[:, 200 + step:1900]).all()
    slow = rate / 2 if rate > 30 else rate
    news = Path(written["gfx_l3_news"]["path"])
    assert Fraction(probe(news)["r_frame_rate"]) == slow and set(np.diff(frame_times(news))) == {1 / slow}
    assert written["gfx_l3_news"]["seconds"] == Fraction(written["gfx_l3_news"]["frames"]) / slow


def test_generated_files_exist_and_decode_with_alpha(tmp_path, nvenc):
    vpx = os.environ.get("ALPHA_DEMO_VPX_FFMPEG")
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg   # the nvenc fixture found it
    doc, jobs, _ = prepare_demo.plan(recipe(generation={"seconds": 2, "short": True}), tmp_path, ffmpeg=ffmpeg,
                                     vpx_ffmpeg=vpx)
    for path, writer in jobs.items():
        if "graphics_pack_v" in str(path):   # the cameras are the generic demo's, tested there
            prepare_demo.ensure_asset(path, writer)
    with_alpha = [s for s in doc["sources"] if s.get("alpha")]
    assert len(with_alpha) >= len(catalog.SHOW_FORMATS) + len(catalog.BASELINE)
    for source in with_alpha:
        path = Path(source["path"])
        if "%" in path.name:
            assert sorted(path.parent.iterdir()), source["id"]
            path = sorted(path.parent.iterdir())[0]
        assert path.is_file(), source["id"]
        stream = probe(path)
        if source["alpha"].get("layout") == "key_fill":
            key = probe(source["alpha"]["key"])
            assert (key["width"], key["height"], key["nb_read_packets"]) == \
                (stream["width"], stream["height"], stream["nb_read_packets"]), source["id"]
            continue
        webm = path.suffix == ".webm"
        assert stream.get("tags", {}).get("alpha_mode") == "1" if webm else stream["pix_fmt"].startswith(ALPHA_PIX), \
            (source["id"], stream)
        decoder = ["-c:v", "libvpx-vp9" if "vp9" in path.name else "libvpx"] if webm else []
        # A WebM is written by the FFmpeg with libvpx: ALPHA_DEMO_VPX_FFMPEG, or the plain one when it has libvpx.
        alpha = decoded(path, (vpx or ffmpeg) if webm else ffmpeg, (source["width"], source["height"]), decoder, frames=1)[0][..., 3]
        # Real transparency: clear, opaque, and soft edges and translucent plates in between.
        assert alpha.min() == 0 and alpha.max() >= 250 and ((alpha > 16) & (alpha < 240)).any(), source["id"]
    # The stinger wipe as written: clear first and last frames, opaque at its midpoint (the cut).
    stinger = decoded(doc["wipes"][0]["path"], ffmpeg, catalog.STINGER_SIZE)[..., 3]
    assert len(stinger) == catalog.SPECS["stinger"].frames(25, 0.25)
    assert not stinger[0].any() and not stinger[-1].any() and stinger[len(stinger) // 2].min() >= 250
