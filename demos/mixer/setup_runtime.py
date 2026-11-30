"""Synthetic source allocation and measured demo capacity policies."""
from contextlib import suppress
from dataclasses import asdict
from functools import lru_cache
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Literal, TypedDict

from . import gpu_spec, graphics_pack, ndi_senders, prepare_demo
from .demo_recipe import (DEFAULT_KEYED, DSK_PAGES, KEYED_SHARES, allocate, check_key_sources, generated, missing_refs, resolve_ref,
                          validate_dsk, validate_keyed)
from .instance_profiles import INSTANCE_PROFILES, InstanceType, geforce_profile, mxl_sources
from pyplumber.composition.nodes import MAX_INPUTS
from pyplumber.mixer.color import TRANSFER_TAGS
from pyplumber.mixer.thumbnail import is_thumbnail
from pyplumber.mixer.config import CANVAS_RATES, parse, parse_rate, rate_number, rate_weight
from pyplumber.mixer.gui.storage import write_atomic
from pyplumber.mixer.gui.telemetry import _static_facts
from pyplumber.mixer.gui.setup_runtime import (
    SetupRuntime as BaseSetupRuntime, for_mode, extra_aux_limit as output_limit,
)

log = logging.getLogger("setup")
DEMO_DIR = Path(__file__).resolve().parent
# The demo is 1080p only: every source is a unique 1920x1080 input, in either orientation.
PROGRAM_SIZE = (1920, 1080)


class SetupSettings(TypedDict):
    """The setup page's settings, exactly the keys recipe_for accepts."""
    orientation: str
    fps: int | str   # an int, or an NTSC rate as an exact rational ("30000/1001")
    bit_depth: int
    chroma: str
    source_count: int
    scene_count: int
    layout: str
    keyed_scenes: dict[str, Any]   # demo_recipe.DEFAULT_KEYED's keys: the keyed scenes of the mix
    weights: list[int]
    encodes: dict[str, dict[str, Any]]
    dsk: list[str]
    dsk_keys: list[dict[str, Any]]   # keys of the show's other alpha sources, and the pages as one combo (demo_recipe.validate_dsk)
    clean_feed: bool
    extra_aux: int
    browser_motion: str
    decode_mix: str
    source_thumbnails: bool
    alpha_format: str
    graphics_pack: str   # PACK_CHOICES: the broadcast graphics pack added to the show, with its format gallery or without


DEFAULT_SETTINGS = SetupSettings(orientation="portrait", fps=60, bit_depth=10, chroma="422",
                                 source_count=16, scene_count=32, layout="balanced", keyed_scenes=dict(DEFAULT_KEYED), weights=[8, 4, 2, 0, 2, 0, 0, 0, 0, 0],
                                 encodes={}, dsk=[], dsk_keys=[], clean_feed=False, extra_aux=0, browser_motion="static",
                                 decode_mix="profile", source_thumbnails=False, alpha_format="prores4444",
                                 graphics_pack="off")
# The graphics pack (demos/mixer/graphics_pack): off, on, or on with its 16-card format gallery.
PACK_CHOICES = ("off", "on", "gallery")


def alpha_dsk_preset(profile=None):
    """The Alpha DSK demo: the graphics pack with its format gallery over six decoded camera clips,
    each with a full-screen scene, on a landscape 1080p25 SDR 4:2:0 canvas with the clean feed on."""
    return {**DEFAULT_SETTINGS, "orientation": "landscape", "fps": 25, "bit_depth": 8, "chroma": "420",
            "source_count": 6, "scene_count": 6, "layout": "fullscreen", "weights": [6, *[0] * (len(SOURCE_TYPES) - 1)],
            "clean_feed": True, "graphics_pack": "gallery"}
# The source types a show is mixed of, by their index in "weights". The table is fixed: a new type
# is appended, and saved settings with fewer weights have none of the later types.
SOURCE_TYPES = ("sdr420", "hlg420", "hlg422", "sdr422", "browser", "sdr420_raw", "hlg420_raw", "sdr_mxl", "sdr_ndi",
                "alpha")
ALPHA_WEIGHT = SOURCE_TYPES.index("alpha")
# What an "Alpha clip" source is: prepare_demo.ALPHA_FORMATS, one format for all of a show's clips.
ALPHA_FORMATS = tuple(prepare_demo.ALPHA_FORMATS)


def alpha_ref(index: int) -> str:
    """How a Setup row (a key, a keyed scene) names the show's alpha clip *index*: ``alpha:<n>``."""
    return f"alpha:{index}"


def resolve_alpha_ref(ref: str, source_ids) -> str:
    """The source id ``alpha:<n>`` stands for among the show's *source_ids*: its n-th alpha clip."""
    return resolve_ref(ref, {"alpha": generated(source_ids, SOURCE_TYPES[ALPHA_WEIGHT])})
# What the SDR 4:2:0 group's clips are coded as: the profile's choice (the qualified show; HLG clips
# are always HEVC), H.264 with the same low-delay references, or a mix of both codecs and reference
# structures, cycled per source by prepare_demo (hevc and h264 low delay, then hevc and h264 with
# B-frames). H.264 loads NVDEC about 2.3 times as much as HEVC per stream (2026-11-02, L4), so a
# mix changes the decode capacity; the profiles' limits are measured with the profile's codec.
DECODE_MIXES = {"profile": {}, "h264": {"codec": "h264"},
                "mixed": {"codecs": ["hevc", "h264"], "gops": ["low_delay", "low_delay", "b_frames", "b_frames"]}}



# Desktop show sizes, total inputs with the four keys and the graphics pack's graphics: 96 and 192
# are the former Low and High.
DESKTOP_SIZES = (24, 48, 96, 192)
# The desktop shows carry the graphics pack, without its format gallery, so a first show has graphics with alpha.
DESKTOP_PACK = graphics_pack.cost(25, False)


def desktop_preset(total: int | Literal["low", "high"], profile=None):
    """A 1080p25 SDR desktop show of *total* inputs ("low" is 96, "high" 192): the four keys, the
    graphics pack's graphics and, for the rest, decoded videos, raw NV12 and browser pages as 120, 32
    and 36 of the former 192-input show; with source thumbnails and as many extra AUX outputs as fit."""
    total = {"low": 96, "high": 192}[total] if isinstance(total, str) else total
    decoded, pages, raw = allocate(total - len(DSK_PAGES) - DESKTOP_PACK.sources, [120, 36, 32])
    return {**DEFAULT_SETTINGS, "orientation": "landscape", "fps": 25, "bit_depth": 8, "chroma": "420",
            "scene_count": min(256, (profile or {"max_scenes": 256}).get("max_scenes", 192)) - DESKTOP_PACK.scenes,
            "source_count": decoded + pages + raw, "weights": [decoded, 0, 0, 0, pages, raw, 0, 0, 0, 0],
            "dsk": list(DSK_PAGES), "clean_feed": True, "graphics_pack": "on",
            # Source thumbnails and every extra AUX output the encoders have room for: applying a show
            # lowers extra_aux to that room (setup_runtime.extra_aux_limit), as the page does.
            "source_thumbnails": True, "extra_aux": 30}


def desktop_fits(profile, preset):
    """Every input of *preset*, the graphics pack's too, within the profile's 25 fps decode, browser,
    upload, CPU decoding and source limits: recipe_for would otherwise scale the show down rather than
    refuse it."""
    decoded, pages, raw = preset["weights"][0], preset["weights"][4], preset["weights"][5]
    keys = len(preset["dsk"])
    return (decoded + DESKTOP_PACK.nvdec <= profile["nvdec_decodes"][25] and pages + keys <= browser_limit(profile, 25)
            and raw <= profile["raw_upload_units"][25]
            and DESKTOP_PACK.cpu_units <= profile.get("alpha_clips", {}).get(25, 0)
            and preset["source_count"] + keys + DESKTOP_PACK.sources <= source_limit(profile, 25)
            and preset["scene_count"] + DESKTOP_PACK.scenes <= profile.get("max_scenes", 192))


def desktop_suggested(profile):
    """The largest desktop size that fits a profile scaled to its GPU; the smallest when none fits
    or the GPU was not found (an unscaled profile)."""
    fitting = [n for n in DESKTOP_SIZES if desktop_fits(profile, desktop_preset(n, profile))]
    return fitting[-1] if fitting and "scaled_from" in profile else DESKTOP_SIZES[0]


def _in_range(profile, kbps):
    low, high = profile["nvenc"]["bitrate_kbps"]
    return min(max(kbps, low), high)


def current_settings(profile, settings):
    """Saved *settings* in the current shape, every program encode filled in. Saved before extra
    aux outputs, they had none; the browser frames in flight the page no longer sets go, and the show
    takes the frame rate's default (config.default_browser_frame_queue); one program bitrate_kbps
    sets the SDR program and its clean copy, the HLG program in the defaults' ratio to it; seven to
    nine weights, saved before MXL, NDI or alpha clip sources, have none of them."""
    if not isinstance(settings, dict):
        return settings
    weights = settings.get("weights")
    encodes, legacy = settings.get("encodes", {}), settings.get("bitrate_kbps")
    if not isinstance(encodes, dict) or len(encodes) > 64:
        raise ValueError("encodes must map at most 64 output ids to their preset and bitrate_kbps")
    defaults = profile["nvenc"]["defaults"]
    # Bound a legacy integer before converting to float; JSON can carry arbitrarily large ints.
    scale = (min(max(legacy, 0), profile["nvenc"]["bitrate_kbps"][1]) / defaults["sdr"]["bitrate_kbps"]
             if type(legacy) is int else 1)
    programs = {o: {**e, "bitrate_kbps": _in_range(profile, round(e["bitrate_kbps"] * scale))}
                for o, e in defaults.items() if o != "aux"}
    encodes = {**programs, "extra": dict(defaults["aux"]), **encodes}
    encodes = {o: {"codec": "hevc_nvenc" if o == "hdr" else "h264_nvenc", **e} if isinstance(e, dict) else e
               for o, e in encodes.items()}
    # Saved as the former fixed Alpha DSK demo show ("show": "alpha_dsk"): its counts with the graphics pack and its gallery.
    pack = "gallery" if settings.get("show") == "alpha_dsk" else DEFAULT_SETTINGS["graphics_pack"]
    return {"extra_aux": 0, "browser_motion": "static", "decode_mix": "profile", "source_thumbnails": False, "dsk_keys": [],
            "alpha_format": DEFAULT_SETTINGS["alpha_format"], "keyed_scenes": dict(DEFAULT_KEYED), "graphics_pack": pack,
            **{k: v for k, v in settings.items() if k not in ("browser_frame_queue", "browser_ring_size", "bitrate_kbps", "show")},
            "encodes": encodes, **({"weights": [*weights, *[0] * (len(SOURCE_TYPES) - len(weights))]}
                                   if isinstance(weights, list) and 7 <= len(weights) < len(SOURCE_TYPES) else {})}


def extra_aux_limit(profile, cfg, encodes):
    return output_limit(profile, cfg, encodes, reserve_clean=True)


def working_format(bit_depth, chroma):
    """The canvas's working format for Setup's mode."""
    return {(8, "420"): "nv12", (8, "422"): "nv16", (10, "420"): "p010le", (10, "422"): "p210le"}[bit_depth, chroma]


def pack_refusal(orientation, bit_depth, chroma):
    """Why the graphics pack cannot go on Setup's canvas, or None (graphics_pack.supports)."""
    width, height = PROGRAM_SIZE if orientation == "landscape" else PROGRAM_SIZE[::-1]
    return graphics_pack.supports({"width": width, "height": height, "working_format": working_format(bit_depth, chroma)})


@lru_cache(maxsize=1)
def pack_status():
    """What the Setup page knows of the graphics pack: its Cost at each rate (per PACK_CHOICES but
    off), and why each orientation and mode refuses it ("<orientation> <bit depth>:<chroma>"). Fixed:
    built once for every status the page polls."""
    return {"cost": {str(fps): {choice: asdict(graphics_pack.cost(fps, choice == "gallery")) for choice in PACK_CHOICES[1:]}
                     for fps in CANVAS_RATES},
            "refused": {f"{o} {d}:{c}": pack_refusal(o, d, c)
                        for o in ("portrait", "landscape") for d in (8, 10) for c in ("420", "422")}}


def browser_limit(profile, fps):
    return profile.get("browser_windows_by_fps", {}).get(rate_weight(fps), profile["browser_windows"])


def source_limit(profile, fps, bit_depth=8, chroma="420"):
    """The instance's per-rate total scaled by the canvas's share, never above what the NVDEC,
    browser and upload caps carry together (v210 inputs only on a 4:2:2 canvas). An unsupported
    pair (8-bit 4:2:2) is refused by the mode checks in recipe_for."""
    profile = for_mode(profile, bit_depth, chroma)
    fps = rate_weight(fps)
    total = int(profile["sources"][fps] * profile["mode_share"].get(f"{bit_depth}:{chroma}", 1.0))
    return min(total, profile["nvdec_decodes"][fps] + browser_limit(profile, fps) + profile["raw_upload_units"][fps]
               + (profile["hlg_v210"] if chroma == "422" else 0))



def source_counts(profile, total, weights, fps=25, reserved_browsers=0, reserved_nvdec=0, reserved_alpha=0):
    """*reserved_browsers* are downstream-key pages: browser inputs outside the weighted mix;
    *reserved_nvdec* and *reserved_alpha* NVDEC decodes and alpha clip units of the graphics pack."""
    counts = allocate(total, weights)
    fps = rate_weight(fps)
    # P010 uses twice the upload bytes of NV12, an MXL input takes one unit; SDR/HDR decode share NVDEC.
    for indices, costs, limit, name in (
            ((2, 3), (1, 1), profile["hlg_v210"], "4:2:2 upload"),
            ((4,), (1,), browser_limit(profile, fps) - reserved_browsers, "Browser"),
            ((0, 1), (1, 1), profile["nvdec_decodes"][fps] - reserved_nvdec, "Combined NVDEC"),
            ((8,), (1,), profile.get("ndi_sources", {}).get(fps, 0), "NDI"),
            # CPU-decoded: what the host's cores decode beside the show (instance_profiles.py).
            ((ALPHA_WEIGHT,), (1,), profile.get("alpha_clips", {}).get(fps, 0) - reserved_alpha, "Alpha clips"),
            ((5, 6, 7), (1, 2, 1), profile["raw_upload_units"][fps], "Raw 4:2:0 upload units")):
        group = [(i, cost) for i, cost in zip(indices, costs) if i < len(weights)]
        if sum(counts[i] * cost for i, cost in group) > limit:
            size = min(limit, sum(counts[i] for i, _ in group))
            while True:
                capped = allocate(size, [weights[i] for i, _ in group]) if size else [0] * len(group)
                if sum(n * cost for n, (_, cost) in zip(capped, group)) <= limit:
                    break
                size -= 1
            remaining = [0 if i in indices else w for i, w in enumerate(weights)]
            if not any(remaining):
                raise ValueError(f"{name} is limited to {limit}; enable another source type")
            counts = source_counts(profile, total - size, remaining, fps, reserved_browsers, reserved_nvdec, reserved_alpha)
            for (i, _), count in zip(group, capped):
                counts[i] = count
            break
    return counts



def show_counts(recipe):
    """The sources of each type a show built by recipe_for has (its inputs' weights, by SOURCE_TYPES; a recipe
    saved before a type has none of it). setup.html loads, reviews and compares with these, never with the
    saved weights allocated again: those are proportions once recipe_for lowered source_count, and the
    profile the page has may not be the one that built the show."""
    weights = {source["id"]: source["weight"] for source in recipe["inputs"]}
    return [weights.get(kind, 0) for kind in SOURCE_TYPES]


def recipe_for(profile, settings):
    """Accept only the bounded generic setup controls, never paths or commands; *profile* is the
    instance's entry in INSTANCE_PROFILES."""
    settings = current_settings(profile, settings)
    if not isinstance(settings, dict) or set(settings) != set(DEFAULT_SETTINGS):
        raise ValueError("Expected orientation, fps, source_count, scene_count, bit_depth, chroma, layout and weights")
    for key, choices in (("orientation", ("portrait", "landscape")),
                         ("fps", CANVAS_RATES),   # the NTSC rates use the 30/60 fps capacity (rate_weight)
                         ("bit_depth", (8, 10)),
                         ("chroma", ("420", "422")),
                         ("browser_motion", prepare_demo.BROWSER_MOTIONS),
                         ("decode_mix", tuple(DECODE_MIXES)),
                         ("layout", ("balanced", "grids", "fullscreen"))):
        if (not any(type(settings[key]) is type(c) and settings[key] == c for c in choices)
                if key == "fps" else settings[key] not in choices or key == "bit_depth" and type(settings[key]) is not int):
            raise ValueError(f"Unsupported {key}")
    dsk = settings["dsk"]
    pack = settings["graphics_pack"]
    if pack not in PACK_CHOICES:
        raise ValueError(f"graphics_pack must be one of {', '.join(PACK_CHOICES)}")
    refused = pack != "off" and pack_refusal(settings["orientation"], settings["bit_depth"], settings["chroma"])
    if refused:
        raise ValueError(refused)
    # The pack's sources, scenes, decodes and CPU decoding come out of the same budgets as the show's own.
    cost = graphics_pack.cost(settings["fps"], pack == "gallery") if pack != "off" else graphics_pack.NO_COST
    rate, label = rate_weight(settings["fps"]), rate_number(parse_rate(settings["fps"]))
    name = f"The graphics pack{' with its format gallery' if pack == 'gallery' else ''}"
    for what, need, have in (("NVDEC decodes", cost.nvdec, for_mode(profile, settings["bit_depth"], settings["chroma"])["nvdec_decodes"][rate]),
                             ("alpha clip units of CPU decoding", cost.cpu_units, profile.get("alpha_clips", {}).get(rate, 0))):
        if need > have:
            raise ValueError(f"{name} needs {need} {what} at {label} fps; this instance has {have}")
    # Only the pages are sources of their own; the rows key sources the show has anyway. The pack's
    # keys are keys too, so a clean feed needs no page or row with it.
    validate_dsk(dsk, settings["clean_feed"] and pack == "off", settings["dsk_keys"])
    if not isinstance(settings["clean_feed"], bool):
        raise ValueError("clean_feed must be a boolean")
    validate_keyed(settings["keyed_scenes"])
    # Key pages are sources too: they take their share of the same budget, as the pack's scenes take
    # theirs of the scenes. A show above the limit of its rate and canvas is scaled down to it, not
    # refused, as the Setup page lowers its fields: switching 110 SDR inputs at 30 fps to a 10-bit
    # canvas keeps the mix at the capacity of the new mode. The recipe's "setup" holds what was built.
    room = source_limit(profile, settings["fps"], settings["bit_depth"], settings["chroma"]) - len(dsk)
    limit = room - cost.sources
    if limit < 1 <= room:   # as the Setup page explains its pack toggle
        raise ValueError(f"{name} needs room for at least one source at {label} fps: its {cost.sources} graphics take "
                         f"all {room} this instance has{' beside the key pages' if dsk else ''}")
    for key, maximum in (("source_count", limit), ("scene_count", profile.get("max_scenes", 192) - cost.scenes)):
        value = settings[key]
        if type(value) is int and value > maximum >= 1:
            settings = {**settings, key: maximum}
        elif type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{key} must be an integer from 1 to {maximum}")
    # 30: parse_aux_buses's cap on all buses. The NVENC budget bounds it further once the show's own
    # buses are known (SetupRuntime.apply).
    if type(settings["extra_aux"]) is not int or not 0 <= settings["extra_aux"] <= 30:
        raise ValueError("extra_aux must be an integer from 0 to 30")
    if type(settings["source_thumbnails"]) is not bool:
        raise ValueError("source_thumbnails must be true or false")
    low, high = profile["nvenc"]["bitrate_kbps"]
    for output, encode in settings["encodes"].items():
        if not isinstance(encode, dict) or encode.get("codec") not in ("h264_nvenc", "hevc_nvenc"):
            raise ValueError(f"encodes.{output}: codec must be h264_nvenc or hevc_nvenc")
        if output == "hdr" and encode["codec"] != "hevc_nvenc":
            raise ValueError("Program HDR requires hevc_nvenc (Main10)")
        presets = profile["nvenc"]["pct_per_fps"]["hevc" if encode["codec"] == "hevc_nvenc" else "h264"]
        if set(encode) != {"codec", "preset", "bitrate_kbps"} or encode["preset"] not in presets:
            raise ValueError(f"encodes.{output} must have a preset of {', '.join(presets)} and a bitrate_kbps")
        if type(encode["bitrate_kbps"]) is not int or not low <= encode["bitrate_kbps"] <= high:
            raise ValueError(f"encodes.{output}: bitrate_kbps must be an integer from {low} to {high}")
    weights = settings["weights"]
    # Weights are proportions for allocate(). The page sends source counts up to the profile's most,
    # a desktop preset its show's own counts (60 decoded of 96, before the show is sized to the GPU),
    # so only the mixer's input limit bounds one. The decode and session checks below bound what runs.
    most = MAX_INPUTS
    if (not isinstance(weights, list) or len(weights) != len(SOURCE_TYPES)
            or any(type(w) is not int or not 0 <= w <= most for w in weights)):
        raise ValueError(f"Provide {len(SOURCE_TYPES)} integer source weights from 0 to {most}")
    if settings["alpha_format"] not in ALPHA_FORMATS:
        raise ValueError(f"alpha_format must be one of {', '.join(ALPHA_FORMATS)}")
    if settings["bit_depth"] == 8 and (any(weights[1:3]) or weights[6]):
        raise ValueError("8-bit mode supports SDR sources only")
    if settings["chroma"] == "420" and any(weights[2:4]):
        raise ValueError("4:2:0 mode supports 4:2:0 and browser sources only")
    counts = source_counts(for_mode(profile, settings["bit_depth"], settings["chroma"]), settings["source_count"],
                           weights, settings["fps"], len(dsk), cost.nvdec, cost.cpu_units)
    # Here, not in prepare: the rows name sources by their place among the counts, which the pack may have lowered.
    check_key_sources(settings["dsk_keys"], {"browser": counts[4], "alpha": counts[ALPHA_WEIGHT]})
    _check_hdr_decodes(profile, counts[1], settings["fps"])
    _check_live(profile, "mxl", counts[7], settings["fps"])
    # The demo's writers and the mixer's readers of either load the host's CPUs beside the full show,
    # which leaves room for one kind: a show has MXL or NDI sources.
    if counts[7] and counts[8]:
        raise ValueError("A show has MXL or NDI sources, not both")
    width, height = PROGRAM_SIZE
    recipe = json.loads((DEMO_DIR / "demo.example.json").read_text())
    recipe["canvas"].update(profile.get("canvas", {}))
    recipe.update(source_count=settings["source_count"], scene_count=settings["scene_count"])
    def program_encode(output):
        encode = settings["encodes"][output]
        return {**encode, "profile": "main10" if output == "hdr" else "main" if encode["codec"] == "hevc_nvenc" else "baseline",
                "color": "hlg" if output == "hdr" else "sdr"}
    for rendition in recipe["renditions"]:
        rendition.update(program_encode(rendition["id"]))
    recipe["clean_rendition"] = program_encode("sdr_clean")
    canvas_width, canvas_height = (height, width) if settings["orientation"] == "portrait" else (width, height)
    recipe["canvas"].update(width=canvas_width, height=canvas_height, fps=settings["fps"])
    recipe["canvas"]["working_format"] = working_format(settings["bit_depth"], settings["chroma"])
    if settings["bit_depth"] == 8:
        recipe["canvas"]["color"] = "sdr"
        recipe["renditions"] = [recipe["renditions"][0]]
    recipe["generation"].update(width=width, height=height)
    for source in recipe["inputs"][:2]:
        source.update(profile.get("generated_decode", {}))
    if DECODE_MIXES[settings["decode_mix"]]:
        sdr420 = recipe["inputs"][0]
        sdr420.pop("codec", None)   # the profile's codec gives way to the mix's codec or codecs
        sdr420.update(DECODE_MIXES[settings["decode_mix"]])
    recipe["inputs"].append({"id": "sdr420_raw", "kind": "generated", "color": "sdr",
                             "chroma": "420", "storage": "nv12"})
    recipe["inputs"].append({"id": "hlg420_raw", "kind": "generated", "color": "hlg",
                             "chroma": "420", "storage": "p010"})
    # Packed v210 loops, which the MXL writers copy into their flows (prepare_demo.plan).
    recipe["inputs"].append({"id": "sdr_mxl", "kind": "generated", "color": "sdr", "chroma": "420", "mxl": True})
    # Packed UYVY loops, which the same writers process sends as NDI sources.
    recipe["inputs"].append({"id": "sdr_ndi", "kind": "generated", "color": "sdr", "chroma": "420", "ndi": True})
    # Clips with their own alpha, decoded on the CPUs: sources a key or a blended layer can take.
    recipe["inputs"].append({"id": SOURCE_TYPES[ALPHA_WEIGHT], "kind": "generated", "color": "sdr", "chroma": "444",
                             "alpha": settings["alpha_format"]})
    assert [source["id"] for source in recipe["inputs"]] == list(SOURCE_TYPES)
    for source, count in zip(recipe["inputs"], counts):
        source["weight"] = count
        if source["kind"] == "browser":
            source.update(width=width, height=height, motion=settings["browser_motion"])
    layouts = {"fullscreen": 2}
    mode = settings["layout"]
    if mode != "fullscreen":
        layouts.update({f"grid_{n}": 2 if mode == "grids" else 1
                        for n in (2, 4, 8, 16, 32, 64) if n <= settings["source_count"]})
        if mode == "balanced":
            layouts.update(pip=3, random=3)
            # An overlay is any source with alpha (a page or an alpha clip) over one without.
            keyed = settings["keyed_scenes"]
            # The sources with alpha of each kind a keyed scene can name (demo_recipe.key_sources).
            alpha = {"all": counts[4] + counts[ALPHA_WEIGHT], "browser": counts[4], "alpha": counts[ALPHA_WEIGHT]}
            if KEYED_SHARES[keyed["share"]] and keyed["sources"] != "all":
                refs = keyed["sources"] if isinstance(keyed["sources"], list) else [f"{keyed['sources']}:0"]
                short = missing_refs(refs, alpha)
                if short:
                    raise ValueError(f"Keyed scenes draw {', '.join(short)}, which the show does not have: add browser "
                                     "or Alpha clip sources, or key every source with alpha")
            if KEYED_SHARES[keyed["share"]] and alpha["all"] and sum(counts[:4]) + sum(counts[5:ALPHA_WEIGHT]):
                layouts["alpha_overlay"] = KEYED_SHARES[keyed["share"]]
                recipe["keyed_scenes"] = {k: v for k, v in keyed.items() if k != "share"}
                for index in (0, 5, 1, 6, 2, 3, 7, 8):
                    if counts[index]:
                        source = recipe["inputs"][index]
                        recipe["alpha_background"] = source["id"] + ("_001" if counts[index] > 1 else "_000")
                        if counts[index] == 1 and index in (0, 5):
                            source["pattern"] = "bars"
                        break
    recipe["dsk"], recipe["dsk_keys"], recipe["clean_feed"] = dsk, settings["dsk_keys"], settings["clean_feed"]
    if settings["source_thumbnails"]:
        # 1080p banks: 240x135 cells, at least the size the web UI and the desktop show a cell at in
        # their default layouts; the 1024x576 default's 128x72 cells are enlarged there and blur.
        # High at p3: High gains 0.4-0.7 dB PSNR over baseline at the same bitrate. Under tune ull, p3
        # beats p1 by 0.4-0.7 dB for about 7 % more NVENC time (p4 is no better); p5-p7 are slower and worse.
        recipe["source_thumbnails"] = {"size": [1920, 1080], "bitrate_kbps": 3500, "preset": "p3",
                                       "profile": "high"}
    recipe["setup"] = settings
    recipe["layouts"] = layouts
    if pack != "off":
        recipe["graphics_pack"] = {"gallery": pack == "gallery"}
    return recipe



def _check_hdr_decodes(profile, count, fps):
    maximum = profile.get("nvdec_hdr_decodes", {}).get(rate_weight(parse_rate(fps)), math.inf)
    if count > maximum:
        raise ValueError(f"HDR NVDEC inputs are limited to {maximum} at {rate_number(parse_rate(fps))} fps to reserve VRAM")


LIVE_KINDS = {"mxl": ("mxl_sources", "MXL"), "ndi": ("ndi_sources", "NDI")}


def _check_live(profile, kind, count, fps):
    """MXL or NDI inputs: no more than the instance profile holds at the rate, none without an entry."""
    key, name = LIVE_KINDS[kind]
    maximum = profile.get(key, {}).get(rate_weight(parse_rate(fps)), 0)
    if count > maximum:
        raise ValueError(f"{name} inputs are limited to {maximum} at {rate_number(parse_rate(fps))} fps" if maximum else
                         f"{name} inputs are not available on this instance")


def _ffmpeg_lists(listing, name, ffmpeg="ffmpeg"):
    """Whether this image's FFmpeg has *name* among its -demuxers or -devices *listing*."""
    if not shutil.which(ffmpeg):
        return False
    lines = subprocess.run([ffmpeg, "-hide_banner", f"-{listing}"], capture_output=True, text=True).stdout
    return any(line.split()[1:2] == [name] for line in lines.splitlines())


def mxl_available():
    """Whether this image's FFmpeg has the MXL demuxer (Dockerfile.fedora44 WITH_MXL=1)."""
    return _ffmpeg_lists("demuxers", "mxl")


def ndi_available():
    """Whether this image's FFmpeg has the NDI input device (Dockerfile.fedora44 ENABLE_NDI=1)."""
    return _ffmpeg_lists("devices", "libndi_newtek")


# The writers create every flow once its loop is read into the page cache: within seconds of their
# start when the loops are cached, as after their rendering.
MXL_WRITERS_START_TIMEOUT_SEC = 120
MXL_WRITERS_STOP_TIMEOUT_SEC = 10


def _mxl_flows(show):
    """The flow directory of each MXL source this setup's writers publish (those with a clip)."""
    return [Path(s["url"]) / f"{s['flow']}.mxl-flow" for s in show.get("sources", []) if s.get("kind") == "mxl" and "clip" in s]


def _ndi_sources(show):
    """The NDI sources this setup's writers process sends (those with a clip)."""
    return [s for s in show.get("sources", []) if s.get("kind") == "ndi" and "clip" in s]


class SetupRuntime(BaseSetupRuntime):
    # Synthetic clips use NVENC on the same GPU as the current show.
    prepare_while_running = False

    def __init__(self, media_dir, recipe_path, bridge, instance_type, *args, **kwargs):
        # auto: a T4 or L4 keeps its measured profile, any other GPU gets the GeForce one scaled to it.
        card = gpu_spec.probe() if instance_type in ("auto", InstanceType.GEFORCE) else None
        instance_type = InstanceType(gpu_spec.instance_type(card) if instance_type == "auto" else instance_type)
        profile = geforce_profile(card) if instance_type == InstanceType.GEFORCE else INSTANCE_PROFILES[instance_type]
        if mxl_available():   # the page offers MXL from this table, and the limits refuse it without
            gpu = next(iter(_static_facts().values()), {})
            profile = {**profile, "mxl_sources": mxl_sources(gpu.get("compute_capability"))}
        if not ndi_available():   # measured on the instance, offered only where FFmpeg receives NDI
            profile = {k: v for k, v in profile.items() if k != "ndi_sources"}
        # The MXL writers (mxl_writers.py): a process of their own beside the mixer, started before
        # it and stopped after it, with the flows it publishes.
        self.writers, self.writer_flows, self.writers_lock = None, [], threading.Lock()
        super().__init__(media_dir, recipe_path, bridge, profile, *args,
                         instance_type=instance_type.value, config_name="mixer.demo.json", **kwargs)

        self.desktop = None
        if instance_type == InstanceType.GEFORCE:
            presets = {str(n): desktop_preset(n, self.profile) for n in DESKTOP_SIZES}
            self.desktop = {"presets": presets, "suggested": str(desktop_suggested(self.profile)),
                            "fits": {n: desktop_fits(self.profile, preset) for n, preset in presets.items()},
                            "gpu": self.profile.get("scaled_from"),
                            "free_mib_at_start": card.free_mib if card else None}

    def status(self) -> dict[str, Any]:
        status = super().status()
        if self.desktop:
            status["desktop"] = self.desktop
        # Demo presets the page offers on every instance type, with the settings that load them.
        status["demos"] = {"alpha_dsk": {"label": "Alpha DSK demo", "settings": alpha_dsk_preset(self.profile)}}
        status["graphics_pack"] = pack_status()
        # The running show's counts, from the recipe of the settings shown (an Apply writes it before it
        # publishes them; a show adopted without a recipe has none).
        with suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
            recipe = json.loads(self.recipe_path.read_text())
            if status["settings"] is not None and self.normalize_settings(recipe["setup"]) == status["settings"]:
                status["show_counts"] = show_counts(recipe)
        return status

    def _start(self, config):
        self._start_writers(config)
        super()._start(config)

    def _stop(self, *args, **kwargs):
        super()._stop(*args, **kwargs)
        self._stop_writers()

    def _start_writers(self, config):
        """The writers process for the MXL and NDI sources of the show at *config*, replacing one still
        running (a mixer restarted after it exited on its own has not stopped it). Returns once every
        flow exists and every NDI source's full name is in the show: a mixer that opens a missing flow
        or an unknown name fails its source."""
        self._stop_writers()
        show = json.loads(config.read_text())
        flows, ndi, names = _mxl_flows(show), _ndi_sources(show), ndi_senders.names_path(config)
        if not flows and not ndi:
            return
        with self.writers_lock:
            for flow in flows:   # one left by a killed writer would pass for a started one
                shutil.rmtree(flow, ignore_errors=True)
            names.unlink(missing_ok=True)
            if flows:
                flows[0].parent.mkdir(parents=True, exist_ok=True)
            process = self.writers = subprocess.Popen([sys.executable, "-u", "-m", "demos.mixer.mxl_writers", str(config)],
                                                      start_new_session=True)
            self.writer_flows = flows
        log.info("Writers process %s started (%d MXL flows, %d NDI sources)", process.pid, len(flows), len(ndi))
        deadline = time.monotonic() + MXL_WRITERS_START_TIMEOUT_SEC
        while not (all(flow.exists() for flow in flows) and (not ndi or names.exists())):
            if process.poll() is not None or time.monotonic() > deadline or self.closing.wait(.5):
                raise RuntimeError("MXL writers did not start; see container logs")
        if ndi:   # NDI names a source by its machine and stream: the senders know the machine's part
            full = json.loads(names.read_text())
            for source in ndi:
                source["name"] = full[source["id"]]
            write_atomic(config, json.dumps(show, indent=2) + "\n")
        threading.Thread(target=self._watch_writers, args=(process, config), daemon=True).start()

    def _watch_writers(self, process, config):
        """A writers process that exits on its own starts again; the mixer repeats each source's last
        frame meanwhile and reopens the flows the new process creates."""
        code = process.wait()
        # Checked after the pause: a stop or an Apply meanwhile owns the writers.
        if not self.closing.wait(2) and self.writers is process:
            log.warning("MXL writers exited (%s); restarting them", code)
            try:
                self._start_writers(config)
            except Exception as exc:
                log.error("%s", exc)

    def _stop_writers(self):
        with self.writers_lock:
            process, self.writers = self.writers, None
            if process:
                # The whole group (the process leads its own session), so that nothing it started
                # is left: a second writer would write the same flows.
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGINT)
                    deadline = time.monotonic() + MXL_WRITERS_STOP_TIMEOUT_SEC
                    while time.monotonic() < deadline:
                        process.poll()   # reaped, so the launcher no longer counts as a member
                        os.killpg(process.pid, 0)   # ProcessLookupError once every member has exited
                        time.sleep(.1)
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=10)
                log.info("MXL writers exited (%s)", process.returncode)
            for flow in self.writer_flows:
                shutil.rmtree(flow, ignore_errors=True)
            self.writer_flows = []

    def normalize_settings(self, settings):
        return current_settings(self.profile, settings)

    def make_recipe(self, settings):
        recipe = recipe_for(self.profile, settings)
        for key in ("source_count", "scene_count"):
            if isinstance(settings, dict) and type(settings.get(key)) is int and recipe["setup"][key] < settings[key]:
                log.info("Setup: %s lowered from %d to %d, the most this setup has room for", key, settings[key], recipe["setup"][key])
        # The operator's scene edits (web UI) stay across an Apply; an edit of a scene the new show
        # does not have is dropped when it is planned (pyplumber.mixer.scene_edits.apply).
        with suppress(OSError, ValueError):
            stored = json.loads(self.recipe_path.read_text())
            if stored.get("scene_edits"):
                recipe["scene_edits"] = stored["scene_edits"]
        return recipe

    def plan(self, recipe):
        return prepare_demo.plan(recipe, self.media_dir)

    def prepare(self, recipe, progress):
        return prepare_demo.prepare(recipe, self.media_dir, progress=progress)

    def page(self):
        return (DEMO_DIR / "setup.html").read_bytes()

    def extra_aux_limit(self, cfg, encodes):
        return extra_aux_limit(self.profile, cfg, encodes)

    def own_aux_buses(self, own, recipe):
        """The thumbnail banks only while Setup asks for them."""
        return own if recipe.get("source_thumbnails") else [b for b in own if not is_thumbnail(b)]

    def _validate_capacity(self, show, settings=None):
        cfg = parse(show)
        _check_hdr_decodes(self.profile, sum(s.kind == "video" and s.color_trc not in ("", TRANSFER_TAGS["sdr"])
                                            for s in cfg.sources), cfg.fps)
        _check_live(self.profile, "mxl", len(_mxl_flows(show)), cfg.fps)
        _check_live(self.profile, "ndi", len(_ndi_sources(show)), cfg.fps)
        encodes = current_settings(self.profile, settings or self.settings or {})["encodes"]
        extra_aux_limit(self.profile, cfg, encodes)
