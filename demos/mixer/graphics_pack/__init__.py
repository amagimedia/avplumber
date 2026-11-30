"""The broadcast graphics pack: file-based graphics with real alpha (lower thirds, corner bugs, a
clock, a ticker, a transition stinger), written in every alpha format users bring and drawn at the
canvas rate, added to a demo show as sources, labelled scenes and downstream keys.

prepare_demo.plan adds it to any show whose recipe has "graphics_pack" (Setup's toggle); the Alpha
DSK demo preset is a six-camera show with it on. Only the generator is in git: the pictures are
drawn when the media is prepared, into a folder of the media volume named after PACK_VERSION, the
canvas rate and the loop length (media.py). Bump PACK_VERSION when a drawing changes for every
graphic; prepare then removes the folders of other versions.

This module needs neither Pillow nor FFmpeg (Setup budgets the pack with cost()); build() imports
what draws and writes the graphics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
from pathlib import Path
import shutil
from typing import Any, Callable

from pyplumber.mixer.config import parse_rate
from . import show
from .catalog import CARD, GALLERY, GPU_FORMATS, MEDIA_PREFIX, SHOW_FORMATS, SPECS, STILL_FORMATS, WIPE_FORMATS

PACK_VERSION = 3   # 1: the files of the former alpha DSK demo, at 25 fps only; 2: 29.97 and 59.94 fps files at 19001/317 fps
# The canvases the pack's 8-bit SDR graphics, laid out for 16:9, are offered on.
PACK_WORKING_FORMATS = ("nv12", "nv16")   # SDR 8-bit canvases: alpha keys work on 4:2:0 and 4:2:2 alike
# What one Setup "Alpha clip" unit (instance_profiles alpha_clips) decodes: 1080p at 25 fps.
ALPHA_CLIP_PIXELS_PER_SECOND = 1920 * 1080 * 25


def supports(canvas: dict[str, Any]) -> str | None:
    """Why the pack cannot go on *canvas* (a show's {"width", "height", "working_format"}), or None."""
    if canvas["width"] < canvas["height"]:
        return "The graphics pack is laid out for a landscape (16:9) canvas"
    if canvas.get("working_format", "nv12") not in PACK_WORKING_FORMATS:
        return f"The graphics pack's SDR graphics play on an 8-bit SDR canvas, 4:2:0 or 4:2:2 ({', '.join(PACK_WORKING_FORMATS)})"
    return None


@dataclass(frozen=True)
class Cost:
    """What the pack adds to a show at one rate: *sources* (inputs, each in a thumbnail bank),
    *scenes* (of which *flattened* are flattened), downstream *keys*, *nvdec* decodes (a key and fill
    pair takes two), *cpu_units* (Setup's alpha clip units: 1080p25 pictures decoded on the CPUs) and
    *wipe_bytes* (the stinger decoded in the mixer's wipe cache). Upper bounds: each graphic counted
    in its preferred format, the gallery with every card."""
    sources: int
    scenes: int
    flattened: int
    keys: int
    nvdec: int
    cpu_units: int
    wipe_bytes: int


NO_COST = Cost(0, 0, 0, 0, 0, 0, 0)   # a show without the pack


def _layout(gallery: bool):
    """The pack's scenes and keys over placeholder ids: what show.build makes, to count."""
    gfx = {name: {"id": f"gfx_{name}", "label": ""} for name in SHOW_FORMATS}
    cards = [(f"card_{fmt}", "") for fmt in GALLERY] if gallery else []
    return show.build(1920, 1080, [{"id": "camera", "what": ""}], gfx, cards)


def cost(fps, gallery: bool) -> Cost:
    """The pack's Cost on a canvas of *fps*, with the format gallery or without."""
    graphics = [(SPECS[name], formats[0]) for name, formats in SHOW_FORMATS.items()]
    graphics += [(CARD, fmt) for fmt in GALLERY] if gallery else []
    cpu = sum(Fraction(spec.size[0] * spec.size[1]) * spec.clip_rate(fps) for spec, fmt in graphics
              if fmt not in GPU_FORMATS | STILL_FORMATS)
    scenes, keys = _layout(gallery)
    stinger = SPECS[next(iter(WIPE_FORMATS))]
    return Cost(sources=len(graphics), scenes=len(scenes), flattened=sum(bool(s.get("flatten")) for s in scenes),
                keys=len(keys), nvdec=2 * sum(fmt in GPU_FORMATS for _, fmt in graphics),
                cpu_units=math.ceil(cpu / ALPHA_CLIP_PIXELS_PER_SECOND),
                wipe_bytes=stinger.size[0] * stinger.size[1] * 4 * stinger.frames(fps))


@dataclass
class Pack:
    """The pack's parts for a show document: *wipes* go first in its list, each with its decoded
    "bytes" beside it (a wipe entry has no such field: prepare_demo.fit_wipes takes them out);
    *jobs* write its media; *skipped* names formats left out and why."""
    sources: list[dict[str, Any]] = field(default_factory=list)
    scenes: list[dict[str, Any]] = field(default_factory=list)
    keys: list[dict[str, Any]] = field(default_factory=list)
    wipes: list[tuple[dict[str, Any], int]] = field(default_factory=list)
    jobs: dict[Path, Callable] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


def build(canvas: dict[str, Any], cameras: list[dict[str, str]], media_dir: Path, runtime_path, *, short: bool,
          gallery: bool, keys_on: bool, ffmpeg: str, vpx_ffmpeg: str | None = None) -> Pack:
    """The pack for a show on *canvas* over *cameras* (show.build's), its media under *media_dir* and
    named for the mixer by *runtime_path*. *keys_on*: its package and ticker keys start on, which a
    show with key pages of its own (in the same places) does not want."""
    reason = supports(canvas)
    if reason:
        raise ValueError(reason)
    from . import media   # Pillow: only a show with the pack draws graphics
    fps = parse_rate(canvas["fps"], "canvas.fps")
    sources, jobs, info, skipped = media.plan(media_dir, runtime_path, PACK_VERSION, fps=fps, short=short,
                                              gallery=gallery, ffmpeg=ffmpeg, vpx_ffmpeg=vpx_ffmpeg)
    gfx = {entry["graphic"]: {"id": sid, "label": entry["label"]} for sid, entry in info.items() if sid.startswith("gfx_")}
    cards = [(sid, entry["label"]) for sid, entry in info.items() if sid.startswith("card_")]
    scenes, keys = show.build(canvas["width"], canvas["height"], cameras, gfx, cards, keys_on=keys_on)
    clash = {s["id"] for s in scenes} & {s["id"] for s in sources}
    if clash:
        raise ValueError(f"graphics pack ids used twice: {', '.join(sorted(clash))}")
    # The stinger is a media wipe, not a source: it plays once per take and the cut happens at its
    # midpoint, where it covers the frame. Its length is its pictures over its rate, exactly.
    wipes = [({"id": entry["graphic"], "name": f"{entry['graphic'].capitalize()} ({entry['label']})",
               "path": entry["path"], "duration_seconds": float(entry["seconds"])},
              entry["size"][0] * entry["size"][1] * 4 * entry["frames"])
             for sid, entry in info.items() if sid.startswith("wipe_")]
    return Pack(sources, scenes, keys, wipes, jobs, skipped)


def stale(media_dir: Path) -> list[Path]:
    """The pack media of other versions in *media_dir*: folders under assets/ and stingers under
    media_wipes/. Other rates and lengths of this version stay, so switching back costs nothing."""
    current = f"{MEDIA_PREFIX}{PACK_VERSION}_"
    found = [*(media_dir / "assets").glob(f"{MEDIA_PREFIX}*"), *(media_dir / "media_wipes").glob(f"{MEDIA_PREFIX}*")]
    return sorted(p for p in found if not p.name.startswith(current))


def remove_stale(media_dir: Path) -> None:
    for path in stale(media_dir):
        print(f"Removing graphics pack media of another version: {path}", flush=True)
        shutil.rmtree(path) if path.is_dir() else path.unlink()
