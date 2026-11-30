"""Which graphic is written in which alpha format, and the jobs that write them at a canvas rate.

Each show graphic has a format on purpose, so the show plays one of each kind users bring; a
format this FFmpeg cannot write falls back to the next one in its row and the caption says what
was written. The gallery writes the format card once in every format that can be written.

The files of one pack version, canvas rate and length (full or short) share a folder of the media
volume, assets/graphics_pack_v<version>_<rate>fps_<full|short>/; the stinger goes with the other
wipes in media_wipes/ under the same name parts. prepare keeps any file it finds, so a show prepared
again, or switched back to a rate it had, writes nothing.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tempfile

from demos.mixer import alpha_test_media as atm
from demos.mixer.prepare_demo import alpha_source
from pyplumber.mixer.config import rate_json, rate_number
from . import graphics
from .catalog import BASELINE, FORMAT_LABELS, GALLERY, MEDIA_PREFIX, REVISIONS, SHORT, SHOW_FORMATS, WIPE_FORMATS


def folder_name(version: int, fps, short: bool) -> str:
    """The name the files of a pack *version* at canvas rate *fps* share: graphics_pack_v3_59.94fps_full."""
    return f"{MEDIA_PREFIX}{version}_{rate_number(fps)}fps_{'short' if short else 'full'}"


@lru_cache(maxsize=None)
def formats_of(ffmpeg: str) -> frozenset:
    """The formats *ffmpeg* writes, key_fill when it has an H.264 encoder (the pair must be GPU
    decodable); BASELINE when it cannot be run."""
    have = atm.encoders(ffmpeg)
    if not have:
        return frozenset(BASELINE)
    return frozenset(atm.writable(ffmpeg) | ({"key_fill"} if have & {"h264_nvenc", "libx264"} else set()))


def suffix(fmt: str) -> str:
    """The file suffix alpha_source takes: a sequence's "/%04d.png", a pair's ".mp4"."""
    if fmt == "key_fill":
        return ".mp4"   # formats_of offers it only with an H.264 encoder (key_fill_codec)
    name = atm.FORMATS[fmt][1]
    return "/" + Path(name).name if "%" in name else name


def writer(graphic: graphics.Graphic, caption: str, fps, scale: float, ffmpeg: str):
    """render(out, name) for alpha_source: the graphic's lossless master with its caption at its
    rate on a canvas of *fps*, encoded."""
    def render(out: Path, name: str) -> None:
        frames, rate, draw = graphic.pictures(fps, scale, caption)
        with tempfile.TemporaryDirectory(dir=out.parent) as work:
            master = atm.master(ffmpeg, Path(work), "master", frames, size=graphic.size, fps=rate, draw=draw)
            atm.encode(ffmpeg, master, out, name)
    return render


def plan(media_dir: Path, runtime_path, version: int, *, fps, short: bool, gallery: bool, ffmpeg: str,
         vpx_ffmpeg: str | None = None):
    """(sources, jobs, info, skipped): the graphics' sources and asset jobs for a canvas of *fps*;
    info maps a source id, or "wipe_<graphic>" for a media wipe (no source), to {"graphic",
    "format", "label", "size", "frames", "seconds" (the loop's exact length, a Fraction), "path"};
    skipped lists formats not written and why. *gallery*: the format cards too. *vpx_ffmpeg*: an
    FFmpeg with libvpx that writes the WebM variants this one cannot."""
    main = formats_of(ffmpeg)
    extra = formats_of(vpx_ffmpeg) & {"vp8_alpha", "vp9_alpha"} if vpx_ffmpeg else frozenset()
    name = folder_name(version, fps, short)
    scale = SHORT if short else 1.0
    sources, jobs, info = [], {}, {}

    def add(source_id: str, graphic_name: str, graphic: graphics.Graphic, fmt: str, *, wipe: bool = False):
        label = FORMAT_LABELS[fmt]
        spec = graphic.spec
        encoder = vpx_ffmpeg if fmt not in main and vpx_ffmpeg else ffmpeg   # pick: not in main, it is in extra
        stem = f"{graphic_name}{f'_r{REVISIONS[graphic_name]}' if graphic_name in REVISIONS else ''}_{fmt}"
        path = media_dir / "media_wipes" / f"{name}_{stem}" if wipe else media_dir / "assets" / name / stem
        fields, more = alpha_source(path, fmt, suffix(fmt), runtime_path,
                                    writer(graphic, f"{label} - {spec.role}", fps, scale, encoder))
        jobs.update(more)
        info[source_id] = {"graphic": graphic_name, "format": fmt, "label": label, "size": spec.size,
                           "frames": graphic.frames(fps, scale), "seconds": graphic.loop_seconds(fps, scale),
                           "path": fields["path"]}
        if wipe:
            return
        # One decoding thread: a small graphic does not need the default four. A pair's fields
        # bring its own alpha object (layout and key), decoded on the GPU.
        source = {"id": source_id, "kind": "video", "width": spec.size[0], "height": spec.size[1],
                  "alpha": {"decode_threads": 1}, **fields}
        if suffix(fmt).startswith("/"):
            source["fps"] = rate_json(spec.clip_rate(fps))   # numbered pictures carry no rate of their own
        sources.append(source)

    def pick(graphic_name: str, preference: tuple) -> str:
        fmt = next((f for f in preference if f in main | extra), None)
        if fmt is None:
            raise ValueError(f"{graphic_name}: this FFmpeg writes none of {', '.join(preference)}")
        return fmt

    for graphic_name, preference in SHOW_FORMATS.items():
        add(f"gfx_{graphic_name}", graphic_name, graphics.GRAPHICS[graphic_name], pick(graphic_name, preference))
    for graphic_name, preference in WIPE_FORMATS.items():
        add(f"wipe_{graphic_name}", graphic_name, graphics.GRAPHICS[graphic_name], pick(graphic_name, preference), wipe=True)
    skipped = []
    for fmt in GALLERY if gallery else ():
        if fmt in main | extra:
            add(f"card_{fmt}", "card", graphics.card(FORMAT_LABELS[fmt]), fmt)
        else:
            skipped.append(f"{FORMAT_LABELS[fmt]}: " + (
                "FFmpeg's prores_ks encodes 10-bit pictures only" if fmt.endswith("_12") else
                "this FFmpeg has no libvpx (prepare with --vpx-ffmpeg, or the mixer image built from this branch)"
                if fmt.startswith("vp") else "this FFmpeg has no encoder for it"))
    return sources, jobs, info, skipped
