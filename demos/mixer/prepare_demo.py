#!/usr/bin/env python3
"""Prepare cached demo media and expand a JSON recipe into a mixer show.

    python3 -m demos.mixer.prepare_demo demos/mixer/demo.example.json

Needs Python, NumPy and FFmpeg; the mixer image includes them. Default inputs
are synthetic. Downloads and browser inputs are enabled only by recipe weights.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import uuid
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import numpy as np

from demos.mixer import graphics_pack, ndi_senders
from demos.mixer.sdr_patterns import GENERATORS, GOP_SHAPES, input_kbps, encoding_options, render, tone_hz
from demos.mixer.demo_recipe import COMBO_PAGES, DSK_WINDOWS, allocate, dsk_ref_source, scenes, validate_dsk, write_atomic
from demos.mixer.hdr_patterns import write_hlg
from pyplumber.mixer import scene_edits
from pyplumber.mixer.application import MixerOptions
from pyplumber.mixer.config import (MAX_SOURCES, default_browser_frame_queue, earlier_browser_ring_size, paint_rate, parse,
                                    parse_rate, rate_number)

DEMO_DIR = Path(__file__).resolve().parent
BROWSER_MOTIONS = ("static", "dynamic", "half")
# A generated input's "alpha": a clip with its own alpha, as alpha_test_media.py writes that format
# (Setup's "Alpha clip" sources). Each is 1920x1080 at 25 fps, or one picture.
# A sequence is a directory of numbered pictures; key_fill is two video files a GPU decodes, a fill
# and a key whose luma is its alpha.
ALPHA_FORMATS = {"prores4444": ".mov", "qtrle": ".mov", "png_still": ".png", "png_seq": "/%04d.png", "tga_seq": "/%04d.tga",
                 "key_fill": ".mp4"}
# What the clips show, source after source: graphics a key or an overlay would carry.
ALPHA_PATTERNS = ("lower3rd", "shapes", "ramp")


def render_alpha(path, fmt, pattern, seconds, ffmpeg):
    # Imported here: only a show with alpha clips needs Pillow, which draws their patterns.
    from demos.mixer import alpha_test_media
    alpha_test_media.render_one(ffmpeg, path, fmt, pattern, seconds)


def alpha_source(stem: Path, fmt: str, suffix: str, runtime_path, render):
    """The path fields and the jobs of one clip with alpha: (source fields, {asset: writer}).
    *suffix* is the file's (".mov"), a sequence's ("/%04d.png": *stem* is its directory, which the
    source names with the pictures' pattern), or each file's of a key and fill pair (*fmt*
    "key_fill"). *render(out, name)* writes format *name* (alpha_test_media.encode's names) to *out*.
    The mixer decodes a clip on the CPU and keeps its alpha (pyplumber/mixer/alpha.py); a pair is
    two files the GPU decodes, whose frames the mixer joins."""
    if fmt == "key_fill":
        parts = {part: stem.with_name(f"{stem.name}_{part}{suffix}") for part in ("fill", "key")}
        return ({"path": runtime_path(parts["fill"]), "alpha": {"layout": "key_fill", "key": runtime_path(parts["key"])}},
                {path: (lambda out, part=part: render(out, f"key_fill:{part}")) for part, path in parts.items()})
    sequence = suffix.startswith("/")
    path = stem if sequence else stem.with_name(stem.name + suffix)
    return {"path": runtime_path(path) + (suffix if sequence else "")}, {path: lambda out: render(out, fmt)}


# What the graphics pack's scene descriptions call a camera of each source kind.
SOURCE_KINDS = {"video": "NVDEC video", "nv12": "raw NV12 upload", "p010": "raw P010 upload", "v210": "v210 upload",
                "mxl": "MXL flow", "ndi": "NDI"}

# Janus RTP port of the clean SDR program; 5004/5006 carry the keyed program and
# 5008 the multiview. The clean feed is SDR, with an independent codec.
CLEAN_PORT = 5010


def page_url(path: Path, **data) -> str:
    """Embed a demo page, so browser inputs need no web server. *data* become
    data- attributes of its <html> element, e.g. the rate the window paints at."""
    page = path.read_bytes()
    attrs = "".join(f' data-{key}="{value}"' for key, value in data.items())
    page = page.replace(b"<html", b"<html" + attrs.encode(), 1)
    return "data:text/html;base64," + base64.b64encode(page).decode("ascii")


def dsk_rects(width: int, height: int) -> dict:
    """Canvas rectangle of each key page: its window scaled by the canvas's short
    side over 1080, so 1080p canvases map the window 1:1. The ticker spans the
    canvas width. Chromium paints only the graphic, never a transparent canvas."""
    even = lambda v: max(2, round(v / 2) * 2)
    unit = min(width, height)
    size = {page: (even(w * unit / 1080), even(h * unit / 1080)) for page, (w, h) in DSK_WINDOWS.items()}
    size["ticker"] = (width, even(DSK_WINDOWS["ticker"][1] * width / DSK_WINDOWS["ticker"][0]))
    margin = even(unit * 0.03)
    ticker_y = height - margin - size["ticker"][1]
    (plate_w, plate_h), (bug_w, bug_h), (clock_w, clock_h) = size["lower_third"], size["bug_left"], size["bug_right"]
    return {"ticker": (0, ticker_y, *size["ticker"]),
            "lower_third": (margin, ticker_y - margin - plate_h, plate_w, plate_h),
            "bug_left": (margin, margin, bug_w, bug_h),
            "bug_right": (width - margin - clock_w, margin, clock_w, clock_h)}


def add_test_audio(ffmpeg, video, output, source_id, seconds):
    # The pitch follows the audio-follow-video demo. Stream-copy the cached picture so
    # adding sound to an existing show does not consume another NVENC session.
    subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", str(video), "-f", "lavfi", "-i",
                    f"sine=frequency={tone_hz(source_id)}:sample_rate=48000:duration={seconds}", "-map", "0:v:0",
                    "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-ac", "2", str(output)], check=True)


def ensure_asset(path: Path, writer) -> None:
    """Publish complete files only, retaining cached assets across retries."""
    # A file, or a directory of numbered pictures (an image sequence).
    def ready(asset):
        return asset.is_file() and asset.stat().st_size or asset.is_dir() and any(asset.iterdir())
    if ready(path):
        print(f"Using {path}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {path}", flush=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        writer(staged)
        if not ready(staged):
            raise ValueError(f"preparation produced no media for {path}")
        staged.replace(path)


WIPE_NAMES = {"diagonal": "Diagonal sweep", "panels": "Sliding panels"}
WIPE_SECONDS = 2


def fit_wipes(wipes, budget_bytes=None):
    """The wipes of *wipes*, (wipe, decoded bytes) pairs in the show's order, that the mixer's wipe
    cache holds: it decodes every wipe at start and fails the start when one does not fit (budget:
    the mixer's default --wipe-cache-mb). The first is the show's own and must fit; a later one that
    does not is left out, and said so."""
    budget = budget_bytes if budget_bytes is not None else int(MixerOptions.wipe_cache_mb * 1048576)
    mib = lambda n: f"{n / 1048576:.0f} MiB"
    if wipes and wipes[0][1] > budget:
        raise ValueError(f"wipe {wipes[0][0]['id']} takes {mib(wipes[0][1])} decoded, above the "
                         f"{mib(budget)} wipe cache")
    kept, used = [], 0
    for wipe, size in wipes:
        if used + size > budget:
            print(f"Wipe left out: {wipe['name']} ({mib(size)}) does not fit the {mib(budget)} wipe cache "
                  f"beside {', '.join(w['name'] for w in kept)} ({mib(used)})", flush=True)
            continue
        kept.append(wipe)
        used += size
    return kept


def render_wipe(path: Path, size: str, fps: int, ffmpeg: str, pattern: str = "diagonal") -> None:
    # CPU generation is preparation only; playback uses the existing RGBA wipe chain.
    position = {"diagonal": "(X/W+0.3*Y/H)/1.3",
                "panels": "if(mod(floor(6*Y/H),2),1-X/W,X/W)"}[pattern]
    # Overshoot both ends: transparent first/last frames, fully opaque around
    # the midpoint cut. Moving colour bands expose repeated frames even there.
    alpha = f"255*if(lt(T,1),lte({position},1.2*T-0.1),gte({position},1.2*(T-1)-0.1))"
    graph = (f"color=size={size}:rate={fps}:duration=2,format=rgba,"
             "geq=r='48+32*floor(5*mod(X/W+T/2,1))':g='64+144*Y/H':"
             f"b='if(lt(mod(X/W+Y/H/4+2-T/2,0.2),0.035),240,128)':a='{alpha}'")
    subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i", graph,
                    "-an", "-c:v", "qtrle", "-pix_fmt", "argb", str(path)], check=True)


def download(path, url):
    with urlopen(Request(url, headers={"User-Agent": "avplumber-demo"}), timeout=60) as response:
        with path.open("wb") as out:
            shutil.copyfileobj(response, out)
        expected = response.headers.get("Content-Length")
        if expected is not None and path.stat().st_size != int(expected):
            raise ValueError(f"incomplete download: {url}")


# 3x5 glyphs for source ids, one octal digit per row (4 is the left pixel). The
# mixer image's FFmpeg has no drawtext (no libfreetype), so ids are drawn here.
GLYPHS = dict(zip("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_-", (
    "75557 26227 71747 71717 55711 74717 74757 71222 75757 75717 25755 65656 34443 65556 74647 74644 34553 "
    "55755 72227 11152 55655 44447 57755 65555 25552 65644 25563 65655 34216 72222 55557 55552 55775 55255 "
    "55222 71247 00007 00700").split()))


def id_overlay(source_id, width, height, seconds):
    """FFmpeg input and filter that burn *source_id* into every frame, so no two
    sources share a file or a picture. The plate circles a spot of its own and
    the orbit closes on the loop: every source visibly moves on every frame, even
    steady bars. Returns the render() overlay tuple; the plate goes over [0:v]."""
    text = source_id.upper()
    mask = np.pad([[int(GLYPHS[c][row], 8) >> (2 - col) & 1 if col < 3 else 0 for c in text for col in range(4)]
                   for row in range(5)], 1)
    scale = max(1, min(height // 90, width // mask.shape[1]))
    # 190 is about HLG reference white after the gray-to-limited-range conversion,
    # so labels do not glare at peak on HDR sources; SDR shows light grey.
    plate = (np.kron(mask, np.ones((scale, scale), np.uint8)) * 190).astype(np.uint8)[:height, :width]
    h, w = plate.shape
    rng = random.Random(source_id)
    radius = height // 24
    x, y = (radius + rng.randrange(max(0, room - 2 * radius) + 1) for room in (width - w, height - h))
    phase = rng.uniform(0, 2 * math.pi)
    orbit = f"2*PI*t/{seconds}+{phase:.4f}"
    return (["-f", "rawvideo", "-pix_fmt", "gray", "-video_size", f"{w}x{h}", "-i", "pipe:0"],
            # format=auto keeps 10-bit sources at 10 bits; the default is 8-bit yuv420.
            f"[0:v][1:v]overlay=format=auto:x={x}+{radius}*cos({orbit}):y={y}+{radius}*sin({orbit})",
            plate.tobytes())


# Under assets/: the native HLG patterns of one preparation run (prepare removes it).
HLG_PATTERNS = ".hlg-patterns"


def render_hlg(path, width, height, fps, seconds, variant, encoder, ffmpeg, source_id, pattern_dir, kbps,
               gop="low_delay"):
    # Offline conversion of a native HLG signal, not SDR samples tagged as HDR. The pattern
    # depends only on its variant and geometry, and building it in Python is most of the cost,
    # so it is built once per run and every source of the variant encodes it with its own id.
    raw = pattern_dir / f"{variant}_{width}x{height}_{rate_number(fps)}fps_{seconds}s.v210"
    if not raw.is_file():
        pattern_dir.mkdir(parents=True, exist_ok=True)
        staged = raw.with_name(raw.name + ".partial")
        write_hlg(staged, width, height, round(fps * seconds), source=variant)
        staged.replace(raw)
    inputs, graph, data = id_overlay(source_id, width, height, seconds)
    pixel_format = "yuv422p10le" if encoder == "v210" else "p010le"
    options = (["-f", "rawvideo"] if encoder in ("rawvideo", "v210") else
               ["-profile:v", "main10", *encoding_options(encoder, kbps, fps, gop)])
    subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "v210", "-video_size", f"{width}x{height}",
                    "-framerate", str(fps), "-i", str(raw), *inputs, "-an", "-filter_complex",
                    graph + ",setparams=range=limited:color_primaries=bt2020:color_trc=arib-std-b67:colorspace=bt2020nc",
                    "-c:v", encoder,
                    "-pix_fmt", pixel_format, *options,
                    "-color_range", "tv", "-color_trc", "arib-std-b67", "-color_primaries", "bt2020",
                    "-colorspace", "bt2020nc", str(path)], input=data, check=True)


def render_sdr422(path, width, height, fps, seconds, variant, ffmpeg, source_id):
    pattern = "smptehdbars" if variant == 0 else "smptebars"
    inputs, graph, data = id_overlay(source_id, width, height, seconds)
    subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-f", "lavfi", "-i",
                    f"{pattern}=size={width}x{height}:rate={fps}", *inputs, "-filter_complex", graph,
                    "-t", str(seconds), "-an", "-c:v", "v210", "-pix_fmt", "yuv422p10le", "-f", "rawvideo",
                    str(path)], input=data, check=True)


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def per_source(spec, name, index, choices):
    """*spec*'s `name` for source *index* of its input group: one value, or `name + "s"`, a list the
    group's sources cycle through (as `patterns`), so one group mixes codecs or reference structures.
    None when the recipe says nothing."""
    plural = name + "s"
    if name in spec and plural in spec:
        raise ValueError(f"{spec['id']}: use {name} or {plural}, not both")
    values = spec.get(plural, [spec[name]] if name in spec else [])
    if not isinstance(values, list) or any(v not in choices for v in values) or plural in spec and not values:
        raise ValueError(f"{spec['id']}: {name} must be one of {', '.join(choices)}")
    return values[index % len(values)] if values else None


# The MXL domain the demo's writers (mxl_writers.py) publish in and the mixer reads from: both run
# in one container (setup_runtime.py), whose /dev/shm must hold every flow's ring (compose.yaml).
MXL_DOMAIN = "/dev/shm/mxl"

# NVENC codes frames only: FFmpeg's h264_nvenc and hevc_nvenc set no field or MBAFF mode, and no
# bitstream filter turns a progressive stream into a field-coded one.
INTERLACED_SAMPLE = ("interlaced inputs cannot be generated here: supply one as a file input with "
                     "\"interlaced\": true, for example a 1080i50 H.264 transport stream from a broadcast "
                     "encoder, or x264 --interlaced --tff (MBAFF), with its SPS and PPS in band")


def plan(recipe, media_dir, runtime_media_dir=None, ffmpeg="ffmpeg", *, vpx_ffmpeg=None):
    """Validate and describe all work before creating files or downloading media. *vpx_ffmpeg*: an
    FFmpeg with libvpx that writes the graphics pack's WebM variants *ffmpeg* cannot."""
    count = positive_int(recipe["source_count"], "source_count")
    if count > MAX_SOURCES:
        raise ValueError(f"source_count must be at most {MAX_SOURCES}")
    scene_count = positive_int(recipe["scene_count"], "scene_count")
    canvas = recipe["canvas"]
    width, height = (positive_int(canvas[k], f"canvas.{k}") for k in ("width", "height"))
    fps = parse_rate(canvas.get("fps", 30), "canvas.fps")   # an int, or a Fraction for 30000/1001
    fps_name = f"{rate_number(fps)}fps"                   # cache names: 30fps, 29.97fps
    if width < 64 or height < 64 or width % 2 or height % 2:
        raise ValueError("canvas dimensions must be even and at least 64")
    generation = recipe.get("generation", {})
    asset_width = positive_int(generation.get("width", width), "generation.width")
    asset_height = positive_int(generation.get("height", height), "generation.height")
    if asset_width < 64 or asset_height < 64 or asset_width % 2 or asset_height % 2:
        raise ValueError("generation dimensions must be even and at least 64")
    seconds = positive_int(generation.get("seconds", 2), "generation.seconds")
    seed = recipe.get("seed", 1)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    runtime = Path(runtime_media_dir) if runtime_media_dir else media_dir
    if not runtime.is_absolute():
        raise ValueError("--runtime-media-dir must be absolute")
    inputs = recipe["inputs"]
    counts = allocate(count, [s.get("weight", 0) for s in inputs])
    input_ids = [s["id"] for s in inputs]
    if len(set(input_ids)) != len(input_ids):
        raise ValueError("input ids must be unique")
    sources, jobs, allocation, clips = [], {}, {}, set()
    size = f"{asset_width}x{asset_height}"

    def runtime_path(path):
        return str(runtime / path.relative_to(media_dir))

    for spec, amount in zip(inputs, counts):
        name = spec["id"]
        if not isinstance(name, str) or not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError("input ids may contain only letters, digits, underscores and hyphens")
        allocation[name] = amount
        kind = spec["kind"]
        if kind not in ("generated", "download", "file", "browser"):
            raise ValueError(f"{name}: kind must be generated, download, file or browser")
        color = spec.get("color")
        if color is not None and color not in ("sdr", "hlg", "pq"):
            raise ValueError(f"{name}: color must be sdr, hlg or pq")
        for index in range(amount):
            source = {"id": f"{name}_{index:03d}", "independent": True}
            if color is not None:
                source["color"] = color
            if kind == "generated" and "alpha" in spec:
                fmt, pattern = spec["alpha"], ALPHA_PATTERNS[index % len(ALPHA_PATTERNS)]
                if fmt not in ALPHA_FORMATS:
                    raise ValueError(f"{name}: alpha must be one of {', '.join(ALPHA_FORMATS)}")
                stem = media_dir / "assets" / f"alpha_v1_{seconds}s" / f"{source['id']}_{pattern}_{fmt}"
                source.update(kind="video", width=1920, height=1080, alpha=True)
                fields, clip_jobs = alpha_source(stem, fmt, ALPHA_FORMATS[fmt], runtime_path,
                                                 lambda out, name, pattern=pattern: render_alpha(out, name, pattern, seconds, ffmpeg))
                source.update(fields)
                jobs.update(clip_jobs)
            elif kind == "generated":
                chroma = spec.get("chroma")
                if color not in ("sdr", "hlg") or chroma not in ("420", "422"):
                    raise ValueError(f"{name}: generated inputs need color sdr/hlg and chroma 420/422")
                raw = spec.get("storage")
                if raw not in (None, "nv12", "p010"):
                    raise ValueError(f"{name}: raw storage must be nv12 or p010")
                if raw and (chroma != "420" or color != ("sdr" if raw == "nv12" else "hlg")):
                    raise ValueError(f"{name}: storage {raw} is supported for {'SDR' if raw == 'nv12' else 'HLG'} 4:2:0 only")
                patterns = list(GENERATORS) if color == "sdr" and chroma == "420" else ["0", "1"]
                # Cellular noise is useful for encoder stress, but produces large
                # keyframe bursts when prominent in a WebRTC demo composition.
                pool = spec.get("patterns", [p for p in patterns if p != "cellauto"])
                if "patterns" in spec and "pattern" in spec:
                    raise ValueError(f"{name}: use pattern or patterns, not both")
                if not isinstance(pool, list) or not pool or any(p not in patterns for p in pool):
                    raise ValueError(f"{name}: patterns must be a non-empty list chosen from {patterns}")
                pattern = spec.get("pattern", pool[index % len(pool)])
                if pattern not in patterns:
                    raise ValueError(f"{name}: pattern must be one of {patterns}")
                if spec.get("interlaced"):
                    raise ValueError(f"{name}: {INTERLACED_SAMPLE}")
                codec = per_source(spec, "codec", index, ("h264", "hevc")) or ("h264" if color == "sdr" else "hevc")
                if color == "hlg" and codec != "hevc":
                    raise ValueError(f"{name}: codec must be h264 or hevc; HLG requires hevc")
                gop = per_source(spec, "gop", index, tuple(GOP_SHAPES)) or "low_delay"
                if any(key in spec for key in ("codec", "codecs", "gop", "gops", "mxl", "ndi")) and (raw or chroma == "422"):
                    raise ValueError(f"{name}: codec and gop apply only to encoded 4:2:0 inputs, as do mxl and ndi")
                if spec.get("mxl") and spec.get("ndi"):
                    raise ValueError(f"{name}: a source is mxl or ndi, not both")
                if spec.get("ndi") and color != "sdr":
                    raise ValueError(f"{name}: ndi sources are SDR")
                encoder = "v210" if spec.get("mxl") else "uyvy422" if spec.get("ndi") else f"{codec}_nvenc"
                storage = raw or ("v210" if chroma == "422" else encoder)
                # Version cache names when changing generation semantics. Every
                # source has its own file, with its id burned in (id_overlay), so
                # no two inputs share decode input or page cache; the name holds
                # all that shapes the content, so re-applying reuses the file.
                extension = raw or {"v210": "v210", "uyvy422": "uyvy"}.get(storage, "mp4")
                version = 5 if extension == "mp4" else 4   # low-DPB encodes; raw pixels are unchanged
                shape = f"_{input_kbps(index)}k" + ("" if gop == "low_delay" else f"_{gop}") if extension == "mp4" else ""
                path = (media_dir / "assets" / f"synthetic_v{version}_{size}_{fps_name}_{seconds}s" /
                        f"{source['id']}_{color}_{chroma}_{pattern}_{storage}{shape}.{extension}")
                encoder = "v210" if chroma == "422" else "rawvideo" if raw else encoder
                if color == "hlg":
                    writer = lambda out, pattern=pattern, encoder=encoder, sid=source["id"], kbps=input_kbps(index), gop=gop: render_hlg(
                        out, asset_width, asset_height, fps, seconds, int(pattern), encoder, ffmpeg, sid,
                        media_dir / "assets" / HLG_PATTERNS, kbps, gop)
                elif chroma == "422":
                    writer = lambda out, pattern=pattern, sid=source["id"]: render_sdr422(
                        out, asset_width, asset_height, fps, seconds, int(pattern), ffmpeg, sid)
                else:
                    writer = lambda out, pattern=pattern, encoder=encoder, sid=source["id"], kbps=input_kbps(index), gop=gop: render(
                        out.parent, out.stem, GENERATORS[pattern], size, fps, seconds, encoder, ffmpeg,
                        id_overlay(sid, asset_width, asset_height, seconds), kbps, gop)
                jobs[path] = writer
                if extension == "mp4" and generation.get("audio", False):
                    video = path
                    path = path.with_stem(path.stem + "_stereo")
                    jobs[path] = lambda out, video=video, sid=source["id"]: add_test_audio(
                        ffmpeg, video, out, sid, seconds)
                    source["has_audio"] = True
                source.update(kind=raw or ("v210" if chroma == "422" else "video"),
                              path=runtime_path(path), width=asset_width, height=asset_height)
                if spec.get("mxl"):
                    # The mixer reads this source as an MXL flow. A writer outside the mixer
                    # (mxl_writers.py) loops the source's own clip, packed v210 pictures rendered
                    # above, into that flow; "clip" is the writer's key, which the mixer ignores.
                    source.update(kind="mxl", url=MXL_DOMAIN, flow=str(uuid.uuid5(uuid.NAMESPACE_URL, source["id"])),
                                  clip=source.pop("path"))
                elif spec.get("ndi"):
                    # The mixer receives this source over NDI. The same writers process sends the
                    # source's clip, packed UYVY pictures rendered above, as an NDI source on this
                    # host; its stream name stands in until the setup puts the full name (machine
                    # and stream, as NDI discovery lists it) in the show.
                    source.update(kind="ndi", name=ndi_senders.stream_name(source["id"]), extra_ips="127.0.0.1",
                                  clip=source.pop("path"))
                elif source["kind"] == "video":
                    # These clips are ours: 8-bit SDR or 10-bit HLG, 4:2:0, which NVDEC hands out as
                    # NV12 or P010. Saying so lets a source that matches the canvas skip its colour filter.
                    source["decoded_format"] = "nv12" if color == "sdr" else "p010le"
            elif kind == "browser":
                if "pattern" in spec:
                    if spec["pattern"] != "alpha" or "url" in spec:
                        raise ValueError(f"{name}: browser pattern must be alpha, without a url")
                    motion = spec.get("motion", "static")
                    if motion not in BROWSER_MOTIONS:
                        raise ValueError(f"{name}: browser motion must be {', '.join(BROWSER_MOTIONS)}")
                    url = page_url(DEMO_DIR / "browser_alpha.html", source=source["id"], motion=motion)
                    source["capture_cadence"] = "continuous" if motion == "dynamic" else "on_change"
                else:
                    url = spec["url"]
                if "has_audio" in spec:
                    source["has_audio"] = spec["has_audio"]
                source.update(kind="browser", url=url, width=spec.get("width", width), height=spec.get("height", height), color="sdr")
            else:
                if kind == "download":
                    url = spec["url"]
                    if urlparse(url).scheme not in ("http", "https"):
                        raise ValueError(f"{name}: download URL must use HTTP(S)")
                    suffix = Path(urlparse(url).path).suffix or ".mp4"
                    path = media_dir / "assets" / "downloads" / (hashlib.sha256(url.encode()).hexdigest()[:20] + suffix)
                    jobs[path] = lambda out, url=url: download(out, url)
                else:
                    path = media_dir / spec["path"]
                    if not path.is_relative_to(media_dir) or ".." in path.parts or not path.is_file():
                        raise ValueError(f"{name}: file path must exist under --media-dir")
                # Every source is an independent input: never two reading one clip.
                if path in clips:
                    raise ValueError(f"{name}: a download or file feeds one source only (weight 1, unique clip)")
                clips.add(path)
                source.update(kind="video", path=runtime_path(path))
                if spec.get("interlaced"):
                    if spec["interlaced"] is not True or spec.get("decode_storage", "cuda") != "cuda":
                        raise ValueError(f"{name}: interlaced is true on a file or download input decoded on linear CUDA")
                    # Field-coded or MBAFF video: decoded on linear CUDA and deinterlaced as its source
                    # filter (config.md: deinterlace); decoded_format names the decoder's storage.
                    source.update(deinterlace=True, decoded_format=spec.get("decoded_format", "nv12"))
            if spec.get("interlaced") and kind == "browser":
                raise ValueError(f"{name}: interlaced applies to file and download inputs")
            source.update({key: spec[key] for key in ("decode_storage", "extra_hw_frames", "transform") if key in spec})
            sources.append(source)
    # Graphics need fewer pixels than the program; the compositor scales them
    # in its draw pass. Bound decode/upload cost independently of canvas size.
    wipe_scale = min(1, 960 / max(width, height))
    wipe_w, wipe_h = (max(2, round(side * wipe_scale / 2) * 2) for side in (width, height))
    wipe_size = f"{wipe_w}x{wipe_h}"
    wipes = []
    for pattern, name in WIPE_NAMES.items():
        wipe = media_dir / "media_wipes" / f"synthetic_v2_{pattern}_{wipe_size}_{fps_name}.mov"
        jobs[wipe] = lambda out, pattern=pattern: render_wipe(out, wipe_size, fps, ffmpeg, pattern)
        # Decoded as RGBA in the wipe cache: lavfi writes every picture that starts within the duration.
        wipes.append(({"id": pattern, "name": name, "path": runtime_path(wipe), "duration_seconds": WIPE_SECONDS},
                      wipe_w * wipe_h * 4 * math.ceil(WIPE_SECONDS * fps)))
    scene_list = scenes(sources, width, height, scene_count, recipe["layouts"], seed,
                        alpha_background=recipe.get("alpha_background"), keyed=recipe.get("keyed_scenes"))
    # The MXL and NDI sources also get one scene each of their own, the first on program at start, so
    # they are easy to find.
    for live in ("ndi", "mxl"):
        ids = [s["id"] for s in sources if s.get("kind") == live]
        if ids:
            side = math.ceil(math.sqrt(len(ids)))
            w, h = width // side // 2 * 2, height // side // 2 * 2
            scene_list.insert(0, {"id": live, "items": [
                {"source": sid, "dst": {"x": i % side * w, "y": i // side * h, "w": w, "h": h}, "fit": "contain"}
                for i, sid in enumerate(ids)]})
    # Keys are added after scene generation: ordinary sources that scenes could
    # use, but generated layouts should not scatter graphics into grids.
    pages, rows = recipe.get("dsk", []), recipe.get("dsk_keys", [])
    pack = recipe.get("graphics_pack", False)
    if pack is not False and (not isinstance(pack, dict) or set(pack) != {"gallery"} or not isinstance(pack["gallery"], bool)):
        raise ValueError('graphics_pack must be false or {"gallery": true | false}')
    # The pack's keys are keys too: with it, a clean feed needs no page or row.
    validate_dsk(pages, recipe.get("clean_feed", False) and not pack, rows)
    rects, keys = dsk_rects(width, height), []
    combo = any(row["source"] == COMBO_PAGES for row in rows)
    declared = [s["id"] for s in sources]   # before the pages: what the rows' references index
    for page in pages:
        x, y, w, h = rects[page]
        window_w, window_h = DSK_WINDOWS[page]
        # The clock and lower third hold still between updates; only the ticker and left bug animate continuously.
        sources.append({"id": f"dsk_{page}", "kind": "browser", "url": page_url(DEMO_DIR / "dsk" / f"{page}.html", fps=paint_rate(fps)),
                        "width": window_w, "height": window_h, "color": "sdr",
                        "capture_cadence": "on_change" if page in ("lower_third", "bug_right") else "continuous"})
        # Each window is its graphic and nothing else, so its rectangle is all the keyer needs to compose.
        # On from the start, so a fresh demo airs its graphics without an operator turning each key on.
        keys.append({"id": page, "source": f"dsk_{page}", "dst": {"x": x, "y": y, "w": w, "h": h}, "on": True})
    if combo:
        # The pages as one graphics scene, flattened and keyed as one: one key pass for all of them,
        # and each page an item mixer.item takes in and out. Each page blends, as its own key would:
        # drawn opaque (a page item's default), its whole window is a black box in the combo.
        scene_list.append({"id": "graphics", "flatten": True, "label": "Graphics",
                           "items": [{"id": k["id"], "source": k["source"], "dst": k["dst"], "fit": "stretch",
                                      "blend": True} for k in keys]})
        keys = [{"id": "graphics", "source": "graphics", "label": "Graphics", "on": True}]
    flattened = [scene["id"] for scene in scene_list if scene.get("flatten")]   # what scene:<n> indexes
    for i, row in enumerate(r for r in rows if r["source"] != COMBO_PAGES):
        # Another alpha source of the show, or another key of the combo, in a page's place or over the
        # whole canvas, fitted.
        x, y, w, h = rects.get(row.get("place", "full"), (0, 0, width, height))
        keys.append({"id": f"key_{i + 1}", "source": dsk_ref_source(row["source"], declared, flattened),
                     "dst": {"x": x, "y": y, "w": w, "h": h},
                     "fit": "contain", "on": row.get("on", False)})
    default_wipe = "diagonal"
    if pack:
        # After the rows: scene:<n> counts the flattened scenes before the pack's. Its scenes and keys
        # come last, its stinger first among the wipes: the web UI preselects the first wipe (W, and
        # Auto once a wipe is chosen) and control.default_wipe names it to the other control surfaces.
        short = generation.get("short", False)
        if not isinstance(short, bool):
            raise ValueError("generation.short must be true or false")
        cameras = [{"id": s["id"], "what": SOURCE_KINDS.get(s["kind"], s["kind"])} for s in sources[:len(declared)]
                   if s["kind"] != "browser" and not s.get("alpha")][:6]
        built = graphics_pack.build({**canvas, "width": width, "height": height, "fps": fps}, cameras, media_dir,
                                    runtime_path, short=short, gallery=pack["gallery"], keys_on=not pages,
                                    ffmpeg=ffmpeg, vpx_ffmpeg=vpx_ffmpeg)
        sources += built.sources
        scene_list += built.scenes
        keys += built.keys
        jobs.update(built.jobs)
        wipes[:0] = built.wipes
        default_wipe = built.wipes[0][0]["id"]
        if built.skipped:
            print("Alpha formats left out: " + "; ".join(built.skipped), flush=True)
    renditions = with_clean_feed(recipe)
    doc = {"canvas": canvas, "sources": sources, "scenes": scene_list,
           "browser_frame_queue": recipe.get("browser_frame_queue", earlier_browser_ring_size(recipe.get("browser_ring_size", default_browser_frame_queue(fps)))),
           "initial_scene": scene_list[0]["id"], "renditions": renditions,
           "wipes": fit_wipes(wipes),
           "wipe_color": "sdr", "control": {"direct": True, "transition": "cut", "default_wipe": default_wipe}}
    if "aux_buses" in recipe:
        doc["aux_buses"] = recipe["aux_buses"]
    if keys:
        doc["dsk"] = {"keys": keys}
    if "max_compositor_layers" in recipe:
        doc["max_compositor_layers"] = recipe["max_compositor_layers"]
    scene_edits.apply(doc, recipe.get("scene_edits", {}))   # the operator's Scene card edits
    doc["canvas"] = {**doc["canvas"], "flatten_spare": spare_flatten_slots(doc)}
    parse(doc)   # the whole show, distinct Janus RTP/RTCP port pairs included
    return doc, jobs, allocation


def with_clean_feed(recipe):
    """The recipe's renditions, and the clean SDR copy when it asks for a clean feed."""
    renditions = recipe["renditions"]
    if recipe.get("clean_feed"):
        sdr = next((r for r in renditions if r.get("color") == "sdr" or r.get("id") == "sdr"), renditions[0])
        # clean_rendition: the fields in which the clean copy differs, such as its preset and bitrate.
        clean = {**sdr, "id": f"{sdr['id']}_clean", "feed": "clean", "port": CLEAN_PORT,
                 **recipe.get("clean_rendition", {}), "color": "sdr"}
        if clean.get("codec") != sdr.get("codec") and "profile" not in recipe.get("clean_rendition", {}):
            clean["profile"] = "main" if clean.get("codec") == "hevc_nvenc" else "baseline"
        renditions = [*renditions, clean]
    return renditions


# Free flatten slots a Setup show has, so the Scene card can flatten a scene while it runs (config.md,
# canvas.flatten_spare); fewer where every source with alpha would hand its frames to too many places.
FLATTEN_SPARE = 2


def spare_flatten_slots(doc) -> int:
    """canvas.flatten_spare for *doc*: the recipe's (FLATTEN_SPARE unless it says), lowered to what the
    fan-out of every source with alpha has room for (config.MAX_FAN_OUT)."""
    from pyplumber.mixer.config import ConfigError, MAX_FAN_OUT
    spare = doc["canvas"].get("flatten_spare", FLATTEN_SPARE)
    while spare > 0:
        try:
            parse({**doc, "canvas": {**doc["canvas"], "flatten_spare": spare}})
            return spare
        except ConfigError as exc:
            if f"at most {MAX_FAN_OUT}" not in str(exc):
                return spare   # another error: parse(doc) names it
            spare -= 1
    return 0


def prepare(recipe, media_dir: Path, *, runtime_media_dir=None, ffmpeg="ffmpeg", vpx_ffmpeg=None, progress=None) -> Path:
    """Prepare cached assets; optional progress(completed, total) counts ready files."""
    media_dir = media_dir.resolve()
    doc, jobs, allocation = plan(recipe, media_dir, runtime_media_dir, ffmpeg, vpx_ffmpeg=vpx_ffmpeg)
    if not shutil.which(ffmpeg):
        raise ValueError(f"FFmpeg not found: {ffmpeg}")
    graphics_pack.remove_stale(media_dir)
    print("Independent sources: " + ", ".join(f"{name}={n}" for name, n in allocation.items()), flush=True)
    try:
        if progress:
            progress(0, len(jobs))
        for completed, (path, writer) in enumerate(jobs.items(), 1):
            ensure_asset(path, writer)
            if progress:
                progress(completed, len(jobs))
    finally:
        shutil.rmtree(media_dir / "assets" / HLG_PATTERNS, ignore_errors=True)
    config_path = media_dir / "mixer.demo.json"
    write_atomic(config_path, json.dumps(doc, indent=2) + "\n")
    print(f"Config: {config_path} ({len(doc['sources'])} sources, {len(doc['scenes'])} scenes)", flush=True)
    return config_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--media-dir", type=Path, default=Path("media"))
    parser.add_argument("--runtime-media-dir", type=Path, help="media mount path seen by the mixer, if different")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--vpx-ffmpeg", help="an FFmpeg with libvpx for the graphics pack's WebM files, when --ffmpeg has none")
    args = parser.parse_args(argv)
    try:
        recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
        prepare(recipe, args.media_dir, runtime_media_dir=args.runtime_media_dir, ffmpeg=args.ffmpeg,
                vpx_ffmpeg=args.vpx_ffmpeg)
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Demo preparation failed: {error}\n")


if __name__ == "__main__":
    main()
