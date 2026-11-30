"""Test media with alpha: a few patterns that expose transparency bugs, each written in the
formats mixer users bring (ProRes 4444, QuickTime Animation, PNG/TGA/TIFF/EXR stills and
sequences, animated WebP/APNG/GIF, CineForm, FFV1, UT Video) and as a key+fill pair.

    python3 demos/mixer/alpha_test_media.py <out_dir> [--ffmpeg /usr/local/bin/ffmpeg] [--seconds 4]

Patterns, 1920x1080 at 25 fps, each a seamless loop:
  ramp       colour bars under an alpha ramp from 0 to 1: semi-transparency and premultiplication
  shapes     a soft disc, a hard square, 1-px lines and text moving over full transparency: edges
  lower3rd   a 60 % opaque box sliding in with opaque text: a realistic key
  checker    8-px and 1-px alpha checkers: filtering of alpha (thumbnails shrink 8:1)
  trap       pure magenta under alpha 0 everywhere it is transparent: a straight/premultiplied
             mix-up or a filter that reads colour under alpha 0 shows magenta fringes
Each pattern is generated once as straight (unpremultiplied) RGBA, kept losslessly in FFV1, and
every format is encoded from that, so a decoder's output can be compared with the source.
Formats an encoder build lacks are skipped and listed.

VP8/VP9 alpha WebM needs an ffmpeg with libvpx: the mixer image's has it, as do most distribution
builds (--ffmpeg /usr/bin/ffmpeg). Its alpha is a second VP8/VP9 stream in Matroska BlockAdditional,
so ffprobe reports yuv420p with the tag alpha_mode=1, and only libvpx decodes it (yuva420p; FFmpeg's
native decoders and NVDEC give the colour alone). The mixer decodes an alpha source or wipe clip in
WebM with libvpx itself:

    {"id": "gfx", "kind": "video", "path": "<out_dir>/vp9_alpha/lower3rd.webm", "alpha": true}

A decoder's alpha against the master, in dB (about 50 for libvpx-vp9 on ramp, under 5 for an opaque decode):

    ffmpeg -c:v libvpx-vp9 -i <out_dir>/vp9_alpha/ramp.webm -i <out_dir>/master/ramp.nut -lavfi \\
        "[0:v]format=rgba,alphaextract[a];[1:v]format=rgba,alphaextract[b];[a][b]psnr" -f null -
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 25
PATTERNS = ("ramp", "shapes", "lower3rd", "checker", "trap")


def _font(size):
    for path in ("/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                 "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    # Pillow's own scalable font (10.1 and later), so a host or image without these fonts still
    # draws captions at the size asked for rather than in the 11-px bitmap font.
    return ImageFont.load_default(size)


def _bars():
    colours = [(235, 235, 235), (235, 235, 16), (16, 235, 235), (16, 235, 16),
               (235, 16, 235), (235, 16, 16), (16, 16, 235), (16, 16, 16)]
    img = np.zeros((H, W, 3), np.uint8)
    for i, c in enumerate(colours):
        img[:, i * W // 8:(i + 1) * W // 8] = c
    return img


def frame(pattern, n, frames):
    """Straight RGBA frame `n` of `frames` (a loop) as an HxWx4 uint8 array."""
    t = n / frames
    rgba = np.zeros((H, W, 4), np.uint8)
    if pattern == "ramp":
        rgba[..., :3] = _bars()
        phase = (np.arange(W) / (W - 1) + t) % 1.0   # the ramp scrolls so every alpha meets every bar
        rgba[..., 3] = np.rint(255 * np.abs(2 * phase - 1))[None, :].astype(np.uint8)
        return rgba
    if pattern == "checker":
        y, x = np.mgrid[0:H, 0:W]
        coarse = ((x // 8 + y // 8) % 2).astype(bool)
        fine = ((x + y) % 2).astype(bool)
        rgba[..., :3] = (255, 255, 255)
        rgba[..., 3] = np.where(x < W // 2, coarse, fine) * 255
        rgba[H // 2:, :, :3] = (255, 200, 0)
        return rgba
    img = Image.new("RGBA", (W, H), (255, 0, 255, 0) if pattern == "trap" else (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    if pattern in ("shapes", "trap"):
        cx = int(W * (0.2 + 0.6 * (0.5 - 0.5 * math.cos(2 * math.pi * t))))
        disc = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(disc).ellipse([cx - 180, 200, cx + 180, 560], fill=(40, 160, 255, 255))
        disc = disc.filter(ImageFilter.GaussianBlur(24))   # soft edge: partial alpha all around
        img.alpha_composite(disc)
        sx = int(W * (0.8 - 0.6 * (0.5 - 0.5 * math.cos(2 * math.pi * t))))
        draw.rectangle([sx - 120, 620, sx + 120, 860], fill=(255, 220, 0, 255))
        for i in range(12):
            y = 120 + 6 * i
            draw.line([(80, y), (W - 80, y)], fill=(255, 255, 255, 255), width=1)
        draw.text((80, 900), f"ALPHA EDGES  frame {n:03d}", font=_font(56), fill=(255, 255, 255, 255))
        if pattern == "trap":
            # Straight colour of magenta wherever alpha is 0: the PIL composite above keeps it.
            arr = np.array(img)
            arr[arr[..., 3] == 0, :3] = (255, 0, 255)
            return arr
        return np.array(img)
    if pattern == "lower3rd":
        slide = min(1.0, 4 * t) if t < 0.75 else max(0.0, 4 * (1 - t))   # in, hold, out
        x0 = int(-1400 + 1480 * (1 - (1 - slide) ** 3))
        draw.rectangle([x0, 820, x0 + 1320, 980], fill=(10, 30, 80, 153))   # 60 % opaque
        draw.rectangle([x0, 820, x0 + 16, 980], fill=(255, 180, 0, 255))
        draw.text((x0 + 48, 836), "Jane Example", font=_font(64), fill=(255, 255, 255, 255))
        draw.text((x0 + 48, 912), "Correspondent, Somewhere", font=_font(40), fill=(220, 220, 220, 255))
        return np.array(img)
    raise ValueError(pattern)


def _run(cmd, **kw):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, **kw)


def master(ffmpeg, out, pattern, frames, *, size=(W, H), fps: int | Fraction = FPS, draw=None):
    """The lossless straight-RGBA source every format is encoded from: `frames` pictures of `size`
    from `draw(n)` (an HxWx4 uint8 array; by default this module's `pattern`), at `fps`. In NUT, whose
    time base is the rate's own: Matroska's millisecond timestamps would give the encodes of a 29.97 or
    59.94 fps master 19001/317 fps and the like."""
    draw = draw or (lambda n: frame(pattern, n, frames))
    path = out / "master" / f"{pattern}.nut"
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen([ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{size[0]}x{size[1]}",
                             "-r", str(fps), "-i", "-", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgra", str(path)],
                            stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for n in range(frames):
        proc.stdin.write(np.ascontiguousarray(draw(n)).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"ffv1 master of {pattern} failed")
    return path


# name -> (encoder needed, file suffix, ffmpeg output arguments). Video formats keep the loop's
# length; "_seq" formats write numbered frames; "still" formats take frame 0.
FORMATS = {
    "prores4444":    ("prores_ks", ".mov", ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", "-alpha_bits", "16"]),
    "prores4444xq":  ("prores_ks", ".mov", ["-c:v", "prores_ks", "-profile:v", "4444xq", "-pix_fmt", "yuva444p10le", "-alpha_bits", "16"]),
    # 12-bit input: FFmpeg's prores_ks takes 10-bit pictures only (FFmpeg 7), so writable() skips
    # these where the encoder lists no yuva444p12le instead of writing a 10-bit file under the name.
    "prores4444_12": ("prores_ks", ".mov", ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p12le", "-alpha_bits", "16"]),
    "prores4444xq_12": ("prores_ks", ".mov", ["-c:v", "prores_ks", "-profile:v", "4444xq", "-pix_fmt", "yuva444p12le", "-alpha_bits", "16"]),
    "qtrle":         ("qtrle", ".mov", ["-c:v", "qtrle", "-pix_fmt", "argb"]),
    "png_mov":       ("png", ".mov", ["-c:v", "png", "-pix_fmt", "rgba"]),
    "cineform":      ("cfhd", ".mov", ["-c:v", "cfhd", "-pix_fmt", "gbrap12le"]),
    "ffv1":          ("ffv1", ".mkv", ["-c:v", "ffv1", "-pix_fmt", "yuva444p10le"]),
    "utvideo":       ("utvideo", ".avi", ["-c:v", "utvideo", "-pix_fmt", "gbrap"]),
    "webp_anim":     ("libwebp_anim", ".webp", ["-c:v", "libwebp_anim", "-lossless", "1", "-loop", "0"]),
    "apng":          ("apng", ".apng", ["-c:v", "apng", "-plays", "0", "-pix_fmt", "rgba"]),
    "gif":           ("gif", ".gif", ["-filter_complex", "[0:v]split[a][b];[a]palettegen=reserve_transparent=1[p];[b][p]paletteuse=alpha_threshold=128", "-loop", "0"]),
    "vp9_alpha":     ("libvpx-vp9", ".webm", ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", "20", "-auto-alt-ref", "0"]),
    "vp8_alpha":     ("libvpx", ".webm", ["-c:v", "libvpx", "-pix_fmt", "yuva420p", "-b:v", "8M", "-auto-alt-ref", "0"]),
    "png_seq":       ("png", "_seq/%04d.png", ["-c:v", "png", "-pix_fmt", "rgba"]),
    "tga_seq":       ("targa", "_seq/%04d.tga", ["-c:v", "targa", "-pix_fmt", "bgra"]),
    "png_still":     ("png", ".png", ["-frames:v", "1", "-c:v", "png", "-pix_fmt", "rgba"]),
    "png16_still":   ("png", ".png", ["-frames:v", "1", "-c:v", "png", "-pix_fmt", "rgba64be"]),
    "tiff_still":    ("tiff", ".tiff", ["-frames:v", "1", "-c:v", "tiff", "-pix_fmt", "rgba"]),
    "exr_still":     ("exr", ".exr", ["-frames:v", "1", "-c:v", "exr", "-pix_fmt", "gbrapf32le"]),
    "webp_still":    ("libwebp", ".webp", ["-frames:v", "1", "-c:v", "libwebp", "-lossless", "1"]),
}


# A key and fill pair: the fill is the straight colour and the key a grey picture of alpha, both
# ordinary 4:2:0 video any decoder (NVDEC included) plays; the mixer joins them. The key is limited
# range like an SDI key signal: luma 16 is transparent, 235 opaque.
KEY_FILL_FILTERS = {"fill": "format=rgba,format=yuv420p", "key": "format=rgba,alphaextract,format=yuv420p"}


def key_fill_codec(have):
    """(encoder options, file suffix) of a key and fill pair's two files with the encoders in `have`."""
    codec = "h264_nvenc" if "h264_nvenc" in have else "libx264" if "libx264" in have else "ffv1"
    return ["-c:v", codec] + (["-cq", "16", "-preset", "p5"] if codec.endswith("nvenc") else []), ".mkv" if codec == "ffv1" else ".mp4"


def render_key_fill(ffmpeg, src, path, part, have):
    """The fill or the key (`part`) of master `src` as the video file `path`."""
    _run([ffmpeg, "-y", "-v", "error", "-i", str(src), "-vf", KEY_FILL_FILTERS[part], *key_fill_codec(have)[0], str(path)])


def encode(ffmpeg, src, path, name):
    """Master `src` as format `name` at `path`. An image sequence's `path` is its directory;
    `name` key_fill:fill and key_fill:key are the two files of a key and fill pair."""
    if name.startswith("key_fill:"):
        render_key_fill(ffmpeg, src, path, name.split(":")[1], encoders(ffmpeg))
        return
    if "%" in FORMATS[name][1]:
        path.mkdir()
        path = path / Path(FORMATS[name][1]).name
    _run([ffmpeg, "-y", "-v", "error", "-i", str(src), *FORMATS[name][2], str(path)])


def render_one(ffmpeg, path, name, pattern, seconds):
    """One file of format `name` showing `pattern`, written to `path`: for a caller that wants a
    single clip (the demo's Setup makes its alpha clips with it) and not the whole matrix."""
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        encode(ffmpeg, master(ffmpeg, Path(work), pattern, max(1, round(seconds * FPS))), path, name)


def _listing(ffmpeg, what):
    """The names in `ffmpeg -encoders` or `-decoders`; none when this FFmpeg cannot be run."""
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", f"-{what}"], capture_output=True, text=True).stdout
    except OSError:
        return set()
    return {line.split()[1] for line in out.splitlines()[10:] if len(line.split()) > 1}


def encoders(ffmpeg):
    return _listing(ffmpeg, "encoders")


def decoders(ffmpeg):
    return _listing(ffmpeg, "decoders")


def pix_fmts(ffmpeg, encoder):
    """The pixel formats `encoder` takes, empty when it does not say (most image encoders)."""
    out = subprocess.run([ffmpeg, "-hide_banner", "-h", f"encoder={encoder}"], capture_output=True, text=True).stdout
    line = next((line for line in out.splitlines() if "Supported pixel formats:" in line), "")
    return set(line.split(":", 1)[1].split()) if line else set()


def writable(ffmpeg):
    """The FORMATS this FFmpeg writes: its encoder is there and takes the row's -pix_fmt."""
    have, taken, names = encoders(ffmpeg), {}, set()
    for name, (encoder, _, opts) in FORMATS.items():
        if encoder not in have:
            continue
        wanted = opts[opts.index("-pix_fmt") + 1] if "-pix_fmt" in opts else None
        if encoder not in taken:
            taken[encoder] = pix_fmts(ffmpeg, encoder)
        if wanted is None or not taken[encoder] or wanted in taken[encoder]:
            names.add(name)
    return names


def main():
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--patterns", default=",".join(PATTERNS))
    args = ap.parse_args()
    frames = max(1, round(args.seconds * FPS))
    have = encoders(args.ffmpeg)
    skipped = sorted(set(FORMATS) - writable(args.ffmpeg))
    for pattern in args.patterns.split(","):
        src = master(args.ffmpeg, args.out, pattern, frames)
        for name, (_, suffix, opts) in FORMATS.items():
            if name in skipped:
                continue
            dst = args.out / name / f"{pattern}{suffix}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            _run([args.ffmpeg, "-y", "-v", "error", "-i", str(src), *opts, str(dst)])
        kf = args.out / "keyfill"
        kf.mkdir(exist_ok=True)
        for part in KEY_FILL_FILTERS:
            render_key_fill(args.ffmpeg, src, kf / f"{pattern}_{part}{key_fill_codec(have)[1]}", part, have)
        print(f"{pattern}: done")
    if skipped:
        print("skipped (encoder or its pixel format missing in this ffmpeg):", ", ".join(skipped))


if __name__ == "__main__":
    main()
