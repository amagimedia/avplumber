"""What the broadcast graphics pack holds, without drawing anything: each graphic's size, loop
length and drawing rate, and the alpha format each is written in. Setup budgets the pack from these
tables (graphics_pack.cost) with neither Pillow nor FFmpeg; graphics.py draws the graphics and
media.py writes them.

A graphic's motion is authored in seconds and drawn at the canvas rate, so a 60 fps show gets 60
pictures a second. Only the ticker, the guest lower third and the stinger need that: above 30 fps
the slow graphics are drawn at exactly half the canvas rate, each picture shown twice (2:2), which
keeps their CPU decoding near the cost of a 25 or 30 fps show.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from pyplumber.mixer.config import parse_rate, rate_weight

# The start of the pack's media names: its folders under assets/ and its stinger under media_wipes/.
MEDIA_PREFIX = "graphics_pack_v"
# From this capacity rate up (50, 59.94, 60) the slow graphics are drawn at half the canvas rate.
HALF_RATE_FROM = 50
SHORT = 0.25   # the demo's short mode: every loop a quarter as long


@dataclass(frozen=True)
class Spec:
    """One graphic: its canvas size (even), loop length in seconds (0: a still), the role words its
    caption ends with; *full_rate*: drawn at the canvas rate on every canvas; *caption_on_cover*:
    the caption goes only on frames opaque everywhere (a transition's)."""
    size: tuple[int, int]
    seconds: float
    role: str
    full_rate: bool = False
    caption_on_cover: bool = False

    def clip_rate(self, fps) -> Fraction:
        """The rate the graphic is drawn at on a canvas of *fps*: the canvas rate, or exactly half of
        it for a slow graphic on a 50, 59.94 or 60 fps canvas."""
        rate = Fraction(parse_rate(fps))
        return rate if self.full_rate or rate_weight(rate) < HALF_RATE_FROM else rate / 2

    def frames(self, fps, scale: float = 1.0) -> int:
        """Pictures in one loop on a canvas of *fps*, its length times *scale* (the demo's short
        mode); 1 for a still."""
        return 1 if not self.seconds else max(2, round(self.seconds * scale * self.clip_rate(fps)))

    def loop_seconds(self, fps, scale: float = 1.0) -> Fraction:
        """The loop's exact length: its pictures over its rate (2.002 s for 2 s at 59.94 fps)."""
        return Fraction(self.frames(fps, scale)) / self.clip_rate(fps) if self.seconds else Fraction(0)


L3_SIZE = (1200, 224)
CLOCK_SIZE = (416, 144)
LIVE_SIZE = (320, 128)       # a key and fill pair: multiples of 16, at least 256 x 128 (NVENC/NVDEC)
SCORE_SIZE = (480, 112)
WEATHER_SIZE = (320, 160)
TICKER_SIZE = (1920, 96)
STINGER_SIZE = (960, 544)    # scaled 2:1 over a 1080p canvas by the wipe: a quarter of the pixels to decode
CARD_SIZE = (384, 224)       # also a key and fill pair: multiples of 16, so H.264 crops nothing

SPECS = {
    "l3_news": Spec(L3_SIZE, 4, "lower third"),
    "l3_guest": Spec(L3_SIZE, 6, "guest L3, animates in/out", full_rate=True),
    "l3_breaking": Spec(L3_SIZE, 4, "breaking L3"),
    "bug_logo": Spec((256, 256), 4, "logo bug"),
    "bug_clock": Spec(CLOCK_SIZE, 6, "clock bug (loop, not real time)"),
    "bug_live": Spec(LIVE_SIZE, 2, "LIVE bug"),
    "bug_score": Spec(SCORE_SIZE, 4, "score bug"),
    "bug_weather": Spec(WEATHER_SIZE, 4, "weather bug"),
    # Nominal: the ticker's loop is its text's length over its step (graphics.ticker_frames).
    "ticker": Spec(TICKER_SIZE, 23, "ticker", full_rate=True),
    "stinger": Spec(STINGER_SIZE, 2, "stinger", full_rate=True, caption_on_cover=True),
    "sponsor": Spec((384, 128), 0, "sponsor tag"),
    "station": Spec((256, 96), 0, "station ID"),
}
CARD = Spec(CARD_SIZE, 3, "format card")

# Caption and label words of each format (alpha_test_media.FORMATS names, and key_fill).
FORMAT_LABELS = {
    "prores4444": "ProRes 4444 10-bit", "prores4444xq": "ProRes 4444 XQ 10-bit",
    "prores4444_12": "ProRes 4444 12-bit", "prores4444xq_12": "ProRes 4444 XQ 12-bit",
    "qtrle": "qtrle ARGB", "png_mov": "PNG in MOV",
    "vp9_alpha": "WebM VP9 alpha", "vp8_alpha": "WebM VP8 alpha",
    "png_seq": "PNG sequence", "tga_seq": "TGA sequence", "png_still": "PNG still", "tiff_still": "TIFF still",
    "key_fill": "Key+fill H.264",
    # Planar GBRA: the mixer converts these on the CPU first (doc/mixer.md, "Alpha inputs").
    "cineform": "CineForm (CPU fallback)", "utvideo": "UT Video (CPU fallback)", "ffv1": "FFV1 YUVA 10-bit",
}
# What every FFmpeg build that can run the demo writes: assumed when the FFmpeg at hand cannot be
# asked (a plan without FFmpeg, in tests); preparing then fails on the missing FFmpeg anyway.
BASELINE = {"prores4444", "prores4444xq", "qtrle", "png_mov", "png_seq", "tga_seq", "png_still", "tiff_still", "key_fill"}
# Decoded on the GPU (two NVDEC sessions a pair), not on the CPUs; and decoded once, then repeated.
GPU_FORMATS = {"key_fill"}
STILL_FORMATS = {"png_still", "tiff_still"}

# Show graphics: their formats in order of preference, the first one this FFmpeg writes is used.
SHOW_FORMATS = {
    "l3_news": ("prores4444",),
    "l3_guest": ("prores4444xq",),
    "l3_breaking": ("tga_seq",),
    "bug_logo": ("png_seq",),
    "bug_clock": ("png_mov",),
    "bug_live": ("key_fill", "qtrle"),
    "bug_score": ("vp9_alpha", "prores4444"),
    "bug_weather": ("vp8_alpha", "png_seq"),
    "ticker": ("qtrle",),
    "sponsor": ("tiff_still",),
    "station": ("png_still",),
}
# Graphics that are media wipes, not sources: a file each (no sequence, no key and fill pair) that
# the mixer's wipe chain plays once per take, so nothing decodes them between takes.
WIPE_FORMATS = {"stinger": ("prores4444",)}
# A graphic drawn differently gets a new file name: prepare keeps any file it finds
# (prepare_demo.ensure_asset), so a media dir prepared before writes the new drawing.
REVISIONS = {"stinger": 2, "ticker": 2, "l3_guest": 2, "card": 2}
# The gallery: one format card per variant, in this order.
GALLERY = ("prores4444", "prores4444xq", "prores4444_12", "prores4444xq_12", "qtrle", "png_mov", "vp9_alpha",
           "vp8_alpha", "png_seq", "tga_seq", "png_still", "tiff_still", "key_fill", "cineform", "utvideo", "ffv1")
