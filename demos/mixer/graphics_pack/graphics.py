"""Broadcast-style graphics with real transparency for the graphics pack: lower thirds, corner
bugs, a ticker, a transition stinger, stills and a format card. Each is drawn at its own size
(not full frame) as straight RGBA, with soft edges and drop shadows, so every file has partial
alpha all around its shapes and not only 0 and 255.

Every frame carries a small caption pill naming the file's format and the graphic's role
(``ProRes 4444 10-bit - lower third``), drawn from the same table that picks the encoder, so a
caption cannot disagree with its file. The stinger's frames carry it only while it covers the
whole frame, so the wipe is clear where it starts and ends.

Static parts (plates, shadows, text) are built once per graphic; a frame only places, fades,
wipes or turns them, so a few hundred small frames take seconds. Sizes, loop lengths and rates are
catalog.py's; a drawing gets the picture's place in its loop (Tick) and moves by its phase or, where
its motion is timed (the guest lower third, the clock, the ticker's step), by seconds and frames.

Motion is drawn for the frame rate: what scrolls at a steady speed (the ticker) moves a whole
number of pixels every picture, and what eases (a lower third's slide) is placed between pixels,
so neither steps unevenly (`ticker_step`, `put`).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import math
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from demos.mixer.alpha_test_media import _font
from .catalog import (CARD, CLOCK_SIZE, L3_SIZE, LIVE_SIZE, SCORE_SIZE, SHORT, SPECS, STINGER_SIZE, TICKER_SIZE,
                      WEATHER_SIZE, Spec)

CAPTION_PX = 16          # caption text height: readable on a 1080p program at 1:1
CAPTION_H = 26           # its pill, kept clear of the animation at the bottom of each canvas
NAVY, INK, WHITE, GREY = (12, 24, 54), (8, 12, 24), (255, 255, 255), (206, 214, 228)
ACCENT = {"news": (255, 166, 0), "guest": (0, 196, 180), "breaking": (226, 28, 40)}


@dataclass(frozen=True)
class Tick:
    """Picture *n* of a loop of *frames* pictures that stands for *seconds* of motion, the catalog's
    loop length. At whole rates the pictures last exactly that long; at 29.97 and 59.94 they last
    0.1 % longer, as in timecode; in the demo's short mode a quarter of it (the motion plays faster)."""
    n: int
    frames: int
    seconds: float

    @property
    def t(self) -> float:
        """The loop's phase in [0, 1)."""
        return self.n / self.frames

    @property
    def s(self) -> Fraction:
        """Seconds of motion into the loop, exact: a second is a whole number of pictures at whole rates."""
        return Fraction(self.n, self.frames) * Fraction(self.seconds)


@dataclass(frozen=True)
class Graphic:
    """A graphic of the catalog and draw(tick) -> RGBA image of its canvas. *loop_frames(fps,
    scale)*: the pictures of one loop where its motion decides them and not the catalog's seconds
    (the ticker: its text's length over its step), which then only say about how long that is."""
    spec: Spec
    draw: Callable[[Tick], Image.Image]
    loop_frames: Optional[Callable[[Fraction, float], int]] = None

    @property
    def size(self) -> tuple[int, int]:
        return self.spec.size

    def render(self, tick: Tick, caption: str) -> np.ndarray:
        """The picture at *tick* with *caption* burnt in, as an HxWx4 uint8 straight-RGBA array."""
        img = self.draw(tick).copy()
        if not self.spec.caption_on_cover or img.getchannel("A").getextrema()[0] == 255:
            pill = caption_pill(caption, self.size[0] - 8)
            img.alpha_composite(pill, (4, self.size[1] - pill.height - 2))
        return np.asarray(img)

    def frames(self, fps, scale: float = 1.0) -> int:
        """Pictures in one loop on a canvas of *fps* (Spec.frames, or loop_frames)."""
        if self.loop_frames and self.spec.seconds:
            return self.loop_frames(self.spec.clip_rate(fps), scale)
        return self.spec.frames(fps, scale)

    def loop_seconds(self, fps, scale: float = 1.0) -> Fraction:
        """The loop's exact length: its pictures over its rate."""
        return Fraction(self.frames(fps, scale)) / self.spec.clip_rate(fps) if self.spec.seconds else Fraction(0)

    def pictures(self, fps, scale: float, caption: str):
        """(frames, rate, draw(n)): one loop of it on a canvas of *fps*, for alpha_test_media.master."""
        frames, rate = self.frames(fps, scale), self.spec.clip_rate(fps)
        return frames, rate, lambda n: self.render(Tick(n, frames, self.spec.seconds), caption)


# ---------- drawing helpers ----------

def ease(t: float) -> float:
    """Ease-out cubic on [0, 1], clamped: motion that settles like a broadcast graphic's."""
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def blank(size) -> Image.Image:
    return Image.new("RGBA", size, (0, 0, 0, 0))


def plate(size, fill, radius=10) -> Image.Image:
    img = blank(size)
    ImageDraw.Draw(img).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], radius, fill=fill)
    return img


def shadowed(layer: Image.Image, blur=7, offset=(0, 5), opacity=0.6) -> Image.Image:
    """*layer* over its own soft drop shadow: a blurred, shifted copy of its alpha in black, so its
    edges fade through partial alpha. The layer needs a transparent margin of about 2 x *blur*."""
    alpha = layer.getchannel("A").filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * opacity))
    shadow = blank(layer.size)
    shadow.putalpha(Image.new("L", layer.size, 0))
    shadow.paste(Image.new("RGBA", layer.size, (0, 0, 0, 255)), offset, alpha)
    shadow.alpha_composite(layer)
    return shadow


def faded(img: Image.Image, opacity: float) -> Image.Image:
    if opacity >= 1:
        return img
    out = img.copy()
    out.putalpha(img.getchannel("A").point(lambda v: int(v * max(opacity, 0.0))))
    return out


def wiped(img: Image.Image, progress: float, feather: int = 60) -> Image.Image:
    """*img* revealed from the left up to *progress* (0..1) with a soft *feather*-px edge."""
    w = img.width
    edge = progress * (w + feather)
    ramp = np.clip((edge - np.arange(w)) / feather, 0, 1)
    alpha = (np.asarray(img.getchannel("A"), np.float32) * ramp[None, :]).astype(np.uint8)
    out = img.copy()
    out.putalpha(Image.fromarray(alpha))
    return out


SNAP = 1e-3   # a place this close to a whole pixel is that pixel (rounding of n / frames * distance)


def put(canvas: Image.Image, img: Image.Image, x: float, y: float) -> None:
    """alpha_composite at (x, y), which may lie partly off the canvas (Pillow refuses negative
    offsets) and between pixels. A whole-pixel place copies the pixels as they are. A fraction
    is resampled (premultiplied, so soft edges keep their colour): an eased slide then settles
    smoothly, where places rounded to pixels would crawl its last frames a pixel at a time."""
    left, top = math.floor(x + SNAP), math.floor(y + SNAP)
    if x - left > SNAP or y - top > SNAP:
        # A clear pixel all around, so the picture's own edge pixels are resampled against it.
        padded = Image.new("RGBa", (img.width + 2, img.height + 2))
        padded.paste(img.convert("RGBa"), (1, 1))
        img = padded.transform(padded.size, Image.Transform.AFFINE, (1, 0, left - x, 0, 1, top - y), Image.Resampling.BILINEAR).convert("RGBA")
        left, top = left - 1, top - 1
    x, y = left, top
    left, top = max(0, -x), max(0, -y)
    if left >= img.width or top >= img.height or x >= canvas.width or y >= canvas.height:
        return
    canvas.alpha_composite(img.crop((left, top, img.width, img.height)), (x + left, y + top))


def text_size(text, size):
    box = _font(size).getbbox(text)
    return box[2] - box[0], box[3] - box[1]


@lru_cache(maxsize=None)
def caption_pill(text: str, max_w: int) -> Image.Image:
    """The format/role caption: small white text on a 75 % dark pill, shrunk to fit *max_w*."""
    size = CAPTION_PX
    while size > 10 and text_size(text, size)[0] + 20 > max_w:
        size -= 1
    w = min(max_w, text_size(text, size)[0] + 20)
    pill = plate((w, CAPTION_H - 4), (0, 0, 0, 191), radius=(CAPTION_H - 4) // 2)
    ImageDraw.Draw(pill).text((10, (CAPTION_H - 4) // 2), text, font=_font(size), fill=(255, 255, 255, 255), anchor="lm")
    return pill


# ---------- lower thirds (1200 x 224) ----------


@lru_cache(maxsize=None)
def l3_parts(kind: str, name: str, title: str):
    """The static layers of a lower third: (shadowed name plate, shadowed title strip, accent bar,
    text layer), each on the full canvas."""
    accent = ACCENT[kind]
    name_plate = blank(L3_SIZE)
    name_plate.alpha_composite(plate((980, 86), (*NAVY, 224), 6), (40, 22))       # 88 % opaque
    title_plate = blank(L3_SIZE)
    title_plate.alpha_composite(plate((900, 50), (*INK, 178), 6), (60, 112))       # 70 % opaque
    bar = blank(L3_SIZE)
    bar.alpha_composite(plate((14, 140), (*accent, 255), 3), (24, 22))
    text = blank(L3_SIZE)
    d = ImageDraw.Draw(text)
    d.text((70, 65), name, font=_font(48), fill=(*WHITE, 255), anchor="lm")
    d.text((80, 137), title, font=_font(26), fill=(*GREY, 255), anchor="lm")
    if kind == "breaking":
        tab = plate((190, 44), (*accent, 255), 4)
        ImageDraw.Draw(tab).text((95, 22), "BREAKING", font=_font(28), fill=(*WHITE, 255), anchor="mm")
        text.alpha_composite(tab, (820, 43))
    return shadowed(name_plate), shadowed(title_plate), shadowed(bar, blur=4, opacity=0.5), text


def l3_news(k: Tick) -> Image.Image:
    """Always on (a key takes it in and out): a sheen sweeps the name plate once a loop."""
    t = k.t
    name, title, bar, text = l3_parts("news", "ALEX MORGAN", "Chief Political Correspondent")
    img = blank(L3_SIZE)
    for layer in (name, title, bar, text):
        img.alpha_composite(layer)
    arr = np.asarray(img).astype(np.float32)
    x = np.arange(L3_SIZE[0])[None, :] + 0.35 * np.arange(L3_SIZE[1])[:, None]
    band = 0.28 * np.exp(-(((x - (-200 + 1500 * t)) / 40) ** 2)) * (arr[..., 3] > 200)
    arr[..., :3] += (255 - arr[..., :3]) * band[..., None]
    return Image.fromarray(arr.astype(np.uint8))


def l3_guest(k: Tick) -> Image.Image:
    """Animates by itself: the bar grows, the plates wipe in, the text slides in, it holds, then
    slides out and leaves a clear second (with only the caption) before its 6 s loop starts again."""
    name, title, bar, text = l3_parts("guest", "DR. PRIYA RAMAN", "Climate Scientist · Guest")
    s = k.s
    img = blank(L3_SIZE)
    if s >= 5.0:
        return img
    out = ease((s - 4.4) / 0.6) if s > 4.4 else 0.0
    dx, fade = -260 * out, 1 - out
    grow = ease(s / 0.4)
    if grow > 0:
        h = max(1, int(L3_SIZE[1] * grow))
        squeezed = bar.resize((L3_SIZE[0], h)).crop((0, 0, L3_SIZE[0], h))
        put(img, faded(squeezed, fade), dx, (L3_SIZE[1] - h) / 2 * (1 - grow))
    put(img, faded(wiped(name, ease((s - 0.25) / 0.7)), fade), dx, 0)
    put(img, faded(wiped(title, ease((s - 0.45) / 0.7)), fade), dx, 0)
    enter = ease((s - 0.6) / 0.6)
    put(img, faded(text, enter * fade), dx - 40 * (1 - enter), 0)
    return img


def l3_breaking(k: Tick) -> Image.Image:
    """Always on, part of the graphics package: the red tab's glow pulses twice a loop."""
    name, title, bar, text = l3_parts("breaking", "STORM WARNING", "North coast: gusts up to 120 km/h tonight")
    img = blank(L3_SIZE)
    glow = blank(L3_SIZE)
    ImageDraw.Draw(glow).rounded_rectangle([812, 35, 1018, 95], 10, fill=(*ACCENT["breaking"], 255))
    pulse = 0.5 + 0.5 * math.sin(4 * math.pi * k.t)
    img.alpha_composite(faded(glow.filter(ImageFilter.GaussianBlur(10)), 0.35 + 0.5 * pulse))
    for layer in (name, title, bar, text):
        img.alpha_composite(layer)
    return img


# ---------- corner bugs ----------

@lru_cache(maxsize=None)
def logo_parts():
    disc = blank((256, 256))
    d = ImageDraw.Draw(disc)
    d.ellipse([40, 24, 216, 200], fill=(18, 40, 96, 235))
    d.text((128, 100), "AVP", font=_font(56), fill=(*WHITE, 255), anchor="mm")
    d.text((128, 146), "ONE", font=_font(24), fill=(255, 196, 64, 255), anchor="mm")
    ring = blank((256, 256))
    rd = ImageDraw.Draw(ring)
    rd.arc([30, 14, 226, 210], 0, 250, fill=(255, 196, 64, 255), width=7)
    rd.ellipse([213, 104, 229, 120], fill=(*WHITE, 255))
    glow = blank((256, 256))
    ImageDraw.Draw(glow).ellipse([36, 20, 220, 204], fill=(80, 160, 255, 255))
    return shadowed(disc, blur=6), ring, glow.filter(ImageFilter.GaussianBlur(14))


def bug_logo(k: Tick) -> Image.Image:
    """The channel logo: its ring turns once a loop and a soft glow breathes behind it."""
    t = k.t
    disc, ring, glow = logo_parts()
    img = blank((256, 256))
    img.alpha_composite(faded(glow, 0.25 + 0.35 * (0.5 - 0.5 * math.cos(2 * math.pi * t))))
    img.alpha_composite(disc)
    img.alpha_composite(ring.rotate(-360 * t, Image.Resampling.BICUBIC, center=(128, 112)))
    return img


@lru_cache(maxsize=None)
def clock_plate():
    layer = blank(CLOCK_SIZE)
    layer.alpha_composite(plate((300, 84), (*NAVY, 220), 8), (16, 14))
    layer.alpha_composite(plate((8, 84), (*ACCENT["news"], 255), 3), (16, 14))
    return shadowed(layer)


def bug_clock(k: Tick) -> Image.Image:
    """A clock that counts the loop's seconds and blinks its colon: a clip, so it repeats."""
    img = clock_plate().copy()
    colon = ":" if k.s % 1 < Fraction(1, 2) else " "
    ImageDraw.Draw(img).text((166, 56), f"12{colon}00{colon}{int(k.s):02d}", font=_font(46), fill=(*WHITE, 255), anchor="mm")
    return img


@lru_cache(maxsize=None)
def live_parts():
    pill = blank(LIVE_SIZE)
    pill.alpha_composite(plate((190, 62), (200, 16, 28, 240), 31), (24, 18))
    ImageDraw.Draw(pill).text((140, 49), "LIVE", font=_font(38), fill=(*WHITE, 255), anchor="mm")
    glow = blank(LIVE_SIZE)
    ImageDraw.Draw(glow).rounded_rectangle([14, 8, 224, 90], 40, fill=(255, 40, 40, 255))
    return shadowed(pill, blur=5), glow.filter(ImageFilter.GaussianBlur(10))


def bug_live(k: Tick) -> Image.Image:
    """'LIVE' with a blinking dot and a breathing red glow."""
    t = k.t
    pill, glow = live_parts()
    img = blank(LIVE_SIZE)
    img.alpha_composite(faded(glow, 0.2 + 0.4 * (0.5 - 0.5 * math.cos(2 * math.pi * t))))
    img.alpha_composite(pill)
    if (t * 2) % 1 < 0.6:
        ImageDraw.Draw(img).ellipse([48, 37, 72, 61], fill=(*WHITE, 255))
    return img


@lru_cache(maxsize=None)
def score_plate():
    layer = blank(SCORE_SIZE)
    layer.alpha_composite(plate((430, 58), (*NAVY, 225), 8), (24, 12))
    d = ImageDraw.Draw(layer)
    for x, team, colour in ((40, "HOME", (220, 40, 60)), (270, "AWAY", (40, 120, 230))):
        d.rectangle([x, 22, x + 6, 60], fill=(*colour, 255))
        d.text((x + 16, 41), team, font=_font(26), fill=(*WHITE, 255), anchor="lm")
    d.text((440, 41), "63'", font=_font(22), fill=(*GREY, 255), anchor="rm")
    return shadowed(layer)


def bug_score(k: Tick) -> Image.Image:
    """A score bug whose away score flips from 0 to 1 halfway through the loop."""
    t = k.t
    img = score_plate().copy()
    d = ImageDraw.Draw(img)
    d.text((190, 41), "2", font=_font(32), fill=(*WHITE, 255), anchor="mm")
    flip = min(1.0, max(0.0, (t - 0.5) / 0.08))
    away = "0" if flip < 0.5 else "1"
    squash = abs(1 - 2 * flip)                     # the digit narrows to nothing and opens again
    digit = blank((40, 44))
    ImageDraw.Draw(digit).text((20, 22), away, font=_font(32), fill=(255, 220, 80, 255) if flip >= 0.5 else (*WHITE, 255), anchor="mm")
    if squash > 0.05:
        img.alpha_composite(digit.resize((40, max(1, int(44 * squash)))), (378, 19 + int(22 * (1 - squash))))
    return img


@lru_cache(maxsize=None)
def weather_parts():
    layer = blank(WEATHER_SIZE)
    layer.alpha_composite(plate((280, 104), (*NAVY, 210), 10), (20, 12))
    sun = blank((100, 100))
    sd = ImageDraw.Draw(sun)
    for i in range(10):
        a = i * math.pi / 5
        sd.line([(50 + 30 * math.cos(a), 50 + 30 * math.sin(a)), (50 + 46 * math.cos(a), 50 + 46 * math.sin(a))],
                fill=(255, 200, 40, 255), width=5)
    disc = blank((100, 100))
    ImageDraw.Draw(disc).ellipse([28, 28, 72, 72], fill=(255, 214, 60, 255))
    return shadowed(layer), sun, disc


def bug_weather(k: Tick) -> Image.Image:
    """Weather: the sun's rays turn and the temperature fades between Celsius and Fahrenheit."""
    t = k.t
    layer, sun, disc = weather_parts()
    img = layer.copy()
    img.alpha_composite(sun.rotate(-36 * t, Image.Resampling.BICUBIC), (28, 14))
    img.alpha_composite(disc, (28, 14))
    mix = 0.5 - 0.5 * math.cos(2 * math.pi * t)
    for text, weight in (("18°C", 1 - mix), ("64°F", mix)):
        words = blank(WEATHER_SIZE)
        ImageDraw.Draw(words).text((220, 54), text, font=_font(44), fill=(*WHITE, 255), anchor="mm")
        img.alpha_composite(faded(words, weight))
    ImageDraw.Draw(img).text((220, 94), "LONDON", font=_font(18), fill=(*GREY, 255), anchor="mm")
    return img


# ---------- ticker, stinger, stills, format card ----------

TICKER_TEXT = ("MARKETS  FTSE 100 +0.8%   ·   DAX -0.2%   ·   WEATHER  Storm warning on the north coast   ·   "
               "SPORT  Home 2 - 1 Away (63')   ·   TRAVEL  Delays on the A1 northbound   ·   ")


def ticker_step(rate, scale: float = 1.0) -> int:
    """Pixels the ticker's text moves each picture at clip *rate*: a whole number, so every picture
    moves alike (a fraction rounds to steps of n and n + 1 pixels, a stutter), and small, so the
    crawl holds together between pictures: 4 up to 30 fps (100 px/s at 25) and 2 above (100 px/s at
    50, 120 at 60), the HTML ticker's rule (demos/mixer/dsk/ticker.html). The short mode (*scale*)
    moves 1 / *scale* times as far, so its loop is that much shorter."""
    return round((4 if rate <= 30 else 2) / scale)


@lru_cache(maxsize=None)
def ticker_parts():
    base = blank(TICKER_SIZE)
    base.alpha_composite(Image.new("RGBA", (TICKER_SIZE[0], 50), (*INK, 200)), (0, 14))
    label = plate((180, 50), (*ACCENT["breaking"], 255), 0)
    ImageDraw.Draw(label).text((90, 25), "NEWS", font=_font(28), fill=(*WHITE, 255), anchor="mm")
    # One copy of the text, padded so that it is a whole number of steps long at every rate and in
    # the short mode too (the largest step divides by every other): the loop's last picture then
    # meets its first.
    unit = ticker_step(1, SHORT)
    w = -(-(text_size(TICKER_TEXT, 28)[0] + 4) // unit) * unit
    strip = blank((w, 50))
    ImageDraw.Draw(strip).text((0, 25), TICKER_TEXT, font=_font(28), fill=(*WHITE, 255), anchor="lm")
    return shadowed(base, blur=5, offset=(0, 3)), label, strip


def ticker_frames(rate, scale: float = 1.0) -> int:
    """Pictures of the ticker's loop at clip *rate*: one copy of its text at ticker_step pixels each."""
    return ticker_parts()[2].width // ticker_step(rate, scale)


def ticker(k: Tick) -> Image.Image:
    """The text scrolls one (padded) copy of itself per loop by the same whole number of pixels on
    every picture, the last to the first included: no uneven step, and a seamless loop."""
    base, label, strip = ticker_parts()
    img = base.copy()
    x = 190 - k.n * (strip.width // k.frames)   # ticker_frames: a whole number of steps
    while x < TICKER_SIZE[0]:
        put(img, strip, x, 14)
        x += strip.width
    put(img, label, 0, 14)
    return img


# Band width and the lag of each band behind the one before, along the diagonal (frame: 0..1).
STINGER_BAND, STINGER_STEP = 1.6, 0.12
# Loop phase the first band enters at, and the last one has left by 1 minus it: clear first and
# last frames, a short loop's too (its last frame is at 11/12).
STINGER_CLEAR = 0.09


def stinger(k: Tick) -> Image.Image:
    """Diagonal bands sweep in, cover the whole frame from about 40 to 60 % of the clip and clear: a
    transition with alpha. A media wipe cuts at the midpoint, under the cover (the show's wipes)."""
    t = k.t
    w, h = STINGER_SIZE
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    pos = (x / w + 0.5 * y / h) / 1.5                 # 0 at the top left, 1 at the bottom right
    img = np.zeros((h, w, 4), np.float32)
    colours = ((226, 28, 40), (255, 166, 0), (12, 24, 54))
    # The first band's front reaches 0 at STINGER_CLEAR; the last band's back reaches 1 at 1 - STINGER_CLEAR.
    speed = (1 + 2 * STINGER_STEP + STINGER_BAND) / (1 - 2 * STINGER_CLEAR)
    for i, colour in enumerate(colours):
        lead = speed * (t - STINGER_CLEAR) - STINGER_STEP * i
        cover = np.clip((lead - pos) * 18, 0, 1) * np.clip((pos - (lead - STINGER_BAND)) * 18, 0, 1)
        a = cover[..., None]
        img[..., :3] = img[..., :3] * (1 - a) + np.array(colour, np.float32) * a
        img[..., 3] = img[..., 3] * (1 - cover) + cover * 255
    return Image.fromarray(img.astype(np.uint8))


@lru_cache(maxsize=None)
def sponsor(_k: Tick | None = None) -> Image.Image:
    layer = blank((384, 128))
    layer.alpha_composite(plate((340, 70), (250, 250, 250, 230), 12), (20, 10))
    d = ImageDraw.Draw(layer)
    d.text((40, 45), "Presented by", font=_font(18), fill=(70, 70, 90, 255), anchor="lm")
    d.text((180, 45), "NORTHWIND", font=_font(28), fill=(12, 70, 160, 255), anchor="lm")
    return shadowed(layer)


@lru_cache(maxsize=None)
def station(_k: Tick | None = None) -> Image.Image:
    layer = blank((256, 96))
    layer.alpha_composite(plate((210, 46), (255, 255, 255, 150), 23), (20, 8))
    ImageDraw.Draw(layer).text((125, 31), "AVP ONE HD", font=_font(24), fill=(10, 20, 50, 255), anchor="mm")
    return shadowed(layer, blur=4)


def format_card(label: str) -> Callable[[Tick], Image.Image]:
    """A card that names its format in large type over a soft disc and a sweeping translucent band:
    the gallery shows every alpha format side by side, each card its own file."""
    @lru_cache(maxsize=1)
    def static():
        layer = blank(CARD.size)
        layer.alpha_composite(plate((344, 140), (*NAVY, 170), 14), (20, 14))   # 67 %: the video shows through
        d = ImageDraw.Draw(layer)
        size = 34
        while size > 16 and text_size(label, size)[0] > 310:
            size -= 1
        d.text((192, 84), label, font=_font(size), fill=(*WHITE, 255), anchor="mm")
        disc = blank(CARD.size)
        ImageDraw.Draw(disc).ellipse([40, 44, 110, 114], fill=(255, 166, 0, 255))
        return shadowed(layer), disc.filter(ImageFilter.GaussianBlur(12))

    def draw(k: Tick) -> Image.Image:
        layer, disc = static()
        img = blank(CARD.size)
        put(img, disc, 230 * (0.5 - 0.5 * math.cos(2 * math.pi * k.t)), 0)
        img.alpha_composite(layer)
        return img
    return draw


DRAW = {"l3_news": l3_news, "l3_guest": l3_guest, "l3_breaking": l3_breaking, "bug_logo": bug_logo,
        "bug_clock": bug_clock, "bug_live": bug_live, "bug_score": bug_score, "bug_weather": bug_weather,
        "ticker": ticker, "stinger": stinger, "sponsor": sponsor, "station": station}
GRAPHICS = {name: Graphic(spec, DRAW[name], ticker_frames if name == "ticker" else None) for name, spec in SPECS.items()}


def card(label: str) -> Graphic:
    return Graphic(CARD, format_card(label))
