"""Mixer configuration file: sources, wipes and scenes as data.

See demos/mixer/docs/config.md. The loader validates the
document and turns scene items into compositor layers. Every source is one
input chain however many scenes reference it; a source used more than once in
the same scene gets alias names (``id#2``, ``id#3``...) that share its frames.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import json
import logging
import math
import re
import shutil
import subprocess
import copy
from dataclasses import asdict, dataclass, field, fields, replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple

from pyplumber.composition.motion import DEFAULT_FADE_CURVE, FADE_CURVES as FADE_CURVES, MOVE_UNMATCHED, validate_curve
from pyplumber.composition.nodes import MAX_INPUTS as MAX_SOURCES

if TYPE_CHECKING:
    from .flatten import Flattened   # flatten imports this module

from .color import (Color, declared_color, default_codec, rendition_color, SEMIPLANAR_FORMATS, OPERATORS, TEN_BIT_FORMATS,
                    TRANSFER_TAGS, YUV_FORMATS)

FITS = ("stretch", "contain", "cover")
# A compositor layer's resampling filter: the names parseFilterFromJson accepts
# (src/mixer/primitives/compositor_layers.hpp). The compositor draws a layer that names none bilinear.
SCALE_FILTERS = ("auto", "bilinear", "bicubic", "multisample", "area")


def layer_filter(name: str) -> Dict[str, Any]:
    """The compositor layer keys for filter *name*: none for "" (bilinear), else the filter with 4
    multisample samples (multisample, or auto between 2:1 and 4:1). Any layer that resamples beyond
    bilinear moves its whole bus to the compositor's slower filter entry. Four samples on a 2x2 grid
    cover a 4:1 footprint as area does and stay on the lean entry: grid_16 on an RTX 5080 took
    0.057 ms per 1080p canvas with 4, 0.135 ms with 8 (the full entry), 0.021 ms bilinear."""
    return {"filter": name, "samples": 4} if name else {}


TRANSITIONS = ("cut", "fade", "wipe", "move")
# How deep scenes may sit inside scenes (an item naming a scene, scene_refs.py): a scene with no
# such item has depth 0. Each level multiplies the layers a deep chain can add to one compositor.
DEFAULT_SCENE_MAX_DEPTH = 4
SCENE_MAX_DEPTH_LIMIT = 8
# Compositor/transition working formats: the semiplanar family only. NV12 is the
# 8-bit default; P010/P210 are 10-bit 4:2:0/4:2:2. Planar layouts are excluded on
# purpose: the compositor cannot promote 8-bit sources or draw the RGBA wipe
# onto them, so they only fail later.
WORKING_FORMATS = SEMIPLANAR_FORMATS
# How nv12/p010 sources reach the GPU: FFmpeg hwupload after pacing (the library default),
# patched hwupload_cuda's pinned staging on a private stream (opt-in; the setup recipe selects it),
# or one raw_video_file_cuda node that reads each picture into page-locked memory and uploads it
# from there (opt-in; no staging copy, one thread per source).
RAW_UPLOADS = ("hwupload", "pinned", "direct", "resident")
# What reads an MXL flow: one raw_video_file_cuda node that copies each grain once into page-locked
# memory and unpacks it on the GPU, or FFmpeg's mxl demuxer in front of dec_video and the patched
# hwupload_cuda (two copies of each grain on the CPU; kept to fall back on and to compare with).
MXL_READERS = ("native", "demuxer")
INPUT_ROUTINGS = ("input", "demux")   # which node sends a file's video stream to its decoder
SOURCE_FAN_OUTS = ("thread", "event_loop")   # what hands a source's frames to the compositors
DEFAULT_FPS = 30          # canvas.fps when the document does not say
MAX_FPS = 240
# Frame rates are whole numbers or the NTSC rates N*1000/1001, written exactly ("30000/1001",
# "60000/1001"), never as decimals: 29.97 is not 30000/1001, and the native nodes, encoders and
# sources all count in the exact rational.
NTSC_DEN = 1001
# The canvas rates setup pages offer, as a show document writes them (rate_json).
CANVAS_RATES = (25, "30000/1001", 30, 50, "60000/1001", 60)


def parse_rate(value, where="fps"):
    """A frame rate as an int (25, 30, 50, 60) or, for NTSC rates, a Fraction (30000/1001,
    60000/1001). Accepts an int, a whole-number string or an exact "N/1001" string."""
    if isinstance(value, Fraction):
        rate = value
    elif isinstance(value, int) and not isinstance(value, bool):
        rate = Fraction(value)
    elif isinstance(value, str) and re.fullmatch(r"\s*\d+\s*(/\s*[1-9]\d*\s*)?", value):
        rate = Fraction(value.replace(" ", ""))
    else:
        raise ConfigError(f"{where} must be a whole number of frames per second or an exact NTSC rate "
                          "such as \"30000/1001\" or \"60000/1001\"")
    if rate.denominator not in (1, NTSC_DEN) or not 0 < rate <= MAX_FPS:
        raise ConfigError(f"{where} must be a whole rate from 1 to {MAX_FPS} or N/1001 such as \"30000/1001\"")
    return rate.numerator if rate.denominator == 1 else rate


def rate_text(rate):
    """The native nodes' rational: "30/1", "30000/1001"."""
    rate = Fraction(rate)
    return f"{rate.numerator}/{rate.denominator}"


def rate_pair(rate):
    """(numerator, denominator): (30, 1), (30000, 1001)."""
    rate = Fraction(rate)
    return rate.numerator, rate.denominator


def rate_json(rate):
    """A rate as a configuration document writes it: 30, or "30000/1001"."""
    rate = Fraction(rate)
    return rate.numerator if rate.denominator == 1 else f"{rate.numerator}/{rate.denominator}"


def rate_number(rate):
    """A rate for pages and labels: 30, or 29.97 and 59.94."""
    rate = Fraction(rate)
    return rate.numerator if rate.denominator == 1 else round(float(rate), 3)


def rate_weight(rate):
    """The whole rate whose capacity weights a rate uses: 29.97 counts as 30, 59.94 as 60."""
    return round(Fraction(rate))


def paint_rate(rate):
    """A browser window's whole paint rate for a rate: 30 for 29.97, 60 for 59.94. The compositor
    takes the newest page frame at each tick, so the page never lags the canvas."""
    return math.ceil(Fraction(rate))
DEFAULT_MAX_COMPOSITOR_LAYERS = 640
DEFAULT_FADE_SECONDS = 0.5
DEFAULT_TRANSITION = "cut"
FEEDS = ("dirty", "clean")
# Downstream keys: no fixed number. What limits them is their cost (key_budget.py) and the keyer's
# layers: the program, one per key slot and the fade to black within its 256 (max_layers).
MAX_DSK_SLOTS = 254
DEFAULT_DSK_SLOTS = 16    # dsk.max_keys unless the show has more keys
MAX_KEY_FADE_SECONDS = 10.0   # mixer_keyer rejects fade_inputs duration_ms above 10000
MAX_DPB_SIZE = 16             # H.264/HEVC allow at most 16 reference frames
# A CUarray decoder's pool (decode_storage "cuarray"): NVDEC registers at most 32 surfaces, and
# FFmpeg's nvdec hwaccel asks for the stream's own surfaces (nvdec_codec_surfaces) plus five working
# ones (two in ff_nvdec_frame_params, three base work surfaces in ff_decode_get_hw_frames_ctx) plus
# extra_hw_frames. A pool above 32 fails at decoder open (deps/ffmpeg/9/0012); the decoder logs
# the pool without the three base surfaces ("decoder pool N surfaces": avcodec_get_hw_frames_parameters).
NVDEC_MAX_SURFACES = 32
NVDEC_WORKING_SURFACES = 5
MAX_EXTRA_HW_FRAMES = NVDEC_MAX_SURFACES - NVDEC_WORKING_SURFACES   # 27: more never opens, whatever the stream
# The deinterlacer of a `deinterlace` source: one frame per input frame, field order from the frame,
# frames the decoder did not flag interlaced pass unchanged. It reads linear CUDA frames only.
DEINTERLACE_FILTER = "bwdif_cuda=mode=send_frame:parity=auto:deint=interlaced"
# libavcodec/h264_ps.c level_max_dpb_mbs: MaxDpbMbs per level_idc, which bounds the reorder depth
# an H.264 SPS without VUI bitstream_restriction gets (H264_MAX_DPB_FRAMES - 1 = 15 at most).
H264_LEVEL_MAX_DPB_MBS = {10: 396, 11: 900, 12: 2376, 13: 2376, 20: 2376, 21: 4752, 22: 8100, 30: 8100,
                          31: 18000, 32: 20480, 40: 32768, 41: 32768, 42: 34816, 50: 110400, 51: 184320,
                          52: 184320}


def h264_level_reorder(level_idc: int, width: int, height: int) -> int:
    """The reorder depth libavcodec derives for an H.264 SPS without bitstream_restriction (and with
    references): MaxDpbMbs of the level over the picture's macroblocks, at most 15; 15 for a level it
    does not know. 4 at 1080p for levels 4.0-4.2, 13 at 5.0, 15 at 5.1 and 5.2."""
    macroblocks = -(-width // 16) * -(-height // 16)
    return min(H264_LEVEL_MAX_DPB_MBS.get(level_idc, 15 * macroblocks) // macroblocks, 15)


def nvdec_codec_surfaces(codec: str, *, refs: int = 0, reorder: int = 0, max_dec_pic_buffering: int = 0) -> int:
    """The surfaces a stream's own parameters claim in FFmpeg's nvdec hwaccel, before the working
    surfaces and extra_hw_frames: H.264 max_num_ref_frames + num_reorder_frames (from the VUI, or
    h264_level_reorder without one), HEVC sps_max_dec_pic_buffering + 1 (the SPS codes it minus one;
    *max_dec_pic_buffering* is the value, minus1 + 1), AV1 16, VP9 8, MPEG-1/2 2."""
    if codec == "h264":
        return refs + reorder
    if codec == "hevc":
        return max_dec_pic_buffering + 1
    return {"av1": 16, "vp9": 8, "mpeg1video": 2, "mpeg2video": 2}[codec]


def nvdec_pool_surfaces(codec_surfaces: int, extra_hw_frames: int) -> int:
    """The CUarray pool FFmpeg allocates for a stream claiming *codec_surfaces*: it fails to open
    above NVDEC_MAX_SURFACES."""
    return codec_surfaces + NVDEC_WORKING_SURFACES + extra_hw_frames


def fade_curve(value: Any, where: str) -> str:
    """A fade curve preset name; *where* names the field or command in the error."""
    try:
        return validate_curve(value, where)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def fade_color(value: Any, where: str) -> Optional[str]:
    """A dip colour "#RRGGBB" (lower-cased), or None for a plain mix; *where* names the field or command."""
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ConfigError(f"{where} must be a #RRGGBB colour or null")
    return value.lower()


DEFAULT_DSK_FADE_SECONDS = 0.4   # keys fade in and out unless a command or the show says 0 (cut)


def key_fade_seconds(value: Any, where: str) -> float:
    """A downstream key fade length; 0 is a cut."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= MAX_KEY_FADE_SECONDS:
        raise ConfigError(f"{where} must be a number of seconds from 0 to {MAX_KEY_FADE_SECONDS:g}")
    return float(value)


def default_latency_ms(fps):
    """Playout deadline: 2 output frames up to 30 fps (80 ms at 25, 67 at 29.97/30), 3 at 50/60
    (60/50 ms). Two 60 fps frames left 17 ms of slack for a late source or pass and missed
    deadlines under load; two frames at 25/30 fps held the measured shows cleanly."""
    return (2 if fps < 40 else 3) * 1000 / float(fps)


def earlier_browser_ring_size(value):
    """`browser_ring_size`, the frame queue's earlier name, allowed up to 64: such a value is the queue's maximum."""
    return min(value, BROWSER_FRAME_QUEUE_MAX) if type(value) is int else value


# The capture pool has eleven buffers; leave two free for capture and delivery.
BROWSER_FRAME_QUEUE_DEFAULT = 9
BROWSER_FRAME_QUEUE_MAX = 9


def default_browser_frame_queue(fps):
    """Frames one browser window may have out at once, at any rate: all nine of the stock capture
    pool. The mixer keeps all but one of them out (dmabuf_inputs.hold_frames), so the browser
    recycles a fixed set of buffers."""
    return BROWSER_FRAME_QUEUE_DEFAULT


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int


# What a raw source's frames are stored as on the GPU; a decoded file's storage is known only per frame.
# NDI's packed 4:2:2 is converted to NV12 on the CPU and uploaded.
RAW_STORAGE = {"v210": "p210le", "mxl": "p210le", "nv12": "nv12", "p010": "p010le", "ndi": "nv12"}
TRANSFORM_FORMATS = SEMIPLANAR_FORMATS   # the canvases cuda_transform draws a video source on


class SourceTransform(NamedTuple):
    """Geometry applied to a source once, before color and fan-out: its frame, or a crop of it,
    scaled onto a canvas of this size. A frame that already has the size and storage is passed on."""
    width: int
    height: int
    sw_format: str
    fit: str = "contain"
    crop: Optional[Tuple[int, int, int, int]] = None


# Kinds whose frames carry alpha by construction: browser pages, and flattened scenes ("scene", a
# combo of alpha layers). Other kinds have alpha only when declared (Source.alpha).
ALPHA_KINDS = ("browser", "scene")

ALPHA_MODES = ("auto", "straight", "premultiplied")
ALPHA_LAYOUTS = ("native", "key_fill")
ALPHA_KEY_RANGES = ("auto", "full", "limited")
ALPHA_PAIRINGS = ("auto", "pts", "latest")
ALPHA_LAYERS = ("auto", "bgra", "yuva")   # canvas.alpha_layer: what alpha inputs are stored as on the GPU
MAX_ALPHA_DECODE_THREADS = 16
ALPHA_DECODE_THREADS = 4           # decode_threads 0: this many, fewer on a host whose CPUs the alpha sources share


def resolve_alpha_layer(name: str, working_format: str) -> str:
    """canvas.alpha_layer as the show uses it. "auto": "yuva" on a 10-bit canvas (p010le, p210le),
    "bgra" on an 8-bit one. 8-bit premultiplied bgra keyed on a 10-bit canvas lands up to 2 codes
    from the source (8-bit graphics) or 3.5 (ProRes 4444), the alpha layer within one
    (tests/cuda/test_alpha_key_accuracy.cu); on 8-bit canvases both are within one code and bgra
    keeps the approved look and its chroma at the source's resolution."""
    if name != "auto":
        return name
    return "yuva" if working_format in TEN_BIT_FORMATS else "bgra"


# One picture, by its file name: decoded and sent to the GPU once, then held (alpha.still "auto").
STILL_SUFFIXES = (".png", ".tga", ".tif", ".tiff", ".webp", ".bmp", ".jpg", ".jpeg", ".avif", ".exr", ".dpx")


@dataclass(frozen=True)
class AlphaSpec:
    """A source's "alpha" object: how its alpha reaches the mixer. ``"alpha": true`` is every default."""
    # How the frames' colour relates to their alpha. auto: as each frame's own tag says, straight
    # without one (what decoders and NDI deliver).
    mode: str = "auto"
    # native: the decoder's or sender's own alpha. key_fill: this source is the fill and `key` the
    # key, a second input of the same kind.
    layout: str = "native"
    key: Any = None
    key_range: str = "auto"         # key_fill: how the key's luma maps to alpha
    pairing: str = "auto"           # key_fill: fill and key frames matched by pts (files) or latest (live feeds)
    decoder: str = "auto"           # an FFmpeg decoder by name, for a codec whose default one drops alpha
    decode_threads: int = 0         # libavcodec threads of a CPU decoder; 0 = alpha_decode_threads()
    still: bool = False             # one picture: decoded and uploaded once, then the same GPU frame is repeated
    # The Y'CbCr matrix and range the source declares (FFmpeg's names), for the GPU conversion of a
    # file that carries no tags of its own. The Source's own colour stays SDR graphics.
    colorspace: str = ""
    color_range: str = ""


_ALPHA_KEYS = ("mode", "layout", "key", "key_range", "pairing", "decoder", "decode_threads", "still")
# Y'CbCr matrices and ranges an alpha source may declare, as FFmpeg names them.
_ALPHA_MATRICES = ("bt709", "smpte170m", "bt470bg", "smpte240m", "bt2020nc")
_ALPHA_RANGES = {"tv": "tv", "limited": "tv", "mpeg": "tv", "pc": "pc", "full": "pc", "jpeg": "pc"}


def is_sequence_path(path: str) -> bool:
    """Whether *path* names numbered pictures by a printf pattern (FFmpeg's image2: ``logo_%04d.png``)."""
    return bool(re.search(r"%0?\d*d", path))


def _parse_alpha(s: Dict[str, Any], kind: str) -> Optional[AlphaSpec]:
    """A source's ``alpha`` (true, or an object of AlphaSpec's fields) and the matrix and range it
    declares; None without alpha. Raises ValueError, as the colour checks beside it do."""
    alpha = s.get("alpha", False)
    if alpha is False:
        return None
    if alpha is not True and not isinstance(alpha, dict) or kind not in ("video", "ndi", "mxl"):
        raise ValueError("alpha must be true or an object, and only applies to kinds video, ndi and mxl "
                         "(a browser page has alpha as it is)")
    a = {} if alpha is True else alpha
    unknown = sorted(set(a) - set(_ALPHA_KEYS))
    if unknown:
        raise ValueError(f"alpha: unknown keys {', '.join(unknown)}")
    for key, allowed in (("mode", ALPHA_MODES), ("layout", ALPHA_LAYOUTS), ("key_range", ALPHA_KEY_RANGES),
                         ("pairing", ALPHA_PAIRINGS)):
        if a.get(key, allowed[0]) not in allowed:
            raise ValueError(f"alpha.{key} must be one of {', '.join(allowed)}")
    layout = a.get("layout", "native")
    if ("key" in a) != (layout == "key_fill"):
        raise ValueError("alpha.key (the key input, of the fill's kind) goes with alpha.layout key_fill, and only with it")
    if kind == "mxl":
        raise ValueError("an mxl flow carries no alpha, and a key and fill pair of mxl flows is not supported")
    path = str(s.get("path", ""))
    if layout == "key_fill":
        # Two files a GPU decodes; a pair of live feeds (NDI, MXL) has no graph yet.
        if kind != "video":
            raise ValueError(f"alpha.layout key_fill takes two video files; a key and fill pair of {kind} feeds is not supported")
        if not isinstance(a["key"], str) or not a["key"]:
            raise ValueError("alpha.key must be the path of the key's file")
        if is_sequence_path(path) or is_sequence_path(a["key"]) or s.get("decode_storage", "cuda") != "cuda":
            raise ValueError("a key and fill pair is two video files decoded with decode_storage cuda (no image sequences)")
        if any(a.get(key, default) != default for key, default in (("decoder", "auto"), ("decode_threads", 0), ("still", "auto"))):
            raise ValueError("alpha.decoder, alpha.decode_threads and alpha.still do not apply to a key and fill pair: a GPU decodes both")
    decoder, threads, still = a.get("decoder", "auto"), a.get("decode_threads", 0), a.get("still", "auto")
    if not isinstance(decoder, str) or not re.fullmatch(r"[a-z0-9_-]+", decoder) or decoder != "auto" and kind != "video":
        raise ValueError("alpha.decoder must be auto or an FFmpeg decoder name, on a video source")
    if type(threads) is not int or not 0 <= threads <= MAX_ALPHA_DECODE_THREADS or threads and kind != "video":
        raise ValueError(f"alpha.decode_threads must be 0 (automatic) to {MAX_ALPHA_DECODE_THREADS}, on a video source")
    if still not in ("auto", True, False) or still is True and kind != "video":
        raise ValueError("alpha.still must be auto, true or false, and true only on a video source")
    sequence = kind == "video" and is_sequence_path(path)
    if still is True and sequence:
        raise ValueError(f"alpha.still does not go with an image sequence ({path}): name one picture")
    if still == "auto":
        still = kind == "video" and not sequence and path.lower().endswith(STILL_SUFFIXES)
    # An alpha source is SDR graphics; what it may declare is how its Y'CbCr is to be read.
    if s.get("color", "sdr") != "sdr" or s.get("color_trc", "bt709") != "bt709" or s.get("color_primaries", "bt709") != "bt709":
        raise ValueError("alpha input supports SDR only")
    matrix, color_range = s.get("colorspace", ""), s.get("color_range", "")
    if matrix and matrix not in _ALPHA_MATRICES or color_range and color_range not in _ALPHA_RANGES:
        raise ValueError(f"an alpha source's colorspace is one of {', '.join(_ALPHA_MATRICES)} and its color_range "
                         f"one of {', '.join(_ALPHA_RANGES)}")
    return AlphaSpec(mode=a.get("mode", "auto"), layout=layout, key=a.get("key"), key_range=a.get("key_range", "auto"),
                     pairing=a.get("pairing", "auto"), decoder=decoder, decode_threads=threads, still=bool(still),
                     colorspace=matrix, color_range=_ALPHA_RANGES.get(color_range, ""))


def alpha_decode_threads(source: "Source", sources, cpus: int) -> int:
    """libavcodec threads for a CPU-decoded alpha *source* of a show with *sources* on *cpus* CPUs:
    as declared, else ALPHA_DECODE_THREADS, fewer when the show's CPU decoders would together want
    more than the host has."""
    if source.alpha_params.decode_threads:
        return source.alpha_params.decode_threads
    decoders = sum(s.cpu_decoded and not s.alpha_params.still for s in sources) or 1
    return max(1, min(ALPHA_DECODE_THREADS, cpus // decoders))


@dataclass(frozen=True)
class Source:
    id: str
    kind: str                      # "browser" | "video" | "v210" | "mxl" | "nv12" | "p010" | "ndi"
    location: str                  # browser URL, media path (v210/nv12/p010 are raw files), MXL reader URL or NDI source name
    width: int = 0
    height: int = 0
    fps: Any = 0                   # browser source rate (parse_rate); 0 = canvas fps
    loop: bool = True
    hold_last_frame: bool = True   # browser: repeat the last frame while a failed page reloads
    # Empty fields require complete decoded frame metadata. Raw inputs must
    # declare a contract because their bytes carry no color metadata.
    color_trc: str = ""
    color_primaries: str = ""
    colorspace: str = ""
    color_range: str = ""
    filter_graph: str = ""         # optional CUDA source filter, before scene/alias fan-out
    filter_output_format: str = ""
    transform: Optional[SourceTransform] = None   # before the source filter
    decode_storage: str = "cuda"
    # What the decoder is known to yield (NVDEC: nv12 or p010le). Declared, and equal to the canvas
    # storage with the source's colour matching the canvas, the source needs no colour filter.
    decoded_format: str = ""
    extra_hw_frames: int = 3       # CUarray application headroom, beyond codec/working surfaces
    # Field-coded or MBAFF video: decoded on linear CUDA (the CUDA deinterlacers read no CUarray) and
    # deinterlaced by DEINTERLACE_FILTER as its source filter, which keeps the decoder's storage.
    deinterlace: bool = False
    # canvas.decoder_park_limit, on a CUarray source: a closed decoder is parked (its pool kept) for
    # the next source of that format, instead of destroyed under the driver lock in the middle of
    # the show; the oldest beyond this many more than the show's peak go.
    park_limit: int = 0
    # "on_change": the source sends a picture only when it has a new one, so a held picture is no repeat
    # of Program (mixer_delivery counts it as a static hold). Browser: optional. NDI: the default, as NDI
    # is variable-rate (a graphics or screen sender sends nothing while its picture stands still).
    capture_cadence: str = "continuous"
    has_audio: bool = False        # demux/decode an audio for video, NDI or browser inputs
    extra_ips: str = ""            # ndi: addresses (comma-separated) to find the source at besides mDNS
    # Video with an alpha channel (QuickTime Animation, ProRes 4444, PNG, VP8/VP9 WebM through
    # libvpx: inputs.ALPHA_CODEC_MAP...): decoded on the CPU to straight RGBA and uploaded, the way
    # wipe clips are, then composited as packed RGB like a browser page, so a scene item with blend
    # draws it over what is beneath. SDR only.
    # NDI from a sender with alpha (graphics): its BGRA frames go to the GPU as they are and are
    # composited the same way, also as a downstream key.
    alpha: bool = False
    alpha_spec: Optional[AlphaSpec] = None   # set exactly when alpha
    # Layer zoom (avplumber layer_zoom.hpp): where the source's picture is 1:1 on its frames, the
    # metadata key of its per-frame framings and which framing layers (by input) map it.
    picture: Optional[Dict[str, Any]] = None

    @property
    def decoder_params(self):
        if self.decode_storage != "cuarray":
            return {}
        return {"pixel_format": "cuarray", "auto_restart": "off", "options": {
            "threads": 1, "hwaccel_flags": "unsafe_output+extra_hw_frames_only+private_stream",
            "extra_hw_frames": self.extra_hw_frames},
            **({"park": True, "park_limit": self.park_limit} if self.park_limit else {})}

    @property
    def color(self):
        tags = {k: getattr(self, k) for k in ("color_trc", "color_primaries", "colorspace", "color_range")}
        return Color.parse(tags) if any(tags.values()) else None

    @property
    def alpha_params(self) -> AlphaSpec:
        """alpha_spec, for a source with alpha (alpha_spec is set exactly when alpha): its type without None."""
        if self.alpha_spec is None:
            raise AttributeError(f"source {self.id!r} has no alpha")
        return self.alpha_spec

    @property
    def has_alpha(self) -> bool:
        """Whether the source can be drawn with its alpha: a key, a blended item, a combo member.
        The one predicate for that; nothing else infers alpha from the kind."""
        return self.kind in ALPHA_KINDS or self.alpha

    @property
    def alpha_label(self) -> str:
        """What kind of alpha input this is, for badges and pickers; "" without alpha."""
        if not self.has_alpha:
            return ""
        if self.kind in ("browser", "scene", "ndi"):
            return {"browser": "web"}.get(self.kind, self.kind)
        spec = self.alpha_spec or AlphaSpec()
        return "k+f" if spec.layout == "key_fill" else "still" if spec.still else "seq" if is_sequence_path(self.location) else "clip"

    @property
    def alpha_layout(self) -> str:
        """settings.alpha_sources "layout": flattened, key_fill, still, seq or native; "" without alpha."""
        if not self.has_alpha:
            return ""
        label = self.alpha_label
        return {"scene": "flattened", "k+f": "key_fill", "still": "still", "seq": "seq"}.get(label, "native")

    @property
    def cpu_decoded(self) -> bool:
        """A video file whose alpha no GPU decoder keeps: libavcodec decodes it on the CPU."""
        return self.kind == "video" and self.alpha and self.alpha_params.layout == "native"


@dataclass(frozen=True)
class Rendition:
    """One encoded output. The compositor renders once, at the canvas rate;
    each rendition re-times and rescales that program for its own target."""
    id: str
    target: str = "janus"            # "janus", "mxl" or a file path
    width: int = 0                   # 0 keeps the canvas size
    height: int = 0
    fps: Any = 0                     # parse_rate; 0 keeps the canvas rate
    bitrate_kbps: int = 3000
    codec: str = ""                  # "" auto-selects: HEVC for a 10-bit program, else H.264
    profile: str = ""                # "" lets the encoder pick main/main10/baseline
    preset: str = "p7"               # NVENC quality preset
    port: int = 0                    # janus target: 0 keeps the configured port
    # 0: no dedicated audio leg. On a top-level rendition, a Janus Opus RTP pair here duplicates
    # the "program" audio_mixer bus (same content as the audio_rendition). On an AUX bus's
    # rendition, it registers that bus's own id as a second, independently-mixed audio_mixer bus.
    audio_port: int = 0
    # An explicit operator requests SDR. Otherwise codec/color select the target
    # and automatic HDR-to-SDR conversion uses clip to preserve SDR reference white.
    tonemap: str = ""
    tonemap_peak: float = 10.0       # source peak in REFERENCE_WHITE units (HLG 1000 nits)
    tonemap_desat: float = 0.0       # 0 keeps saturation; FFmpeg's 0.5 default washes colors out
    tonemap_param: float = 0.0       # operator knee in reference-white units; 1.0 = SDR range untouched
    # HDR10 static metadata for PQ outputs (HLG needs none). 0 derives MaxCLL from
    # tonemap_peak and MaxFALL as 40% of it, the usual 1000/400 pair.
    max_cll: int = 0
    max_fall: int = 0

    color: str = ""                # empty: inherit canvas, except H.264/tonemap imply SDR
    feed: str = "dirty"            # "clean" omits the downstream keys; without keys both are the program
    dpb_size: int = 0              # NVENC reference frames kept (dpb_size); 0 lets NVENC choose
    url: str = ""                  # mxl target: the MXL domain directory
    flow: str = ""                 # mxl target: the id of the video flow it publishes

    @property
    def aspect(self) -> str:
        from math import gcd
        if not (self.width and self.height):
            return ""
        divisor = gcd(self.width, self.height)
        return f"{self.width // divisor}:{self.height // divisor}"


@dataclass(frozen=True)
class Wipe:
    id: str
    path: str
    duration_seconds: float = 0.0  # 0 = probed by the mixer
    name: str = ""                 # label for the control surfaces

    @property
    def label(self) -> str:
        return self.name or self.id


# The layer model (items of scenes, keys and combos) lives in layer_model.py; these names stay
# importable from here.
from .layer_model import Item, cover_crop, item_layer, parse_item   # noqa: E402,F401


@dataclass(frozen=True)
class Scene:
    id: str
    items: Tuple[Item, ...]
    # Rendered once per tick into an alpha layer of its own size and used under its id wherever a
    # source is expected (flatten.py). Also set by a downstream key that names the scene.
    flatten: bool = False
    size: Optional[Tuple[int, int]] = None   # of that layer; None: the items' bounds
    pin: str = ""                            # flatten.PINS, for the on-demand rendering to come
    label: str = ""
    description: str = ""                    # what its items are, for an operator: shown, never parsed


@dataclass(frozen=True)
class DskKey:
    """One downstream key: a layer of a source with alpha (a browser page, an alpha clip or NDI
    source, a flattened scene) drawn over the finished program, placed and transformed like any
    scene item (layer_model.Item, always blended). The keyer composes only the rectangles its
    keys cover, so a key costs what it covers."""
    id: str
    item: Item
    on: bool = False        # on air at start (the key's envelope; the item itself is always drawn)
    label: str = ""         # the Keys panel's name; "" names it by its id

    @property
    def source(self) -> str:
        return self.item.source

    @property
    def dst(self) -> Rect:
        return self.item.dst


@dataclass(frozen=True)
class AuxBusConfig:
    """One AUX bus; layouts are normalized aux_layout specs."""
    id: str
    scenes: Tuple[Optional[str], ...]    # slot assignments by slot index, at least one per slot cell
    renditions: Tuple[Rendition, ...]
    layout: Dict[str, Any]               # the initial layout
    layouts: Tuple[Dict[str, Any], ...]  # the operator's menu, the initial one first; a pgm cell adds the PGM pad
    max_layers: int                      # the compositor's layer budget, fixed at build
    # when a pvw cell changes on a take: "program", with the program output, or "pgm_tile", with
    # the pgm cell of the same frame (one pgm_delay_frames later).
    pvw_align: str = "program"
    latency_ms: Optional[float] = None   # the bus compositor's playout buffer; None: the main mixer's
    # aux ticks the PGM pad is matched back; parse_aux_buses defaults it to default_pgm_delay_frames
    # (1, or 2 at a 50/60 fps bus).
    pgm_delay_frames: int = 1
    full_rate: bool = False              # run at the canvas rate at 50/60 fps instead of half
    label: str = ""                      # the control page's name for it; "" names it by its preset or id
    # "follow": mixer_pvw_follow writes composition from fixed scenes (default). "external": clocked
    # compositor + outputs only; the client sets composition via mixer.aux_composition (studio
    # monitor buses). External buses do not freeze mixer.scene definitions.
    mode: str = "follow"


# A flattened scene's frames reach the scene slots, the AUX buses and the keyer on a flatten slot's
# pad (FlattenSlot), named slot_pad(k). Source and scene ids never start with the prefix.
RESERVED_PREFIX = "~"
DEFAULT_FLATTEN_SPARE = 0   # canvas.flatten_spare: slots built free, for scenes flattened while the show runs
MAX_FAN_OUT = 32            # one_to_many: destinations of one source's fan-out


def slot_pad(k: int) -> str:
    return f"{RESERVED_PREFIX}flat{k}"


@dataclass(frozen=True)
class FlattenSlot:
    """Where a flattened scene's frames come from: a pad on both scene slots, every AUX bus and the
    keyer, with its fan-out, built at start whether or not a scene is flattened into it, so a scene
    flattened while the show runs has somewhere to arrive. Only its flatten node (flatten.py) comes
    and goes with the scene. Every source with alpha feeds every slot (one subscription each, off
    while nothing draws it); other sources feed only the slots of scenes flattened at start that
    draw them, so a camera's fan-out gains nothing from slots it is not in."""
    scene: str = ""                 # the flattened scene it draws; "" while free
    inputs: Tuple[str, ...] = ()    # the declared sources its flatten node can draw
    aliases: int = 1                # its pads per scene slot: uses of its scene in one scene, at start


@dataclass(frozen=True)
class MixerConfig:
    canvas_w: int
    canvas_h: int
    fps: Any                       # parse_rate: an int, or a Fraction for 30000/1001 and 60000/1001
    sources: Tuple[Source, ...]
    scenes: Tuple[Scene, ...]
    wipes: Tuple[Wipe, ...] = ()
    renditions: Tuple[Rendition, ...] = ()
    initial_scene: str = ""
    direct: bool = True            # control surfaces: scene picks go straight to program
    fade_seconds: float = DEFAULT_FADE_SECONDS
    fade_curve: str = DEFAULT_FADE_CURVE   # what an M/E fade eases with unless a take picks its own
    fade_color: Optional[str] = None       # "#rrggbb": what an M/E fade dips through unless a take picks; None mixes
    move_unmatched: str = "fade"           # a move's sources in one scene only: "fade" or "cut" at the half
    transition: str = DEFAULT_TRANSITION   # what a pick takes with in direct mode
    default_wipe: str = ""
    working_format: str = "nv12"   # canvas.working_format: compositor/transition sw_format
    raw_upload: str = "hwupload"   # canvas.raw_upload: one of RAW_UPLOADS
    mxl_reader: str = "native"     # canvas.mxl_reader: one of MXL_READERS
    alpha_layer: str = "bgra"      # canvas.alpha_layer resolved (resolve_alpha_layer): "bgra" or "yuva"
    input_routing: str = "input"   # canvas.input_routing: one of INPUT_ROUTINGS
    latency_ms: Optional[float] = None   # canvas.latency_ms: playout buffer, default default_latency_ms(fps)
    input_poll_ms: Optional[int] = None  # canvas.input_poll_ms: how often a program compositor looks for frames
    aux_input_poll_ms: Optional[int] = None  # canvas.aux_input_poll_ms: the same for the aux bus compositors
    source_fan_out: str = "thread"       # canvas.source_fan_out: one of SOURCE_FAN_OUTS
    decoded_frames_ahead: Optional[int] = None   # canvas.decoded_frames_ahead: decoded frames queued before pacing
    raw_pool_frames: Optional[int] = None        # canvas.raw_pool_frames: device frames per direct/resident raw or native MXL source
    decoder_pool_budget_mib: Optional[int] = None  # canvas.decoder_pool_budget_mib: all CUarray decoder pools together
    decoder_park_limit: Optional[int] = None       # canvas.decoder_park_limit: closed CUarray decoders kept, not destroyed
    pinned_frames_budget_mib: Optional[int] = None  # canvas.pinned_frames_budget_mib: page-locked memory of alpha clips' decoders
    out_color: Color = Color()     # canvas color contract; renditions convert from it and signal it (VUI)
    wipe_color: str = ""          # optional explicit override for all alpha wipe clips
    aux_buses: Tuple[AuxBusConfig, ...] = ()
    dsk_keys: Tuple[DskKey, ...] = ()
    dsk_fade_seconds: float = DEFAULT_DSK_FADE_SECONDS   # what a key change fades over unless the command says; 0 cuts
    dsk_fade_curve: str = DEFAULT_FADE_CURVE
    dsk_max_keys: int = 0                 # key slots the show may use; 0 without keys
    dsk_sources: Tuple[str, ...] = ()     # the keyer's pool: every source a key may draw, in input order
    dsk_budget: Any = None                # key_budget.Estimate of the keys, all on
    browser_frame_queue: Optional[int] = None
    max_compositor_layers: int = DEFAULT_MAX_COMPOSITOR_LAYERS
    audio: Any = None   # audio_processors.AudioSection: routing and extras for audio_mixer's own channels
    # One per flattened scene; a built one is also a source of kind "scene" in `sources`.
    flattened: Tuple[Flattened, ...] = ()
    scene_max_depth: int = DEFAULT_SCENE_MAX_DEPTH   # canvas.scene_max_depth (scene_refs.py)
    # The flatten slots built at start: the built flattened scenes in show order, then
    # canvas.flatten_spare free ones. A live edit keeps a scene in its slot (parse's `slots`).
    flatten_slots: Tuple[FlattenSlot, ...] = ()
    # The document parsed, which a live scene edit (live_scenes.py) edits and parses again.
    document: Optional[Dict[str, Any]] = field(default=None, compare=False, hash=False, repr=False)

    def __post_init__(self):
        if type(self.max_compositor_layers) is not int or not 1 <= self.max_compositor_layers <= 2_147_483_647:
            raise ConfigError("max_compositor_layers must be a positive 32-bit integer")
        if self.browser_frame_queue is None:
            object.__setattr__(self, "browser_frame_queue", default_browser_frame_queue(self.fps))
        if type(self.browser_frame_queue) is not int or not 1 <= self.browser_frame_queue <= BROWSER_FRAME_QUEUE_MAX:
            raise ConfigError(f"browser_frame_queue must be an integer from 1 to {BROWSER_FRAME_QUEUE_MAX}")

    def source(self, id: str) -> Source:
        return next(s for s in self.sources if s.id == id)

    def source_or_none(self, id: str) -> Optional[Source]:
        return next((s for s in self.sources if s.id == id), None)

    # --- pads: what the compositors' inputs are ------------------------------------------------
    # The scene slots, AUX buses and the keyer have one pad (input) per declared source, then one
    # per flatten slot; a built flattened scene arrives on its slot's pad, named slot_pad(k).

    @cached_property
    def declared_sources(self) -> Tuple[Source, ...]:
        """The sources of the document, without the flattened scenes."""
        return tuple(s for s in self.sources if s.kind != "scene")

    @cached_property
    def _pads(self) -> Dict[str, Tuple[str, int]]:
        pads = {s.id: (s.id, i) for i, s in enumerate(self.declared_sources)}
        n = len(pads)
        pads.update({slot.scene: (slot_pad(k), n + k) for k, slot in enumerate(self.flatten_slots) if slot.scene})
        pads.update({slot_pad(k): (slot_pad(k), n + k) for k in range(len(self.flatten_slots))})
        return pads

    def slot_of(self, scene_id: str) -> Optional[int]:
        """The flatten slot of built flattened scene *scene_id*, None for anything else."""
        return next((k for k, slot in enumerate(self.flatten_slots) if slot.scene == scene_id), None)

    def pad_of(self, source_id: str) -> str:
        """The mixer source (pad) name *source_id* is drawn from: its own id, or a flattened scene's slot pad."""
        return self._pads[source_id][0]

    def pad_index(self, source_id: str) -> int:
        """The input of an AUX bus (and of a flatten node, for a declared source) that *source_id* is:
        a source id, a built flattened scene's id, a pad name or an alias of one ("id#2")."""
        return self._pads[source_id.split("#", 1)[0]][1]

    @property
    def pad_count(self) -> int:
        return len(self.declared_sources) + len(self.flatten_slots)

    def pad_names(self) -> List[str]:
        return [*(s.id for s in self.declared_sources), *(slot_pad(k) for k in range(len(self.flatten_slots)))]

    def pad_source(self, index: int) -> Optional[Source]:
        """The source drawn on pad *index*: a declared source, the flattened scene in a slot, or None for a free slot."""
        declared = self.declared_sources
        if index < len(declared):
            return declared[index]
        scene = self.flatten_slots[index - len(declared)].scene
        return self.source(scene) if scene else None

    @property
    def audio_rendition(self) -> Optional[str]:
        """The Janus program rendition carrying the program audio when a source has audio: the first
        dirty one, since the audio has one RTP port (janus.JanusAudioConfig)."""
        if not any(s.has_audio for s in self.sources):
            return None
        return next((r.id for r in self.renditions if r.target == "janus" and r.feed == "dirty"), None)

    def settings(self) -> Dict[str, Any]:
        """Canvas format, source counts, operator settings and preview outputs for control surfaces."""
        wipes = [{"id": w.id, "name": w.label, "path": w.path,
                  "duration_seconds": w.duration_seconds} for w in self.wipes]
        default = next((w for w in self.wipes if w.id == self.default_wipe), None)

        def codec(r):
            return r.codec or default_codec(self.working_format)
        preview_codecs = list(dict.fromkeys(
            "h265" if "hevc" in codec(r) else "h264"
            for r in self.renditions if r.target == "janus" and r.feed == "dirty"))
        keys = {"dsk_keys": [{"id": k.id, "source": k.source} for k in self.dsk_keys],
                "dsk_fade_seconds": self.dsk_fade_seconds, "dsk_fade_curve": self.dsk_fade_curve,
                **self.dsk_settings()} if self.dsk_keys else {}
        # The keyer splits off the clean feed, so it exists only with keys.
        from .janus import janus_mountpoint_id
        from .audio_processors import processors_settings

        def preview(r):
            color = "sdr" if rendition_color(self.out_color, codec(r), r.color or None, r.tonemap).transfer == "sdr" else "hdr"
            port = r.port or 5004
            return {"rendition": r.id, "codec": "h265" if "hevc" in codec(r) else "h264", "color": color,
                    "port": port, "mountpoint": janus_mountpoint_id(port), "fps": rate_number(r.fps)}

        programs = [{**preview(r), **({"audio": True} if r.id == self.audio_rendition or r.audio_port else {})}
                    for r in self.renditions if r.target == "janus" and r.feed == "dirty"]
        previews = []
        for r in self.renditions if self.dsk_keys else ():
            if r.feed == "clean" and r.target == "janus":
                output = preview(r)
                previews.append({"bus": f"clean_{r.id}", "label": f"Program clean · {output['color'].upper()}", **output})
        # Only renditions[0] of a bus gets an audio leg (aux.py) and a mixer bus
        # (application.py), so only its audio_port may show a mute button.
        previews += [{"bus": b.id, "label": aux_label(b.id, b.label, b.layout),
                      "layout": b.layout.get("preset", "cells"), "rendition": r.id,
                      "codec": "h265" if "hevc" in r.codec else "h264", "color": "sdr", "port": r.port, "mountpoint": janus_mountpoint_id(r.port), "fps": rate_number(r.fps),
                      **({"audio": True} if b.renditions[0].audio_port else {}),
                      **({"group": "Thumbnails", "width": r.width, "height": r.height}
                         if b.layout.get("preset") == "source_thumbnails" else {})}
                     for b in self.aux_buses for r in b.renditions if r.target == "janus"]
        aliases, upstream = self.alias_counts, scene_keys(self)
        return {"source_count": len(self.sources), "browser_frame_queue": self.browser_frame_queue,
                "preview_codecs": preview_codecs, **({"program_outputs": programs} if programs else {}),
                # "transfer": the canvas colour (sdr, hlg or pq), apart from the working format's bit depth.
                "canvas": {"width": self.canvas_w, "height": self.canvas_h, "fps": rate_number(self.fps),
                           "working_format": self.working_format, "transfer": self.out_color.transfer},
                # "alpha" counts across the kinds: every source that can be keyed or blended.
                "source_counts": {**{kind: sum(s.kind == kind for s in self.sources) for kind in _SOURCE_KEYS},
                                  "alpha": sum(s.has_alpha for s in self.sources)},
                # Every source with alpha, in config order: what key and layer pickers offer and
                # badges mark. A source's pixel format is known only once it runs (mixer.alpha_status).
                "alpha_sources": [{"id": s.id, "kind": s.kind, "alpha_label": s.alpha_label, "layout": s.alpha_layout,
                                   "label": s.id, "width": s.width, "height": s.height, "on_demand": False}
                                  for s in self.sources if s.has_alpha],
                # [source id, kind] per compositor input, in the order of the inputs: each declared source
                # once per alias, then each flatten slot's pads with the scene in it ("" while free;
                # application.py builds them so); telemetry deduplicates physical source IDs.
                "inputs": [*([s.id, s.kind] for s in self.declared_sources for _ in range(aliases[s.id])),
                           *([slot.scene, "scene"] for slot in self.flatten_slots for _ in range(slot.aliases))],
                "audio_sources": [s.id for s in self.sources if s.has_audio],
                **({"audio_processors": processors_settings(self.audio.channels)}
                   if self.audio and any(ch.processors for ch in self.audio.channels) else {}),
                **({"audio_connections": [asdict(c) for c in self.audio.connections]}
                   if self.audio and self.audio.connections else {}),
                # Of the "video" inputs, those declared HDR; an undeclared one counts as SDR.
                "hdr_video": sum(s.kind == "video" and s.color_trc not in ("", TRANSFER_TAGS["sdr"]) for s in self.sources),
                "direct": self.direct,
                "fade_seconds": self.fade_seconds, "fade_curve": self.fade_curve,
                "fade_color": self.fade_color, "move_unmatched": self.move_unmatched,
                "transition": self.transition,
                "wipe_file": default.path if default else "", "default_wipe": self.default_wipe,
                "wipes": wipes, **keys,
                **({"scene_keys": upstream} if upstream else {}),
                **({"aux_buses": [b.id for b in self.aux_buses]} if self.aux_buses else {}),
                **({"preview_outputs": previews} if previews else {}),
                **({"scene_info": info} if (info := self.scene_info()) else {}),
                # Every scene → leaf pad ids (nested scenes expanded). Unlike scene_info, plain
                # scenes are included so control surfaces can filter sources by scene.
                **({"scene_sources": self.scene_sources()} if self.scenes else {})}

    def scene_sources(self) -> Dict[str, List[str]]:
        """Per scene, the controllable pad ids its items reach (z-order, unique). Nested scenes —
        inline or flattened — are expanded to their members; flatten slot pads (`~flatN`) are not
        listed, so a Sources filter can match `GET /mixer/sources`."""
        scenes = {sc.id: sc for sc in self.scenes}

        def pads(scene_id: str, visiting: frozenset) -> List[str]:
            if scene_id in visiting or scene_id not in scenes:
                return []
            nested = visiting | {scene_id}
            out: List[str] = []
            for item in scenes[scene_id].items:
                if item.source in scenes:
                    out.extend(pads(item.source, nested))
                else:
                    out.append(item.source)
            return out

        return {sc.id: list(dict.fromkeys(pads(sc.id, frozenset()))) for sc in self.scenes}

    def scene_info(self) -> Dict[str, Dict[str, Any]]:
        """Per scene with a label, a description, flatten or scenes inside or around it: what a
        control surface shows about it, with its items (``id`` where it has one, ``source``) in
        draw order. Scenes with none of these are left out, so a show of plain generated scenes
        adds nothing to the settings every page polls."""
        scene_ids = {sc.id for sc in self.scenes}
        flat = {sc.id: sc.flatten for sc in self.scenes}
        uses = {sc.id: list(dict.fromkeys(item.source for item in sc.items if item.source in scene_ids)) for sc in self.scenes}
        keyed = {}
        for key in self.dsk_keys:
            keyed.setdefault(key.source, []).append(key.id)
        info = {}
        for sc in self.scenes:
            used_by = [other for other, children in uses.items() if sc.id in children]
            entry = {**({"label": sc.label} if sc.label else {}), **({"description": sc.description} if sc.description else {}),
                     **({"flatten": True} if sc.flatten else {}),
                     # A key naming a scene flattens it: the toggle shows that it cannot be turned off.
                     **({"keyed_by": keyed[sc.id]} if sc.id in keyed else {}),
                     **({"uses": [{"scene": c, "flattened": flat[c]} for c in uses[sc.id]]} if uses[sc.id] else {}),
                     **({"used_by": used_by} if used_by else {})}
            if entry:
                info[sc.id] = {**entry, "items": [{**({"id": item.id} if item.id else {}), "source": item.source}
                                                  for item in sc.items]}
        return info

    def dsk_settings(self) -> Dict[str, Any]:
        """What a Keys panel needs beyond the keys: how many it may have, the sources a key may be
        switched to (the keyer's pool), the estimated cost, and per kind the pool sources no scene
        draws (the key-only sources, counted once beside the scenes' sources)."""
        used = {item.source for scene in self.scenes for item in scene.items}
        pool = [self.source(i) for i in self.dsk_sources]
        only: Dict[str, int] = {}
        for s in pool:
            if s.id not in used:
                only[s.kind] = only.get(s.kind, 0) + 1
        return {"dsk_max_keys": self.dsk_max_keys,
                "dsk_sources": [{"id": s.id, "kind": s.kind, "alpha_label": s.alpha_label, "label": s.id,
                                 "width": s.width, "height": s.height, "on_demand": False} for s in pool],
                "dsk_only_sources": only,
                **({"dsk_budget": self.dsk_budget.settings()} if self.dsk_budget else {})}

    @property
    def alias_counts(self) -> Dict[str, int]:
        """Highest number of times each source appears within one scene, scenes drawn inline in
        it included."""
        from . import scene_refs
        show = scene_refs.of(self)
        counts = {s.id: 1 for s in self.sources}
        for scene in self.scenes:
            seen: Dict[str, int] = {}
            for source in scene_refs.leaf_sources(show, scene):
                seen[source] = seen.get(source, 0) + 1
            for source, n in seen.items():
                counts[source] = max(counts[source], n)
        return counts


def alias_name(source_id: str, occurrence: int) -> str:
    return source_id if occurrence == 1 else f"{source_id}#{occurrence}"


class ConfigError(ValueError):
    pass


def protocol_name(value: Any, what: str) -> str:
    """`value` as a source or scene name, one word of the control protocol's space-separated lines."""
    if not isinstance(value, str) or not value or any(c.isspace() or not c.isprintable() for c in value):
        raise ConfigError(f"{what} must be a non-empty name without spaces or control characters, not {value!r}")
    return value


def _parse_picture(p: Any, source: Dict[str, Any], where: str) -> Dict[str, Any]:
    """A source's `picture`: {"reference": {x, y, w, h}, "metadata_key": str, "mapped": [inputs]}."""
    if not isinstance(p, dict) or set(p) - {"reference", "metadata_key", "mapped"}:
        raise ConfigError(f"{where}: picture must be an object of reference, metadata_key and mapped")
    ref = p.get("reference")
    if not isinstance(ref, dict) or any(type(ref.get(k)) is not int for k in "xywh") or ref["w"] <= 0 or ref["h"] <= 0 \
            or ref["x"] < 0 or ref["y"] < 0:
        raise ConfigError(f"{where}: picture reference must be {{x, y, w, h}} in pixels")
    width, height = int(source.get("width", 0)), int(source.get("height", 0))
    if width and height and (ref["x"] + ref["w"] > width or ref["y"] + ref["h"] > height):
        raise ConfigError(f"{where}: picture reference lies outside the {width}x{height} source")
    if not isinstance(p.get("metadata_key"), str) or not p["metadata_key"]:
        raise ConfigError(f"{where}: picture metadata_key must be a string")
    mapped = p.get("mapped", [])
    if not isinstance(mapped, list) or any(type(m) is not int or m < 0 for m in mapped):
        raise ConfigError(f"{where}: picture mapped must list input indices")
    return {"reference": dict(ref), "metadata_key": p["metadata_key"], "mapped": list(mapped)}


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _rotation(item: Dict[str, Any], where: str) -> Tuple[float, Optional[Tuple[float, float]]]:
    """An item's `rotation` (degrees, clockwise) and optional `pivot` [x, y] in scene pixels."""
    rotation = item.get("rotation", 0)
    if not _finite_number(rotation):
        raise ConfigError(f"{where}: rotation must be a finite number of degrees")
    pivot = item.get("pivot")
    if pivot is not None:
        if not isinstance(pivot, (list, tuple)) or len(pivot) != 2 or not all(map(_finite_number, pivot)):
            raise ConfigError(f"{where}: pivot must be [x, y] in scene pixels")
        pivot = (float(pivot[0]), float(pivot[1]))
    return float(rotation), pivot


def _rect(obj: Any, where: str) -> Rect:
    if not isinstance(obj, dict) or any(k not in obj for k in ("x", "y", "w", "h")):
        raise ConfigError(f"{where}: rect needs x, y, w, h")
    r = Rect(int(obj["x"]), int(obj["y"]), int(obj["w"]), int(obj["h"]))
    if r.w <= 0 or r.h <= 0:
        raise ConfigError(f"{where}: rect needs positive w and h")
    return r


_SOURCE_KEYS = {"browser": ("url", "width", "height"), "video": ("path",), "mxl": ("url", "flow", "width", "height"),
                "ndi": ("name", "width", "height"),
                **{kind: ("path", "width", "height") for kind in ("v210", "nv12", "p010")}}


def _mxl_flow(obj: Dict[str, Any], where: str) -> str:
    """The MXL reader URL of an object's `url` (the domain directory) and `flow` (a video flow id)."""
    url, flow = str(obj.get("url", "")), str(obj.get("flow", ""))
    if not (url.startswith("/") and flow):
        raise ConfigError(f"{where}: mxl needs url, the absolute path of the MXL domain, and flow, a video flow id")
    return f"mxl://{url}?id={flow}"


def _parse_source_transform(t: Any, kind: str, where: str) -> SourceTransform:
    where = f"{where}: transform"
    if kind == "browser":
        raise ConfigError(f"{where} is unsupported on a browser source: the canvas has no alpha")
    if not isinstance(t, dict):
        raise ConfigError(f"{where} must be an object")
    unknown = sorted(set(t) - {"width", "height", "sw_format", "fit", "crop"})
    if unknown:
        raise ConfigError(f"{where}: unknown keys {', '.join(unknown)}")
    if any(type(t.get(key)) is not int or t[key] <= 0 or t[key] % 2 for key in ("width", "height")):
        raise ConfigError(f"{where} needs positive even width and height")
    sw_format = t.get("sw_format", RAW_STORAGE.get(kind))
    if sw_format not in TRANSFORM_FORMATS:
        raise ConfigError(f"{where}: sw_format must be one of {', '.join(TRANSFORM_FORMATS)}"
                          " (required for a video source, whose decoded storage is not declared)")
    fit = t.get("fit", "contain")
    if fit not in ("contain", "stretch"):
        raise ConfigError(f"{where}: fit must be contain or stretch")
    crop = t.get("crop")
    if crop is not None and (not isinstance(crop, list) or len(crop) != 4 or any(type(v) is not int for v in crop)):
        raise ConfigError(f"{where}: crop must be [x, y, w, h]")
    return SourceTransform(t["width"], t["height"], sw_format, fit, tuple(crop) if crop else None)


def _parse_source(s: Dict[str, Any], where: str, fps: int) -> Source:
    sid, kind = str(s.get("id", "")), s.get("kind")
    if not sid or "#" in sid:
        raise ConfigError(f"{where}: id required (no '#')")
    protocol_name(sid, f"{where}: id")
    if kind not in _SOURCE_KEYS:
        raise ConfigError(f"{where}: kind must be one of {', '.join(_SOURCE_KEYS)}")
    if not all(k in s for k in _SOURCE_KEYS[kind]):
        raise ConfigError(f"{where}: {kind} source needs {', '.join(_SOURCE_KEYS[kind])}")
    source_filter = s.get("filter", "")
    if not isinstance(source_filter, str):
        raise ConfigError(f"{where}: filter must be a CUDA filter graph string")
    filter_format = str(s.get("filter_output_format", ""))
    if filter_format and filter_format not in YUV_FORMATS or source_filter and not filter_format:
        raise ConfigError(f"{where}: custom filter requires filter_output_format (CUDA YUV storage)")
    if source_filter and kind == "browser":
        raise ConfigError(f"{where}: browser source filters are unsupported; preserve packed RGB alpha")
    storage, extra = s.get("decode_storage", "cuda"), s.get("extra_hw_frames", 3)
    if storage not in ("cuda", "cuarray") or kind != "video" and ("decode_storage" in s or "extra_hw_frames" in s):
        raise ConfigError(f"{where}: decode_storage applies to video sources and must be cuda or cuarray")
    if type(extra) is not int or not 0 <= extra <= MAX_EXTRA_HW_FRAMES:
        raise ConfigError(f"{where}: extra_hw_frames must be an integer from 0 to {MAX_EXTRA_HW_FRAMES}: a CUarray pool "
                          f"holds at most {NVDEC_MAX_SURFACES} surfaces, {NVDEC_WORKING_SURFACES} of them FFmpeg's working ones")
    decoded_format = s.get("decoded_format", "")
    if decoded_format not in ("", "nv12", "p010le") or decoded_format and (kind != "video" or source_filter):
        raise ConfigError(f"{where}: decoded_format is nv12 or p010le, on a video source without a filter")
    deinterlace = s.get("deinterlace", False)
    if not isinstance(deinterlace, bool) or deinterlace and kind != "video":
        raise ConfigError(f"{where}: deinterlace must be a boolean on a video source")
    if deinterlace:
        # The deinterlacer is the source filter; it reads linear CUDA frames and keeps their storage,
        # so the decoder's storage is what the filter outputs.
        if source_filter or storage != "cuda" or not decoded_format:
            raise ConfigError(f"{where}: deinterlace needs decode_storage cuda, decoded_format (nv12 or p010le) "
                              "and no filter of its own")
        source_filter, filter_format, decoded_format = DEINTERLACE_FILTER, decoded_format, ""
    cadence = s.get("capture_cadence", "on_change" if kind == "ndi" else "continuous")
    if cadence not in ("continuous", "on_change") or "capture_cadence" in s and kind not in ("browser", "ndi"):
        raise ConfigError(f"{where}: capture_cadence must be continuous or on_change on a browser or NDI source")
    hold_last_frame = s.get("hold_last_frame", True)
    if not isinstance(hold_last_frame, bool) or "hold_last_frame" in s and kind != "browser":
        raise ConfigError(f"{where}: hold_last_frame must be a boolean on a browser source")
    has_audio = s.get("has_audio", False)
    if not isinstance(has_audio, bool) or has_audio and kind not in ("video", "ndi", "browser"):
        raise ConfigError(f"{where}: has_audio must be a boolean, and only applies to kinds video, ndi and browser")
    extra_ips = s.get("extra_ips", "")
    if not isinstance(extra_ips, str) or extra_ips and kind != "ndi":
        raise ConfigError(f"{where}: extra_ips must be a string of comma-separated addresses on an ndi source")
    try:
        alpha_spec = _parse_alpha(s, kind)
    except ValueError as e:
        raise ConfigError(f"{where}: {e}") from e
    alpha = alpha_spec is not None
    if alpha and (source_filter or "transform" in s or storage != "cuda" or decoded_format or deinterlace):
        raise ConfigError(f"{where}: an alpha source goes to the GPU as its decoder made it and is converted "
                          "there: no filter, transform, cuarray storage, decoded_format or deinterlace "
                          "(any of them would drop its alpha)")
    try:
        # An alpha source's frames are SDR graphics once converted; its declared matrix and range
        # are the conversion's (alpha_spec), not tags of the frames the compositor reads.
        color = Color() if alpha else declared_color(s)
        if kind != "video" and color is None:
            raise ValueError("raw input has no color metadata; declare an explicit color setting")
        if kind == "browser" and color != Color():
            raise ValueError("browser input supports SDR only")
        if kind == "ndi" and color != Color():
            raise ValueError("ndi input supports SDR only (it is 8-bit NV12, or BGRA with alpha)")
        if kind in ("nv12", "p010"):
            if kind == "nv12" and color != Color():
                raise ValueError("nv12 input supports SDR only")
            if any(type(s[k]) is not int or s[k] <= 0 or s[k] % 2 for k in ("width", "height")):
                raise ValueError(f"{kind} input needs positive even width and height")
    except ValueError as e:
        raise ConfigError(f"{where}: {e}") from e
    picture = _parse_picture(s["picture"], s, where) if "picture" in s else None
    location = _mxl_flow(s, where) if kind == "mxl" else str(s["name"]) if kind == "ndi" else str(s.get("url", s.get("path")))
    # Numbered pictures carry no rate: an image sequence plays at its declared fps, the canvas's by default.
    timed = kind == "browser" or alpha and kind == "video" and is_sequence_path(location)
    return Source(sid, kind, location, width=int(s.get("width", 0)), picture=picture,
                  height=int(s.get("height", 0)), fps=parse_rate(s.get("fps", fps), f"{where}.fps") if timed else 0,
                  # A live flow or NDI source never ends: it restarts its group when it stalls instead (inputs.py).
                  loop=bool(s.get("loop", True)) and kind not in ("mxl", "ndi"),
                  capture_cadence=cadence, hold_last_frame=hold_last_frame, filter_graph=source_filter,
                  filter_output_format=filter_format, decode_storage=storage, extra_hw_frames=extra,
                  has_audio=has_audio, deinterlace=deinterlace, alpha=alpha, alpha_spec=alpha_spec, extra_ips=extra_ips,
                  decoded_format=decoded_format,
                  transform=_parse_source_transform(s["transform"], kind, where) if "transform" in s else None,
                  **(color.tags if color else {}))


def _parse_rendition(r: Dict[str, Any], where: str, canvas_w: int, canvas_h: int, fps: int) -> Rendition:
    rid = str(r.get("id", ""))
    if not rid:
        raise ConfigError(f"{where}: id required")
    base = Rendition(rid, width=canvas_w, height=canvas_h, fps=fps)
    # Every other key coerces to its field's type; unknown keys are ignored.
    rendition = replace(base, **{f.name: type(getattr(base, f.name))(r[f.name])
                                 for f in fields(Rendition) if f.name in r and f.name not in ("id", "fps")})
    if "fps" in r:
        rendition = replace(rendition, fps=parse_rate(r["fps"], f"{where}.fps"))
    if rendition.target == "mxl":
        _mxl_flow(r, where)
        # Packed to v210 on the GPU, not encoded: the NVENC and Janus fields do not apply.
        rendition = replace(rendition, codec="v210", audio_port=0)
    elif rendition.codec == "v210":
        raise ConfigError(f"{where}: v210 is the codec of an mxl target")
    if rendition.tonemap and rendition.tonemap not in OPERATORS:
        raise ConfigError(f"{where}: unsupported tone-map operator")
    if rendition.color:
        try:
            Color.parse(rendition.color)
        except ValueError as e:
            raise ConfigError(f"{where}: {e}") from e
    if rendition.feed not in FEEDS:
        raise ConfigError(f"{where}: feed must be one of {FEEDS}")
    if rendition.width <= 0 or rendition.height <= 0:
        raise ConfigError(f"{where}: width and height must be positive")
    if (rendition.width, rendition.height) != (canvas_w, canvas_h) and (rendition.width % 2 or rendition.height % 2):
        # cuda_transform places the picture on the chroma grid; an odd size would leave its last
        # column or row black.
        raise ConfigError(f"{where}: a size other than the canvas needs an even width and height")
    if rendition.fps <= 0 or rendition.bitrate_kbps <= 0:
        raise ConfigError(f"{where}: fps and bitrate_kbps must be positive")
    if rendition.tonemap_peak < 2.03 or rendition.tonemap_desat < 0 or rendition.tonemap_param < 0:
        raise ConfigError(f"{where}: tonemap_peak >= 2.03 (203 nits), tonemap_desat >= 0 and tonemap_param >= 0")
    if rendition.max_cll < 0 or rendition.max_fall < 0 or rendition.max_fall > max(rendition.max_cll, rendition.tonemap_peak * 100):
        raise ConfigError(f"{where}: max_cll and max_fall must be non-negative nits, max_fall no higher than MaxCLL")
    if rendition.tonemap == "mobius" and rendition.tonemap_param >= 1:
        # The Möbius shoulder maps [knee, peak] onto [knee, 1]; at knee 1.0 it degenerates to clip.
        raise ConfigError(f"{where}: mobius tonemap_param must be below 1.0 (0.9 keeps 90% of SDR white linear)")
    if not 0 <= rendition.dpb_size <= MAX_DPB_SIZE:
        raise ConfigError(f"{where}: dpb_size must be from 0 (NVENC decides) to {MAX_DPB_SIZE}")
    if rendition.fps > fps:
        raise ConfigError(f"{where}: fps {rate_json(rendition.fps)} exceeds the canvas rate {rate_json(fps)}; "
                          "a rendition can only re-time the program downwards")
    wanted = str(r.get("aspect", ""))
    if wanted and wanted != rendition.aspect:
        raise ConfigError(f"{where}: {rendition.width}x{rendition.height} is "
                          f"{rendition.aspect}, not {wanted}")
    return rendition


def check_janus_ports(renditions, default_port: int = 5004, default_audio_port: int = 5002,
                      reserve_audio: bool = True) -> None:
    """Janus renditions need distinct RTP ports whose RTCP port (RTP + 1) is free too; port 0 is
    the mixer's --janus-video-port, 5004 by default. A rendition's audio_port (if set) needs the
    same, against the same pool: it shares the UDP port space with every video leg, and with the
    legacy single audio leg's default port (--janus-audio-port, 5002), which `reserve_audio`
    reserves whether or not a rendition opts into it, since any has_audio source claims it at
    runtime. A show with no audio at all claims neither and may use those ports for video.
    parse_aux_buses checks the main renditions together with the aux ones."""
    used = {default_audio_port, default_audio_port + 1} if reserve_audio else set()
    for r in renditions:
        if r.target != "janus":
            continue
        for port in (r.port or default_port, r.audio_port):
            if not port:
                continue
            if not 1 <= port < 65535 or used.intersection((port, port + 1)):
                raise ConfigError("Janus renditions need distinct RTP/RTCP port pairs in 1..65535")
            used.update((port, port + 1))


def _parse_control(control: Any, wipes: List[Wipe]) -> Dict[str, Any]:
    if not isinstance(control, dict):
        raise ConfigError("control must be an object")
    default_wipe = str(control.get("default_wipe", wipes[0].id if wipes else ""))
    if default_wipe and not any(w.id == default_wipe for w in wipes):
        raise ConfigError(f"control.default_wipe '{default_wipe}' is not a wipe")
    transition = str(control.get("transition", DEFAULT_TRANSITION))
    if transition not in TRANSITIONS:
        raise ConfigError(f"control.transition must be one of {TRANSITIONS}")
    if transition == "wipe" and not wipes:
        raise ConfigError("control.transition 'wipe' needs a wipe library")
    fade_seconds = float(control.get("fade_seconds", DEFAULT_FADE_SECONDS))
    if fade_seconds <= 0:
        raise ConfigError("control.fade_seconds must be positive")
    move_unmatched = control.get("move_unmatched", "fade")
    if move_unmatched not in MOVE_UNMATCHED:
        raise ConfigError("control.move_unmatched must be fade or cut")
    return {"direct": bool(control.get("direct", True)),
            "fade_seconds": fade_seconds,
            "fade_curve": fade_curve(control.get("fade_curve", DEFAULT_FADE_CURVE), "control.fade_curve"),
            "fade_color": fade_color(control.get("fade_color"), "control.fade_color"),
            "move_unmatched": move_unmatched, "transition": transition, "default_wipe": default_wipe}


def _unique(items: List[Any], where: str, label: str = "id") -> None:
    if any(x.id == items[-1].id for x in items[:-1]):
        raise ConfigError(f"{where}: duplicate {label} '{items[-1].id}'")


def _optional_canvas_count(canvas: dict, key: str, minimum: int, unit: str) -> Optional[int]:
    value = canvas.get(key)
    if value is not None and (type(value) is not int or value < minimum):
        raise ConfigError(f"canvas.{key} must be a whole number of {unit}, {minimum} or more")
    return value


def parse(doc: Dict[str, Any], *, slots: Optional[Tuple[FlattenSlot, ...]] = None) -> MixerConfig:
    """The show *doc*, validated. *slots*: the flatten slots of the running show it edits
    (live_scenes.py), which keep their scenes; a show that starts builds its own."""
    for key in ("canvas", "sources", "scenes"):
        if key not in doc:
            raise ConfigError(f"missing '{key}'")
    canvas = doc["canvas"]
    try:
        # fps is how often the compositor renders; renditions re-time from it.
        canvas_w, canvas_h = int(canvas["width"]), int(canvas["height"])
    except (KeyError, TypeError, ValueError):
        raise ConfigError("canvas needs integer width and height") from None
    fps = parse_rate(canvas.get("fps", DEFAULT_FPS), "canvas.fps")
    if canvas_w <= 0 or canvas_h <= 0:
        raise ConfigError("canvas width and height must be positive")
    working_format = str(canvas.get("working_format", "nv12"))
    if working_format not in WORKING_FORMATS:
        raise ConfigError(f"canvas.working_format must be one of {WORKING_FORMATS}")
    raw_upload = canvas.get("raw_upload", "hwupload")
    if raw_upload not in RAW_UPLOADS:
        raise ConfigError(f"canvas.raw_upload must be one of {', '.join(RAW_UPLOADS)}")
    mxl_reader = canvas.get("mxl_reader", "native")
    if mxl_reader not in MXL_READERS:
        raise ConfigError(f"canvas.mxl_reader must be one of {', '.join(MXL_READERS)}")
    alpha_layer = canvas.get("alpha_layer", "auto")
    if alpha_layer not in ALPHA_LAYERS:
        raise ConfigError(f"canvas.alpha_layer must be one of {', '.join(ALPHA_LAYERS)}")
    alpha_layer = resolve_alpha_layer(alpha_layer, working_format)
    input_routing = canvas.get("input_routing", "input")
    if input_routing not in INPUT_ROUTINGS:
        raise ConfigError(f"canvas.input_routing must be one of {', '.join(INPUT_ROUTINGS)}")
    flatten_spare = canvas.get("flatten_spare", DEFAULT_FLATTEN_SPARE)
    if type(flatten_spare) is not int or not 0 <= flatten_spare <= 8:
        raise ConfigError("canvas.flatten_spare must be a whole number from 0 to 8")
    scene_max_depth = canvas.get("scene_max_depth", DEFAULT_SCENE_MAX_DEPTH)
    if type(scene_max_depth) is not int or not 1 <= scene_max_depth <= SCENE_MAX_DEPTH_LIMIT:
        raise ConfigError(f"canvas.scene_max_depth must be a whole number from 1 to {SCENE_MAX_DEPTH_LIMIT}")
    latency_ms = canvas.get("latency_ms")
    if latency_ms is not None:
        try:
            latency_ms = float(latency_ms)
        except (TypeError, ValueError):
            raise ConfigError("canvas.latency_ms must be a number of milliseconds") from None
        if not 0 <= latency_ms < 6000 / fps:
            raise ConfigError(f"canvas.latency_ms must be at least 0 and below six frames "
                              f"({6000 / float(fps):.1f} ms at {rate_number(fps)} fps)")
    source_fan_out = canvas.get("source_fan_out", "thread")
    if source_fan_out not in SOURCE_FAN_OUTS:
        raise ConfigError(f"canvas.source_fan_out must be one of {', '.join(SOURCE_FAN_OUTS)}")
    raw_pool_frames = _optional_canvas_count(canvas, "raw_pool_frames", 1, "frames")
    decoded_frames_ahead = _optional_canvas_count(canvas, "decoded_frames_ahead", 1, "frames")
    decoder_pool_budget_mib = _optional_canvas_count(canvas, "decoder_pool_budget_mib", 1, "MiB")
    decoder_park_limit = _optional_canvas_count(canvas, "decoder_park_limit", 1, "decoders")
    pinned_frames_budget_mib = _optional_canvas_count(canvas, "pinned_frames_budget_mib", 1, "MiB")
    input_poll_ms = _optional_canvas_count(canvas, "input_poll_ms", 0, "milliseconds")
    aux_input_poll_ms = _optional_canvas_count(canvas, "aux_input_poll_ms", 0, "milliseconds")
    try:
        out_color = declared_color(canvas) or Color()
        out_color.validate_format(working_format)
    except ValueError as e:
        raise ConfigError(f"canvas: {e}") from e

    sources: List[Source] = []
    locations: Dict[Tuple[str, str], Tuple[str, bool]] = {}
    for i, s in enumerate(doc["sources"]):
        where = f"sources[{i}]"
        sources.append(_parse_source(s, where, fps))
        _unique(sources, where)
        if sources[-1].id.startswith(RESERVED_PREFIX):
            raise ConfigError(f"{where}: an id must not start with '{RESERVED_PREFIX}' (the mixer names its own pads so)")
        key = (sources[-1].kind, sources[-1].location)
        independent = s.get("independent", False)
        if not isinstance(independent, bool):
            raise ConfigError(f"{where}: independent must be a boolean")
        if key in locations and not (independent and locations[key][1]):
            raise ConfigError(f"{where}: '{key[1]}' already declared as '{locations[key][0]}'; "
                              "reference that id instead, or mark both independent for separate input chains")
        locations[key] = (sources[-1].id, independent)
    if decoder_park_limit:
        # Only a CUarray decoder has a pool to park; the decoder node refuses `park` on any other.
        sources = [replace(s, park_limit=decoder_park_limit) if s.decode_storage == "cuarray" else s for s in sources]
    if not sources:
        raise ConfigError("sources must not be empty")

    renditions: List[Rendition] = []
    for i, r in enumerate(doc.get("renditions", [])):
        renditions.append(_parse_rendition(r, f"renditions[{i}]", canvas_w, canvas_h, fps))
        _unique(renditions, f"renditions[{i}]")

    wipes: List[Wipe] = []
    for i, w in enumerate(doc.get("wipes", [])):
        if "id" not in w or "path" not in w:
            raise ConfigError(f"wipes[{i}]: id and path required")
        wipes.append(Wipe(str(w["id"]), str(w["path"]), float(w.get("duration_seconds", 0)),
                          str(w.get("name", ""))))
        _unique(wipes, f"wipes[{i}]")
    if "wipe_dir" in doc:
        # Every clip in the directory joins the library under its file name.
        # Entries declared above keep their id, name and duration.
        wipes.extend(scan_wipe_dir(str(doc["wipe_dir"]), taken={w.path for w in wipes},
                                   ids={w.id for w in wipes}))

    ids = {s.id: s for s in sources}
    dsk_doc = doc.get("dsk", {})
    keyed = {k.get("source") for k in dsk_doc.get("keys", []) if isinstance(k, dict)} if isinstance(dsk_doc, dict) and \
        isinstance(dsk_doc.get("keys", []), list) else set()
    # A scene the keyer's pool names explicitly is built too, so a key can be switched to it live.
    if isinstance(dsk_doc, dict) and isinstance(dsk_doc.get("sources"), list):
        keyed |= {s for s in dsk_doc["sources"] if isinstance(s, str)}
    scenes, flattened = _parse_scenes(doc["scenes"], ids, keyed, (canvas_w, canvas_h, working_format), fps, latency_ms,
                                      scene_max_depth, alpha_layer)
    declared = [s for s in ids.values() if s.kind != "scene"]
    flatten_slots = _flatten_slots(flattened, declared, flatten_spare, slots)
    # The flattened scenes that are built, after the declared sources, in the order of their slots.
    sources = [*declared, *(ids[slot.scene] for slot in flatten_slots if slot.scene)]
    if len(declared) + len(flatten_slots) > MAX_SOURCES:
        raise ConfigError(f"at most {MAX_SOURCES} sources per show, flatten slots included (canvas.flatten_spare and "
                          f"the flattened scenes): each is a compositor pad and the pad mask is {MAX_SOURCES} bits")
    if not scenes:
        raise ConfigError("scenes must not be empty")

    initial = str(doc.get("initial_scene", scenes[0].id))
    if not any(s.id == initial for s in scenes):
        raise ConfigError(f"initial_scene '{initial}' is not a scene")
    wipe_color = str(doc.get("wipe_color", ""))
    if wipe_color and wipe_color not in TRANSFER_TAGS:
        raise ConfigError("wipe_color must be sdr, hlg or pq")
    cfg = MixerConfig(canvas_w, canvas_h, fps, tuple(sources), tuple(scenes), tuple(wipes), tuple(renditions),
                       browser_frame_queue=doc.get("browser_frame_queue", earlier_browser_ring_size(doc.get("browser_ring_size"))),
                       max_compositor_layers=doc.get("max_compositor_layers", DEFAULT_MAX_COMPOSITOR_LAYERS),
                       initial_scene=initial, working_format=working_format, raw_upload=raw_upload, mxl_reader=mxl_reader,
                       alpha_layer=alpha_layer, input_routing=input_routing,
                       latency_ms=latency_ms, input_poll_ms=input_poll_ms, aux_input_poll_ms=aux_input_poll_ms,
                       source_fan_out=source_fan_out, decoded_frames_ahead=decoded_frames_ahead,
                       raw_pool_frames=raw_pool_frames, decoder_pool_budget_mib=decoder_pool_budget_mib,
                       decoder_park_limit=decoder_park_limit, pinned_frames_budget_mib=pinned_frames_budget_mib,
                       out_color=out_color, flattened=flattened,
                       scene_max_depth=scene_max_depth, wipe_color=wipe_color, flatten_slots=flatten_slots,
                       document=copy.deepcopy(doc),
                       **_parse_control(doc.get("control", {}), wipes))
    if slots is None:   # a slot's pads: the uses of its scene in one scene
        aliases = cfg.alias_counts
        cfg = replace(cfg, flatten_slots=tuple(replace(slot, aliases=aliases[slot.scene] if slot.scene else 1)
                                               for slot in flatten_slots))
    from . import scene_refs
    scene_refs.check_budgets(cfg)
    from .audio_processors import parse_audio   # it raises this module's ConfigError
    cfg = replace(cfg, aux_buses=parse_aux_buses(doc.get("aux_buses", []), cfg),
                  audio=parse_audio(doc.get("audio")),
                  **_parse_dsk(doc.get("dsk", {}), ids, (canvas_w, canvas_h, working_format), fps,
                               {f.id: f for f in flattened if f.built}, {sc.id: sc for sc in scenes}, alpha_layer))
    _check_fan_out(cfg)
    return cfg


def _flatten_slots(flattened, declared, spare: int, given: Optional[Tuple[FlattenSlot, ...]]) -> Tuple[FlattenSlot, ...]:
    """The flatten slots (FlattenSlot) for the built flattened scenes. A show that starts (*given*
    None) gets one per built scene, in show order, each fed every source with alpha and the
    scene's members, then *spare* free ones fed the sources with alpha. A live edit keeps *given*:
    a scene stays in its slot, one no longer built frees its slot, and one newly built takes the
    first free slot that is fed all it draws."""
    built = [f for f in flattened if f.built]
    alpha = tuple(s.id for s in declared if s.has_alpha)
    if given is None:
        return (*(FlattenSlot(f.id, tuple(dict.fromkeys([*alpha, *f.members]))) for f in built),
                *(FlattenSlot("", alpha) for _ in range(spare)))
    keep = {f.id for f in built}
    slots = [slot if slot.scene in keep else replace(slot, scene="") for slot in given]
    for f in built:
        k = next((k for k, slot in enumerate(slots) if slot.scene == f.id), None)
        if k is not None:
            missing = [m for m in f.members if m not in slots[k].inputs]
            if missing:
                raise ConfigError(f"flattened scene '{f.id}' would draw '{missing[0]}', which its flatten slot does not take "
                                  "while the show runs: a slot takes every source with alpha, and other sources only "
                                  "when the scene is flattened at start")
            continue
        free = [k for k, slot in enumerate(slots) if not slot.scene]
        fed = [k for k in free if set(f.members) <= set(slots[k].inputs)]
        if not fed:
            if not free:
                raise ConfigError(f"flattened scene '{f.id}' needs a flatten slot and all {len(slots)} are taken "
                                  "(canvas.flatten_spare builds free ones at start)")
            missing = next(m for m in f.members if m not in slots[free[0]].inputs)
            raise ConfigError(f"flattened scene '{f.id}' draws '{missing}', which no free flatten slot takes while the show "
                              "runs: a slot takes every source with alpha, and other sources only when the scene is "
                              "flattened at start")
        slots[fed[0]] = replace(slots[fed[0]], scene=f.id)
    return tuple(slots)


def _check_fan_out(cfg: MixerConfig) -> None:
    """Every source's fan-out has its two scene slots, one subscription per AUX bus, the keyer's
    when the keyer may draw it, and one per flatten slot it feeds: at most MAX_FAN_OUT."""
    pool = set(cfg.dsk_sources)
    for source in cfg.declared_sources:
        slots = sum(source.id in slot.inputs for slot in cfg.flatten_slots)
        n = 2 + len(cfg.aux_buses) + (source.id in pool) + slots
        if n > MAX_FAN_OUT:
            raise ConfigError(f"source '{source.id}' would hand its frames to {n} places (two scene slots, "
                              f"{len(cfg.aux_buses)} AUX buses, {slots} flatten slots{', the keyer' if source.id in pool else ''}); "
                              f"a fan-out has at most {MAX_FAN_OUT}: lower canvas.flatten_spare or the AUX buses")


def _parse_scenes(docs: Any, ids: Dict[str, Source], keyed, canvas: Tuple[int, int, str], fps, latency_ms,
                  max_depth: int = DEFAULT_SCENE_MAX_DEPTH, alpha_layer: str = "bgra"):
    """The show's scenes and its flattened scenes (flatten.Flattened). A flattened scene that a
    key or another scene uses joins *ids* as a source of kind "scene" under its own id, so that
    everything that takes a source takes it. *keyed*: what the downstream keys name as sources;
    naming a scene turns its flattening on. An item may name a scene that is not flattened: its
    items are drawn inline (scene_refs.py). *max_depth*: canvas.scene_max_depth."""
    from . import flatten as flat   # it raises this module's ConfigError
    from . import scene_refs
    if not isinstance(docs, list):
        raise ConfigError("scenes must be a list")
    names: List[str] = []
    for i, sc in enumerate(docs):
        if not isinstance(sc, dict) or "id" not in sc or not isinstance(sc.get("items"), list) or not sc["items"]:
            raise ConfigError(f"scenes[{i}]: id and a non-empty items list required")
        names.append(protocol_name(str(sc["id"]), f"scenes[{i}]: id"))
        if names[-1].startswith(RESERVED_PREFIX):
            raise ConfigError(f"scenes[{i}]: an id must not start with '{RESERVED_PREFIX}' (the mixer names its own pads so)")
        if names[-1] in names[:-1]:
            raise ConfigError(f"scenes[{i}]: duplicate scene id '{names[-1]}'")
        if not isinstance(sc.get("flatten", False), bool):
            raise ConfigError(f"scenes[{i}]: flatten must be a boolean")
    uses = scene_refs.uses(docs, names, ids)
    flat_ids = {name for name, sc in zip(names, docs) if sc.get("flatten", False) or (name in keyed and name not in ids)}
    for name in sorted(flat_ids & set(ids)):
        raise ConfigError(f"scene '{name}' is flattened, which makes its id a source id, and a source is called that already")
    levels = scene_refs.check(uses, flat_ids, max_depth=max_depth)
    used_by_items = {other for used in uses.values() for other in used}
    referenced = set(keyed) | used_by_items
    parsed: Dict[str, Scene] = {}
    flattened: Dict[str, Flattened] = {}
    placed: Dict[str, Rect] = {}   # a used scene's canvas on the program's: where an item without a box draws it
    # Scenes drawn inline, as items place them: never sources (no pad, no input, no picker entry).
    inline: Dict[str, Source] = {}
    show = scene_refs.Show(parsed, ids, canvas)

    def parse_scene(i: int) -> Scene:
        sc, where = docs[i], f"scenes[{i}]"
        for j, it in enumerate(sc["items"]):
            if isinstance(it, dict) and it.get("source") in uses[names[i]]:
                # A scene is drawn for its alpha, inline or flattened alike, so that switching its
                # flatten never changes what is valid; debug reads one source's metadata.
                if it.get("blend", True) is not True or it.get("debug", False):
                    raise ConfigError(f"{where}.items[{j}]: an item of scene '{it['source']}' blends and has no debug "
                                      "(give the scene an opaque background item instead)")
        items = [parse_item(it, f"{where}.items[{j}]", {**ids, **inline}, canvas=canvas, placements=placed,
                            alpha_layer=alpha_layer)
                 for j, it in enumerate(sc["items"])]
        named = [item.id for item in items if item.id]
        if len(set(named)) != len(named):
            raise ConfigError(f"{where}: item ids must be unique within the scene")
        pin, label, description = sc.get("pin", ""), sc.get("label", ""), sc.get("description", "")
        if pin not in flat.PINS or not isinstance(label, str) or not isinstance(description, str):
            raise ConfigError(f"{where}: pin must be one of {flat.PINS[1:]}, label and description strings")
        size = sc.get("size")
        if size is not None and (names[i] in flat_ids or names[i] in used_by_items):
            size = flat.declared_size(size, f"scene '{names[i]}'")
        return Scene(names[i], tuple(items), names[i] in flat_ids, tuple(size) if isinstance(size, list) else size, pin, label,
                     description)

    # Children first: the size of a scene, which an item placing it needs, comes from its own items.
    for name in scene_refs.children_first(names, uses):
        i = names.index(name)
        parsed[name] = parse_scene(i)
        if name in flat_ids:
            flattened[name] = flat.derive(show, parsed[name], size=parsed[name].size, canvas=canvas[:2], fps=fps,
                                          latency_ms=latency_ms, level=levels[name], built=name in referenced)
            if flattened[name].built:
                ids[name] = Source(name, "scene", name, flattened[name].width, flattened[name].height)
                placed[name] = Rect(*flattened[name].origin, flattened[name].width, flattened[name].height)
        elif name in used_by_items:
            placed[name] = show.frame(parsed[name])
            inline[name] = Source(name, "scene", name, placed[name].w, placed[name].h)
    return [parsed[n] for n in names], tuple(flattened[n] for n in names if n in flattened)


_DSK_KEY_FIELDS = ("id", "on", "label", "bounded")   # a key's own; the rest is its layer (layer_model.parse_item)


def _parse_dsk(dsk: Any, sources: Dict[str, Source], canvas: Tuple[int, int, str], fps,
               flattened: Optional[Dict[str, Flattened]] = None, scenes=None,
               alpha_layer: str = "bgra") -> Dict[str, Any]:
    """Keys are ordinary sources, so scenes may use them too; each one here is
    alpha-blended over the finished program, above transitions and wipes.
    A key is a layer of the shared model with every option a scene item has; it defaults to the
    whole canvas, stretched (a flattened scene: where it was authored, 1:1). The keyer's pool,
    `sources`, is what keys may be switched to while the show runs: every source with alpha
    unless the show names them. Returns the MixerConfig dsk_* fields."""
    from . import key_budget   # it raises this module's ConfigError
    if not isinstance(dsk, dict) or not isinstance(dsk.get("keys", []), list):
        raise ConfigError("dsk must be an object with a keys list")
    flattened = flattened or {}
    canvas_w, canvas_h = canvas[:2]
    placements = {sid: Rect(*f.origin, f.width, f.height) for sid, f in flattened.items()}
    placements.update({sid: Rect(0, 0, canvas_w, canvas_h) for sid in sources if sid not in placements})
    keys: List[DskKey] = []
    for i, k in enumerate(dsk.get("keys", [])):
        where = f"dsk.keys[{i}]"
        if not isinstance(k, dict) or "id" not in k:
            raise ConfigError(f"{where}: id required")
        source = sources.get(k.get("source"))
        if source is None or not source.has_alpha:
            raise ConfigError(f"{where}: source must have alpha (a browser page, a flattened scene, or a source with alpha)")
        on, label = k.get("on", False), k.get("label", "")
        if not isinstance(on, bool) or not isinstance(label, str):
            raise ConfigError(f"{where}: on must be a boolean and label a string")
        if not isinstance(k.get("bounded", True), bool):   # accepted, and every key is bounded now
            raise ConfigError(f"{where}: bounded must be a boolean")
        layer = {name: value for name, value in k.items() if name not in _DSK_KEY_FIELDS}
        # A key drew its whole source stretched over its rectangle before keys had a fit.
        layer.setdefault("fit", "stretch")
        item = parse_item(layer, where, sources, canvas=canvas, force_blend=True, placements=placements,
                          alpha_layer=alpha_layer)
        keys.append(DskKey(str(k["id"]), item, on, label))
        _unique(keys, where)
    named = dsk.get("sources")
    if named is not None and (not isinstance(named, list) or any(not isinstance(s, str) for s in named)):
        raise ConfigError("dsk.sources must be a list of source ids")
    for sid in named or ():
        if sid not in sources or not sources[sid].has_alpha:
            raise ConfigError(f"dsk.sources: '{sid}' is not a source with alpha")
    pool = list(dict.fromkeys([*(named if named is not None else [s.id for s in sources.values() if s.has_alpha]),
                               *(k.source for k in keys)]))
    max_keys = dsk.get("max_keys", max(DEFAULT_DSK_SLOTS, len(keys)))
    if type(max_keys) is not int or not len(keys) <= max_keys <= MAX_DSK_SLOTS:
        raise ConfigError(f"dsk.max_keys must be an integer from the number of keys ({len(keys)}) to {MAX_DSK_SLOTS}")
    gpu_factor, budget_ms = dsk.get("gpu_factor", key_budget.DEFAULT_GPU_FACTOR), dsk.get("budget_ms")
    if not _finite_number(gpu_factor) or gpu_factor <= 0 or budget_ms is not None and (not _finite_number(budget_ms) or budget_ms <= 0):
        raise ConfigError("dsk.gpu_factor and dsk.budget_ms must be positive numbers")
    shares = {sid: key_budget.content_share((scenes or {})[sid], f) for sid, f in flattened.items() if sid in (scenes or {})}
    budget = key_budget.estimate(keys, sources, canvas_w, canvas_h, fps, shares=shares, alpha_layer=alpha_layer,
                                 gpu_factor=float(gpu_factor), budget_ms=budget_ms)
    warning = key_budget.check(budget, len(keys))
    if warning:
        logging.getLogger("mixer").warning("%s", warning)
    return {"dsk_keys": tuple(keys), "dsk_max_keys": max_keys if keys else 0, "dsk_sources": tuple(pool) if keys else (),
            "dsk_budget": budget if keys else None,
            "dsk_fade_seconds": key_fade_seconds(dsk.get("fade_seconds", DEFAULT_DSK_FADE_SECONDS), "dsk.fade_seconds"),
            "dsk_fade_curve": fade_curve(dsk.get("fade_curve", DEFAULT_FADE_CURVE), "dsk.fade_curve")}


DEFAULT_AUX_LAYOUT = {"preset": "pgm_pvw_grid"}


def aux_label(bus_id, label="", layout=None):
    """The control page's name for a bus: its *label*, else that of its initial *layout*
    (DEFAULT_AUX_LAYOUT without one), else Aux <id>."""
    return label or {"pgm_pvw_grid": "Program preview", "source_pages": "Multiviewer"}.get(
        (layout or DEFAULT_AUX_LAYOUT).get("preset"), f"Aux {bus_id}")


AUX_CANVAS_RATES = tuple(parse_rate(rate) for rate in CANVAS_RATES)


def aux_fps(fps, full_rate=False):
    """A bus runs at half the canvas rate at 50/60 fps (59.94 halves to 29.97) unless it opts into
    the full rate."""
    return parse_rate(Fraction(fps) / 2) if rate_weight(fps) in (50, 60) and not full_rate else fps


PVW_ALIGNMENTS = ("program", "pgm_tile")


def default_pgm_delay_frames(aux_fps):
    """Aux frames the PGM pad is matched back unless the bus says: one, or two at a 50/60 fps
    bus (full_rate). Either way about 33 ms (40 at 25/50) for the finished program to travel
    from the main compositor, which releases it at its deadline, to the bus's deadline for it;
    one 60 fps frame would leave 16.7 ms."""
    return 2 if aux_fps > 30 else 1


def _parse_bus_timing(obj, canvas_fps):
    """pvw_align, latency_ms, pgm_delay_frames and full_rate of one bus; the first and third
    matter while its layout draws the preview or the program. Their consistency with the main
    latency is checked at build (AuxBus.build), where the main mixer's latency is known."""
    if not isinstance(obj.get("full_rate", False), bool):
        raise ConfigError("aux full_rate must be a boolean")
    latency = obj.get("latency_ms")
    if latency is not None and (isinstance(latency, bool) or not isinstance(latency, (int, float)) or
                                not math.isfinite(latency) or latency <= 0):
        raise ConfigError("aux latency_ms must be a positive number of milliseconds or null")
    align = obj.get("pvw_align", "program")
    if align not in PVW_ALIGNMENTS:
        raise ConfigError(f"aux pvw_align must be one of {', '.join(PVW_ALIGNMENTS)}")
    delay = obj.get("pgm_delay_frames", default_pgm_delay_frames(aux_fps(canvas_fps, obj.get("full_rate", False))))
    if isinstance(delay, bool) or not isinstance(delay, int) or not 0 <= delay <= 6:
        raise ConfigError("aux pgm_delay_frames must be an integer from 0 to 6")
    return {"pvw_align": align, "latency_ms": latency, "pgm_delay_frames": delay,
            "full_rate": obj.get("full_rate", False)}


def parse_aux_buses(values, cfg):
    """Each bus: its initial `layout` (pgm_pvw_grid by default) and the `layouts` the operator can
    switch to (by default the presets, pgm_pvw_grid only when `layout` has a pgm cell itself), its
    slot assignments `scenes`, and the layer budget `max_layers`, max_compositor_layers by default.
    The bus gets the PGM pad only when `layout` or `layouts` has a pgm cell."""
    from . import thumbnail
    from .aux_layout import PRESETS, check_assignments, count, draws_program, layout_cells, parse_layout, same_kind
    if not isinstance(values, list) or len(values) > 30:
        raise ConfigError("aux_buses must be a list of at most 30 buses")
    if values and cfg.fps not in AUX_CANVAS_RATES:
        raise ConfigError("aux buses support program rates 25, 30000/1001, 30, 50, 60000/1001 and 60")
    result, ids = [], set()
    for obj in values:
        bid = obj.get("id", "")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", bid) or bid in ids:
            raise ConfigError("aux bus IDs must be unique identifiers")
        ids.add(bid)
        layouts = [parse_layout(cfg, obj.get("layout", DEFAULT_AUX_LAYOUT))]
        thumbnails = thumbnail.is_thumbnail(obj)
        offered = obj.get("layouts", [] if thumbnails else [{"preset": p} for p in PRESETS
                                      if draws_program(cfg, layouts) or not draws_program(cfg, [{"preset": p}])])
        if not isinstance(offered, list) or len(offered) > 16:
            raise ConfigError(f"aux {bid}: layouts must be a list of at most 16 layouts")
        if thumbnails and offered:
            raise ConfigError("thumbnail banks have a fixed layout")
        if not thumbnails and any(thumbnail.is_thumbnail({"layout": spec}) for spec in offered):
            raise ConfigError("source_thumbnails requires a dedicated thumbnail bus")
        for spec in (parse_layout(cfg, spec) for spec in offered):
            if not any(same_kind(spec, known) for known in layouts):
                layouts.append(spec)
        if cfg.pad_count + draws_program(cfg, layouts) > MAX_SOURCES:
            raise ConfigError("an aux bus needs one pad per unique source and flatten slot, plus PGM when a layout "
                              f"draws it; limit is {MAX_SOURCES}")
        max_layers = obj.get("max_layers", cfg.max_compositor_layers)
        if type(max_layers) is not int or not 1 <= max_layers <= 2_147_483_647:
            raise ConfigError(f"aux {bid}: max_layers must be a positive 32-bit integer")
        cells = layout_cells(cfg, layouts[0], layouts[0].get("page", 0))
        scenes = obj.get("scenes", [])
        if not isinstance(scenes, list):
            raise ConfigError(f"aux {bid}: scenes must be a list of scene IDs by slot (null clears a slot)")
        scenes = scenes + [None] * (count(cells, "slot") - len(scenes))
        check_assignments(cfg, cells, scenes, max_layers)
        timing = _parse_bus_timing(obj, cfg.fps)
        fps = aux_fps(cfg.fps, timing["full_rate"])
        renditions = obj.get("renditions", [])
        if len(renditions) != 1:
            raise ConfigError("aux requires one SDR rendition: H.264 or HEVC to Janus, or v210 to MXL")
        # A monitor needs no more than one reference frame (no B-frames): dpb_size 1 unless set.
        r = _parse_rendition({"codec": "h264_nvenc", "color": "sdr", "dpb_size": 1, **renditions[0]},
                             f"aux {bid}", cfg.canvas_w, cfg.canvas_h, fps)
        expected = (*thumbnail.size_of(layouts[0]), thumbnail.FPS) if thumbnails else (cfg.canvas_w, cfg.canvas_h, fps)
        if thumbnails and (r.codec != "h264_nvenc" or r.profile not in thumbnail.PROFILES or getattr(r, "audio_port", 0)):
            raise ConfigError(f"thumbnail banks require silent H.264 video, profile one of {thumbnail.PROFILES}")
        if (r.target not in ("janus", "mxl") or r.codec not in ("h264_nvenc", "hevc_nvenc", "v210") or r.color != "sdr" or
                (r.width, r.height, r.fps) != expected):
            raise ConfigError("aux rendition must be SDR H.264 or HEVC to Janus, or v210 to MXL, at canvas size and the aux frame rate")
        if not r.port and r.target == "janus":
            raise ConfigError("aux needs a distinct explicit Janus RTP/RTCP port pair")
        if not isinstance(obj.get("label", ""), str):
            raise ConfigError(f"aux {bid}: label must be a string")
        mode = obj.get("mode", "follow")
        if mode not in ("follow", "external"):
            raise ConfigError(f"aux {bid}: mode must be 'follow' or 'external'")
        if mode == "external" and thumbnails:
            raise ConfigError(f"aux {bid}: thumbnail banks cannot use mode external")
        result.append(AuxBusConfig(bid, tuple(scenes), (r,), layouts[0], tuple(layouts), max_layers,
                                   label=obj.get("label", ""), mode=mode, **timing))
    # The legacy audio leg's default ports are only claimed where a source actually has audio;
    # audio_rendition is None exactly then, and is what decides whether that leg is built.
    check_janus_ports([*cfg.renditions, *(b.renditions[0] for b in result)],
                      reserve_audio=cfg.audio_rendition is not None)
    return tuple(result)


WIPE_SUFFIXES = (".mov", ".webm", ".mkv", ".mp4", ".avi", ".png", ".gif")


def scan_wipe_dir(directory: str, taken=frozenset(), ids=frozenset()) -> List[Wipe]:
    """Every clip in *directory*, sorted, as a wipe named after its file."""
    root = Path(directory)
    if not root.is_dir():
        raise ConfigError(f"wipe_dir '{directory}' is not a directory")
    found: List[Wipe] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_file() or entry.suffix.lower() not in WIPE_SUFFIXES:
            continue
        if str(entry) in taken or entry.stem in ids:
            continue   # already declared explicitly, with its own id and duration
        found.append(Wipe(entry.stem, str(entry)))
    return found


def load(path: str, *, max_compositor_layers: Optional[int] = None) -> MixerConfig:
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if max_compositor_layers is not None:
        doc["max_compositor_layers"] = max_compositor_layers
    return parse(doc)


def _ffprobe_video(ffprobe: str, path: str, entries: str, output_format: str) -> str:
    """ffprobe's *entries* of the first video stream of *path*, printed as *output_format*."""
    return subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                           f"stream={entries}", "-of", output_format, path],
                          capture_output=True, text=True, timeout=30).stdout


def probe_video_size(path: str) -> Tuple[int, int]:
    """Width and height of the first video stream, via ffprobe or, failing that, ffmpeg -i."""
    ffprobe, ffmpeg = shutil.which("ffprobe"), shutil.which("ffmpeg")
    text = ""
    if ffprobe:
        text = _ffprobe_video(ffprobe, path, "width,height", "csv=p=0").strip().replace(",", "x")
    elif ffmpeg:
        out = subprocess.run([ffmpeg, "-hide_banner", "-i", path], capture_output=True, text=True, timeout=30)
        match = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", out.stderr)
        text = f"{match.group(1)}x{match.group(2)}" if match else ""
    else:
        raise ConfigError(f"neither ffprobe nor ffmpeg found; declare width and height for '{path}'")
    match = re.match(r"^(\d+)x(\d+)", text)
    if not match:
        raise ConfigError(f"cannot probe the size of '{path}'")
    return int(match.group(1)), int(match.group(2))


def probe_video_stream(path: str) -> Dict[str, Any]:
    """The first video stream's {"codec" (FFmpeg's name, such as "hevc"), "width", "height", "fps"}, via ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise ConfigError(f"ffprobe not found to probe '{path}'")
    streams = json.loads(_ffprobe_video(ffprobe, path, "codec_name,width,height,avg_frame_rate,r_frame_rate",
                                        "json") or "{}").get("streams") or [{}]
    stream = streams[0]
    # A container without an average rate reports 0/0; the stream's base rate is the frame rate then.
    rate = next((Fraction(r) for r in (stream.get("avg_frame_rate"), stream.get("r_frame_rate"))
                 if re.fullmatch(r"[1-9]\d*/[1-9]\d*", r or "")), None)
    if not stream.get("codec_name") or not stream.get("width") or not stream.get("height") or rate is None:
        raise ConfigError(f"cannot probe the video stream of '{path}'")
    return {"codec": stream["codec_name"], "width": stream["width"], "height": stream["height"], "fps": float(rate)}


PROBE_WORKERS = 8   # ffprobe processes decode_load runs at once


def decode_load(sources, probe=None) -> Dict[str, Any]:
    """What the GPU decoders do for a show: each "video" source decodes every frame of its file at the
    file's own rate (raw and browser sources decode nothing). {"count", "fps", "mpix_s", "by_codec":
    [{"codec", "sources", "fps"}, most sources first]}, from one probe of each source's stream (*probe*,
    probe_video_stream by default); one that fails raises, so no total ever leaves a source out.
    Alpha files, which libavcodec decodes on the CPU, are not in it: they are "cpu_decode", the same
    four keys, when the show has any."""
    probe = probe or probe_video_stream
    # A still is decoded once, when the show starts: no load.
    files = [s for s in sources if s.kind == "video" and not (s.alpha and s.alpha_params.still)]
    paths = [s.location for s in files]
    # A key and fill pair is two files, each with a GPU decoder of its own.
    keyed = [s for s in files if s.alpha and s.alpha_params.layout == "key_fill"]
    files, paths = files + keyed, paths + [s.alpha_params.key for s in keyed]
    with ThreadPoolExecutor(PROBE_WORKERS) as pool:
        probed = list(pool.map(probe, paths))
    # An image sequence plays at its source's rate, not at the one a probe assumes for pictures.
    probed = [{**stream, "fps": float(s.fps)} if s.fps else stream for s, stream in zip(files, probed)]

    def load(cpu: bool) -> Dict[str, Any]:
        streams = [stream for s, stream in zip(files, probed) if s.cpu_decoded == cpu]
        return {"count": len(streams), "fps": round(sum(s["fps"] for s in streams), 2),
                "mpix_s": round(sum(s["width"] * s["height"] * s["fps"] for s in streams) / 1e6, 2),
                "by_codec": _by_codec(((s["codec"], s["fps"]) for s in streams), "sources")}
    # Alpha files are decoded by libavcodec on the CPU (no NVDEC session, no decode surface): a
    # load of its own, present when the show has any.
    return {**load(False), **({"cpu_decode": load(True)} if any(s.cpu_decoded for s in files) else {})}


def encode_by_codec(renditions, working_format: str) -> List[Dict[str, Any]]:
    """The NVENC sessions a show's encoded outputs (*renditions*) open and the frames they encode per
    second, by codec, most sessions first. Codecs are named like decode_load's ("h264", "hevc")."""
    return _by_codec((((r.codec or default_codec(working_format)).removesuffix("_nvenc"), r.fps)
                      for r in renditions if r.codec != "v210"), "sessions")


def _by_codec(streams, count_key: str) -> List[Dict[str, Any]]:
    """[{"codec", *count_key*, "fps"}] of (codec, fps) *streams*, the codec with the most first."""
    totals: Dict[str, Tuple[int, float]] = {}
    for codec, fps in streams:
        count, total = totals.get(codec, (0, 0))
        totals[codec] = (count + 1, total + fps)
    return [{"codec": codec, count_key: count, "fps": round(float(fps), 2)}
            for codec, (count, fps) in sorted(totals.items(), key=lambda item: (-item[1][0], item[0]))]


def with_probed_sizes(cfg: MixerConfig, probe=probe_video_size) -> MixerConfig:
    """Fill in video sizes the document did not declare; cover needs them."""
    sources = tuple(replace(s, **dict(zip(("width", "height"), probe(s.location))))
                    if s.kind == "video" and not (s.width and s.height) else s for s in cfg.sources)
    return replace(cfg, sources=sources)


def scene_keys(cfg: MixerConfig) -> Dict[str, List[Dict[str, Any]]]:
    """The upstream keys of each scene that has any: its items that blend a source with alpha, in
    draw order (``z``). A key's on/off belongs to its scene (mixer.item), so one without an ``id``
    is listed but cannot be switched. An item that names a scene drawn inline (scene_refs.py) is no
    source of the show: it is labelled "scene", as a flattened scene is."""
    keys: Dict[str, List[Dict[str, Any]]] = {}
    labels = {s.id: s.alpha_label for s in cfg.sources}
    for scene in cfg.scenes:
        rows = [{"id": item.id, "source": item.source, "alpha_label": labels.get(item.source, "scene"),
                 "on": item.on, "opacity": item.opacity, "z": z}
                for z, item in enumerate(scene.items) if item.blend]
        if rows:
            keys[scene.id] = rows
    return keys


def scene_layers(cfg: MixerConfig, scene: Scene) -> Dict[str, Dict[str, Any]]:
    """Compositor layers keyed by mixer source name; item order is z-order, and the items of a
    scene drawn inline take its item's place (scene_refs.py)."""
    from . import scene_refs
    return scene_refs.scene_layers(scene_refs.of(cfg), scene)
