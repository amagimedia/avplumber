"""GPU color contracts shared by source, canvas and rendition builders.

A declared contract overrides frame tags explicitly; pixel depth never selects
a transfer. Backends resolve unspecified input metadata on each decoded frame.
"""

from dataclasses import dataclass
from math import isfinite
from typing import Mapping

TRANSFER_TAGS = {"sdr": "bt709", "hlg": "arib-std-b67", "pq": "smpte2084"}
OPERATORS = ("none", "linear", "gamma", "clip", "reinhard", "hable", "mobius")
COLOR_KEYS = ("color_trc", "color_primaries", "colorspace", "color_range")
TEN_BIT_FORMATS = ("p010le", "p210le", "yuv420p10le", "yuv422p10le", "yuv444p10le")
SEMIPLANAR_FORMATS = ("nv12", "nv16", "p010le", "p210le")
# HDR10 static metadata for PQ outputs: the mixer masters on BT.2020 primaries with D65 white.
MASTERING_PRIMARIES = {"bt2020": {"primaries": [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
                                  "white_point": [0.3127, 0.3290]}}


def hdr_metadata(peak_nits, *, max_cll=0, max_fall=0, min_nits=0.0001):
    """Mastering display + content light level for a PQ output, in nits. MaxCLL defaults
    to the peak and MaxFALL to 40% of MaxCLL, the usual 1000/400 pairing."""
    cll = max_cll or round(peak_nits)
    return {**MASTERING_PRIMARIES["bt2020"], "max_luminance": round(peak_nits), "min_luminance": min_nits,
            "max_cll": cll, "max_fall": max_fall or round(cll * 0.4)}
YUV_FORMATS = ("nv12", "nv16", "yuv420p", "yuv422p", "yuv444p", *TEN_BIT_FORMATS)


@dataclass(frozen=True)
class Color:
    transfer: str = "sdr"

    def __post_init__(self):
        if self.transfer not in TRANSFER_TAGS:
            raise ValueError(f"unsupported color transfer {self.transfer!r}; use sdr, hlg or pq")

    @property
    def tags(self):
        hdr = self.transfer != "sdr"
        return dict(zip(COLOR_KEYS, (TRANSFER_TAGS[self.transfer],
                                    "bt2020" if hdr else "bt709",
                                    "bt2020nc" if hdr else "bt709", "tv")))

    @property
    def setparams(self):
        return "setparams=" + ":".join(f"{'range' if k == 'color_range' else k}={v}"
                                      for k, v in self.tags.items())

    def validate_format(self, pixel_format):
        if pixel_format not in SEMIPLANAR_FORMATS:
            raise ValueError(f"unsupported canvas/output pixel format {pixel_format!r}")
        if self.transfer != "sdr" and pixel_format not in TEN_BIT_FORMATS:
            raise ValueError("HLG/PQ canvas and outputs require a 10-bit pixel format")

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            return cls(value)
        if not isinstance(value, Mapping):
            raise ValueError("color must be sdr, hlg, pq or a complete color metadata object")
        missing = [k for k in COLOR_KEYS if not value.get(k)]
        if missing:
            raise ValueError(f"explicit source color setting is incomplete: missing {', '.join(missing)}")
        tags = dict(value)
        tags["color_range"] = {"limited": "tv", "mpeg": "tv"}.get(tags["color_range"], tags["color_range"])
        tags["colorspace"] = {"bt2020_ncl": "bt2020nc"}.get(tags["colorspace"], tags["colorspace"])
        for transfer in TRANSFER_TAGS:
            color = cls(transfer)
            if all(tags[k] == v for k, v in color.tags.items()):
                return color
        raise ValueError("unsupported or contradictory color metadata; supported contracts are limited-range "
                         "BT.709 SDR and BT.2020 non-constant-luminance HLG/PQ")


def declared_color(obj):
    """None means require frame metadata; an override must be complete."""
    fields = {k: obj[k] for k in COLOR_KEYS if k in obj}
    if "color" in obj:
        color = Color.parse(obj["color"])
        if fields and any(color.tags[k] != v for k, v in fields.items()):
            raise ValueError("color preset contradicts individual color metadata fields")
        return color
    return Color.parse(fields) if fields else None


def validate_conversion(target, pixel_format, *, source_format, tonemap, sdr_white, hdr_peak, desat, param):
    """Validate color/storage contracts independently of graph construction."""
    target = Color.parse(target)
    if pixel_format is not None:
        target.validate_format(pixel_format)
    if tonemap not in OPERATORS:
        raise ValueError(f"unsupported tone-map operator {tonemap!r}")
    if not all(isfinite(v) for v in (sdr_white, hdr_peak, desat, param)) or not (1 <= sdr_white <= hdr_peak <= 10000 and hdr_peak >= 100 and desat >= 0 and param >= 0):
        raise ValueError("require finite 1 <= sdr_white <= hdr_peak <= 10000, hdr_peak >= 100, desat >= 0 and param >= 0")
    if source_format and source_format not in YUV_FORMATS:
        raise ValueError(f"unsupported source pixel format {source_format!r}; color conversion requires YUV storage")
    return target


def conversion_graph(target, pixel_format, *, source=None, source_format=None,
                     tonemap="clip", sdr_white=203.0, hdr_peak=1000.0, desat=0.0, param=0.0):
    """Compatibility entry point for the CUDA color-conversion graph."""
    from .backends.cuda import conversion_graph as cuda_conversion
    return cuda_conversion(target, pixel_format, source=source, source_format=source_format,
                           tonemap=tonemap, sdr_white=sdr_white, hdr_peak=hdr_peak, desat=desat, param=param)


def default_codec(pixel_format, backend="cuda"):
    """The codec of an output that names none: HEVC for 10-bit storage, else H.264.
    NVENC on CUDA; on the macOS metal backend HEVC takes the BGRA canvas VideoToolbox
    frames directly (h264_videotoolbox would need an NV12 conversion first)."""
    ten_bit = pixel_format in TEN_BIT_FORMATS
    if backend == "metal":
        return "hevc_videotoolbox"
    return "hevc_nvenc" if ten_bit else "h264_nvenc"


def rendition_format(canvas_format, codec, color, profile=""):
    """Keep HEVC's canvas depth unless its SDR output explicitly requests Main8. v210 is 10-bit 4:2:2."""
    if codec == "v210":
        return "p210le"
    ten_bit = Color.parse(color).transfer != "sdr" or (
        canvas_format in TEN_BIT_FORMATS and "hevc" in codec and profile != "main")
    return "p010le" if ten_bit else "nv12"


def rendition_color(canvas, codec, requested=None, tonemap=""):
    canvas = Color.parse(canvas)
    if codec not in ("h264_nvenc", "hevc_nvenc", "h264_videotoolbox", "hevc_videotoolbox", "v210"):
        raise ValueError(f"unsupported mixer output codec {codec!r}")
    h264 = codec in ("h264_nvenc", "h264_videotoolbox")
    color = Color.parse(requested) if requested is not None else (Color() if tonemap or h264 else canvas)
    if h264 and color.transfer != "sdr":
        raise ValueError("H.264 renditions require SDR; use HEVC Main10 for HLG/PQ")
    if tonemap and color.transfer != "sdr":
        raise ValueError("rendition.tonemap requests SDR and contradicts the output color")
    return color
