"""Source atlases of 64 sources each for clients that crop thumbnails from WebRTC video."""

from copy import deepcopy
import re

from pyplumber.composition.nodes import MAX_INPUTS

PRESET = "source_thumbnails"
PER_BANK = 64
BANKS = -(-MAX_INPUTS // PER_BANK)   # enough banks for every source pad
WIDTH, HEIGHT, FPS = 1024, 576, 15
# The largest bank: banks reach their clients as NVENC over WebRTC, where 4K is not a good option.
MAX_WIDTH, MAX_HEIGHT = 2560, 1440


def is_thumbnail(bus):
    return isinstance(bus.get("layout"), dict) and bus["layout"].get("preset") == PRESET


def size_of(spec):
    """A bank's frame: its layout's `size` [w, h], or the 1024x576 the 192-input demo's clients expect."""
    return tuple(spec.get("size", (WIDTH, HEIGHT)))


def check_size(size):
    """A bank's frame fills an 8x8 grid of 16:9 cells exactly: 16:9, both sides a multiple of 8, up to
    MAX_WIDTH x MAX_HEIGHT (2560x1440)."""
    ok = (isinstance(size, (list, tuple)) and len(size) == 2 and all(type(v) is int for v in size)
          and size[0] % 8 == 0 and size[1] % 8 == 0 and size[0] * 9 == size[1] * 16
          and 512 <= size[0] <= MAX_WIDTH and size[1] <= MAX_HEIGHT)
    if not ok:
        raise ValueError(f"source_thumbnails size must be [w, h], 16:9, multiples of 8, 512 to {MAX_WIDTH} wide "
                         f"(at most {MAX_WIDTH}x{MAX_HEIGHT})")
    return list(size)


def cells(cfg, page, size=(WIDTH, HEIGHT), linear_light=False):
    """The bank's 8x8 grid: 64 sources from page * 64, cells of a 64th of the frame, no space lost.
    Its cells ask for filter area: a bank's 6-15:1 shrink aliases thin strokes and text with
    bilinear, area averages the whole footprint at any scale, and a bank is drawn at 15 fps.
    *linear_light* also asks for that average in linear light, which only packed RGB sources
    (browser pages, graphics) take: their thin light text on dark keeps its weight."""
    first, w, h = page * PER_BANK, size[0] // 8, size[1] // 8
    return [{"role": "source", "source": i, "x": (i - first) % 8 * w,
             "y": (i - first) // 8 * h, "w": w, "h": h, "filter": "area",
             **({"linear_light": True} if linear_light else {})}
            for i in range(first, min(first + PER_BANK, len(cfg.sources)))]


BITRATE_KBPS, ENC_PRESET = 1500, "p1"
# H.264 profiles a bank may use, the default first. No B-frames either way (dpb_size 1).
PROFILES = ("baseline", "high")


def encode_options(value):
    """A recipe's `source_thumbnails`: true for the defaults, or {"size": [w, h], "bitrate_kbps": n,
    "preset": "p1".."p7", "profile": "baseline" | "high", "linear_light": bool} for sharper banks
    (the demo Setup airs [1920, 1080], 3500 kbps, p3, high: High matches baseline's quality at
    about 30 % less bitrate). linear_light, off by default, is a look and not an encode setting: see cells()."""
    value = value if isinstance(value, dict) else {}
    unknown = set(value) - {"size", "bitrate_kbps", "preset", "profile", "linear_light"}
    if unknown:
        raise ValueError("source_thumbnails takes size, bitrate_kbps, preset, profile and linear_light, "
                         f"not {sorted(unknown)}")
    bitrate, preset = value.get("bitrate_kbps", BITRATE_KBPS), value.get("preset", ENC_PRESET)
    if type(bitrate) is not int or not 100 <= bitrate <= 50000:
        raise ValueError("source_thumbnails bitrate_kbps must be an integer from 100 to 50000")
    if not re.fullmatch(r"p[1-7]", str(preset)):
        raise ValueError("source_thumbnails preset must be p1 to p7")
    profile = value.get("profile", PROFILES[0])
    if profile not in PROFILES:
        raise ValueError(f"source_thumbnails profile must be one of {PROFILES}")
    linear_light = value.get("linear_light", False)
    if type(linear_light) is not bool:
        raise ValueError("source_thumbnails linear_light must be true or false")
    return {"size": tuple(check_size(value["size"])) if "size" in value else (WIDTH, HEIGHT),
            "bitrate_kbps": bitrate, "preset": preset, "profile": profile, "linear_light": linear_light}


def reserve_buses(show, extra_count=0, options=None):
    """Keep stable ports and put the reserved banks before the managed extra-AUX tail. *options* are
    encode_options(): a bank is rebuilt at that size and encode on every setup, keeping only its port."""
    opts = options or encode_options(True)
    (width, height) = opts["size"]
    buses = deepcopy(show.get("aux_buses", []))
    previous = {b["id"]: b for b in buses if is_thumbnail(b)}
    ordinary = [b for b in buses if not is_thumbnail(b)]
    split = len(ordinary)
    while split and len(ordinary) - split < extra_count and re.fullmatch(r"aux[0-9]+", ordinary[split - 1]["id"]):
        split -= 1
    port = max([5012, *(r.get("port", 0) for r in show.get("renditions", [])),
                *(r.get("audio_port", 0) for r in show.get("renditions", [])),
                *(r.get(k, 0) for b in buses for r in b["renditions"] for k in ("port", "audio_port"))])
    reserved = []
    # One bank per 64 sources, never an empty one: a bank with no source draws nothing, so its encoder
    # never gets a frame and the mixer's start times out (85 sources at 59.94 asked for a third bank).
    banks = max(1, min(BANKS, -(-len(show["sources"]) // PER_BANK))) if "sources" in show else BANKS
    for page in range(banks):
        bid = f"thumbnails{page + 1}"
        if any(b["id"] == bid for b in ordinary):
            raise ValueError(f"{bid} is reserved for source thumbnails")
        if bid in previous:
            assigned = previous[bid]["renditions"][0]["port"]
        else:
            port = (port + 3) // 4 * 4 + 4
            assigned = port
        reserved.append({"id": bid, "label": f"Thumbnails {page + 1} · {FPS} fps",   # its rate in the name: banks run below the show's
                         "layout": {"preset": PRESET, "page": page,
                                    **({"size": [width, height]} if (width, height) != (WIDTH, HEIGHT) else {}),
                                    **({"linear_light": True} if opts["linear_light"] else {})},
                         "layouts": [], "max_layers": PER_BANK,
                         "renditions": [{"id": "monitor", "port": assigned, "width": width, "height": height,
                                         "fps": FPS, "codec": "h264_nvenc", "profile": opts["profile"], "color": "sdr",
                                         "preset": opts["preset"], "bitrate_kbps": opts["bitrate_kbps"],
                                         "dpb_size": 1}]})
    return ordinary[:split] + reserved + ordinary[split:]
