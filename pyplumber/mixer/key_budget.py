"""What the downstream keyer costs a frame, estimated before a show runs.

The keyer is one pass over the program, and the kernel culls every key per tile, so its cost
follows the area its keys cover, not how many there are. The show parser and Setup check one
estimate against one budget instead of a fixed number of keys: twenty small bugs fit where four
full-frame pages may not, and a 4K canvas is four times the work of 1080p.

    estimate = gpu_factor x (base x canvas Mpx + sum over keys (per_key + Mpx x c(kind) x scaled x filtered))

The coefficients are milliseconds on the RTX 5080 (doc/mixer.md), for
a key drawn whole: alpha occupancy (a key's transparent tiles are skipped) only makes it cheaper,
so the estimate stays an upper bound. `gpu_factor` scales them to the GPU the show runs on; the
default is an L4-class GPU until that is measured. Every key counts as on at once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

from . import config

# ms per Mpx of key rectangle drawn 1:1, by how the key's frames are sampled (RTX 5080).
COST_MS_PER_MPX = {"texture": 0.035,   # a browser page: a texture over its DMA-BUF
                   "packed": 0.027,    # packed RGBA in device memory: NDI, an uploaded clip
                   "yuva": 0.030}      # an alpha layer in the canvas format: a flattened scene, a converted clip
BASE_MS_PER_MPX = 0.004     # the copy of the program the keys are drawn over
PER_KEY_MS = 0.004          # a key's own launch and table work
SCALED = 1.5                # a key not drawn 1:1 takes interpolated taps
FILTERED = 2.0              # a filter other than bilinear (cubic, multisample, area)
DEFAULT_GPU_FACTOR = 3.0    # an L4-class GPU against the RTX 5080: about 3x the time (stated, not yet measured)
DEFAULT_BUDGET_SHARE = 0.10   # of the frame period
# A show with at most this many keys was valid before the budget: over it, it is warned about, not refused.
LEGACY_KEYS = 4


@dataclass(frozen=True)
class KeyCost:
    id: str
    source: str
    mpx: float      # the area it draws, in megapixels of the canvas
    ms: float       # its share of the estimate, gpu_factor included


@dataclass(frozen=True)
class Estimate:
    ms: float
    budget_ms: float
    gpu_factor: float
    keys: Tuple[KeyCost, ...] = ()

    @property
    def over(self) -> bool:
        return self.ms > self.budget_ms

    def describe(self) -> str:
        biggest = sorted(self.keys, key=lambda k: -k.ms)[:3]
        return (f"the keys are estimated at {self.ms:.2f} ms a frame against a budget of {self.budget_ms:.2f} ms "
                f"(GPU factor {self.gpu_factor:g}); biggest: " +
                ", ".join(f"'{k.id}' {k.mpx:.2f} Mpx {k.ms:.2f} ms" for k in biggest))

    def settings(self) -> Dict[str, Any]:
        return {"estimate_ms": round(self.ms, 3), "budget_ms": round(self.budget_ms, 3),
                "gpu_factor": self.gpu_factor, "over": self.over}


def key_kind(source, alpha_layer: str = "bgra") -> str:
    """How the keyer samples *source*'s frames (COST_MS_PER_MPX)."""
    if source.kind == "browser":
        return "texture"
    if source.kind == "scene" or alpha_layer == "yuva":
        return "yuva"
    return "packed"


def _clipped(rect, w: int, h: int) -> float:
    return max(0, min(rect.x + rect.w, w) - max(rect.x, 0)) * max(0, min(rect.y + rect.h, h) - max(rect.y, 0))


def content_share(scene, flat) -> float:
    """The share of a flattened scene's own canvas its items cover (at most 1): the keyer draws
    only those rectangles of it (avp.alpha.rects)."""
    from .layer_model import item_bounds
    area = 0.0
    for item in scene.items:
        x0, y0, x1, y1 = item_bounds(item)
        box = config.Rect(int(x0) - flat.origin[0], int(y0) - flat.origin[1], int(x1 - x0) + 1, int(y1 - y0) + 1)
        area += _clipped(box, flat.width, flat.height)
    return min(1.0, area / max(1, flat.width * flat.height))


def estimate(keys: Iterable[Any], sources: Dict[str, Any], canvas_w: int, canvas_h: int, fps, *,
             shares: Optional[Dict[str, float]] = None, alpha_layer: str = "bgra",
             gpu_factor: float = DEFAULT_GPU_FACTOR, budget_ms: Optional[float] = None) -> Estimate:
    """The keyer's cost with every one of *keys* (config.DskKey) on. *shares*: by flattened scene,
    the share of its canvas its items cover (content_share)."""
    costs = []
    for key in keys:
        item, source = key.item, sources[key.item.source]
        mpx = _clipped(item.dst, canvas_w, canvas_h) / 1e6 * (shares or {}).get(source.id, 1.0)
        natural = (source.width, source.height) if not item.crop else (item.crop.w, item.crop.h)
        factor = (1.0 if natural == (item.dst.w, item.dst.h) and not item.rotation else SCALED) * \
                 (FILTERED if item.filter not in ("", "bilinear") else 1.0)
        ms = gpu_factor * (PER_KEY_MS + mpx * COST_MS_PER_MPX[key_kind(source, alpha_layer)] * factor)
        costs.append(KeyCost(key.id, source.id, mpx, ms))
    base = gpu_factor * BASE_MS_PER_MPX * canvas_w * canvas_h / 1e6 if costs else 0.0
    budget = budget_ms if budget_ms is not None else DEFAULT_BUDGET_SHARE * 1000.0 / float(fps)
    return Estimate(base + sum(k.ms for k in costs), budget, gpu_factor, tuple(costs))


def check(est: Estimate, n_keys: int, where: str = "dsk") -> Optional[str]:
    """Raises ConfigError when the keys are over budget, unless there are at most LEGACY_KEYS of
    them (valid before the budget existed): those get the warning this returns. None within budget."""
    if not est.over:
        return None
    if n_keys > LEGACY_KEYS:
        raise config.ConfigError(f"{where}: {est.describe()}; place the keys in smaller rectangles, combine graphics "
                                 "into one flattened scene, or raise dsk.budget_ms")
    return f"{where}: {est.describe()}; allowed for a show of {LEGACY_KEYS} keys or fewer"
