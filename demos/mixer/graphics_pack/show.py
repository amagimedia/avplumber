"""The graphics pack's scenes and keys: what each shows, where its graphics sit, and the words an
operator reads (scene labels and descriptions, key labels). Pure: canvas size and source ids in,
show document parts out. Every scene id starts with gfx_ (the web UI's Graphics filter) and every
key id with pack_, so neither meets an id of the show the pack is added to.

Layout is authored for 1920x1080 and scaled by the canvas's short side over 1080 (`unit`); each
graphic is placed at its own size with `position` and `scale`, never stretched over the frame.
"""
from __future__ import annotations

from typing import Any

from .catalog import CARD_SIZE

SCENE_PREFIX, KEY_PREFIX = "gfx_", "pack_"

BOX_MARGIN = 48   # a PiP's distance from the canvas edge, at 1080p


def _even(v: float) -> int:
    return max(2, round(v / 2) * 2)


class Layout:
    """Where things go on a *width* x *height* landscape canvas, authored at 1080p."""

    def __init__(self, width: int, height: int):
        if width < height:
            raise ValueError("the graphics pack is authored for a landscape canvas")
        self.w, self.h, self.unit = width, height, height / 1080

    def at(self, x: float, y: float) -> dict[str, Any]:
        """A graphic's top-left corner at (x, y) of the 1080p layout (negative: from the right or
        bottom edge), its own size times the canvas unit."""
        u = self.unit
        x = x * u if x >= 0 else self.w + x * u
        y = y * u if y >= 0 else self.h + y * u
        return {"position": [round(x), round(y)], **({"scale": round(u, 4)} if u != 1 else {})}

    def box(self, x: float, y: float, w: float, h: float) -> dict[str, Any]:
        u = self.unit
        x = x * u if x >= 0 else self.w + x * u - w * u
        return {"dst": {"x": _even(x), "y": _even(y * u), "w": _even(w * u), "h": _even(h * u)}}

    def full(self) -> dict[str, Any]:
        return {"dst": {"x": 0, "y": 0, "w": self.w, "h": self.h}}

    def pip(self) -> dict[str, Any]:
        """A quarter-size box at the right, under the corner bugs of the graphics package."""
        return self.box(-BOX_MARGIN, 300, 640, 360)


def build(width: int, height: int, cameras: list[dict[str, str]], gfx: dict[str, dict[str, Any]],
          cards: list[tuple[str, str]], *, keys_on: bool = True):
    """(scenes, keys). *cameras*: the opaque video sources the scenes show, {"id", "what"} each (what
    the source is, as a description names it), cycled when fewer than six; *gfx*: per show graphic
    (catalog.SPECS name) its source id and format label {"id", "label"}; *cards*: the gallery's
    format cards, (source id, format label) each, none for no gallery scene. *keys_on*: the package
    and ticker keys are on at start."""
    if not cameras:
        raise ValueError("the graphics pack needs a video source without alpha to lay its graphics over")
    L = Layout(width, height)
    at = L.at
    g = {name: entry["id"] for name, entry in gfx.items()}
    fmt = {name: entry["label"] for name, entry in gfx.items()}
    cams = [cameras[i % len(cameras)]["id"] for i in range(6)]
    cam = lambda i: {"source": cams[i], **L.full()}
    cam_name = lambda i: f"camera {i + 1} ({cams[i]}, {cameras[i % len(cameras)]['what']})"
    sid = lambda name: SCENE_PREFIX + name

    # Graphics at 1080p: lower thirds over the ticker, bugs in the corners.
    l3_pos, logo_pos, live_pos, clock_pos = (24, 720), (24, 20), (-344, 20), (-420, 150)

    def studio(scene_id: str, flatten: bool) -> dict[str, Any]:
        """Studio wide: camera 2 with camera 3 inset. Built twice, once flattened: a child scene's
        flatten is its own setting, which a use of it never changes."""
        how = "flattened: rendered once per frame, then drawn as one picture wherever it is used" if flatten \
            else "not flattened: drawn inline, its items become layers of the scene that uses it"
        return {"id": sid(scene_id), "flatten": flatten,
                "label": "Studio wide, flattened (same items, rendered once)" if flatten else "Studio wide: camera 2 + camera 3 inset",
                "description": f"Items: {cam_name(1)} full frame; {cam_name(2)} in a box at the top right. Scene is {how}.",
                "items": [cam(1), {"id": "inset", "source": cams[2], **L.box(-BOX_MARGIN, BOX_MARGIN, 640, 360)}]}

    package_items = [
        {"id": "l3", "source": g["l3_breaking"], **at(*l3_pos)},
        {"id": "logo", "source": g["bug_logo"], **at(*logo_pos)},
        {"id": "live", "source": g["bug_live"], **at(*live_pos)},
        {"id": "clock", "source": g["bug_clock"], **at(*clock_pos)},
    ]
    cols = 4
    rows = -(-len(cards) // cols)
    card_w, card_h = CARD_SIZE
    cell_w, cell_h = 1920 / cols, min(float(card_h), (1080 - 120) / max(rows, 1))
    card_scale = min(cell_w / card_w, cell_h / card_h) * 0.96
    gallery = [{"id": f"card{i}", "source": card,
                **L.box(i % cols * cell_w + (cell_w - card_w * card_scale) / 2, 60 + i // cols * cell_h,
                        card_w * card_scale, card_h * card_scale), "fit": "contain"}
               for i, (card, _) in enumerate(cards)]

    scenes = [
        {"id": sid("cam_full"), "label": "Camera 1 full screen",
         "description": f"Items: {cam_name(0)}. No graphics of its own: the downstream keys go over it.",
         "items": [cam(0)]},
        {"id": sid("cam_grid"), "label": "Cameras 1-4, 2x2 grid",
         "description": f"Items: {'; '.join(cam_name(i) for i in range(4))}, each in a quarter of the frame.",
         "items": [{"source": cams[i], **L.box(i % 2 * 960, i // 2 * 540, 960, 540)} for i in range(4)]},
        studio("studio_wide", False),
        studio("studio_wide_flat", True),
        {"id": sid("l3_upstream"), "label": "L3 over camera 1 (upstream key: ProRes 4444)",
         "description": f"Items: {cam_name(0)}; lower third '{g['l3_news']}' ({fmt['l3_news']}, 1200x224, "
                        "item 'l3') blended in the scene: an upstream key, it cuts, fades and moves with its scene.",
         "items": [cam(0), {"id": "l3", "source": g["l3_news"], **at(*l3_pos)}]},
        {"id": sid("l3_upstream_live"), "label": "L3 + LIVE over camera 4 (upstream keys: ProRes + key+fill)",
         "description": f"Items: {cam_name(3)}; lower third '{g['l3_news']}' ({fmt['l3_news']}, item 'l3'); "
                        f"LIVE bug '{g['bug_live']}' ({fmt['bug_live']}, item 'live'). A move transition from "
                        "'L3 over camera 1' glides the shared lower third.",
         "items": [cam(3), {"id": "l3", "source": g["l3_news"], **at(*l3_pos)},
                   {"id": "live", "source": g["bug_live"], **at(*live_pos)}]},
        {"id": sid("pip_inline"), "label": 'PiP of "Studio wide" over camera 5 (scene re-entry, inline)',
         "description": f"Items: {cam_name(4)}; scene '{sid('studio_wide')}' (not flattened) in a box at the top right: "
                        "its two cameras are drawn as layers of this scene, each scaled once.",
         "items": [cam(4), {"id": "pip", "source": sid("studio_wide"), **L.pip()}]},
        {"id": sid("pip_flat"), "label": 'PiP of "Studio wide" over camera 6 (scene re-entry, flattened)',
         "description": f"Items: {cam_name(5)}; scene '{sid('studio_wide_flat')}' (flattened) in a box at the top right: "
                        "rendered once per frame at full size, then scaled into the box as one picture.",
         "items": [cam(5), {"id": "pip", "source": sid("studio_wide_flat"), **L.pip()}]},
        {"id": sid("two_box"), "label": '"Studio wide" twice, left and right (one scene in two places, inline)',
         "description": f"Items: {cam_name(0)} behind; scene '{sid('studio_wide')}' (not flattened) twice, in a left and "
                        "a right box: one scene used in two places.",
         "items": [cam(0), {"id": "left", "source": sid("studio_wide"), **L.box(96, 300, 800, 450)},
                   {"id": "right", "source": sid("studio_wide"), **L.box(-96, 300, 800, 450)}]},
        {"id": sid("package"), "flatten": True,
         "label": "Graphics package (combo: L3 + 2 bugs + clock, flattened)",
         "description": f"Items: breaking lower third '{g['l3_breaking']}' ({fmt['l3_breaking']}, item 'l3'); logo bug "
                        f"'{g['bug_logo']}' ({fmt['bug_logo']}, item 'logo'); LIVE bug '{g['bug_live']}' "
                        f"({fmt['bug_live']}, item 'live'); clock '{g['bug_clock']}' ({fmt['bug_clock']}, item 'clock'). "
                        f"Flattened: rendered once, used as the '{KEY_PREFIX}combo' key and inside '{sid('cam_package')}'.",
         "items": package_items},
        {"id": sid("cam_package"), "label": "Camera 3 + Graphics package as a scene layer (flattened scene re-entry)",
         "description": f"Items: {cam_name(2)}; scene '{sid('package')}' (flattened) where it was authored: the same "
                        f"render the '{KEY_PREFIX}combo' key shows.",
         "items": [cam(2), {"id": "package", "source": sid("package")}]},
    ]
    if cards:
        scenes.append(
            {"id": sid("formats"), "label": "Every alpha format over camera 2 (one card per format)",
             "description": f"Items: {cam_name(1)}; one {CARD_SIZE[0]}x{CARD_SIZE[1]} card per alpha format, each its own file: "
                            + "; ".join(f"'{card}' {label}" for card, label in cards) + ".",
             "items": [cam(1), *gallery]})

    keys = [
        {"id": "combo", "label": "Graphics package (combo: L3 + 2 bugs + clock, flattened)", "source": sid("package"),
         "on": keys_on},
        {"id": "ticker", "label": f"Ticker ({fmt['ticker']})", "source": g["ticker"], **at(0, -132), "on": keys_on},
        {"id": "score", "label": f"Score bug ({fmt['bug_score']})", "source": g["bug_score"], **at(720, 20)},
        {"id": "weather", "label": f"Weather bug ({fmt['bug_weather']})", "source": g["bug_weather"], **at(-344, 410),
         "opacity": 0.9},
        {"id": "guest", "label": f"Guest L3 ({fmt['l3_guest']}, animates in and out by itself)", "source": g["l3_guest"],
         **at(24, 500)},
        {"id": "sponsor", "label": f"Sponsor tag ({fmt['sponsor']}, turned 6 degrees, 75 % size)", "source": g["sponsor"],
         **at(-420, 600), **({"scale": round(0.75 * L.unit, 4)}), "rotation": -6},
        {"id": "spare", "label": f"Spare key: pick any alpha source (live swap; now {fmt['station']})",
         "source": g["station"], **at(-280, 300)},
    ]
    return scenes, [{**key, "id": KEY_PREFIX + key["id"]} for key in keys]
