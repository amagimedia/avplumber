"""An operator's edits of a show's scenes, as data: what the Scene card changes while the show runs
(live_scenes.py applies each one to the running mixer) and what a restart keeps (Setup stores them
in its recipe's ``scene_edits``; demos/mixer/prepare_demo.py applies them when it plans the show).

Per scene id an edit holds:

* ``flatten``: true or false, the scene's own setting (flatten.py);
* ``added``: items added to it, each ``{"id", "source", "place", "box"?, "on"?}``: another scene
  (drawn inline or flattened, as its own ``flatten`` says) or a source with alpha of the show (an
  upstream key, blended even when its source is a browser page); ``place`` is one of PLACES, or ``custom`` with ``box`` ({x, y, w, h} in canvas
  pixels, even). ``full`` puts a scene where it was authored, 1:1, and a source over the whole
  canvas. ``on`` is the item's state when the show starts (mixer.item switches it live).
* ``removed``: ids of items the show's document gives the scene.
"""
from __future__ import annotations

import copy
import re
from typing import Any, Dict, Iterable, Optional

# Where an added item goes, as fractions of the canvas (x, y, w, h); its picture fits the box
# (the item's default fit, contain). The two pip places are the ones Setup offered first.
PLACES = {
    "full": (0, 0, 1, 1),
    "lower_third": (0, 2 / 3, 1, 1 / 3),
    "ticker": (0, 0.9, 1, 0.1),
    "top_left": (0.03, 0.04, 0.3, 0.3),
    "top_right": (0.67, 0.04, 0.3, 0.3),
    "bottom_left": (0.03, 0.66, 0.3, 0.3),
    "bottom_right": (0.67, 0.66, 0.3, 0.3),
    "pip_top_right": (0.64, 0.05, 0.32, 0.32),
    "pip_bottom_left": (0.04, 0.6, 0.32, 0.32),
}
CUSTOM = "custom"
FIELDS = ("flatten", "added", "removed")
# An item id: one word of the control protocol, and never "/" (layer_fades keys are scene/item).
ITEM_ID = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def _even(value: float) -> int:
    return max(2, round(value / 2) * 2)


def place_box(place: str, width: int, height: int, box: Optional[Dict[str, Any]] = None) -> Dict[str, int]:
    """The item's dst on a *width* x *height* canvas: a PLACES box in even pixels, or *box* for
    ``custom`` (checked: even, positive, inside the canvas)."""
    if place == CUSTOM:
        if (not isinstance(box, dict) or set(box) != {"x", "y", "w", "h"} or
                any(type(box[k]) is not int or box[k] < 0 or box[k] % 2 for k in "xywh") or not box["w"] or not box["h"] or
                box["x"] + box["w"] > width or box["y"] + box["h"] > height):
            raise ValueError(f"a custom place needs a box {{x, y, w, h}} of even pixels inside the {width}x{height} canvas")
        return {k: box[k] for k in "xywh"}
    if place not in PLACES:
        raise ValueError(f"place must be one of {', '.join([*PLACES, CUSTOM])}")
    x, y, w, h = PLACES[place]
    left, top = _even(x * width) if x else 0, _even(y * height) if y else 0
    return {"x": left, "y": top, "w": min(_even(w * width), width - left), "h": min(_even(h * height), height - top)}


def normalized(edit: Any, where: str) -> Dict[str, Any]:
    """*edit* checked for its shape (not against a show)."""
    if not isinstance(edit, dict) or set(edit) - set(FIELDS):
        raise ValueError(f"{where}: only {', '.join(FIELDS)}")
    out: Dict[str, Any] = {}
    if "flatten" in edit:
        if not isinstance(edit["flatten"], bool):
            raise ValueError(f"{where}.flatten must be true or false")
        out["flatten"] = edit["flatten"]
    added = edit.get("added", [])
    for entry in added:
        if (not isinstance(entry, dict) or not isinstance(entry.get("source"), str) or
                not isinstance(entry.get("id"), str) or not ITEM_ID.fullmatch(entry["id"]) or
                not isinstance(entry.get("on", True), bool) or set(entry) - {"id", "source", "place", "box", "on"}):
            raise ValueError(f"{where}.added: each is {{id, source, place, box?, on?}}; an id is letters, digits, '_', '.' "
                             "or '-'")
    if added:
        out["added"] = [{k: copy.deepcopy(v) for k, v in entry.items()} for entry in added]
    removed = edit.get("removed", [])
    if not isinstance(removed, list) or any(not isinstance(r, str) for r in removed):
        raise ValueError(f"{where}.removed must list item ids")
    if removed:
        out["removed"] = list(dict.fromkeys(removed))
    return out


def added_item(entry: Dict[str, Any], width: int, height: int, scene: bool = False) -> Dict[str, Any]:
    """The show document's item for an ``added`` entry; *scene*: it names a scene, which ``full``
    leaves where it was authored (an item of a scene without a box). It always blends: it is an
    upstream key or a scene, never an opaque layer, whatever blend_default() gives its source (a
    video without alpha is opaque by default), and only a blended item is a scene key (config.scene_keys)."""
    item = {"id": entry["id"], "source": entry["source"], "blend": True}
    if not (scene and entry.get("place") == "full"):
        item["dst"] = place_box(entry.get("place", ""), width, height, entry.get("box"))
    if entry.get("on", True) is False:
        item["on"] = False
    return item


def apply(doc: Dict[str, Any], edits: Any) -> Dict[str, Any]:
    """*edits* (per scene id) on the show document *doc*, in place, before it is parsed; returns
    *doc*. An edit of a scene the show no longer has is dropped, as is an added item naming a scene
    or source it no longer has; what remains is parse()'s to check (a cycle names its path)."""
    if not isinstance(edits, dict):
        raise ValueError("scene_edits must map scene ids to edits")
    scenes = {sc["id"]: sc for sc in doc["scenes"]}
    names = {*scenes, *(s["id"] for s in doc["sources"])}
    width, height = doc["canvas"]["width"], doc["canvas"]["height"]
    for scene_id, edit in edits.items():
        edit = normalized(edit, f"scene_edits.{scene_id}")
        scene = scenes.get(scene_id)
        if scene is None:
            continue
        if "flatten" in edit:
            scene["flatten"] = edit["flatten"]
        removed = set(edit.get("removed", ()))
        items = [item for item in scene["items"] if item.get("id") not in removed]
        for entry in edit.get("added", ()):
            if entry["source"] in names and not any(item.get("id") == entry["id"] for item in items):
                items.append(added_item(entry, width, height, entry["source"] in scenes))
        scene["items"] = items
    return doc


def apply_op(edits: Any, scene_id: str, op: Dict[str, Any], doc: Dict[str, Any]) -> Dict[str, Any]:
    """The stored *edits* (not changed) with one operator change of scene *scene_id* of the show
    document *doc* (as it is now, earlier edits in it): ``{"flatten": bool}``, ``{"add": {"source",
    "place", "box"?, "id"?, "on"?}}`` or ``{"remove": item id}``. An add without an id gets one no
    item of the scene has. Returns the new edits; apply() of them gives the edited show."""
    edits = {k: normalized(v, f"scene_edits.{k}") for k, v in (edits or {}).items()}
    scene = next((sc for sc in doc["scenes"] if sc["id"] == scene_id), None)
    if scene is None:
        raise ValueError(f"unknown scene '{scene_id}'")
    if set(op) - {"flatten", "add", "remove"} or len(op) != 1:
        raise ValueError("a scene edit is one of flatten, add or remove")
    edit = edits.setdefault(scene_id, {})
    if "flatten" in op:
        if not isinstance(op["flatten"], bool):
            raise ValueError("flatten must be true or false")
        edit["flatten"] = op["flatten"]
    elif "add" in op:
        add = op["add"]
        if not isinstance(add, dict) or not isinstance(add.get("source"), str) or set(add) - {"source", "place", "box", "id", "on"}:
            raise ValueError("add is {source, place, box?, id?, on?}")
        taken = {item.get("id") for item in scene["items"]}
        item_id = add.get("id") or unique_id(("scene_" if any(sc["id"] == add["source"] for sc in doc["scenes"]) else "key_")
                                             + add["source"], taken)
        if not isinstance(item_id, str) or not ITEM_ID.fullmatch(item_id):
            raise ValueError("an item id is 1 to 64 letters, digits, '_', '.' or '-'")
        if item_id in taken:
            raise ValueError(f"scene '{scene_id}' has an item '{item_id}' already")
        place = add.get("place", "full")
        place_box(place, doc["canvas"]["width"], doc["canvas"]["height"], add.get("box"))   # checked here, with its words
        entry = {"id": item_id, "source": add["source"], "place": place, **({"box": dict(add["box"])} if place == CUSTOM else {})}
        if add.get("on", True) is False:
            entry["on"] = False
        edit["added"] = [*edit.get("added", []), entry]
    else:
        item_id = op["remove"]
        if not any(item.get("id") == item_id for item in scene["items"]) or not item_id:
            raise ValueError(f"scene '{scene_id}' has no item '{item_id}'")
        if len(scene["items"]) == 1:
            raise ValueError(f"'{item_id}' is the last item of scene '{scene_id}': a scene draws at least one")
        added = edit.get("added", [])
        if any(entry["id"] == item_id for entry in added):
            edit["added"] = [entry for entry in added if entry["id"] != item_id]
        else:
            edit["removed"] = list(dict.fromkeys([*edit.get("removed", []), item_id]))
    edits[scene_id] = {k: v for k, v in edit.items() if v not in ([], None)}
    return edits


def unique_id(base: str, taken: Iterable[Optional[str]]) -> str:
    """*base* made an item id (characters outside ITEM_ID dropped) that is not in *taken*."""
    stem = re.sub(r"[^A-Za-z0-9_.-]", "", base)[:56] or "item"
    taken = set(taken)
    n = 0
    while (candidate := stem + (f"_{n}" if n else "")) in taken:
        n += 1
    return candidate


def edited(doc: Dict[str, Any], scene_id: str, op: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of *doc* with one operator change of *scene_id* (apply_op's *op*) applied."""
    return apply(copy.deepcopy(doc), apply_op({}, scene_id, op, doc))
