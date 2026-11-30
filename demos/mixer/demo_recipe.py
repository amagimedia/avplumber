"""Expand weighted source and layout choices into reproducible demo scenes."""

import math
import random

from pyplumber.mixer.gui.storage import write_atomic as write_atomic


LAYOUTS = ("fullscreen", "grid_2", "grid_4", "grid_8", "grid_16", "grid_32", "grid_64",
           "pip", "random", "alpha_overlay")
# Browser window of each downstream-key page under dsk/, keyed over the finished program in
# this order. The browser service exports only allowlisted sizes (DMA_BROWSER_ALLOWED_DIMS),
# so these are fixed; keep that list in step.
DSK_WINDOWS = {"lower_third": (1016, 172), "ticker": (1920, 80), "bug_left": (152, 152), "bug_right": (304, 152)}
DSK_PAGES = tuple(DSK_WINDOWS)
# Keyed scenes (alpha_overlay): video with one to three upstream keys over it. `share` is the layout's
# weight among a balanced mix's, `keys` how many keys each has, `placement` where they sit (full: each
# over the whole canvas; corners: the first over the whole canvas, the next at a quarter size in the
# top corners; mixed: either, scene after scene) and `sources` what they draw: every source with
# alpha, one kind (browser pages, alpha clips), or a list of "<kind>:<n>" refs.
KEYED_SHARES = {"none": 0, "some": 2, "many": 6}
KEY_PLACEMENTS = ("full", "corners", "mixed")
KEYED_SOURCES = ("all", "browser", "alpha")
MAX_SCENE_KEYS = 3
DEFAULT_KEYED = {"share": "some", "keys": 1, "placement": "full", "sources": "all"}


# Where a Setup key row places its source: the page windows' places (dsk_rects in prepare_demo),
# or the whole canvas, the source fitted into it.
DSK_PLACES = ("full", *DSK_PAGES)
# What a Setup row may name, ``<kind>:<n>``: the n-th of the show's generated sources or flattened
# scenes of a kind, in show order ("browser:2", "alpha:0", "scene:0"); what each kind is called.
REF_KINDS = {"browser": "browser sources", "alpha": "alpha clips", "scene": "flattened scenes"}
# A key row may also name "combo:pages", the selected pages keyed as one flattened scene (a combo)
# instead of one key each. That combo is the only scene Setup flattens, so "scene:0" is it: another
# key of the same combo, one render and one blend more. Generated scenes are opaque full-canvas
# layouts, never keys.
DSK_REF_KINDS = tuple(REF_KINDS)
COMBO_PAGES = "combo:pages"


def validate_dsk(pages, clean_feed, rows=()):
    """The recipe's keys: *pages*, the demo pages each keyed (or, with a combo row, keyed as one);
    *rows*, keys of other alpha sources ({"source": ref, "place": DSK_PLACES, "on": bool})."""
    if (not isinstance(pages, list) or len(set(pages)) != len(pages)
            or any(page not in DSK_PAGES for page in pages)):
        raise ValueError(f"dsk must list distinct pages from {', '.join(DSK_PAGES)}")
    if not isinstance(rows, (list, tuple)) or len(rows) > 16:
        raise ValueError("dsk_keys must be a list of at most 16 key rows")
    for i, row in enumerate(rows):
        kind, _, number = row.get("source", "").partition(":") if isinstance(row, dict) else ("", "", "")
        if (not isinstance(row, dict) or set(row) - {"source", "place", "on"} or not isinstance(row.get("on", False), bool)
                or row.get("place", "full") not in DSK_PLACES
                or not (row.get("source") == COMBO_PAGES or kind in DSK_REF_KINDS and number.isdecimal())):
            raise ValueError(f"dsk_keys[{i}] must be {{source: {' | '.join(f'{k}:<n>' for k in DSK_REF_KINDS)} | "
                             f"{COMBO_PAGES}, place: {' | '.join(DSK_PLACES)}, on: bool}}")
    combos = sum(row["source"] == COMBO_PAGES for row in rows)
    if combos > 1 or combos and not pages:
        raise ValueError(f"{COMBO_PAGES} combines the selected dsk pages into one key: once, with pages selected")
    if not combos and any(row["source"].startswith("scene:") for row in rows):
        raise ValueError(f"scene:<n> keys a flattened scene; the only one Setup makes is the pages combo ({COMBO_PAGES})")
    if not isinstance(clean_feed, bool) or clean_feed and not pages and not rows:
        raise ValueError("clean_feed must be a boolean and needs at least one key")


# What the Setup page calls the n-th source of a kind a key row names, counted from 1.
REF_LABELS = {"browser": "Browser", "alpha": "Alpha clip"}


def missing_refs(refs, have):
    """The refs (``<kind>:<n>``) of *refs* past the *have*[kind] sources the show has of their kind."""
    return [ref for ref in refs if int(ref.partition(":")[2]) >= have[ref.partition(":")[0]]]


def check_key_sources(rows, have):
    """Refuses key *rows* (validate_dsk's) naming a browser source or alpha clip past the show's
    *have* ({"browser": n, "alpha": n}), with the reason the Setup page gives."""
    missing = missing_refs([row["source"] for row in rows if row["source"].partition(":")[0] in REF_LABELS], have)
    if missing:
        names = ", ".join(f"{REF_LABELS[kind]} {int(n) + 1}" for kind, _, n in (ref.partition(":") for ref in missing))
        raise ValueError(f"A key uses {names}, which this setup does not have: add the source or remove the key")


def resolve_ref(ref, named):
    """The id a Setup row's *ref* (``<kind>:<n>``) stands for: the n-th of *named*[kind], the ids of
    the show's sources or scenes of each kind the row may name, in show order."""
    kind, _, number = ref.partition(":") if isinstance(ref, str) else ("", "", "")
    if kind not in named:
        raise ValueError(f"{ref!r} names none of the show's {' or '.join(REF_KINDS[k] for k in named)}")
    ids, what = named[kind], REF_KINDS[kind]
    if not number.isdecimal() or int(number) >= len(ids):
        raise ValueError(f"{ref!r} is not one of the show's {len(ids)} {what} ({kind}:0 to {kind}:{len(ids) - 1})"
                         if ids else f"{ref!r}: the show has no {what}")
    return ids[int(number)]


def generated(source_ids, kind):
    """The generated sources of *kind* ("browser", "alpha") among *source_ids*: prepare_demo names them <kind>_<n>."""
    return [sid for sid in source_ids if sid.startswith(f"{kind}_")]


def dsk_ref_source(ref, source_ids, flattened=()):
    """The source id a key row's *ref* names: among *source_ids* for "browser:<n>" and "alpha:<n>",
    among the show's *flattened* scene ids for "scene:<n>"."""
    return resolve_ref(ref, {"browser": generated(source_ids, "browser"), "alpha": generated(source_ids, "alpha"),
                             "scene": list(flattened)})



def validate_keyed(keyed):
    """A keyed_scenes setting (DEFAULT_KEYED's keys); raises ValueError naming what is wrong."""
    if not isinstance(keyed, dict) or set(keyed) != set(DEFAULT_KEYED):
        raise ValueError(f"keyed_scenes must have {', '.join(DEFAULT_KEYED)}")
    if keyed["share"] not in KEYED_SHARES or keyed["placement"] not in KEY_PLACEMENTS:
        raise ValueError(f"keyed_scenes: share is one of {', '.join(KEYED_SHARES)}, placement one of {', '.join(KEY_PLACEMENTS)}")
    if type(keyed["keys"]) is not int or not 1 <= keyed["keys"] <= MAX_SCENE_KEYS:
        raise ValueError(f"keyed_scenes: keys must be 1 to {MAX_SCENE_KEYS}")
    refs = keyed["sources"]
    if refs not in KEYED_SOURCES and not (isinstance(refs, list) and refs and all(
            isinstance(r, str) and r.partition(":")[0] in KEYED_SOURCES[1:] and r.partition(":")[2].isdecimal() for r in refs)):
        raise ValueError(f"keyed_scenes: sources is one of {', '.join(KEYED_SOURCES)} or a list of browser:<n> and alpha:<n>")


def key_sources(sources, choice):
    """The ids of *sources* a keyed scene may draw for the setting *choice* (validate_keyed): a kind
    takes every source of it, a ref "<kind>:<n>" the n-th (resolve_ref, as a key row's)."""
    kinds = {"browser": [s["id"] for s in sources if s["kind"] == "browser"],
             "alpha": [s["id"] for s in sources if s.get("alpha")]}
    if choice == "all":
        return [s["id"] for s in sources if s["kind"] == "browser" or s.get("alpha")]
    if isinstance(choice, str):
        return kinds[choice]
    return [resolve_ref(ref, kinds) for ref in choice]


def allocate(total, weights):
    """Largest remainder allocation; ties follow recipe order."""
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("total must be a positive integer")
    if not weights or any(isinstance(w, bool) or not isinstance(w, (int, float)) or
                          not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("weights must be finite non-negative numbers")
    scale = max(weights)
    if not scale:
        raise ValueError("at least one weight must be positive")
    normalized = [w / scale for w in weights]
    quotas = [total * w / sum(normalized) for w in normalized]
    counts = [math.floor(q) for q in quotas]
    order = sorted(range(len(weights)), key=lambda i: -(quotas[i] - counts[i]))
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return counts


def scenes(sources, width, height, count, weights, seed, alpha_background=None, keyed=None):
    unknown = set(weights) - set(LAYOUTS)
    if unknown:
        raise ValueError(f"unknown layouts: {sorted(unknown)}")
    counts = allocate(count, list(weights.values()))
    rng = random.Random(seed)
    ids = [s["id"] for s in sources]
    # What an overlay can be: any source with alpha, a browser page or an alpha clip
    # (config.Source.has_alpha), or those *keyed* names; what it lies over: a source without.
    def has_alpha(source):
        return source["kind"] == "browser" or bool(source.get("alpha"))
    keyed = {**DEFAULT_KEYED, **(keyed or {})}
    validate_keyed(keyed)
    overlays = key_sources(sources, keyed["sources"])
    videos = [s["id"] for s in sources if not has_alpha(s)]
    if alpha_background is not None and alpha_background not in videos:
        raise ValueError("alpha_background must name an allocated video source")
    result = []

    def item(source, x=0, y=0, w=width, h=height, blend=False, scale_filter="", item_id=""):
        # A page blends by default; one that lies over nothing (a cell, a full screen) is drawn
        # opaque, which looks the same over black, takes the hardware-filtered path and is no key.
        opaque = not blend and by_id[source]["kind"] == "browser"
        # Every item that blends is a key of its scene, and mixer.item switches a key by its id: an
        # alpha clip in a cell or a box, which blends by default, is named after its source (each
        # source is in a scene once), or the page would list it as a key it cannot switch.
        if not item_id and not opaque and (blend or has_alpha(by_id[source])):
            item_id = source
        return {**({"id": item_id} if item_id else {}), "source": source, "dst": {"x": x, "y": y, "w": w, "h": h},
                "fit": "contain", **({"blend": True} if blend else {"blend": False} if opaque else {}),
                **({"filter": scale_filter} if scale_filter else {})}

    by_id = {s["id"]: s for s in sources}

    def random_box(source, minimum, maximum):
        """A box over the scene's background: a source with alpha blends, or a page (a panel on a
        transparent body) would cover the layers beneath with black around its graphic."""
        fraction = rng.uniform(minimum, maximum)
        w, h = max(2, int(width * fraction) & ~1), max(2, int(height * fraction) & ~1)
        return item(source, rng.randrange((width - w) // 2 + 1) * 2,
                    rng.randrange((height - h) // 2 + 1) * 2, w, h, blend=has_alpha(by_id[source]))

    def key_items(index):
        """The upstream keys of the keyed scene *index*, named key1.. for mixer.item, blending
        explicitly; overlays taken in turn across scenes and keys."""
        corners = keyed["placement"] == "corners" or keyed["placement"] == "mixed" and index % 2
        qw, qh = width // 4 & ~1, height // 4 & ~1
        boxes = [(0, 0, width, height), (width - qw - (width // 40 & ~1), height // 40 & ~1, qw, qh),
                 (width // 40 & ~1, height // 40 & ~1, qw, qh)]
        return [item(overlays[(index * keyed["keys"] + k) % len(overlays)], *(boxes[k] if corners else boxes[0]),
                     blend=True, item_id=f"key{k + 1}") for k in range(keyed["keys"])]

    for layout, amount in zip(weights, counts):
        if amount and layout == "alpha_overlay" and not (overlays and videos):
            raise ValueError("alpha_overlay requires at least one allocated source with alpha (a browser page "
                             "or an alpha clip, of the keyed_scenes sources) and one video source")
        for _ in range(amount):
            # Rotation visits the whole source pool even with only small layouts.
            offset = len(result) % len(ids)
            selected = ids[offset:] + ids[:offset]
            if layout == "fullscreen":
                items = [item(selected[0])]
            elif layout.startswith("grid_"):
                capacity = int(layout.removeprefix("grid_"))
                columns = {2: 2, 4: 2, 8: 4, 16: 4, 32: 8, 64: 8}[capacity]
                rows = capacity // columns
                if height > width:
                    columns, rows = rows, columns
                xs = [(width * c // columns) & ~1 for c in range(columns + 1)]
                ys = [(height * r // rows) & ~1 for r in range(rows + 1)]
                # A grid shrinks each source up to 8:1, which aliases thin strokes and text under
                # bilinear. Area averages the whole footprint at any shrink (one bilinear tap at 2:1
                # or when enlarging); at 4:1 it is also cheaper than 8-sample multisample.
                items = [item(sid, xs[i % columns], ys[i // columns],
                              xs[i % columns + 1] - xs[i % columns],
                              ys[i // columns + 1] - ys[i // columns], scale_filter="area")
                         for i, sid in enumerate(selected[:capacity])]
            elif layout == "alpha_overlay":
                # Cycle backgrounds so a small test covers SDR and HDR inputs.
                index = len(result)
                background = alpha_background or videos[index % len(videos)]
                items = [item(background), *key_items(index)]
            else:
                # The background is always present; later entries draw on top.
                rng.shuffle(selected)
                maximum = min(len(selected), 4 if layout == "pip" else 8)
                n = rng.randint(min(2, maximum), maximum)
                bounds = (0.22, 0.36) if layout == "pip" else (0.25, 0.70)
                items = [item(selected[0])] + [random_box(sid, *bounds) for sid in selected[1:n]]
            result.append({"id": f"{layout}_{len(result):03d}", "items": items})
    return result
