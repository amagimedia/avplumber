"""Scene edits while the show runs: ``mixer.scene_edit`` and its status, ``mixer.scene_edit_options``
and ``mixer.flatten``.

An edit is one change of one scene (scene_edits.apply_op): Flatten on or off, an item added (another
scene, inline or flattened as its own Flatten says, or a source with alpha of the show: an upstream
key) or removed. Each applies to the running show, nothing on air interrupted, or is refused with
the reason and changes nothing:

1. Plan (in the command, nothing sent): the show document with the edit is parsed again with the
   running show's flatten slots (config.parse ``slots``) and once as a restart would take it; what
   the graph was built with must hold it (pads per source, a free flatten slot fed what a newly
   flattened scene draws, layer budgets, every AUX bus's current layout, a flattened scene's size
   unchanged). The scene tables and flatten layers that change are the difference of the two shows.
2. Apply (a worker thread, so nothing waits on node creation): start a newly flattened scene's node
   on its slot, send flatten nodes their new layers, redefine the changed scenes (``mixer.scene``),
   recompose those on the scene slots (mixer_selector ``recompose``: the program slot switches at
   the first tick its new inputs are warm, the PVW slot loads again), resend every AUX bus's
   layouts, and rebind what describes the show (scene items, keys, settings).
3. Converge: Program decides (the recompose lands, or a take supersedes it); flatten nodes draw the
   new layers; AUX buses follow on their own frame boundary and only warn. Then a slot whose scene
   is no longer flattened is released (its node deleted). A failure undoes every step in reverse.

Program, Preview and each AUX output switch at their own frame boundary; there is no cross-output
same-frame guarantee (there is none for takes either). One edit at a time.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import config, flatten, scene_edits, scene_refs
from .aux_layout import check_assignments, layout_cells
from .config import ConfigError, MixerConfig

log = logging.getLogger(__name__)

RECOMPOSE_TIMEOUT_MS = 1500   # the program slot keeps its layout if the new inputs are not warm by then
CONVERGE_SEC = 3.0            # what the worker waits for every output to draw the edit
TAKE_RETRY_SEC = 2.0          # a recompose refused because a take involves the scene is tried this long
POLL_SEC = 0.02


@dataclass
class Plan:
    """What one edit changes: the edited show, and the steps from the running one to it."""
    scene: str
    op: Dict[str, Any]
    doc: Dict[str, Any]
    cfg: MixerConfig
    tables: Dict[str, Dict[str, Any]]                 # scene -> its new layers (changed only)
    start: List[int] = field(default_factory=list)    # flatten slots whose node starts
    release: List[int] = field(default_factory=list)  # flatten slots freed once nothing draws them
    layers: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)   # flattened scene -> new layers

    @property
    def changes(self) -> bool:
        return bool(self.tables or self.start or self.release or self.layers)


def _refuse(text: str):
    raise ConfigError(text)


class LiveScenes:
    """The running show's scene structure, and the one writer of it while the show runs."""

    def __init__(self, avp, mixer, cfg: MixerConfig, *, items, aux=None, keyer=None,
                 on_commit: Optional[Callable[[MixerConfig], None]] = None):
        if cfg.document is None:
            raise ValueError("live scene edits need the show's document (config.parse keeps it)")
        self.avp, self.mixer, self.items, self.aux, self.keyer = avp, mixer, items, aux, keyer
        self.on_commit = on_commit
        self.cfg, self.doc = cfg, cfg.document
        # What the graph was built with, fixed while the show runs.
        self.pads = {s.id: n for s, n in ((s, cfg.alias_counts[s.id]) for s in cfg.declared_sources)}
        self.tables = self._tables(cfg)
        self.flat = self._flat_layers(cfg)
        self.lock = threading.Lock()          # one edit at a time
        self.worker: Optional[threading.Thread] = None
        self.status_lock = threading.Lock()
        self.revision = 0                     # edits applied
        self.edit_id = 0
        self.last: Optional[Dict[str, Any]] = None
        self.owned = False

    # --- the show's tables -----------------------------------------------------------------

    @staticmethod
    def _tables(cfg: MixerConfig) -> Dict[str, Dict[str, Any]]:
        show = scene_refs.of(cfg)
        return {scene.id: scene_refs.scene_layers(show, scene) for scene in cfg.scenes}

    @staticmethod
    def _flat_layers(cfg: MixerConfig) -> Dict[str, List[Dict[str, Any]]]:
        return {f.id: flatten.flat_layers(cfg, f) for f in cfg.flattened if f.built}

    def _sized(self, cfg: MixerConfig) -> MixerConfig:
        """*cfg* with the running show's probed source sizes (the sources never change in an edit)."""
        known = {s.id: s for s in self.cfg.declared_sources}
        from dataclasses import replace
        return replace(cfg, sources=tuple(known.get(s.id, s) if s.kind != "scene" else s for s in cfg.sources))

    def _pooled(self, scene_id: str) -> bool:
        """Whether the show names *scene_id* among the keyer's sources (dsk.sources), which keeps it flattened."""
        named = (self.doc.get("dsk") or {}).get("sources")
        return isinstance(named, list) and scene_id in named

    def _keyed(self, scene_id: str) -> List[str]:
        """The downstream keys that draw *scene_id* now, by id."""
        keys = [k.id for k in self.cfg.dsk_keys if k.source == scene_id]
        if self.keyer is not None:
            keys += [key for key, item in self.keyer.items.items() if item.source == scene_id and key not in keys]
        return keys

    # --- 1. plan ---------------------------------------------------------------------------

    def plan(self, scene_id: str, op: Dict[str, Any]) -> Plan:
        """The steps of *op* on scene *scene_id*, or ConfigError with the reason it cannot be live."""
        old = self.cfg
        if not any(s.id == scene_id for s in old.scenes):
            _refuse(f"unknown scene '{scene_id}'")
        if op.get("flatten") is False:
            keys = self._keyed(scene_id)
            if keys:
                _refuse(f"scene '{scene_id}' stays flattened: downstream key{'s' if len(keys) > 1 else ''} "
                        f"{', '.join(keys)} draw{'' if len(keys) > 1 else 's'} it")
            if self._pooled(scene_id):
                _refuse(f"scene '{scene_id}' stays flattened: the keyer's sources (dsk.sources) name it")
        if "add" in op and isinstance(op["add"], dict):
            source = op["add"].get("source")
            if old.source_or_none(source) is None and not any(s.id == source for s in old.scenes):
                _refuse(f"'{source}' is not a source or scene of this show")
            known = old.source_or_none(source)
            if known is not None and known.kind != "scene" and not known.has_alpha:
                _refuse(f"'{source}' has no alpha: a key needs a browser page, an alpha clip or another source with alpha")
        try:
            doc = scene_edits.edited(self.doc, scene_id, op)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
        cfg = self._sized(config.parse(doc, slots=old.flatten_slots))
        config.parse(doc)   # a restart takes the same show
        counts = cfg.alias_counts
        for source in cfg.declared_sources:
            if counts[source.id] > self.pads[source.id]:
                _refuse(f"a scene would draw '{source.id}' {counts[source.id]} times; the show was built with "
                        f"{self.pads[source.id]} pad{'s' if self.pads[source.id] > 1 else ''} for it (one per use in one "
                        "scene), fixed while it runs")
        for k, slot in enumerate(cfg.flatten_slots):
            if slot.scene and counts[slot.scene] > slot.aliases:
                _refuse(f"a scene would draw flattened scene '{slot.scene}' {counts[slot.scene]} times; its flatten slot "
                        f"has {slot.aliases} pad{'s' if slot.aliases > 1 else ''}, fixed while the show runs")
        before = {f.id: f for f in old.flattened if f.built}
        for f in cfg.flattened:
            was = before.get(f.id)
            if f.built and was is not None and ((f.width, f.height, f.origin) != (was.width, was.height, was.origin)):
                _refuse(f"flattened scene '{f.id}' would change its size ({was.width}x{was.height} at {list(was.origin)} to "
                        f"{f.width}x{f.height} at {list(f.origin)}), which its node keeps while the show runs: give the "
                        "scene a size, or add within its bounds")
        tables = self._tables(cfg)
        for scene_id_, layers in tables.items():
            if len(layers) > cfg.max_compositor_layers:
                _refuse(f"scene '{scene_id_}' would draw {len(layers)} layers; max_compositor_layers is {cfg.max_compositor_layers}")
        for bus in self.aux or ():
            cells = layout_cells(cfg, bus.layout, bus.layout.get("page", 0))
            try:
                check_assignments(cfg, cells, bus.scenes, bus.bus.max_layers)
            except ConfigError as exc:
                _refuse(f"AUX {bus.bus.id}: {exc}")
        plan = Plan(scene_id, op, doc, cfg, {s: t for s, t in tables.items() if t != self.tables.get(s)})
        flat = self._flat_layers(cfg)
        for f in cfg.flattened:
            if f.built and len(flat[f.id]) > cfg.max_compositor_layers:
                _refuse(f"flattened scene '{f.id}' would draw {len(flat[f.id])} layers; its node has room for "
                        f"{cfg.max_compositor_layers}")
        for k, (was, now) in enumerate(zip(old.flatten_slots, cfg.flatten_slots)):
            if now.scene and now.scene != was.scene:
                plan.start.append(k)
            elif was.scene and not now.scene:
                plan.release.append(k)
            elif now.scene and flat[now.scene] != self.flat.get(now.scene):
                plan.layers[now.scene] = flat[now.scene]
        return plan

    # --- 2. apply --------------------------------------------------------------------------

    def edit(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """``mixer.scene_edit {"scene", "flatten" | "add" | "remove", "dry_run"?}``: plans the edit at
        once (a refusal is this command's error, nothing changed) and applies it on a worker thread;
        answers {"edit", "state": "applying" | "applied"}. mixer.scene_edit_status says how it ended."""
        if not isinstance(request, dict) or not isinstance(request.get("scene"), str):
            _refuse("mixer.scene_edit needs a scene and one of flatten, add or remove")
        op = {k: request[k] for k in ("flatten", "add", "remove") if k in request}
        if len(op) != 1:
            _refuse("mixer.scene_edit needs one of flatten, add or remove")
        if not self.lock.acquire(blocking=False):
            _refuse("another scene edit is being applied; try again when it lands")
        try:
            if self.worker is not None and self.worker.is_alive():
                _refuse("another scene edit is being applied; try again when it lands")
            plan = self.plan(request["scene"], op)
            self._check_take(plan)
            if request.get("dry_run"):
                return {"scene": plan.scene, "dry_run": True, "changes": plan.changes}
            with self.status_lock:
                self.edit_id += 1
                edit_id = self.edit_id
                self.last = {"edit": edit_id, "scene": plan.scene, "op": op, "state": "applying", "error": "",
                             "warnings": [], "started": time.time()}
            self.worker = threading.Thread(target=self._run, args=(plan, edit_id), name="scene_edit", daemon=True)
            self.worker.start()
            return {"edit": edit_id, "scene": plan.scene, "state": "applying"}
        finally:
            self.lock.release()

    def _check_take(self, plan: Plan) -> None:
        """Refuses an edit that redefines the scene a running take brings to Program: the take
        loaded that scene as it was, and mixer.scene refuses it until the take lands. A take
        starting after this check fails the edit instead (define_scene raises), undone."""
        taking = self.items.on_air().get("taking", "")
        if taking in plan.tables:
            _refuse(f"scene '{taking}' is being taken"
                    + ("" if taking == plan.scene else f" and draws '{plan.scene}'")
                    + "; edit it again when the take lands")

    def _finish(self, edit_id: int, state: str, error: str = "", warnings: Tuple[str, ...] = ()) -> None:
        with self.status_lock:
            if self.last and self.last["edit"] == edit_id:
                self.last.update(state=state, error=error, warnings=list(warnings), finished=time.time())
            if state == "applied":
                self.revision += 1
        (log.info if state == "applied" else log.warning)("scene edit %d %s%s", edit_id, state, f": {error}" if error else "")

    def _run(self, plan: Plan, edit_id: int) -> None:
        old_cfg, old_doc, old_tables, old_flat = self.cfg, self.doc, self.tables, self.flat
        started: List[int] = []
        layered: List[str] = []
        defined: List[str] = []
        committed = False
        try:
            for k in plan.start:
                flatten.start_flatten(self.mixer, plan.cfg, k)
                started.append(k)
            if started:   # its items' commanded state; only the new nodes: a fade drawing elsewhere goes on
                self.items.set({"resync": True, "nodes": [self.mixer.flatten_slot_node(k) for k in started]})
            revision = f"edit{edit_id}"
            for name, layers in plan.layers.items():
                self.mixer.set_flattened_layers(name, layers, revision)
                layered.append(name)
            if plan.tables:
                self._own_definitions()
                for name, layers in plan.tables.items():
                    self.mixer.define_scene(name, layers)
                    defined.append(name)
                recompose = self._recompose(list(plan.tables))
            else:
                recompose = None
            self._commit(plan.cfg, plan.doc, self._tables(plan.cfg) if plan.tables else old_tables,
                         self._flat_layers(plan.cfg))
            committed = True
            warnings = self._converge(plan, recompose, revision)
            for k in plan.release:
                self.mixer.release_flatten_slot(k)
            self._finish(edit_id, "applied", warnings=warnings)
        except Exception as exc:   # undone in reverse: what is on air stays as it was
            log.exception("scene edit %d failed; undoing it", edit_id)
            try:
                if defined:
                    for name in defined:
                        try:   # refused when a take of it began meanwhile; the other steps go on
                            self.mixer.define_scene(name, old_tables[name])
                        except Exception:
                            log.exception("scene edit %d: scene '%s' keeps the edit", edit_id, name)
                    self._recompose(defined, wait=False)
                for name in layered:
                    self.mixer.set_flattened_layers(name, old_flat[name], f"undo{edit_id}")
                if committed:
                    self._commit(old_cfg, old_doc, old_tables, old_flat)
                for k in started:
                    self.mixer.release_flatten_slot(k)
            except Exception:
                log.exception("scene edit %d: undoing it failed", edit_id)
            self._finish(edit_id, "failed", str(exc))

    def _own_definitions(self) -> None:
        """Keep mixer.scene open on a show with AUX buses: this module resends their layouts."""
        if not self.owned:
            self.avp.executeCommandsFromString(f"node.object.set {self.mixer._n('out_sel')} scene_definitions "
                                               + json.dumps({"owned": True}))
            self.owned = True

    def _recompose(self, scenes: List[str], wait: bool = True) -> Optional[int]:
        """Ask the scene slots to draw *scenes*' new definitions; the recompose id to follow when
        the program scene is among them, else None. A take involving one is waited out briefly."""
        selector = self.mixer._n("out_sel")
        command = f"node.object.set {selector} recompose " + json.dumps({"scenes": scenes, "timeout_ms": RECOMPOSE_TIMEOUT_MS})
        deadline = time.monotonic() + TAKE_RETRY_SEC
        while True:
            before = self.avp.node(selector).getObject("scenes")
            recompose = before.get("recompose", {}).get("id", 0) + 1
            # executeCommandsFromString only logs a refused command: the program slot took the edit
            # when the recompose id moved on. Asked again, a take that landed meanwhile is seen.
            self.avp.executeCommandsFromString(command)
            if before.get("pgm_scene") not in scenes:
                return None
            if self.avp.node(selector).getObject("scenes").get("recompose", {}).get("id", 0) >= recompose:
                return recompose
            if not wait:   # an undo goes on with its other steps
                log.error("the program slot refused to draw %s again; the mixer log names why", before["pgm_scene"])
                return None
            if time.monotonic() >= deadline:
                raise ConfigError("the program slot refused the edit; the mixer log names why")
            time.sleep(0.05)

    def _commit(self, cfg: MixerConfig, doc: Dict[str, Any], tables, flat) -> None:
        """What describes the show follows the edit: scene items, keys, AUX layouts, settings."""
        self.cfg, self.doc, self.tables, self.flat = cfg, doc, tables, flat
        self.items.rebind(cfg)
        if self.keyer is not None:
            self.keyer.rebind(cfg)
        for bus in self.aux or ():
            bus.rebind(cfg)
        if self.on_commit is not None:
            self.on_commit(cfg)

    def _converge(self, plan: Plan, recompose: Optional[int], revision: str) -> List[str]:
        """Waits until what is on air draws the edit: the program slot's recompose lands (or a take
        supersedes it), flatten nodes draw their new layers; AUX buses only warn. Raises on a failure."""
        deadline = time.monotonic() + CONVERGE_SEC
        selector = self.mixer._n("out_sel")
        pending_flat = set(plan.layers)
        while recompose is not None:
            state = self.avp.node(selector).getObject("scenes").get("recompose", {})
            if state.get("id", 0) >= recompose and state.get("state") != "pending":
                if state.get("id") == recompose and state.get("state") == "failed":
                    raise ConfigError(f"program kept the scene as it was: {state.get('error') or 'its new inputs sent nothing'}")
                break
            if time.monotonic() > deadline:
                raise ConfigError("program did not draw the edited scene in time")
            time.sleep(POLL_SEC)
        while pending_flat:
            for name in list(pending_flat):
                status = self._node_status(self.mixer.flatten_node(name))
                if status.get("composition_revision") == revision and not status.get("composition_pending"):
                    pending_flat.discard(name)
                elif status.get("composition_error"):
                    raise ConfigError(f"flattened scene '{name}': {status['composition_error']}")
                elif (status.get("flatten") or {}).get("idle"):
                    pending_flat.discard(name)   # nothing draws it: it takes the layers when it next renders
            if pending_flat and time.monotonic() > deadline:
                raise ConfigError(f"flattened scene{'s' if len(pending_flat) > 1 else ''} {', '.join(sorted(pending_flat))} "
                                  "did not draw the edit in time")
            if pending_flat:
                time.sleep(POLL_SEC)
        warnings: List[str] = []
        buses = {bus.bus.id: bus for bus in self.aux or ()}
        while buses:
            for bus_id, bus in list(buses.items()):
                status = self._node_status(bus.node_name)
                if status.get("composition_revision") == bus.revision and not status.get("composition_pending"):
                    del buses[bus_id]
                elif status.get("composition_error"):
                    warnings.append(f"AUX {bus_id}: {status['composition_error']}")
                    del buses[bus_id]
            if buses and time.monotonic() > deadline:
                warnings += [f"AUX {bus_id} has not drawn the edit yet; it follows when it can" for bus_id in buses]
                break
            if buses:
                time.sleep(POLL_SEC)
        return warnings

    def _node_status(self, node: str) -> Dict[str, Any]:
        try:
            return self.avp.node(node).getObject("status") or {}
        except Exception:
            return {}

    # --- what the Scene card may offer ---------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """``mixer.scene_edit_status`` (polled): the edits applied and the last one's outcome."""
        with self.status_lock:
            return {"revision": self.revision, "busy": bool(self.worker and self.worker.is_alive()),
                    "last": dict(self.last) if self.last else None,
                    "slots": {"total": len(self.cfg.flatten_slots), "free": sum(not s.scene for s in self.cfg.flatten_slots)}}

    def options(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """``mixer.scene_edit_options {"scene", "place"?, "box"?}``: what the Scene card may offer for
        the scene, each with the reason when it may not, from the running show without parsing it
        again (cheap: the card asks when it opens). An edit's own plan has the last word."""
        cfg, scene_id = self.cfg, request.get("scene")
        scenes = {s.id: s for s in cfg.scenes}
        if scene_id not in scenes:
            _refuse(f"unknown scene '{scene_id}'")
        show = scene_refs.of(cfg)
        declared = {s.id for s in cfg.declared_sources}
        uses = {s.id: [i.source for i in s.items if i.source in scenes and i.source not in declared] for s in cfg.scenes}
        flattened = {s.id for s in cfg.scenes if s.flatten}
        built = {f.id for f in cfg.flattened if f.built}
        free = [k for k, slot in enumerate(cfg.flatten_slots) if not slot.scene]
        leaves = {}

        def leaf_sources(sid):
            if sid not in leaves:
                leaves[sid] = scene_refs.leaf_sources(show, scenes[sid])
            return leaves[sid]

        def slot_for(sid, members):
            return any(set(members) <= set(cfg.flatten_slots[k].inputs) for k in free)

        def flat_members(sid):   # what flattening it would subscribe its slot to
            return leaf_sources(sid)

        def nesting(new_uses, new_flat):
            try:
                scene_refs.check(new_uses, new_flat, max_depth=cfg.scene_max_depth)
                return ""
            except ConfigError as exc:
                return str(exc)

        # The scenes whose layers include scene_id's (inline), with how many times.
        def inline_times(top, target, seen=()):
            if top == target:
                return 1
            if top in seen:
                return 0
            return sum(inline_times(i.source, target, (*seen, top)) for i in scenes[top].items
                       if i.source in scenes and i.source not in built)
        affected = {sid: n for sid in scenes if (n := inline_times(sid, scene_id))}
        counts = {sid: Counter(leaf_sources(sid)) for sid in affected}

        def pads_why(added: List[str]) -> str:
            for sid, n in affected.items():
                grown = counts[sid] + Counter({s: c * n for s, c in Counter(added).items()})
                for source, total in grown.items():
                    k = cfg.slot_of(source)
                    have = cfg.flatten_slots[k].aliases if k is not None else self.pads.get(source, 1)
                    if total > have:
                        return (f"scene '{sid}' would draw '{source}' {total} times; the show has {have} "
                                f"pad{'s' if have > 1 else ''} for it while it runs")
                if sum(grown.values()) > cfg.max_compositor_layers:
                    return f"scene '{sid}' would draw more than max_compositor_layers ({cfg.max_compositor_layers}) layers"
            return ""

        # A flattened scene (this one or one drawing it inline) takes only what its slot is fed.
        flat_hosts = [sid for sid in affected if sid in built]

        def slot_why(added: List[str]) -> str:
            for sid in flat_hosts:
                inputs = cfg.flatten_slots[cfg.slot_of(sid)].inputs
                missing = [s for s in added if s not in inputs and cfg.source(s).kind != "scene"]
                if missing:
                    return (f"flattened scene '{sid}' cannot take '{missing[0]}' while the show runs: its slot is fed "
                            "every source with alpha and what it drew at start")
            return ""

        candidates = []
        for other in cfg.scenes:
            if other.id == scene_id:
                continue
            why = nesting({**uses, scene_id: [*uses[scene_id], other.id]}, flattened)
            if not why and other.flatten and other.id not in built:
                members = flat_members(other.id)
                if not free:
                    why = f"'{other.id}' is flattened and would need a flatten slot; all {len(cfg.flatten_slots)} are taken"
                elif not slot_for(other.id, members):
                    why = f"'{other.id}' is flattened and draws a source no free flatten slot takes while the show runs"
            added = [other.id] if other.flatten else leaf_sources(other.id)
            why = why or pads_why(added) or slot_why([] if other.flatten else added)
            candidates.append({"source": other.id, "group": "scene", "label": other.label or other.id,
                               "flattened": other.flatten, "ok": not why, "why": why})
        for source in cfg.declared_sources:
            if not source.has_alpha:
                continue
            why = pads_why([source.id]) or slot_why([source.id])
            candidates.append({"source": source.id, "group": "alpha", "label": source.id, "kind": source.kind,
                               "alpha_label": source.alpha_label, "ok": not why, "why": why})
        # Flatten
        scene = scenes[scene_id]
        keys = self._keyed(scene_id)
        referenced = any(scene_id in u for u in uses.values()) or any(
            i.source == scene_id for s in cfg.scenes for i in s.items) or bool(keys) or self._pooled(scene_id)
        if scene.flatten:
            why = (f"locked on: downstream key{'s' if len(keys) > 1 else ''} {', '.join(keys)} draw{'' if len(keys) > 1 else 's'} it"
                   if keys else "locked on: the keyer's sources (dsk.sources) name it" if self._pooled(scene_id) else "")
        else:
            why = nesting(uses, flattened | {scene_id})
            if not why and any(l.layer.get("debug") for l in scene_refs.expand(show, scene, sized=False)):
                why = "an item with debug needs a scene slot's overlay; a flattened scene has none"
            if not why and referenced:
                if not free:
                    why = f"used by another scene: flattening it needs a flatten slot, and all {len(cfg.flatten_slots)} are taken"
                elif not slot_for(scene_id, flat_members(scene_id)):
                    why = ("it draws a source no free flatten slot takes while the show runs (slots are fed the sources "
                           "with alpha and what scenes flattened at start draw)")
        # Every item in draw order; one with an id may be removed (the last one stays).
        items = [{"id": item.id, "source": item.source, "on": item.on, "blend": item.blend,
                  "ok": bool(item.id) and len(scene.items) > 1,
                  "why": "" if item.id and len(scene.items) > 1 else "a scene draws at least one item" if item.id
                  else "an item without an id is the show's own: Setup changes it"}
                 for item in scene.items]
        return {"scene": scene_id, "busy": bool(self.worker and self.worker.is_alive()),
                "flatten": {"on": scene.flatten, "ok": not why, "why": why, "used": referenced},
                "candidates": candidates, "items": items,
                "places": [*scene_edits.PLACES, scene_edits.CUSTOM],
                "canvas": {"width": cfg.canvas_w, "height": cfg.canvas_h},
                "slots": {"total": len(cfg.flatten_slots), "free": len(free)}}

    def switch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """``mixer.flatten {"scene", "flatten"?}``: the scene's flatten, set live as a scene edit."""
        scene = next((s for s in self.cfg.scenes if s.id == request.get("scene")), None)
        if scene is None or not isinstance(request.get("flatten", scene.flatten), bool):
            _refuse("mixer.flatten needs a known scene and a boolean flatten")
        if request.get("flatten", scene.flatten) == scene.flatten:
            return {"scene": scene.id, "flatten": scene.flatten}
        return {**self.edit({"scene": scene.id, "flatten": request["flatten"]}), "flatten": request["flatten"]}


def register_live_scene_commands(avp, live: LiveScenes) -> None:
    """``mixer.scene_edit``, ``mixer.flatten``; ``mixer.scene_edit_status`` and
    ``mixer.scene_edit_options``, polled, are not logged."""
    avp.registerControlCommand("mixer.scene_edit", lambda arg: json.dumps(live.edit(json.loads(arg))) + "\n", True)
    avp.registerControlCommand("mixer.scene_edit_status", lambda _arg: json.dumps(live.status()) + "\n", True, True)
    avp.registerControlCommand("mixer.scene_edit_options", lambda arg: json.dumps(live.options(json.loads(arg))) + "\n",
                               True, True)
    avp.registerControlCommand("mixer.flatten", lambda arg: json.dumps(live.switch(json.loads(arg))) + "\n", True)
