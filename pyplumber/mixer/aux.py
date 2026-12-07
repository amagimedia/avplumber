"""AUX buses sharing the main mixer's ingest, each drawing a layout of cells (aux_layout) that the
operator can switch at runtime, and the one thread that keeps every bus current."""
from __future__ import annotations

import json
import threading
import time
import uuid

from ..node import InternalNode
from .aux_layout import (base_composition, base_sources, check_assignments, count, draws_program, layout_cells,
                         page_count, page_grid, parse_layout, pvw_layouts, pvw_sources)
from .config import ConfigError, rate_number, rate_pair
from .color import Color
from . import thumbnail


# The event loops that mux and send the buses' encoded packets, a bus on the loop of its index:
# microseconds of work per frame and bus, queued for FFmpeg's paced UDP sender, so the buses need no
# two threads each for it. One loop for all of them held an encoder back behind the other buses'
# packets when the host was loaded (output drops on the 192-source show); a few buses share one.
PACKET_LOOPS = 4


def packet_loop(index: int) -> str:
    return f"aux_packets_{index % PACKET_LOOPS}"


class _PvwFollowNode(InternalNode):
    TYPE = "mixer_pvw_follow"


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


class AuxBus:
    """One AUX bus: a compositor over subscribed sources (and the program, last, when one of its
    layouts draws it), then SDR H.264 or HEVC to Janus, or SDR v210 to MXL.

    Mode ``follow`` (default): a ``mixer_pvw_follow`` node (``<prefix>_pvw``) is the only writer of
    the composition. This class computes, for the current layout, every scene's preview layers and
    the base with a new revision, and hands them to the node. Slot assignment, layout switch and
    page turn each send a new base. Registering with the mixer freezes ``mixer.scene``.

    Mode ``external``: the same clocked compositor and outputs, without a follower and without
    registering with the mixer, so runtime ``mixer.scene`` stays allowed. The client sets the
    picture with ``mixer.aux_composition`` (``node.object.set <prefix>_comp composition …``)."""

    def __init__(self, avp, api, mixer, cfg, bus, index: int = 0):
        self.avp, self.api, self.mixer, self.cfg, self.bus, self.index = avp, api, mixer, cfg, bus, index
        self.external = bus.mode == "external"
        self.rendition = bus.renditions[0]
        self.fps = self.rendition.fps
        self.prefix = f"aux_{bus.id}"
        self.group = self.prefix
        self.node_name = f"{self.prefix}_comp"
        self.follower = f"{self.prefix}_pvw"
        self.hwaccel = f"{self.prefix}_gpu"
        # One input per pad: per declared source, then per flatten slot (config.MixerConfig.pad_names).
        self.edges = [f"{self.prefix}_source_{i}" for i in range(cfg.pad_count)]
        # The finished program reaches the bus a frame after the sources it is made of. Matching it
        # back (default_pgm_delay_frames) keeps every other input at the normal latency.
        self.pgm_edge = f"{self.prefix}_pgm" if draws_program(cfg, bus.layouts) else None
        self.pgm_delay_frames = bus.pgm_delay_frames if self.pgm_edge else 0
        self.output_edge = f"{self.prefix}_out"
        self.lock = threading.Lock()
        self.listener, self.error, self.follower_status = None, "", {}
        self.local = False   # shown on its local monitor only, without an encoder
        self.layout, self.scenes = bus.layout, list(bus.scenes)
        # External mode: the composition last handed to the compositor. None while the bus still
        # draws what it was built with, its configured layout and scenes.
        self.composition = None
        self.checked_at = time.monotonic()
        self.revision = uuid.uuid4().hex
        for pad, edge in zip(cfg.pad_names(), self.edges):
            mixer.add_aux_destination(pad, edge)

    @property
    def on_demand(self):
        return self.local and thumbnail.is_thumbnail({"layout": self.layout})

    def inputs(self):
        return [*self.edges, self.pgm_edge] if self.pgm_edge else self.edges

    def cells(self):
        return layout_cells(self.cfg, self.layout, self.layout.get("page", 0))

    def main_latency_ms(self):
        """The main mixer's playout buffer: when a program frame leaves its compositor."""
        return self.mixer.latency_ms

    def latency_ms(self):
        # The bus's own playout buffer, or the main mixer's (50 ms at 60 fps, 1.5 aux ticks at
        # half rate): the sources reach a bus when they reach the program compositors, so the
        # same buffer leaves it the same slack, and its pvw cells can change with the program.
        return self.bus.latency_ms if self.bus.latency_ms is not None else self.main_latency_ms()

    def layout_object(self):
        """The follower's ``layout``: preview layers, base, and AFV source id lists for apply-time emit."""
        cells = self.cells()
        return {"revision": self.revision, "output": self.bus.id,
                "pvw": pvw_layouts(self.cfg, cells),
                "base": base_composition(self.cfg, cells, self.scenes),
                "base_sources": base_sources(self.cfg, cells, self.scenes),
                "pvw_sources": pvw_sources(self.cfg, cells)}

    def build(self, options):
        """The bus's nodes, all in its own group: compositor, follower, conversion, encoder, Janus output."""
        from .janus import JanusVideoConfig, build_janus_output
        fps = self.fps
        frame_ms = 1000 / float(fps)
        latency = self.latency_ms()
        # Playout::setInputOffset's budget: the PGM delay is history the compositor keeps as well.
        if latency + self.pgm_delay_frames * frame_ms > 6 * frame_ms:
            raise ConfigError("main plus aux latency exceeds the six-frame aux history budget")
        # The program frame leaves the main compositor at its deadline, main latency after its
        # pts, and is drawn here pgm_delay_frames aux ticks plus the bus latency after it. That
        # margin carries it through the output chain (pts gate, selectors, keyer, tap) to the bus:
        # below one program frame a pgm cell repeats or runs a tick late on every take.
        floor = 1000 / float(self.cfg.fps)
        if self.pgm_edge and self.pgm_delay_frames * frame_ms + latency - self.main_latency_ms() < floor - 1e-6:
            raise ConfigError(f"aux {self.bus.id}: pgm_delay_frames * aux frame + latency_ms must exceed the main "
                              f"latency_ms ({self.main_latency_ms():g}) by a program frame ({floor:.1f} ms) at least, "
                              f"for the program frame to reach the bus in time")
        r = self.rendition
        monitor_dir = getattr(options, "dmabuf_monitor_dir", "")
        self.local = bool(monitor_dir and getattr(options, "local_aux_previews", False) and r.target == "janus")
        # A local-only atlas has exactly one consumer. A bus feeding an encoder must keep drawing.
        peer_demand = self.node_name if self.on_demand else None
        inputs = self.inputs()
        # The compositor already stamps the canvas colour contract. SDR in the output's storage
        # (NV12; P210 for v210 to MXL) can go straight to the encoder chain without a
        # setparams-only thread and queue.
        storage = "p210le" if self.rendition.codec == "v210" else "nv12"
        needs_conversion = self.cfg.out_color.transfer != "sdr" or self.cfg.working_format != storage
        converted = f"{self.prefix}_sdr" if needs_conversion else self.output_edge
        # Inputs hold 3: the compositor takes frames between ticks and Playout picks each tick by
        # time, so the depth absorbs bunched sources without adding latency.
        for edge in inputs:
            self.avp.edges.planCapacity(edge, 3)
        for edge in [self.output_edge, converted]:
            self.avp.edges.planCapacity(edge, 1)
        initial = self.layout_object()
        # Omit "mixer" in external mode: registering an aux compositor freezes mixer.scene.
        compositor = {
            "name": self.node_name, "src": inputs, "dst": self.output_edge,
            "fps": str(fps), "width": self.rendition.width, "height": self.rendition.height,
            "latency_ms": latency, "warmup_timeout_ms": 250,
            "output_hwaccel": self.hwaccel,
            "aux_mode": True, "subscriptions": inputs,
            "max_layers": self.bus.max_layers,
            **({"peer_demand": peer_demand, "gpu_handoff": False} if peer_demand else {}),
            "group": self.group, "auto_restart": "off", "on_error": "off",
            **({"mixer": self.mixer.name} if not self.external else {}),
            **({"pgm_delay_frames": self.pgm_delay_frames} if self.pgm_delay_frames else {}),
            # Look for frames every few milliseconds instead of waking for each source's frame.
            **({} if self.cfg.aux_input_poll_ms is None else {"input_poll_ms": self.cfg.aux_input_poll_ms}),
            **initial["base"],
        }
        self.avp.addNode(self.mixer.canvas_compositor(compositor, api=self.api), early_create=True)
        if needs_conversion:
            self.avp.addNode(self.api.FilterVideo({
                "name": converted, "src": self.output_edge, "dst": converted,
                "hwaccel": self.hwaccel, "group": self.group, "defer_preliminary_init": True,
                "threads": self.mixer.backend.graph_threads,
                "graph": self.mixer.backend.conversion("sdr", storage, source=self.cfg.out_color,
                                          source_format=self.cfg.working_format, tonemap=r.tonemap or "clip"),
            }))
        if monitor_dir:
            from .dmabuf_outputs import tap_monitor
            converted = tap_monitor(self.avp, self.api, self.mixer.backend, monitor_dir,
                                    "aux_" + self.bus.id, converted, Color.parse("sdr"),
                                    storage, self.group, self.hwaccel, through=not self.local, peer_demand=peer_demand)
        if r.target == "mxl":
            from .application import _build_record_output
            _build_record_output(self.avp, self.api, converted, r, codec=r.codec, enc_format=storage, color={},
                                 prefix=self.prefix, group=self.group, failure_mode="off")
        self.listener = None if self.local or r.target == "mxl" else build_janus_output(
            self.avp, self.api, converted,
            JanusVideoConfig(host=options.janus_host, video_port=r.port,
                             bitrate_kbps=r.bitrate_kbps, ssrc=options.janus_video_ssrc + r.port,
                             rtcp_bind=options.janus_rtcp_bind, rtcp_port=0,
                             **({"keyframe_interval_sec": 1} if thumbnail.is_thumbnail({"layout": self.layout}) else {})),
            fps=rate_pair(fps)[0], fps_den=rate_pair(fps)[1], width=r.width, height=r.height, hwaccel=self.hwaccel, group=self.group,
            codec=r.codec, preset=r.preset, profile=r.profile or ("main" if "hevc" in r.codec else "high"), enc_format="nv12",
            prefix=self.prefix, failure_mode="off", dpb_size=r.dpb_size, edge_capacity=1,
            # Without a conversion the encoder reads the bus compositor's own canvas size and storage.
            source_declares_format=not needs_conversion, packet_loop=packet_loop(self.index),
            hold=True)   # MixerApplication releases every output together once the show has settled
        # Prefer the mixer's copy: build_application clears it when no has_audio sources
        # remain, while a stale options.audio_router_node would still wire an unfed edge.
        router = getattr(self.mixer, "audio_router_node", None)
        if router is None:
            router = getattr(options, "audio_router_node", None)
        if r.audio_port and router:
            from .janus import JanusAudioConfig, build_janus_audio_output
            build_janus_audio_output(
                self.avp, self.api, f"{router}_{self.bus.id}",
                JanusAudioConfig(host=options.janus_host, audio_port=r.audio_port),
                group=self.group, prefix=f"{self.prefix}_audio", failure_mode="off")
        if not self.external:
            self.avp.addNode(_PvwFollowNode({
                "name": self.follower, "mixer": self.mixer.name, "compositor": self.node_name,
                "fps": str(fps), "latency_ms": latency, "main_latency_ms": self.main_latency_ms(),
                "pgm_delay_frames": self.pgm_delay_frames, "align": self.bus.pvw_align,
                "layout": initial, "group": self.group, "auto_restart": "off", "on_error": "off",
            }))

    def start(self):
        self.avp.group(self.group).startNodes()
        if self.listener:   # an MXL output has none
            self.listener.start()

    def stop(self):
        """Stop the RTCP listener. The application stops the group together with all others
        (MixerApplication.stop), and not after a panic."""
        if self.listener:
            self.listener.stop()

    def _status(self, node):
        """*node*'s status, or None while it is unreachable (not created, stopped)."""
        try:
            return self.avp.node(node).getObject("status")
        except Exception as exc:
            if node == self.follower:
                self.follower_status = {"error": str(exc)}
            return None

    def rebind(self, cfg):
        """The show as a live scene edit left it (live_scenes.py): every scene's preview layers and
        the slots' layers again, under a new revision. Its pads are the same (one per declared
        source and flatten slot, fixed at build). Returns the revision sent."""
        with self.lock:
            self.cfg, self.error = cfg, ""
            if self.layout.get("preset") == "source_pages":   # a page may have gone with a flattened scene
                self.layout = {**self.layout, "page": min(self.layout["page"], page_count(cfg) - 1)}
            self._send()
            return self.revision

    def _send(self):
        """The current layout under a new revision to the follower."""
        self.revision = uuid.uuid4().hex
        self._resend()

    def _resend(self):
        """The current layout to the follower. While the follower is unreachable the binding logs
        and drops the command; tick() resends it. External buses have no follower."""
        if self.external:
            return
        self.avp.executeCommandsFromString(
            f"node.object.set {self.follower} layout {json.dumps(self.layout_object())}")

    def _refuse_follow(self, who: str) -> None:
        if self.external:
            raise ConfigError(f"aux {self.bus.id}: {who} needs mode follow "
                              f"(this bus is external; use mixer.aux_composition)")

    def _pages(self):
        """A source_pages layout's page shown, page count and sources shown."""
        if self.layout.get("preset") != "source_pages":
            return {}
        per_page, page = len(page_grid(self.cfg)), self.layout["page"]
        return {"page": page, "pages": page_count(self.cfg), "first": page * per_page + 1, "total": len(self.cfg.sources)}

    def _live(self):
        """What changes while the show runs: the layout on air, its assignments and its pages."""
        return {"layout": self.layout, "scenes": list(self.scenes), "revision": self.revision, **self._pages()}

    def _summary(self):
        """The answer to a change: the live part and the layouts the bus offers, which are the
        show's and never change while it runs (`mixer.aux_layouts` has them for a poller)."""
        return {**self._live(), "layouts": list(self.bus.layouts)}

    def state(self):
        with self.lock:
            status = self._status(self.node_name)
            running, status = status is not None, status or {}
            if not self.external:
                follower = self._status(self.follower)
                if follower is not None:
                    self.follower_status = follower
            sources = self.cfg.sources
            cells = [{**c, "id": sources[c["source"]].id, "kind": sources[c["source"]].kind}
                     if c["role"] == "source" else c for c in self.cells()]
            # Pending until the compositor draws this revision: the follower sets it a wake after
            # the change, and the compositor stages it until its new inputs have frames.
            pending = status.get("composition_pending", False)
            if not self.external:
                pending = pending or status.get("composition_revision") != self.revision
            return {"id": self.bus.id, "error": self.error, "cells": cells, "mode": self.bus.mode,
                    "max_layers": self.bus.max_layers, "canvas": {"w": self.rendition.width, "h": self.rendition.height},
                    "fps": rate_number(self.fps), "latency_ms": self.latency_ms(), "pvw_align": self.bus.pvw_align,
                    "pgm_delay_frames": self.pgm_delay_frames, "follower": self.follower_status,
                    "pvw_scene": self.follower_status.get("pvw_scene", ""), **self._live(), **status,
                    # layout, scenes and cells are what an external bus was built with: its picture
                    # until the first composition, and no longer once this is set.
                    **({"composition": self.composition} if self.external else {}),
                    "running": running, "composition_pending": pending}

    def assign(self, request):
        """Slot assignments: the complete ``scenes`` list as the status reports it, by slot index,
        against ``expected_revision``."""
        with self.lock:
            self._refuse_follow("aux")
            if request.get("expected_revision") != self.revision:
                return {"error": "Assignments changed; refresh before editing", "conflict": True, **self._summary()}
            scenes, cells = request.get("scenes"), self.cells()
            if not count(cells, "slot"):
                raise ConfigError(f"aux {self.bus.id}: the layout has no scene slots")
            if not isinstance(scenes, list) or len(scenes) != len(self.scenes):
                raise ConfigError(f"aux {self.bus.id}: scenes must list all {len(self.scenes)} assignments (null clears one)")
            check_assignments(self.cfg, cells, scenes, self.bus.max_layers)
            self.scenes, self.error = list(scenes), ""
            self._send()
            return self._summary()

    def set_layout(self, request):
        """Switch to ``layout``, validated and within the layer budget; assignments keep their slots."""
        with self.lock:
            self._refuse_follow("aux_layout")
            if self.bus.layout.get("preset") == thumbnail.PRESET:
                raise ConfigError("thumbnail banks have a fixed source mapping")
            layout = parse_layout(self.cfg, request.get("layout"))
            if layout.get("preset") == thumbnail.PRESET:
                raise ConfigError("source_thumbnails requires a dedicated thumbnail bus")
            if not self.pgm_edge and draws_program(self.cfg, [layout]):
                raise ConfigError(f"aux {self.bus.id} has no PGM pad for a pgm cell: neither its layout nor its layouts have one")
            cells = layout_cells(self.cfg, layout, layout.get("page", 0))
            scenes = self.scenes + [None] * (count(cells, "slot") - len(self.scenes))
            check_assignments(self.cfg, cells, scenes, self.bus.max_layers)
            self.layout, self.scenes, self.error = layout, scenes, ""
            self._send()
            return self._summary()

    def turn(self, request):
        """Show a page (``page`` or relative ``step``) of a source_pages layout: the layout's ``page``."""
        with self.lock:
            self._refuse_follow("aux_page")
            if self.layout.get("preset") != "source_pages":
                raise ConfigError(f"aux {self.bus.id} shows no source pages")
            pages = page_count(self.cfg)
            if _integer(request.get("page")) and 0 <= request["page"] < pages:
                page = request["page"]
            elif _integer(request.get("step")):
                page = (self.layout["page"] + request["step"]) % pages
            else:
                raise ConfigError(f"aux_page needs a page from 0 to {pages - 1} or a step")
            self.layout, self.error = {**self.layout, "page": page}, ""
            self._send()
            return self._summary()

    def set_composition(self, request):
        """Write the compositor's ``composition`` object (external mode only). The answer says it
        was handed over: the compositor stages it until its inputs have frames, and the bus's
        state has ``composition_pending`` and ``composition_error`` for what became of it."""
        with self.lock:
            if not self.external:
                raise ConfigError(f"aux {self.bus.id}: aux_composition needs mode external")
            composition = request.get("composition")
            if not isinstance(composition, dict) or "layers" not in composition:
                raise ConfigError(f"aux {self.bus.id}: composition needs a layers list")
            if not isinstance(composition["layers"], list):
                raise ConfigError(f"aux {self.bus.id}: composition.layers must be a list")
            # The binding logs what the compositor refuses and returns, so the two refusals that
            # can be told from here are made here: its setter reads active_inputs unconditionally,
            # and a command to a node that is not running is dropped.
            if "active_inputs" not in composition:
                raise ConfigError(f"aux {self.bus.id}: composition needs active_inputs")
            if self._status(self.node_name) is None:
                raise ConfigError(f"aux {self.bus.id}: its compositor is not running")
            self.avp.executeCommandsFromString(
                f"node.object.set {self.node_name} composition {json.dumps(composition)}")
            self.composition, self.error = composition, ""
            return {"bus": self.bus.id, "node": self.node_name}

    def tick(self, now):
        """One pass of the shared scheduler: once a second, resend the layout to a follower that
        restarted (it holds the one it was built with). Returns the seconds until this bus is due
        again. External buses have nothing to poll."""
        if self.external:
            return 1.0
        with self.lock:
            try:
                if now >= self.checked_at + 1:
                    self.checked_at = now
                    follower = self._status(self.follower)
                    if follower is not None:
                        self.follower_status = follower
                        if follower.get("layout_revision") != self.revision:
                            self._resend()
            except Exception as exc:
                self.error = str(exc)
            return self.checked_at + 1 - now


class AuxBuses:
    """Every AUX bus by id, their control commands, and one thread for all of them that resends
    layouts (AuxBus.tick), however many buses there are."""

    def __init__(self, avp, buses):
        self.avp = avp
        self.buses = {bus.bus.id: bus for bus in buses}
        self.stopped, self.thread = threading.Event(), None

    def __iter__(self):
        return iter(list(self.buses.values()))

    def __len__(self):
        return len(self.buses)

    def start(self, ready=None):
        for bus in self:
            bus.start()
            if ready:
                ready(bus)
        self.thread = threading.Thread(target=self.run, name="aux", daemon=True)
        self.thread.start()

    def tick(self):
        """Every bus's pass; the seconds until the next, from 50 ms to one second."""
        now = time.monotonic()
        return min(max(min((bus.tick(now) for bus in self), default=1.0), 0.05), 1.0)

    def run(self):
        while not self.stopped.wait(self.tick()):
            pass

    def stop(self):
        self.stopped.set()
        if self.thread:
            self.thread.join(timeout=1)
        for bus in self:
            bus.stop()

    def register_commands(self):
        def command(method):
            def handle(arg):
                request = json.loads(arg)
                bus = self.buses.get(request.get("bus"))
                if bus is None:
                    raise ConfigError(f"Unknown aux bus {request.get('bus')!r}")
                return json.dumps(method(bus, request)) + "\n"
            return handle
        self.avp.registerControlCommand("mixer.aux", command(AuxBus.assign), True)
        self.avp.registerControlCommand("mixer.aux_layout", command(AuxBus.set_layout), True)
        self.avp.registerControlCommand("mixer.aux_page", command(AuxBus.turn), True)
        self.avp.registerControlCommand("mixer.aux_composition", command(AuxBus.set_composition), True)
        # Polled several times a second by every open page: quiet, and without what does not change.
        self.avp.registerControlCommand("mixer.aux_status", lambda _arg: json.dumps([b.state() for b in self]) + "\n", True, True)
        layouts = json.dumps({b.bus.id: list(b.bus.layouts) for b in self}) + "\n"
        self.avp.registerControlCommand("mixer.aux_layouts", lambda _arg: layouts, True, True)
