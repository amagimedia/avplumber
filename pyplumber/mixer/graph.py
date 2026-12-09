"""Reusable AVPlumber video mixer graph builder.

Supports cuts, crossfades, and optional transparent media wipes.

Typical usage
-------------
    from pyplumber import AVPlumber
    from pyplumber.mixer import MixerGraphBuilder
    from pyplumber.node import InputRec, Demux, DecVideo, Realtime, ForceFPS

    avp = AVPlumber()
    avp.executeCommandsFromString('hwaccel.init { "name": "mixer_gpu", "type": "cuda" }')
    avp.edges.planCapacity("*", 3)

    # Build input decode chains externally (the caller owns input groups)
    for i, url in enumerate(urls):
        avp.addNode(InputRec({"url": url, "dst": f"in{i}_pkt", "group": f"input_{i}", ...}))
        ...
        avp.addNode(ForceFPS({"fps": "30/1", "src": f"cam{i}_rt", "dst": f"cam{i}_fps",
                              "group": f"input_{i}"}))

    mx = MixerGraphBuilder(avp, name="mixer", canvas=(1920, 1080), fps=(30, 1),
                           hwaccel="mixer_gpu", enable_wipe=True)
    mx.add_source("cam0", pre_otm_edge="cam0_fps", input_group="input_0")
    mx.add_source("cam1", pre_otm_edge="cam1_fps", input_group="input_1")
    mx.add_scene("fullcam0", {"cam0": {"dst_w": 1920, "dst_h": 1080}})
    mx.add_scene("pip", {
        "cam0": {"dst_w": 1920, "dst_h": 1080},
        "cam1": {"dst_w": 640, "dst_h": 360, "dst_x": 1280, "dst_y": 720},
    })
    mx.set_initial_scene("fullcam0", slot="A")
    out_edge = mx.build()   # returns the name of the final output video edge

    # Add encode / mux / output after build()...

    # Start groups (input groups are the caller's responsibility)
    avp.group("input_0").startNodes()
    avp.group("input_1").startNodes()
    mx.start_groups()
    avp.group("output").startNodes()

    # Runtime control
    mx.cut("pip")
    mx.fade("fullcam0", duration_sec=2.0)
    mx.wipe("pip", wipe_file="/path/to/wipe.mov")
    print(mx.current_scene, mx.scenes())
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from pyplumber.node import (
    AssumeVideoFormat,
    InternalNode,
    ClipCache,
    FilterVideo,
    ForceFPS,
    InputRec,
    Demux,
    DecVideo,
    MetalUpload,
    OneToMany,
    OneToManyNb,
    Realtime,
    SourceSwitcher,
)


from .color import Color, SEMIPLANAR_FORMATS
from .config import (MOVE_UNMATCHED, DEFAULT_FADE_CURVE, DEFAULT_MAX_COMPOSITOR_LAYERS, default_latency_ms, fade_color, fade_curve,
                     protocol_name)
from .backend import mixer_backend
from .control import source_mask_param
from .inputs import ALPHA_CODEC_MAP
from . import clipcache
from .models import MixerScene, MixerSource
from .prewarm import TransitionPrewarm


class _PtsGateNode(InternalNode):
    TYPE = "mixer_pts_gate"


class _MixerSelector(InternalNode):
    TYPE = "mixer_selector"


class MixerGraphBuilder:
    """Build and operate an avplumber 2-slot video mixer (MixerOrchestrator).

    The builder owns all mixer-internal video nodes.  The caller owns input
    decode chains and output encode/mux chains.

    Node naming convention: every internal node or edge is prefixed with
    ``<name>_`` to allow multiple mixer instances in the same process.
    """

    def __init__(
        self,
        avp,
        name: str = "mixer",
        canvas: Tuple[int, int] = (1920, 1080),
        fps: Tuple[int, int] = (30, 1),
        hwaccel: str = "@gpu",
        enable_wipe: bool = True,
        defer_initial_routes: bool = False,
        latency_ms: Optional[float] = None,
        defer_output: bool = False,
        keyframe_node: Optional[str] = None,
        audio_router_node: Optional[str] = None,
        cache_wipes_mb: Optional[float] = None,   # None keeps the decode-per-take chain
        working_format: str = "nv12",   # compositor/transition sw_format
        color="sdr",
        wipe_color=None,
        backend=None,
        max_compositor_layers: int = DEFAULT_MAX_COMPOSITOR_LAYERS,
        input_poll_ms: Optional[int] = None,   # None: the program compositors wake for every source frame
        vmm_slots: int = 0,
    ):
        self.avp = avp
        self.name = name
        self.canvas_w, self.canvas_h = canvas
        self.fps_num, self.fps_den = fps
        self.hwaccel = hwaccel
        self.backend = mixer_backend(backend)
        self.enable_wipe = enable_wipe
        # Triggered when a transition reaches the output, so receivers do not wait
        # for the next periodic keyframe to see the new scene.
        self.keyframe_node = keyframe_node
        # Optional audio-router node; unset keeps AFV routing a no-op.
        self.audio_router_node = audio_router_node
        # When set, wipe clips are held decoded in GPU memory (pyplumber.mixer.clipcache)
        # and a take replays them instead of opening and decoding the file again.
        self.cache_wipes_mb = cache_wipes_mb
        self.defer_initial_routes = defer_initial_routes
        self.latency_ms = latency_ms if latency_ms is not None else default_latency_ms(self.fps_num / self.fps_den)
        self.max_compositor_layers = max_compositor_layers
        self.input_poll_ms = input_poll_ms
        self.vmm_slots = vmm_slots
        self.working_format = working_format
        self.color = Color.parse(color)
        # The Metal canvas is BGRA, which the mixer's YUV storage validation does not list.
        self.metal = self.backend.name == "metal"
        if not self.metal:
            self.color.validate_format(working_format)
        self.wipe_color = Color.parse(wipe_color) if wipe_color is not None else None
        if self.wipe_color is not None and self.wipe_color != Color():
            raise ValueError("Alpha wipes currently require SDR; HDR alpha decode is unsupported")
        self._output_started = not defer_output
        self._transition_prewarm = TransitionPrewarm(avp, self.name)

        self._sources: List[MixerSource] = []
        self._source_index: Dict[str, int] = {}
        self._scenes: Dict[str, MixerScene] = {}
        self._initial_pgm_scene: Optional[str] = None
        self._initial_pgm_slot: str = "A"
        self._routes_initialized = False
        self._current_pgm: Optional[str] = None
        self._built = False
        self._aux_routes: Dict[str, List[str]] = {}
        # Flatten slots by index (add_flatten_slot): the pads a flattened scene's frames arrive on, and
        # the scene its flatten node draws now (set_flatten_scene), None while free.
        self._slots: List[Dict[str, Any]] = []
        # Every compositor made here but the keyer, by node name: the nodes that hold the scene
        # items' fade state, which items.py sends each of them.
        self.compositors: List[str] = []

    def canvas_compositor(self, params: Dict[str, Any], *, keyer: bool = False, api=None):
        """A compositor node (with *keyer*, the DSK's keyer) on this mixer's GPU, canvas size,
        storage and colour; *params* carries the rest and may override those."""
        if not keyer and params.get("name") and params["name"] not in self.compositors:
            self.compositors.append(params["name"])
        return self.backend.compositor({"hwaccel": self.hwaccel, "width": self.canvas_w, "height": self.canvas_h,
                                        "sw_format": self.working_format, "color": self.color.transfer,
                                        **params}, keyer=keyer, api=api)

    def add_aux_destination(self, source: str, edge: str) -> None:
        """Add an independently subscribed destination before materializing the graph."""
        if self._built or source not in self._source_index:
            raise ValueError("Aux destinations need a registered source before build")
        self._aux_routes.setdefault(source, []).append(edge)

    # The same subscription serves AUX buses, the keyer and flattened scenes.
    add_subscribed_destination = add_aux_destination

    def flatten_node(self, name: str) -> str:
        """The node that renders flattened scene *name* (the flatten node of its slot)."""
        k = next((k for k, slot in enumerate(self._slots) if slot["scene"] and slot["scene"]["name"] == name), None)
        if k is None:
            raise KeyError(f"scene '{name}' is in no flatten slot")
        return self.flatten_slot_node(k)

    def flatten_slot_node(self, k: int) -> str:
        return self._n(f"flat{k}")

    def flatten_nodes(self) -> List[str]:
        """The nodes of every flattened scene this graph renders now."""
        return [self.flatten_slot_node(k) for k, slot in enumerate(self._slots) if slot["scene"]]

    def add_flatten_slot(self, names: List[str], inputs: List[str], fed) -> int:
        """Register a flatten slot: a source whose frames a flatten node draws, under *names* (its pad
        and its aliases, ``id#2``..., which share its frames), with its fan-out, whatever scene it
        draws, now or later (set_flatten_scene). Its flatten node has an input per name of *inputs*
        (registered sources, in order); those in *fed* subscribe it, like an AUX bus, so it never
        holds a source back and a source it does not draw sends it nothing. Returns its index."""
        if self._built:
            raise RuntimeError("Cannot add sources after build()")
        k = len(self._slots)
        fed = set(fed)
        unknown = [m for m in fed if m not in self._source_index]
        if unknown or any(self._sources[self._source_index[m]].route_router for m in fed):
            raise ValueError(f"Flatten slot {k} needs registered, unrouted sources (not {unknown or 'a routed source'})")
        group = self._n(f"flat{k}")
        for alias in names:
            protocol_name(alias, "source name")
            if alias in self._source_index:
                raise ValueError(f"Source '{alias}' already registered")
            self._source_index[alias] = len(self._sources)
            self._sources.append(MixerSource(alias, self._e(f"flat{k}_out"), group, color=self.color, color_tagged=True,
                                             pixel_format=self.working_format, alpha_layer=True))
        edges = [self._e(f"flat{k}_in_{i}") for i in range(len(inputs))]
        for source, edge in zip(inputs, edges):
            if source in fed:
                self.add_subscribed_destination(source, edge)
        self._slots.append({"edges": edges, "inputs": list(inputs), "fed": fed, "group": group, "names": list(names),
                            "scene": None})
        return k

    def set_flatten_scene(self, k: int, name: str, layers: List[Dict[str, Any]], *, size: Tuple[int, int],
                          latency_ms: float, pool_frames: int, on_demand: bool = False, max_layers: int = 0) -> None:
        """Flatten slot *k* draws scene *name*: a compositor in flatten mode renders *layers*, each
        with the index of its input (add_flatten_slot's *inputs*) as ``input``, into an alpha layer
        of *size* once per tick, *latency_ms* after the tick's time: ahead of the slots, which draw
        the same tick at the mixer's latency. *on_demand*: it draws only while a consumer takes its
        frames (_flatten_consumers); otherwise every tick. Before build the node is built with the
        graph; after, it is created and started now (a scene flattened while the show runs)."""
        slot = self._slots[k]
        if slot["scene"] is not None:
            raise ValueError(f"Flatten slot {k} draws '{slot['scene']['name']}' already")
        self._check_slot_layers(k, layers)
        slot["scene"] = {"name": name, "layers": layers, "size": size, "latency_ms": latency_ms, "pool_frames": pool_frames,
                         "on_demand": on_demand, "max_layers": max(max_layers, len(layers), 1)}
        if self._built:
            self.avp.addNode(self._flatten_node(k), start=True)

    def release_flatten_slot(self, k: int) -> None:
        """Stop and delete slot *k*'s flatten node: nothing draws its pad any more."""
        slot = self._slots[k]
        if slot["scene"] is None:
            return
        slot["scene"] = None
        if self._built:
            node = self.flatten_slot_node(k)
            if node in self.compositors:   # a scene item's state goes to compositors that exist
                self.compositors.remove(node)
            self.avp.executeCommandsFromString(f"node.delete {node}")

    # ------------------------------------------------------------------
    # Graph construction API
    # ------------------------------------------------------------------

    def add_source(
        self,
        name: str,
        pre_otm_edge: str,
        input_group: str,
        *, color=None, pixel_format=None, packed_rgb=False, premultiplied_alpha=False,
        color_tagged=False, fan_out_loop=None, picture=None, reconnects=None,
    ) -> "MixerGraphBuilder":
        """Register one camera source.

        Color defaults to strict decoded-frame metadata. An explicit color
        contract overrides source tags. Sources sharing pre_otm_edge are aliases:
        the builder converts once, then fans out to their scene-slot routers.
        pixel_format is required for CUDA layouts other than NV12/P010.
        packed_rgb keeps alpha for fused compositing and requires explicit SDR.
        premultiplied_alpha tags packed RGB alpha as premultiplied (Chromium's
        export), so the compositor applies opacity only once.
        color_tagged guarantees upstream frames already carry the declared YUV
        color tags. Matching storage then needs no separate color node; this
        guarantee must hold across restarts and input changes.

        Source conversion and fan-out nodes are created in *input_group*.
        Fixed filters belong in the input chain; scenes specify compositor geometry.

        Parameters
        ----------
        name:
            Logical source identifier (must be unique).
        pre_otm_edge:
            Name of the avplumber edge that feeds into this source's
            one_to_many (typically the force_fps output of the input chain).
        input_group:
            Avplumber group that owns this source's conversion and fan-out nodes.
        fan_out_loop:
            Name of an event loop to hand this source's frames out on (one_to_many_nb)
            instead of a thread of its own; typically the loop that paces the source.
        reconnects:
            (width, height) of a live source whose input group restarts when its writer
            comes back (MXL). Stopping the group's colour stage sends an EOF, which would
            end a program showing only this source; a format declaration that ignores EOF
            drops it before the fan-out, also when it restarts with the group.
        """
        if self._built:
            raise RuntimeError("Cannot add sources after build()")
        protocol_name(name, "source name")
        if name in self._source_index:
            raise ValueError(f"Source '{name}' already registered")
        if color is not None:
            color = Color.parse(color)
        if color_tagged and (color is None or packed_rgb):
            raise ValueError("color_tagged requires an explicit YUV color contract")
        if packed_rgb and color != Color():
            raise ValueError(f"Source '{name}': packed RGB requires an explicit SDR color setting")
        idx = len(self._sources)
        self._sources.append(MixerSource(name, pre_otm_edge, input_group,
                                               color=color, color_tagged=color_tagged,
                                               pixel_format=pixel_format, packed_rgb=packed_rgb,
                                               premultiplied_alpha=premultiplied_alpha,
                                               fan_out_loop=fan_out_loop, picture=picture,
                                               reconnects=reconnects))
        self._source_index[name] = idx
        return self

    def add_routed_source(
        self,
        name: str,
        pre_filter_edge_a: str,
        pre_filter_edge_b: str,
        input_group: str,
        route_router: str,
        route_output_label_a: str,
        route_output_label_b: str,
        *, color=None,
    ) -> "MixerGraphBuilder":
        """Register a source whose slot inputs are fed by a native preheat router.

        An explicit color contract applies to every camera routed into this
        source. Otherwise, normalization resolves each frame's color metadata.
        """
        if self._built:
            raise RuntimeError("Cannot add sources after build()")
        protocol_name(name, "source name")
        if name in self._source_index:
            raise ValueError(f"Source '{name}' already registered")
        idx = len(self._sources)
        self._sources.append(MixerSource(
            name=name,
            pre_otm_edge=None,
            input_group=input_group,
            pre_filter_edge_a=pre_filter_edge_a,
            pre_filter_edge_b=pre_filter_edge_b,
            route_router=route_router,
            route_output_label_a=route_output_label_a,
            route_output_label_b=route_output_label_b,
            color=Color.parse(color) if color is not None else None,
        ))
        self._source_index[name] = idx
        return self

    def add_scene(
        self,
        name: str,
        sources: Dict[str, Dict[str, Any]],
        controls: Optional[List[Dict[str, Any]]] = None,
        routes: Optional[Dict[str, int]] = None,
    ) -> "MixerGraphBuilder":
        """Define a named scene.

        Parameters
        ----------
        name:
            Scene identifier (must be unique).
        sources:
            Mapping from logical source name to compositor layer fields
            such as ``dst_x``, ``dst_y``, ``dst_w``, ``dst_h`` and crop geometry.
        """
        if self._built:
            raise RuntimeError("Cannot add scenes after build()")
        return self.define_scene(name, sources, controls=controls, routes=routes)

    def define_scene(
        self,
        name: str,
        sources: Dict[str, Dict[str, Any]],
        controls: Optional[List[Dict[str, Any]]] = None,
        routes: Optional[Dict[str, int]] = None,
    ) -> "MixerGraphBuilder":
        """Define or replace a scene.

        Before build, this registers the scene for the initial mixer setup.
        After build, it also emits ``mixer.scene`` so runtime policies can
        reuse generic scene names with different source-slot assignments;
        that needs the mixer started, and a definition the engine refuses
        (the scene a take brings to Program, say) raises RuntimeError and
        keeps the previous one.
        """
        protocol_name(name, "scene name")
        if any("graph" in spec for spec in sources.values()):
            raise ValueError("Scene filter graphs were removed; filter the source upstream")
        sources = {source: dict(spec) for source, spec in sources.items()}
        unknown = [s for s in sources if s not in self._source_index]
        if unknown:
            raise ValueError(f"Scene '{name}' references unknown source(s): {unknown}")
        routes = routes or {}
        route_unknown = [s for s in routes if s not in self._source_index]
        if route_unknown:
            raise ValueError(f"Scene '{name}' routes unknown source(s): {route_unknown}")
        scene = MixerScene(name=name, sources=sources, controls=controls or [], routes=routes)
        if self._built:
            self._send_scene(name, scene)
        self._scenes[name] = scene
        return self

    def _send_scene(self, name: str, scene: MixerScene) -> None:
        """``mixer.scene`` to the running mixer. executeCommandsFromString only logs a refused
        command: the engine took it when its count of the scene's definitions moved on."""
        selector = self.avp.node(self._n("out_sel"))
        before = selector.getObject("scenes")["definitions"].get(name, 0)
        self.avp.executeCommandsFromString(self._scene_command(name, scene))
        after = selector.getObject("scenes")
        if after["definitions"].get(name, 0) == before:
            raise RuntimeError(f"scene '{name}' is being taken; define it again when the take lands"
                               if after.get("taking") == name else
                               f"the mixer refused scene '{name}'; its log names why")

    def set_initial_scene(self, scene_name: str, slot: str = "A") -> "MixerGraphBuilder":
        """Declare which scene starts on PGM.

        Must be called before build().  The initial compositor states
        (active_inputs bitmask, one_to_many outputs bitmask) will be
        derived from this scene definition.
        """
        if self._built:
            raise RuntimeError("Cannot set initial scene after build()")
        if slot not in ("A", "B"):
            raise ValueError("slot must be 'A' or 'B'")
        self._initial_pgm_scene = scene_name
        self._initial_pgm_slot = slot
        return self

    def build(self) -> str:
        """Materialize all mixer nodes and emit mixer.init/source/scene.

        Returns the name of the final output video edge (``<name>_final_out``).
        """
        if self._built:
            raise RuntimeError("build() called twice")
        if not self._sources:
            raise RuntimeError("No sources registered")
        if not self._scenes:
            raise RuntimeError("No scenes registered")
        if self._initial_pgm_scene is None:
            raise RuntimeError("set_initial_scene() not called")
        if self._initial_pgm_scene not in self._scenes:
            raise ValueError(
                f"Initial scene '{self._initial_pgm_scene}' not found in registered scenes"
            )

        self._build_per_source_nodes()
        self._build_flatten_nodes()
        self._build_compositors()
        self._build_output_path()
        if self.enable_wipe:
            self._build_wipe_subgraph()
        self._emit_mixer_commands()

        self._built = True
        self._current_pgm = self._initial_pgm_scene
        return self._e("final_out")

    # ------------------------------------------------------------------
    # Runtime control
    # ------------------------------------------------------------------

    def cut(self, scene: str, zoom: Optional[dict] = None) -> None:
        """Hard cut to *scene*; with *zoom* ({"duration_sec", "curve"}) one person's layer glides
        from Program's framing instead, when the engine finds both scenes zoomable."""
        cmd = {"mixer": self.name, "scene": scene, **({"zoom": zoom} if zoom else {})}
        self.avp.executeCommandsFromString(f"mixer.cut {json.dumps(cmd)}")
        self._current_pgm = scene

    def raise_initial_audio_gains(self) -> None:
        """Tell audio_router_node the initial PGM sources so it raises gains off
        their all-zero construction default — via transition_ended only, not a
        mixer.cut take (a cut would swap slots, disturb the configured preview,
        and force a keyframe).

        No-op without an audio_router_node. Call only once the audio_router_node
        actually exists (created lazily when its group starts) — see
        MixerApplication._start().
        """
        if not self.audio_router_node or not self._initial_pgm_scene:
            return
        scene = self._scenes[self._initial_pgm_scene]
        payload = {
            "output": "program",
            "kind": "cut",
            "sources": list(scene.sources),
            "pts": 0,
        }
        self.avp.executeCommandsFromString(
            f"node.object.set {self.audio_router_node} transition_ended {json.dumps(payload)}"
        )

    def preview(self, scene: str) -> None:
        """Preload *scene* into the hidden PVW slot without taking it to program."""
        cmd = {"mixer": self.name, "scene": scene}
        self.avp.executeCommandsFromString(f"mixer.preview {json.dumps(cmd)}")

    def fade(
        self,
        scene: str,
        duration_sec: float = 1.0,
        curve: str = DEFAULT_FADE_CURVE,
        color: Optional[str] = None,
    ) -> None:
        """Crossfade to *scene* over *duration_sec* seconds, eased by *curve* (config.FADE_CURVES);
        a *color* ("#RRGGBB") dips through that colour instead, fully shown at the midpoint."""
        cmd = {"mixer": self.name, "scene": scene, "duration_sec": duration_sec}
        if fade_curve(curve, "fade curve") != DEFAULT_FADE_CURVE:
            cmd["curve"] = curve
        color = fade_color(color, "fade color")
        if color is not None:
            cmd["color"] = color
        self.avp.executeCommandsFromString(f"mixer.fade {json.dumps(cmd)}")
        self._current_pgm = scene

    def move(
        self,
        scene: str,
        duration_sec: float = 1.0,
        curve: str = DEFAULT_FADE_CURVE,
        unmatched: str = "fade",
    ) -> None:
        """Move transition to *scene*: a source in both scenes glides from Program's placement to
        the scene's over *duration_sec* seconds, eased by *curve*; a source in one of them fades,
        or with *unmatched* "cut" switches at the half. The engine fades when it cannot glide."""
        if unmatched not in MOVE_UNMATCHED:
            raise ValueError("move: unmatched sources fade or cut")
        cmd: Dict[str, Any] = {"mixer": self.name, "scene": scene, "duration_sec": duration_sec}
        if fade_curve(curve, "move curve") != DEFAULT_FADE_CURVE:
            cmd["curve"] = curve
        if unmatched != "fade":
            cmd["unmatched"] = unmatched
        self.avp.executeCommandsFromString(f"mixer.move {json.dumps(cmd)}")
        self._current_pgm = scene

    def wipe(
        self,
        scene: str,
        wipe_file: str,
        duration_sec: Optional[float] = None,
    ) -> None:
        """Media wipe to *scene* using *wipe_file* (must have alpha channel)."""
        if not self.enable_wipe:
            raise RuntimeError("Wipe subgraph not enabled (pass enable_wipe=True)")
        cmd: Dict[str, Any] = {"mixer": self.name, "scene": scene, "wipe_file": wipe_file}
        if duration_sec is not None:
            cmd["duration_sec"] = duration_sec
        self.avp.executeCommandsFromString(f"mixer.wipe {json.dumps(cmd)}")
        self._current_pgm = scene

    def scenes(self) -> List[str]:
        """Return the sorted list of registered scene names."""
        return sorted(self._scenes)

    @property
    def current_scene(self) -> Optional[str]:
        """Last scene requested (local tracking; not polled from the mixer)."""
        return self._current_pgm

    def warmup_wipe(self, wipe_file: str, timeout_ms: int = 30000) -> None:
        """Initialise the wipe chain on *wipe_file* once, invisibly, so the
        first real wipe does not pay for file open, decoder and GPU filter
        setup (PTX compilation included). Decode-per-take chains only: with
        cache_wipes_mb the chain stays running and clips are preloaded instead."""
        if not self.enable_wipe:
            raise RuntimeError("Wipe subgraph not enabled (pass enable_wipe=True)")
        cmd = {"mixer": self.name, "wipe_file": wipe_file, "timeout_ms": timeout_ms}
        self.avp.executeCommandsFromString(f"mixer.wipe.warmup {json.dumps(cmd)}")

    def start_groups(self) -> None:
        """Start the mixer's internal compositor and output groups.

        Input groups (which host per-source OTMs and crop-scale chains) are
        NOT started here; the caller is responsible for those because they
        share a lifecycle with the input decode chains.
        """
        if not self._routes_initialized:
            raise RuntimeError(
                "initial mixer routes must be initialized before starting groups"
            )
        # Flatten slots first: the scene slots that draw them wait for every active input.
        groups = [*(slot["group"] for slot in self._slots), f"{self.name}_a", f"{self.name}_b", self.name]
        if self.enable_wipe and self.cache_wipes_mb is not None:
            # The resident clip player and wipe compositor, parked until a take arms them.
            groups.append(f"{self.name}_wipe")
        for g in groups:
            self.avp.group(g).startNodes()

    def initialize_routes(self) -> None:
        """Publish the initial routed scene after optional graph preheating."""
        if self._routes_initialized:
            return
        self.avp.executeCommandsFromString(
            "mixer.init_routes " + json.dumps({"mixer": self.name})
        )
        self._routes_initialized = True

    def begin_transition_preheat(self) -> None:
        """Feed both scene slots into the permanent CUDA transition filter."""
        if self._initial_pgm_scene is None:
            raise RuntimeError("set_initial_scene() must be called before preheating")
        self._transition_prewarm.begin(self._initial_pgm_scene)

    def finish_transition_preheat(self) -> None:
        """Restore direct PGM/PVW routing after transition warm-up."""
        self._transition_prewarm.finish()

    def start_output(self) -> None:
        """Open deferred output for current frames after hidden prewarming."""
        if not self._built:
            raise RuntimeError("build() must precede start_output()")
        if not self._output_started:
            self._transition_prewarm.start_output()
            self._output_started = True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _n(self, local: str) -> str:
        """Prefix a local node name with the mixer instance name."""
        return f"{self.name}_{local}"

    def _e(self, local: str) -> str:
        """Prefix a local edge name with the mixer instance name."""
        return f"{self.name}_{local}"

    def _fps_str(self) -> str:
        return f"{self.fps_num}/{self.fps_den}"

    def _initial_scene_def(self) -> MixerScene:
        return self._scenes[self._initial_pgm_scene]

    def _active_inputs_mask(self, scene: MixerScene) -> int:
        """Compute the mixer_compositor active_inputs bitmask for a scene."""
        mask = 0
        for src_name in scene.sources:
            idx = self._source_index[src_name]
            mask |= 1 << idx
        return mask

    def _prepare_source_edges(self):
        shared = {}
        result = {}
        for source in self._sources:
            if source.route_router is None:
                shared.setdefault(source.pre_otm_edge, []).append(source)
            else:
                # Routed edges may change cameras at runtime. Resolve color from
                # every frame after the router, before per-slot scene geometry.
                for slot, edge in (("a", source.pre_filter_edge_a), ("b", source.pre_filter_edge_b)):
                    result[(source.name, slot)] = self._color_edge(source, edge, f"{source.name}_{slot}")
        for edge, sources in shared.items():
            first = sources[0]
            contract = lambda s: (s.input_group, s.color, s.color_tagged, s.pixel_format,
                                  s.packed_rgb, s.premultiplied_alpha)
            if any(contract(s) != contract(first) for s in sources):
                raise ValueError(f"Conflicting color contracts for shared input edge {edge!r}")
            # A source whose colour is declared and already what the canvas wants needs its frames
            # tagged and nothing else. The fan-out it has anyway does that: no filter graph, and no
            # thread of its own taking every frame from one queue to put it on the next.
            graph = None if first.alpha_layer else self._color_graph(first)
            tags = None if first.alpha_layer else self._frame_color(first, graph)
            prepared = edge if tags is not None or first.alpha_layer else self._color_edge(first, edge, first.name, graph)
            outputs = [prepared]
            if len(sources) > 1:
                outputs = [self._e(f"{s.name}_color_alias") for s in sources]
                self.avp.addNode(OneToMany({
                "drop": True,
                    "name": self._n(f"color_alias_{first.name}"), "src": prepared, "dst": outputs,
                    "outputs": (1 << len(outputs)) - 1, "group": first.input_group,
                    "source_identity": first.name,
                    **({"frame_color": tags} if tags else {}),
                }))
            else:
                first.frame_color = tags
            result.update((s.name, output) for s, output in zip(sources, outputs))
        return result

    def _color_graph(self, source):
        """The filter graph that brings *source*'s frames to the canvas's colour and storage."""
        if source.packed_rgb:
            if self.metal:
                # The Metal compositor draws packed BGRA VideoToolbox frames directly; there is
                # no YUV canvas to convert to.
                return source.color.setparams if source.color else ""
            if self.working_format not in SEMIPLANAR_FORMATS:
                raise ValueError("Packed RGB compositing requires a semiplanar canvas (NV12/NV16/P010/P210)")
            return source.color.setparams + (":alpha_mode=premultiplied" if source.premultiplied_alpha else "")
        pixel_format = self.working_format
        if (pixel_format == "p210le" and self.color.transfer != "sdr" and
                source.pixel_format not in ("nv16", "p210le", "yuv422p", "yuv422p10le")):
            # Resolve chroma from the actual frames. The compositor samples
            # 4:2:0 directly into the 4:2:2 canvas in its existing scale pass.
            pixel_format = None
        elif pixel_format == "nv16" and source.pixel_format in (None, "nv12", "p010le"):
            # The same for the 8-bit 4:2:2 canvas: no scale_cuda per decoded source, which also
            # cannot read the CUDA arrays the CUarray profiles decode into.
            pixel_format = None
        return self.backend.conversion(self.color, pixel_format,
                                       source=source.color, source_format=source.pixel_format)

    def _frame_color(self, source, graph):
        """The tags to stamp on *source*'s frames when *graph*, its colour stage, would only tag
        them; None when it converts, when the source declares no colour (the stage then reads
        each frame's own tags) or when the frames arrive tagged already."""
        if source.color is None or source.color_tagged:
            return None
        if source.packed_rgb:
            return {**source.color.tags, **({"alpha_mode": "premultiplied"} if source.premultiplied_alpha else {})}
        return dict(source.color.tags) if graph == source.color.setparams else None

    def _color_edge(self, source, edge, label, graph=None):
        if self.metal:
            # The Metal compositor reads BGRA VideoToolbox frames: the source chain already
            # converted them, and a CPU filter cannot sit on that edge.
            return edge
        graph = graph or self._color_graph(source)
        if not source.packed_rgb and source.color_tagged and graph == source.color.setparams:
            return edge
        output = self._e(f"{label}_color")
        self.avp.addNode(FilterVideo({
            "name": self._n(f"color_{label}"), "src": edge, "dst": output,
            "graph": graph, "threads": self.backend.graph_threads,
            "hwaccel": self.hwaccel, "group": source.input_group,
            "defer_preliminary_init": True,
        }))
        return output

    def _build_per_source_nodes(self) -> None:
        """Create source conversion and slot fan-out nodes."""
        prepared_edges = self._prepare_source_edges()
        initial_scene = self._initial_scene_def()
        pgm_slot_bit = 0 if self._initial_pgm_slot == "A" else 1
        held = {}   # prepared edge -> the same frames past a reconnect-proof EOF stop

        for src in self._sources:
            is_in_initial = src.name in initial_scene.sources
            # Slot A = bit 0, slot B = bit 1.
            # Initial PGM is on the configured slot; sources in the scene
            # feed only the PGM slot.
            outputs_init = (1 << pgm_slot_bit) if is_in_initial else 0

            if src.route_router is None:
                fan_out_src = prepared_edges[src.name]
                if src.reconnects:
                    if fan_out_src not in held:
                        held[fan_out_src] = self._e(f"{src.name}_live")
                        self.avp.addNode(AssumeVideoFormat({
                            "name": self._n(f"live_{src.name}"), "src": fan_out_src, "dst": held[fan_out_src],
                            "ignore_eof": True, "width": src.reconnects[0], "height": src.reconnects[1],
                            "pixel_format": "cuda", "group": src.input_group,
                            "real_pixel_format": src.pixel_format if src.packed_rgb else self.working_format,
                        }))
                    fan_out_src = held[fan_out_src]
                aux_edges = self._aux_routes.get(src.name, [])
                # On the source's pacing loop when it names one: no thread wakes for each frame.
                fan_out = OneToManyNb if src.fan_out_loop else OneToMany
                self.avp.addNode(fan_out({
                "drop": True,
                    **({"event_loop": src.fan_out_loop} if src.fan_out_loop else {}),
                    "name": self._n(f"otm_{src.name}"),
                    "src": fan_out_src,
                    "dst": [self._e(f"{src.name}_a"), self._e(f"{src.name}_b"), *aux_edges],
                    **({"subscribed_outputs": {edge: edge for edge in aux_edges}} if aux_edges else {}),
                    **({"frame_color": src.frame_color} if src.frame_color else {}),
                    "outputs": outputs_init,
                    **({"source_identity": src.name} if prepared_edges[src.name] == src.pre_otm_edge or
                       sum(s.pre_otm_edge == src.pre_otm_edge for s in self._sources) == 1 else {}),

                    "group": src.input_group,
                }))
            else:
                src.pre_filter_edge_a = prepared_edges[(src.name, "a")]
                src.pre_filter_edge_b = prepared_edges[(src.name, "b")]

    def flattened_on_demand(self, source: str) -> bool:
        """Whether the flatten node behind *source* (a flatten slot's pad or an alias of it) draws
        only while a consumer takes its frames. A slot free at build is on demand whatever comes to
        draw on it. Otherwise False, so it draws every tick, when its scene is not on demand or a
        scene of this build already draws it: the routes of the first program scene are set when
        the fan-outs are built, before the orchestrator publishes any. A consumer that lets go of
        the frames of a scene drawn every tick saves no draw and only loses the frame it held."""
        slot = next(slot for slot in self._slots if source in slot["names"])
        if slot["scene"] is None:
            return True
        return slot["scene"]["on_demand"] and not any(alias in scene.sources for scene in self._scenes.values()
                                                       for alias in slot["names"])

    def _flatten_consumers(self, k: int) -> List[str]:
        """The subscriptions a flatten node watches to draw only while something takes its frames:
        every subscribed destination of its slot's pads (the keyer, AUX and thumbnail buses) and the
        scene slots' demand, which the orchestrator switches with the scene routes (slotDemandName
        in frame_subscription.hpp). Empty when it draws every tick (flattened_on_demand)."""
        names = self._slots[k]["names"]
        # A node started while the show runs follows its consumers from the start: the routes are
        # published already, so nothing waits for its first frame before asking for it.
        if not (self._slots[k]["scene"]["on_demand"] if self._built else self.flattened_on_demand(names[0])):
            return []
        return [*(edge for alias in names for edge in self._aux_routes.get(alias, [])),
                *(self._n(f"otm_{alias}") + "_slots" for alias in names)]

    def _flatten_node(self, k: int):
        slot = self._slots[k]
        flat = slot["scene"]
        return self.canvas_compositor({
            "name": self.flatten_slot_node(k), "src": slot["edges"], "subscriptions": slot["edges"],
            "dst": self._e(f"flat{k}_out"), "flatten": True,
            "width": flat["size"][0], "height": flat["size"][1],
            "fps": self._fps_str(), "latency_ms": flat["latency_ms"], "warmup_timeout_ms": 250,
            "output_hwaccel": self._n(f"flat{k}_gpu"), "pool_frames": flat["pool_frames"],
            "max_layers": flat["max_layers"], "layers": flat["layers"],
            "active_inputs": source_mask_param(self._members_mask(flat["layers"])),
            **({"consumers": consumers} if (consumers := self._flatten_consumers(k)) else {}),
            "group": slot["group"],
        })

    @staticmethod
    def _members_mask(layers: List[Dict[str, Any]]) -> int:
        return sum(1 << i for i in {layer["input"] for layer in layers})

    def _check_slot_layers(self, k: int, layers: List[Dict[str, Any]]) -> None:
        slot = self._slots[k]
        fed = {i for i, source in enumerate(slot["inputs"]) if source in slot["fed"]}
        if any(layer.get("input", -1) not in fed for layer in layers):
            raise ValueError(f"Flatten slot {k}: a layer reads a source the slot does not subscribe")

    def _build_flatten_nodes(self) -> None:
        """Every flatten slot's input edges, and the node of each that draws a scene, in the slot's
        group with its fan-out."""
        for k, slot in enumerate(self._slots):
            for edge, source in zip(slot["edges"], slot["inputs"]):
                if source in slot["fed"]:
                    # As an AUX bus's inputs: the playout picks each tick by time, so the depth takes
                    # bunched frames without adding latency.
                    self.avp.edges.planCapacity(edge, 3)
            if slot["scene"] is not None:
                self.avp.addNode(self._flatten_node(k))

    def set_flattened_layers(self, name: str, layers: List[Dict[str, Any]], revision: str = "") -> None:
        """New layers for flattened scene *name* while the show runs: what its node draws switches
        at the first tick the inputs it adds have frames (an AUX bus's staged composition); it may
        draw any source its slot subscribes."""
        k = next(k for k, slot in enumerate(self._slots) if slot["scene"] and slot["scene"]["name"] == name)
        self._check_slot_layers(k, layers)
        flat = self._slots[k]["scene"]
        if len(layers) > flat["max_layers"]:
            raise ValueError(f"Flattened scene '{name}': {len(layers)} layers, its node was built for {flat['max_layers']}")
        flat["layers"] = layers
        self.avp.executeCommandsFromString(f"node.object.set {self.flatten_node(name)} composition " + json.dumps(
            {"layers": layers, "active_inputs": source_mask_param(self._members_mask(layers)), "revision": revision}))

    def _source_slot_edge(self, source: MixerSource, slot: str) -> str:
        if source.route_router is not None:
            return source.pre_filter_edge_a if slot == "a" else source.pre_filter_edge_b
        return self._e(f"{source.name}_{slot}")

    def _build_compositors(self) -> None:
        """Build both slots around the native shared output clock."""
        # No warmup_timeout_ms: after a scene load a slot waits for every active input
        # rather than emitting a partial canvas. A cold load admits only frames stamped
        # after it, which the playout reaches one latency (two frames by default) later,
        # so a one-frame bound would put a black canvas on program at every cold cut.
        # A warm load of a prewarmed scene already flips at the next deadline: a late
        # source repeats its held picture (Playout::resetInput). The orchestrator bounds
        # a take that waits on a dead source.
        active_pgm = self._active_inputs_mask(self._initial_scene_def())
        for slot in ("a", "b"):
            is_program = slot.upper() == self._initial_pgm_slot
            self.avp.addNode(self.canvas_compositor({
                "name": self._n(f"comp_{slot}"),
                "mixer": self.name,   # the take clock a move transition follows
                "src": [self._source_slot_edge(source, slot) for source in self._sources],
                "dst": self._e(f"scene_{slot}_composite"),
                "max_layers": self.max_compositor_layers,
                **({"vmm_slots": self.vmm_slots, "vmm_pool": self._n("export_pool")} if self.vmm_slots else {}),
                "fps": self._fps_str(),
                "latency_ms": self.latency_ms,
                **({} if self.input_poll_ms is None else {"input_poll_ms": self.input_poll_ms}),
                "layers": [
                    {**self._initial_scene_def().sources[source.name], "input": i}
                    for i, source in enumerate(self._sources)
                    if is_program and source.name in self._initial_scene_def().sources
                ],
                "active_inputs": source_mask_param(active_pgm) if is_program else 0,

                "group": f"{self.name}_{slot}",
            }))
            self._add_pts_gate(self._n(f"pts_gate_{slot}"), self._e(f"scene_{slot}_composite"),
                               self._e(f"scene_{slot}_out"), f"{self.name}_{slot}")
            self.avp.addNode(OneToMany({
                "drop": True,
                "name": self._n(f"otm_scene_{slot}"),
                "src": self._e(f"scene_{slot}_out"),
                "dst": [self._e(f"sc{slot.upper()}_direct"), self._e(f"sc{slot.upper()}_trans")],
                "outputs": 1 if is_program else 0,

                "group": f"{self.name}_{slot}",
            }))

    def _add_pts_gate(self, name, source, destination, group):
        self.avp.addNode(_PtsGateNode({
            "name": name, "src": source, "dst": destination, "group": group, "fps": self._fps_str(),
        }))

    def _build_output_path(self) -> None:
        """Create the output selector and wipe routing nodes."""
        fps_str = self._fps_str()
        pgm_is_a = self._initial_pgm_slot == "A"
        initial_active = 0 if pgm_is_a else 1

        self.avp.addNode(self.backend.transition({
            "name": self._n("out_sel_transition"),
            "src": [self._e("scA_trans"), self._e("scB_trans")],
            "dst": self._e("trans_out"),
            "hwaccel": self.hwaccel,
            "defer_preliminary_init": True,
            "group": self.name,
        }))

        self.avp.addNode(_MixerSelector({
            "mixer": self.name,
            "name": self._n("out_sel"),
            "src": [
                self._e("scA_direct"),
                self._e("scB_direct"),
                self._e("trans_out"),
            ],
            "dst": self._e("mixer_out"),
            "active": initial_active,

            "group": self.name,
        }))
        self.avp.addNode(ForceFPS({
            "name": self._n("wipe_base_fps"),
            "fps": fps_str,
            "src": self._e("mixer_out"),
            "dst": self._e("final_wipe_pre"),
            "group": self.name,
        }))
        self.avp.addNode(OneToMany({
                "drop": True,
            "name": self._n("otm_final"),
            "src": self._e("final_wipe_pre"),
            "dst": [self._e("final_direct"), self._e("final_wipe_in")],
            "outputs": 1 if self._output_started else 0,

            "group": self.name,
        }))
        self.avp.addNode(_MixerSelector({
            "mixer": self.name, "wipe": True,
            "name": self._n("wipe_sel"),
            "src": [self._e("final_direct"), self._e("wipe_overlay_out")],
            "dst": self._e("final_picture"),
            "active": 0,
            "fallback_active": 0,
            "fallback_when_active_missing": False,

            "group": self.name,
        }))

        self._add_pts_gate(self._n("pts_gate_output"), self._e("final_picture"), self._e("final_out"), self.name)

    def _build_wipe_subgraph(self) -> None:
        """Create the pre-declared wipe subgraph.

        Decoding per take, the orchestrator starts and stops it around each wipe. With
        the clip cache, the player group runs from start_groups() on, parked, and a take
        only arms it: nothing is created or started under the program.
        """
        W, H = self.canvas_w, self.canvas_h
        fps_str = self._fps_str()
        wipe_group = f"{self.name}_wipe"
        cached = self.cache_wipes_mb is not None
        # With the cache on, everything up to and including the decode lives in a
        # group a take never starts; the take only replays cached frames.
        load_group = clipcache.loader_group(self.name) if cached else wipe_group

        self.avp.addNode(InputRec({
            "name": self._n("wipe_input"),
            "url": "",
            "loop": False,
            "dst": self._e("wipe_raw_pkt"),
            "group": load_group,
        }))
        self.avp.addNode(Demux({
            "name": self._n("wipe_demux"),
            "src": self._e("wipe_raw_pkt"),
            "routing": {"v:0": self._e("wipe_v_pkt")},
            "group": load_group,
        }))
        if self.metal:
            # Alpha clips (QuickTime RLE, ProRes 4444) decode on the CPU in their own format;
            # this machine's FFmpeg offers no VideoToolbox decoder for those codecs.
            self.avp.addNode(DecVideo({
                "name": self._n("wipe_dec"),
                "src": self._e("wipe_v_pkt"),
                "dst": self._e("wipe_dec_out"),
                "codec_map": ALPHA_CODEC_MAP,
                "group": load_group,
            }))
        else:
            self.avp.addNode(DecVideo({
                "name": self._n("wipe_dec"),
                "src": self._e("wipe_v_pkt"),
                "dst": self._e("wipe_dec_out"),
                "pixel_format": "?" + self.backend.hardware_format,
                "hwaccel": self.hwaccel,
                "codec_map": ALPHA_CODEC_MAP,
                "group": load_group,
            }))
        # Alpha media codecs decode on the CPU. Upload to the mixer device.
        self.avp.addNode(FilterVideo({
            "name": self._n("wipe_fmt"),
            "src": self._e("wipe_dec_out"),
            "dst": self._e("wipe_fmt_out"),
            # Upload the clip at its own size and let the compositor scale it on
            # the GPU. Resizing to the canvas on a CPU thread cost two thirds of
            # this chain and made the compositor miss 60 Hz ticks during a wipe.
            "graph": self.backend.wipe_upload(self.wipe_color),
            **({} if self.metal else {"hwaccel": self.hwaccel}),
            "group": load_group,
        }))
        wipe_source = self._e("wipe_fmt_out")
        if self.metal:
            # The compositor reads VideoToolbox frames: one upload per cached frame.
            self.avp.addNode(MetalUpload({
                "name": self._n("wipe_upload"),
                "src": self._e("wipe_fmt_out"),
                "dst": self._e("wipe_dev_out"),
                "fps": fps_str,
                "group": load_group,
            }))
            wipe_source = self._e("wipe_dev_out")
        self.avp.addNode(Realtime({
            "name": self._n("wipe_rt"),
            "src": wipe_source,
            "dst": self._e("wipe_rt_out"),
            # Decoding per take, the clip is stamped as it plays. Filling the cache it is
            # only paced: it keeps its own timestamps, so a stalled load leaves no gap in
            # the stored clip, and its end-of-stream marker goes on to end the load.
            "set_pts": not cached,
            "forward_eof": cached,
            "group": load_group,
        }))
        if cached:
            # The resident player feeds the compositor directly: it stamps the clip on
            # the output tick grid from the take that armed it, and a force_fps here
            # would fill the gap between two takes with the previous clip's last frame.
            # A lever's scrub pushes each tick one output frame before the compositor's
            # deadline, not as the tick begins: a lever wipe follows the T-bar as soon as a
            # mix does, instead of one latency_ms later.
            self.avp.addNode(ClipCache(clipcache.cache_node(
                name=self._n("wipe_cache"), src=self._e("wipe_rt_out"),
                dst=self._e("wipe_cached"), group=wipe_group, fps=fps_str,
                budget_mb=self.cache_wipes_mb,
                scrub_delay_ms=max(0.0, self.latency_ms - 1000 * self.fps_den / self.fps_num))))
            clip_edge = self._e("wipe_cached")
        else:
            self.avp.addNode(ForceFPS({
                "name": self._n("wipe_rt_fps"),
                "fps": fps_str,
                "src": self._e("wipe_rt_out"),
                "dst": self._e("wipe_rt_fps_out"),
                "group": wipe_group,
            }))
            clip_edge = self._e("wipe_rt_fps_out")
        # The wipe is one alpha-blended layer over the program, drawn by the same
        # compositor kernel the scenes use: no format round trip through
        # yuv420p, no second blend pass and no CPU resize.
        self.avp.addNode(self.canvas_compositor({
            "name": self._n("wipe_overlay"),
            "src": [self._e("final_wipe_in"), clip_edge],
            "dst": self._e("wipe_overlay_out"),
            "max_layers": 2,   # program and clip; per-frame metadata can move layers, never add them
            "fps": fps_str,
            "layers": [{"dst_x": 0, "dst_y": 0, "dst_w": W, "dst_h": H},
                       {"dst_x": 0, "dst_y": 0, "dst_w": W, "dst_h": H, "z": 1, "blend": True}],
            # Resident: parked with no active input, so it composes nothing until a take
            # arms it. Per take: created active, with the group.
            "active_inputs": 0 if cached else 3,
            "latency_ms": self.latency_ms,
            "group": wipe_group,
        }))

    def _emit_mixer_commands(self) -> None:
        """Issue mixer.init, mixer.source, and mixer.scene commands."""
        wipe_group = f"{self.name}_wipe"
        wipe_flush_edges = [
            self._e("wipe_raw_pkt"),
            self._e("wipe_v_pkt"),
            self._e("wipe_dec_out"),
            self._e("wipe_fmt_out"),
            self._e("wipe_dev_out"),
            self._e("wipe_rt_out"),
            self._e("wipe_rt_fps_out"),
            self._e("final_wipe_pre"),
            self._e("final_wipe_in"),
            self._e("wipe_overlay_out"),
        ]

        init_cfg: Dict[str, Any] = {
            "backend": self.backend.name,

            "hwaccel": self.hwaccel,
            "fps_num": self.fps_num,
            "fps_den": self.fps_den,
            "color": self.color.transfer,   # the canvas a dip colour is converted for
            "source_switcher": self._n("out_sel"),
            **({"keyframe_node": self.keyframe_node} if self.keyframe_node else {}),
            **({"audio_router_node": self.audio_router_node} if self.audio_router_node else {}),
            "initial_pgm_slot": self._initial_pgm_slot,
            "initial_pgm_scene": self._initial_pgm_scene,
            "wipe_otm": self._n("otm_final"),
            "wipe_base_fps": self._n("wipe_base_fps"),
            "wipe_selector": self._n("wipe_sel"),
            "slot_a": {
                "compositor": self._n("comp_a"),
                "post_otm": self._n("otm_scene_a"),
            },
            "slot_b": {
                "compositor": self._n("comp_b"),
                "post_otm": self._n("otm_scene_b"),
            },
        }

        if self.enable_wipe:
            cached = self.cache_wipes_mb is not None
            init_cfg.update({
                "wipe_group": wipe_group,
                "wipe_input_node": self._n("wipe_cache" if cached else "wipe_input"),
                # The edge feeding the compositor's clip input, drained before the wipe ends.
                # The resident chain is armed and parked in place; only a stopped chain's
                # edges are flushed.
                **({"wipe_cache_store": clipcache.STORE, "wipe_overlay": self._n("wipe_overlay")}
                   if cached else {"wipe_flush_edges": wipe_flush_edges}),
            })

        lines = [f"mixer.init {self.name} {json.dumps(init_cfg)}"]

        for idx, src in enumerate(self._sources):
            if src.route_router is None:
                lines.append(
                    f"mixer.source {self.name} {src.name}"
                    f" {self._n('otm_' + src.name)} {idx}"
                )
                if src.picture:
                    lines.append("mixer.source_picture " + json.dumps({"mixer": self.name, "name": src.name, **src.picture}))
            else:
                lines.append(
                    "mixer.routed_source "
                    + json.dumps({
                        "mixer": self.name,
                        "name": src.name,
                        "router": src.route_router,
                        "input_index": idx,
                        "route_label_a": src.route_output_label_a,
                        "route_label_b": src.route_output_label_b,
                    })
                )

        for scene_name, scene in self._scenes.items():
            lines.append(self._scene_command(scene_name, scene))

        if not self.defer_initial_routes:
            lines.append("mixer.init_routes " + json.dumps({"mixer": self.name}))
            self._routes_initialized = True

        self.avp.executeCommandsFromString("\n".join(lines))

        # Initial PGM video is wired above (slot/compositor active_inputs), not via
        # applyPostTransitionRouting. An audio_router_node still needs one
        # transition_ended to raise its PGM gains off their all-zero construction
        # default, but that node is created lazily when its group starts — strictly
        # after build() returns. raise_initial_audio_gains() sends it once a caller
        # (see MixerApplication._start()) knows the router exists.

    def _scene_command(self, scene_name: str, scene: MixerScene) -> str:
        scene_def = {"sources": scene.sources}
        if scene.controls:
            scene_def["controls"] = scene.controls
        if scene.routes:
            scene_def["routes"] = scene.routes
        return f"mixer.scene {self.name} {scene_name} {json.dumps(scene_def)}"
