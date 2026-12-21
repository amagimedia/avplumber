"""Config-driven mixer application, output assembly and startup/shutdown.

Importing this module does not load the native engine. Applications supply show
configuration and optionally extend each physical input before the mixer fans it
out to scenes and auxiliary buses.
"""

from __future__ import annotations

from contextlib import ExitStack, suppress
from dataclasses import dataclass, field, replace
import json
import logging
import os
import sys
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable

from . import clipcache
from . import config as mixer_config
from .backend import mixer_backend
from .backends.cuda import RGBA_UPLOAD
from .color import Color, TEN_BIT_FORMATS, default_codec, hdr_metadata, rendition_color, rendition_format
from .config import FEEDS
from .control import BlockingConnection, MixerControl
from .audio_gain import AudioGainController, register_audio_gain_commands
from .dmabuf_inputs import (BrowserStartupUnsettled, dmabuf_cuda_input_nodes, open_windows, paint_windows,
                            refresh_windows, rest_request, wait_for_sockets)
from .dsk import DownstreamKeyer, register_dsk_commands
from ..live_inputs import is_live_input
from .inputs import ALPHA_CODEC_MAP, build_browser_audio, build_input, build_v210_input, build_raw420_input
from .browser_control import BrowserController, register_browser_commands
from .source_control import (SETTABLE_KINDS, SourceController, SourceUrls, chain_teams,
                             register_source_commands, source_pads)
from .input_slots import InputSlots, register_input_commands, release_input_commands
from .janus import (DEFAULT_KEYFRAME_MIN_INTERVAL_MS, JANUS_KEYFRAME_NODE, JanusVideoConfig,
                    RtcpFeedbackGroup, add_nodes, build_janus_output, dpb_options, release_commands)
from ..mpegts_transport import mux_rate, paced_udp_url
from ..srt_wire import srt_sender
from ..transform import transform_output, transform_params


if TYPE_CHECKING:
    from .aux import AuxBuses

log = logging.getLogger("mixer")
# Free VRAM a strict (fallback "none") wipe cache leaves for the show: its budget is the
# library's own size, so this is what keeps a large library from taking the device.
STRICT_WIPE_HEADROOM_MB = 1024.0
DEFAULT_FPS = 30
# Frame keys pause/seek need on each decoded frame (wallclock for resume-at; frame_ts for seek).
PLAYBACK_FRAME_METADATA = ("wallclock", "frame_ts")
# Instance-owned: a global (@) device survives shutdown until CUDA static teardown.
HWACCEL = "mixer_gpu"
# The fallback chain of a CPU-decoded alpha source (alpha.fallback_layout): a layout the GPU
# conversion has no reader for goes through swscale to RGBA and FFmpeg's upload, on the mixer's own
# device (see RGBA_UPLOAD). hwupload is allowed here, and only here: the owner's rule for CPU-decoded
# alpha sources overrides AGENTS.md's "no hwupload" for them, so that nothing that played before the
# native path stops playing.
ALPHA_UPLOAD = RGBA_UPLOAD
# NDI (FFmpeg's libndi_newtek, ENABLE_NDI=1 images): source discovery waits this long when opening.
NDI_INPUT_OPTIONS = {"wait_sources": "5"}
# Continuous cameras must deliver packets. Graphics may hold one picture indefinitely.
NDI_READ_TIMEOUT_S = 2
NDI_DISCONNECT_TIMEOUT_S = 10
# Seconds a network feed (SRT, UDP, RTMP...) may bring nothing before its input fails and the source's
# group restarts with a new connection. Without it a stalled SRT connection (keepalives only, no data:
# the receiver read nothing and the sender held its packets back) waited forever, and a failed one
# (EIO when the sender went away) ended its chain for good. 2 s is ten times a 200 ms SRT latency.
LIVE_READ_TIMEOUT_S = 2
# NDI is paced by arrival, as a network feed: a frame held a frame period absorbs arrival jitter, and
# frames this far ahead of the timeline (anchored on a picture that waited, as during a show's slow
# start) resync it. Held longer, they back up into the input, whose receiver then drops frames, and
# the gaps would hold the next ones longer still.
NDI_EARLY_RESYNC_S = 0.1
# Pacing releases one picture per picture received, so pictures that once queued up in front of it
# (a show's slow start, a stall) stay queued: the chain's queues stay full, every late read loses a
# picture in the receiver, and the source runs a queue's worth behind. More than NDI_BACKLOG_MAX
# frame periods between the picture being paced and the newest one received: the older ones are
# dropped until NDI_BACKLOG_KEEP are left. Between whole periods, so that jitter decides neither.
NDI_BACKLOG_MAX, NDI_BACKLOG_KEEP = 3.5, 1.5
# A live source whose team is pinned to its arrival (a fixed offset: realtime.team.set_offset) holds
# its newest frame its delay after it came. A timestamp jump the engine places late, or a sender's
# burst when it reconnects, would hold every frame longer for the rest of the show (the Jio cameras
# 3.8 s against 2 s, 2026-12-11): held more than this beyond the delay for a second, the backlog is
# dropped and the newest frames keep the delay (realtime "fixed_max_buffered"). Off while unpinned.
FIXED_BACKLOG_MAX_S = 0.2
# Nothing in a show reads what input_rec stamps on decoded frames (realtime's frame counters serve
# its teams and the OBS embedding, speed nodes read frame_ts); stamping costs every hop a copy.
SOURCE_FRAME_METADATA: list = []
MIXER_NAME = "mixer"
ROUTER_GROUP = "mixer_preheat_router"
OUTPUT_GROUP = "output"
# SRT mode=listener blocks avformat open until a caller connects (libsrt listen_timeout
# defaults to infinite). Starting that Output inside OUTPUT_GROUP freezes the whole
# preheat — seen live: client_output open hung for minutes, Setup timed out, SRT.qr
# overflowed on the already-started camera inputs. These chains start after setReady,
# on a daemon thread, so a late client only delays their own leg.
LISTEN_OUTPUT_GROUP = "output_listen"
JANUS_DEFAULT_HOST = "127.0.0.1"
JANUS_DEFAULT_VIDEO_PORT = 5004
JANUS_DEFAULT_VIDEO_PT = 96
JANUS_DEFAULT_VIDEO_SSRC = 0x41565001
JANUS_DEFAULT_VIDEO_BITRATE_KBPS = 4_500
PREHEAT_POLL_INTERVAL_SEC = 0.02
# Going on air: the outputs are released after START_STABLE_SEC (MixerOptions.start_stable_sec) in
# which no compositor missed a deadline and every bus drew; output drops are counted, not gated
# on except for browser shows supervised by Setup, which retry offline on timeout. The
# first 60 output frames of a bus can pass before its frame count is published (4 s at 15 fps),
# so a shorter window waits for that.
START_STABLE_SEC = 10.0
START_STABLE_TIMEOUT_SEC = 60.0
SETTLE_POLL_SEC = 0.5
# Between two passes that release idle browser buffers: a quiet second, a release stalls draws.
SETTLE_WINDOW_SEC = 1.0
SETTLE_TIMEOUT_SEC = 10.0
# A browser buffer nothing has used for this long while the show starts is one the start went
# through and left behind; a window's working buffers come round within a few frames.
IMPORT_PURGE_IDLE_MS = 500
IMPORT_PURGE_PASSES = 4

# Event loops shared by the sources' pacing nodes (realtime, force_fps, smooth_timestamps).
# One loop's cost grows with the square of the sources it paces: each wake-up rescans
# every pending fd wait and every timer insert walks the sorted list. One loop at
# 100 sources used 43 % of a core, delaying realtime's timestamps and holding decoders;
# 4 loops cut that term 16x (about 33 sources each at 130) for three more mostly idle
# threads. Output, aux and wipe pacing keep the "default" loop to themselves.
PACING_LOOPS = 4


@dataclass(frozen=True)
class MixerOptions:
    """Runtime and fallback output settings; the show config owns sources and scenes."""
    output: str | None = None
    output_format: str | None = None
    remote_control_port: int = 7777
    codec: str = "h264_nvenc"
    working_format: str = "nv12"   # compositor/transition sw_format; p210le keeps 10-bit 4:2:2
    bitrate: str = "8M"
    fps: Any = DEFAULT_FPS          # config.parse_rate: an int, or a Fraction such as 30000/1001
    mixer_latency_ms: float | None = None
    mixer_input_poll_ms: int | None = None   # canvas.input_poll_ms; None: compositors wake for every frame
    janus_output: bool = False
    janus_host: str = JANUS_DEFAULT_HOST
    janus_video_port: int = JANUS_DEFAULT_VIDEO_PORT
    janus_video_pt: int = JANUS_DEFAULT_VIDEO_PT
    janus_video_ssrc: int = JANUS_DEFAULT_VIDEO_SSRC
    janus_video_bitrate_kbps: int = JANUS_DEFAULT_VIDEO_BITRATE_KBPS
    keyframe_min_interval_ms: int = DEFAULT_KEYFRAME_MIN_INTERVAL_MS
    janus_rtcp_bind: str = "0.0.0.0"
    janus_rtcp_port: int = 0
    preheat_timeout_sec: float = 60.0
    start_stable_sec: float = START_STABLE_SEC            # clean stretch every compositor must show before the outputs are released
    start_stable_timeout_sec: float = START_STABLE_TIMEOUT_SEC   # time allowed to reach a stable window
    wipe_file: str | None = None         # warm the media wipe chain up with this clip at start
    wipe_color: str = ""                 # explicit SDR override; empty preserves tags with an SDR fallback
    cut_latency_encoder: str = ""        # opt-in cut-to-output observer on this encoder
    prewarm_cut_scenes: tuple[str, ...] = ()  # '*' selects all scene definitions
    wipe_cache_mb: float = 640.0        # GPU clip cache (two 2 s 540x960 wipes take ~0.5 GB); 0 decodes per take
    dmabuf_socket_dir: str = "/tmp/dma-page"
    dmabuf_rest: str = "http://127.0.0.1:9009"
    browser_frame_queue: int | None = None
    max_compositor_layers: int | None = None
    # Optional audio-router node name (any IInputsObjects impl, e.g. audio_mixer).
    # Mixer emits transition_ended / transition_progress to this single name; "" disables it.
    # One name only: to split outputs across several consumers / none, use a fan-out
    # IInputsObjects as this name (see doc/mixer_audio_follow_video.md). With
    # has_audio sources, build_application wires the in-tree audio_mixer under this
    # name unless build_audio_mixer is False -- set it False to supply a different
    # IInputsObjects impl here yourself (e.g. dyremix_mixer); build_application then
    # leaves this name alone and skips the audio_mixer-specific gain controller.
    audio_router_node: str = ""
    build_audio_mixer: bool = True
    # Pause node + named realtime team on every video source's chain, so pause / seek / resume
    # (and resume … at) work without an application monkeypatching build_input. Not on an NDI
    # source's: its plain input node has nothing to pause or seek. Off for demos.
    playback_control: bool = False
    # What mixer.source.set / prepare may give an input: FFmpeg protocol names ("srt", "https";
    # "file" is every file) and absolute directories (the files below them). None: any URL, as
    # the control port's node.param.set takes. Set it when the commands are reachable by others
    # than the operator of the host, e.g. through the REST API (source_control.SourceUrls).
    source_urls: tuple[str, ...] | None = None
    cuda_ipc_inputs: tuple[tuple[str, str], ...] = ()
    cuda_ipc_output: str = ""
    dmabuf_monitor_dir: str = ""
    # With dmabuf_monitor_dir: a Janus AUX bus feeds its local monitor only, without an encoder.
    # For a show watched in the desktop app; a browser cannot play such a bus.
    local_aux_previews: bool = False
    cuda_ipc_slots: int = 12
    wipe_cache_format: str = "raw"
    wipe_cache_fallback: str = "raw"        # "none": a clip not held whole compressed is unavailable, never raw
    # Free VRAM the wipe cache must leave when it allocates. None: 0, or STRICT_WIPE_HEADROOM_MB
    # under fallback "none", where the budget is the library's own size and only this bounds it.
    wipe_cache_headroom_mb: float | None = None

    def __post_init__(self):
        if self.browser_frame_queue is None:
            object.__setattr__(self, "browser_frame_queue", mixer_config.default_browser_frame_queue(self.fps))

    def validate(self) -> None:
        if self.working_format not in mixer_config.WORKING_FORMATS:
            raise ValueError(f"--working-format must be one of {mixer_config.WORKING_FORMATS}")
        if self.wipe_cache_format not in clipcache.FORMATS:
            raise ValueError(f"--wipe-cache-format must be one of {clipcache.FORMATS}")
        if self.wipe_cache_fallback not in clipcache.FALLBACKS:
            raise ValueError(f"--wipe-cache-fallback must be one of {clipcache.FALLBACKS}")
        if self.wipe_cache_fallback == "none" and self.wipe_cache_format != "nvjpeg":
            raise ValueError("--wipe-cache-fallback none requires --wipe-cache-format nvjpeg")
        if self.wipe_color not in ("", "sdr"):
            raise ValueError("--wipe-color supports sdr only; HDR alpha wipes are unsupported")
        if not self.codec.endswith("_nvenc"):
            raise ValueError("--codec must be an NVENC encoder for zero-copy output")
        object.__setattr__(self, "fps", mixer_config.parse_rate(self.fps, "--fps"))
        if not 0 <= self.remote_control_port <= 65535:
            raise ValueError("remote_control_port must be between 0 and 65535")
        SourceUrls(self.source_urls)
        if not 0 <= self.janus_rtcp_port <= 65535:
            raise ValueError("janus_rtcp_port must be between 0 and 65535")
        if self.preheat_timeout_sec <= 0:
            raise ValueError("preheat_timeout_sec must be positive")
        if not 0 <= self.start_stable_sec <= self.start_stable_timeout_sec or self.start_stable_timeout_sec <= 0:
            raise ValueError("start_stable_sec must be at least 0 and start_stable_timeout_sec positive and not below it")
        if (type(self.keyframe_min_interval_ms) is not int
                or not 0 <= self.keyframe_min_interval_ms <= 2_147_483_647):
            raise ValueError("keyframe_min_interval_ms must be a non-negative integer")
        if type(self.browser_frame_queue) is not int or not 1 <= self.browser_frame_queue <= mixer_config.BROWSER_FRAME_QUEUE_MAX:
            raise ValueError(f"--browser-frame-queue must be an integer from 1 to {mixer_config.BROWSER_FRAME_QUEUE_MAX}")
        if self.max_compositor_layers is not None and (type(self.max_compositor_layers) is not int or not 1 <= self.max_compositor_layers <= 2_147_483_647):
            raise ValueError("--max-compositor-layers must be a positive 32-bit integer")
        if self.janus_output:
            if not self.janus_host:
                raise ValueError("janus_host is required for Janus output")
            if not 1 <= self.janus_video_port < 65535:
                raise ValueError("janus_video_port and its RTCP pair must be valid")
            if not 0 <= self.janus_video_pt <= 127:
                raise ValueError("janus_video_pt must be between 0 and 127")
            if not 0 <= self.janus_video_ssrc <= 0xFFFFFFFF:
                raise ValueError("janus_video_ssrc must be a 32-bit unsigned integer")
            if self.janus_video_bitrate_kbps <= 0:
                raise ValueError("janus_video_bitrate_kbps must be positive")


@dataclass(frozen=True)
class SourceContext:
    """A physical input after its configured transform/filter, before fan-out.

    Add processing nodes to ``group`` and return their video edge (or ``edge``
    for an unchanged input). Preserve geometry, storage/color contracts and
    timestamps. Branches that consume video must explicitly split the edge;
    queues do not broadcast to multiple readers.
    """
    avp: Any
    api: object
    source: mixer_config.Source
    index: int
    edge: str
    group: str
    hwaccel: str
    fps: Any


@dataclass(frozen=True)
class SourceInputContext:
    """A physical source before its default input chain is built.

    A ``source_input`` hook receives this once per physical source (including
    sources not in the initial scene). It may build the source's input, decode,
    pacing and alpha chain itself, returning a :class:`SourceInputResult`; return
    ``None`` to let the mixer build its default chain for the source.
    """
    avp: Any
    api: object
    source: mixer_config.Source
    index: int
    group: str
    hwaccel: str
    fps: Any
    cfg: "mixer_config.MixerConfig"
    options: MixerOptions


@dataclass(frozen=True)
class SourceInputResult:
    """The video/audio edges of a ``source_input`` hook's custom chain.

    ``edge`` is the paced video edge (after any alpha/fill upload), shared by
    every scene alias and AUX view. ``audio_edge`` is the paced audio edge for a
    ``has_audio`` source. ``alpha_node`` names the alpha upload/layer node so
    ``mixer.alpha_status`` reports it; omit for a source with no alpha layer.
    """
    edge: str
    audio_edge: str | None = None
    alpha_node: str | None = None


@dataclass
class MixerApplication:
    avp: Any
    mixer: Any
    input_groups: tuple[str, ...]
    input_edges: tuple[str, ...]
    routed_inputs: bool
    preheat_timeout_sec: float
    rtcp_feedback_listener: Any = None
    wipe_file: str | None = None
    wipe_files: tuple[str, ...] = ()
    browser_windows: tuple[str, ...] = ()   # reloaded after the chains start: static pages paint only on load
    dmabuf_rest: str = ""
    aux_buses: AuxBuses | None = None                # pyplumber.mixer.aux.AuxBuses, with a config that has buses
    wipe_cache_mb: float = 640.0            # hold decoded wipes in GPU memory
    wipe_cache_fallback: str = "raw"        # "none": failed clips are reported, the show starts without them
    # Clips the cache could not hold whole, with the reason (fallback "none" only): a take of one
    # is refused by the engine. Filled by the preload; also in mixer.status wipe_cache.failed_clips.
    wipe_cache_unavailable: dict = field(default_factory=dict)
    cut_latency_encoder: str = ""
    prewarm_cut_scenes: tuple[str, ...] = ()
    # (source.id, decoded/resampled audio edge) for every source with has_audio
    # set, fltp/48kHz, not yet connected to anything -- the caller (a demo
    # that wants audio) builds and wires its own audio-router node from these;
    # a plain video-only demo (e.g. this repo's own demos/mixer) just never has any.
    audio_edges: tuple[tuple[str, str], ...] = ()
    held_outputs: tuple[str, ...] = ()      # prefixes of the program's Janus chains, built held
    browser_importers: tuple[str, ...] = ()  # the drm_prime_to_cuda node of every browser source
    browser_input_edges: tuple[str, ...] = ()  # in browser_windows order, for initial paint retries
    delivery_monitor: bool = False
    start_stable_sec: float = START_STABLE_SEC
    start_stable_timeout_sec: float = START_STABLE_TIMEOUT_SEC
    compositor_inputs: tuple[tuple[int, ...], ...] = ()   # a compositor's inputs per input_edges entry; routed: none
    # Input nodes that restart their own group when a read times out (NDI and network feeds, with live_timeout): their
    # failure while the show starts is that restart, not the start's.
    restarting_inputs: tuple[str, ...] = ()
    input_slots: InputSlots | None = None   # a config show's sources, for mixer.input; --input shows: none
    # Record/SRT chains whose Output open waits for a peer (LISTEN_OUTPUT_GROUP); started
    # after setReady so preheat is not blocked on a client that has not connected yet.
    deferred_output_groups: tuple[str, ...] = ()
    absent_inputs: tuple[str, ...] = field(default=(), init=False)   # edges of sources that gave no frame
    failed_inputs: tuple[str, ...] = field(default=(), init=False)   # those of them whose group did not start
    startup: dict | None = field(default=None, init=False)   # how going on air went; `mixer.startup` answers with it
    srt_destinations: tuple[tuple[str, str, int], ...] = field(default=(), repr=False)
    _srt_senders: ExitStack = field(default_factory=ExitStack, init=False, repr=False)
    _startup_error: str | None = field(default=None, init=False, repr=False)
    # Audio edges held empty while preheating, see _drain_preheat_audio: set once the
    # inputs start, emptied again as soon as the router consumes them.
    _audio_preheat_drain: tuple[str, ...] = field(default=(), init=False, repr=False)
    optional_input_edges: tuple[str, ...] = ()
    control_port: int = 0   # the engine's control server (MixerOptions.remote_control_port); 0: none
    # Decoded sources (files, live feeds) start only once everything that reads them runs: compositors,
    # router, encoders, AUX buses, wipes. Started earlier, their realtime pacing releases frames into
    # edges nobody reads yet; the frames come out late, and a realtime team resyncs over and over.
    # Browser pages still start first: the warm-up paints with them. A routed show has no fixed
    # compositor input to release meanwhile, so it starts every source first as before.
    start_sources_last: bool = True
    # Called once every source gave a frame, before the stability window, e.g. to fix a realtime
    # team's offset found with nothing else starting. Control requests are not served yet: use
    # avp.node(...).getObject and executeCommandsFromString.
    after_sources: Callable[["MixerApplication"], None] | None = None

    def control(self) -> MixerControl:
        """The mixer's commands (MixerControl) from this process. The engine runs a command given to it
        in-process (executeCommandsFromString) without handing back its reply, so these go to its own
        control server on loopback, as a remote controller's do: one path for every command."""
        if not self.control_port:
            raise RuntimeError("MixerApplication.control() needs the control server: set remote_control_port")
        return MixerControl(BlockingConnection("127.0.0.1", self.control_port).command, MIXER_NAME)

    def _check_startup(self) -> None:
        if self._startup_error:
            raise RuntimeError(self._startup_error)

    def _drain_preheat_audio(self) -> None:
        """Keep the per-source audio queues empty until the router drains them itself.

        A source's demuxer feeds its video and its audio packets from one node, so a
        full audio queue stops its video too. Nothing reads the audio until
        `audio_router_node` starts, which is after the compositors and the transition
        have to have drawn, so the whole audio chain fills within a second of the
        inputs starting and wedges every demuxer behind it -- the preheat then waits
        for frames that can no longer arrive. The pre-roll discarded here is pre-roll
        the output gate (`start_output`) would drop anyway.
        """
        if not self._audio_preheat_drain:
            return   # no audio to hold back: every preheat poll would otherwise ask for the edges
        edges = self.avp.edges
        for name in self._audio_preheat_drain:
            # Only ever touch an edge the audio chain has already created: asking for one
            # by name creates it, and an audio queue created as the default video type
            # makes its own node fail to start.
            if edges.exists__AudioSamples(name):
                edges.find__AudioSamples(name).clear()

    def _preload_wipes(self) -> None:
        """Decode every wipe once into GPU memory (see pyplumber.mixer.clipcache).

        The loader group is started only here. The player group runs already
        (mixer.start_groups); a take arms it to replay what this left behind.
        A clip that is not cached whole, or that a later clip evicted, fails the start --
        except with fallback "none", where a clip the cache failed is reported (an error log
        line per clip, wipe_cache_unavailable) and the show starts without that wipe.
        """
        self._wait_for_node(f"{MIXER_NAME}_{clipcache.CACHE_NODE}")   # its group starts asynchronously with the mixer's
        clips = tuple(dict.fromkeys(c for c in (self.wipe_file, *self.wipe_files) if c))
        strict = self.wipe_cache_fallback == "none"
        for clip in clips:
            started = time.monotonic()
            try:
                held = clipcache.preload(self.avp, MIXER_NAME, clip, timeout_sec=self.preheat_timeout_sec,
                                         poll_sec=PREHEAT_POLL_INTERVAL_SEC, check=self._check_startup,
                                         strict=strict)
            except clipcache.ClipFailed as failed:
                if not strict:
                    raise
                log.error("WIPE UNAVAILABLE: %s", failed)
                continue
            print(f"wipe cached: {clip} {held['frames']} frames, {held['bytes'] / 1048576:.1f} MiB, "
                  f"{(time.monotonic() - started) * 1000:.0f} ms", flush=True)
        self.wipe_cache_unavailable = clipcache.require_cached(self.avp, MIXER_NAME, clips, strict=strict)
        for clip, why in self.wipe_cache_unavailable.items():
            log.error("WIPE UNAVAILABLE: %s: %s", clip, why)
        if strict:
            status = self.avp.node(f"{MIXER_NAME}_{clipcache.CACHE_NODE}").getObject("status")
            print(f"wipe library: {len(clips) - len(self.wipe_cache_unavailable)} of {len(clips)} clips held, "
                  f"{status['bytes'] / 1048576:.1f} MiB of VRAM, {status['rejections']} rejected frame(s)", flush=True)

    def _deferred_sources(self) -> tuple[str, ...]:
        """The edges of the sources start_sources_last holds back until the show runs."""
        if not (self.start_sources_last and self.compositor_inputs):
            return ()
        browsers = set(self.browser_input_edges)
        return tuple(edge for edge in self.input_edges if edge not in browsers)

    def _start_inputs(self, edges: tuple[str, ...] | None = None) -> tuple[str, ...]:
        """Starts the sources of *edges* (all by default). A source that cannot start stays out of
        the show, which goes on without it; returns the edges of those. With none left there is no
        show to go on."""
        failed = []
        for group, edge in zip(self.input_groups, self.input_edges):
            if edges is not None and edge not in edges:
                continue
            try:
                self.avp.group(group).startNodes()
            except Exception as exc:
                log.warning("Source group %s did not start; the show goes on without it: %s", group, exc)
                failed.append(edge)
        started = self.input_edges if edges is None else edges
        if started and len(failed) == len(started):
            raise RuntimeError(f"no source started; {len(failed)} failed")
        return tuple(failed)

    def _release_absent_inputs(self, held: tuple[str, ...] = ()) -> None:
        """No tick waits for a source that never gave a frame, nor for one not started yet (*held*):
        scenes showing it draw the rest. A held source shows from its first frame on."""
        released = (*self.absent_inputs, *(edge for edge in held if edge not in self.absent_inputs))
        if not released or not self.compositor_inputs:   # a routed input has no fixed input
            return
        index = self.input_edges.index
        if self.input_slots is not None:
            self.input_slots.release_absent([self.input_groups[index(edge)] for edge in released],
                                            [self.input_groups[index(edge)] for edge in self.failed_inputs])
        else:   # an --input show: no slots, and neither AUX buses nor flattened scenes
            self.avp.executeCommandsFromString("\n".join(release_input_commands(
                (f"{MIXER_NAME}_comp_a", f"{MIXER_NAME}_comp_b"),
                [i for edge in released for i in self.compositor_inputs[index(edge)]])))
        if self.absent_inputs:
            log.warning("Going on air without %d source(s): %s", len(self.absent_inputs),
                        ", ".join(self.absent_inputs))

    def _wait_for_edges(self, edges: tuple[str, ...], phase: str, data_type: str | None = None,
                        *, browser_pages: dict[str, str] | None = None,
                        browser_before: dict | None = None,
                        on_ready: Callable[[tuple[str, ...]], None] | None = None,
                        required: bool = True) -> tuple[str, ...]:
        """Waits for a frame on each edge. Returns the edges without one, which only a wait that
        is not `required` can leave: it gives up on them at the timeout instead of raising."""
        deadline = time.monotonic() + self.preheat_timeout_sec
        next_refresh = time.monotonic() + 1
        waiting = set(edges)
        while True:
            self._check_startup()
            self._drain_preheat_audio()
            missing = [edge for edge in edges if self.avp.getEdge(edge, data_type).enqueued_total == 0]
            if on_ready:
                ready = waiting.difference(missing)
                if ready:
                    on_ready(tuple(edge for edge in edges if edge in ready))
                    waiting.difference_update(ready)
            if not missing:
                return ()
            if time.monotonic() >= deadline:
                if not required and len(missing) < len(edges):
                    return tuple(missing)
                raise RuntimeError(
                    f"mixer preheat timed out during {phase}; "
                    f"{len(missing)}/{len(edges)} edges have no frame, first={missing[0]}"
                )
            if browser_pages and time.monotonic() >= next_refresh:
                # Groups start asynchronously: a static page can finish its only paint
                # before its receiver connects. Once delivery starts, wait for CUDA:
                # reloading a page already sending frames churns its allocation pool.
                browser_now = self._browser_snapshot()
                retry = [browser_pages[edge] for edge in missing if edge in browser_pages]
                if browser_before is not None and browser_now is not None:
                    retry = [name for name in retry if browser_now.get(name, {}).get("txFrameCount", 0)
                             <= browser_before.get(name, {}).get("txFrameCount", 0)]
                refresh_windows(self.dmabuf_rest, retry)
                next_refresh = time.monotonic() + 1
            time.sleep(PREHEAT_POLL_INTERVAL_SEC)

    def _wait_for_node(self, name: str) -> None:
        deadline = time.monotonic() + self.preheat_timeout_sec
        while not self.avp.node(name).isWorking:
            self._check_startup()
            self._drain_preheat_audio()
            if time.monotonic() >= deadline:
                raise RuntimeError(f"mixer preheat timed out starting node {name}")
            time.sleep(PREHEAT_POLL_INTERVAL_SEC)

    def start(self) -> None:
        # Control requests wait for setReady(), so Setup cannot inspect failed nodes
        # while preheating. Abort here on the native error instead of waiting for frames.
        original = self.avp.on_exception
        self._startup_error = None
        def failed(name, kind, message):
            if self._startup_error is None and name not in self.restarting_inputs:
                self._startup_error = f"Mixer startup failed at {name} ({kind}): {message}"
            original(name, kind, message)
        self.avp.on_exception = failed
        try:
            for name, destination, rate in self.srt_destinations:
                wire = self._srt_senders.enter_context(srt_sender(destination))
                url = paced_udp_url(wire, rate)
                self.avp.executeCommandsFromString(f"node.param.set {name} url {json.dumps(url)}")
            self._start()
        except BaseException:
            self._srt_senders.close()
            raise
        finally:
            self.avp.on_exception = original

    def _start(self) -> None:
        started = time.monotonic()
        browser_before = self._browser_snapshot() if self.browser_windows else None
        with ExitStack() as painting:
            windows = list(self.browser_windows)
            pages = dict(zip(self.browser_input_edges, windows))
            paused = set()
            def pause_ready(edges):
                ids = [pages[edge] for edge in edges if edge in pages]
                if ids:
                    paint_windows(self.dmabuf_rest, ids, False)
                    paused.update(ids)
            if self.browser_windows:
                def resume_painting(_type, failure, _traceback):
                    try:
                        paint_windows(self.dmabuf_rest, windows, True)
                    except Exception as exc:
                        if failure is None:
                            raise
                        # The startup error stays the one reported.
                        log.warning("Browser painting did not resume after the failed start: %s", exc)
                painting.push(resume_painting)
            self._audio_preheat_drain = tuple(edge for _source, edge in self.audio_edges)
            held = self._deferred_sources()
            first = tuple(edge for edge in self.input_edges if edge not in held)
            failed = self._start_inputs(first) if first else ()
            if windows:
                refresh_windows(self.dmabuf_rest, windows)
            # Freeze each page once its own first frame is usable; waiting for the
            # slowest decoder lets early pages churn through entire capture pools.
            waiting = tuple(edge for edge in first
                            if edge not in failed and edge not in self.optional_input_edges)
            silent = self._wait_for_edges(waiting, "input readiness", browser_pages=pages, required=False,
                                          browser_before=browser_before, on_ready=pause_ready if windows else None)
            optional = tuple(edge for edge in self.optional_input_edges if edge not in held)
            self.absent_inputs, self.failed_inputs = (*failed, *silent, *optional), failed
            log.info("Inputs ready: %d in %.1f s%s", len(waiting) - len(silent), time.monotonic() - started,
                     f"; {len(held)} decoded source(s) held until the show runs" if held else "")
            remaining = [name for name in windows if name not in paused]
            if remaining:
                paint_windows(self.dmabuf_rest, remaining, False)
            self._warm_outputs(held)
            # Painting is still paused: retire every unused startup allocation before
            # capture can refill the pool, including buffers released by the last AUX.
            self._purge_idle_imports(wait=True, idle_ms=0)
        if held:
            self._start_held_sources(held)
        if self.after_sources is not None:
            try:   # a failed follow-up step is reported, never a failed start
                self.after_sources(self)
            except Exception:
                log.exception("after_sources failed; the show starts without it")
        self._go_on_air()
        # Warm-up counters are retained separately from the on-air measurement baseline.
        self.avp.registerControlCommand("mixer.startup", lambda _arg: json.dumps(self.startup) + "\n", True, True)
        self.avp.setReady()
        # SRT listener Outputs block open until a caller connects: start them off the preheat
        # thread so Setup sees ready regardless of whether a client is dialed in yet.
        for group in self.deferred_output_groups:
            threading.Thread(target=self.avp.group(group).startNodes, name=f"start-{group}",
                             daemon=True).start()
        log.info("Generic mixer preheat complete: compositors and transition ready in %.1f s",
                 time.monotonic() - started)

    def _aux_pads(self, edges: tuple[str, ...]) -> list[int]:
        """The AUX buses' inputs (pads) of the sources of *edges*."""
        if self.input_slots is None:   # an --input show has no AUX buses
            return []
        groups = {self.input_groups[self.input_edges.index(edge)] for edge in edges}
        return [slot.pad for slot in self.input_slots.slots.values() if slot.group in groups and slot.pad >= 0]

    def _start_held_sources(self, held: tuple[str, ...]) -> None:
        """Starts the decoded sources together, now that everything reading them runs, and waits for
        a frame from each. The stability window (_go_on_air) comes after, with them decoding."""
        started = time.monotonic()
        failed = self._start_inputs(held)
        waiting = tuple(edge for edge in held if edge not in failed and edge not in self.optional_input_edges)
        silent = self._wait_for_edges(waiting, "source readiness", required=False) if waiting else ()
        optional = tuple(edge for edge in self.optional_input_edges if edge in held)
        absent = (*failed, *silent, *optional)
        self.failed_inputs = (*self.failed_inputs, *failed)
        if absent:
            # Released while held already: nothing waits for them, the slots learn which failed.
            self.absent_inputs = (*self.absent_inputs, *absent)
            if self.input_slots is not None and failed:
                index = self.input_edges.index
                self.input_slots.release_absent([self.input_groups[index(edge)] for edge in absent],
                                                [self.input_groups[index(edge)] for edge in failed])
            log.warning("Going on air without %d source(s): %s", len(absent), ", ".join(absent))
        log.info("Decoded sources ready: %d of %d in %.1f s", len(waiting) - len(silent), len(held),
                 time.monotonic() - started)

    def _warm_outputs(self, held: tuple[str, ...] = ()) -> None:
        # Browser inputs repeat their first usable frames while CUDA surface pools open.
        self._purge_idle_imports(wait=True, idle_ms=0)
        if self.routed_inputs:
            self.avp.group(ROUTER_GROUP).startNodes()
            self._wait_for_node("layout_preheat_router")
        self.mixer.initialize_routes()
        self.mixer.start_groups()
        for node in (
            "mixer_comp_a",
            "mixer_comp_b",
            "mixer_otm_scene_a",
            "mixer_otm_scene_b",
            "mixer_out_sel_transition",
        ):
            self._wait_for_node(node)
        self._release_absent_inputs(held)
        self.mixer.begin_transition_preheat()
        try:
            self._wait_for_edges(("mixer_trans_out",), "transition warm-up")
        finally:
            self.mixer.finish_transition_preheat()
        self.mixer.start_output()
        # From here the router reads the per-source audio itself, and an audio edge has one
        # reader: clearing it from this thread once the router's own thread exists races its
        # peek/pop over the same queue. Stop before the group that holds the router starts,
        # not after it reports working -- the router drains the backlog on its first block.
        self._audio_preheat_drain = ()
        self.avp.group(OUTPUT_GROUP).startNodes()
        if self.mixer.audio_router_node:
            self._wait_for_node(self.mixer.audio_router_node)
            self.mixer.raise_initial_audio_gains()
        self._wait_for_edges(("mixer_final_out",), "program output")
        if self.wipe_cache_mb:
            self._preload_wipes()
        else:
            for wipe_file in dict.fromkeys((self.wipe_file, *self.wipe_files)):
                if wipe_file:
                    self.mixer.warmup_wipe(wipe_file)
        if self.rtcp_feedback_listener is not None:
            self.rtcp_feedback_listener.start()
        if self.cut_latency_encoder:
            self._wait_for_node(self.cut_latency_encoder)
            self.avp.executeCommandsFromString("mixer.measurements " + json.dumps({
                "mixer": MIXER_NAME, "encoder": self.cut_latency_encoder,
            }))
        if self.prewarm_cut_scenes:
            scenes = self.mixer.scenes() if self.prewarm_cut_scenes == ("*",) else list(self.prewarm_cut_scenes)
            self.avp.executeCommandsFromString("mixer.prewarm " + json.dumps({"mixer": MIXER_NAME, "scenes": scenes}))
        if self.aux_buses:
            # Encoder initialization stalls the shared CUDA context. Let each bus
            # drain its first frames before opening the next one's surface pool.
            self._purge_idle_imports(wait=True, idle_ms=0)
            def ready(bus):
                if held:   # a bus's compositor exists only once it started: no tick of it waits for them
                    self._wait_for_node(bus.node_name)
                    self.avp.executeCommandsFromString("\n".join(release_input_commands(
                        (bus.node_name,), self._aux_pads(held))))
                self._wait_for_aux_output(bus)
            self.aux_buses.start(ready)
        self._check_startup()

    def _wait_for_aux_output(self, bus):
        if bus.on_demand:
            # The listening socket is ready before the first viewer connects.
            self._wait_for_node("monitor_" + bus.prefix)
        elif bus.local:
            self._wait_for_edges((bus.output_edge,), "auxiliary output")
        else:
            self._wait_for_edges((f"{bus.prefix}_encoded",), "auxiliary output", "packet")

    def _go_on_air(self) -> None:
        """Release the show once it has been stable.

        Until here every Janus output was held: the buses ran against the clock while the sources,
        the wipes and the encoders came up, each encoder that opened stalling the draws of the
        buses already running, and none of that was sent (output `hold` takes the packets and
        writes nothing). A deadline missed before this point is counted, never seen. The outputs
        are released only after start_stable_sec in which no compositor missed a deadline and
        every bus drew, so the load of starting (decoder opens, CUDA contexts, browser pages, raw
        files being page-locked) has calmed down before anything goes out; after
        start_stable_timeout_sec a managed browser show reports failure to Setup while its
        outputs are still held. Other shows release with a warning and `settled` false. The
        compositors count from zero first, then the outputs start together on a key frame: what
        viewers get and what the counters say both begin with the stable show, and nothing on air
        is ever reset away. What the start counted is kept in `startup` (`mixer.startup`)."""
        program = [f"{MIXER_NAME}_comp_a", f"{MIXER_NAME}_comp_b"]
        # A flattened scene's node is a bus of its own here: it has to draw and to settle before
        # the outputs are released, and counts its deadlines from zero with the others.
        buses = [*(f"{bus.prefix}_comp" for bus in self.aux_buses or ()), *_flatten_nodes(self.mixer)]
        compositors = [*program, *buses]
        # A release stalls draws, and buffers still go out of use while the last buses come up:
        # release, let the show settle, and look again until a pass finds nothing left.
        for _ in range(IMPORT_PURGE_PASSES):
            if not self._purge_idle_imports(wait=True):
                break
            self._wait_until_settled(compositors, SETTLE_WINDOW_SEC, SETTLE_TIMEOUT_SEC)
        # The PVW slot is built with no active input and does not tick until a scene is loaded
        # into it: one program slot drawing is the program drawing. An unwatched atlas may stay idle.
        on_demand = {bus.node_name for bus in self.aux_buses or () if bus.on_demand}
        ticking = [tuple(program), *((bus,) for bus in buses if bus not in on_demand)]
        managed_browser = bool(self.browser_windows and "AVP_MIXER_STARTUP_FD" in os.environ)
        report = self._wait_until_settled(compositors, self.start_stable_sec, self.start_stable_timeout_sec,
                                          ticking, strict=managed_browser)
        if managed_browser and not report["settled"]:
            raise BrowserStartupUnsettled(BrowserStartupUnsettled.prefix + report["reason"])
        prefixes = [*self.held_outputs, *(bus.prefix for bus in self.aux_buses or () if bus.listener)]   # the held Janus buses
        browser = self._browser_snapshot()
        self.avp.executeCommandsFromString("\n".join(
            [f"node.object.set {node} reset_counters true" for node in compositors]
            + [release_commands(prefix) for prefix in prefixes]
            + (["node.object.set mixer_delivery enabled true"] if self.delivery_monitor else [])))
        counters = report["counters"].values()
        warm_up = {key: sum(c[key] for c in counters) for key in ("missed_deadlines", "output_drops")}
        self.startup = {**report, "outputs": len(prefixes), "warm_up": warm_up, "released_at": time.time(),
                        "browser_windows": browser, "stable_sec": self.start_stable_sec,
                        "timeout_sec": self.start_stable_timeout_sec}
        stability = (f"stable for {self.start_stable_sec:g} s" if report["settled"] else
                     f"never stable for {self.start_stable_sec:g} s ({report['reason']})")
        log.log(logging.INFO if report["settled"] else logging.WARNING,
                "On air after %.1f s: %d outputs released; %s; the start's %d missed deadlines "
                "and %d output drops are not counted", report["waited_sec"], len(prefixes), stability,
                warm_up["missed_deadlines"], warm_up["output_drops"])

    def _browser_snapshot(self) -> dict | None:
        """Browser counters for startup delivery and the on-air measurement baseline."""
        if not (self.browser_windows and self.dmabuf_rest):
            return None
        try:
            status = rest_request(self.dmabuf_rest, "GET", "/status", timeout=5) or {}
            return {window["id"]: window.get("stats") or {} for window in status.get("windows") or []}
        except Exception as exc:
            log.warning("Browser counters unavailable (%s)", exc)
            return None

    def _purge_idle_imports(self, wait: bool = False, *, idle_ms: int = IMPORT_PURGE_IDLE_MS) -> int:
        """Release the browser buffers the start-up went through and no longer uses.

        While a show starts, a browser window goes through two or three times the buffers it
        settles on. The importers keep each registered for seconds after its last use, which holds
        gigabytes of GPU memory at the moment the show needs most, and then release them one by
        one, each release stalling every draw: after the outputs are on air unless it happens here.
        With *wait*, returns once the releases are done, with how many there were."""
        if not self.browser_importers:
            return 0
        def stats():
            importers = (self.avp.node(node) for node in self.browser_importers)
            return [(importer.getObject("import_stats") if importer is not None else None) or {} for importer in importers]
        expired = lambda: sum(s.get("expired", 0) for s in stats())
        before = expired() if wait else 0
        self.avp.executeCommandsFromString("\n".join(
            f"node.object.set {node} purge_idle {idle_ms}" for node in self.browser_importers))
        if not wait:
            return 0
        # Every wait inside the preheat keeps the audio queues empty while it blocks: this one
        # runs with the inputs already feeding, so leaving them unread for the settle timeout
        # fills them and stops each source's demuxer -- and its video with it.
        self._drain_preheat_audio()
        time.sleep(0.3)   # an importer looks for a request four times a second
        deadline = time.monotonic() + SETTLE_TIMEOUT_SEC
        while time.monotonic() < deadline:
            self._check_startup()
            self._drain_preheat_audio()
            if not any(s.get("instance_cleanup_pending") for s in stats()[:1]):
                break
            time.sleep(PREHEAT_POLL_INTERVAL_SEC)
        return expired() - before

    def _counters(self, compositors) -> dict | None:
        """Each compositor's published counters, {node: {missed_deadlines, output_drops, frames}},
        for those that report playout counters; None when none does (an engine without them has
        nothing to wait for). `missed_deadlines` is published at once when one is missed,
        `output_drops` as it happens, `frames` every 60 output frames."""
        counters = {}
        for node in compositors:
            compositor = self.avp.node(node)
            try:
                status = (compositor.getObject("status") if compositor is not None else None) or {}
            except RuntimeError:
                # A compositor that stopped with an error is gone: report why it stopped. A flattened
                # scene is drawn from the first tick a consumer asks for, so a bus that cannot take
                # its frame may fail after the preheat, while the start is waiting here.
                self._check_startup()
                raise
            if "playout" in status:
                counters[node] = {"missed_deadlines": status["playout"].get("missed_deadlines", 0),
                                  "output_drops": status.get("output_drops", 0),
                                  "frames": status["playout"].get("frames", 0)}
        return counters or None

    def _wait_until_settled(self, compositors, window_sec: float, timeout_sec: float, ticking=(), *, strict=False) -> dict:
        """Wait for *window_sec* in which no compositor missed a deadline, and in which, for every
        group of names in *ticking*, one of them drew frames. Strict mode also requires all
        compositor counters and restarts the window on an output drop. Gives up *timeout_sec* after it began. Returns ``settled`` (whether the window was
        seen), ``waited_sec``, ``reason`` (what kept it waiting, "" when settled) and ``counters``
        (every compositor's, as last read)."""
        at_start = self._counters(compositors)
        if at_start is None and not strict:
            return {"settled": True, "waited_sec": 0.0, "reason": "", "counters": {}}
        at_start = at_start or {}
        started = window_started = time.monotonic()
        deadline = started + timeout_sec
        counters, reason = at_start, ""
        while True:
            self._check_startup()
            time.sleep(SETTLE_POLL_SEC)
            now = time.monotonic()
            sample = self._counters(compositors)
            if strict and (not sample or set(sample) != set(compositors)):
                reason = "missing compositor startup counters"
                window_started, at_start = now, {}
                if now >= deadline:
                    return {"settled": False, "waited_sec": now - started, "reason": reason, "counters": {}}
                continue
            counters = sample or counters
            if strict and set(at_start) != set(compositors):
                window_started, at_start = now, counters
            late = {node: {key: counters[node][key] - at_start[node][key] for key in ("missed_deadlines", "output_drops")}
                    for node in counters if node in at_start
                    and (counters[node]["missed_deadlines"] > at_start[node]["missed_deadlines"] or
                         (strict and counters[node]["output_drops"] > at_start[node]["output_drops"]))}
            if late:
                window_started, at_start = now, counters
                node, delta = max(late.items(), key=lambda item: sum(item[1].values()))
                reason = (f"{node} missed {delta['missed_deadlines']} deadlines and dropped {delta['output_drops']} frames"
                          f"{f' ({len(late)} compositors did)' if len(late) > 1 else ''}")
            elif now - window_started >= window_sec:
                drew = lambda node: node in counters and (node not in at_start or counters[node]["frames"] > at_start[node]["frames"])
                idle = [group for group in ticking if any(node in counters for node in group) and not any(map(drew, group))]
                if not idle:
                    return {"settled": True, "waited_sec": now - started, "reason": "", "counters": counters}
                reason = f"{' or '.join(idle[0])} drew no frame in {now - window_started:.0f} s"
            if now >= deadline:
                return {"settled": False, "waited_sec": now - started, "reason": reason, "counters": counters}

    def stop(self) -> None:
        started = time.monotonic()
        log.info("Stopping the graph")
        if self.aux_buses:
            self.aux_buses.stop()
        if self.rtcp_feedback_listener is not None:
            self.rtcp_feedback_listener.stop()
        # After a panic the graph is already shutting down under the manager lock and its groups
        # are stopping; group() would only wait for that. shutdown() below waits for it anyway.
        if self.avp.manager.shouldWork:
            # shutdown() stops one group after another, so a large show took minutes; stopNodes()
            # only signals the group's own thread. Asking every input and aux group first leaves
            # shutdown() joining groups that stop concurrently (its group order was never defined).
            for group in (*self.input_groups, *(bus.group for bus in self.aux_buses or ())):
                self.avp.group(group).stopNodes()
        try:
            self.avp.shutdown()
        finally:
            self._srt_senders.close()
        log.info("Graph stopped in %.1f s", time.monotonic() - started)


def load_avp_api():
    from pyplumber import AVPlumber
    from pyplumber.mixer import MixerGraphBuilder
    from pyplumber.node import (
        AssumeVideoFormat,
        Bsf,
        BroadcastMpegtsOutput,
        CudaToV210,
        CudaTransform,
        AudioMixer,
        DecAudio,
        DecVideo,
        Demux,
        DrmPrimeToCuda,
        EncAudio,
        EncVideo,
        FilterAudio,
        FilterVideo,
        ForceFPS,
        ForceKeyFrame,
        Input,
        InputRec,
        IpcDmabufSource,
        IpcDmabufSink,
        MixerCompositor,
        MixerKeyer,
        MixerDelivery,
        Mux,
        MuxNb,
        OneToMany,
        Output,
        OutputNb,
        Pause,
        PreheatVideoRouter,
        RawVideoFileCuda,
        Realtime,
        RepeatLastFrame,
        ResampleAudio,
        ResampleAudioForwardChannels,
        SmoothTimestamps,
        Split,
        PackedToCuda,
    )
    from pyplumber.rtcp_feedback import RtcpFeedbackListener

    return SimpleNamespace(
        AVPlumber=AVPlumber,
        MixerGraphBuilder=MixerGraphBuilder,
        AssumeVideoFormat=AssumeVideoFormat,
        Bsf=Bsf,
        BroadcastMpegtsOutput=BroadcastMpegtsOutput,
        CudaToV210=CudaToV210,
        CudaTransform=CudaTransform,
        AudioMixer=AudioMixer,
        DecAudio=DecAudio,
        DecVideo=DecVideo,
        Demux=Demux,
        DrmPrimeToCuda=DrmPrimeToCuda,
        EncAudio=EncAudio,
        EncVideo=EncVideo,
        FilterAudio=FilterAudio,
        FilterVideo=FilterVideo,
        ForceFPS=ForceFPS,
        ForceKeyFrame=ForceKeyFrame,
        Input=Input,
        InputRec=InputRec,
        IpcDmabufSource=IpcDmabufSource,
        IpcDmabufSink=IpcDmabufSink,
        MixerCompositor=MixerCompositor,
        MixerKeyer=MixerKeyer,
        MixerDelivery=MixerDelivery,
        Mux=Mux,
        MuxNb=MuxNb,
        OneToMany=OneToMany,
        Output=Output,
        OutputNb=OutputNb,
        Pause=Pause,
        PreheatVideoRouter=PreheatVideoRouter,
        RawVideoFileCuda=RawVideoFileCuda,
        Realtime=Realtime,
        RepeatLastFrame=RepeatLastFrame,
        ResampleAudio=ResampleAudio,
        ResampleAudioForwardChannels=ResampleAudioForwardChannels,
        RtcpFeedbackListener=RtcpFeedbackListener,
        SmoothTimestamps=SmoothTimestamps,
        Split=Split,
        PackedToCuda=PackedToCuda,
    )


def _playback_input_kwargs(pause_team: str, sync_team: str, *, frame_metadata,
                           input_params: dict | None = None) -> dict:
    """Args that give ``build_input`` a pause node and a seekable realtime team (studio playout)."""
    return {
        "pause_team": pause_team,
        "sync_team": sync_team,
        "input_params": {**(input_params or {}), "pause_team": pause_team},
        "pause_params": {"pass_on_seek": False},
        "frame_metadata": sorted(set(frame_metadata or ()) | set(PLAYBACK_FRAME_METADATA)),
    }


def infer_output_format(output: str, explicit_format: str | None = None) -> str:
    if explicit_format:
        return explicit_format
    lowered = output.lower()
    if lowered.startswith("rtmp://") or lowered.endswith(".flv"):
        return "flv"
    if lowered.startswith(("srt://", "udp://")) or lowered.endswith(".ts"):
        return "mpegts"
    if lowered.endswith(".mp4"):
        return "mp4"
    if lowered.endswith((".mkv", ".webm")):
        return "matroska"
    raise ValueError("cannot infer output format; pass --output-format")


def _refuse_overridden_options(options: MixerOptions, cfg: "mixer_config.MixerConfig") -> None:
    """The show owns its canvas and, when it has renditions, its outputs. An option changed from its
    default to something else would be ignored, so it is an error instead."""
    defaults = type(options)()
    conflicts = [f"{name}={getattr(options, name)!r} (the show has {value!r})"
                 for name, value in (("fps", cfg.fps), ("working_format", cfg.working_format),
                                     ("max_compositor_layers", cfg.max_compositor_layers))
                 if getattr(options, name) not in (getattr(defaults, name), value)]
    if cfg.renditions:
        conflicts += [f"{name}={getattr(options, name)!r} (the show's renditions are its outputs)"
                      for name in ("output", "codec", "bitrate") if getattr(options, name) != getattr(defaults, name)]
    if conflicts:
        raise ValueError("options the show overrides: " + ", ".join(conflicts))


def _decoder_params(source: "mixer_config.Source", cfg: "mixer_config.MixerConfig") -> dict:
    """A CUarray decoder whose pool would take the show's decoder pools past
    canvas.decoder_pool_budget_mib fails at open, by name, before the device runs out of memory."""
    params = source.decoder_params
    if params and cfg.decoder_pool_budget_mib:
        params = {**params, "pool_budget_mib": cfg.decoder_pool_budget_mib}
    return params


def _add_flatten_slots(mixer, cfg) -> None:
    """Registers the show's flatten slots with the builder, after the declared sources, and the
    flattened scene each draws at start."""
    from .flatten import start_flatten
    inputs = [s.id for s in cfg.declared_sources]
    for k, slot in enumerate(cfg.flatten_slots):
        mixer.add_flatten_slot([mixer_config.alias_name(mixer_config.slot_pad(k), a) for a in range(1, slot.aliases + 1)],
                               inputs, slot.inputs)
        if slot.scene:
            start_flatten(mixer, cfg, k)


def _flatten_nodes(mixer) -> tuple:
    """The nodes of *mixer*'s flattened scenes; none where there is no builder that renders any."""
    return tuple(getattr(mixer, "flatten_nodes", tuple)())


def _register_flatten_commands(avp, mixer, cfg):
    from .flatten import register_flatten_commands
    return register_flatten_commands(avp, mixer, cfg)


def _input_group(index: int) -> str:
    return f"input_{index}"


def _pacing_loop(index: int) -> str:
    return f"pacing_{index % PACING_LOOPS}"


def _init_avp(avp_options, api, on_error: ExitStack):
    """AVPlumber instance + control server + CUDA hwaccel — shared by both the
    --input and --config build paths. A failed or interrupted build shuts it down."""
    avp = api.AVPlumber()
    on_error.callback(avp.shutdown)
    if avp_options.remote_control_port:
        avp.enableControlServer(avp_options.remote_control_port)
    avp.executeCommandsFromString(f'hwaccel.init {{ "name": "{HWACCEL}", "type": "cuda" }}')
    # The queue rounds to 2**n - 1 slots: requesting 4 retains up to 7 frames.
    avp.edges.planCapacity("*", 3)
    return avp


def _make_builder(avp, api, options, *, canvas, fps, working_format, color: Color | str = "sdr", wipe_color=None):
    """The mixer builder, configured identically for both build paths (canvas,
    rate and working_format are the only per-path differences)."""
    return api.MixerGraphBuilder(
        avp, name=MIXER_NAME, canvas=canvas, fps=mixer_config.rate_pair(fps),
        latency_ms=options.mixer_latency_ms, input_poll_ms=options.mixer_input_poll_ms,
        hwaccel=HWACCEL, enable_wipe=True,
        max_compositor_layers=options.max_compositor_layers or mixer_config.DEFAULT_MAX_COMPOSITOR_LAYERS,
        defer_initial_routes=True, defer_output=True,
        keyframe_node=JANUS_KEYFRAME_NODE if options.janus_output else None,
        audio_router_node=options.audio_router_node or None,
        cache_wipes_mb=options.wipe_cache_mb or None, wipe_cache_format=options.wipe_cache_format,
        wipe_cache_fallback=options.wipe_cache_fallback,
        wipe_cache_headroom_mb=(options.wipe_cache_headroom_mb if options.wipe_cache_headroom_mb is not None else
                                STRICT_WIPE_HEADROOM_MB if options.wipe_cache_fallback == "none" else None),
        working_format=working_format, color=color,
        wipe_color=options.wipe_color or wipe_color)


def _kbps(bitrate: str) -> int:
    """``--bitrate`` in FFmpeg notation (``8M``, ``6000k`` or bit/s) as kbit/s."""
    scale = {"k": 1, "K": 1, "M": 1000}.get(bitrate[-1])
    return int(float(bitrate[:-1]) * scale) if scale else int(bitrate) // 1000


def _ndi_input(source):
    options = dict(NDI_INPUT_OPTIONS)
    if source.extra_ips:
        options["extra_ips"] = source.extra_ips
    if source.alpha:
        options["color_format"] = "bgra"  # keep one format when graphics turn opaque
    timeout = NDI_READ_TIMEOUT_S
    if source.capture_cadence == "on_change":
        # The device polls the connection even during a blocking read. A negative
        # packet timeout still keeps group restart on errors and the bounded probe.
        options["disconnect_timeout"] = str(NDI_DISCONNECT_TIMEOUT_S)
        timeout = -1
        if not source.has_audio:
            # One raw frame supplies all video parameters. Never wait for a second
            # picture in stream discovery, or let an audio packet win that probe.
            options.update(video_only="1", probesize="32")
    return {"input_params": {"format": "libndi_newtek", "options": options}, "live_timeout": timeout}


def _flag_renditions(options: MixerOptions, width: int, height: int) -> tuple:
    """``--output`` / ``--janus-output`` as renditions: a ``program`` record file
    at the CLI codec and bitrate, and a ``janus`` stream whose codec follows depth."""
    record = mixer_config.Rendition("program", options.output or "", width, height, options.fps,
                                    _kbps(options.bitrate), options.codec, preset="p3")
    janus = mixer_config.Rendition("janus", "janus", width, height, options.fps, options.janus_video_bitrate_kbps)
    return tuple(r for r, wanted in ((record, options.output), (janus, options.janus_output)) if wanted)


def _hdr_metadata(r: "mixer_config.Rendition", target) -> dict | None:
    """HDR10 static metadata for a PQ output; nvenc emits the SEIs from it. HLG carries none."""
    return hdr_metadata(r.tonemap_peak * 100, max_cll=r.max_cll, max_fall=r.max_fall) if target.transfer == "pq" else None


def _is_srt_listener(url: str) -> bool:
    """True when opening *url* waits for a peer (FFmpeg libsrt mode=listener; default is caller)."""
    lower = url.lower()
    return lower.startswith("srt://") and ("mode=listener" in lower or "mode=1" in lower)


def _build_record_output(avp, api, edge: str, r: "mixer_config.Rendition", *, codec: str,
                         enc_format: str, color: dict, output_format=None, hdr_metadata=None,
                         prefix: str = "", group: str = OUTPUT_GROUP, failure_mode: str = "panic",
                         audio_edge: str | None = None) -> None:
    """``force_fps -> assume_format -> nvenc -> mux -> output``, nodes named ``<prefix or id>_*``.
    An MXL target is packed to v210 on the GPU instead of encoded (``cuda_to_v210`` in place of
    ``assume_format -> nvenc``) and published as the video flow ``r.flow`` of the domain ``r.url``.

    *audio_edge*, when given, is an already-encoded audio bitstream (e.g. AAC) muxed alongside
    the video into the same ``Output``; it is ignored for an MXL target (no audio in an MXL
    video flow)."""
    name = lambda suffix: f"{prefix or r.id}_{suffix}"  # noqa: E731
    mxl = r.target == "mxl"
    output_format = "mxl" if mxl else infer_output_format(r.target, output_format)
    live_ts = output_format == "mpegts" and r.target.lower().startswith(("srt://", "udp://"))
    bitrate = f"{r.bitrate_kbps}k"
    profile = r.profile or (("main10" if enc_format in TEN_BIT_FORMATS else "main") if "hevc" in codec else "high")
    gop = max(1, round(r.fps)) * 2
    # Host sync (AVP_CLOCK_ORIGIN=tai): an MPEG-TS stream (SRT, UDP, .ts) is stamped on the shared
    # show timeline and keyframed on the same show frames as the other host's (mux show_time,
    # enc_video show_keyframes; forced-idr makes NVENC's forced picture an IDR). MPEG-TS wraps the
    # large show timestamps the same way on both hosts; an MP4 or FLV would start months in.
    show = os.environ.get("AVP_CLOCK_ORIGIN") == "tai" and output_format == "mpegts"
    output_kind = "BroadcastMpegtsOutput" if live_ts else "Output"
    output_params = {"video_bps": r.bitrate_kbps * 1000} if live_ts else {}
    add_nodes(avp, api, [
        # The MXL muxer writes each packet to the next grain, so force_fps's constant rate is the flow's.
        ("ForceFPS", {"name": name("fps"), "src": edge, "dst": name("fps"), "fps": mixer_config.rate_text(r.fps)}),
        *([("CudaToV210", {"name": name("pack"), "src": name("fps"), "dst": name("encoded"),
                           "width": r.width, "height": r.height, "fps": mixer_config.rate_text(r.fps)})] if mxl else [
        ("AssumeVideoFormat", {"name": name("format"), "src": name("fps"), "dst": name("video"),
                               "width": r.width, "height": r.height, "pixel_format": "cuda",
                               "real_pixel_format": enc_format}),
        ("EncVideo", {"name": name("encoder"), "src": name("video"), "dst": name("encoded"),
                      "codec": codec, "hwaccel": HWACCEL,
                      **({"hdr_metadata": hdr_metadata} if hdr_metadata else {}),
                      **({"show_keyframes": {"every": gop, "rate": mixer_config.rate_text(r.fps)}} if show else {}),
                      "options": {"b": bitrate, "maxrate": bitrate, "bufsize": bitrate,
                                  "g": gop, "bf": 0, "preset": r.preset,
                                  "tune": "ll", "profile": profile, **dpb_options(r.dpb_size), **color,
                                  **({"forced-idr": 1} if show else {})}})]),
        ("Mux", {"name": name("mux"),
                 "src": [name("encoded"), audio_edge] if audio_edge and not mxl else [name("encoded")],
                 "dst": name("muxed"), "ts_sort_wait": 0,
                 **({"show_time": True} if show else {})}),
        (output_kind, {**output_params,
                    "name": name("output"), "src": name("muxed"), "url": r.url if mxl else r.target,
                    "format": output_format, **({"options": {"video_flow_id": r.flow}} if mxl else {}),
                    "auto_restart": failure_mode}),
    ], group=group)


def _rendition_target(r, working_format, color):
    """Encoder and color contract of a rendition, from the canvas when it declares neither."""
    codec = r.codec or default_codec(working_format)
    return codec, rendition_color(color, codec, r.color or None, r.tonemap)


RECORD_AUDIO_BITRATE_KBPS = 192


def _build_renditions(avp, api, options: MixerOptions, renditions, feeds, *,
                      canvas, working_format: str, color: Color | str = "sdr", backend=None, held=None,
                      program_audio_edge: str | None = None, deferred_groups: list[str] | None = None):
    """One encoder per rendition, all fed from the single composited program.

    The compositor renders once at the canvas rate, so an extra rendition costs an
    encode, not another composite. Per feed, the renditions whose size differs from
    the canvas are scaled by one cuda_transform, one draw per distinct size. Each
    rendition then converts color and storage in its own filter, after the scaling,
    so a smaller output converts fewer pixels; force_fps in its encoder chain makes
    the constant rate. *feeds* maps a rendition feed (dirty/clean) to its program
    edge; a plain edge serves every feed. With a list as *held*, the Janus outputs are built held and
    their prefixes appended to it, for the application to release when the show has settled.
    With a list as *deferred_groups*, SRT listener record chains append LISTEN_OUTPUT_GROUP
    so the application can start them after setReady (their Output open waits for a caller).

    A rendition is optional to the show: whatever hands the program to one drops the frame its
    edge has no room for instead of waiting, so a rendition whose nodes are stopped, or too slow,
    loses its own frames and holds back neither the program nor another rendition. That is the
    split and the transform here; a feed with one reader is read from its producer: the aux tap
    and the keyer's split_clean drop the same way, and mixer_delivery waits with only itself and
    program_fps behind it, which drops.
    """
    backend = mixer_backend(backend)
    if isinstance(feeds, str):
        feeds = dict.fromkeys(FEEDS, feeds)
    resized = [r for r in renditions if (r.width, r.height) != canvas]
    edges = {r.id: f"program_sized_{r.id}" for r in resized}
    for feed in FEEDS:
        suffix = "" if feed == "dirty" else f"_{feed}"
        group = [r for r in renditions if r.feed == feed]
        direct = [r for r in group if r not in resized]
        sized = {}   # (width, height) -> edges of the renditions of that size
        for r in group:
            if r in resized:
                sized.setdefault((r.width, r.height), []).append(edges[r.id])
        # The feed's readers: each canvas-size rendition, and one transform for all the others.
        readers = [f"program_rendition_{r.id}" for r in direct] + (["program_transform" + suffix] if sized else [])
        if len(readers) == 1:
            readers = [feeds[feed]]
        elif readers:
            avp.addNode(api.Split({"name": "split_renditions" + suffix, "src": feeds[feed], "dst": readers,
                                   "drop": True, "group": OUTPUT_GROUP, "on_error": "panic"}))
        edges.update((r.id, edge) for r, edge in zip(direct, readers))
        if sized:
            # No per-output fps: one draw then serves renditions of any rate, and each
            # rendition's force_fps picks and repeats frames as its encoder needs.
            avp.addNode(api.CudaTransform(transform_params(
                readers[-1], [transform_output(dst, width, height, sw_format=working_format, drop=True)
                              for (width, height), dst in sized.items()],
                hwaccel=HWACCEL, name="transform_renditions" + suffix, group=OUTPUT_GROUP, on_error="panic")))
    # One shared AAC encode of the program audio bus feeds every record/SRT/RTMP rendition (those
    # whose target isn't "janus" or "mxl"); Janus renditions get their own opus/RTP leg elsewhere.
    # program_audio_edge is already fltp stereo @ 48 kHz, which AAC accepts, but the mixer's block
    # sizes are not AAC's frame_size (1024). Without a ResampleAudio ahead of EncAudio, FFmpeg
    # rejects a non-last frame of the wrong size ("frame_size (1024) was not respected") and the
    # encoder's auto_restart=panic takes the whole show down -- seen live on a camera-mixer SRT
    # output during wipe preload. EncAudio tells the resampler its frame_size after open.
    record_audio_edges: dict[str, str] = {}
    record_renditions = [r for r in renditions if r.target not in ("janus", "mxl")]
    # SRT mode=listener Output open waits for a caller; those chains (and AAC when it only
    # feeds them) live in LISTEN_OUTPUT_GROUP and start after setReady.
    listen_record = [r for r in record_renditions if _is_srt_listener(r.target)]
    audio_group = LISTEN_OUTPUT_GROUP if record_renditions and len(listen_record) == len(record_renditions) else OUTPUT_GROUP
    if program_audio_edge and record_renditions:
        audio_pcm_edge = "program_record_audio_pcm"
        audio_enc_edge = "program_record_audio_enc"
        avp.addNode(api.ResampleAudio({
            "name": "program_record_audio_resample", "src": program_audio_edge, "dst": audio_pcm_edge,
            "dst_sample_rate": 48_000, "dst_channel_layout": "stereo", "dst_sample_format": "fltp",
            "compensation": 0, "group": audio_group, "auto_restart": "panic",
        }))
        avp.addNode(api.EncAudio({
            "name": "program_record_audio_encoder", "src": audio_pcm_edge, "dst": audio_enc_edge,
            "codec": "aac", "options": {"b": f"{RECORD_AUDIO_BITRATE_KBPS}k"},
            "group": audio_group, "auto_restart": "panic",
        }))
        if len(record_renditions) > 1:
            branches = [f"{r.id}_record_audio" for r in record_renditions]
            avp.addNode(api.Split({
                "name": "split_record_audio", "src": audio_enc_edge, "dst": branches,
                "group": audio_group, "on_error": "panic", "drop": True,
            }))
            record_audio_edges = dict(zip((r.id for r in record_renditions), branches))
        else:
            record_audio_edges = {record_renditions[0].id: audio_enc_edge}
    listeners = []
    deferred_outputs = False
    for r in renditions:
        codec, target = _rendition_target(r, working_format, color)
        enc_format = rendition_format(working_format, codec, target, r.profile)
        scaled = f"program_scaled_{r.id}"
        listen = r.target not in ("janus", "mxl") and _is_srt_listener(r.target)
        scale_group = LISTEN_OUTPUT_GROUP if listen else OUTPUT_GROUP
        deferred_outputs = deferred_outputs or listen
        # Named scale_<id> for the size it used to change; it converts color and storage only.
        avp.addNode(api.FilterVideo({
            "name": f"scale_{r.id}", "src": edges[r.id], "dst": scaled, "hwaccel": HWACCEL, "group": scale_group,
            "threads": backend.graph_threads,
            "graph": backend.conversion(target, enc_format, source=color, source_format=working_format,
                                        tonemap=r.tonemap or "clip", hdr_peak=r.tonemap_peak * 100,
                                        desat=r.tonemap_desat, param=r.tonemap_param),
            # Below a transform the graph is built from the first frame. A transform with
            # several sizes declares no format to build it from earlier, and a CUDA graph built
            # early is built again when the first frame brings its frame pool.
            **({"defer_preliminary_init": True} if r in resized else {}),
        }))
        if r.target != "janus":
            _build_record_output(avp, api, scaled, r, codec=codec, enc_format=enc_format,
                                 color=target.tags, output_format=options.output_format,
                                 hdr_metadata=_hdr_metadata(r, target),
                                 audio_edge=record_audio_edges.get(r.id),
                                 group=LISTEN_OUTPUT_GROUP if listen else OUTPUT_GROUP)
            continue
        listeners.append(build_janus_output(
            avp, api, scaled,
            JanusVideoConfig(
                host=options.janus_host, video_port=r.port or options.janus_video_port,
                payload_type=options.janus_video_pt, ssrc=options.janus_video_ssrc,
                bitrate_kbps=r.bitrate_kbps, keyframe_min_interval_ms=options.keyframe_min_interval_ms,
                rtcp_bind=options.janus_rtcp_bind, rtcp_port=options.janus_rtcp_port if not listeners else 0,
            ),
            fps=mixer_config.rate_pair(r.fps)[0], fps_den=mixer_config.rate_pair(r.fps)[1], width=r.width, height=r.height, hwaccel=HWACCEL, group=OUTPUT_GROUP,
            codec=codec, profile=r.profile, preset=r.preset, enc_format=enc_format, color=target.tags,
            hdr_metadata=_hdr_metadata(r, target), prefix="janus" if not listeners else f"janus_{r.id}",
            dpb_size=r.dpb_size, hold=held is not None))
        if held is not None:
            held.append("janus" if len(listeners) == 1 else f"janus_{r.id}")
    if deferred_outputs and deferred_groups is not None and LISTEN_OUTPUT_GROUP not in deferred_groups:
        deferred_groups.append(LISTEN_OUTPUT_GROUP)
    return RtcpFeedbackGroup(listeners) if len(listeners) > 1 else next(iter(listeners), None)


def _application(avp, mixer, options: MixerOptions, input_edges, listener, *, renditions, **extra) -> MixerApplication:
    srt_destinations = tuple((f"{r.id}_output", r.target, mux_rate(r.bitrate_kbps * 1000))
                             for r in renditions if r.target.lower().startswith("srt://")
                             and infer_output_format(r.target, options.output_format) == "mpegts")
    return MixerApplication(
        avp=avp, mixer=mixer, input_edges=tuple(input_edges), srt_destinations=srt_destinations,
        input_groups=tuple(_input_group(index) for index in range(len(input_edges))),
        rtcp_feedback_listener=listener, preheat_timeout_sec=options.preheat_timeout_sec,
        wipe_file=options.wipe_file, dmabuf_rest=options.dmabuf_rest, wipe_cache_mb=options.wipe_cache_mb,
        wipe_cache_fallback=options.wipe_cache_fallback,
        cut_latency_encoder=options.cut_latency_encoder, prewarm_cut_scenes=options.prewarm_cut_scenes,
        start_stable_sec=options.start_stable_sec, start_stable_timeout_sec=options.start_stable_timeout_sec,
        control_port=options.remote_control_port, **extra)


def build_application(cfg: mixer_config.MixerConfig, options: MixerOptions | None = None, *,
                      process_source: Callable[[SourceContext], str] | None = None,
                      source_input: Callable[[SourceInputContext], SourceInputResult | None] | None = None,
                      api=None) -> MixerApplication:
    """Build a show without starting it; the caller owns ``start()`` / ``stop()``.

    ``process_source`` runs once per physical source, including sources not in
    the initial scene. Its returned edge is shared by every scene alias and AUX
    view. Build failures, including callback exceptions, shut down the engine.

    ``source_input`` runs once per physical source before its default input is
    built. A non-``None`` :class:`SourceInputResult` replaces the default input,
    decode, pacing and alpha chain with the caller's own (see
    :class:`SourceInputContext`); returning ``None`` builds the default chain.
    Its ``edge`` is shared like ``process_source``'s.
    """
    options = options or MixerOptions()
    _refuse_overridden_options(options, cfg)
    # Config-owned renditions need no redundant CLI-style output flag. Also
    # enable keyframe control and validate Janus settings for those renditions.
    options = replace(options, fps=cfg.fps, working_format=cfg.working_format,
                      janus_output=any(r.target == "janus" for r in cfg.renditions)
                      if cfg.renditions else options.janus_output)
    MixerOptions.validate(options)
    if not cfg.renditions and not options.output and not options.janus_output:
        raise ValueError("at least one rendition or output is required")
    cfg = mixer_config.with_probed_sizes(cfg)
    api = api or load_avp_api()
    with ExitStack() as on_error:
        application = _build_from_config(options, cfg, api, on_error,
                                         process_source=process_source, source_input=source_input)
        on_error.pop_all()
    return application


def _build_from_config(options: MixerOptions, cfg: "mixer_config.MixerConfig", api,
                       on_error: ExitStack, *, process_source=None, source_input=None) -> MixerApplication:
    """Sources, wipes and scenes from a JSON document; one chain per source."""
    options = replace(options, fps=cfg.fps, max_compositor_layers=cfg.max_compositor_layers)
    if options.mixer_latency_ms is None and cfg.latency_ms is not None:
        options = replace(options, mixer_latency_ms=cfg.latency_ms)
    if options.mixer_input_poll_ms is None and cfg.input_poll_ms is not None:
        options = replace(options, mixer_input_poll_ms=cfg.input_poll_ms)
    if options.build_audio_mixer and not options.audio_router_node and any(s.has_audio for s in cfg.sources):
        # A source's audio needs its reader: unread, its edge fills and holds the demux, and the video
        # with it. audio_router_node names another router instead.
        from .audio_mixer import AUDIO_MIXER
        options = replace(options, audio_router_node=AUDIO_MIXER)
    external = dict(options.cuda_ipc_inputs)
    if set(external) - {s.id for s in cfg.sources}:
        raise ValueError("CUDA IPC input does not name a declared source")
    if options.cuda_ipc_output and (cfg.dsk_keys or cfg.wipes or options.wipe_file):
        raise ValueError("CUDA IPC output expects stingers rendered in the scene")
    browsers = {i: s for i, s in enumerate(cfg.sources) if s.kind == "browser" and s.id not in external}
    if browsers:
        open_windows(options.dmabuf_rest, [{"id": s.id, "url": s.location, "width": s.width,
                                            "height": s.height, "fps": mixer_config.paint_rate(s.fps or cfg.fps),
                                            "ringSize": cfg.browser_frame_queue,
                                            "audio": s.has_audio, "holdLastFrame": s.hold_last_frame} for s in browsers.values()])
        wait_for_sockets([f"{options.dmabuf_socket_dir}/{s.id}{suffix}.sock" for s in browsers.values()
                          for suffix in (("", "-audio") if s.has_audio else ("",))],
                         options.preheat_timeout_sec)

    # Browser REST failures must occur before native control threads exist;
    # otherwise Python can print a traceback yet hang during interpreter exit.
    avp = _init_avp(options, api, on_error)
    canvas = (cfg.canvas_w, cfg.canvas_h)
    mixer = _make_builder(avp, api, options, canvas=canvas, fps=cfg.fps, working_format=cfg.working_format,
                          color=cfg.out_color, wipe_color=cfg.wipe_color or None)
    if options.cuda_ipc_output:
        mixer.vmm_slots = options.cuda_ipc_slots
    optional_input_edges = []
    aliases = cfg.alias_counts
    from . import alpha as alpha_inputs
    alpha_nodes: dict[str, str] = {}      # alpha source id -> its upload node
    alpha_threads: dict[str, int] = {}
    alpha_fallbacks: dict[str, str] = {}  # alpha source id on the fallback chain -> the pixel format that put it there
    input_edges: list[str] = []
    compositor_inputs: list[tuple[int, ...]] = []
    next_input = 0
    demux = cfg.input_routing == "demux"
    audio_edges: list[tuple[str, str]] = []  # (source.id, audio edge), only sources with has_audio
    restarting_inputs: list[str] = []
    for index, source in enumerate(cfg.sources):
        if source.kind == "scene":   # a flattened scene: the mixer renders it on its flatten slot (below)
            continue
        group = _input_group(index)
        raw_storage = mixer_config.RAW_STORAGE.get(source.kind)   # what a raw source's frames arrive as
        custom = (source_input(SourceInputContext(avp, api, source, index, group, HWACCEL, cfg.fps, cfg, options))
                  if source_input is not None else None)
        if custom is not None:
            if not isinstance(custom.edge, str) or not custom.edge.strip():
                raise ValueError(f"source_input for {source.id!r} must return a non-empty video edge")
            edge = custom.edge
            if custom.audio_edge:
                audio_edges.append((source.id, custom.audio_edge))
            if custom.alpha_node:
                alpha_nodes[source.id] = custom.alpha_node
            if source.kind == "ndi":
                restarting_inputs.append(f"input_{index}")
        elif source.id in external:
            from pyplumber.node import InternalNode
            source_type = type("CudaIpcSource", (InternalNode,), {"TYPE": "cuda_ipc_source"})
            edge = f"input_{index}_vmm"
            avp.addNode(source_type({"name": f"input_{index}_vmm_source", "socket": external[source.id],
                                     "hwaccel": HWACCEL, "dst": edge, "group": group}))
        elif source.kind == "browser":
            nodes, edge = dmabuf_cuda_input_nodes(
                api, prefix=f"input_{index}", socket=f"{options.dmabuf_socket_dir}/{source.id}.sock",
                fps=cfg.fps, drm_hwaccel=None,
                cuda_hwaccel=HWACCEL, source_group=group, processing_group=group, hold=True,
                # Every page keeps its alpha, blended at build or not: a key or a layer may take
                # it later without a new graph. Drawn without blend it is opaque as before.
                preserve_alpha=True, browser_frame_queue=cfg.browser_frame_queue,
                event_loop=_pacing_loop(index))
            for node in nodes:
                avp.addNode(node)
            if source.has_audio:
                audio_edge = build_browser_audio(avp, api, str(index),
                                                 f"{options.dmabuf_socket_dir}/{source.id}-audio.sock",
                                                 group=group, event_loop=_pacing_loop(index))
                audio_edges.append((source.id, audio_edge))
        else:
            fps_num, fps_den = mixer_config.rate_pair(cfg.fps)
            file_params: dict[str, Any] = dict(group=group, fps=fps_num, fps_den=fps_den, hwaccel=HWACCEL, loop=source.loop,
                               event_loop=_pacing_loop(index), native_rate=True,
                               frame_metadata=SOURCE_FRAME_METADATA, demux=demux)
            if source.kind in ("v210", "mxl"):
                # Unpack v210 (a file, or an MXL flow's grains) on the GPU: straight into the canvas's
                # storage when the canvas is the next reader and wants the same colour, so no second
                # pass re-stores every frame; otherwise to P210, all of the 10-bit 4:2:2 samples, for the
                # transform, filter, hook or colour conversion that reads them.
                assert source.color is not None  # config requires an explicit color contract for v210
                if source.color == cfg.out_color and not (source.transform or source.filter_graph or process_source):
                    raw_storage = cfg.working_format
                edge = build_v210_input(
                    avp, api, str(index), source.location, width=source.width, height=source.height,
                    color=source.color.tags, mxl=source.kind == "mxl", storage=raw_storage,
                    direct=source.kind == "mxl" and cfg.mxl_reader == "native", pool_frames=cfg.raw_pool_frames,
                    **file_params)
            elif source.kind in ("nv12", "p010"):
                edge = build_raw420_input(
                    avp, api, str(index), source.location, width=source.width, height=source.height,
                    pixel_format="p010le" if source.kind == "p010" else "nv12", pinned=cfg.raw_upload == "pinned",
                    direct=cfg.raw_upload in ("direct", "resident"), resident=cfg.raw_upload == "resident",
                    pool_frames=cfg.raw_pool_frames, color=source.color, **file_params)
            else:
                ndi = source.kind == "ndi"
                network = not ndi and is_live_input(source.location)
                if ndi or network:
                    restarting_inputs.append(f"input_{index}")
                still = source.alpha and source.alpha_params.still
                key_fill = alpha_inputs.is_key_fill(source)
                # The pixel format that sends an alpha source to the fallback chain, None on the native one.
                unread = alpha_inputs.fallback_layout(source) if source.alpha and not key_fill else None
                alpha_decoder = alpha_inputs.decoder_params(source, cfg, native=unread is None) if source.cpu_decoded else {}
                # Playback teams skip stills and key/fill; pair_team covers a key and fill pair's two chains.
                sync_team, pause_team = chain_teams(
                    index, source,
                    playback_control=options.playback_control and not still and not key_fill)
                if sync_team is None and key_fill:
                    sync_team = alpha_inputs.pair_team(index)
                input_kwargs = (_ndi_input(source) if ndi else
                                {"live_timeout": LIVE_READ_TIMEOUT_S} if network else
                                alpha_inputs.sequence_input(source))
                if pause_team:
                    playback = _playback_input_kwargs(
                        pause_team, sync_team,
                        input_params=(input_kwargs or {}).get("input_params"),
                        frame_metadata=file_params["frame_metadata"])
                    playback = {**(input_kwargs or {}), **playback}
                else:
                    playback = {
                        **(input_kwargs or {}),
                        **({} if sync_team is None else {"sync_team": sync_team}),
                    }
                # Live network feeds (NDI, SRT): arrival-paced with a frame of jitter buffer, and
                # resynced when frames run ahead of a stale slow-start anchor. Backlog drop (flushing
                # queued pictures down to min_buffered) stays video-only: with audio the shared team
                # would flush pictures from audio queued in its own chain (untested).
                live_realtime = (
                    {"realtime_params": {"jitter_margin": fps_den / fps_num,
                                         "initial_jitter_margin": fps_den / fps_num,
                                         "discontinuity_threshold": NDI_EARLY_RESYNC_S,
                                         "fixed_max_buffered": FIXED_BACKLOG_MAX_S,
                                         **({} if source.has_audio else {
                                             "input_ts_queue": f"input_{index}_packets",
                                             "intermediate_queues": [f"input_{index}_video_packets"],
                                             "max_buffered": NDI_BACKLOG_MAX * fps_den / fps_num,
                                             "min_buffered": NDI_BACKLOG_KEEP * fps_den / fps_num})}}
                    if ndi or network else {})
                edge, audio_edge = build_input(
                    avp, api, str(index), source.location, continuous_loop=True,
                    # NVDEC drops alpha: an alpha source decodes in software, in its codec's own
                    # format (argb, yuva444p12...), and its frames go to the GPU as they are after its
                    # chain. NDI's packed 4:2:2 (UYVY) is no codec NVDEC has: its frames go the same way.
                    # The fill of a key and fill pair has no alpha of its own: the GPU decodes it. WebM's
                    # VP8/VP9 alpha needs libvpx (alpha.decoder_params: inputs.ALPHA_CODEC_MAP).
                    decoder_params={**_decoder_params(source, cfg),
                                    **({"hwaccel_only_for_codecs": []} if source.alpha and not key_fill or ndi else {}),
                                    **({"codec_map": ALPHA_CODEC_MAP} if alpha_decoder else {}),
                                    **alpha_decoder},
                    decoded_ahead=(alpha_inputs.decoded_ahead(source, cfg, alpha_decoder) if alpha_decoder
                                   else cfg.decoded_frames_ahead),
                    # realtime measures and drops a backlog as a member of a team, also one of its own.
                    has_audio=source.has_audio,
                    **live_realtime,
                    # A still is one picture: its file is read once, and nothing restarts at its end.
                    **{**file_params,
                       **({"loop": False, "auto_restart": None} if still else {}),
                       **playback})
                if audio_edge:
                    audio_edges.append((source.id, audio_edge))
                if key_fill:
                    # The key is a second file, decoded and paced like the fill and on its clock; the
                    # pair leaves as one alpha layer (alpha.py).
                    key_edge, _ = build_input(
                        avp, api, alpha_inputs.key_tag(index), source.alpha_params.key, continuous_loop=True,
                        decoded_ahead=cfg.decoded_frames_ahead, sync_team=sync_team,
                        realtime_params=alpha_inputs.KEY_REALTIME, **file_params)
                    edge = alpha_inputs.add_key_fill(avp, api, index, source, cfg, edge, key_edge, group=group, hwaccel=HWACCEL,
                                                     fps=mixer_config.rate_text(cfg.fps))
                    alpha_nodes[source.id] = alpha_inputs.layer_node(index)
                elif source.alpha:
                    # The decoder's (or the sender's) own layout to the GPU, converted and
                    # premultiplied there (alpha.py): no CPU conversion and no filter graph. A
                    # sender's frames without alpha (UYVY, BGRX) become opaque. A file in a layout
                    # the conversion cannot read keeps the chain it had before: ALPHA_UPLOAD.
                    if unread is not None:
                        alpha_fallbacks[source.id] = unread
                        log.warning("alpha input %s: pixel format %s has no GPU conversion; it is converted on the CPU (%s)",
                                    source.id, unread or "unknown (not probed)", ALPHA_UPLOAD)
                    edge = alpha_inputs.add_upload(avp, api, index, source, cfg, edge, group=group, hwaccel=HWACCEL,
                                                   fps=mixer_config.rate_text(cfg.fps),
                                                   fallback_graph=None if unread is None else ALPHA_UPLOAD)
                    alpha_nodes[source.id] = alpha_inputs.upload_node(index)
                    if alpha_decoder and not still:
                        alpha_threads[source.id] = alpha_decoder["options"]["threads"]
                elif ndi:
                    # NDI: the device unpacks the packed picture into NV12 itself; converting it on
                    # the CPU first (format=nv12 in a filter graph) was a quarter of a core a source.
                    avp.addNode(api.PackedToCuda({
                        "name": f"ndi_upload_{index}", "src": edge, "dst": f"input_{index}_nv12", "hwaccel": HWACCEL,
                        "group": group, "auto_restart": "group", "storage": "nv12", "frame_color": source.color.tags}))
                    edge = f"input_{index}_nv12"
        if source.transform:
            transformed_edge = f"input_{index}_transformed"
            # pass_arrays: the color stage and the compositors read arrays, so a frame that already
            # has the size goes on undrawn.
            avp.addNode(api.CudaTransform(transform_params(
                edge, [transform_output(transformed_edge, source.transform.width, source.transform.height,
                                        sw_format=source.transform.sw_format, fit=source.transform.fit,
                                        crop=source.transform.crop, pass_arrays=True)],
                hwaccel=HWACCEL, name=f"transform_{index}", group=group, auto_restart="group")))
            edge = transformed_edge
        if source.filter_graph:
            filtered_edge = f"input_{index}_filtered"
            avp.addNode(api.FilterVideo({
                "name": f"source_filter_{index}", "src": edge, "dst": filtered_edge,
                "graph": (source.color.setparams + "," if source.color else "") + source.filter_graph, "hwaccel": HWACCEL,
                "group": group, "auto_restart": "group",
            }))
            edge = filtered_edge
        if process_source is not None:
            edge = process_source(SourceContext(avp, api, source, index, edge, group, HWACCEL, cfg.fps))
            if not isinstance(edge, str) or not edge.strip():
                raise ValueError(f"process_source for {source.id!r} must return a non-empty video edge name")
        input_edges.append(edge)
        if source.id in external:
            optional_input_edges.append(edge)
        compositor_inputs.append(tuple(range(next_input, next_input + aliases[source.id])))
        next_input += aliases[source.id]
        # canvas.alpha_layer yuva: the source's frames are the canvas's own storage and colour with
        # alpha planes (yuva_frame.hpp), not packed RGB: no colour stage may touch them.
        # The fallback chain's frames are straight RGBA whatever the canvas stores alpha layers as.
        fallback = source.id in alpha_fallbacks
        alpha_layer = source.alpha and cfg.alpha_layer == "yuva" and not fallback
        for k in range(1, aliases[source.id] + 1):
            # The reusable builder shares conversion and fan-out for identical edges.
            mixer.add_source(mixer_config.alias_name(source.id, k), pre_otm_edge=edge,
                             input_group=group, picture=source.picture,
                             # A lost MXL flow, NDI sender or live SRT camera restarts the source's
                             # group, whose EOF would otherwise end a program showing only such
                             # sources for good.
                             reconnects=((source.width, source.height)
                                         if source.kind in ("mxl", "ndi")
                                         or source.location.lower().startswith("srt://") else None),
                             fan_out_loop=_pacing_loop(index) if cfg.source_fan_out == "event_loop" else None,
                             # An alpha layer (canvas.alpha_layer yuva) is the canvas's own colour.
                             color=None if source.filter_graph else cfg.out_color if alpha_layer else source.color,
                             # Raw upload stamps tags; transforms preserve frame properties.
                             # User filters/hooks can change them, so keep normalization there.
                             color_tagged=alpha_layer or
                                          ((source.kind in mixer_config.RAW_STORAGE or source.id in external) and
                                           not source.alpha and not source.filter_graph and process_source is None),
                             packed_rgb=source.kind == "browser" or source.alpha and not alpha_layer,
                             # Every alpha frame is premultiplied when it reaches a compositor: a
                             # browser's as Chromium paints it, an alpha input's by its conversion.
                             # The fallback chain multiplies nothing: its frames are as declared.
                             premultiplied_alpha=(source.kind == "browser" or source.alpha and not alpha_layer) and
                                                 (not fallback or source.alpha_params.mode == "premultiplied"),
                             pixel_format=(alpha_inputs.storage(cfg, fallback) if source.alpha else None) or source.filter_output_format or
                             (source.transform.sw_format if source.transform
                              else source.decoded_format or ("nv12" if source.id in external else raw_storage)))
    alpha_inputs.register_alpha_commands(avp, alpha_inputs.AlphaInputs(avp, cfg, alpha_nodes, alpha_threads, alpha_fallbacks))
    _add_flatten_slots(mixer, cfg)
    for scene in cfg.scenes:
        mixer.add_scene(scene.id, mixer_config.scene_layers(cfg, scene))
    mixer.set_initial_scene(cfg.initial_scene, slot="A")
    program_audio_edge = None
    gain_controller = None
    processor_controller = None
    if cfg.audio and not (options.audio_router_node and audio_edges and options.build_audio_mixer):
        raise mixer_config.ConfigError("audio routes and adds to audio_mixer's channels: it needs has_audio "
                                       "sources and the built-in audio_mixer")
    if options.audio_router_node and audio_edges:
        router = options.audio_router_node
        if options.build_audio_mixer:
            from .audio_mixer import wire_audio_mixer
            from .audio_processors import AudioProcessorController, register_audio_processor_commands, resolve
            # An AUX bus with its own audio_port gets a second bus here, independently driven by its
            # own mixer_pvw_follow (aux.py stamps "output": bus.id on every layout it sends).
            aux_outputs = {bus.id: f"{router}_{bus.id}" for bus in cfg.aux_buses if bus.renditions[0].audio_port}
            outputs = {"program": f"{router}_program", **aux_outputs}
            processors, connections = (resolve(cfg.audio, [sid for sid, _ in audio_edges], list(outputs))
                                       if cfg.audio else ({}, {}))
            wire_audio_mixer(avp, api, audio_edges, name=router,
                             fps=f"{mixer.fps_num}/{mixer.fps_den}", latency_ms=mixer.latency_ms,
                             outputs=outputs, processors=processors, connections=connections, group=OUTPUT_GROUP)
            program_audio_edge = f"{router}_program"
            gain_controller = AudioGainController(avp, options.audio_router_node, [sid for sid, _ in audio_edges])
            register_audio_gain_commands(avp, gain_controller)
            if processors:
                processor_controller = AudioProcessorController(avp, router, cfg.audio.channels)
                register_audio_processor_commands(avp, processor_controller)
        # else: the caller builds and wires its own IInputsObjects node named `router`,
        # including any Janus program audio and {router}_{bus.id} aux legs it wants;
        # audio_gain's set_source_gain protocol is audio_mixer-specific and skipped here too.
    elif options.audio_router_node and not audio_edges:
        log.warning("audio_router_node=%r set but no has_audio sources; AFV will fire with nothing to mix",
                    options.audio_router_node)
        # Nothing was ever built under this name: clear it so _warm_outputs never
        # waits on a node that will never start (see MixerApplication._wait_for_node),
        # and so aux.build(options) does not wire Janus audio to an unfed edge.
        mixer.audio_router_node = ""
        options = replace(options, audio_router_node="")
    from pyplumber.mixer.aux import AuxBus, AuxBuses
    aux = AuxBuses(avp, [AuxBus(avp, api, mixer, cfg, bus, index) for index, bus in enumerate(cfg.aux_buses)]) if cfg.aux_buses else None
    keyer = DownstreamKeyer(avp, api, mixer, cfg, group=OUTPUT_GROUP) if cfg.dsk_keys else None
    renditions = cfg.renditions or _flag_renditions(options, *canvas)
    program = mixer.build()
    feeds = dict.fromkeys(FEEDS, program)
    if keyer:
        feeds = {**feeds, **keyer.build(program, clean=any(r.feed == "clean" for r in renditions))}
        register_dsk_commands(avp, keyer)
    items = _register_flatten_commands(avp, mixer, cfg)
    monitored = "program_measured"
    # Count the holds that output rate normalization inserts, too. Keeping that
    # normalization before the observer also gives matching-rate renditions the
    # same program cadence when the keyer or output pipeline falls behind.
    avp.addNode(api.ForceFPS({
        "name": "program_fps", "src": feeds["dirty"], "dst": "program_clocked",
        "fps": mixer_config.rate_text(cfg.fps), "group": OUTPUT_GROUP,
    }))
    avp.addNode(api.MixerDelivery({
        "name": "mixer_delivery", "src": "program_clocked", "dst": monitored,
        "fps": mixer_config.rate_text(cfg.fps), "group": OUTPUT_GROUP,
        "on_change_sources": [s.id for s in cfg.sources if s.capture_cadence == "on_change"],
    }))
    feeds = {name: monitored if edge == feeds["dirty"] else edge for name, edge in feeds.items()}
    pgm_taps = [b.pgm_edge for b in aux or () if b.pgm_edge]
    if pgm_taps:
        # An aux pgm cell shows what goes to air: the keyed program. The tap never waits for the
        # renditions it passes the program on to (drop): waiting would hold back the cells too.
        tapped = "program_after_aux_tap"
        avp.addNode(api.OneToMany({
            "name": "program_aux_tap", "src": feeds["dirty"], "dst": [tapped, *pgm_taps],
            "outputs": 1, "drop": True, "subscribed_outputs": {edge: edge for edge in pgm_taps},
            "group": OUTPUT_GROUP,
        }))
        feeds["dirty"] = tapped
    if options.dmabuf_monitor_dir:
        from .dmabuf_outputs import tap_monitor
        for feed in ("dirty", "clean"):
            if feed == "clean" and not (keyer and any(r.feed == "clean" for r in renditions)):
                continue
            edge = feeds[feed]
            tapped = tap_monitor(avp, api, mixer.backend, options.dmabuf_monitor_dir,
                                 "program" if feed == "dirty" else "clean", edge, cfg.out_color,
                                 cfg.working_format, OUTPUT_GROUP, HWACCEL)
            feeds = {name: tapped if src == edge else src for name, src in feeds.items()}
    if aux:
        for bus in aux:
            bus.build(options)
        aux.register_commands()
    # The show's settings and what the GPU decodes and encodes for it: the page's DEC and ENC figures.
    extra = {"encode_by_codec": mixer_config.encode_by_codec(
        [*renditions, *(r for bus in cfg.aux_buses for r in bus.renditions)], cfg.working_format)}
    try:
        extra["decode"] = mixer_config.decode_load([s for s in cfg.sources if s.id not in external])
    except Exception as exc:   # a missing ffprobe or an unreadable header must not stop the show
        log.warning("Decode load unknown: %s", exc)

    def render_settings(show) -> str:
        settings = {**show.settings(), **extra}
        if gain_controller is None and settings.get("audio_sources"):
            # audio_sources is what makes a page poll mixer.audio_gain_status, and that command only
            # exists alongside the controller: a show whose audio goes to someone else's router has
            # the sources but not the command, and the failed poll costs every page the whole state.
            del settings["audio_sources"]
        if processor_controller is None:
            settings.pop("audio_processors", None)   # likewise for mixer.audio_processor_status
        # What the Scene card may edit while the show runs (live_scenes.py): the flatten slots, the places.
        settings["live_scenes"] = {"revision": items.revision, "slots": len(show.flatten_slots),
                                   "free": sum(not slot.scene for slot in show.flatten_slots)}
        return json.dumps(settings, separators=(",", ":")) + "\n"

    settings = [render_settings(cfg)]   # what a live scene edit last left the show as
    avp.registerControlCommand("mixer.settings", lambda _arg: settings[0], True, True)   # polled: not logged

    def committed(show) -> None:
        settings[0] = render_settings(show)
        if options.prewarm_cut_scenes:   # an edited scene leaves the prewarm set when it draws new sources
            scenes = [s.id for s in show.scenes] if options.prewarm_cut_scenes == ("*",) else list(options.prewarm_cut_scenes)
            try:
                avp.executeCommandsFromString("mixer.prewarm " + json.dumps({"mixer": MIXER_NAME, "scenes": scenes}))
            except Exception as exc:
                log.warning("mixer.prewarm after a scene edit: %s", exc)

    from .live_scenes import LiveScenes, register_live_scene_commands
    live = LiveScenes(avp, mixer, cfg, items=items, aux=list(aux or ()), keyer=keyer, on_commit=committed)
    register_live_scene_commands(avp, live)
    input_slots = InputSlots(
        avp, cfg, program=[mixer._n("comp_a"), mixer._n("comp_b")], program_inputs=compositor_inputs,
        aux=[bus.node_name for bus in aux or ()], flatten_nodes=lambda: _flatten_nodes(mixer), external=list(external))
    register_input_commands(avp, input_slots)
    # The debug overlay of scene items with "debug": true, switched while the show runs:
    # mixer.debug_overlay {"enabled": bool, "output": "program" | <aux bus id>} (every output when
    # none is named); without "enabled" it only reports. Off, a compositor reads one flag a frame.
    overlay_nodes = {"program": [mixer._n("comp_a"), mixer._n("comp_b")],
                     **{bus.bus.id: [bus.node_name] for bus in aux or ()}}
    overlay_on = dict.fromkeys(overlay_nodes, True)

    def debug_overlay(arg):
        request = json.loads(arg) if arg and arg.strip() else {}
        if "enabled" in request:
            enabled = request["enabled"]
            outputs = [request["output"]] if request.get("output") is not None else list(overlay_nodes)
            if not isinstance(enabled, bool) or any(output not in overlay_nodes for output in outputs):
                raise mixer_config.ConfigError(
                    f"mixer.debug_overlay: enabled must be a boolean and output one of {sorted(overlay_nodes)}")
            for output in outputs:
                for node in overlay_nodes[output]:
                    avp.executeCommandsFromString(f"node.object.set {node} debug_overlay {json.dumps(enabled)}")
                overlay_on[output] = enabled
        return json.dumps({"outputs": overlay_on}) + "\n"

    avp.registerControlCommand("mixer.debug_overlay", debug_overlay, True)
    pads = source_pads(cfg.sources, external=set(external),
                       playback_control=options.playback_control, raw_upload=cfg.raw_upload)
    source_hints = {s.id: {"url": s.location, "loop": s.loop}
                    for s in cfg.sources if pads[s.id].kind in SETTABLE_KINDS}
    browser_urls = {s.id: s.location for s in cfg.sources if pads[s.id].kind == "browser"}
    register_source_commands(avp, SourceController(
        avp, pads, mixer=MIXER_NAME, control_port=options.remote_control_port,
        allowed_urls=options.source_urls, hints=source_hints, browser_urls=browser_urls))
    if browsers and options.dmabuf_rest:
        register_browser_commands(avp, BrowserController(
            dmabuf_rest=options.dmabuf_rest,
            browser_ids=(source.id for source in browsers.values()), mixer=MIXER_NAME,
            urls=browser_urls))
    held = []
    deferred_output_groups: list[str] = []
    # Purge idle imports left by the capture pool's start-up churn.
    importers = tuple(f"input_{index}_to_cuda" for index in browsers)
    # The program audio bus (audio_mixer_program) is read by at most one node directly; the engine
    # rejects a second ("Edge connected to other node!"). Renditions beyond the legacy single audio
    # leg that opt into their own audio_port (e.g. "hdr") get the literal same program audio,
    # duplicated: they encode the same composite as every other rendition, so they hear the same
    # mix, not an independent one (that is what distinguishes them from an AUX bus, which has its
    # own compositor and its own bus above). A record/SRT/RTMP rendition wanting the same program
    # audio (_build_renditions's audio_edge) is just another such consumer. One Split, named branch
    # per consumer, covers all of them; with only one consumer total, nothing needs to change
    # (reading the bus edge directly is safe then: wire_audio_mixer mirrors "outputs" into the
    # node's "dst", which is what the dependency sort tracks).
    record_audio_src = None
    if program_audio_edge:
        duplicates = [r for r in cfg.renditions if r.audio_port] if options.janus_output else []
        wants_record_audio = any(r.target not in ("janus", "mxl") for r in renditions)
        consumers = len(duplicates) + (1 if options.janus_output else 0) + (1 if wants_record_audio else 0)
        if consumers > 1:
            branches = [f"janus_audio_{r.id}_src" for r in duplicates]
            if wants_record_audio:
                record_audio_src = "program_record_audio_src"
                branches = branches + [record_audio_src]
            main_branch = program_audio_edge + "_split"
            avp.addNode(api.Split({
                "name": "split_program_audio", "src": program_audio_edge,
                "dst": branches + ([main_branch] if options.janus_output else []),
                "group": OUTPUT_GROUP, "on_error": "panic",
                "drop": True,   # a stopped audio output loses its own audio and holds back no other
            }))
            if options.janus_output:
                program_audio_edge = main_branch
        elif wants_record_audio:
            record_audio_src = program_audio_edge
    if options.cuda_ipc_output:
        from pyplumber.node import InternalNode
        sink_type = type("CudaIpcSink", (InternalNode,), {"TYPE": "cuda_ipc_sink"})
        avp.addNode(sink_type({"name": "program_vmm", "socket": options.cuda_ipc_output,
                               "hwaccel": HWACCEL, "src": feeds["dirty"], "group": OUTPUT_GROUP}))
        listener = None
    else:
        listener = _build_renditions(avp, api, options, renditions, feeds, canvas=canvas,
                                     working_format=cfg.working_format, color=cfg.out_color, backend=mixer.backend, held=held,
                                     program_audio_edge=record_audio_src,
                                     deferred_groups=deferred_output_groups)
    if program_audio_edge and options.janus_output:
        from .janus import JanusAudioConfig, build_janus_audio_output
        for r in duplicates:
            build_janus_audio_output(
                avp, api, f"janus_audio_{r.id}_src",
                JanusAudioConfig(host=options.janus_host, audio_port=r.audio_port),
                group=OUTPUT_GROUP, prefix=f"janus_audio_{r.id}")
        build_janus_audio_output(
            avp, api, program_audio_edge,
            JanusAudioConfig(host=options.janus_host),
            group=OUTPUT_GROUP, prefix="janus_audio")
    return _application(avp, mixer, options, input_edges, listener, renditions=() if options.cuda_ipc_output else renditions,
                        compositor_inputs=tuple(compositor_inputs),
                        routed_inputs=False, held_outputs=tuple(held), browser_importers=importers,
                        wipe_files=tuple(w.path for w in cfg.wipes), browser_windows=tuple(s.id for s in browsers.values()),
                        browser_input_edges=tuple(input_edges[i] for i in browsers),
                        delivery_monitor=True,
                        aux_buses=aux, audio_edges=tuple(audio_edges), optional_input_edges=tuple(optional_input_edges),
                        restarting_inputs=tuple(restarting_inputs), input_slots=input_slots,
                        deferred_output_groups=tuple(deferred_output_groups))


def _startup_result(error=None):
    # Setup must see a startup failure even if native graph cleanup subsequently hangs.
    fd = os.environ.pop("AVP_MIXER_STARTUP_FD", None)
    if fd is not None:
        with suppress(OSError):
            if error:
                os.write(int(fd), error.encode()[:4000])
            os.close(int(fd))



def run_application(application: MixerApplication, *, webui_url: str = "") -> None:
    """Start, supervise and stop a show; usable by custom mixers after build_application."""
    try:
        if webui_url:
            application.avp.registerWithWebUI(webui_url, "mixer", "")
        application.start()
        _startup_result()
        # No heartbeat() queue dump: the web UI reads queues.json itself. Once a minute, one line
        # names the queues that dropped frames, for reading the log after the fact.
        last_drops = time.monotonic()
        while application.avp.manager.shouldWork:
            time.sleep(1)
            if time.monotonic() - last_drops >= 60:
                last_drops = time.monotonic()
                with suppress(Exception):
                    application.avp.logQueueDrops("60s")
        sys.exit("Mixer graph shut down after a node failure (auto_restart panic); exiting")
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        _startup_result(str(exc))
        raise
    finally:
        application.stop()
