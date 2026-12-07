"""H.264/HEVC + optional Opus RTP output to a Janus Streaming mountpoint, shared by demos."""

from __future__ import annotations

from dataclasses import dataclass
from ipaddress import ip_address

from .color import TEN_BIT_FORMATS, default_codec

RTP_PACKET_SIZE = 1_200
DEFAULT_KEYFRAME_MIN_INTERVAL_MS = 150
# Periodic IDR period. Viewers joining or losing packets get an IDR through
# RTCP PLI (RtcpFeedbackListener) and Janus retransmits on NACK, so a longer
# period is possible; every IDR is a send burst (11-24 ms at 3x pacing for
# 1080x1920p60) that also inflates the receiver's jitter estimate. 3 s was
# validated on the live demo with H.264 and HEVC viewers (2026-09-25).
DEFAULT_KEYFRAME_INTERVAL_SEC = 3


@dataclass(frozen=True)
class JanusVideoConfig:
    host: str = "127.0.0.1"
    video_port: int = 5004
    payload_type: int = 96
    ssrc: int = 0x41565001
    bitrate_kbps: int = 4_500
    rtcp_bind: str = "0.0.0.0"
    rtcp_port: int = 0
    keyframe_min_interval_ms: int = DEFAULT_KEYFRAME_MIN_INTERVAL_MS
    keyframe_interval_sec: int = DEFAULT_KEYFRAME_INTERVAL_SEC

    def __post_init__(self) -> None:
        if not self.host:
            raise ValueError("Janus host is required")
        if not 1 <= self.video_port < 65535:
            raise ValueError("Janus video port and its RTCP pair must be valid")
        if not 0 <= self.payload_type <= 127:
            raise ValueError("RTP payload type must be between 0 and 127")
        if not 0 <= self.ssrc <= 0xFFFFFFFF:
            raise ValueError("RTP SSRC must be a 32-bit unsigned integer")
        if self.bitrate_kbps <= 0:
            raise ValueError("Janus bitrate must be positive")
        if not 0 <= self.rtcp_port <= 65535:
            raise ValueError("RTCP port must be between 0 and 65535")
        if (type(self.keyframe_min_interval_ms) is not int
                or not 0 <= self.keyframe_min_interval_ms <= 2_147_483_647):
            raise ValueError("keyframe_min_interval_ms must be a non-negative integer")
        if type(self.keyframe_interval_sec) is not int or not 1 <= self.keyframe_interval_sec <= 60:
            raise ValueError("keyframe_interval_sec must be an integer between 1 and 60")

    @property
    def rtcp_port_remote(self) -> int:
        return self.video_port + 1

    @property
    def local_video(self) -> bool:
        try:
            return ip_address(self.host).is_loopback
        except ValueError:
            return False  # A hostname may resolve outside this machine.

    @property
    def rtp_url(self) -> str:
        # The RTP muxer still supplies packetization. Use UDP directly because
        # FFmpeg's rtp:// wrapper does not forward UDP's pacing options. RTCP
        # feedback has its own socket in RtcpFeedbackListener below.
        # Over a network, three times the average rate drains keyframe bursts without building
        # a sustained backlog or reducing the encoder's detail budget. A local Janus gets one
        # picture at a time from the frame clock (build_janus_output): a second, byte-rate clock
        # in UDP would stretch large keyframes over later pictures.
        pacing = "" if self.local_video else \
            f"&bitrate={self.bitrate_kbps * 3000}&burst_bits={RTP_PACKET_SIZE * 8 * 4}"
        host = f"[{self.host}]" if ":" in self.host and not self.host.startswith("[") else self.host
        return (f"udp://{host}:{self.video_port}?pkt_size={RTP_PACKET_SIZE}{pacing}"
                "&buffer_size=2097152&fifo_size=8192")


@dataclass(frozen=True)
class JanusAudioConfig:
    """Opus RTP sender for the `avplumber-program` mountpoint's audio pair --
    its audio fields (docker-compose/images/janus/config/janus.plugin.streaming.jcfg)
    are already templated for Opus/payload type 111/stereo, gated by
    JANUS_AUDIO_ENABLED (default on; docker-compose/images/janus/janus-entrypoint.sh).
    Default port 5002 matches that template's JANUS_AUDIO_PORT default.
    """

    host: str = "127.0.0.1"
    audio_port: int = 5002
    payload_type: int = 111
    ssrc: int = 0x41565002
    bitrate_kbps: int = 128
    limiter: bool = True

    def __post_init__(self) -> None:
        if not self.host:
            raise ValueError("Janus host is required")
        if not 1 <= self.audio_port < 65535:
            raise ValueError("Janus audio port must be valid")
        if not 0 <= self.payload_type <= 127:
            raise ValueError("RTP payload type must be between 0 and 127")
        if not 0 <= self.ssrc <= 0xFFFFFFFF:
            raise ValueError("RTP SSRC must be a 32-bit unsigned integer")
        if self.bitrate_kbps <= 0:
            raise ValueError("Janus audio bitrate must be positive")
        if type(self.limiter) is not bool:
            raise ValueError("Janus audio limiter must be a boolean")

    @property
    def rtp_url(self) -> str:
        return f"udp://{self.host}:{self.audio_port}?pkt_size={RTP_PACKET_SIZE}"


def janus_mountpoint_id(port: int) -> int:
    """Preserve the demo's two program IDs; other outputs use their RTP port."""
    return {5004: 1, 5006: 2}.get(port, port)


JANUS_KEYFRAME_NODE = "janus_force_keyframe"


def keyframe_command(node: str) -> str:
    """Ask a force_keyframe node for a keyframe; it coalesces bursts and keeps its min interval."""
    return f"node.object.set {node} trigger true"


def release_commands(prefix: str) -> str:
    """Let a held Janus output go: it starts writing at the next key packet, asked for here."""
    return f"node.object.set {prefix}_rtp_output hold false\n" + keyframe_command(f"{prefix}_force_keyframe")


class RtcpFeedbackGroup:
    """Manage feedback for multiple independently encoded renditions."""

    def __init__(self, listeners):
        self.listeners = tuple(listeners)

    def start(self):
        started = []
        try:
            for listener in self.listeners:
                listener.start()
                started.append(listener)
        except Exception:
            for listener in reversed(started):
                listener.stop()
            raise

    def stop(self):
        for listener in reversed(self.listeners):
            listener.stop()


def dpb_options(dpb_size: int) -> dict:
    """NVENC encoder options for a *dpb_size* reference-frame DPB; 0 keeps NVENC's choice.

    With B-frames off a P-frame references only its predecessor, so a DPB of 1
    frees the unused reference surfaces. ``refs`` stays unset: it also changes
    how many references each frame may search."""
    return {"dpb_size": dpb_size} if dpb_size else {}


def add_nodes(avp, api, specs, **defaults):
    """Build and register nodes from ``(node_type, params)`` pairs, filling in shared
    parameters (``group``, ``auto_restart``) a node does not set itself."""
    for node_type, params in specs:
        avp.addNode(getattr(api, node_type)({**defaults, **params}))


def build_janus_output(avp, api, src_edge: str, janus: JanusVideoConfig, *, fps: int,
                       width: int, height: int, hwaccel: str = "@gpu", fps_den: int = 1,
                       group: str = "output", codec: str = "", profile: str = "",
                       preset: str = "p7", enc_format: str = "nv12", color=None,
                       hdr_metadata=None, prefix: str = "janus", failure_mode: str = "panic",
                       dpb_size: int = 0, edge_capacity: int | None = None, hold: bool = False,
                       source_declares_format: bool = False, packet_loop: str | None = None):
    """Add ``force_fps -> keyframe -> format -> nvenc -> rtp mux -> output``; return the RTCP listener.

    Defaults to HEVC (Main/Main10), which current Safari and Chrome negotiate
    over WebRTC on hardware-decode machines: ~2x the efficiency of H.264 at the
    same bitrate and it carries 10-bit + HDR signaling. ``enc_format`` is the
    encoder's CUDA input (``p010le`` keeps 10-bit, ``nv12`` is 8-bit) and
    ``color`` supplies the VUI so an HLG program signals BT.2020/arib-std-b67.
    ``dpb_size`` sets the encoder's reference DPB (:func:`dpb_options`); 0 leaves it to NVENC.
    ``edge_capacity`` plans the capacity of every edge the chain creates; None keeps the plan for ``*``.
    ``hold`` starts the output held: the chain runs and nothing is sent until :func:`release_commands`.
    ``source_declares_format`` leaves out the ``assume_video_format`` node and its thread: the node above
    ``src_edge`` already declares this size and ``enc_format`` to the encoder (a compositor does).
    ``packet_loop`` names an event loop that muxes and sends the encoder's packets (``mux_nb``,
    ``output_nb``) in place of two threads per output. A loop only logs a node's error, so this
    needs ``failure_mode`` "off": an output whose failure must stop or restart the show keeps its threads.

    No ``dump_extra`` bitstream filter repeats the parameter sets: the RTP muxer asks for no global
    header, so NVENC writes them in-band before every IDR and has no extradata to repeat.
    """
    if packet_loop and failure_mode != "off":
        raise ValueError("packet_loop needs failure_mode 'off': an event loop does not apply on_error or auto_restart")
    node_name = lambda suffix: f"{prefix}_{suffix}"
    on_loop = {"event_loop": packet_loop} if packet_loop else {}
    keyframe_node = node_name("force_keyframe")
    bitrate = f"{janus.bitrate_kbps}k"
    ten_bit = enc_format in TEN_BIT_FORMATS
    codec = codec or default_codec(enc_format)   # HEVC only when the input is 10-bit
    if not profile:
        profile = ("main10" if ten_bit else "main") if "hevc" in codec else "baseline"
    specs = [
        ("ForceFPS", {"name": node_name("fps"), "src": src_edge, "dst": node_name("fps"),
                      "fps": f"{fps}/{fps_den}"}),
        ("ForceKeyFrame", {"name": keyframe_node, "src": node_name("fps"),
                           "dst": node_name("video" if source_declares_format else "keyframed"),
                           "interval_sec": f"{janus.keyframe_interval_sec}/1",
                           "min_interval_ms": janus.keyframe_min_interval_ms}),
        *([] if source_declares_format else [
            ("AssumeVideoFormat", {"name": node_name("format"), "src": node_name("keyframed"), "dst": node_name("video"),
                                   "width": width, "height": height, "pixel_format": "cuda",
                                   "real_pixel_format": enc_format})]),
        ("EncVideo", {
            "name": node_name("encoder"), "src": node_name("video"), "dst": node_name("encoded"),
            "codec": codec, "hwaccel": hwaccel,
            **({"hdr_metadata": hdr_metadata} if hdr_metadata else {}),
            "options": {
                "b": bitrate, "maxrate": bitrate, "bufsize": bitrate, "bf": 0,
                # The encoder GOP matches the ForceKeyFrame period; forced-idr lets
                # PLI-triggered keyframes land in between without restarting the GOP grid.
                "g": max(1, round(fps / fps_den)) * janus.keyframe_interval_sec,
                # p5..p7 are NVENC's quality presets; with tune=ull it stays a
                # one-pass, no-lookahead, no-reordering encode, so the extra quality
                # costs GPU time rather than latency. B-frames stay off: they need
                # reordering, which WebRTC's jitter budget will not absorb.
                # Spatial AQ stays off (owner, 2026-11-13): on the 192-input L4 demo turning it off
                # took the GPU from 80.5 to 77.8 % and NVENC from 64 to 72 %, with no recorded reason to keep it.
                "preset": preset, "profile": profile, "tune": "ull", "rc": "cbr",
                "rc-lookahead": 0, "zerolatency": 1, "delay": 0, "forced-idr": 1,
                "no-scenecut": 1, "strict_gop": 1, "aud": 1, "spatial-aq": 0, "temporal-aq": 0,
                **dpb_options(dpb_size), **(color or {}),
            },
        }),
    ]
    mux_input = node_name("encoded")
    if janus.local_video:
        paced = node_name("paced_video")
        # NVENC emits one packet per access unit with B-frames disabled. Schedule by DTS without
        # rewriting it, so RTP and cut measurements keep their clock.
        specs.append(("Realtime", {"name": paced, "src": mux_input, "dst": paced,
                                   "event_loop": "janus_video_pacing", "forward_eof": True,
                                   "jitter_margin": fps_den / (4 * fps),
                                   "negative_time_tolerance": fps_den / (2 * fps)}))
        mux_input = paced
    specs += [
        ("MuxNb" if packet_loop else "Mux", {
            "name": node_name("mux"), "src": [mux_input], "dst": node_name("video_rtp_mux"),
            "ts_sort_wait": 0, "auto_restart": "on" if failure_mode == "panic" else "off", "on_error": failure_mode,
            **on_loop}),
        ("OutputNb" if packet_loop else "Output", {
            "name": node_name("rtp_output"), "src": node_name("video_rtp_mux"), "url": janus.rtp_url,
            "format": "rtp", "auto_restart": "on" if failure_mode == "panic" else "off", "on_error": failure_mode,
            "options": {"payload_type": janus.payload_type, "rtpflags": "skip_rtcp", "ssrc": janus.ssrc},
            **({"hold": True} if hold else {}), **on_loop}),
    ]
    if edge_capacity is not None:
        # The chain holds as many frames and packets as it did with the format node and the
        # dump_extra filter in it: the queue before each of them now has its item too. Without it an
        # encoder that stalls for a few frames costs the compositor a tick, a repeated picture, sooner.
        # Packets for a shared loop get one more: the encoder must not wait while the loop is busy
        # with another output's packets.
        longer = {node_name("encoded"): 2 if packet_loop else 1,
                  **({node_name("video"): 1} if source_declares_format else {})}
        for _, params in specs:
            if "dst" in params:   # planned before addNode creates the edge
                avp.edges.planCapacity(params["dst"], edge_capacity + longer.get(params["dst"], 0))
    add_nodes(avp, api, specs, group=group, auto_restart=failure_mode)
    return api.RtcpFeedbackListener(
        bind_host=janus.rtcp_bind, bind_port=janus.rtcp_port, janus_host=janus.host,
        janus_rtcp_port=janus.rtcp_port_remote, media_ssrc=janus.ssrc,
        on_keyframe_request=lambda _request: avp.executeCommandsFromString(keyframe_command(keyframe_node)),
    )


def build_janus_audio_output(avp, api, src_edge: str, janus: JanusAudioConfig, *,
                             group: str = "output", prefix: str = "janus_audio",
                             failure_mode: str = "panic") -> None:
    """Add ``limiter -> resample(s16) -> enc_audio(libopus) -> rtp mux -> output``.

    ``src_edge`` must already be fltp (e.g. an audio-router node's output bus). libopus
    accepts only ``s16`` / ``flt``, not planar ``fltp``, so a short resample sits
    in front of the encoder. The limiter is enabled by default at this float-to-integer
    boundary and can be disabled in ``JanusAudioConfig``. Requires FFmpeg built with
    ``--enable-libopus`` (see
    docker-compose/mixer/Dockerfile.fedora44). Unlike :func:`build_janus_output`,
    this does *not* set ``rtpflags: "skip_rtcp"``: the video RTP output already
    omits RTCP SR (no shared clock risk flagged separately), so leaving audio's
    RTCP on is the one lip-sync anchor the WebRTC path has.
    """
    node_name = lambda suffix: f"{prefix}_{suffix}"  # noqa: E731
    limited_edge = node_name("limited")
    pcm_edge = node_name("pcm")
    specs = []
    if janus.limiter:
        specs.append(
            ("FilterAudio", {
                "name": node_name("limiter"), "src": src_edge, "dst": limited_edge,
                "graph": "alimiter=limit=1:attack=5:release=50:level=false:latency=true",
                "dst_sample_rate": 48_000, "dst_channel_layout": "stereo",
                "dst_sample_format": "fltp",
            })
        )
        src_edge = limited_edge
    specs += [
        # Audio-router nodes (and mixer input resampling) emit fltp; libopus rejects it.
        ("ResampleAudio", {"name": node_name("resample"), "src": src_edge, "dst": pcm_edge,
                           "dst_sample_rate": 48_000, "dst_channel_layout": "stereo",
                           "dst_sample_format": "s16", "compensation": 0}),
        ("EncAudio", {"name": node_name("encoder"), "src": pcm_edge, "dst": node_name("encoded"),
                      "codec": "libopus",
                      "options": {"b": f"{janus.bitrate_kbps}k", "application": "lowdelay",
                                  "frame_duration": 20}}),
        ("Mux", {"name": node_name("mux"), "src": [node_name("encoded")], "dst": node_name("audio_rtp_mux"),
                 "ts_sort_wait": 0, "auto_restart": "on" if failure_mode == "panic" else "off", "on_error": failure_mode}),
        ("Output", {"name": node_name("rtp_output"), "src": node_name("audio_rtp_mux"), "url": janus.rtp_url,
                    "format": "rtp", "auto_restart": "on" if failure_mode == "panic" else "off", "on_error": failure_mode,
                    "options": {"payload_type": janus.payload_type, "ssrc": janus.ssrc}}),
    ]
    add_nodes(avp, api, specs, group=group, auto_restart=failure_mode)
