"""Decode chain shared by the mixer and playlist demos.

``input | input_rec -> [demux ->] dec_video -> [speed_video] -> realtime(set_pts) -> [force_fps]``

A live feed is read by ``input`` and anything played back by ``input_rec``: ``is_live_input``
(pyplumber.live_inputs) decides from the URL. Either node can route its video stream to the decoder's
edge itself (``demux=False``); the ``demux`` node stays for callers that address it by name.

With ``has_audio``:

``demux -> dec_audio -> resample -> realtime(set_pts, same RealTimeTeam as video)``

``realtime(set_pts=True)`` rebases every source onto the host monotonic clock,
which is the time base the native mixer schedules cuts in. The mixer keeps
native input cadence; other callers retain rate normalization by default.
Per-source audio and video share one team so lip-sync keeps a single offset.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence

from ..live_inputs import is_live_input
from .color import Color


# Input watchdog in seconds: effectively never, so a looped or paused file input is not torn down.
INPUT_TIMEOUT_S = 3_942_000_000

# dec_video codec_map for media decoded for its alpha (alpha sources, wipe clips). WebM keeps a
# VP8/VP9 alpha plane as a second stream in Matroska BlockAdditional, which only libvpx's decoders
# read: FFmpeg's native vp8/vp9 and NVDEC decode the colour stream alone, opaque. An FFmpeg built
# without libvpx fails to open such a decoder ("unknown codec: libvpx-vp9") rather than play it opaque.
ALPHA_CODEC_MAP = {"vp8": "libvpx", "vp9": "libvpx-vp9"}


def _add_packet_input(avp, api, tag: str, params: dict, *, group: str, live: bool,
                      routing: dict, demux: bool, restart: dict, live_timeout: Optional[int] = None) -> None:
    """Route input packets directly or through a separately named demux node. A *live* feed is
    read by `input`, anything played back by `input_rec`. Reads wait as long as INPUT_TIMEOUT_S,
    or with *live_timeout* (live only) fail after that many seconds without data, so the source's
    group restarts."""
    packets = f"input_{tag}_packets"
    node = api.Input if live else api.InputRec
    avp.addNode(node({
        "name": f"input_{tag}", **({"dst": packets} if demux or live_timeout is not None else {"routing": routing}),
        "initial_timeout": 20, "timeout": INPUT_TIMEOUT_S if live_timeout is None else live_timeout,
        "group": group, **(restart if live_timeout is not None else {}), **params,
    }))
    if demux or live_timeout is not None:
        avp.addNode(api.Demux({
            "name": f"demux_{tag}", "src": packets, "routing": routing,
            "wait_for_keyframe": False, "group": group, **restart,
        }))


def build_input(avp, api, tag: str, url: str, *, group: str, fps: int, fps_den: int = 1,
                hwaccel: Optional[str] = "@gpu", decoder_pixel_format: str = "?cuda",
                loop: bool = False, continuous_loop: bool = False,
                input_params: Optional[dict] = None,
                speed_team: Optional[str] = None, speed: float = 1.0,
                pause_team: Optional[str] = None, sync_team: Optional[str] = None,
                realtime_params: Optional[dict] = None, decoder_params: Optional[dict] = None,
                decoded_filter: str = "", decoded_filter_threads: Optional[int] = None,
                pause_params: Optional[dict] = None,
                auto_restart: Optional[str] = "group", event_loop: Optional[str] = None,
                native_rate: bool = False, frame_metadata: Optional[Sequence[str]] = None,
                demux: bool = True, decoded_ahead: Optional[int] = None, has_audio: bool = False,
                audio_sample_rate: int = 48000, live_timeout: Optional[int] = None,
                live: Optional[bool] = None) -> tuple[str, Optional[str]]:
    """Add the chain for one source; return its (paced video edge, audio edge or None).

    ``native_rate`` preserves source cadence for a clocked compositor; otherwise
    the shared playlist chain still normalizes to ``fps/fps_den``.

    ``auto_restart="group"`` restarts the chain when a live source drops; pass
    ``None`` for file playback that is looped or seeked instead.  ``continuous_loop``
    keeps timestamps rising across loop passes, so the decoder and ``realtime`` see
    no jump back at each wrap; only for free-running loops, since seeks then land on
    the shifted timeline.  ``pause_team``
    adds a ``pause`` node before ``realtime`` and ``sync_team`` names the
    realtime team, so ``pause/resume <pause_team>`` holds the picture and
    ``seek <sync_team> now <ts>`` re-cues the input (the replay demo's wiring).
    ``hwaccel=None`` keeps decoded frames on the CPU; ``decoded_filter`` runs
    before speed, pause and realtime pacing, with ``decoded_filter_threads``
    slice threads when given (FFmpeg's default otherwise).  ``event_loop`` names the event loop that runs the
    pacing nodes (the instance's ``"default"`` loop when omitted).  ``frame_metadata`` lists the keys
    ``input_rec`` stamps on every decoded frame of a played-back source (all of them when omitted; a live
    feed's ``input`` stamps none): ``[]`` for a chain in which
    nothing reads them; ``speed_video`` and a ``realtime`` team read ``frame_ts``.  ``demux=False``
    has the input node send the video stream to the decoder's edge itself: no ``demux_<tag>`` node,
    no ``input_<tag>_packets`` edge, one thread and two hand-offs per packet fewer.
    ``decoded_ahead`` bounds the decoded frames waiting in front of the pacing chain (the
    engine's default queue size when omitted); with a hardware decoder each is a surface of
    device memory held for slack alone.

    ``live`` says whether *url* is a live feed, read by ``input`` (keeps the source's timestamps,
    never loops, stamps no frame metadata), or played back by ``input_rec``; omitted, it is
    ``is_live_input(url)``, so pass it for a live feed the URL does not show (a FIFO, live HLS).

    ``has_audio`` additionally demuxes/decodes/resamples the source's audio
    track to ``audio_sample_rate``/fltp, then paces it through
    ``realtime(set_pts=True)`` on the same ``RealTimeTeam`` as this source's
    video (``input_{tag}_av_sync`` when ``sync_team`` is omitted). Video is
    ``master=true``, audio ``master=false``, with identical ``tick_period`` /
    ``event_loop`` / ``realtime_params`` so lip-sync shares one wallclock
    offset. The source's own channel layout (mono, stereo, 5.1, ...) is
    preserved rather than forced to a fixed one. Returns ``None`` for the
    audio edge when ``has_audio`` is false.
    """
    edge = lambda suffix: f"input_{tag}_{suffix}"  # noqa: E731
    if decoded_ahead is not None:
        # addNode creates the edge, so the plan must come first.
        avp.edges.planCapacity(edge("decoded"), decoded_ahead)
    restart = {} if auto_restart is None else {"auto_restart": auto_restart}
    # Per-source A/V lip-sync: audio and video realtime must share one team and
    # the same timebase (RealTimeTeam::checkTimeBase). Caller-supplied sync_team
    # (replay seek wiring) is reused; otherwise invent one when audio is present.
    if has_audio and sync_team is None:
        sync_team = f"input_{tag}_av_sync"
    sync = {} if sync_team is None else {"sync_team": sync_team}
    if live is None:
        live = live_timeout is not None or is_live_input(url, (input_params or {}).get("format"))
    # A live feed (`input`) never loops (``loop`` applies to played-back sources only), keeps the
    # source's own timestamps and stamps no frame metadata.
    _add_packet_input(avp, api, tag, {"url": url, **(input_params or {})} if live else {
        "url": url, "loop": loop, "loop_continuous_ts": loop and continuous_loop,
        # Host sync (AVP_CLOCK_ORIGIN=tai): keep the source's own timestamps. Started at zero, they
        # count from when this host joined the stream, and two hosts would put different pictures
        # in the same show tick.
        **({"keep_source_ts": True} if os.environ.get("AVP_CLOCK_ORIGIN") == "tai" else {}),
        **_frame_metadata(frame_metadata), **(input_params or {}),
    }, group=group, routing={"?v:0": edge("video_packets"), **({"?a:0": edge("audio_packets")} if has_audio else {})},
       demux=demux, restart=restart, live_timeout=live_timeout, live=live)
    audio_edge = None
    if has_audio:
        audio_edge = _decode_audio(avp, api, tag, edge("audio_packets"), group=group, restart=restart,
                                   audio_sample_rate=audio_sample_rate, sync_team=sync_team,
                                   realtime_params=realtime_params, event_loop=event_loop, native_rate=native_rate)
    avp.addNode(api.DecVideo({
        "name": f"decode_{tag}", "src": edge("video_packets"), "dst": edge("decoded"),
        # The GPU decodes: a libavcodec frame thread only reserves one more decode surface, 16 of them
        # (about 55 MB of VRAM per 1080p decoder) on a 16-vCPU host.
        **({"pixel_format": decoder_pixel_format, "hwaccel": hwaccel, "options": {"threads": 1}} if hwaccel else {}),
        "group": group, **restart,
        **(decoder_params or {}),
    }))
    realtime_src = edge("decoded")
    if decoded_filter:
        avp.addNode(api.FilterVideo({
            "name": f"filter_{tag}", "src": realtime_src, "dst": edge("filtered"),
            "graph": decoded_filter, "group": group,
            **({"hwaccel": hwaccel} if hwaccel else {}),
            **({} if decoded_filter_threads is None else {"threads": decoded_filter_threads}),
        }))
        realtime_src = edge("filtered")
    if speed_team is not None:
        avp.addNode(api.SpeedVideo({
            "name": f"speed_{tag}", "src": realtime_src, "dst": edge("speeded"),
            "team": speed_team, "speed": speed, "sync_node": f"realtime_{tag}", "group": group, **sync,
        }))
        realtime_src = edge("speeded")
    if pause_team is not None:
        avp.addNode(api.Pause({
            "name": f"pause_{tag}", "src": realtime_src, "dst": edge("paused"),
            "team": pause_team, "group": group, **sync, **(pause_params or {}),
        }))
        realtime_src = edge("paused")
    video_edge = _pace(avp, api, tag, realtime_src, fps=fps, fps_den=fps_den, group=group,
                       sync_team=sync_team, realtime_params=realtime_params, event_loop=event_loop,
                       native_rate=native_rate, master=True if has_audio else None)
    return video_edge, audio_edge


def build_browser_audio(avp, api, tag: str, socket: str, *, group: str, event_loop: str) -> str:
    """Read the window's PCM stream and stamp it on the mixer clock."""
    packets = f"input_{tag}_audio_packets"
    restart = {"auto_restart": "group"}
    _add_packet_input(avp, api, tag, {
        "url": f"unix:{socket}", "format": "f32le",
        "options": {"sample_rate": "48000", "ch_layout": "stereo", "probesize": "32"},
    }, group=group, live=True, routing={"a:0": packets}, demux=True, restart=restart, live_timeout=20)
    return _decode_audio(avp, api, tag, packets, group=group, restart=restart, audio_sample_rate=48000,
                         sync_team=None, realtime_params=None, event_loop=event_loop, native_rate=True)


def _decode_audio(avp, api, tag, packets, *, group, restart, audio_sample_rate, sync_team,
                  realtime_params, event_loop, native_rate):
    decoded, resampled = f"input_{tag}_audio_decoded", f"input_{tag}_audio_resampled"
    avp.addNode(api.DecAudio({
        "name": f"decode_audio_{tag}", "src": packets, "dst": decoded,
        "group": group, **restart,
    }))
    # audio_mixer's ingest() would convert rate, format and layout itself, so this node is
    # not needed for correctness. It is here for where the work runs: the mixer ingests
    # every source on one thread, inside the mutex its block deadlines and gain commands
    # also wait on, so a show of 48 sources would serialize 48 resamplers in that critical
    # section. One node per source keeps them off it, in parallel. (It converts rate and
    # format only -- the layout passes through, see ResampleAudioForwardChannels -- so for
    # a mono or 5.1 source ingest() still resamples, and for a 48 kHz fltp stereo source
    # it already takes its copy-only path.)
    avp.addNode(api.ResampleAudioForwardChannels({
        "name": f"resample_audio_{tag}", "src": decoded, "dst": resampled,
        "dst_sample_rate": audio_sample_rate,
        "dst_sample_format": "fltp", "compensation": 0, "group": group, **restart,
    }))
    return _pace_audio(
        avp, api, tag, resampled, group=group, sync_team=sync_team,
        realtime_params=realtime_params, event_loop=event_loop, native_rate=native_rate)


def _realtime_timing(native_rate: bool) -> dict:
    """Shared realtime timing so A/V teammates pass RealTimeTeam::checkTimeBase."""
    if not native_rate:
        return {}
    # realtime follows the wallclock; time_base is only the unit it counts and stamps in.
    # 1/120000 represents 1001/24000, 1001/30000 and 1001/60000 exactly. Millisecond PTS
    # can cross the compositor's nearest-tick boundary and cause repeat/drop pairs.
    # Its built-in thresholds are in milliseconds, so preserve their durations
    # explicitly when choosing the finer time base.
    return {"time_base": "1/120000", "negative_time_tolerance": .25,
            "discontinuity_threshold": 1.0}


def _pace_audio(avp, api, tag: str, src: str, *, group: str,
                sync_team: Optional[str] = None, realtime_params: Optional[dict] = None,
                event_loop: Optional[str] = None, native_rate: bool = False) -> str:
    """Pace one audio edge onto the same RealTimeTeam / timebase as the video path."""
    loop = {} if event_loop is None else {"event_loop": event_loop}
    avp.addNode(api.Realtime({
        "name": f"realtime_audio_{tag}", "src": src, "dst": f"input_{tag}_audio_realtime",
        "set_pts": True, "master": False, "group": group, **loop,
        # One source with the video node: a timestamp jump under host sync moves both together.
        "sync_source": f"input_{tag}",
        **({} if sync_team is None else {"team": sync_team}),
        **_realtime_timing(native_rate), **(realtime_params or {}),
    }))
    return f"input_{tag}_audio_realtime"


def _frame_metadata(keys: Optional[Sequence[str]]) -> dict:
    """The ``input_rec`` parameter for the keys to stamp; nothing when the node's default (all) is meant."""
    return {} if keys is None else {"frame_metadata": list(keys)}


def _pace(avp, api, tag: str, src: str, *, fps: int, fps_den: int, group: str,
          sync_team: Optional[str] = None, realtime_params: Optional[dict] = None,
          event_loop: Optional[str] = None, native_rate: bool = False,
          master: Optional[bool] = None) -> str:
    """Rebase onto the host clock; optionally normalize cadence for non-clocked consumers."""
    loop = {} if event_loop is None else {"event_loop": event_loop}
    master_param = {} if master is None else {"master": master}
    avp.addNode(api.Realtime({
        "name": f"realtime_{tag}", "src": src, "dst": f"input_{tag}_realtime",
        "set_pts": True, "group": group, **loop, **master_param, "sync_source": f"input_{tag}",
        **({"capture_identity": True} if native_rate else {}),
        **({} if sync_team is None else {"team": sync_team}),
        **_realtime_timing(native_rate), **(realtime_params or {}),
    }))
    if native_rate:
        return f"input_{tag}_realtime"
    # set_pts stamps the release schedule in whole milliseconds: center_phase keeps that rounding from
    # flipping frames between output ticks (duplicate + drop pairs) on sources half a frame off the grid.
    avp.addNode(api.ForceFPS({
        "name": f"fps_{tag}", "src": f"input_{tag}_realtime", "dst": f"input_{tag}_fps",
        "fps": f"{fps}/{fps_den}", "center_phase": True, "group": group, **loop,
    }))
    return f"input_{tag}_fps"


def v210_row_stride(width: int) -> int:
    """Standard v210 row stride: ceil(width/48) * 128 bytes."""
    return ((width + 47) // 48) * 128


def _raw_file_restart(loop: bool) -> dict:
    """A looped raw file never ends, so only a one-shot file restarts its group."""
    return {} if loop else {"auto_restart": "group"}


def _raw_file_packets(avp, api, tag: str, path: str, *, pixel_format: str, video_size: str,
                      group: str, fps: int, fps_den: int, loop: bool,
                      frame_metadata: Optional[Sequence[str]] = None, demux: bool = True) -> str:
    """``input_rec(rawvideo) -> [demux]`` head of a headerless raw file source: one
    picture per packet, timestamps rising across loop passes. Returns the packet edge."""
    _add_packet_input(avp, api, tag, {
        "url": path, "loop": loop, "loop_continuous_ts": loop, "format": "rawvideo",
        "options": {"pixel_format": pixel_format, "video_size": video_size, "framerate": f"{fps}/{fps_den}"},
        **_frame_metadata(frame_metadata),
    }, group=group, live=False, routing={"v:0": f"input_{tag}_packed"}, demux=demux, restart=_raw_file_restart(loop))
    return f"input_{tag}_packed"


# Capacity of a raw source's CUDA edge (input_<tag>_cuda): realtime keeps the head
# frame there until it is due, so the upload runs one frame ahead of pacing and
# each source holds one uploaded frame in VRAM before realtime (as NVDEC does).
RAW_UPLOADED_CAPACITY = 1


def _direct_raw_input(avp, api, tag: str, path: str, *, pixel_format: str, width: int, height: int, group: str,
                      fps: int, fps_den: int, hwaccel: str, loop: bool, color: Optional[dict],
                      pool_frames: Optional[int], event_loop: Optional[str], native_rate: bool,
                      realtime_params: Optional[dict] = None, **node) -> str:
    """``raw_video_file_cuda -> realtime(set_pts) -> force_fps``: the node writes each picture (of a
    headerless file, or of an MXL flow) once into page-locked memory, uploads it from there one
    frame ahead of pacing and stamps the *color* tags. *node* is further parameters of it."""
    uploaded = f"input_{tag}_cuda"
    # addNode creates the edge, so the plan must come first.
    avp.edges.planCapacity(uploaded, RAW_UPLOADED_CAPACITY)
    avp.addNode(api.RawVideoFileCuda({
        "name": f"input_{tag}", "url": path, "dst": uploaded, "hwaccel": hwaccel, "group": group,
        "pixel_format": pixel_format, "video_size": f"{width}x{height}", "framerate": f"{fps}/{fps_den}",
        "loop": loop, "loop_continuous_ts": loop, **node,
        **({} if pool_frames is None else {"pool_frames": pool_frames}),
        **({"frame_color": color} if color else {}),
        **_raw_file_restart(loop),
    }))
    return _pace(avp, api, tag, uploaded, fps=fps, fps_den=fps_den, group=group, event_loop=event_loop,
                 native_rate=native_rate, realtime_params=realtime_params)


def build_raw420_input(avp, api, tag: str, path: str, *, width: int, height: int, group: str,
                       pixel_format: str, fps: int, fps_den: int = 1,
                       hwaccel: str = "@gpu", loop: bool = False, event_loop: Optional[str] = None,
                       pinned: bool = False, direct: bool = False, resident: bool = False, native_rate: bool = False,
                       color=None, frame_metadata: Optional[Sequence[str]] = None, demux: bool = True,
                       pool_frames: Optional[int] = None) -> str:
    """CPU/GPU interop source: raw NV12/P010 file -> CUDA frames -> paced output edge.

    Default: ``input_rec -> demux -> dec_video(rawvideo) -> filter(setpts) ->
    realtime(set_pts) -> force_fps -> filter(hwupload)``. Pacing before upload bounds
    transfer work to the requested frame rate; rawvideo only wraps the existing bytes.

    ``pinned``: ``input_rec -> demux -> dec_video(rawvideo) ->
    filter(hwupload_cuda=pinned=1) -> realtime(set_pts) -> force_fps``.
    The patched filter copies decoded planes through pinned staging on its own
    stream, using the shared CUDA device. It uploads one frame ahead of pacing
    (RAW_UPLOADED_CAPACITY). Requires the pinned-upload FFmpeg patch.
    When supplied, color tags are stamped in the existing upload graph.

    ``direct``: ``raw_video_file_cuda -> realtime(set_pts) -> force_fps``. One node reads
    each picture from the file into page-locked memory and the device takes it from there:
    one CPU copy of the samples and one thread, where ``pinned`` has two copies and four
    threads. It also uploads one frame ahead of pacing, and holds no packets in memory
    ahead of that. The node stamps the color tags. With ``resident`` a looped file's pictures
    stay in that memory after their first showing, so later passes read nothing; the memory is
    the size of the file.

    ``frame_metadata`` and ``demux`` are ``build_input``'s: the keys ``input_rec`` stamps on each
    decoded picture, and whether a ``demux`` node splits the file's one stream.
    """
    if pixel_format not in ("nv12", "p010le"):
        raise ValueError("raw 4:2:0 upload requires nv12 or p010le")
    if pinned and direct:
        raise ValueError("pinned and direct are two different upload paths")
    if direct:
        return _direct_raw_input(
            avp, api, tag, path, pixel_format=pixel_format, width=width, height=height, group=group, fps=fps,
            fps_den=fps_den, hwaccel=hwaccel, loop=loop, color=None if color is None else Color.parse(color).tags,
            pool_frames=pool_frames, event_loop=event_loop, native_rate=native_rate,
            **({"resident": True} if resident and loop else {}))
    tags = "," + Color.parse(color).setparams if color is not None else ""
    if not pinned:
        from .backends.cuda import CudaMixerBackend   # backends load only when used
        # Neither setpts nor hwupload does CPU slice work: one filter thread each.
        threads = CudaMixerBackend.graph_threads
        edge, _audio_edge = build_input(avp, api, tag, path, group=group, fps=fps, fps_den=fps_den,
                           hwaccel=None, loop=loop, auto_restart=None if loop else "group",
                           input_params={"format": "rawvideo", "options": {
                               "pixel_format": pixel_format, "video_size": f"{width}x{height}",
                               "framerate": f"{fps}/{fps_den}"}},
                           decoder_params={"codec": "rawvideo", "pixel_format": pixel_format},
                           # InputRec seeks back to PTS zero at each loop. Count frames
                           # before pacing; setpts changes metadata only, not pixels.
                           decoded_filter=f"setpts=N*{fps_den}/({fps}*TB)", decoded_filter_threads=threads,
                           event_loop=event_loop, native_rate=native_rate, frame_metadata=frame_metadata, demux=demux)
        output = f"input_{tag}_uploaded"
        avp.addNode(api.FilterVideo({"name": f"upload_{tag}", "src": edge, "dst": output,
                                    "graph": "hwupload" + tags, "hwaccel": hwaccel, "threads": threads, "group": group}))
        return output
    packets = _raw_file_packets(avp, api, tag, path, pixel_format=pixel_format, video_size=f"{width}x{height}",
                                group=group, fps=fps, fps_den=fps_den, loop=loop, frame_metadata=frame_metadata, demux=demux)
    uploaded = f"input_{tag}_cuda"
    # addNode creates the edge, so the plan must come first.
    avp.edges.planCapacity(uploaded, RAW_UPLOADED_CAPACITY)
    decoded = f"input_{tag}_decoded"
    avp.addNode(api.DecVideo({
        "name": f"decode_{tag}", "src": packets, "dst": decoded,
        "codec": "rawvideo", "pixel_format": pixel_format,
        "group": group, **_raw_file_restart(loop),
    }))
    avp.addNode(api.FilterVideo({
        "name": f"upload_{tag}", "src": decoded, "dst": uploaded,
        "graph": "hwupload_cuda=pinned=1" + tags, "hwaccel": hwaccel, "threads": 1,
        "group": group, **_raw_file_restart(loop),
    }))
    return _pace(avp, api, tag, uploaded, fps=fps, fps_den=fps_den, group=group, event_loop=event_loop, native_rate=native_rate)


# The MXL demuxer's options for a live source, when `canvas.mxl_reader` is "demuxer" (the native
# reader, raw_video_file_cuda, reads the same way without them, and stamps grain indices): wait up to a frame period for the next grain (a
# non-blocking read between grains returns EAGAIN; the `input` node waits a stalled writer out); start at
# the newest grain, and go back to it when the reader falls out of the ring (`on_too_late=reset`),
# with timestamps that run on from the last grain (`reset_on_drop`, FFmpeg patch
# 0027 of deps/ffmpeg/9), not a jump that arrival pacing would wait out. Grains are copied:
# a `zero_copy` packet points into the ring with no reference held, and the decoded frame that
# wraps it waits in queues the writer's ring history does not bound.
MXL_READER_OPTIONS = {"blocking": "1", "grain_index_init": "head", "on_too_late": "reset", "reset_on_drop": "1"}

# Seconds after its grain's time (TAI) that the native reader's picture is released, whatever the
# rate: it covers the writer's commit, the copy and the upload, which take as long at 60 fps as at
# 25 (`due_us` of the reader's stats: 7-40 ms, 81 ms at most, on an L4 beside the 192-source show).
# The nearest output tick then lies 40 ms +- half a frame after the grain, ahead of the playout
# latency; a frame period instead would leave 8 ms of that at 60 fps.
MXL_RELEASE_DELAY = 0.040


def build_v210_input(avp, api, tag: str, path: str, *, width: int, height: int, group: str,
                     fps: int, fps_den: int = 1, hwaccel: str = "@gpu", loop: bool = False,
                     color: Optional[dict] = None, event_loop: Optional[str] = None,
                     native_rate: bool = False, frame_metadata: Optional[Sequence[str]] = None,
                     demux: bool = True, mxl: bool = False, storage: str = "p210le",
                     direct: bool = False, pool_frames: Optional[int] = None) -> str:
    """Packed v210, a headerless file or with ``mxl`` the live MXL flow at the reader URL *path*
    (``mxl://<domain>?id=<flow>``) -> GPU unpack into *storage* (P210 keeps every 10-bit 4:2:2
    sample; P010 and NV12 are written by the same kernel pass) -> paced output edge.

    ``direct``: ``raw_video_file_cuda -> realtime(set_pts) -> force_fps``. One node copies each
    picture once, out of the file or the flow's ring into page-locked memory, and the device
    unpacks it from there; the node restarts its group when the flow is gone or made again.

    Otherwise ``input_rec`` (a file) or ``input`` (the MXL flow) ``-> demux -> dec_video(rawvideo/gray) ->
    filter(hwupload_cuda=v210_width=...) -> realtime(set_pts) -> force_fps``, which copies each
    picture twice on the CPU (into a packet, then into the filter's staging memory).
    The packed bytes carry no metadata, so the color contract (HLG/BT.2020 for
    the HDR sources) is supplied here and stamped on the CUDA frames.
    ``frame_metadata`` and ``demux`` are ``build_input``'s: the keys ``input_rec`` stamps on each
    decoded picture, and whether a ``demux`` node splits the file's one stream.
    """
    # A live flow's pictures arrive as their writer commits them, not ahead of time as a file's do.
    # The native reader stamps each with its grain's time on the flow's clock (TAI), and pacing
    # releases it MXL_RELEASE_DELAY after that time, whenever it arrived: a reader that fell out of
    # the ring and left grains out, or a start that stalled, moves no later picture off its output
    # tick. (Paced by arrival instead, such grain timestamps freeze a source whose start stalled.)
    # The demuxer's timestamps run on across what it left out, so its pictures are held a frame
    # after the first one's arrival instead (a jitter buffer), and such a stall leaves the source
    # late, in repeat and drop pairs on the output ticks, until it is late enough to resync.
    if mxl and direct:
        pacing = {"team": f"input_{tag}_tai", "tai_delay": MXL_RELEASE_DELAY}
    elif mxl:
        pacing = {"jitter_margin": fps_den / fps, "initial_jitter_margin": fps_den / fps}
    else:
        pacing = None
    if direct:
        return _direct_raw_input(
            avp, api, tag, path, pixel_format="v210", storage=storage, width=width, height=height, group=group,
            fps=fps, fps_den=fps_den, hwaccel=hwaccel, loop=loop, color=color, pool_frames=pool_frames,
            event_loop=event_loop, native_rate=native_rate, realtime_params=pacing)
    stride = v210_row_stride(width)
    if mxl:
        packets = f"input_{tag}_packed"
        # A stalled writer is waited out. When the flow is recreated or the read fails, the reader
        # restarts the group itself: no end of stream reaches the decoder to restart it from there.
        _add_packet_input(avp, api, tag, {"url": path, "format": "mxl", "options": MXL_READER_OPTIONS,
                                          "auto_restart": "group"},
                          group=group, live=True, routing={"v:0": packets}, demux=demux, restart=_raw_file_restart(loop))
    else:
        packets = _raw_file_packets(avp, api, tag, path, pixel_format="gray", video_size=f"{stride}x{height}",
                                    group=group, fps=fps, fps_den=fps_den, loop=loop, frame_metadata=frame_metadata, demux=demux)
    decoded = f"input_{tag}_decoded"
    avp.addNode(api.DecVideo({
        "name": f"decode_{tag}", "src": packets, "dst": decoded,
        # Gray rows of the v210 stride. An MXL flow reports codec v210 at the picture width:
        # the explicit rawvideo codec reinterprets its bytes in this same shape.
        "codec": "rawvideo", "options": {"video_size": f"{stride}x{height}", "pixel_format": "gray"},
        "group": group, **_raw_file_restart(loop),
    }))
    # Gray wraps the packed bytes; the patched uploader performs v210 unpacking
    # on the GPU and publishes frames of that storage at the actual picture width.
    graph = f"hwupload_cuda=v210_width={width}:v210_format={storage}"
    if color:
        names = {"color_range": "range", "colorspace": "colorspace",
                 "color_primaries": "color_primaries", "color_trc": "color_trc",
                 "chroma_location": "chroma_location"}
        tags = ":".join(f"{target}={color[source]}" for source, target in names.items() if source in color)
        if tags:
            graph += ",setparams=" + tags
    avp.addNode(api.FilterVideo({
        "name": f"unpack_{tag}", "src": decoded, "dst": f"input_{tag}_cuda",
        "hwaccel": hwaccel, "graph": graph, "threads": 1,
        "group": group, **_raw_file_restart(loop),
    }))
    return _pace(avp, api, tag, f"input_{tag}_cuda", fps=fps, fps_den=fps_den, group=group, event_loop=event_loop,
                 native_rate=native_rate, realtime_params=pacing)
