"""Alpha inputs: sources whose own alpha the mixer keeps (ProRes 4444, QuickTime Animation, PNG and
other files whose decoder yields alpha, and NDI senders with alpha).

A CPU-decoded picture goes to the GPU in the layout its decoder made it: one copy into page-locked
memory, one transfer, and one kernel that converts and premultiplies it there (the host_to_cuda
node). No swscale, no ``format=`` and no ``hwupload`` filter is in that chain.

A key and fill pair (alpha.layout key_fill) is two files a GPU decodes: no CPU decode and no
upload at all. A node pairs their frames by timestamp and one kernel pass makes the same alpha
layer of them, alpha being the key's luma (cuda_alpha_layer).

A file whose layout the kernel's reader does not cover (a paletted or 16-bit PNG, CineForm's
planar RGB, float EXR...), or whose layout no probe tells, plays through the fallback chain
instead: swscale to RGBA and FFmpeg's upload, what every alpha source went through before.

This module builds that part of a source's graph (application.py calls it) and serves
``mixer.alpha_status`` and ``mixer.alpha``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from typing import Any, Dict, List, Optional

from . import config as mixer_config
from .inputs import ALPHA_CODEC_MAP

# Decoded frames waiting in front of pacing beyond the decoder's frame threads: a frame-threaded
# decoder has delivered nothing yet when a loop wraps, and these cover the refill. They are host
# memory only (17 MB a 1080p 12-bit 4:4:4:4 frame); the upload is behind pacing.
DECODE_AHEAD_MARGIN = 2
# A clip's page-locked frames beyond its decoder's threads and the queue after it: the one its
# pacing holds and the one host_to_cuda uploads.
PINNED_IN_FLIGHT = 2

log = logging.getLogger("mixer")

# The layouts host_to_cuda's alpha reader takes, by FFmpeg's pixel format names. The definition
# is the family table of src/nodes/hwaccel/alpha_convert_table.h (kAlphaFamilies), which reads
# libavutil's descriptors; this names the same formats for a choice made before any node exists.
# It may name fewer than the table (such a file plays through the fallback), never more: the node
# refuses a layout it cannot read.
_NATIVE_LAYOUT = re.compile(
    r"rgba|bgra|argb|abgr|rgb0|bgr0|0rgb|0bgr"                    # packed 8-bit RGB(A)
    r"|yuva?(420|422|444)p((9|10|12|14|16)(le|be))?|yuvj(420|422|444)p"   # planar Y'CbCr(A), 8 to 16 bits
    r"|uyvy422|yuyv422|yvyu422")                                  # packed 8-bit 4:2:2
# What the fallback chain's frames are on the GPU: straight RGBA, as swscale makes them.
FALLBACK_STORAGE = "rgba"


def is_native_layout(pix_fmt: str) -> bool:
    """Whether host_to_cuda's alpha reader takes frames of *pix_fmt* (FFmpeg's name) as they are."""
    return bool(_NATIVE_LAYOUT.fullmatch(pix_fmt or ""))


def probe_pix_fmt(path: str) -> str:
    """The pixel format the mixer's decoder gives the first video stream of *path*; "" when nothing
    tells (no ffprobe, no such file yet, a stream it cannot open). A codec the mixer decodes with
    another decoder for its alpha (ALPHA_CODEC_MAP: VP8/VP9 in WebM, whose native decoders give
    yuv420p without the alpha stream) is probed with that decoder; an ffprobe without it tells
    nothing ("")."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return ""
    try:
        codec, _, pix_fmt = mixer_config._ffprobe_video(ffprobe, path, "codec_name,pix_fmt", "csv=p=0").strip() \
            .split("\n")[0].strip(",").partition(",")
        decoder = ALPHA_CODEC_MAP.get(codec)
        if not decoder:
            return pix_fmt
        return subprocess.run([ffprobe, "-v", "error", "-codec:v", decoder, "-select_streams", "v:0", "-show_entries",
                               "stream=pix_fmt", "-of", "csv=p=0", path],
                              capture_output=True, text=True, timeout=30).stdout.strip().split("\n")[0].strip(",")
    except (OSError, subprocess.SubprocessError):
        return ""


def fallback_layout(source, probe=None) -> Optional[str]:
    """None when alpha *source* takes the native chain; else the pixel format that sends it to the
    fallback chain, "" for one no probe tells. A sender's frames (NDI) are asked for as BGRA, so
    only a file is probed. Never the fallback for a layout the reader takes."""
    if source.kind != "video":
        return None
    pix_fmt = (probe or probe_pix_fmt)(source.location)
    return None if is_native_layout(pix_fmt) else pix_fmt


def upload_node(index: int) -> str:
    """The name of the node that uploads and converts alpha source *index*'s frames."""
    return f"alpha_upload_{index}"


def layer_node(index: int) -> str:
    """The name of the node that makes the alpha layer of key and fill pair *index*."""
    return f"alpha_layer_{index}"


def key_tag(index: int) -> str:
    """build_input's tag of the key's chain of key and fill pair *index* (the fill's is the index)."""
    return f"{index}_key"


def is_key_fill(source) -> bool:
    return bool(source.alpha) and source.alpha_params.layout == "key_fill"


def pair_team(index: int) -> str:
    """The realtime team of key and fill pair *index*: both chains are paced with one clock offset,
    so the two frames of one instant leave with one timestamp and cuda_alpha_layer can pair them."""
    return f"input_{index}_pair"


# How far apart the timestamps of a fill frame and its key frame may be (pairing pts), in seconds.
# The two leave their pacing with one timestamp up to rounding, and a neighbour is a whole frame
# away (8 ms at 120 fps) whatever the files' rate, which the show file does not tell.
PAIR_TOLERANCE_S = 0.004

# The key's pacing follows the fill's: only the fill re-derives the pair's clock offset after a jump.
KEY_REALTIME = {"master": False}


def decoder_params(source, cfg, cpus: Optional[int] = None, *, native: bool = True) -> Dict[str, Any]:
    """DecVideo parameters of an alpha video *source*: libavcodec on the CPU (NVDEC drops alpha),
    in the codec's own format, on several threads. One thread, which a GPU-decoded source gets,
    does not keep up with 1080p50 ProRes 4444.

    A clip on the *native* chain (not the fallback's filter graph) is decoded into page-locked
    memory, which the GPU reads itself: copying every picture to such memory first was a tenth of
    a core for a 1080p25 ProRes 4444 clip. Not a still's one picture. Its blocks are made when the
    decoder opens, as many as it has frames out at once: one a thread, the decoded frames queued
    ahead (decoded_ahead) and PINNED_IN_FLIGHT more."""
    spec = source.alpha_spec
    threads = 1 if spec.still else mixer_config.alpha_decode_threads(source, cfg.sources, cpus or os.cpu_count() or 1)
    options = {"threads": threads, "thread_type": "frame+slice"}
    pinned = native and not spec.still
    blocks = threads + decoded_ahead(source, cfg, {"options": options}) + PINNED_IN_FLIGHT
    budget = {"budget_mib": cfg.pinned_frames_budget_mib} if cfg.pinned_frames_budget_mib else {}
    # WebM's VP8/VP9 alpha is read by libvpx only (ALPHA_CODEC_MAP), unless the source names a decoder.
    return {"hwaccel_only_for_codecs": [], "options": options,
            **({"pinned_frames": {"blocks": blocks, "name": source.id, **budget}} if pinned else {}),
            **({"codec_map": ALPHA_CODEC_MAP} if spec.decoder == "auto" else {"codec": spec.decoder})}


def sequence_input(source) -> Dict[str, Any]:
    """build_input's parameters for an alpha *source* that is an image sequence (``lower_%04d.png``),
    {} for any other: FFmpeg's image2 demuxer, which gives numbered pictures the source's rate (they
    carry none). It loops and is paced like a clip."""
    if not (source.alpha and source.kind == "video" and mixer_config.is_sequence_path(source.location)):
        return {}
    return {"input_params": {"format": "image2", "options": {"framerate": mixer_config.rate_text(source.fps)}}}


def decoded_ahead(source, cfg, params: Dict[str, Any]) -> Optional[int]:
    """Capacity of an alpha video source's decoded-frames queue: the show's
    canvas.decoded_frames_ahead, but at least the decoder's threads and a margin."""
    wanted = params["options"]["threads"] + DECODE_AHEAD_MARGIN
    return wanted if cfg.decoded_frames_ahead is None else max(cfg.decoded_frames_ahead, wanted)


def storage(cfg, fallback: bool = False) -> str:
    """What an alpha source's frames are on the GPU, as models.MixerSource.pixel_format: bgra, or
    the canvas's own format for the YUVA alpha layer (canvas.alpha_layer "yuva"); straight rgba on
    the *fallback* chain, which is never an alpha layer."""
    return FALLBACK_STORAGE if fallback else "bgra" if cfg.alpha_layer == "bgra" else cfg.working_format


def _layer_params(source, cfg) -> Dict[str, Any]:
    """What both nodes that make an alpha layer are told about alpha *source* and the canvas."""
    spec = source.alpha_spec
    yuva = cfg.alpha_layer == "yuva"
    declared = {k: v for k, v in (("colorspace", spec.colorspace), ("color_range", spec.color_range)) if v}
    return {"storage": "yuva" if yuva else "bgra", "alpha_mode": spec.mode, "source": source.id,
            **({"canvas_format": cfg.working_format, "canvas_color": cfg.out_color.transfer} if yuva else {}),
            **({"source_color": declared} if declared else {}),
            # bgra frames are SDR graphics; an alpha layer is the canvas's own colour.
            "frame_color": (cfg.out_color if yuva else source.color).tags}


def _node(node_type: str, parameters: Dict[str, Any]):
    """A node of one of the two types that make alpha layers (host_to_cuda, cuda_alpha_layer). They
    are the mixer's own, so their classes are made here and not in pyplumber.node."""
    from pyplumber.node import InternalNode
    return type(node_type, (InternalNode,), {"TYPE": node_type})(parameters)


def add_key_fill(avp, api, index: int, source, cfg, fill_edge: str, key_edge: str, *, group: str, hwaccel: str, fps: str) -> str:
    """Add the node that makes one alpha layer of key and fill pair *source*, whose two paced chains
    of GPU-decoded frames end on *fill_edge* and *key_edge*; return the CUDA edge. *fps*: the pair's
    frame rate, which tells how far apart two timestamps of one instant may be."""
    spec = source.alpha_spec
    out = f"input_{index}_{storage(cfg)}"
    avp.addNode(_node("cuda_alpha_layer", {
        "name": layer_node(index), "src": [fill_edge, key_edge], "dst": out, "hwaccel": hwaccel, "group": group,
        "auto_restart": "group", "layout": "key_fill", "fps": fps,
        # Files share timestamps; a key signal is limited range (16 clear, 235 opaque) unless declared.
        "pairing": "pts" if spec.pairing == "auto" else spec.pairing,
        **({} if spec.pairing == "latest" else {"tolerance": PAIR_TOLERANCE_S}),
        "key_range": "limited" if spec.key_range == "auto" else spec.key_range,
        **_layer_params(source, cfg)}))
    return out


def add_upload(avp, api, index: int, source, cfg, edge: str, *, group: str, hwaccel: str, fps: str,
               fallback_graph: Optional[str] = None) -> str:
    """Add alpha *source*'s upload behind its paced CPU frames on *edge*; return the CUDA edge.

    After pacing, not between decoder and pacing: a seek walks up from the realtime node to the
    decoder, and frames waiting in front of pacing stay host memory. A still's one picture is
    uploaded once; its EOF is swallowed and the same GPU frame repeated at *fps*, so consumers see
    an unchanged buffer. *fallback_graph*: the filter graph that converts and uploads instead, for
    a source on the fallback chain (fallback_layout).
    """
    spec = source.alpha_spec
    fallback = fallback_graph is not None
    stored = storage(cfg, fallback)
    out = f"input_{index}_{stored}"
    still = spec.still
    node = {"name": upload_node(index), "src": edge, "dst": f"{out}_once" if still else out, "hwaccel": hwaccel, "group": group,
            # A still's file ends after its picture: nothing restarts, or it would be decoded again.
            **({} if still else {"auto_restart": "group"})}
    if fallback:
        if still:
            # A filter graph asks upstream for a frame rate when its first frame comes, and a
            # still's decoder has ended with its file by then: this node states the rate instead.
            avp.addNode(api.ForceFPS({"name": f"alpha_rate_{index}", "src": edge, "dst": f"{out}_timed", "fps": fps, "group": group}))
            node["src"] = f"{out}_timed"
        avp.addNode(api.FilterVideo({**node, "graph": fallback_graph}))
    else:
        avp.addNode(_node("host_to_cuda", {**node, **_layer_params(source, cfg)}))
    if still:
        avp.addNode(api.AssumeVideoFormat({
            "name": f"alpha_still_{index}", "src": f"{out}_once", "dst": f"{out}_kept", "ignore_eof": True,
            "width": source.width, "height": source.height, "pixel_format": "cuda",
            "real_pixel_format": stored, "group": group}))
        avp.addNode(api.RepeatLastFrame({"name": f"alpha_hold_{index}", "src": f"{out}_kept", "dst": out,
                                         "fps": fps, "group": group}))
    return out


class AlphaInputs:
    """The show's alpha inputs with an upload node, for ``mixer.alpha_status`` and ``mixer.alpha``."""

    def __init__(self, avp, cfg, nodes: Dict[str, str], threads: Optional[Dict[str, int]] = None,
                 fallbacks: Optional[Dict[str, str]] = None):
        """*nodes*: each source's upload node. *fallbacks*: the sources on the fallback chain, each
        with the pixel format that sent it there ("" when no probe told)."""
        self.avp, self.cfg, self.nodes, self.threads = avp, cfg, dict(nodes), dict(threads or {})
        self.fallbacks = dict(fallbacks or {})
        self.overrides: Dict[str, str] = {}
        self.last: Dict[str, Dict[str, Any]] = {}   # each upload node's last stats

    def _row(self, source) -> Dict[str, Any]:
        row = {"source": source.id, "kind": source.kind, "alpha_label": source.alpha_label,
               "layout": source.alpha_layout}
        name = self.nodes.get(source.id)
        if name is None:
            return row   # a browser page (or a flattened scene): no upload of its own
        threads = {"decode_threads": self.threads[source.id]} if source.id in self.threads else {}
        if source.id in self.fallbacks:
            # Converted by swscale and uploaded by a filter graph, which counts nothing.
            return {**row, "layout": "fallback", "format": self.fallbacks[source.id], "storage": FALLBACK_STORAGE,
                    "mode": source.alpha_params.mode, "mode_override": None, **threads}
        try:
            node = self.avp.node(name)
            stats = (node.getObject("stats") if node is not None else None) or {}
            self.last[source.id] = stats
        except RuntimeError:
            # A still's upload ends with its file, after its one picture: what it last said stands.
            stats = self.last.get(source.id, {})
        return {**row, "format": stats.get("pixel_format", ""), "storage": stats.get("storage", ""),
                "mode": source.alpha_params.mode, "mode_override": self.overrides.get(source.id),
                "premultiplied_source": stats.get("premultiplied_source"),
                **{key: stats.get(key, 0) for key in ("frames", "copy_us", "upload_us", "convert_us")}, **threads,
                # A key and fill pair: how its frames were matched (cuda_alpha_layer's counters).
                **({"pairing": stats["pairing"], "key_format": stats.get("key_format", "")} if "pairing" in stats else {})}

    def status(self) -> List[Dict[str, Any]]:
        return [self._row(s) for s in self.cfg.sources if s.has_alpha]

    def set(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """``{"source": id, "mode": "auto" | "straight" | "premultiplied"}``: how the source's colour
        relates to its alpha, from its next frame on; what an operator switches when a graphic's
        edges look wrong. Not written to the show file: a restart reads the config again."""
        source_id, mode = request.get("source"), request.get("mode")
        converted = [sid for sid in self.nodes if sid not in self.fallbacks]
        if source_id in self.fallbacks:
            raise ValueError(f"mixer.alpha: '{source_id}' plays through the fallback chain (its pixel format "
                             f"{self.fallbacks[source_id] or 'is unknown and'} has no GPU conversion): "
                             "its alpha mode is the show file's alpha.mode")
        if source_id not in converted:
            raise ValueError(f"mixer.alpha: '{source_id}' is not an alpha input with a conversion "
                             f"(one of: {', '.join(converted) or 'none'})")
        if mode not in mixer_config.ALPHA_MODES:
            raise ValueError(f"mixer.alpha: mode must be one of {', '.join(mixer_config.ALPHA_MODES)}")
        self.avp.executeCommandsFromString(
            f"node.object.set {self.nodes[source_id]} conversion {json.dumps({'alpha_mode': mode})}")
        self.overrides[source_id] = mode
        return self._row(self.cfg.source(source_id))


def register_alpha_commands(avp, inputs: AlphaInputs) -> None:
    avp.registerControlCommand("mixer.alpha", lambda arg: json.dumps(inputs.set(json.loads(arg))) + "\n", True)
    avp.registerControlCommand("mixer.alpha_status", lambda _arg: json.dumps(inputs.status()) + "\n", True, True)   # polled: not logged
