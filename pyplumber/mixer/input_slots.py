"""``mixer.input``: stop, start or swap a declared source of a running show; ``mixer.input_status``.

A source is a slot: its chain is the group ``input_<n>`` (application.py), whose input node
``input_<n>`` reads it (and ``input_<n>_key`` the key of a key and fill pair, in the same group).

- stop: the group stops, then every compositor that waits for the source's frames lets go of
  them (``release_input``): the scene slots, every AUX bus and every flattened scene drawing now.
  No tick waits for it, and a scene showing it draws the rest. The keyer has no such input: it
  never waits for a key's source, and a stopped one holds its last picture.
- start: the group starts again; the compositors show it from its first frame's own tick on.
- swap: the input node reads another file (``url``), from the start, by a restart of the group.
  A stopped slot keeps the new file for its next start.

Each op stops, starts or restarts the whole group, decoder included: the input node alone would
leave the packets queued for the decoder, its delayed frames and the frames paced ahead still to
come, and an open decoder would read a new file with the old one's parameter sets (MP4/MOV keep
H.264 and HEVC SPS/PPS in the extradata). With ``canvas.decoder_park_limit`` a CUarray decoder of the same
format is still not made anew: the closed one is parked and the restarted group takes it over.

A swap takes an existing file of the slot's own format only: a video slot a file with the same
codec, size, pixel format and transfer as the one it plays (a still a still), with an audio
stream when the slot plays its audio; a raw slot a file of whole pictures of its declared size.
The control port already sets any node parameter (``node.param.set``); this command offers
nothing beyond that, and less.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from . import config as mixer_config
from .config import ConfigError
from .inputs import v210_row_stride

OPS = ("stop", "start", "swap")
# Frames on their way from a stopped group arrive within this; a compositor told to let go of a
# source before they did would hold one of them again (tests/mixer/source_churn.py --drain).
DRAIN_S = 0.25


def raw_frame_bytes(kind: str, width: int, height: int) -> int:
    """The size of one picture of a headerless raw file. NV12 and P010 are what libav's
    av_image_get_buffer_size(..., align 1) gives, written out as the mixer's Python has no libav
    binding; libav has no v210 pixel format (its v210 is a codec), so v210 is rows of
    v210_row_stride."""
    return {"nv12": width * height * 3 // 2, "p010": width * height * 3,
            "v210": v210_row_stride(width) * height}[kind]


def release_input_commands(compositors: Sequence[str], inputs: Sequence[int]) -> List[str]:
    """Each of *compositors* lets go of the frames of its *inputs*: no tick waits for them."""
    return [f"node.object.set {node} release_input {i}" for node in compositors for i in inputs]


def probe_format(path: str) -> Dict[str, Any]:
    """What a video slot's file must keep for a swap: codec, size, the pixel format the mixer's
    decoder gives (alpha.probe_pix_fmt: a VP8/VP9 alpha file is probed with libvpx) and the
    transfer; and "audio", whether it has an audio stream (a slot that plays its audio needs one)."""
    from .alpha import probe_pix_fmt
    stream = mixer_config.probe_video_stream(path)
    ffprobe = shutil.which("ffprobe")   # probe_video_stream found it
    streams = json.loads(subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type,color_transfer", "-of", "json", path],
        capture_output=True, text=True, timeout=30, check=True).stdout or "{}").get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    return {"codec": stream["codec"], "width": stream["width"], "height": stream["height"],
            "pix_fmt": probe_pix_fmt(path), "color_transfer": video.get("color_transfer", ""),
            "audio": any(s.get("codec_type") == "audio" for s in streams)}


@dataclass
class _Slot:
    source: mixer_config.Source
    group: str
    node: str                        # the input node a swap gives the url
    program_inputs: Tuple[int, ...]  # the scene slots' inputs: one per alias of the source
    pad: int                         # the AUX buses' and flatten nodes' input
    external: bool                   # fed over CUDA IPC (MixerOptions.cuda_ipc_inputs)
    url: str
    running: bool = True             # False also for a group that did not start with the show

    def refusal(self, op: str) -> Optional[str]:
        """Why *op* does not apply to this slot; None when it does."""
        s = self.source
        if s.kind == "scene":
            return "a flattened scene is drawn by the mixer, not read: mixer.flatten switches it"
        if s.kind == "browser":
            return ("a browser page is painted by the capture service: a restarted import shows a static page "
                    "only once the page reloads there")
        if op != "swap":
            return None
        if self.external:
            return "a CUDA IPC source is fed by another process"
        if s.kind in ("ndi", "mxl"):
            return f"an {s.kind.upper()} source is a live feed named in the show, not a file"
        if s.alpha and s.alpha_params.layout == "key_fill":
            return "a key and fill pair is two files; it swaps by a new show"
        if mixer_config.is_sequence_path(s.location):
            return "an image sequence is a pattern of files; it swaps by a new show"
        return None


class InputSlots:
    """Every declared source of a show built from a config, as a slot ``mixer.input`` stops, starts
    and swaps. *program*: the scene slots' compositors; *program_inputs*: each declared source's
    inputs of them (application.py's compositor_inputs); *aux*: the AUX buses' compositors;
    *flatten_nodes*: the flatten nodes drawing now (they come and go with scene edits).
    ``lock`` serialises the ops; status reads without it, so ops and their probes never stall it."""

    def __init__(self, avp, cfg, *, program: Sequence[str], program_inputs: Sequence[Tuple[int, ...]],
                 aux: Sequence[str] = (), flatten_nodes: Callable[[], Sequence[str]] = tuple,
                 external: Sequence[str] = (), probe: Callable[[str], Dict[str, Any]] = probe_format,
                 drain_sec: float = DRAIN_S):
        self.avp, self.program, self.aux, self.flatten_nodes = avp, tuple(program), tuple(aux), flatten_nodes
        self.probe, self.drain_sec = probe, drain_sec
        self.lock = threading.Lock()
        self.slots: Dict[str, _Slot] = {}
        declared = 0
        for index, source in enumerate(cfg.sources):
            if source.kind == "scene":
                self.slots[source.id] = _Slot(source, "", "", (), -1, False, source.location)
                continue
            ipc = source.id in external
            node = f"input_{index}_vmm_source" if ipc else f"input_{index}"
            self.slots[source.id] = _Slot(source, f"input_{index}", node, tuple(program_inputs[declared]),
                                          cfg.pad_index(source.id), ipc, source.location)
            declared += 1

    def _row(self, slot: _Slot) -> Dict[str, Any]:
        return {"source": slot.source.id, "kind": slot.source.kind, "alpha_label": slot.source.alpha_label,
                "state": "on" if slot.running else "stopped", "url": slot.url,
                "ops": [op for op in OPS if slot.refusal(op) is None]}

    def status(self) -> List[Dict[str, Any]]:
        return [self._row(slot) for slot in self.slots.values()]

    def set(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """``{"source", "op": "stop" | "start" | "swap", "url"? (swap)}``: the slot's status row
        afterwards. A stop of a stopped slot, or a start of a running one, changes nothing."""
        if not isinstance(request, dict):
            raise ConfigError("mixer.input needs an object")
        slot, op = self.slots.get(request.get("source")), request.get("op")
        if slot is None:
            raise ConfigError(f"mixer.input: unknown source {request.get('source')!r} (one of: {', '.join(self.slots)})")
        if op not in OPS:
            raise ConfigError(f"mixer.input: op must be one of {', '.join(OPS)}")
        unknown = set(request) - {"source", "op", *(("url",) if op == "swap" else ())}
        if unknown:
            raise ConfigError(f"mixer.input {op}: unknown field(s) {', '.join(sorted(unknown))}")
        reason = slot.refusal(op)
        if reason:
            raise ConfigError(f"mixer.input: '{slot.source.id}' cannot {op}: {reason}")
        url, playing = request.get("url"), slot.url
        if op == "swap":   # ffprobe takes seconds: before the lock
            self._check_file(slot, url, playing)
        with self.lock:
            if op == "swap":
                if slot.url != playing:
                    raise ConfigError(f"mixer.input: '{slot.source.id}' was swapped to {slot.url} meanwhile; swap again")
                self._swap(slot, url)
            elif op == "stop" and slot.running:
                self._stop(slot)
            elif op == "start" and not slot.running:
                self._start(slot)
            return self._row(slot)

    def release_absent(self, groups: Sequence[str], failed: Sequence[str] = ()) -> None:
        """The show went on air without the sources of *groups*: no compositor waits for them. Those
        in *failed* did not start and count as stopped, so a ``start`` starts them."""
        with self.lock:
            absent = [slot for slot in self.slots.values() if slot.group and slot.group in groups]
            for slot in absent:
                slot.running = slot.running and slot.group not in failed
            self._run(*[c for slot in absent for c in self._release(slot)])

    def _run(self, *commands: str) -> None:
        # As every mixer command that drives nodes: the engine logs a failed command.
        self.avp.executeCommandsFromString("\n".join(commands))

    def _release(self, slot: _Slot) -> List[str]:
        """Every compositor that waits for *slot*'s frames lets go of them."""
        return [*release_input_commands(self.program, slot.program_inputs),
                *release_input_commands((*self.aux, *self.flatten_nodes()), (slot.pad,))]

    def _stop(self, slot: _Slot) -> None:
        self._run(f"group.stop {slot.group}")
        slot.running = False
        if self.drain_sec:
            time.sleep(self.drain_sec)
        self._run(*self._release(slot))

    def _start(self, slot: _Slot) -> None:
        self._run(f"group.start {slot.group}")
        slot.running = True

    def _swap(self, slot: _Slot, url: str) -> None:
        self._run(f"node.param.set {slot.node} url {json.dumps(url)}")
        slot.url = url
        if slot.running:
            self._run(f"group.restart {slot.group}")

    def _check_file(self, slot: _Slot, url: Any, playing: str) -> None:
        s, where = slot.source, f"mixer.input: '{slot.source.id}' swap"
        if not isinstance(url, str) or not os.path.isabs(url) or not os.path.isfile(url):
            raise ConfigError(f"{where} needs url, the absolute path of an existing file")
        if s.kind in mixer_config.RAW_STORAGE:
            frame, size = raw_frame_bytes(s.kind, s.width, s.height), os.path.getsize(url)
            if not size or size % frame:
                raise ConfigError(f"{where}: {url} is not whole {s.width}x{s.height} {s.kind} pictures ({frame} bytes each)")
            return
        still = bool(s.alpha and s.alpha_params.still)
        if url.lower().endswith(mixer_config.STILL_SUFFIXES) != still:
            raise ConfigError(f"{where}: a {'still' if still else 'clip'} slot takes a {'still' if still else 'clip'}")
        try:
            old, new = self.probe(playing), self.probe(url)
        except subprocess.TimeoutExpired as exc:
            raise ConfigError(f"{where}: ffprobe did not read the format within {exc.timeout:g} s") from exc
        except (ConfigError, OSError, ValueError, subprocess.SubprocessError) as exc:
            raise ConfigError(f"{where}: cannot read the format: {exc}") from exc
        video = lambda f: {k: v for k, v in f.items() if k != "audio"}
        if not new.get("pix_fmt") or video(new) != video(old):
            raise ConfigError(f"{where}: {url} is {video(new)}, the slot plays {video(old)}; a swap keeps the format")
        if s.has_audio and not new.get("audio"):
            raise ConfigError(f"{where}: {url} has no audio stream; the slot plays its audio")


def register_input_commands(avp, slots: InputSlots) -> None:
    avp.registerControlCommand("mixer.input", lambda arg: json.dumps(slots.set(json.loads(arg))) + "\n", True)
    avp.registerControlCommand("mixer.input_status", lambda _arg: json.dumps(slots.status()) + "\n", True, True)
