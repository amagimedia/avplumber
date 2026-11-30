"""Shared scaffolding for the CUDA smokes: AVPlumber setup, the packed-v210
ingest chain, plane extraction, the frame drain loop, condition polling and
encoding pictures through FFmpeg."""

import subprocess
import time

import numpy as np

EOF = -(1 << 63)


def make_avp(hwaccel, capacity=3):
    """AVPlumber with a CUDA hwaccel and an error sink; returns (avp, errors)."""
    from pyplumber import AVPlumber
    avp = AVPlumber()
    errors = []
    avp.on_exception = lambda *e: errors.append(tuple(map(str, e)))
    avp.edges.planCapacity("*", capacity)
    avp.executeCommandsFromString(f'hwaccel.init {{"name":"{hwaccel}","type":"cuda"}}')
    return avp, errors


def v210_chain(nodes, tag, path, *, width, height, stride, fmt, hwaccel, color,
               sample_aspect_ratio="1/1"):
    """Frame packed CPU bytes as gray, then upload and unpack with patched FFmpeg."""
    from pyplumber.node import DecVideo, Demux, FilterVideo, Input
    tags = {"range" if key == "color_range" else key: value for key, value in color.items()}
    graph = [f"hwupload_cuda=v210_width={width}", "settb=1/90000",
             f"setsar={sample_aspect_ratio}"]
    if tags:
        graph.append("setparams=" + ":".join(f"{key}={value}" for key, value in tags.items()))
    if fmt == "nv16":
        graph[0] += ":v210_format=nv16"
    elif fmt != "p210le":
        graph.append(f"scale_cuda=format={fmt}")
    nodes += [
        Input({"name": f"in_{tag}", "url": str(path), "format": "rawvideo", "dst": f"pkt_{tag}",
               "options": {"pixel_format": "gray", "video_size": f"{stride}x{height}",
                           "framerate": "60"}}),
        Demux({"name": f"demux_{tag}", "src": f"pkt_{tag}", "routing": {"v:0": f"packed_{tag}"}}),
        DecVideo({"name": f"decode_{tag}", "src": f"packed_{tag}", "dst": f"bytes_{tag}",
                  "codec": "rawvideo", "pixel_format": "gray"}),
        FilterVideo({"name": f"unpack_{tag}", "src": f"bytes_{tag}", "dst": f"gpu_{tag}",
                     "hwaccel": hwaccel, "threads": 1, "graph": ",".join(graph)}),
    ]
    return f"gpu_{tag}"


def frame_planes(frame, fmt):
    """Downloaded frame -> (Y, U, V) logical sample planes."""
    if fmt == "nv16":
        y, uv = (np.frombuffer(d, np.uint8).reshape(frame.height, pitch)[:, :frame.width]
                 for d, pitch in zip(frame.data[:2], frame.linesize[:2]))
        return y, uv[:, 0::2], uv[:, 1::2]
    if fmt in ("p010le", "p210le"):
        heights = (frame.height, (frame.height + 1) // 2 if fmt == "p010le" else frame.height)
        y, uv = [np.frombuffer(d, "<u2").reshape(h, p // 2)
                 for d, p, h in zip(frame.data[:2], frame.linesize[:2], heights)]
        y, uv = y[:, :frame.width], uv[:, :frame.width]
        assert not np.any(y & 63) and not np.any(uv & 63), f"{fmt} low bits must be zero"
        return y >> 6, uv[:, 0::2] >> 6, uv[:, 1::2] >> 6
    widths = [frame.width, frame.width // 2, frame.width // 2] if fmt != "yuv444p10le" \
        else [frame.width] * 3
    return tuple(np.frombuffer(d, "<u2").reshape(frame.height, p // 2)[:, :w]
                 for d, p, w in zip(frame.data[:3], frame.linesize[:3], widths))


def nv12_planes(frame):
    """Downloaded NV12 frame -> (luma, interleaved chroma) as 8-bit arrays."""
    data, linesize = frame.data, frame.linesize   # each access copies
    return tuple(np.frombuffer(data[i], np.uint8).reshape(rows, linesize[i])[:, :frame.width]
                 for i, rows in enumerate((frame.height, frame.height // 2)))


# Luma rows per chroma row of the mixer's semiplanar canvases.
CHROMA_ROW_STEP = {"nv12": 2, "p010le": 2, "nv16": 1, "p210le": 1}


def semiplanar_planes(fmt):
    """A reader of downloaded frames of the semiplanar canvas format *fmt* (nv12, nv16, p010le,
    p210le): frame -> (luma, interleaved chroma) as codes of the canvas's depth, laid out as
    nv12_planes lays them out (a chroma row is 2 luma rows on 4:2:0, 1 on 4:2:2)."""
    step, wide = CHROMA_ROW_STEP[fmt], fmt in ("p010le", "p210le")

    def planes(frame):
        data, linesize = frame.data, frame.linesize   # each access copies
        rows = (frame.height, (frame.height + step - 1) // step)
        out = []
        for i, count in enumerate(rows):
            samples = np.frombuffer(data[i], "<u2" if wide else np.uint8)
            plane = samples[:count * linesize[i] // samples.itemsize].reshape(count, -1)[:, :frame.width]
            out.append(plane >> 6 if wide else plane)
        return tuple(out)
    return planes


class RtpReceiver:
    """Counts the RTP packets an output of *codec* ("h264" or "hevc") sends to 127.0.0.1:*port*
    and reads its SPS's profile: the chroma formats a profile allows (only 4:2:0 for H.264
    Baseline, Main and High, HEVC Main and Main 10)."""
    H264_420 = {66: "H.264 Baseline", 77: "H.264 Main", 100: "H.264 High"}
    HEVC_420 = {1: "HEVC Main", 2: "HEVC Main 10"}

    def __init__(self, port: int, codec: str):
        import socket
        import threading
        self.codec, self.packets, self.profile = codec, 0, None
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", port))
        self.socket.settimeout(0.2)
        self.running = True
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self):
        while self.running:
            try:
                packet = self.socket.recv(65536)
            except OSError:
                continue
            self.packets += 1
            if self.profile is None and len(packet) > 20:
                self.profile = self._sps_profile(packet[12 + 4 * (packet[0] & 0x0F):])

    def _sps_profile(self, p: bytes):
        """profile_idc of an SPS in this RTP payload (a single unit, one of an aggregation packet's
        units, or a fragmentation unit's start), else None. The encoder writes an access unit
        delimiter first, so an aggregation packet is searched unit by unit."""
        h264 = self.codec == "h264"
        header = 1 if h264 else 2                             # NAL unit header bytes
        kind = (lambda b: b & 0x1F) if h264 else (lambda b: (b >> 1) & 0x3F)
        sps, aggregate, fragment = (7, 24, 28) if h264 else (33, 48, 49)
        # The byte after the unit header is profile_idc in H.264; in HEVC the SPS's first byte comes
        # before general_profile_idc (the low 5 bits of the next).
        profile = (lambda unit: unit[1]) if h264 else (lambda unit: unit[3] & 0x1F)
        units = []
        if kind(p[0]) == aggregate:
            at = header
            while at + 2 < len(p):
                size = int.from_bytes(p[at:at + 2], "big")
                units.append(p[at + 2:at + 2 + size])
                at += 2 + size
        elif kind(p[0]) == fragment:
            fu = p[header]
            if fu & 0x80 and (fu & 0x1F if h264 else fu & 0x3F) == sps:
                return p[header + 1] if h264 else p[header + 2] & 0x1F   # the unit's payload, without its header
        else:
            units.append(p)
        return next((profile(u) for u in units if len(u) > 4 and kind(u[0]) == sps), None)

    def chroma_420(self) -> str:
        """The stream's profile, which must allow 4:2:0 only."""
        assert self.profile is not None, f"no SPS among {self.packets} RTP packets"
        name = (self.H264_420 if self.codec == "h264" else self.HEVC_420).get(self.profile)
        assert name, f"{self.codec} profile_idc {self.profile} is not a 4:2:0-only profile"
        return name

    def close(self):
        self.running = False
        self.thread.join()
        self.socket.close()


def start(avp, nodes, group, edge):
    """Register nodes under one group with auto_restart off, start them, return the edge."""
    for node in nodes:
        node.parameters.update({"group": group, "auto_restart": "off"})
        avp.addNode(node)
    out = avp.getEdge(edge, "VideoFrame")
    avp.group(group).startNodes()
    return out


def wait_for(predicate, label="condition", timeout=10, errors=()):
    """Poll *predicate* until it holds; fail on the first recorded error or after *timeout* seconds."""
    deadline = time.monotonic() + timeout
    while not predicate():
        assert not errors, errors
        assert time.monotonic() < deadline, f"{label} timed out"
        time.sleep(.005)


def drain(edge, errors, timeout, limit=None, state=None):
    """Yield frames until EOF, *limit* frames, an error or the deadline.
    ``state`` (a dict) receives ``eof`` and ``count`` for callers that care."""
    deadline = time.monotonic() + timeout
    count, eof = 0, False
    while time.monotonic() < deadline and not errors and (limit is None or count < limit):
        frame = edge.tryGet(100)
        if frame is None:
            continue
        if frame.pts.timestamp == EOF:
            eof = True
            break
        count += 1
        yield frame
    if state is not None:
        state.update(eof=eof, count=count)


def finish(avp, nodes, timeout=10):
    """Tear the instance down. avplumber's finite-graph shutdown can hang in the
    stop/start race of a group being torn down; a smoke must not stall on it,
    so the instance is abandoned (leaked) after *timeout* seconds."""
    import threading
    nodes.clear()
    worker = threading.Thread(target=avp.shutdown, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        print(f"WARNING: avp.shutdown() hung for {timeout}s; leaking the instance", flush=True)


def encode_pictures(command, pictures):
    """Run *command* (an FFmpeg reading raw pictures from its stdin) on the bytes of each of
    *pictures*; returns its exit status."""
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None   # stdin=PIPE
    with process.stdin as pipe:
        for picture in pictures:
            pipe.write(picture)
    return process.wait()
