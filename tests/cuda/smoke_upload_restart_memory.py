"""Device memory of host uploads across group restarts (CudaFramePool, CudaPinnedUploader.hpp).

Every start of host_to_cuda or packed_to_cuda makes a frame pool of its own. A pool must give its
device memory back once the node has gone and the last of its frames is released: before the fix
each pool kept every frame it had made, about 10 MiB of a 1080p BGRA frame per restart (the Jio
show ran out of device memory on 2026-12-11 from an NDI source whose group restarted every 2 s).

Checks, for host_to_cuda (BGRA, storage bgra) and packed_to_cuda (UYVY to NV12):
  * RESTARTS group restarts leave the device's free memory within two frames of where it was;
  * a frame still out when a restart replaces its upload keeps the pool's memory, and releasing
    it frees it.
The device's free memory is read with cuMemGetInfo: run it on an otherwise idle GPU.
"""
import ctypes
import gc
import os
import tempfile
import time
from pathlib import Path

from _harness import EOF, finish, make_avp
from pyplumber import node as api
from pyplumber.mixer.inputs import _raw_file_packets

RESTARTS = int(os.environ.get("RESTARTS", "20"))
W, H = 1920, 1080
MIB = 1 << 20


class Device:
    """Free device memory, MiB, through the driver API (the primary context of device 0)."""

    def __init__(self):
        self.cuda = ctypes.CDLL("libcuda.so.1")
        assert self.cuda.cuInit(0) == 0, "cuInit"
        device, self.context = ctypes.c_int(), ctypes.c_void_p()
        assert self.cuda.cuDeviceGet(ctypes.byref(device), 0) == 0, "cuDeviceGet"
        assert self.cuda.cuDevicePrimaryCtxRetain(ctypes.byref(self.context), device) == 0, "cuDevicePrimaryCtxRetain"

    def used_mib(self):
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        assert self.cuda.cuCtxPushCurrent_v2(self.context) == 0, "cuCtxPushCurrent"
        try:
            assert self.cuda.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) == 0, "cuMemGetInfo"
        finally:
            self.cuda.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
        return (total.value - free.value) / MIB


def frames(edge, errors, count, timeout=10):
    """The next `count` pictures from `edge` (EOF markers and restarts' gaps skipped). A restart
    interrupts the input ("Immediate exit requested"): that is no error."""
    got, deadline = [], time.monotonic() + timeout
    while len(got) < count:
        real = [e for e in errors if "Immediate exit requested" not in e[2]]
        assert not real, f"node errors: {real}"
        assert time.monotonic() < deadline, f"only {len(got)} of {count} frames in {timeout} s"
        frame = edge.tryGet(100)
        if frame is not None and frame.pts.timestamp != EOF:
            got.append(frame)
    return got


def settle(device, seconds=0.5):
    gc.collect()
    time.sleep(seconds)   # frame_retirement and the driver free asynchronously
    return device.used_mib()


def check(device, kind, fmt, upload_params, frame_mib):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "pictures.raw"
        bytes_per_pixel = 4 if fmt == "bgra" else 2
        path.write_bytes(bytes(range(256)) * (W * H * bytes_per_pixel * 3 // 256))
        avp, errors = make_avp("restart_gpu", capacity=2)
        nodes = []
        try:
            packets = _raw_file_packets(avp, api, "src", str(path), pixel_format=fmt, video_size=f"{W}x{H}",
                                        group="src", fps=25, fps_den=1, loop=True)
            chain = [api.DecVideo({"name": "decode", "src": packets, "dst": "decoded", "codec": "rawvideo",
                                   "pixel_format": fmt, "group": "src"}),
                     api.NodeBase({"type": kind, "name": "upload", "src": "decoded", "dst": "uploaded",
                                   "hwaccel": "restart_gpu", "group": "src", **upload_params})]
            for n in chain:
                nodes.append(n)
                avp.addNode(n)
            out = avp.getEdge("uploaded", "VideoFrame")

            def command(line):
                avp.executeCommandsFromString(line + "\n")

            # Measured with the group stopped: a running upload's pool grows and shrinks by a frame.
            command("group.start src")
            frames(out, errors, 4)
            command("group.stop src")
            base = settle(device)

            command("group.start src")
            for _ in range(RESTARTS):
                command("group.restart src")
                frames(out, errors, 4)
            command("group.stop src")
            grown = settle(device) - base
            assert grown < 2 * frame_mib, (
                f"{kind}: {RESTARTS} restarts kept {grown:.1f} MiB of device memory "
                f"(a {frame_mib:.1f} MiB frame each would be {RESTARTS * frame_mib:.0f})")
            print(f"PASS: {kind} {fmt}: {RESTARTS} group restarts, device memory {grown:+.1f} MiB", flush=True)

            # A frame still out when its upload goes (a restart makes a new one; a stopped group keeps
            # its last nodes until it starts again) keeps that pool's memory; releasing it frees it.
            command("group.start src")
            held = frames(out, errors, 1)
            command("group.restart src")
            frames(out, errors, 4)
            command("group.stop src")
            with_held = settle(device)
            assert held[0].width == W, "the held frame is still a frame"
            del held
            freed = with_held - settle(device)
            assert freed > 0.5 * frame_mib, (
                f"{kind}: releasing the last frame of a restarted upload freed {freed:.1f} MiB, "
                f"not its {frame_mib:.1f} MiB pool frame")
            print(f"PASS: {kind}: releasing the last frame of a restarted upload freed {freed:.1f} MiB", flush=True)
        finally:
            finish(avp, nodes)


device = Device()
check(device, "host_to_cuda", "bgra", {"storage": "bgra", "alpha_mode": "auto"}, W * H * 4 / MIB)
check(device, "packed_to_cuda", "uyvy422", {"storage": "nv12",
                                            "frame_color": {"colorspace": "bt709", "color_range": "tv"}},
      W * H * 1.5 / MIB)
print("PASS: upload pools give their device memory back across group restarts", flush=True)
