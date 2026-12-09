"""macOS: iosurface_sink publishes paced frames over the socket and holds each surface until the ACK."""
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def build_consumer(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("no C++ compiler available")
    binary = tmp_path / "iosurface_consumer"
    subprocess.run([
        compiler, "-std=c++17", "-D__STDC_CONSTANT_MACROS", "-O0", "-g", "-Wall", "-Wextra",
        "-I", str(ROOT / "src"), "-I", str(ROOT / "deps/include"),
        str(ROOT / "tests/cpp/iosurface_consumer.cpp"), "-o", str(binary),
        "-framework", "IOSurface", "-framework", "CoreFoundation",
    ], check=True)
    return binary


@pytest.mark.skipif(sys.platform != "darwin", reason="Mach ports and IOSurface are macOS-only")
def test_iosurface_sink_publishes_and_holds_until_ack(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg is not available")
    try:
        from pyplumber import AVPlumber
        from pyplumber import node as n
    except ImportError:
        pytest.skip("the native module is not built")

    media = tmp_path / "pattern.mp4"
    subprocess.run([
        ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10",
        "-t", "5", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(media),
    ], check=True, timeout=60)

    consumer = build_consumer(tmp_path)
    socket = f"/tmp/avp-iosink-{os.getpid()}.sock"
    errors = []
    avp = AVPlumber()
    avp.on_exception = lambda *error: errors.append(error)
    group = {"group": "surface"}
    avp.addNode(n.Input({**group, "name": "in", "dst": "packets", "url": str(media),
                         "format": "mp4"}))
    avp.addNode(n.Demux({**group, "name": "demux", "src": "packets",
                         "routing": {"v:0": "video"}}))
    avp.addNode(n.DecVideo({**group, "name": "dec", "src": "video", "dst": "frames"}))
    avp.addNode(n.FilterVideo({**group, "name": "bgra", "src": "frames", "dst": "bgra",
                               "graph": "format=bgra"}))
    avp.addNode(n.Realtime({**group, "name": "pace", "src": "bgra", "dst": "bgra_rt"}))
    avp.addNode(n.IOSurfaceSink({**group, "name": "sink", "src": "bgra_rt", "socket": socket,
                                 "socket_mode": 0o600}))
    avp.group("surface").startNodes()
    try:
        result = subprocess.run([str(consumer), socket, "10"],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert "CONSUMED 10" in result.stdout
        assert not errors, errors
    finally:
        avp.shutdown()
        try:
            os.unlink(socket)
        except FileNotFoundError:
            pass
