"""macOS: iosurface_source receives published surfaces, emits frames and acknowledges their release."""
import os
import pathlib
import shutil
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def build_producer(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("no C++ compiler available")
    binary = tmp_path / "iosurface_producer"
    subprocess.run([
        compiler, "-std=c++17", "-D__STDC_CONSTANT_MACROS", "-O0", "-g", "-Wall", "-Wextra",
        "-I", str(ROOT / "src"), "-I", str(ROOT / "deps/include"),
        str(ROOT / "tests/cpp/iosurface_producer.cpp"), "-o", str(binary),
        "-framework", "IOSurface", "-framework", "CoreFoundation",
    ], check=True)
    return binary


@pytest.mark.skipif(sys.platform != "darwin", reason="Mach ports and IOSurface are macOS-only")
def test_iosurface_source_receives_and_acks(tmp_path):
    try:
        from pyplumber import AVPlumber
        from pyplumber import node as n
    except ImportError:
        pytest.skip("the native module is not built")

    # sun_path is 104 bytes on macOS; pytest's tmp_path is too long.
    socket = f"/tmp/avp-iosource-{os.getpid()}.sock"
    errors = []
    avp = AVPlumber()
    avp.on_exception = lambda *error: errors.append(error)
    group = {"group": "surface"}
    avp.addNode(n.IOSurfaceSource({**group, "name": "src", "socket": socket, "dst": "out"}))
    avp.addNode(n.NullSink({**group, "name": "sink", "src": "out"}))
    avp.group("surface").startNodes()
    try:
        binary = build_producer(tmp_path)
        result = subprocess.run([str(binary), socket, "5", "64", "48"],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert "PRODUCED 5" in result.stdout

        # The producer returns only after it read every ACK, so its exit code proves the release
        # path. The ACK counters in frame_stats are per connection and reset on disconnect; the
        # received count is cumulative.
        deadline = time.monotonic() + 5
        stats = {}
        while time.monotonic() < deadline:
            stats = avp.node("src").getObject("frame_stats")
            if stats.get("received", 0) >= 5:
                break
            time.sleep(0.05)
        assert stats.get("received", 0) >= 5, stats
        assert not errors, errors
    finally:
        avp.shutdown()
        try:
            os.unlink(socket)
        except FileNotFoundError:
            pass
