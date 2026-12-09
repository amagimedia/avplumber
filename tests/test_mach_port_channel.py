"""macOS: an IOSurface send right over a bootstrap-registered Mach port."""
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.skipif(sys.platform != "darwin", reason="Mach ports and IOSurface are macOS-only")
def test_mach_port_channel(tmp_path):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if not compiler:
        pytest.skip("no C++ compiler available")
    binary = tmp_path / "test_mach_port_channel"
    subprocess.run([
        compiler, "-std=c++17", "-D__STDC_CONSTANT_MACROS", "-O0", "-g", "-Wall", "-Wextra",
        "-I", str(ROOT / "src"), "-I", str(ROOT / "deps/include"),
        str(ROOT / "tests/cpp/test_mach_port_channel.cpp"), "-o", str(binary),
        "-framework", "IOSurface", "-framework", "CoreFoundation",
    ], check=True)
    subprocess.run([str(binary)], check=True, timeout=20)
