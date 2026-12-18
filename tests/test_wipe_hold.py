"""A held wipe: the clip player's frame and the take's progress tick by tick (tests/cpp/test_wipe_hold.cpp)."""
import subprocess


def test_wipe_hold(cpp_binary):
    binary = cpp_binary("test_wipe_hold", libs=("libavutil",), sources=("deps/avcpp/src/rational.cpp",))
    subprocess.run([str(binary)], check=True, timeout=20)
