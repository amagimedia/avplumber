"""ClipCache's budget and its status without a GPU (tests/cpp/test_clip_cache_budget.cpp)."""
import subprocess

AVCPP = ("frame", "rational", "timestamp", "pixelformat", "averror", "avutils", "sampleformat", "channellayout", "avtime",
         "dictionary", "packet")


def test_clip_cache_budget(cpp_binary):
    binary = cpp_binary("test_clip_cache_budget",
                        libs=("libavutil", "libavcodec", "libavformat", "libavdevice", "libavfilter", "libswscale"),
                        sources=("src/util.cpp", *(f"deps/avcpp/src/{name}.cpp" for name in AVCPP)), pthread=True)
    subprocess.run([str(binary)], check=True, timeout=20)
