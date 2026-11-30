"""A device's page-locked memory: the ledger's bookkeeping (no GPU), and PinnedFrameMemory on a GPU
(a decoder's blocks made ahead and kept across a reopen, a budget, host_to_cuda's staged uploader)."""
import subprocess

import pytest

AVCPP = ("frame", "rational", "timestamp", "pixelformat", "averror", "avutils", "sampleformat", "channellayout", "avtime",
         "dictionary", "packet")


def test_pinned_block_ledger(cpp_binary):
    subprocess.run([str(cpp_binary("test_pinned_block_ledger"))], check=True, timeout=10)


def test_pinned_frame_memory(cpp_binary):
    binary = cpp_binary("test_pinned_frame_memory",
                        libs=("libavutil", "libavcodec", "libavformat", "libavdevice", "libavfilter", "libswscale"),
                        sources=("src/util.cpp", "src/cuda.cpp", "deps/cuda_loader/cuda_drvapi_dynlink.c",
                                 *(f"deps/avcpp/src/{name}.cpp" for name in AVCPP)),
                        pthread=True)
    result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
    if result.returncode == 77:
        pytest.skip(result.stdout.strip())
    assert result.returncode == 0, result.stdout + result.stderr
