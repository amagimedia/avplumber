import importlib
import os
from types import SimpleNamespace
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@pytest.fixture(scope="session")
def nvenc():
    """Skips unless FFmpeg encodes H.264 and HEVC on NVENC here: test media is never encoded in
    software. A probe encode, because an FFmpeg build lists NVENC encoders without a GPU too."""
    if not all(shutil.which(tool) for tool in ("nvidia-smi", "ffmpeg", "ffprobe")):
        pytest.skip("requires an NVIDIA host with FFmpeg and ffprobe")
    for codec in ("h264_nvenc", "hevc_nvenc"):
        probe = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=256x144:rate=4:duration=0.25",
                                "-pix_fmt", "yuv420p", "-c:v", codec, "-f", "null", "-"], capture_output=True)
        if probe.returncode:
            pytest.skip(f"requires an NVIDIA GPU with {codec}")


@pytest.fixture(autouse=True)
def unprobed_media(monkeypatch):
    """A show build probes each video source's stream with ffprobe for the decode load; test shows
    name media that does not exist, so their builds report none. A test of the load passes a probe."""
    from pyplumber.mixer import config

    def unprobed(path):
        raise config.ConfigError(f"'{path}' is not probed in tests")
    monkeypatch.setattr(config, "probe_video_stream", unprobed)


@pytest.fixture(autouse=True)
def no_host_gpu(monkeypatch):
    """Setup and the seed size a GeForce show to the GPU gpu_spec.probe finds; the host's own (and
    its free VRAM, which a running stack takes) would make expected sizes depend on the machine. A
    test of a GPU sets MIXER_GPU or passes probe its own nvidia-smi."""
    from demos.mixer import gpu_spec

    def no_nvidia_smi(*args, **kwargs):
        raise FileNotFoundError("nvidia-smi is not run in tests")
    probe = gpu_spec.probe
    monkeypatch.delenv("MIXER_GPU", raising=False)
    monkeypatch.setattr(gpu_spec, "probe", lambda run=None: probe(run or no_nvidia_smi))


@pytest.fixture
def native_boundary(monkeypatch):
    before = set(sys.modules)
    monkeypatch.setitem(sys.modules, "_avplumber", SimpleNamespace(AVPlumber=object))
    nodes = importlib.import_module("pyplumber.node")
    builder = importlib.import_module("pyplumber.mixer").MixerGraphBuilder
    yield nodes, builder
    for name in set(sys.modules) - before:
        if name == "pyplumber.mixer" or name.startswith(("pyplumber.mixer.", "pyplumber")):
            sys.modules.pop(name, None)



@pytest.fixture
def http_server():
    from contextlib import ExitStack
    import threading
    from pyplumber.mixer.gui import serve
    with ExitStack() as cleanup:
        def start(bridge, **kwargs):
            server = serve(bridge, "127.0.0.1", 0, **kwargs)
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
            thread.start()
            cleanup.callback(thread.join, 3)
            cleanup.callback(server.server_close)
            cleanup.callback(server.shutdown)
            return server
        yield start


@pytest.fixture
def cpp_test(tmp_path):
    """Builds tests/mixer/<name>.cpp (with libavutil from pkg-config when asked: PKG_CONFIG_PATH may
    name a private FFmpeg) and runs it, feeding stdin; returns its stdout. Skips without a compiler
    or those development files."""
    root = Path(__file__).resolve().parents[2]

    def run(name, *, avutil=False, stdin=None):
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            pytest.skip("needs a C++ compiler")
        flags, env = [], None
        if avutil:
            if subprocess.run(["pkg-config", "--exists", "libavutil"]).returncode:
                pytest.skip("needs libavutil development files")
            flags = subprocess.run(["pkg-config", "--cflags", "--libs", "libavutil"], capture_output=True, text=True,
                                   check=True).stdout.split()
            libdir = subprocess.run(["pkg-config", "--variable=libdir", "libavutil"], capture_output=True, text=True,
                                    check=True).stdout.strip()
            env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(filter(None, [libdir, os.environ.get("LD_LIBRARY_PATH")]))}
        binary = tmp_path / name
        # FFmpeg's and avcpp's headers are not -Werror clean; the header-only primitives are.
        flags += [] if avutil else ["-Werror"]
        subprocess.run([compiler, "-std=c++17", "-D__STDC_CONSTANT_MACROS", "-O0", "-g", "-Wall", "-Wextra",
                        "-I", str(root / "src"), "-I", str(root / "deps/avcpp/src"), "-I", str(root / "deps/include"),
                        str(root / f"tests/mixer/{name}.cpp"), "-o", str(binary), *flags], check=True)
        return subprocess.run([str(binary)], input=stdin, capture_output=True, text=True, check=True, env=env,
                              timeout=30).stdout
    return run
