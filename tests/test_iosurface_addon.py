"""macOS: the Node/Electron addon publishes BGRA frames into iosurface_source and drains the ACKs."""
import os
import pathlib
import shutil
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
ADDON = ROOT / "demos" / "iosurface-browser"


@pytest.mark.skipif(sys.platform != "darwin", reason="Mach ports and IOSurface are macOS-only")
def test_iosurface_addon_publishes():
    if not shutil.which("node"):
        pytest.skip("node is not available")
    build = subprocess.run([str(ADDON / "build.sh")], capture_output=True, text=True)
    if build.returncode != 0:
        pytest.skip(f"could not build the addon: {build.stderr[-400:]}")
    try:
        from pyplumber import AVPlumber
        from pyplumber import node as n
    except ImportError:
        pytest.skip("the native module is not built")

    socket = f"/tmp/avp-ioaddon-{os.getpid()}.sock"
    errors = []
    avp = AVPlumber()
    avp.on_exception = lambda *error: errors.append(error)
    group = {"group": "surface"}
    avp.addNode(n.IOSurfaceSource({**group, "name": "src", "socket": socket, "dst": "out"}))
    avp.addNode(n.NullSink({**group, "name": "sink", "src": "out"}))
    avp.group("surface").startNodes()
    try:
        result = subprocess.run(["node", str(ADDON / "publisher.js"), socket, "1", "64", "48"],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        assert "PUSHED" in result.stdout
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
