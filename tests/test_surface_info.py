"""The portable SurfaceInfo header: round-trip and legacy TexInfo detection."""
import subprocess


def test_surface_info(cpp_binary):
    binary = cpp_binary("test_surface_info")
    subprocess.run([str(binary)], check=True, timeout=20)
