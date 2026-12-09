"""The mixer's monotonic clock reads CLOCK_MONOTONIC on every platform, without media/GPU dependencies."""
import subprocess


def test_monotonic_clock(cpp_binary):
    subprocess.run([str(cpp_binary("test_monotonic_clock"))], check=True, timeout=10)
