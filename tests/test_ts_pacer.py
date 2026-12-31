"""The paced MPEG-TS queue holds the mux rate with nulls, sheds standing delay, and keeps PCRs exact."""
import subprocess


def test_ts_pacer(cpp_binary):
    subprocess.run([str(cpp_binary("test_ts_pacer"))], check=True, timeout=60)
