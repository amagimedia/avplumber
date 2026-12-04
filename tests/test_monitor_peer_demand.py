import subprocess


def test_monitor_peer_demand(cpp_binary):
    binary = cpp_binary("test_monitor_peer_demand", pthread=True)
    subprocess.run([str(binary)], check=True, timeout=5)
