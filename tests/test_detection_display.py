import subprocess


def test_detection_display(cpp_binary):
    binary = cpp_binary("test_detection_display")
    subprocess.run([str(binary)], check=True, timeout=10)
