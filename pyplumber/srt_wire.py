"""Forward paced MPEG-TS datagrams through SRT without remuxing them."""
import socket
import subprocess
import threading
from contextlib import contextmanager


def srt_copy_command(source, destination):
    return ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                   "-f", "data", "-raw_packet_size", "1316", "-probesize", "32",
                   "-analyzeduration", "1", "-i", source, "-map", "0:0", "-c", "copy",
                   "-flush_packets", "1", "-f", "data", destination]


@contextmanager
def srt_sender(destination):
    # Keep the socket bound across SRT reconnects. Passing the descriptor as
    # stdin avoids a port-allocation race. FFmpeg's data codec copies TS bytes
    # and uses the original FFmpeg SRT URL (including encryption and units).
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
        sock.bind(("127.0.0.1", 0))
        command = srt_copy_command("pipe:0", destination)
        def start():
            # FFmpeg can echo a read passphrase or stream ID in error messages.
            return subprocess.Popen(command, stdin=sock, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stopped = threading.Event()
        process = start()

        def supervise():
            nonlocal process
            try:
                while not stopped.wait(.25):
                    if process.poll() is not None and not stopped.wait(.75):
                        while not stopped.is_set():
                            try:
                                sock.recv(65535, socket.MSG_DONTWAIT)
                            except BlockingIOError:
                                break
                        if not stopped.is_set():
                            process = start()
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()

        thread = threading.Thread(target=supervise, name="srt-wire", daemon=True)
        thread.start()
        try:
            yield f"udp://127.0.0.1:{sock.getsockname()[1]}?pkt_size=1316"
        finally:
            stopped.set()
            thread.join()
