"""CUDA smoke: a dead or restarting source in a scene must not delay or fail a cut to it.

The source is the NDI graphic of the Jio cricket show (2026-12-11), rebuilt on TCP: raw BGRA
through the chain its group had (input with a 2 s read timeout and auto_restart group, demux,
dec_video, realtime, host_to_cuda, then the mixer's EOF-ignoring format declaration and fan-out,
all restarted with the group). Its sender does one of:

  restarting  one frame per connection, then silence: the read times out and the group restarts
              every ~2 s, for ever. Cuts waited 0 to 2 s for the next connection's frame.
  dies        the same for the first three connections, then nothing at all: the input is never
              created again. Cuts failed after 2 s ("transition stopped producing usable frames").
  never       nothing from the start: the input is never created.
  healthy     a stream like the cameras': the control. No input may be given up on.

Two cameras (raw BGRA senders at the canvas rate) each have a scene; the source is a layer of both,
drawn (--layer visible) or faded off (--layer off, as the show had it). The test cuts between the
scenes, spread over the source's 2 s cycle, and prints how long each cut took from the command to
Program showing the scene, or that it failed. Unless --report-only, every cut must flip within
MAX_WARM_MS with --prewarm and within the scene slot's silent-input wait plus that without, and
neither slot may miss a deadline or stop drawing, also not when the camera on air restarts beside
the silent source (--camera-restarts). A fast cut to a picture with its camera missing would pass
all of that, so every drawn tick of the new scene is read back (the slot's sync_trace): it must
show the scene's camera, and with a healthy source the source as well.

Run on an NVIDIA host in an isolated instance:
    python3 tests/cuda/smoke_silent_source_cut.py --port 7911 --mode restarting --prewarm
"""
import argparse
import json
import os
import socket
import threading
import time

os.environ["AVP_SYNC_TRACE"] = "1"   # the slots record which input frames each tick showed

from _harness import wait_for
from pyplumber import AVPlumber
from pyplumber import node as api
from pyplumber.mixer import MixerGraphBuilder

FPS = 25
MAX_WARM_MS = 200      # the playout latency (80 ms) and a few ticks
SILENT_INPUT_MS = 250  # a scene slot's default wait for a silent input (mixer_compositor)
TAKE_GIVES_UP_S = 2    # kTakeReadyTimeoutMs


class Sender:
    """A raw BGRA sender on a TCP port. `frames`: how many frames a connection gets, None for a
    stream at FPS; `connections`: how many connections get any, None for all; `away`: seconds a
    connection after the first waits for its first frame, as a feed that takes its time to come back."""

    def __init__(self, width, height, colour, frames=None, connections=None, away=0):
        self.frame = bytes(colour) * (width * height)
        self.frames, self.limit, self.away = frames, connections, away
        self.connected = []   # monotonic time of each connection
        self.socket = socket.socket()
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(("127.0.0.1", 0))
        self.socket.listen(4)
        self.port = self.socket.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            connection, _ = self.socket.accept()
            self.connected.append(time.monotonic())
            threading.Thread(target=self._serve, args=(connection, len(self.connected)), daemon=True).start()

    def _serve(self, connection, number):
        try:
            silent = self.limit is not None and number > self.limit
            if number > 1:
                time.sleep(self.away)
            sent, started = 0, time.monotonic()
            while not silent and (self.frames is None or sent < self.frames):
                connection.sendall(self.frame)
                sent += 1
                time.sleep(max(0, started + sent / FPS - time.monotonic()))
            connection.settimeout(120)
            while connection.recv(65536):   # silence until the reader gives up
                pass
        except OSError:
            pass
        finally:
            connection.close()


def source_chain(avp, tag, sender, width, height, hwaccel):
    """The NDI graphic's chain of the show, reading *sender*; returns its last edge."""
    group, restart = f"input_{tag}", {"auto_restart": "group"}
    for node, params in (
        (api.Input, {"name": f"input_{tag}", "dst": f"{tag}_packets", "format": "rawvideo",
                     "url": f"tcp://127.0.0.1:{sender.port}", "initial_timeout": 3, "timeout": 2,
                     "options": {"video_size": f"{width}x{height}", "pixel_format": "bgra", "framerate": str(FPS)}}),
        (api.Demux, {"name": f"demux_{tag}", "src": f"{tag}_packets", "routing": {"?v:0": f"{tag}_video"},
                     "wait_for_keyframe": False}),
        (api.DecVideo, {"name": f"decode_{tag}", "src": f"{tag}_video", "dst": f"{tag}_decoded", "hwaccel": hwaccel,
                        "hwaccel_only_for_codecs": [], "options": {"threads": 1}, "pixel_format": "?cuda"}),
        (api.Realtime, {"name": f"realtime_{tag}", "src": f"{tag}_decoded", "dst": f"{tag}_paced", "set_pts": True,
                        "time_base": "1/120000", "negative_time_tolerance": 0.25, "discontinuity_threshold": 1.0}),
    ):
        avp.addNode(node({"group": group, **restart, **params}))
    avp.addNode(api.NodeBase({
        "type": "host_to_cuda", "name": f"alpha_upload_{tag}", "group": group, **restart,
        "src": f"{tag}_paced", "dst": f"{tag}_bgra", "alpha_mode": "auto", "hwaccel": hwaccel,
        "frame_color": {"color_primaries": "bt709", "color_range": "tv", "color_trc": "bt709", "colorspace": "bt709"},
        "source": tag, "storage": "bgra"}))
    return f"{tag}_bgra"


def run(args):
    width, height = args.size
    # A restarted camera is away for a second: longer than the playout holds its queued frames.
    cameras = [Sender(width, height, colour, away=1) for colour in ((40, 40, 200, 255), (200, 40, 40, 255))]
    graphic = Sender(width, height, (40, 160, 40, 128), frames=1,
                     connections={"restarting": None, "dies": 3, "never": 0}[args.mode]) \
        if args.mode != "healthy" else Sender(width, height, (40, 160, 40, 128))
    avp = AVPlumber()
    errors = []
    avp.on_exception = lambda *error: errors.append(tuple(map(str, error)))
    avp.enableControlServer(args.port)
    avp.executeCommandsFromString('hwaccel.init {"name":"silent_gpu","type":"cuda"}')
    avp.edges.planCapacity("*", 3)
    mixer = MixerGraphBuilder(avp, name="sil", canvas=(width, height), fps=(FPS, 1), hwaccel="silent_gpu",
                              defer_output=True, enable_wipe=False, latency_ms=80)
    rgb = {"color": "sdr", "pixel_format": "bgra", "packed_rgb": True, "premultiplied_alpha": True}
    for i, sender in enumerate(cameras):
        mixer.add_source(f"camera{i}", source_chain(avp, f"camera{i}", sender, width, height, "silent_gpu"),
                         f"input_camera{i}", **rgb)
    # As the show registers an NDI source: its group's EOF never reaches the fan-out.
    mixer.add_source("graphic", source_chain(avp, "graphic", graphic, width, height, "silent_gpu"),
                     "input_graphic", reconnects=(width, height), **rgb)
    full = {"dst_x": 0, "dst_y": 0, "dst_w": width, "dst_h": height}
    for i in range(2):
        mixer.add_scene(f"scene{i}", {
            f"camera{i}": full,
            "graphic": {**full, "dst_w": width // 2, "dst_h": height // 2, "z": 1,
                        **({"off": True, "fade_key": f"scene{i}/graphic"} if args.layer == "off" else {})}})
    mixer.set_initial_scene("scene0")
    output = mixer.build()
    avp.addNode(api.NullSink({"name": "program_sink", "group": "output", "src": output}))

    control = channel = None

    def command(line):
        channel.write(line.encode() + b"\n")
        status = channel.readline()
        assert status.startswith((b"200 ", b"201 ")), status
        if status.startswith(b"200 "):
            return None
        body = []
        while True:
            part = channel.readline()
            if part in (b"\n", b"\r\n"):
                return json.loads(b"".join(body))
            assert part, "control closed"
            body.append(part)

    def playout(slot):
        return command(f"node.object.get sil_comp_{slot} status")["playout"]

    result = {"mode": args.mode, "layer": args.layer, "prewarm": args.prewarm, "cuts": []}
    try:
        def start_sources():
            for i in range(2):
                avp.group(f"input_camera{i}").startNodes()
            # A source that is not there does not start; the show goes on without it (MixerApplication).
            def start_graphic():
                try:
                    avp.group("input_graphic").startNodes()
                except Exception as error:   # noqa: BLE001 - the group retries on its own
                    print(f"graphic group did not start: {error}", flush=True)
            threading.Thread(target=start_graphic, daemon=True).start()
            wait_for(lambda: all(avp.getEdge(f"camera{i}_bgra").enqueued_total for i in range(2)), "camera startup", 20)
        if not args.sources_after_mixer:
            start_sources()
        mixer.start_groups()
        if args.sources_after_mixer:
            # As a show that starts its inputs last: the slots run a second with nothing to read.
            time.sleep(1)
            start_sources()
        if args.release_at_start:
            # What MixerApplication does for a source absent when the show starts.
            wait_for(lambda: all(avp.node(f"sil_comp_{slot}").isWorking for slot in "ab"), "compositors", 15)
            avp.executeCommandsFromString("\n".join(
                f"node.object.set sil_comp_{slot} release_input 2" for slot in "ab"))
        try:
            wait_for(lambda: all(avp.node(name).isWorking for name in (
                "sil_comp_a", "sil_comp_b", "sil_otm_scene_a", "sil_otm_scene_b", "sil_out_sel_transition")),
                "mixer startup", 15)
            mixer.begin_transition_preheat()
            wait_for(lambda: avp.getEdge("sil_trans_out").enqueued_total > 0, "preheat", 15)
            mixer.finish_transition_preheat()
            avp.group("output").startNodes()
            mixer.start_output()
            wait_for(lambda: avp.getEdge(output).enqueued_total > 2 * FPS, "program frames", 15)
        except AssertionError as error:
            result["start"] = f"failed: {error}"
            print("SILENT_SOURCE_RESULT " + json.dumps(result), flush=True)
            assert args.report_only, f"the show did not start with the source silent: {error}"
            return
        result["start"] = "ok"
        avp.setReady()   # the control server answers from here on
        control = socket.create_connection(("127.0.0.1", args.port), timeout=5)
        channel = control.makefile("rwb", buffering=0)
        assert channel.readline().startswith(b"100 ")
        if args.prewarm:
            command("mixer.prewarm " + json.dumps({"mixer": "sil", "scenes": mixer.scenes()}))
        time.sleep(1)
        if args.mode == "dies":
            wait_for(lambda: len(graphic.connected) > 3, "the sender's last frame", 30)
            time.sleep(1)   # its last picture is stale in the idle slot
        for slot in "ab":
            command(f"node.object.set sil_comp_{slot} reset_counters true")
        program = avp.getEdge(output)
        frames_before, started = program.enqueued_total, time.monotonic()
        target = 0
        for n in range(args.cuts):
            if args.mode == "restarting":
                # Spread over the cycle: just after the connection's one frame, and long after it.
                seen = len(graphic.connected)
                wait_for(lambda: len(graphic.connected) > seen, "the next connection", 10)
                time.sleep(max(0, (0.1, 0.6, 1.1, 1.6)[n % 4] - (time.monotonic() - graphic.connected[-1])))
            else:
                time.sleep(0.7 + (n % 5) * 0.013)
            target = 1 - target
            since_frame = time.monotonic() - graphic.connected[-1] if graphic.connected else None
            before, before_ns = time.monotonic(), time.monotonic_ns()
            command("mixer.cut " + json.dumps({"mixer": "sil", "scene": f"scene{target}"}))
            took = None
            while time.monotonic() < before + TAKE_GIVES_UP_S + 1:
                if command("mixer.status sil")["pgm_scene"] == f"scene{target}":
                    took = round((time.monotonic() - before) * 1000, 1)
                    break
                time.sleep(.002)
            cut = {"scene": f"scene{target}", "ms": took,
                   "ms_since_connection": None if since_frame is None else round(since_frame * 1000)}
            if took is not None:
                # What the new scene's ticks showed: per input its frame's timestamp, or -1 for none.
                slot = command("mixer.status sil")["pgm_slot"].lower()
                time.sleep(.25)
                # A slot that was drawing (the first cut finds the preheat's scene in it) draws its
                # old layout until the new one's inputs are in: those ticks show the other camera.
                ticks = [row[2] for row in command(f"node.object.get sil_comp_{slot} sync_trace")["ticks"]
                         if row[1] >= before_ns and row[2][1 - target] < 0]
                cut.update(ticks=len(ticks), without_camera=sum(shown[target] < 0 for shown in ticks),
                           with_source=sum(shown[2] >= 0 for shown in ticks))
                if cut["without_camera"]:
                    print(f"  first ticks of scene{target} on slot {slot}: {ticks[:4]}", flush=True)
            result["cuts"].append(cut)
            print(f"cut {n} to scene{target}: {'FAILED' if took is None else f'{took} ms'}"
                  + ("" if since_frame is None else f" ({since_frame * 1000:.0f} ms after the sender's last connection)")
                  + ("" if took is None else f"; {cut['ticks']} ticks drawn, {cut['without_camera']} without the camera, "
                                             f"{cut['with_source']} with the source"),
                  flush=True)
            if took is None:
                target = 1 - target   # Program stayed where it was
        time.sleep(1)
        program_fps = round((program.enqueued_total - frames_before) / (time.monotonic() - started), 2)
        if args.camera_restarts:
            # The camera on air restarts beside the silent source and stays away for a second: its
            # EOF reaches the slot (no format declaration drops it) and its queued frames run out.
            # A slot that took that for the end of its last input would send EOF and never draw again.
            frames, since = program.enqueued_total, time.monotonic()
            for _ in range(args.camera_restarts):
                avp.group(f"input_camera{target}").restartNodes()
                time.sleep(2)
            result["program_fps_over_camera_restarts"] = round(
                (program.enqueued_total - frames) / (time.monotonic() - since), 2)
            print(f"{args.camera_restarts} restart(s) of camera{target} on air: Program at "
                  f"{result['program_fps_over_camera_restarts']} fps", flush=True)
        times = [cut["ms"] for cut in result["cuts"] if cut["ms"] is not None]
        drawn = [cut for cut in result["cuts"] if cut["ms"] is not None]
        result.update(failed=len(result["cuts"]) - len(times), max_ms=max(times, default=None),
                      ticks=sum(cut["ticks"] for cut in drawn),
                      ticks_without_camera=sum(cut["without_camera"] for cut in drawn),
                      ticks_with_source=sum(cut["with_source"] for cut in drawn),
                      median_ms=sorted(times)[len(times) // 2] if times else None,
                      connections=len(graphic.connected),
                      program_fps=program_fps,
                      missed_deadlines={slot: playout(slot)["missed_deadlines"] for slot in "ab"},
                      errors=[" ".join(error)[:200] for error in errors])
        print("SILENT_SOURCE_RESULT " + json.dumps(result), flush=True)
        if args.report_only:
            return
        limit = MAX_WARM_MS + (0 if args.prewarm else SILENT_INPUT_MS)
        assert not result["failed"], f"{result['failed']} cut(s) failed"
        assert result["max_ms"] <= limit, f"a cut took {result['max_ms']} ms, over {limit} ms"
        assert abs(result["program_fps"] - FPS) < 1, f"Program ran at {result['program_fps']} fps"
        assert all(cut["ticks"] for cut in drawn), "a cut's scene drew no tick that could be read back"
        assert not result["ticks_without_camera"], f"{result['ticks_without_camera']} tick(s) drawn without the camera"
        if args.mode == "healthy":
            assert result["ticks_with_source"] == result["ticks"], "a healthy source was missing from a tick"
        assert not any(result["missed_deadlines"].values()), result["missed_deadlines"]
        assert abs(result.get("program_fps_over_camera_restarts", FPS) - FPS) < 1, "Program stopped with its camera"
        print("PASS", flush=True)
    finally:
        if channel:
            channel.close()
        if control:
            control.close()
        worker = threading.Thread(target=avp.shutdown, daemon=True)
        worker.start()
        worker.join(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True, help="unused control port for this isolated instance")
    parser.add_argument("--mode", choices=("restarting", "dies", "never", "healthy"), default="restarting")
    parser.add_argument("--sources-after-mixer", action="store_true",
                        help="start the source groups a second after the mixer's, as a show that starts inputs last")
    parser.add_argument("--layer", choices=("off", "visible"), default="off", help="the source's layer in both scenes")
    parser.add_argument("--prewarm", action="store_true", help="keep every scene's sources warm in both slots")
    parser.add_argument("--cuts", type=int, default=12)
    parser.add_argument("--size", type=lambda s: tuple(map(int, s.split("x"))), default=(320, 180))
    parser.add_argument("--release-at-start", action="store_true",
                        help="release the source from both slots when the show starts, as MixerApplication does "
                             "for an absent one")
    parser.add_argument("--camera-restarts", type=int, default=0,
                        help="after the cuts, restart the group of the camera on air this many times")
    parser.add_argument("--report-only", action="store_true", help="print the cut times without judging them")
    run(parser.parse_args())
    os._exit(0)   # a group in its restart loop can hold shutdown
