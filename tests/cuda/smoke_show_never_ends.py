"""CUDA smoke: Program goes on when a camera's input restarts, and shows the camera again.

A camera of the Jio cricket show is an SRT feed whose input group restarts when the feed stalls
(a 2 s read timeout, auto_restart group). The group's last stage then sends an end-of-stream
marker which, unlike an NDI or MXL source's, reaches the mixer's scene slots. A slot whose every
input drawn had ended passed the marker on and drew nothing more: the nodes after it stopped, and
Program stood still for good, also after the camera was back (2026-12-09).

Two cameras (raw BGRA senders on TCP, through the chain of smoke_silent_source_cut.py) each have
a scene. --graphic puts a third source into both scenes: `released`, absent and released from the
show at its start as the show's NDI graphics are; `restarting`, one frame per connection and a
restart every 2 s, never released; `healthy`. A camera goes away for --away seconds by
--trigger: `disconnect`, its sender closes the connection, so the input ends and the group
restarts at once; `stall`, the sender goes silent and the input times out after 2 s, as the show's
feeds do; `restart`, a group.restart command. Its input finds the sender again while it is away,
gets nothing, and gives up and restarts every 3 s until frames come.

  --scenario onair  the camera on air goes away --outages times.
  --scenario cut | fade | wipe   camera 1 goes away --offsets ms after (negative: before) a take to
                    its scene, and again around the take away from it.
  --scenario aux    an AUX bus beside the mixer: a staged layout with a released source in it,
                    which must apply at once and fill the source's cell when it turns up; then
                    both cameras of its layout away at once, which ended the bus for good.
  --healthy         no camera goes away: the control of each scenario.

Program is measured where an output is: an H.264 encoder after the mixer, read by this test.
Every Program tick must be there once (the encoded pts are the mixer's ticks) at the show's rate;
what each tick showed is read back from the slots (sync_trace): the camera's last picture while
it is away, its new frames from the first one its sender gave. The show then stops as
MixerApplication.stop does, and the time that took is part of the result.

Run on an NVIDIA host in an isolated instance:
    python3 tests/cuda/smoke_show_never_ends.py --port 7912 --scenario onair --outages 2 --away 5
"""
import argparse
import collections
import json
import os
import select
import socket
import sys
import threading
import time

os.environ["AVP_SYNC_TRACE"] = "1"   # the slots record which input frames each tick showed

from _harness import wait_for
from pyplumber import AVPlumber
from pyplumber import node as api
from pyplumber.mixer import MixerGraphBuilder
from smoke_silent_source_cut import FPS, MAX_WARM_MS, SILENT_INPUT_MS, Sender, source_chain

RETURN_MS = 1000       # from the sender's first frame after an outage to a Program tick showing it
SHUTDOWN_S = 30


class Feed:
    """A raw BGRA sender on a TCP port, streaming at FPS to every connection, that can go away:
    for a while it sends nothing, to the connections it has and to those made meanwhile."""

    def __init__(self, width, height, colour, absent=False):
        self.frame = bytes(colour) * (width * height)
        self.away_until = float("inf") if absent else 0.0
        self.resumed = []        # when the first frame after each outage was sent
        self._owes = False       # an outage ended and no frame has been sent since
        self.connections = set()
        self.lock = threading.Lock()
        self.socket = socket.socket()
        self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.socket.bind(("127.0.0.1", 0))
        self.socket.listen(4)
        self.port = self.socket.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()

    def away(self, seconds, disconnect=False):
        with self.lock:
            self.away_until = time.monotonic() + seconds
            self._owes = True
            closing = list(self.connections) if disconnect else []
        for connection in closing:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def come_back(self):
        with self.lock:
            self.away_until, self._owes = 0.0, True

    def _accept(self):
        while True:
            connection, _ = self.socket.accept()
            with self.lock:
                self.connections.add(connection)
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection):
        try:
            due = time.monotonic()
            while True:
                if time.monotonic() < self.away_until:
                    # Silent; a reader that gave up meanwhile must not get the frame that ends the outage.
                    if select.select([connection], [], [], 0.005)[0] and not connection.recv(65536):
                        return
                    due = time.monotonic()
                    continue
                connection.sendall(self.frame)
                with self.lock:
                    if self._owes:
                        self._owes = False
                        self.resumed.append(time.monotonic())
                due += 1 / FPS
                time.sleep(max(0, due - time.monotonic()))
        except OSError:
            pass
        finally:
            with self.lock:
                self.connections.discard(connection)
            connection.close()


class Show:
    def __init__(self, args):
        self.args = args
        width, height = self.size = args.size
        self.cameras = [Feed(width, height, colour) for colour in ((40, 40, 200, 255), (200, 40, 40, 255))]
        green = (40, 160, 40, 128)
        self.graphic = {"none": lambda: None,
                        "released": lambda: Feed(width, height, green, absent=True),
                        "restarting": lambda: Sender(width, height, green, frames=1),
                        "healthy": lambda: Feed(width, height, green)}[args.graphic]()
        self.aux = args.scenario == "aux"
        self.avp = avp = AVPlumber()
        self.errors = []
        avp.on_exception = lambda *error: self.errors.append(" ".join(map(str, error))[:300])
        avp.enableControlServer(args.port)
        avp.executeCommandsFromString('hwaccel.init {"name":"silent_gpu","type":"cuda"}')
        avp.edges.planCapacity("*", 3)
        wipe = {"enable_wipe": True, "cache_wipes_mb": 512} if args.scenario == "wipe" else {"enable_wipe": False}
        self.mixer = mixer = MixerGraphBuilder(avp, name="sil", canvas=(width, height), fps=(FPS, 1),
                                               hwaccel="silent_gpu", defer_output=True, latency_ms=80, **wipe)
        rgb = {"color": "sdr", "pixel_format": "bgra", "packed_rgb": True, "premultiplied_alpha": True}
        self.sources = ["camera0", "camera1"] + (["graphic"] if self.graphic else [])
        for i, feed in enumerate(self.cameras):
            mixer.add_source(f"camera{i}", source_chain(avp, f"camera{i}", feed, width, height, "silent_gpu"),
                             f"input_camera{i}", **rgb)
        if self.graphic:
            # As the show registers an NDI source: its group's EOF never reaches the fan-out.
            mixer.add_source("graphic", source_chain(avp, "graphic", self.graphic, width, height, "silent_gpu"),
                             "input_graphic", reconnects=(width, height), **rgb)
        full = {"dst_x": 0, "dst_y": 0, "dst_w": width, "dst_h": height}
        layer = {**full, "z": 1, "blend": True, **({"off": True, "fade_key": "graphic"} if args.layer == "off" else {})}
        for i in range(2):
            mixer.add_scene(f"scene{i}", {f"camera{i}": full, **({"graphic": layer} if self.graphic else {})})
        mixer.set_initial_scene("scene0")
        self.aux_edges = [f"aux_source_{i}" for i in range(len(self.sources))]
        if self.aux:
            for name, edge in zip(self.sources, self.aux_edges):
                mixer.add_aux_destination(name, edge)
        self.output = mixer.build()
        if self.aux:
            # An AUX bus as pyplumber.mixer.aux builds it, with a sink for its encoder.
            for edge in self.aux_edges:
                avp.edges.planCapacity(edge, 3)
            avp.addNode(mixer.canvas_compositor({
                "name": "aux_comp", "src": self.aux_edges, "dst": "aux_out", "fps": str(FPS), "latency_ms": 80,
                "warmup_timeout_ms": 250, "output_hwaccel": "aux_gpu", "aux_mode": True,
                "subscriptions": self.aux_edges, "mixer": "sil", "max_layers": 8, "group": "aux",
                "auto_restart": "off", "on_error": "off", **self.aux_layout([0])}, api=api), early_create=True)
            avp.addNode(api.NullSink({"name": "aux_sink", "group": "aux", "src": "aux_out"}))
        # Program as an output sees it: an encoder, whose packets carry the mixer's ticks.
        avp.addNode(api.AssumeVideoFormat({
            "name": "program_format", "group": "output", "src": self.output, "dst": "program_video",
            "width": width, "height": height, "pixel_format": "cuda", "real_pixel_format": "nv12"}))
        avp.addNode(api.EncVideo({
            "name": "program_encoder", "group": "output", "src": "program_video", "dst": "program_encoded",
            "codec": "h264_nvenc", "hwaccel": "silent_gpu",
            "options": {"b": "500k", "g": FPS, "bf": 0, "preset": "p1", "tune": "ull", "rc-lookahead": 0,
                        "zerolatency": 1, "delay": 0}}))
        self.packets = []        # (monotonic time, tick) of every encoded Program frame
        self.eof_packets = 0     # end-of-stream markers the encoder passed on
        self.stopping = threading.Event()
        self.timing = threading.Event()
        self.channel = None
        self.control_lock = threading.Lock()
        self.traces = {slot: {} for slot in ("a", "b", "aux")}

    def aux_layout(self, inputs):
        width, height = self.size
        cell = width // max(1, len(inputs))
        return {"layers": [{"input": i, "dst_x": n * cell, "dst_y": 0, "dst_w": cell, "dst_h": height, "z": n}
                           for n, i in enumerate(inputs)],
                "active_inputs": sum(1 << i for i in inputs)}

    # --- control ---------------------------------------------------------------------------

    def command(self, line, channel=None):
        with self.control_lock if channel is None else threading.Lock():
            channel = channel or self.channel
            channel.write(line.encode() + b"\n")
            status = channel.readline()
            assert status.startswith((b"200 ", b"201 ")), (line, status)
            if status.startswith(b"200 "):
                return None
            body = []
            while True:
                part = channel.readline()
                if part in (b"\n", b"\r\n"):
                    return json.loads(b"".join(body))
                assert part, "control closed"
                body.append(part)

    def connect(self):
        control = socket.create_connection(("127.0.0.1", self.args.port), timeout=30)
        channel = control.makefile("rwb", buffering=0)
        assert channel.readline().startswith(b"100 ")
        return channel

    def status(self):
        return self.command("mixer.status sil")

    def playout(self, node):
        return self.command(f"node.object.get {node} status")["playout"]

    def slots(self):
        return ("a", "b", "aux") if self.aux else ("a", "b")

    def node(self, slot):
        return "aux_comp" if slot == "aux" else f"sil_comp_{slot}"

    # --- measuring -------------------------------------------------------------------------

    def read_packets(self):
        stream = self.avp.getEdge("program_encoded", "Packet")
        while not self.stopping.is_set():
            try:
                packet = stream.get(100)
            except ValueError:
                continue
            base = packet.pts.timebase
            if packet.size <= 0 or not base.num or not base.den:
                self.eof_packets += 1   # what a muxer would end its file on
                continue
            self.packets.append((time.monotonic(), round(packet.pts.timestamp * base.num / base.den * FPS)))

    def read_traces(self):
        """The slots keep their last 512 ticks: read often enough to have them all, and not while
        a take is timed, whose commands a read of 512 rows would hold up."""
        while not self.stopping.wait(1):
            if not self.timing.is_set():
                self.collect()

    def timed(self):
        """From here until untimed() nothing but the caller talks to the mixer."""
        self.timing.set()
        with self.control_lock:   # a read under way ends first
            pass

    def untimed(self):
        self.timing.clear()

    def collect(self):
        for slot in self.slots():
            try:
                rows = self.command(f"node.object.get {self.node(slot)} sync_trace")["ticks"]
            except (AssertionError, OSError, ValueError):
                continue   # the node is stopped: what a red run may find
            for tick, at_ns, shown in rows:
                self.traces[slot][tick] = (at_ns, shown)

    def alive(self, within=0.5):
        return bool(self.packets) and time.monotonic() - self.packets[-1][0] < within

    def program(self, since, until=None):
        """Program between two times, by its encoded frames: rate, ticks missing and repeated."""
        packets = [p for p in self.packets if p[0] >= since and (until is None or p[0] <= until)]
        if len(packets) < 2:
            return {"frames": len(packets), "fps": 0.0, "missing_ticks": None, "repeated_ticks": None,
                    "longest_gap_ms": round(((until or time.monotonic()) - since) * 1000)}
        steps = [b[1] - a[1] for a, b in zip(packets, packets[1:])]
        edges = [since, *(p[0] for p in packets), until or time.monotonic()]
        return {"frames": len(packets),
                "fps": round(len(packets) / ((until or time.monotonic()) - since), 2),
                "missing_ticks": sum(step - 1 for step in steps if step > 1),
                "repeated_ticks": sum(1 for step in steps if step < 1),
                "longest_gap_ms": round(max(b - a for a, b in zip(edges, edges[1:])) * 1000)}

    def shown(self, tick, source):
        """The timestamp of *source*'s frame on air at Program *tick*; -1 when the slots drew the
        tick without it (its scene shows nothing of it, or another scene is on air); None when
        no slot's tick was read."""
        seen = None
        for slot in ("a", "b"):
            row = self.traces[slot].get(tick)
            if row is None:
                continue
            if row[1][source] >= 0:
                return row[1][source]
            seen = -1
        return seen

    def pictures(self, source, since, until):
        """What the Program ticks between two times showed of *source*: how many a new frame,
        its last picture again, nothing; and the ticks no slot drew."""
        self.collect()
        counts = collections.Counter()
        last = None
        for at, tick in self.packets:
            if not since <= at <= until:
                continue
            ts = self.shown(tick, source)
            kind = "unread" if ts is None else "none" if ts < 0 else "held" if ts == last else "live"
            counts[kind] += 1
            if ts is not None and ts >= 0:
                last = ts
        return {kind: counts[kind] for kind in ("live", "held", "none", "unread")}

    def returned(self, source, feed, known, timeout=8):
        """Milliseconds from the sender's first frame after its outage to the first Program tick
        that showed a new frame of *source*; None if no such tick came."""
        deadline = time.monotonic() + timeout + max(0, feed.away_until - time.monotonic())
        while len(feed.resumed) <= known and time.monotonic() < deadline:
            time.sleep(.02)
        if len(feed.resumed) <= known:
            return None
        resumed_ns = int(feed.resumed[known] * 1e9)
        while time.monotonic() < deadline:
            time.sleep(.2)
            self.collect()
            before = max((row[1][source] for slot in ("a", "b") for row in self.traces[slot].values()
                          if row[0] < resumed_ns and row[1][source] >= 0), default=-1)
            after = [row[0] for slot in ("a", "b") for row in self.traces[slot].values()
                     if row[0] >= resumed_ns and row[1][source] > before]
            if after:
                return round((min(after) - resumed_ns) / 1e6)
        return None

    # --- the show --------------------------------------------------------------------------

    def start(self):
        avp, mixer, args = self.avp, self.mixer, self.args
        for i in range(2):
            avp.group(f"input_camera{i}").startNodes()
        if self.graphic:
            # A source that is not there does not start; the show goes on without it (MixerApplication).
            def start_graphic():
                try:
                    avp.group("input_graphic").startNodes()
                except Exception as error:   # noqa: BLE001 - the group retries on its own
                    print(f"graphic group did not start: {error}", flush=True)
            threading.Thread(target=start_graphic, daemon=True).start()
        wait_for(lambda: all(avp.getEdge(f"camera{i}_bgra").enqueued_total for i in range(2)), "camera startup", 20)
        mixer.start_groups()
        if self.aux:
            avp.group("aux").startNodes()
        compositors = [self.node(slot) for slot in self.slots()]
        wait_for(lambda: all(avp.node(name).isWorking for name in compositors), "compositors", 15)
        if args.graphic == "released":
            # What MixerApplication does for a source absent when the show starts: every compositor
            # that could wait for it lets go of it.
            avp.executeCommandsFromString("\n".join(f"node.object.set {name} release_input 2" for name in compositors))
        if args.scenario == "wipe":
            from pyplumber.mixer import clipcache
            wait_for(lambda: avp.node("sil_wipe_cache").isWorking, "wipe cache", 15)
            held = clipcache.preload(avp, "sil", args.wipe_file, timeout_sec=60)
            print(f"wipe cached: {held['frames']} frames, {held['bytes'] / 1048576:.0f} MiB", flush=True)
        wait_for(lambda: all(avp.node(name).isWorking for name in (
            "sil_comp_a", "sil_comp_b", "sil_otm_scene_a", "sil_otm_scene_b", "sil_out_sel_transition")),
            "mixer startup", 15)
        mixer.begin_transition_preheat()
        wait_for(lambda: avp.getEdge("sil_trans_out").enqueued_total > 0, "preheat", 15)
        mixer.finish_transition_preheat()
        threading.Thread(target=self.read_packets, daemon=True).start()
        avp.group("output").startNodes()
        mixer.start_output()
        wait_for(lambda: len(self.packets) > 2 * FPS, "encoded Program frames", 20)
        avp.setReady()   # the control server answers from here on
        self.channel = self.connect()
        if args.prewarm:
            self.command("mixer.prewarm " + json.dumps({"mixer": "sil", "scenes": mixer.scenes()}))
        time.sleep(1.5)
        for name in compositors:
            self.command(f"node.object.set {name} reset_counters true")
        threading.Thread(target=self.read_traces, daemon=True).start()

    def go_away(self, camera, seconds=None):
        """Camera *camera* goes away; returns what returned() needs to find it back."""
        seconds = self.args.away if seconds is None else seconds
        feed, known, at = self.cameras[camera], len(self.cameras[camera].resumed), time.monotonic()
        feed.away(seconds, disconnect=self.args.trigger == "disconnect")
        if self.args.trigger == "restart":
            # On a connection of its own: the command returns when the group has started again.
            def restart():
                try:
                    self.command(f"group.restart input_camera{camera}", self.connect())
                except (AssertionError, OSError) as error:
                    print(f"group.restart input_camera{camera}: {error}", flush=True)
            threading.Thread(target=restart, daemon=True).start()
        return {"camera": camera, "at": at, "known": known, "away_s": seconds}

    def back(self, outage, on_air_from=0.0):
        """Waits for the camera of *outage* and says what Program did meanwhile. *on_air_from*: since
        when Program has shown the camera's scene (None: it does not)."""
        feed, camera, known = self.cameras[outage["camera"]], outage["camera"], outage["known"]
        outage["returned_ms"] = self.returned(camera, feed, known) if on_air_from is not None else None
        deadline = feed.away_until + 8
        while len(feed.resumed) <= known and time.monotonic() < deadline:
            time.sleep(.02)   # its input finds the sender again within a restart or two
        until = feed.resumed[known] if len(feed.resumed) > known else time.monotonic()
        outage["sender_away_ms"] = round((until - outage["at"]) * 1000)
        outage["program_while_away"] = self.program(outage["at"], until)
        if on_air_from is not None:
            outage["pictures_on_air_while_away"] = self.pictures(camera, max(outage["at"], on_air_from), until)
        del outage["known"], outage["at"]
        return outage

    def take(self, kind, scene):
        request = {"mixer": "sil", "scene": scene}
        if kind == "fade":
            request["duration_sec"] = self.args.duration
        if kind == "wipe":
            request["wipe_file"] = self.args.wipe_file
        try:
            self.command(f"mixer.{kind} " + json.dumps(request))
        except AssertionError as error:
            return str(error)[-200:]
        return None

    def taken(self, kind, scene, started):
        """Milliseconds from the take command to Program on *scene* with the transition over."""
        limit = started + 3 + (0 if kind == "cut" else self.args.duration + 2)
        while time.monotonic() < limit:
            status = self.status()
            if status["pgm_scene"] == scene and status["transition"] == "idle":
                return round((time.monotonic() - started) * 1000, 1)
            time.sleep(.004)
        return None

    def revive(self):
        """Program stands still: what brings it back? Tried in the order an operator would."""
        tried = []
        steps = [("wait 3 s", None), ("cut to the other scene", 'mixer.cut {"mixer":"sil","scene":"scene1"}'),
                 ("cut back", 'mixer.cut {"mixer":"sil","scene":"scene0"}'),
                 ("group.restart sil_a", "group.restart sil_a"), ("group.restart sil_b", "group.restart sil_b"),
                 ("group.restart sil", "group.restart sil"), ("group.restart output", "group.restart output")]
        for name, line in steps:
            if line:
                try:
                    self.command(line)
                except AssertionError as error:
                    name += f" ({str(error)[-120:]})"
            time.sleep(3)
            tried.append(name)
            if self.alive():
                return {"tried": tried, "revived_by": name}
        return {"tried": tried, "revived_by": None}

    def stopped_nodes(self):
        """The mixer's and the output's nodes that no longer run."""
        nodes = self.command("nodes.json")
        nodes = nodes if isinstance(nodes, list) else nodes.get("nodes", [])
        # Not the wipe's loader, which runs only to fill the cache, nor a source's own nodes, which
        # stop and start with its input.
        return sorted({node["name"] for node in nodes if not node.get("working", True)
                       and node["name"].startswith(("sil_", "program_", "aux_"))
                       and "wipe" not in node["name"]
                       and not str(node.get("params", {}).get("group", "")).startswith("input_")})

    def stop(self):
        """As MixerApplication.stop: the input (and AUX) groups are asked to stop, then shutdown."""
        self.stopping.set()
        print("STOPPING", flush=True)   # what the engine logs from here on is the show ending
        started = time.monotonic()

        def stop():
            groups = [f"input_camera{i}" for i in range(2)] + (["input_graphic"] if self.graphic else []) \
                + (["aux"] if self.aux else [])
            for group in groups:
                self.avp.group(group).stopNodes()
            self.avp.shutdown()
        worker = threading.Thread(target=stop, daemon=True)
        worker.start()
        worker.join(SHUTDOWN_S)
        return None if worker.is_alive() else round(time.monotonic() - started, 2)


def onair(show, args, result):
    """The camera on air goes away and comes back, --outages times."""
    result["outages"] = []
    for n in range(0 if args.healthy else args.outages):
        outage = show.back(show.go_away(0))
        result["outages"].append(outage)
        print(f"outage {n}: {json.dumps(outage)}", flush=True)
        if not show.alive() and args.recover and "revive" not in result:
            result["revive"] = show.revive()
            print(f"revive: {json.dumps(result['revive'])}", flush=True)
        time.sleep(2)
    if args.healthy:
        time.sleep(6)
    if args.shutdown_while_away:
        show.go_away(0, 30)
        time.sleep(1)


def takes(show, args, result):
    """Camera 1 goes away around a take to its scene, and around the take away from it."""
    kind = args.scenario
    result["takes"] = []
    for offset in args.offsets:
        for direction, scene in (("to", "scene1"), ("from", "scene0")):
            time.sleep(2)   # camera 1 has been back for a while: its picture is fresh in both slots
            outage = None
            show.timed()
            started = time.monotonic()
            if not args.healthy and offset < 0:
                outage = show.go_away(1)
                time.sleep(-offset / 1000)
                started = time.monotonic()
            error = show.take(kind, scene)
            if not args.healthy and offset >= 0:
                time.sleep(max(0, started + offset / 1000 - time.monotonic()))
                outage = show.go_away(1)
            took = None if error else show.taken(kind, scene, started)
            show.untimed()
            take = {"take": f"{kind} {direction} camera1's scene", "away_ms_after_take": None if args.healthy else offset,
                    "ms": took, **({"error": error} if error else {})}
            if outage:
                # Its scene is on air after a take to it; after a take from it only until the take.
                take["outage"] = show.back(
                    outage, started + took / 1000 if direction == "to" and took is not None else None)
            if took is not None:
                camera = 1 if direction == "to" else 0
                time.sleep(.5)
                take["scene_showed"] = show.pictures(camera, started + took / 1000, time.monotonic())
            result["takes"].append(take)
            print(json.dumps(take), flush=True)
            if took is None:
                # Program stayed where it was, or stands still: put it where the next take expects it.
                if not show.alive() and args.recover and "revive" not in result:
                    result["revive"] = show.revive()
                    print(f"revive: {json.dumps(result['revive'])}", flush=True)
                show.take("cut", scene)
                show.taken("cut", scene, time.monotonic())


def aux(show, args, result):
    """An AUX bus: a staged layout with a released source in it; then every camera it draws away."""
    def bus():
        status = show.command("node.object.get aux_comp status")
        # The status counts frames every 60 ticks; the bus's output edge counts each.
        return {"frames": show.avp.getEdge("aux_out").enqueued_total, "revision": status["composition_revision"],
                "error": status["composition_error"], "pending": status["composition_pending"]}

    def frames_in(seconds):
        before = bus()["frames"]
        time.sleep(seconds)
        return bus()["frames"] - before

    def layout(revision, inputs):
        started = time.monotonic()
        show.command("node.object.set aux_comp composition "
                     + json.dumps({**show.aux_layout(inputs), "revision": revision}))
        while time.monotonic() < started + 2:
            state = bus()
            if state["revision"] == revision or state["error"]:
                break
            time.sleep(.004)
        return {"revision_drawn": state["revision"], "error": state["error"],
                "ms": round((time.monotonic() - started) * 1000, 1)}

    result["aux"] = {"frames_per_s_before": frames_in(2) / 2}
    show.command('node.object.set aux_comp composition ' + json.dumps({**show.aux_layout([0]), "revision": "r1"}))
    time.sleep(1)
    if show.graphic:
        # Camera 1 beside the graphic, which the show released at its start (or which runs: --healthy).
        staged = layout("r2", [1, 2])
        time.sleep(1)
        show.collect()
        rows = [row[1] for row in show.traces["aux"].values() if row[0] >= (time.monotonic() - .5) * 1e9]
        staged.update(camera1_drawn=sum(shown[1] >= 0 for shown in rows), graphic_drawn=sum(shown[2] >= 0 for shown in rows),
                      ticks=len(rows))
        if args.graphic == "released":
            # The graphic turns up: its cell must fill from its first frame on.
            came = time.monotonic()
            show.graphic.come_back()
            filled = None
            while time.monotonic() < came + 15 and filled is None:
                time.sleep(.2)
                show.collect()
                at = [row[0] for row in show.traces["aux"].values() if row[0] >= came * 1e9 and row[1][2] >= 0]
                if at and show.graphic.resumed:
                    filled = round(min(at) / 1e6 - show.graphic.resumed[-1] * 1000)
            staged["graphic_cell_filled_ms_after_its_first_frame"] = filled
        result["aux"]["staged_layout_with_the_graphic"] = staged
        print(f"aux staged layout: {json.dumps(staged)}", flush=True)
    both = layout("r3", [0, 1])
    time.sleep(1)
    result["aux"]["layout_of_both_cameras"] = both
    if not args.healthy:
        # Both cameras of the layout go away together, as when the gateway in front of them restarts.
        outages = [show.go_away(camera) for camera in (0, 1)]
        time.sleep(args.away / 2)
        while_away = frames_in(1)
        for outage in outages:
            show.back(outage, 0.0 if outage["camera"] == 0 else None)
        time.sleep(2)
        after = frames_in(2) / 2
        result["aux"].update(frames_per_s_while_both_away=while_away, frames_per_s_after_both_back=after,
                             program_outage=outages[0])
        if after < FPS - 1:
            # Does a new layout bring the bus back, as it clears the node's own end?
            result["aux"]["after_a_new_layout"] = {**layout("r4", [1, 0]), "frames_per_s": frames_in(2) / 2}
    else:
        result["aux"]["frames_per_s_after"] = frames_in(2) / 2
    print(f"aux: {json.dumps(result['aux'])}", flush=True)


def run(args):
    show = Show(args)
    result = {"scenario": args.scenario, "graphic": args.graphic, "layer": args.layer, "prewarm": args.prewarm,
              "trigger": None if args.healthy else args.trigger, "away_s": None if args.healthy else args.away}
    hung = False
    try:
        show.start()
        began = time.monotonic()
        {"onair": onair, "cut": takes, "fade": takes, "wipe": takes, "aux": aux}[args.scenario](show, args, result)
        time.sleep(1)
        show.collect()
        result["program"] = show.program(began)
        result["program_eof_packets"] = show.eof_packets
        result["program_alive_at_end"] = show.alive()
        result["missed_deadlines"] = {}
        result["outlived_ends"] = {}
        for slot in show.slots():
            try:
                playout = show.playout(show.node(slot))
                result["missed_deadlines"][slot] = playout["missed_deadlines"]
                result["outlived_ends"][slot] = playout.get("outlived_ends")   # None: an engine without it
            except AssertionError as error:
                result["missed_deadlines"][slot] = f"no status: {str(error)[-80:]}"
        result["stopped_nodes"] = show.stopped_nodes()
        # A camera's input that lost its sender says so; anything else is the mixer's.
        result["errors"] = [error for error in show.errors if not error.startswith("input_")][:6]
        result["input_errors"] = len(show.errors) - len(result["errors"])
    finally:
        if show.channel:
            stopped = show.stop()
            hung = stopped is None
            result["shutdown_s"] = stopped
        print("NEVER_ENDS_RESULT " + json.dumps(result), flush=True)
    if hung:
        print(f"FAIL: the show did not stop within {SHUTDOWN_S} s", flush=True)
        os._exit(3)   # its threads would hold the interpreter
    if args.report_only:
        return
    program = result["program"]
    assert abs(program["fps"] - FPS) < 1, f"Program ran at {program['fps']} fps"
    assert program["missing_ticks"] == 0 and program["repeated_ticks"] == 0, \
        f"Program lost {program['missing_ticks']} tick(s) and repeated {program['repeated_ticks']}"
    assert not result["program_eof_packets"], "the Program encoder was given the end of stream"
    assert result["program_alive_at_end"] and not result["stopped_nodes"], f"stopped: {result['stopped_nodes']}"
    assert not any(result["missed_deadlines"][slot] for slot in "ab"), result["missed_deadlines"]
    assert not result["errors"], result["errors"]
    for outage in result.get("outages", []):
        shown = outage["pictures_on_air_while_away"]
        assert not shown["none"], f"{shown['none']} tick(s) on air without the camera's last picture"
        assert outage["returned_ms"] is not None and outage["returned_ms"] <= RETURN_MS, \
            f"the camera was back on air {outage['returned_ms']} ms after its first frame"
    limit = (MAX_WARM_MS + (0 if args.prewarm else SILENT_INPUT_MS)) if args.scenario == "cut" \
        else (args.duration + 1) * 1000
    for take in result.get("takes", []):
        assert take["ms"] is not None, f"{take['take']} failed: {take.get('error', 'not taken')}"
        assert take["ms"] <= limit, f"{take['take']} took {take['ms']} ms, over {limit} ms"
        if "outage" in take and take["take"].split()[1] == "to":
            assert take["outage"]["returned_ms"] is not None and take["outage"]["returned_ms"] <= RETURN_MS, \
                f"after {take['take']}, the camera was on air {take['outage']['returned_ms']} ms after its first frame"
        if args.healthy:
            assert not take["scene_showed"]["none"], f"{take['take']}: ticks without the camera"
    if args.healthy and args.scenario == "onair":
        shown = show.pictures(0, began, time.monotonic())
        assert not shown["none"] and shown["live"] > 5 * FPS, shown
    if args.scenario == "aux":
        staged = result["aux"].get("staged_layout_with_the_graphic")
        if staged:
            assert staged["revision_drawn"] == "r2" and not staged["error"], f"the staged AUX layout: {staged}"
            assert staged["camera1_drawn"] == staged["ticks"] > 0, staged
            if args.graphic == "released":
                assert staged["ms"] <= MAX_WARM_MS, f"the AUX layout waited {staged['ms']} ms for a released source"
                filled = staged["graphic_cell_filled_ms_after_its_first_frame"]
                assert filled is not None and filled <= RETURN_MS, f"the graphic's AUX cell filled after {filled} ms"
        if not args.healthy:
            # The bus feeds an encoder that nothing starts again: it must go on like Program.
            for when in ("while_both_away", "after_both_back"):
                assert result["aux"][f"frames_per_s_{when}"] >= FPS - 1, \
                    f"the AUX bus drew {result['aux'][f'frames_per_s_{when}']} frames a second {when.replace('_', ' ')}"
    if not args.healthy and args.graphic in ("none", "released") and args.scenario == "onair":
        # The test is only a test if the end of the camera's stream reached the slot on air.
        ends = [count for count in result["outlived_ends"].values() if count is not None]
        assert sum(ends) >= len(result["outages"]), f"the camera's end never reached a slot: {result['outlived_ends']}"
    assert result["shutdown_s"] is not None
    print("PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True, help="unused control port for this isolated instance")
    parser.add_argument("--scenario", choices=("onair", "cut", "fade", "wipe", "aux"), default="onair")
    parser.add_argument("--graphic", choices=("none", "released", "restarting", "healthy"), default="none",
                        help="a third source in both scenes")
    parser.add_argument("--layer", choices=("off", "visible"), default="off", help="the graphic's layer in both scenes")
    parser.add_argument("--trigger", choices=("disconnect", "stall", "restart"), default="disconnect")
    parser.add_argument("--away", type=float, default=1, help="seconds a camera stays away")
    parser.add_argument("--outages", type=int, default=1)
    parser.add_argument("--offsets", type=lambda s: [int(n) for n in s.split(",")], default=[-1500, -300, 0, 40],
                        help="ms from a take to the camera going away, negative for before it")
    parser.add_argument("--duration", type=float, default=1.0, help="seconds a fade takes (a wipe: its clip's)")
    parser.add_argument("--wipe-file", help="a clip with alpha, for --scenario wipe")
    parser.add_argument("--healthy", action="store_true", help="no camera goes away: the control")
    parser.add_argument("--prewarm", action="store_true", help="keep every scene's sources warm in both slots")
    parser.add_argument("--recover", action="store_true", help="when Program stands still, find out what revives it")
    parser.add_argument("--shutdown-while-away", action="store_true", help="stop the show with the camera on air away")
    parser.add_argument("--size", type=lambda s: tuple(map(int, s.split("x"))), default=(320, 180))
    parser.add_argument("--report-only", action="store_true", help="print what happened without judging it")
    run(parser.parse_args())
