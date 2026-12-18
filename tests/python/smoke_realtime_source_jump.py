"""Native regression: a camera pinned to arrival (the Jio anchor) follows its sender's timestamp
jumps, backward and forward, with and without a gap, without a held picture, a trim or a drop,
and a steady or merely stalled sender is untouched.

Run in the built avplumber environment:
    python3 tests/python/smoke_realtime_source_jump.py [part of a scenario's name ...]

The values are the Jio show's: 50 fps, a 6.5 s delay, discontinuity_threshold the delay plus
0.1 s (cricket/playout.py), fixed_max_buffered 0.2 s. On 2026-12-18 a sender's loop wrap (its
timestamps 0.1 s back, no time lost) was followed 7 s late (-854400 instead of -14400 of 1/120000):
both Program panels held one picture 6.94 s, then the trim dropped 7 s.

Expected, per scenario:
- steady, stalls with honest timestamps: no jump followed, no trim, no late drop, the hold the delay;
- a jump with no time lost: one jump followed, the correction the step less one frame, the
  release cadence unbroken, the hold unchanged, audio with the pictures;
- a jump after a gap (a sender restart): the hold back to what it was within 0.1 s, no trim;
- two restarts to the same base without a re-pin: both followed.
"""

import re
import statistics
import sys
import threading
import time

from pyplumber import AVPlumber
from pyplumber import node as n
from _avplumber import MetadataFrame, Rational

FPS = 50
STEP_MS = 1000 // FPS
DELAY = 6.5
THRESHOLD = DELAY + 0.1          # cricket/playout.py: NDI_EARLY_RESYNC_S 0.1 + the lookahead
MAX_EXCESS = 0.2
TB_MS = Rational(1, 1000)
TEAM_TB = 120000
JUMP_LINE = re.compile(r"timestamps of cam jumped by (-?\d+)\*1/120000, correction (-?\d+)\*1/120000")


def command(avp, line):
    run = getattr(avp, "executeCommandsFromString", None) or avp.manager.executeCommandsFromString
    return run(line)


def run(events, *, before=9.0, after=12.0):
    """Feed one source: *before* s steady (pinned after 1 s; the events come after the pin's
    first wait of the whole delay, as on a show that has been on air), then each event in turn:
    ("gap", seconds, step_ms) is a pause after which the next frame's timestamp is step_ms after
    the last one (one frame plus the time lost for an honest stall, anything for a jump);
    ("to", seconds, pts_ms) the same with the next timestamp given; ("reconnect", seconds, step_ms)
    the same with the group restarted at the start of the pause (the pacers created again, their
    input emptied, as when the input reconnects); ("run", seconds) steady frames. Returns the frames {pts_key: (arrival, video release,
    audio release)} keyed by (segment, pts), the segment start arrivals, and the log lines."""
    avp = AVPlumber()
    errors, lines = [], []
    avp.on_exception = lambda *error: errors.append(error)
    avp.setLogCallback(lambda line: lines.append(str(line)))
    avp.edges.planCapacity("*", 1200)
    src_v = avp.getEdge("src_v", "MetadataFrame")
    src_a = avp.getEdge("src_a", "MetadataFrame")
    out_v = avp.getEdge("out_v", "MetadataFrame")
    out_a = avp.getEdge("out_a", "MetadataFrame")
    common = {"team": "cam", "group": "g", "time_base": f"1/{TEAM_TB}", "negative_time_tolerance": .25,
              "discontinuity_threshold": THRESHOLD, "sync_source": "cam", "fixed_max_buffered": MAX_EXCESS}
    avp.addNode(n.Realtime({"name": "rt_v", "src": "src_v", "dst": "out_v", **common}))
    avp.addNode(n.Realtime({"name": "rt_a", "src": "src_a", "dst": "out_a", "master": False, **common}))

    # A timestamp can repeat after a jump back: frames are told apart by their sequence number,
    # carried as the frame's metadata.
    arrival, released_v, released_a = {}, {}, {}
    done = threading.Event()

    def drain():
        while not done.is_set():
            got = False
            for edge, into in ((out_v, released_v), (out_a, released_a)):
                frame = edge.tryGet(0)
                if frame is not None:
                    into[int(str(frame.metadata["seq"]))] = time.monotonic()
                    got = True
            if not got:
                time.sleep(0.001)

    seq = [0]
    pts_of = {}

    def put(pts):
        k = seq[0]
        seq[0] += 1
        arrival[k] = time.monotonic()
        pts_of[k] = pts
        assert src_v.enqueue(MetadataFrame(pts, TB_MS, {"seq": str(k)}))
        assert src_a.enqueue(MetadataFrame(pts, TB_MS, {"seq": str(k)}))

    drainer = threading.Thread(target=drain, daemon=True)
    drainer.start()
    avp.group("g").startNodes()
    pts = 1_000_000_000
    last = [None]
    clock = [time.monotonic()]   # when the next frame is due
    marks = []                   # (label, first seq of the segment)

    def steady(seconds, pin_at=None):
        nonlocal pts
        end = clock[0] + seconds
        pinned = False
        while clock[0] < end:
            time.sleep(max(0.0, clock[0] - time.monotonic()))
            put(pts)
            last[0] = pts
            if pin_at is not None and not pinned and clock[0] - start >= pin_at:
                offset = round((pts / 1000 - arrival[seq[0] - 1]) * TEAM_TB)
                command(avp, f"realtime.team.set_delay cam {DELAY:.4f}")
                command(avp, f"realtime.team.set_offset cam {offset}")
                pinned = True
            pts += STEP_MS
            clock[0] += STEP_MS / 1000

    start = clock[0]
    steady(before, pin_at=1.0)
    marks.append(("before", 0))
    for event in events:
        if event[0] in ("gap", "to", "reconnect"):
            _, seconds, value = event
            if event[0] == "reconnect":
                # stopNodes is asynchronous: empty the input only once both pacers are gone (it has
                # one consumer), as the group's own start clears an edge it feeds itself.
                stopped = sum("Stopping node rt_" in line and "done" in line for line in lines)
                avp.group("g").stopNodes()
                deadline = time.monotonic() + 5.0
                while sum("Stopping node rt_" in line and "done" in line for line in lines) < stopped + 2:
                    assert time.monotonic() < deadline, "the group did not stop"
                    time.sleep(0.01)
                for edge in (src_v, src_a):
                    while edge.tryGet(0) is not None:
                        pass
                avp.group("g").startNodes()
            clock[0] += seconds
            pts = value if event[0] == "to" else last[0] + value
            marks.append((f"{event[0]} {seconds}s {value:+d}ms", seq[0]))
        elif event[0] == "held":
            # An honest gap of *seconds* with its frames lost, as an SRT input shows it: MPEG-TS
            # video PES carry no length, so the demuxer gives the last frame before the gap only
            # when the next one starts, one step before the next frame (G seconds on).
            seconds = event[1]
            value = event[2] if len(event) > 2 else STEP_MS + round(seconds * 1000)
            clock[0] += seconds
            time.sleep(max(0.0, clock[0] - time.monotonic()))
            put(last[0] + STEP_MS)
            last[0] += STEP_MS
            marks.append((f"held {seconds}s", seq[0] - 1))
            clock[0] += STEP_MS / 1000
            pts = last[0] + value
        else:
            steady(event[1])
    steady(after)
    time.sleep(DELAY + 1.5)
    done.set()
    drainer.join()
    avp.group("g").stopNodes()
    assert not errors, errors
    frames = {k: (arrival[k], released_v.get(k), released_a.get(k), pts_of[k]) for k in arrival}
    return frames, marks, lines


def summarize(frames, marks, lines, settle=DELAY + 2.0):
    """The hold (release - arrival) before the first event and from *settle* s after the last."""
    seqs = sorted(frames)
    first_event = marks[1][1] if len(marks) > 1 else None
    last_event = marks[-1][1] if len(marks) > 1 else None
    start_arrival = frames[seqs[0]][0]
    # Steady part: from 1 s after the pin to the first event.
    before = [frames[k][1] - frames[k][0] for k in seqs
              if frames[k][1] is not None and frames[k][0] - start_arrival >= 2.0
              and (first_event is None or k < first_event)]
    after = []
    if last_event is not None:
        t0 = frames[last_event][0]
        after = [frames[k][1] - frames[k][0] for k in seqs if k >= last_event and frames[k][1] is not None
                 and frames[k][0] - t0 >= settle]
    released = sorted(frames[k][1] for k in seqs if frames[k][1] is not None and frames[k][0] - start_arrival >= 2.0)
    gaps = [b - a for a, b in zip(released, released[1:])]
    av = [abs(frames[k][2] - frames[k][1]) for k in seqs if frames[k][1] is not None and frames[k][2] is not None]
    worst = max(((abs(frames[k][2] - frames[k][1]), k) for k in seqs if frames[k][1] is not None and frames[k][2] is not None), default=(0, None))
    if worst[0] > 0.05:
        print(f"  audio-video {worst[0] * 1000:.0f} ms at frame {worst[1]}, {frames[worst[1]][0] - start_arrival:.2f} s after the start")
    lost = sum(1 for k in seqs if frames[k][1] is None and frames[k][0] - start_arrival >= 1.0)
    jumps = [(int(a), int(b)) for a, b in JUMP_LINE.findall("\n".join(lines))]
    trims = sum("timeline moved earlier" in line for line in lines)
    placed = sum("came back on another timeline" in line for line in lines)
    late = sum(bool(re.search(r"late by .*, dropped", line)) for line in lines)
    return dict(before=before, after=after, max_release_gap=max(gaps) if gaps else None, av=max(av) if av else None,
                lost=lost, jumps=jumps, trims=trims, late_lines=late, placed=placed)


def stall(seconds):
    return ("gap", seconds, STEP_MS + round(seconds * 1000))


SCENARIOS = {
    # name: (events, expectations)
    "steady": ([], dict(jumps=0)),
    "stall 0.5 s": ([stall(0.5)], dict(jumps=0)),
    "stall 1.5 s": ([stall(1.5)], dict(jumps=0)),
    "stall 3 s": ([stall(3.0)], dict(jumps=0)),
    "stall 8 s": ([stall(8.0)], dict(jumps=0)),
    # The reviewer's case (18 Dec): an honest gap whose last frame comes out only when the stream
    # resumes is a freeze, not a jump: the camera must keep its hold, not run the gap early.
    "held gap 0.5 s": ([("held", 0.5)], dict(jumps=0)),
    "held gap 1 s": ([("held", 1.0)], dict(jumps=0)),
    "held gap 2 s": ([("held", 2.0)], dict(jumps=0)),
    # The same frame held at a sender restart: the jump is followed and the pause kept as a freeze.
    "held restart 3 s, back -3600 s": ([("held", 3.0, -3_600_000)], dict(jumps=1)),
    "held restart 1 s, ahead +300 s": ([("held", 1.0, 300_000)], dict(jumps=1)),
    "wrap -0.1 s": ([("gap", 0.0, -100)], dict(jumps=1, correction=-14400, cadence=True)),
    "back -3600 s, no gap": ([("gap", 0.0, -3_600_000)], dict(jumps=1, cadence=True)),
    "ahead +3 s, no gap": ([("gap", 0.0, 3000)], dict(jumps=1, cadence=True)),
    "ahead +30 s, no gap": ([("gap", 0.0, 30_000)], dict(jumps=1, cadence=True)),
    "restart 3 s, back -3600 s": ([("gap", 3.0, -3_600_000)], dict(jumps=1)),
    "restart 2 s, ahead +300 s": ([("gap", 2.0, 300_000)], dict(jumps=1)),
    "restart 10 s, back -3600 s": ([("gap", 10.0, -3_600_000)], dict(jumps=1)),
    "two restarts to one base": ([("to", 1.0, 500_000_000), ("run", 4.0), ("to", 1.0, 500_000_000)], dict(jumps=2)),
    # The input reconnects (its group restarts, the delay line's frames are gone): the frames
    # queued then are lost by design; the new pacer keeps the source's hold.
    "reconnect 3 s, back -3600 s": ([("reconnect", 3.0, -3_600_000)], dict(jumps=0, placed=1, reconnect=True)),
    "reconnect 3 s, ahead +300 s": ([("reconnect", 3.0, 300_000)], dict(jumps=0, placed=1, reconnect=True)),
    "reconnect 3 s, same timeline": ([("reconnect", 3.0, STEP_MS + 3000)], dict(jumps=0, placed=0, reconnect=True)),
}


def main(names):
    failures = []

    def check(label, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'} {label}: {detail}", flush=True)
        if not ok:
            failures.append(label)

    # Arguments pick the scenarios whose names contain them; none: all.
    for name in [n for n in SCENARIOS if not names or any(a in n for a in names)]:
        events, want = SCENARIOS[name]
        frames, marks, lines = run(events)
        r = summarize(frames, marks, lines)
        b = statistics.median(r["before"]) if r["before"] else None
        a = statistics.median(r["after"]) if r["after"] else None
        detail = (f"hold before {b:.3f} s" if b is not None else "no hold before") + \
                 (f", after {a:.3f} s ({min(r['after']):.3f}..{max(r['after']):.3f})" if a is not None else "") + \
                 f", jumps {r['jumps']}, trims {r['trims']}, late-drop lines {r['late_lines']}, lost {r['lost']}, " \
                 f"longest release gap {r['max_release_gap']:.3f} s, audio-video up to {r['av'] * 1000:.0f} ms, " \
                 f"placed at arrival {r['placed']}"
        # The hold after the last event, from the delay plus 2 s on, within two frames of the hold
        # before it (the show's limit: 1-2 frames between a camera and its pair).
        ok = (len(r["jumps"]) == want["jumps"] and r["trims"] == 0 and r["late_lines"] == 0
              and (a is not None or not events)
              and (r["lost"] == 0 or want.get("reconnect")) and r["placed"] == want.get("placed", 0)
              and b is not None and abs(b - DELAY) <= 0.06 and r["av"] <= 0.05)
        if a is not None:
            ok = ok and abs(a - b) <= 2 * STEP_MS / 1000 and max(r["after"]) - min(r["after"]) <= 2 * STEP_MS / 1000
        if "correction" in want:
            ok = ok and r["jumps"] and r["jumps"][0][1] == want["correction"]
        if want.get("cadence"):
            ok = ok and r["max_release_gap"] <= 3 * STEP_MS / 1000
        check(name, ok, detail)
        for line in lines:
            if "fixed offset" in line and "late by" not in line:
                print("    " + line.strip())
    print("FAILED: " + ", ".join(failures) if failures else "all passed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
