"""Native regression: a fixed realtime team holds its newest frames no longer than its delay plus
max_buffered, also after its source's timestamps jump.

Run in the built avplumber environment:
    python3 tests/python/smoke_realtime_fixed_backlog.py

A camera team pinned to the arrival of its packets (realtime.team.set_offset, as the Jio show's
anchor pins it) with a 2 s delay releases every frame 2 s after it arrived. The sender then goes
away and comes back with its timestamps elsewhere (a reconnect): the engine follows the jump
(followSourceJump) and may place the new timeline later than arrival + delay, and a sender that
comes back with a burst puts frames in ahead of their time. Either way the frames would be held
longer than the delay for the rest of the show: on 2026-12-11 the Jio cameras held 3.8 s against
a 2 s delay for two and a half hours after one reconnect.

With "fixed_max_buffered" the newest frame is held at most the delay plus that: a backlog beyond that for a second is dropped and the newest frames keep the delay.
The audio node of the same source (master false, same sync_source) moves with the pictures.

Scenarios (each a new graph): a steady source with arrival jitter (nothing may be trimmed), a
reconnect 1.24 s later (the frames before it still queued), and a reconnect 2.5 s later that
starts with a 1.5 s burst.
"""

import random
import sys
import threading
import time

from pyplumber import AVPlumber
from pyplumber import node as n
from _avplumber import MetadataFrame, Rational

FPS = 25
DELAY = 2.0
MAX_EXCESS = 0.2           # fixed_max_buffered: held at most DELAY + this
TOLERANCE = 0.1            # the release timer, the 1/FPS the newest frame can be old when looked at
TB_MS = Rational(1, 1000)  # the source's timestamps, in milliseconds
TEAM_TB = 120000           # the realtime nodes' time base, 1/120000


def command(avp, line):
    run = getattr(avp, "executeCommandsFromString", None) or avp.manager.executeCommandsFromString
    return run(line)


def run(name, *, gap, burst, jitter, seconds_after=10.0):
    """Feed one source: 6 s steady, then *gap* s of nothing, then timestamps 1000 s further on
    whose first *burst* s arrive at once. Returns {pts_ms: (arrival, video release, audio release)}
    for the frames after the gap, and the same for the steady part."""
    avp = AVPlumber()
    errors = []
    avp.on_exception = lambda *error: errors.append(error)
    avp.edges.planCapacity("*", 600)
    src_v = avp.getEdge("src_v", "MetadataFrame")
    src_a = avp.getEdge("src_a", "MetadataFrame")
    out_v = avp.getEdge("out_v", "MetadataFrame")
    out_a = avp.getEdge("out_a", "MetadataFrame")
    common = {"team": "cam", "group": "g", "time_base": f"1/{TEAM_TB}", "negative_time_tolerance": .25,
              "discontinuity_threshold": 1.0, "sync_source": "cam",
              "fixed_max_buffered": MAX_EXCESS}
    avp.addNode(n.Realtime({"name": "rt_v", "src": "src_v", "dst": "out_v", **common}))
    avp.addNode(n.Realtime({"name": "rt_a", "src": "src_a", "dst": "out_a", "master": False, **common}))

    arrival, released_v, released_a = {}, {}, {}
    done = threading.Event()

    def drain():
        while not done.is_set():
            got = False
            for edge, into in ((out_v, released_v), (out_a, released_a)):
                frame = edge.tryGet(0)
                if frame is not None:
                    into[frame.pts.timestamp] = time.monotonic()
                    got = True
            if not got:
                time.sleep(0.002)

    def put(pts):
        arrival[pts] = time.monotonic()
        assert src_v.enqueue(MetadataFrame(pts, TB_MS, {}))
        assert src_a.enqueue(MetadataFrame(pts, TB_MS, {}))

    rng = random.Random(7)
    step_ms = 1000 // FPS
    pts = 1_000_000
    drainer = threading.Thread(target=drain, daemon=True)
    drainer.start()
    avp.group("g").startNodes()
    start = time.monotonic()
    pinned_at = None
    k = 0
    while True:                                     # 6 s steady, pinned after 1 s
        due = start + k / FPS
        if due - start >= 6.0:
            break
        time.sleep(max(0.0, due + (rng.uniform(0, jitter) if jitter else 0) - time.monotonic()))
        put(pts)
        if pinned_at is None and due - start >= 1.0:
            # As cricket/anchor.py: the newest timestamp against the clock when it came, then the
            # delay and at once the offset.
            offset = round((pts / 1000 - arrival[pts]) * TEAM_TB)
            command(avp, f"realtime.team.set_delay cam {DELAY:.4f}")
            command(avp, f"realtime.team.set_offset cam {offset}")
            pinned_at = pts
        pts += step_ms
        k += 1
    steady_end = pts
    if gap:
        time.sleep(gap)
        pts += 1_000_000                            # the reconnect: timestamps 1000 s on
        resume = time.monotonic()
        k = 0
        while True:
            due = resume + max(0.0, k / FPS - burst)
            if k / FPS >= seconds_after + burst:
                break
            time.sleep(max(0.0, due - time.monotonic()))
            put(pts)
            pts += step_ms
            k += 1
    time.sleep(DELAY + 1.0)
    done.set()
    drainer.join()
    avp.group("g").stopNodes()
    assert not errors, errors
    steady = {p: (arrival[p], released_v.get(p), released_a.get(p))
              for p in arrival if pinned_at + 2000 <= p < steady_end}
    after = {p: (arrival[p], released_v.get(p), released_a.get(p)) for p in arrival if p >= steady_end}
    return steady, after


def held(frames, since=None):
    rows = sorted(frames.items())
    if since is not None:
        first = rows[0][1][0] if rows else 0
        rows = [r for r in rows if r[1][0] - first >= since]
    v = [rel - arr for _, (arr, rel, _) in rows if rel is not None]
    av = [abs(ra - rv) for _, (_, rv, ra) in rows if rv is not None and ra is not None]
    lost = sum(1 for _, (_, rel, _) in rows if rel is None)
    return v, av, lost


def main():
    failures = []

    def check(label, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'} {label}: {detail}")
        if not ok:
            failures.append(label)

    # A steady source with up to 30 ms of arrival jitter: held DELAY, nothing trimmed or lost.
    steady, _ = run("steady", gap=0, burst=0, jitter=0.03)
    v, av, lost = held(steady)
    check("steady", v and max(v) <= DELAY + MAX_EXCESS + TOLERANCE and min(v) >= DELAY - 0.1 and lost == 0,
          f"held {min(v):.3f}..{max(v):.3f} s over {len(v)} frames, {lost} lost")

    for label, gap, burst in (("reconnect 1.24 s", 1.24, 0.0), ("reconnect 2.5 s with a 1.5 s burst", 2.5, 1.5)):
        steady, after = run(label, gap=gap, burst=burst, jitter=0.0)
        v, _, _ = held(steady)
        check(f"{label}: before", v and max(v) <= DELAY + MAX_EXCESS + TOLERANCE,
              f"held {min(v):.3f}..{max(v):.3f} s")
        # From 3 s after the reconnect: the bound has looked for a second and trimmed.
        v, av, lost = held(after, since=burst + 3.0)
        check(f"{label}: after", v and max(v) <= DELAY + MAX_EXCESS + TOLERANCE and min(v) >= DELAY - 0.1,
              f"held {min(v):.3f}..{max(v):.3f} s over {len(v)} frames ({lost} not released)")
        check(f"{label}: audio with the pictures", av and max(av) <= 0.05,
              f"audio-video release apart up to {max(av) * 1000 if av else -1:.0f} ms")

    print("FAILED: " + ", ".join(failures) if failures else "all passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
