"""Native regression: one detection_display node keeps several displays of a camera steady.

Run in the built avplumber environment (needs the `ffmpeg` CLI with the native mpeg4 encoder):
    python3 tests/smoke_detection_display.py

A Python node attaches to each decoded picture a player detection (`yolo_players`, one box moving
2 px a frame), a hoop the detector saw on every third frame only (`yolo_hoop`, no track id) and a
camera shot record with a cut on frame 6. An object_tracker tracks the player and forgets its
tracks at the cut; one detection_display node writes both displays. The filter's numbers are the
C++ unit test's (tests/cpp/test_detection_display.cpp); this checks the nodes: both keys on every
frame, the tracker's annotations left on the input, one shot record resetting the tracker and
every display, and the parameters the display node refuses.
"""

import json
import pathlib
import subprocess
import tempfile
import threading
import time

from pyplumber import AVPlumber
from pyplumber import node as n

FRAMES = 12
CUT = 6
EOF = -(1 << 63)


def make_fixture(workdir):
    clip = workdir / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25",
                    "-frames:v", str(FRAMES), "-c:v", "mpeg4", "-g", "1", str(clip)], check=True)
    return clip


def payloads(index):
    player = {"cls": 0, "label": "Player", "conf": 0.9, "xyxy": [100 + 2 * index, 100, 140 + 2 * index, 180]}
    out = {
        "yolo_players": {"coord_space": "model", "model_width": 640, "model_height": 640, "detections": [player]},
        "camera_shot_info": {"camera_shot_type": "wide", "camera_shot_transition": index == CUT},
    }
    # A ball moving 10 px a frame, missed on frame 4 (below the trail's confidence floor).
    out["tracknet_ball"] = {"coord_space": "model", "model_width": 640, "model_height": 640,
                            "detections": [{"label": "ball", "conf": 0.05 if index == 4 else 0.9,
                                            "xyxy": [10 * index, 50, 10 * index + 4, 54]}]}
    if index % 3 == 0:
        out["yolo_hoop"] = {"coord_space": "model", "model_width": 960, "model_height": 544,
                            "detections": [{"cls": 1, "label": "hoop", "conf": 0.8, "xyxy": [1, 2, 3, 4]}]}
    return {key: json.dumps(value) for key, value in out.items()}


class Mark(n.PythonNode):
    count = 0

    def process(self):
        frame = self._src.get()
        if frame.pts.timestamp != EOF:
            for key, value in payloads(Mark.count).items():
                frame.metadata[key] = value
            Mark.count += 1
        self._dst.enqueue(frame)


KEYS = ("yolo_players", "players_display", "hoop_display", "ball_trail")
DISPLAYS = [
    {"metadata_key_in": "yolo_players", "metadata_key_out": "players_display"},
    {"metadata_key_in": "yolo_hoop", "metadata_key_out": "hoop_display", "hold_frames": 2, "show_untracked": True},
    {"metadata_key_in": "tracknet_ball", "metadata_key_out": "ball_display", "alpha": 1.0, "beta": 0.0,
     "hold_frames": 2, "show_untracked": True, "trail_metadata_key_out": "ball_trail", "trail_frames": 3,
     "trail_min_conf": 0.1},
]


def run(clip):
    avp = AVPlumber()
    errors = []
    avp.on_exception = lambda *error: errors.append(tuple(map(str, error)))
    avp.edges.planCapacity("*", 64)
    Mark.count = 0
    nodes = [
        n.Input({"name": "input", "url": str(clip), "dst": "packets"}),
        n.Demux({"name": "demux", "src": "packets", "routing": {"v:0": "video_packets"}}),
        n.DecVideo({"name": "decode", "src": "video_packets", "dst": "decoded"}),
        Mark({"name": "mark", "src": "decoded", "dst": "marked"}),
        n.ObjectTracker({"name": "tracker", "src": "marked", "dst": "tracked", "metadata_key": "yolo_players",
                         "target_labels": ["Player"], "camera_shot_metadata_key": "camera_shot_info",
                         "frame_rate": 25}),
        n.DetectionDisplay({"name": "display", "src": "tracked", "dst": "shown", "displays": DISPLAYS}),
    ]
    frames = []
    try:
        for node in nodes:
            node.parameters.update(group="check", auto_restart="off")
            avp.addNode(node)
        out = avp.getEdge("shown", "VideoFrame")
        avp.group("check").startNodes()
        deadline = time.monotonic() + 30
        while len(frames) < FRAMES:
            assert not errors, errors
            assert time.monotonic() < deadline, f"{len(frames)} frames"
            frame = out.tryGet(50)
            if frame is None or frame.pts.timestamp == EOF:
                continue
            frames.append({key: frame.metadata[key] for key in KEYS})
    finally:
        nodes.clear()
        worker = threading.Thread(target=avp.shutdown, daemon=True)
        worker.start()
        worker.join(15)
    return frames


def refused(params):
    avp = AVPlumber()
    errors = []
    avp.on_exception = lambda *error: errors.append(error)
    try:
        # The node is created when its group starts: that is where a bad parameter is refused.
        avp.addNode(n.DetectionDisplay({"name": "display", "src": "a", "dst": "b", "group": "refuse",
                                        "auto_restart": "off", **params}))
        avp.group("refuse").startNodes()
        deadline = time.monotonic() + 5
        while not errors and time.monotonic() < deadline:
            time.sleep(0.05)
    except Exception:
        return True
    finally:
        worker = threading.Thread(target=avp.shutdown, daemon=True)
        worker.start()
        worker.join(15)
    return bool(errors)


def main():
    with tempfile.TemporaryDirectory(prefix="detection-display-") as workdir:
        frames = run(make_fixture(pathlib.Path(workdir)))
    players = [json.loads(f["players_display"])["detections"] for f in frames]
    hoops = [json.loads(f["hoop_display"])["detections"] for f in frames]
    tracked = [json.loads(f["yolo_players"])["detections"] for f in frames]
    assert all(len(t) == 1 and t[0].get("track_id", -1) >= 1 for t in tracked), tracked
    lengths = [t[0]["tracklet_len"] for t in tracked]
    assert lengths[CUT] < lengths[CUT - 1] and lengths[CUT + 1] > lengths[CUT], lengths
    print("PASS tracker: tracks restart at the cut", lengths, flush=True)
    # Shown from the 3rd sighting; the cut on frame 6 starts the count again.
    assert [len(p) for p in players] == [0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1], [len(p) for p in players]
    assert all(p[0]["track_id"] >= 1 and p[0]["display_held"] is False and "predicted_xyxy" not in p[0]
               for p in players if p)
    assert json.loads(frames[2]["players_display"])["model_width"] == 640
    print("PASS players: shown from the 3rd sighting, reset by the cut", flush=True)
    # The hoop on frames 0, 3, 6, 9, held 2 frames between: always shown, held on the others.
    assert all(len(h) == 1 for h in hoops), [len(h) for h in hoops]
    assert [h[0]["display_held"] for h in hoops] == [i % 3 != 0 for i in range(FRAMES)]
    assert json.loads(frames[1]["hoop_display"])["model_width"] == 960
    print("PASS hoop: held between the detector's frames", flush=True)
    trails = [[p[0] for p in json.loads(f["ball_trail"])["trail"]] for f in frames]
    # The last 3 centres; frame 4's weak sighting adds none; the cut on frame 6 starts it again.
    assert trails[3] == [12, 22, 32] and trails[4] == [12, 22, 32] and trails[5] == [22, 32, 52], trails
    assert trails[6] == [62] and trails[8] == [62, 72, 82], trails
    assert json.loads(frames[0]["ball_trail"])["model_width"] == 640
    print("PASS ball trail: last centres, gaps add none, reset by the cut", flush=True)
    for name, params in {
        "no displays": {},
        "empty displays": {"displays": []},
        "same key": {"displays": [{"metadata_key_in": "a", "metadata_key_out": "a"}]},
        "key written twice": {"displays": [{"metadata_key_in": "a", "metadata_key_out": "c"},
                                           {"metadata_key_in": "b", "metadata_key_out": "c"}]},
        "alpha 0": {"displays": [{"metadata_key_in": "a", "metadata_key_out": "c", "alpha": 0}]},
        "trail key without frames": {"displays": [{"metadata_key_in": "a", "metadata_key_out": "c",
                                                   "trail_metadata_key_out": "t"}]},
        "trail key written twice": {"displays": [
            {"metadata_key_in": "a", "metadata_key_out": "c", "trail_metadata_key_out": "t", "trail_frames": 2},
            {"metadata_key_in": "b", "metadata_key_out": "t"}]},
    }.items():
        assert refused(params), f"accepted: {name}"
    print("PASS refused parameters", flush=True)


if __name__ == "__main__":
    main()
