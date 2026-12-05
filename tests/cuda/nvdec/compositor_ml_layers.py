"""A compositor's debug overlay drawing `ml_debug_layers_v1`: the ml_debug layer list a source frame
carries, drawn on the composed frame where a `"debug": true` layer shows that frame.

One synthetic clip is decoded to linear CUDA; a Python node attaches the payloads (boxes, labels and
a trail under one key, the draw_arrays.py detections) and the layer list to every frame, and a
cuda_rect_overlay composes it. The downloads are the verification boundary.

| Case | Layer | Metadata | Checked |
|---|---|---|---|
| `full_1to1` | the frame at its own size, debug | payloads + list | equals an ml_debug node with the same list drawing on the frame before an undrawn 1:1 composition |
| `off` | the same, not debug | payloads + list | differs from `full_1to1` on every frame |
| `no_payload` | debug | the list only | equals `off`, no error |
| `pip_half` | the frame's middle half at half size in the top-left corner, debug | payloads + list | outside the layer's rectangle equals the same layer not debug; inside differs |
| `busy` | 1:1, debug | 400 boxes on a grid, one boxes layer | box 10's cell drawn, box 300's cell undrawn: the per-tile cap of 256 items |
| `mapped` | 1:1, debug | one box, the list naming a picture key whose layer shows the frame's centre 2x | the box is drawn where the picture puts it, (44, 36)-(124, 96) exclusive, not at its frame place (150, 90)-(190, 120) |

Run on the NVIDIA host with its built module (NEURAL_NET=1) on PYTHONPATH:
python3 tests/cuda/nvdec/compositor_ml_layers.py --ffmpeg /path/to/ffmpeg
The FFmpeg build needs h264_nvenc.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compositor_decode import api, make_avp, pixels, shutdown
from draw_arrays import KEY, Mark, detections
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _harness import drain

WIDTH, HEIGHT, FRAMES = 512, 288, 6        # coded at its display size (288 = 18 x 16)
LAYERS = [{"kind": "boxes", "metadata_key": KEY}, {"kind": "labels", "metadata_key": KEY},
          {"kind": "trail", "metadata_key": KEY}]
BUSY_KEY = "busy_boxes"
GRID = 20                                  # 20 x 20 cells, one box in each


def fixture(ffmpeg, directory):
    clip = directory / "clip.mp4"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", f"testsrc2=size={WIDTH}x{HEIGHT}:rate=6", "-frames:v", str(FRAMES),
                    "-c:v", "h264_nvenc", "-preset", "p1", "-g", "1", "-bf", "0", "-pix_fmt", "yuv420p",
                    str(clip)], check=True)
    return clip


def ml_list(layers):
    return {"ml_debug_layers_v1": json.dumps({"picture": "", "layers": layers})}


def with_list(index, width, height):
    return {**detections(index, width, height), **ml_list(LAYERS)}


def list_only(index, width, height):
    return ml_list(LAYERS)


def busy(index, width, height):
    cw, ch = width // GRID, height // GRID
    boxes = [{"xyxy": [c * cw + 2, r * ch + 2, (c + 1) * cw - 2, (r + 1) * ch - 2], "conf": 0.9, "cls": 0, "label": "X"}
             for r in range(GRID) for c in range(GRID)]
    return {BUSY_KEY: json.dumps({"coord_space": "frame", "detections": boxes}),
            **ml_list([{"kind": "boxes", "metadata_key": BUSY_KEY}])}


MAPPED_KEY = "smoke_one_box"


def mapped(index, width, height):
    """One box in frame pixels; the sheet (the picture the layer crops) is the frame's centre at 2x."""
    picture = {"layers": [{"input": 0, "crop": {"x": 128, "y": 72, "w": 256, "h": 144},
                           "dst_x": 0, "dst_y": 0, "dst_w": 512, "dst_h": 288}]}
    box = {"xyxy": [150, 90, 190, 120], "conf": 0.9, "cls": 0, "label": "X"}
    return {MAPPED_KEY: json.dumps({"coord_space": "frame", "detections": [box]}),
            "smoke_picture": json.dumps(picture),
            "ml_debug_layers_v1": json.dumps({"picture": "smoke_picture",
                                              "layers": [{"kind": "boxes", "metadata_key": MAPPED_KEY}]})}


def cell(number):
    """The luma rows and columns of box `number`'s grid cell."""
    cw, ch = WIDTH // GRID, HEIGHT // GRID
    r, c = divmod(number, GRID)
    return slice(r * ch, (r + 1) * ch), slice(c * cw, (c + 1) * cw)


def planes(frame):
    """(luma, chroma) of a downloaded NV12 frame, as arrays of the picture's size."""
    assert frame.format.name == "nv12", frame.format
    y = np.frombuffer(memoryview(frame.data[0]), np.uint8).reshape(-1, frame.linesize[0])[:frame.height, :frame.width]
    uv = np.frombuffer(memoryview(frame.data[1]), np.uint8).reshape(-1, frame.linesize[1])[:(frame.height + 1) // 2, :frame.width]
    return y.copy(), uv.copy()


def render(clip, layer, payloads, ml_debug=False):
    """The downloaded frames of one composition: [(pixels(), luma, chroma)], and the errors."""
    avp, errors = make_avp("ml_layers_gpu", capacity=3)
    mark = Mark({"name": "mark", "src": "decoded", "dst": "marked"})
    mark.release, mark.payloads, mark.attached = threading.Event(), payloads, []
    mark.release.set()
    nodes = [
        api.Input({"name": "input", "url": str(clip), "dst": "packets"}),
        api.Demux({"name": "demux", "src": "packets", "routing": {"v:0": "video_packets"}}),
        api.DecVideo({"name": "decode", "src": "video_packets", "dst": "decoded",
                      "hwaccel": "ml_layers_gpu", "pixel_format": "cuda", "options": {"threads": 1}}),
        mark,
    ]
    edge = "marked"
    if ml_debug:
        nodes.append(api.MlDebug({"name": "ml", "src": edge, "dst": "drawn", "layers": LAYERS}))
        edge = "drawn"
    nodes += [
        api.CudaRectOverlay({"width": WIDTH, "height": HEIGHT, "sw_format": "nv12", "name": "compose",
                             "src": [edge], "dst": "canvas", "hwaccel": "ml_layers_gpu", "layers": [layer]}),
        api.FilterVideo({"name": "download", "src": "canvas", "dst": "result", "hwaccel": "ml_layers_gpu",
                         "threads": 1, "defer_preliminary_init": True, "graph": "hwdownload,format=nv12"}),
    ]
    output = frame = None
    try:
        for node in nodes:
            node.parameters.update(group="check", auto_restart="off")
            avp.addNode(node)
        del node
        output = avp.getEdge("result", "VideoFrame")
        avp.group("check").startNodes()
        result, state = [], {}
        for frame in drain(output, errors, 30, state=state):
            assert (frame.width, frame.height) == (WIDTH, HEIGHT)
            result.append((pixels(frame), *planes(frame)))
        assert state["eof"] and state["count"] == FRAMES, state
        return result, list(errors)
    finally:
        output = frame = None
        shutdown(avp, nodes)


def hashes(frames):
    return [f[0] for f in frames]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    full = {"dst_w": WIDTH, "dst_h": HEIGHT}
    with tempfile.TemporaryDirectory(prefix="compositor-ml-layers-") as temporary:
        clip = fixture(args.ffmpeg, Path(temporary))

        reference, errors = render(clip, full, detections, ml_debug=True)
        assert not errors, errors
        drawn, errors = render(clip, {**full, "debug": True}, with_list)
        assert not errors, errors
        assert hashes(drawn) == hashes(reference), "full_1to1: the overlay differs from the ml_debug node"
        print("PASS full_1to1", flush=True)

        off, errors = render(clip, full, with_list)
        assert not errors, errors
        assert all(a != b for a, b in zip(hashes(off), hashes(drawn))), "off: a frame equals the drawn one"
        print("PASS off", flush=True)

        empty, errors = render(clip, {**full, "debug": True}, list_only)
        assert not errors, errors
        assert hashes(empty) == hashes(off), "no_payload: the list alone drew something"
        print("PASS no_payload", flush=True)

        x, y, w, h = WIDTH // 4, HEIGHT // 4, WIDTH // 2, HEIGHT // 2
        pip = {"crop": {"x": x, "y": y, "w": w, "h": h}, "dst_x": 0, "dst_y": 0, "dst_w": w // 2, "dst_h": h // 2}
        pip_on, errors = render(clip, {**pip, "debug": True}, with_list)
        assert not errors, errors
        pip_off, errors = render(clip, pip, with_list)
        assert not errors, errors
        inside_differs = False
        for (_, y_on, uv_on), (_, y_off, uv_off) in zip(pip_on, pip_off):
            outside = np.ones(y_on.shape, bool)
            outside[:h // 2, :w // 2] = False
            assert (y_on[outside] == y_off[outside]).all(), "pip_half: luma drawn outside the layer"
            outside_uv = np.ones(uv_on.shape, bool)
            outside_uv[:h // 4, :w // 2] = False
            assert (uv_on[outside_uv] == uv_off[outside_uv]).all(), "pip_half: chroma drawn outside the layer"
            inside_differs |= not (y_on[:h // 2, :w // 2] == y_off[:h // 2, :w // 2]).all()
        assert inside_differs, "pip_half: nothing drawn inside the layer"
        print("PASS pip_half", flush=True)

        busy_on, errors = render(clip, {**full, "debug": True}, busy)
        assert not errors, errors
        busy_off, errors = render(clip, full, busy)
        assert not errors, errors
        for (_, y_on, _), (_, y_off, _) in zip(busy_on, busy_off):
            assert not (y_on[cell(10)] == y_off[cell(10)]).all(), "busy: box 10 not drawn"
            assert not (y_on[cell(255)] == y_off[cell(255)]).all(), "busy: box 255 not drawn"
            assert (y_on[cell(256)] == y_off[cell(256)]).all(), "busy: box 256 drawn past the cap"
            assert (y_on[cell(300)] == y_off[cell(300)]).all(), "busy: box 300 drawn past the cap"
        print("PASS busy", flush=True)

        mapped_on, errors = render(clip, {**full, "debug": True}, mapped)
        assert not errors, errors
        mapped_off, errors = render(clip, full, mapped)
        assert not errors, errors
        for (_, y_on, _), (_, y_off, _) in zip(mapped_on, mapped_off):
            drawn = y_on != y_off
            rows, cols = np.nonzero(drawn)
            print("mapped: drawn luma", (int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max()))
                  if rows.size else "none", flush=True)
            assert drawn[36, 60:110].any() and drawn[95, 60:110].any(), "mapped: top or bottom edge missing"
            assert drawn[50:80, 44].any() and drawn[50:80, 123].any(), "mapped: left or right edge missing"
            assert not drawn[86:94, 150:190].any() and not drawn[116:124, 150:190].any(), \
                "mapped: drawn at the frame place, not the picture's"
            assert not drawn[:, 140:].any(), "mapped: drawn right of the mapped box"
        print("PASS mapped", flush=True)


if __name__ == "__main__":
    main()
