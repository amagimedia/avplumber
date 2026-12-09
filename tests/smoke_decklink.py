"""Check DeckLink capture and playout on a host with a Blackmagic card.

    python3 tests/smoke_decklink.py --device "DeckLink SDI 4K"
    python3 tests/smoke_decklink.py --device "DeckLink SDI 4K" --output-device "DeckLink SDI 4K" --seconds 10

The capture check decodes a few pictures and sample buffers from the card's input; it needs a locked
signal, or a --format-code that matches one. The playout check re-encodes the capture as v210 and
pcm_s16le and plays it on --output-device (add --audio for the audio chain); wire that output back to
the input, or to a monitor, to see the round trip. Neither check replaces looking at a monitor.
"""

import argparse
import time

from pyplumber import AVPlumber
from pyplumber import node as n

NOPTS = -(1 << 63)


def capture(args, group="capture"):
    avp = AVPlumber()
    errors = []
    avp.on_exception = lambda *error: errors.append(error)
    avp.edges.planCapacity("*", 128)
    input_params = {"group": group, "name": "sdi_in", "device": args.device, "dst": "captured",
                    "raw_format": args.raw_format, "channels": args.channels}
    if args.format_code:
        input_params["format_code"] = args.format_code
    avp.addNode(n.DeckLinkInput(input_params))
    avp.addNode(n.Demux({"group": group, "src": "captured",
                         "routing": {"v:0": "video_packets", "a:0": "audio_packets"}}))
    avp.addNode(n.DecVideo({"group": group, "name": "decode_video", "src": "video_packets", "dst": "video"}))
    avp.addNode(n.DecAudio({"group": group, "name": "decode_audio", "src": "audio_packets",
                            "dst": "audio", "optional": True}))
    return avp, errors


def count_frames(args):
    avp, errors = capture(args)
    video = avp.getEdge("video", "VideoFrame")
    audio = avp.getEdge("audio", "AudioSamples")
    video_pts, audio_pts = [], []
    try:
        avp.group("capture").startNodes()
        started = time.monotonic()
        deadline = started + args.timeout
        stop_at = started + args.capture_seconds if args.capture_seconds else None
        while (len(video_pts) < args.frames) if stop_at is None else (time.monotonic() < stop_at):
            assert not errors, errors
            assert time.monotonic() < deadline, f"captured only {len(video_pts)} pictures"
            frame = video.tryGet(50)
            if frame is not None and frame.pts.timestamp != NOPTS:
                video_pts.append(frame.pts.timestamp)
            if audio is not None:
                samples = audio.tryGet(0)
                if samples is not None and samples.pts.timestamp != NOPTS:
                    audio_pts.append(samples.pts.timestamp)
    finally:
        avp.shutdown()
    assert all(a < b for a, b in zip(video_pts, video_pts[1:])), video_pts
    elapsed = time.monotonic() - started
    print(f"PASS capture: {len(video_pts)} pictures in {elapsed:.1f}s "
          f"({len(video_pts) / elapsed:.1f} fps) at {args.raw_format}, "
          f"{len(audio_pts)} audio buffers", flush=True)


def check_playout(args):
    avp, errors = capture(args, group="playout")
    # The decklink input stamps its video stream in microseconds; the muxer picks the output mode
    # from the stream time base, so the frames are re-stamped at the mode's rate first.
    avp.addNode(n.ForceFPS({"group": "playout", "src": "video", "dst": "video_fps",
                            "fps": args.playout_fps}))
    video_src = "video_fps"
    if args.playout_size:
        width, height = (int(value) for value in args.playout_size.lower().split("x"))
        avp.addNode(n.RescaleVideo({"group": "playout", "src": "video_fps", "dst": "video_scaled",
                                    "dst_width": width, "dst_height": height,
                                    "dst_pixel_format": "yuv422p10le"}))
        video_src = "video_scaled"
    if args.overlay:
        # `movie` keeps this a single-input filter node: the clip loops on its own and the live
        # frames pass through the overlay with the clip repeated over them.
        overlay_graph = (f"movie={args.overlay}:loop=1,setpts=N/({args.overlay_fps}*TB)[ov];"
                         f"[in][ov]overlay=x=0:y=0:eof_action=repeat")
        avp.addNode(n.FilterVideo({"group": "playout", "src": video_src, "dst": "video_overlay",
                                   "graph": overlay_graph}))
        video_src = "video_overlay"
    avp.addNode(n.EncVideo({"group": "playout", "src": video_src, "dst": "video_out_packets",
                            "codec": "v210"}))
    streams = ["video_out_packets"]
    if args.audio:
        avp.addNode(n.EncAudio({"group": "playout", "src": "audio", "dst": "audio_out_packets",
                                "codec": "pcm_s16le", "optional": True}))
        streams.append("audio_out_packets")
    avp.addNode(n.Mux({"group": "playout", "src": streams, "dst": "muxed"}))
    avp.addNode(n.DeckLinkOutput({"group": "playout", "device": args.output_device, "src": "muxed"}))
    try:
        avp.group("playout").startNodes()
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline:
            assert not errors, errors
            time.sleep(0.1)
    finally:
        avp.shutdown()
    print(f"PASS playout: {args.seconds}s on {args.output_device!r} without an error", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True, help="input card name, as printed by `ffmpeg -sources decklink`")
    parser.add_argument("--output-device", help="also play the capture out through this card")
    parser.add_argument("--format-code", help="lock the input mode (fourcc) instead of autodetecting it")
    parser.add_argument("--raw-format", default="yuv422p10", choices=["auto", "uyvy422", "yuv422p10"])
    parser.add_argument("--channels", type=int, default=2, choices=[2, 8, 16])
    parser.add_argument("--audio", action="store_true", help="include audio in the playout graph")
    parser.add_argument("--overlay", metavar="CLIP",
                        help="overlay a clip with alpha (e.g. encoded from demos/decklink-overlay) "
                             "on the played-out capture")
    parser.add_argument("--overlay-fps", default="30", help="rate the overlay clip was encoded at")
    parser.add_argument("--playout-fps", default="60/1",
                        help="rate to stamp the played-out capture with; must be the captured mode's "
                             "exact rate (default 60/1)")
    parser.add_argument("--playout-size", metavar="WxH",
                        help="scale the capture for playout, for a captured mode the card cannot "
                             "output in 10-bit (4Kp60 over HDMI 2.0, for example): e.g. 1920x1080")
    parser.add_argument("--frames", type=int, default=25, help="pictures the capture check reads")
    parser.add_argument("--capture-seconds", type=float,
                        help="capture for this long instead of reading --frames pictures")
    parser.add_argument("--seconds", type=float, default=5.0, help="duration of the playout check")
    parser.add_argument("--timeout", type=float, default=20.0, help="capture deadline in seconds")
    args = parser.parse_args()
    if args.output_device:
        check_playout(args)
    else:
        count_frames(args)


if __name__ == "__main__":
    main()
