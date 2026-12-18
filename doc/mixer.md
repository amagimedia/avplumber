# Video Mixer

AVPlumber's mixer is a two-slot program/preview video switcher. The reusable
graph builder is `pyplumber/mixer/graph.py`; the native control implementation is in
`src/mixer/`; the maintained example is `demos/mixer/`.

## Building a mixer application

`pyplumber.mixer.build_application` assembles a complete config-driven show:
inputs, scene mixer, DSK, AUX buses, renditions, control commands and startup
preheat. An application in another repository imports the library directly;
it does not need the demo's CLI, preset layouts, supervisor or media generator.

```python
from pyplumber.mixer import MixerOptions, build_application
from pyplumber.mixer.config import load

app = build_application(load("show.json"), MixerOptions(remote_control_port=7777))
try:
    app.start()
    # Run the application's control/event loop here.
finally:
    app.stop()
```

The show supplies sources, scenes and renditions. `MixerOptions` supplies
runtime settings and optional fallback outputs when the show has no renditions.
An option the show overrides is an error, not ignored, once it is changed from its
default: `fps`, `working_format` and `max_compositor_layers` always, and `output`,
`codec` and `bitrate` when the show has renditions.
The returned application exposes `avp`, `mixer` and `aux_buses`. Web UI
registration and the application's event loop remain caller-owned. Importing
the API does not load the native engine; building does.

### Control commands from Python

Every `mixer.*` control command has a method of `pyplumber.mixer.control.MixerControl` named
after it (`mixer.wipe.warmup` is `wipe_warmup`), taking the command's arguments and answering
its parsed reply; `tests/mixer/test_control_parity.py` fails when a command or a method has no
counterpart. A method only formats its command, over any transport: `app.control()` in the
show's own process, `MixerControl(BlockingConnection(host, port).command)` from a script, or
`MixerControl(AvpConnection(host, port).command)` in asyncio code, where each method answers an
awaitable. The in-process engine runs commands without handing back their replies, so
`app.control()` uses the show's control server on loopback and needs `remote_control_port`.

```python
control = app.control()
control.fade("studio", duration_sec=1.0)
control.input("cam2", "swap", url="/media/cam2b.mp4")
```

Mixer file inputs retain their native cadence. `realtime` paces and rebases them
onto the host clock with a 1/120000 time base, preserving the common NTSC frame
periods exactly. The compositor selects, repeats or drops frames at the canvas
rate; there is no per-input `force_fps`. Output encoders retain their rate
normalization. The shared input helper defaults to the previous normalized
chain for playlist and other callers; the mixer opts into `native_rate=True`.
`SourceContext.fps` is the canvas rate, not a promise about callback input cadence.

For per-camera inference, pass `process_source=callback`. The callback receives
a `SourceContext` with `avp`, `api`, `source`, `index`, `edge`, `group`, `hwaccel`
and `fps`, and returns the video edge to mix. It runs once per physical source,
after its configured transform/filter and before scene aliases and AUX fan-out.
Add processing nodes to the supplied group so startup, readiness and shutdown
include them. Return the input edge for sources that need no processing.

The returned frames must preserve geometry, color/storage contracts and
timestamps; metadata may be added. A side branch must explicitly split the
input: edges are queues, not broadcast channels. Startup waits for the returned
edge's first frame. A callback exception or invalid edge name shuts down the
partially built engine. Face policy and inference construction belong to the
calling application; this callback does not implement bounding-box rendering.

## Source-paced compositions

The [public composition API](composition.md) is shared by the mixer and standalone callers.
`pyplumber.composition.source_compositor(params)` uses the same CUDA drawing backend
when the application owns pacing, timestamps and EOF (for example, a buffered
single-input reframer). It builds `cuda_rect_overlay`, without a separate output
clock. Ordinary `metadata_key` layer updates retain their existing behaviour.

For a move, set `move_metadata_key` and attach JSON from a `SourceMove` to that
key on each source frame. `move_metadata_input` selects the input carrying it
(default 0). The endpoints are complete layer arrays, including any backdrop.

```python
import json
from pyplumber.composition import SourceMove

take = SourceMove(old_layers, new_layers, start=source_pts_seconds,
                  duration=0.8, curve="ease-in-out")
# For each frame during this take:
frame.metadata["composition_move"] = json.dumps(take.at(frame_pts_seconds))
```

Create the take once: its endpoint snapshots remain fixed as detections change.
The native renderer reuses the mixer's `moveLayers` and `fadeCurveAt`, including
`linear`, `ease-in`, `ease-out` and `ease-in-out`. Input identities must remain
stable across both endpoints. Set `move_id` on each independently framed layer:
layers match by `(input, move_id)`, so several crops may read input 0 without
swapping when their list order changes. Omitted IDs retain occurrence-order matching.
To slide a layer out, retain it in
the destination with an off-canvas rectangle, then omit it after the take.
Do not attach a move request to EOF. Once finished, remove the metadata key and
supply the destination through the ordinary layer metadata. Shot-cut policy,
layout stabilisation and selection of endpoints belong to the caller.

For a desk take between two stacked, full-width camera shots, send
`mixer.move` with `"split":true`. Both cameras follow the same horizontal
divider on each frame. The upper camera can also expand to fill the output
or shrink from full height. Keep the same input and move ID for each camera.
The compositor reads each frame's source picture before calculating its crop
and rounds the shared divider to the output chroma grid. Other layouts and
commands that omit this option use ordinary MOVE interpolation.

Continuous moves preserve exact source coordinates even at integral odd pixels;
they never briefly revert to chroma-aligned integer placement. A caller supplying
its own continuous crop trajectory (for example an L1 viewport node) should set
`crop_subpixel: true` on that layer. It requires a positive crop width/height and
keeps the affine sampling path at every position. Ordinary integer crops retain
legacy alignment. Unchanged layers keep their original sampling path during
another layer's move, avoiding unnecessary backdrop resampling changes.

A layer can constrain its sampled content with `source_clip: {x, y, w, h}` in
visible-source pixels. Unlike changing `crop`, this clips coverage and filter
taps without rescaling or moving the picture inside the destination. This keeps
an eased crop from revealing neighbouring broadcast insets. Fractional bounds
are supported; width and height must be positive. An empty intersection draws
nothing. Omitted or null `source_clip` clears it on a metadata override. The
existing CUDA affine sampler applies the boundary without a CPU image copy.
During a move between matched layers, the destination layer's source boundary
applies; entering and exiting layers retain their own boundary.

An NV12 layer can set `yuv_lut` to three 256-entry integer arrays (Y, U, V;
each code in 0..255). The existing CUDA sampler maps each source texel before
interpolation, preserving effects that quantize before enlargement. For example,
a white-wash lookup table can replace a CPU `lutyuv` round trip. The table is
static layer configuration; no video pixels cross to the CPU. Omit it to retain
the configured effect on a metadata override, or use `null` to clear it. It is
rejected for other source/canvas formats rather than silently changing colors.

## Pacing loops and redundant colour tags

File-source `realtime` and browser `smooth_timestamps` callbacks are distributed
round-robin over four `pacing_*` event loops. Output, AUX and wipe pacing stay
on the default loop. These are shared callback threads; removing one pacing
node does not remove a thread. Blocking input, decode and filter nodes have
separate execution costs.

`MixerGraphBuilder.add_source(..., color_tagged=True)` promises that every upstream
frame already carries the declared YUV colour tags. It requires an explicit
YUV colour contract and rejects packed RGB. The builder skips a colour filter
only when its entire generated graph equals that source's `setparams` string;
colour conversion, tone mapping, format changes and alpha handling still run.

The application makes this promise automatically for raw NV12, P010, v210 and MXL
sources only when they have neither a user filter nor a `process_source`
callback. The upload graph, or `raw_video_file_cuda` itself (`frame_color`), stamps tags without adding a node. Configured
geometry transforms preserve frame properties. Other integrations must uphold
the promise themselves; the default is `color_tagged=False`.

The captured 188-source show (plus four browser keys) had 152 per-input rate-normalization
nodes and 32 eligible raw colour filters. These two changes remove 184 nodes and queues
from that configuration. This is a derived count, not a newly measured deployed
graph or a throughput claim. See the [cookbook](https://amagimedia.github.io/avplumber/demos/mixer/docs/cookbook/)
for revision-specific evidence and the ranked optimization list.

## NDI sources

NDI® is a registered trademark of Vizrt NDI AB ([ndi.video](https://ndi.video/)).

A source `{"kind": "ndi", "name": "HOST (stream)", "width": 1920, "height": 1080, "color": "sdr"}` receives that NDI sender with
FFmpeg's `libndi_newtek` device, which images built with `ENABLE_NDI=1` have (see
`docker-compose/mixer/deploy/l4/README.md` for the discovery service). `extra_ips` lists addresses to
find the sender at besides mDNS, e.g. `"127.0.0.1"` for one on the same host. NDI video is packed
4:2:2 (UYVY), no codec NVDEC has: after pacing `packed_to_cuda` copies each packed picture once into
page-locked memory and the device unpacks it into NV12 with the declared colour tags (a `HAVE_NVCC=1`
build, as the mixer's are); no CPU converts it. A sender with alpha delivers BGRA instead, which the
device converts to NV12 the same way, without its alpha. `"alpha": true` keeps it (see
[Alpha inputs](#alpha-inputs)): the receiver is then asked for BGRA whatever the sender delivers
(`color_format=bgra`), so a sender that changes between frames with and without alpha no longer
restarts the source, and the device premultiplies the frames (NDI's alpha is straight); frames such a
sender delivers without alpha become opaque. Pictures that queue up in front of pacing (a show's slow
start) are dropped, not kept: the source would stay that far behind, and its receiver lose pictures
(not yet for a source with `has_audio`, whose audio node would share the rule). `has_audio` takes its audio into
the show like a video file's. The source never loops; when the sender is lost the chain restarts, and an
`assume_video_format` with `ignore_eof` at the declared size before its fan-out, as for MXL, keeps that
restart's EOF from ending a program that shows only NDI sources.

NDI defaults to `"capture_cadence": "on_change"`. A single picture is enough
to start a video-only graphic. After startup, silence can last indefinitely
while the SDK reports a connection. After ten seconds continuously disconnected,
the input fails so its group opens a new receiver by name. A fatal read error
fails immediately. For a camera set `"capture_cadence": "continuous"` to
restart after two seconds without packets, even with a connection.

The input node's `ndi_status` object reports the SDK connection, video frame
and drop totals, reconnects and monotonic sample and opening times in microseconds.
The totals start over with each receiver. Python callers can use
`node.tryGetObject("ndi_status")` to skip a busy node. Missing or stale samples
return `None`. A connected sender that stops rendering looks like an idle graphic.

To exercise the receiver with a local test sender, use an isolated container
with NDI enabled, the patched FFmpeg libraries and SDK on the loader path,
and networking disabled outside loopback. Run from the repository root.

```sh
NDI=/opt/ndi/6.4
cc -std=gnu11 -I"$NDI/include" tests/smoke_ndi_receiver.c -o /tmp/ndi-smoke \
  $(pkg-config --cflags --libs libavdevice libavformat libavcodec libavutil) -L"$NDI/lib" -lndi
/tmp/ndi-smoke
```

## Alpha inputs

A source with `"alpha": true` (or an `alpha` object, see `demos/mixer/docs/config.md`) keeps its own
alpha: a scene item with `blend` draws it over what is beneath, and a downstream key can take it.
`settings.alpha_sources` lists every such source, browser pages included, and
`Source.has_alpha` is the one predicate for it; nothing infers alpha from a source's kind.

```
video     input -> [demux] -> dec_video (CPU, N threads, pinned_frames) -> realtime -> host_to_cuda{storage: bgra}
sequence  input{image2, framerate: fps} -> as video
still     input (read once) -> dec_video -> realtime -> host_to_cuda -> assume_video_format{ignore_eof} -> repeat_last_frame
ndi       input{libndi_newtek, color_format: bgra} -> ... -> realtime -> host_to_cuda{storage: bgra}
fallback  input -> [demux] -> dec_video (CPU, N threads) -> realtime -> filter_video{format=rgba,hwupload_cuda}
key+fill  input (fill) -> [demux] -> dec_video (NVDEC) -> realtime ----------------┐
          input (key)  -> [demux] -> dec_video (NVDEC) -> realtime{master: false} ┴ cuda_alpha_layer{pairing, key_range}
```

NVDEC decodes no alpha, so libavcodec decodes a file with alpha of its own (`alpha.layout`
`native`: the video, sequence, still and fallback chains), on `alpha.decode_threads` frame and slice
threads (4 unless the show's alpha clips would want more than the host's CPUs). The decoder's
frames are neither converted nor copied on the CPU: a clip's decoder writes them into page-locked
host memory (`dec_video`'s `pinned_frames`), the device reads their planes from there, and one
kernel (`src/nodes/hwaccel/alpha_convert.cu`) converts and premultiplies them. No `format=`, swscale
or `hwupload` filter is in that chain. The upload sits behind pacing, so frames that wait are host
memory and a seek still reaches the decoder. Frames no decoder of ours allocates (a still's one
picture, an NDI sender's, libvpx's pictures with alpha) are copied once into page-locked memory by
`host_to_cuda` instead. A 1080p ProRes 4444 clip's upload thread then takes well under 1 % of a
core (a copy would take 6 to 11.5 % on an RTX 5080 host). The decoder's frames, as many as
its threads and the queue behind it hold, are page-locked while the clip is in the show: about
240 MiB for such a clip on 4 decode threads, 95 MiB for a 1080p `argb` or `rgba` one
(`pinned_mib` in the upload node's `stats` is the whole show's).

The kernel reads any layout that libavutil's pixel format descriptor expresses as "component c of
pixel x is `depth` bits at byte `offset + x * step` of a plane": the host fills the reader from
`av_pix_fmt_desc_get()`, so a format is a row in a family table (`alpha_convert_table.h`) and not a
code path. Families:

| family | formats | from |
| --- | --- | --- |
| packed 8-bit RGB(A) | `rgba`, `bgra`, `argb`, `abgr`, and `rgb0`, `bgr0`, `0rgb`, `0bgr` (opaque) | QuickTime Animation (`qtrle`), PNG, TGA, NDI |
| planar Y'CbCr with alpha | `yuva420p`, `yuva422p`, `yuva444p` at 8 to 16 bits, either byte order | ProRes 4444 and 4444 XQ (`yuva444p12le`), FFV1, libvpx |
| packed 8-bit 4:2:2 | `uyvy422`, `yuyv422` (opaque) | an NDI sender without alpha |

A file in a layout outside them still plays, through the fallback chain: swscale converts each
frame to RGBA on the CPU and FFmpeg's `hwupload_cuda` sends it (the one place the mixer uses
`hwupload`: only for CPU-decoded alpha sources the kernel cannot read). That covers 16-bit RGBA
(16-bit PNG), gray with alpha,
planar GBRA (CineForm, UT Video), float (EXR, clamped to 0..1 as SDR) and paletted PNG. The chain is
chosen when the show is built, from the file's pixel format as `ffprobe` tells it; a file no probe
can read then (not there yet, no `ffprobe`) takes the fallback too. Such a source's frames are
straight RGBA (`alpha.mode: "premultiplied"` declares them premultiplied), they are never stored as
`yuva`, the build logs `alpha input <id>: pixel format <name> has no GPU conversion`, and
`mixer.alpha_status` reports it with `layout: "fallback"`. `host_to_cuda` itself never converts
on the CPU: given a layout it cannot read it stops with `alpha input <id>: pixel format <name> has no
alpha reader (supported families: ...)`, when the node is created if the decoder knows the format
by then.

An image sequence is a `path` with a printf pattern (`lower_%04d.png`, `bug_%d.tga`): FFmpeg's
`image2` demuxer reads the numbered pictures at the source's `fps` (the canvas rate by default),
and the source loops and is paced like a clip. Every picture is decoded, so a long full-frame PNG
sequence costs CPU like a clip does; a single picture is a still.

What the frames become is `canvas.alpha_layer`:

* `auto` (the default): `yuva` on a 10-bit canvas (P010, P210), `bgra` on an 8-bit one (NV12, NV16).
* `bgra`: 8-bit premultiplied BGRA, SDR graphics, which the compositors' packed path
  draws like a browser page. Alpha 0 stores zeros whatever colour the file keeps under it, so a
  filter that reads a transparent neighbour adds no fringe.
* `yuva`: the canvas's own storage and colour (NV12, NV16, P010 or P210; SDR, HLG or PQ) premultiplied
  over video black, with an alpha plane and a chroma alpha plane (`yuva_frame.hpp`). 4:4:4 graphics
  (ProRes 4444, PNG, TGA) are chroma-subsampled once, at source resolution, into the canvas's 4:2:x;
  an upscaled YUVA graphic is therefore softer in chroma than the same graphic drawn through `bgra`.
  Placed 1:1, such a source sits on the canvas's chroma grid (x even, and y on 4:2:0), as a flattened
  scene does: its chroma is never resampled by half a sample.

Why `auto` differs by depth: keyed 1:1 on a 10-bit canvas, `bgra`'s 8-bit premultiplied colour lands
up to 2.1 codes from the source picture (3.6 for a 12-bit ProRes 4444), while `yuva` keeps every
sample within one code of the nearest code to the float64 blend of the source on every canvas, as
`bgra` does on 8-bit canvases (`tests/cuda/test_alpha_key_accuracy.cu`). On an RTX 5080 at 1080p a
1:1 key costs about 0.03 ms either way (less as `yuva`); a turned key costs about 0.015 ms more as
`yuva`, and converting a frame into `yuva` about 12 us more than into `bgra` (more on PQ and HLG
canvases, whose conversion runs the transfer per pixel in `alpha_to_yuva_hdr`).
`canvas.alpha_layer: "bgra"` keeps the packed path for a 10-bit show that prefers that cost to the
accuracy. Thumbnail banks draw sources without blend, so as plain YUV either way.

Every alpha frame leaves its producer tagged premultiplied. A file whose colour is already
premultiplied (`alpha.mode: "premultiplied"`, or a frame tagged so) is not multiplied again;
untagged frames and NDI are taken as straight. `mixer.alpha {"source": id, "mode": "straight" |
"premultiplied" | "auto"}` (REST: `PUT /mixer/alpha/{source}`) switches that live, from the next frame, for a graphic whose edges look
wrong; it is not saved, and a source on the fallback chain has only its declared mode. `mixer.alpha_status` (REST: `GET /mixer/alpha`) lists the alpha sources with their decoder's pixel
format, storage, mode and the last frame's copy, upload and conversion times.

A still (`alpha.still`, by default any `.png`, `.tga`, `.tif`, `.webp`... file) is read, decoded
and uploaded once; `repeat_last_frame` then sends the same GPU buffer at the canvas rate, so a
consumer sees an unchanged frame. Every browser page keeps its alpha as well, and its items blend
it by default; an item with `"blend": false` draws the page opaque, black where it is transparent.

### Key and fill pairs

`"alpha": {"layout": "key_fill", "key": "<path>"}` makes one alpha source of two video files: the
source's `path` is the fill, and the luma of the `key` file is its alpha. Neither file has alpha, so
a GPU decodes both, like any opaque clip (two decoder sessions, counted in `settings.decode` and not in
its `cpu_decode`): there is no CPU decode and no upload. [`cuda_alpha_layer`](NODES.md#cuda_alpha_layer)
reads the two decoded frames where they are and one pass of the same kernel writes the alpha layer
a file with alpha of its own becomes (`canvas.alpha_layer`, `bgra` or `yuva`), so everything
downstream treats the pair as any other alpha source.

The key must not slide against its fill, by even one frame. Both chains are therefore paced in one
`realtime` team of their own, so the two frames of one instant leave with one timestamp, and only
the fill's pacing re-derives the team's clock after a jump (the key's is `master: false`). The node
pairs a fill frame with the key frame whose timestamp is within 4 ms of its own (`alpha.pairing`
`pts`, the default) and with no other: a frame whose partner never comes is dropped and counted,
never shown with a neighbour's key. `alpha.pairing` `latest` takes the newest key frame not later
than the fill's instead; it is meant for feeds whose timestamps do not match, and files should
keep `pts`. The key's luma is read as limited range (16 clear, 235 opaque at 8 bits) unless
`alpha.key_range` is `full`, and `alpha.mode` `premultiplied` declares a shaped fill, which is not
multiplied by its key again.

Limits: two `video` files of one picture size, decoded with `decode_storage` `cuda`. A pair of NDI
or MXL feeds and an image sequence are refused when the show file is read; a key of another size
than its fill stops the source when its first frames arrive, with an error naming both sizes.
`mixer.alpha_status` reports a pair with `layout: "key_fill"`, and its row also carries `key_format`
and `pairing`, the node's counters (`paired`, `dropped_fill`, `dropped_key`...).

## MXL sources and outputs

[MXL](https://github.com/dmf-mxl/mxl) flows carry uncompressed v210 (10-bit 4:2:2) video in
shared memory; libmxl reads them and FFmpeg's `mxl` muxer writes them. Audio flows are not used.

A source `{"kind": "mxl", "url": <domain directory>, "flow": <video flow id>, "width", "height"}`
with a colour contract (`color` or the four tags; the grains carry none) is read by one
`raw_video_file_cuda` node (`url: mxl://<url>?id=<flow>`, `pixel_format: v210`): it copies each grain
once, out of the flow's ring into page-locked memory, the device takes it from there and unpacks it
into `storage`, and `realtime` puts the frame on the host clock. CUDA does not register the ring's
read-only shared mapping, so that one copy is the least a grain costs. All the readers of a process
share one libmxl instance per domain. `canvas.mxl_reader: "demuxer"` is the earlier chain, kept to
fall back on and to compare with: the live `input` node opens the same URL with FFmpeg's `mxl` demuxer,
`dec_video` takes each grain as gray rows of the v210 stride and
`hwupload_cuda=v210_width=<width>:v210_format=<storage>` unpacks it, which copies each grain twice on
the CPU (into a packet, then into the filter's staging memory). A v210 file is read by that chain.
Only progressive flows are read: an interlaced flow has a grain per field, and is refused.
The unpack writes the canvas's storage itself (NV12, P010 or P210, one kernel pass and no
colour node) when the source's colour is the canvas's and no transform, source filter or `process_source`
hook reads the frames first; otherwise it writes P210, every 10-bit 4:2:2 sample, for that reader or the
colour conversion.
It takes `transform` and `filter` like the other raw kinds. The reader starts at the newest grain
and returns to it when it falls out of the ring, whose `history_duration` therefore bounds how far
behind the writer a stalled source can run. The native reader's pictures are released 40 ms after
their grains' times on the flow's clock (TAI; `realtime`'s `tai_delay`), whenever they arrive, so
every source of a writer that commits on that clock keeps the same output tick through stalls and
restarts. The demuxer's timestamps run on across grains it left out: its pictures are held a frame
after the first one's arrival instead, and a stall shorter than a resync leaves that source late, in
repeat and drop pairs. It is also the reader for a writer whose grain indices do not follow TAI. A reader whose writer stalls waits for it, and the
compositor repeats the source's last frame meanwhile. When the writer recreates the flow, the reading
node restarts the source's group (`auto_restart: group`); an `assume_video_format` with `ignore_eof`
before the source's fan-out keeps that restart's EOF from ending the program. A grain the writer
overwrites while the native reader copies it is dropped (the node's `stats` count these as `lapped`,
its returns to the newest grain as `resets`); the demuxer does not check, and copies its grains too
(inputs.py `MXL_READER_OPTIONS` says why its zero-copy stays off).

A rendition `{"target": "mxl", "url": <domain directory>, "flow": <video flow id>}` publishes the
program as that video flow. `width`, `height`, `fps`, `color` and `tonemap` work as for any
rendition (colour defaults to the canvas's); the frames are converted to P210, `force_fps` fixes
the flow's rate and `cuda_to_v210` packs each into a grain without NVENC, so `codec`,
`bitrate_kbps`, `preset`, `profile`, `port` and `audio_port` do not apply. An AUX bus's one
rendition may be an MXL target instead of Janus: SDR like every bus, with no web preview.

```json
"sources": [{"id": "cam1", "kind": "mxl", "url": "/dev/shm/mxl",
             "flow": "5fbec3b1-1b0f-417d-9059-8b94a47197ed", "width": 1920, "height": 1080, "color": "sdr"}],
"renditions": [{"id": "pgm", "target": "mxl", "url": "/dev/shm/mxl",
                "flow": "b3bb5be7-9fe9-4324-a5bb-4c70e1084449"}]
```

The demo setup (`demos/mixer`) offers MXL as a source type on an image built `WITH_MXL=1`, for an
instance whose profile has `mxl_sources`: the eighth source count, one upload unit each beside the
raw NV12 and P010 files. Each MXL source has its own generated clip, a loop of packed v210 pictures,
and its own flow, written by `demos/mixer/mxl_writers.py`: one process for all flows, which maps the
loops and at every grain of the MXL clock copies each flow's next picture into its ring through
libmxl. Like a producer outside the mixer it uses no GPU: each picture goes from the page cache
into the flow in one copy, all flows on one thread, so the copies of all flows have to fit in a
grain period (a late grain is written as soon as it can be; a writer further behind than a flow's
ring holds skips to the clock and leaves a hole, which the mixer's reader passes over). A loop is `generation.seconds` long, 5.5 MB a 1080p
picture: 332 MB of disk and page cache per source for 2 s at 30 fps, twice that at 60 fps.
The writer is a process beside the mixer, which the setup runtime starts
before the mixer and stops after it; an Apply restarts both, and a writer that exits on its own
(it does when a flow cannot be written) is started again.

## Input CPU and scheduling

The config-driven mixer defaults to `canvas.input_routing: "input"`: the input node
(`input` for a live feed, `input_rec` for playback) routes packets straight to decoder edges, eliminating a separate demux node,
thread and intermediate packet queue per source. For `input_rec` it requests `frame_metadata: []`
because its input chain does not consume those dictionary entries. Shared input
helpers keep the older metadata and demux defaults for other applications;
speed control and synchronized replay consumers may still require `frame_ts`.
This selects `input_rec` dictionary entries, not colour tags, HDR side data or
the capture identities used to count source delivery.

NVDEC input chains set libavcodec `threads=1` to avoid automatic frame-thread pools. The pinned
FFmpeg 9 series also skips HEVC software-table clears when hardware decoding;
that patch leaves software decoding unchanged. `decoded_frames_ahead` bounds the
queue before pacing, while `extra_hw_frames` supplies decoder surface headroom.
They are separate limits: reducing the latter too far can exhaust decode surfaces.

### CUarray decoder pools and real feeds

A CUarray decoder (`decode_storage: "cuarray"`, flags `unsafe_output` and, on the
`deps/ffmpeg/9` series since #53, `extra_hw_frames_only+private_stream`) gets one fixed
pool of NVDEC surfaces, which are also its output frames. FFmpeg sizes it from the
stream's own headers (`pyplumber.mixer.config.nvdec_pool_surfaces`):

    pool = codec surfaces + 5 working surfaces + extra_hw_frames
    H.264: codec surfaces = max_num_ref_frames + reorder depth
           (VUI max_num_reorder_frames; without bitstream_restriction libavcodec takes the
           level's MaxDpbMbs over the picture's macroblocks: 4 at 1080p for levels 4.0-4.2,
           13 at 5.0, 15 at 5.1/5.2, and 0 for an intra-only stream)
    HEVC:  codec surfaces = sps_max_dec_pic_buffering_minus1 + 2
    AV1 16, VP9 8, MPEG-2 2 (fixed)

NVDEC registers 32 surfaces at most, so a pool above 32 fails at decoder open with
`Requested CUarray pool needs N surfaces, maximum is 32` and
`Failed setup for format cuarray`; the source then decodes nothing (every packet is a
decode error, the node ends after 200 of them) and the show goes on without it. The
decoders' `decoder pool N surfaces` log and the `decoder_pool_budget_mib` ledger count
`N = pool - 3`: FFmpeg's three base work surfaces are added after that query. At 1080p a
surface is 3.0 MiB (NV12) or 6.0 MiB (P010); at 2160p 12 MiB or 24 MiB.

With the L4 profile's `extra_hw_frames: 12`, 15 codec surfaces are the most a stream may
claim: HEVC up to `sps_max_dec_pic_buffering_minus1` 13; H.264 references plus reorder up
to 15, so 16 references open only with reorder 0 and `extra_hw_frames` 11 or less, a
1080p stream without VUI opens with up to 11 references at levels 4.0-4.2 (reorder 4) and
2 at level 5.0 (reorder 13), and one at level 5.1/5.2 (reorder 15) not at all; with
`extra_hw_frames` 0 the latter opens with up to 12 references. The largest HEVC DPB
(minus1 15) needs `extra_hw_frames` 10 or less; a 16-reference H.264 stream without VUI at
level 5.1 (31 codec surfaces) never opens. `extra_hw_frames` is accepted up to 27 for that
reason. NVDEC decodes 8-bit 4:2:0 H.264 only: High 10 and High 4:2:2 streams fail the same
hwaccel setup and are refused the same way.

When a decode finds no free surface (`No decoder surfaces left`) the picture is lost.
H.264 conceals the gap with its previous reference (the hardware DPB entry points at that
surface) and keeps showing pictures, drifting until the next IDR; HEVC refuses every
picture that references the lost one (`Error constructing the frame RPS`) until the next
IRAP, so the source freezes for the rest of its GOP, and a GOP longer than 200 pictures
ends the decoder node. The surface gate (`extra_hw_frames` + 1 held frames) keeps the
mixer from getting there.

The gate is also the decoders' pacing whenever it closes, which shows in CPU load: with too
few extra surfaces each decoder waits until a compositor retires one of its frames, and the
compositors retire them at the frame tick, so every such decoder wakes in the same few
milliseconds of each frame. On the 192-source L4 demo (105 HEVC CUarray sources, 1080p30,
12 vCPU) `extra_hw_frames` 4 woke each decoder 4.4 times a frame and the 1-minute load
average swung 6-15 (mean 8.6, CPU pressure 12%); 12, the L4 profile's value, wakes each 1.2
times a frame at its own source's phase (mean 6.7, steady peaks under 10, pressure 9%) for
3.8 GB more VRAM (19.4 of the L4's 23 GB in use). Size it so the gate stays open in steady state: the decoders' log
counts each closing (`decoder resumed after N ms (M pauses so far)`).

Interlaced sources: NVDEC never deinterlaces on this path (`vpp.progressive_frame = 1`,
no CUarray deinterlacer exists, `bwdif_cuda`/`yadif_cuda` read linear CUDA frames only).
An H.264 field-coded or MBAFF stream comes out as weaved frames flagged interlaced, which
the compositor would show with combing on motion; declare the source `deinterlace: true`
with `decoded_format`, which decodes it on linear CUDA and runs `bwdif_cuda` as its source
filter. HEVC field-coded streams (`field_seq_flag`) arrive as half-height field pictures
at field rate and are not handled; convert them upstream. What the array holds for a field
picture is hardware behaviour a GPU test must confirm (`tests/cuda/nvdec/live_feeds.py
--interlaced <sample>`).

A decoder that does run out of surfaces (an output stalled long enough to hold more frames than
the pool spares) costs that one source pictures and nothing else: the decoder keeps its packet
until a consumer releases a frame, and the compositors repeat the source's last picture
meanwhile (`Playout` repeats a held frame while an input gives nothing). The decoder counts the
episode in its `status` object, and every compositor's `status` and `mixer.status` carry the
show's totals under `decoders` (`surface_exhausted_now`, `degraded_now`, `surface_repeats`). The
operator page's LAT tip shows the pictures repeated that way in the last ten minutes as
"Surface repeats", with the sources short of surfaces now. A raw source short of device frames waits
the same way, repeating its last picture, and counts it in `stats`.

Sources come and go while the show runs. A compositor told `release_input` lets go of that
source's frames and no tick waits for it, nor for its first frame when it comes back: it shows
from that frame's own tick on. A decoder destroyed while the show runs would stall every thread
using the device (its module and surfaces are destroyed under the driver lock); with `park` the
decoder node keeps the session and pool alive in an instance-wide lot instead, bounded by
`park_limit` and the pool budget, and a compositor frees one at a time on `free_parked_decoder`.
The next source of that format takes the parked decoder over, so changing sources of one format
creates and destroys nothing, and a show that shrinks keeps what it ran; decoders are only freed
when sources of another format leave more than `park_limit` behind, or for the pool budget.
See `dec_video` in [NODES.md](NODES.md).

`mixer.input {"source", "op", "url"?}` does this for a source the show declares
(`pyplumber/mixer/input_slots.py`); `mixer.input_status` lists every source with its `state`
(`on` or `stopped`), the `url` it reads and the `ops` it takes.

- `stop`: its group stops, then the scene slots, every AUX bus and every flattened scene drawing
  now are told `release_input`. The keyer has no such input: it never waits for a key's source,
  and a stopped one holds its last picture.
- `start`: the group starts again; also a source whose group did not start with the show.
- `swap`: the input node reads `url` instead, from the start (the group restarts; a stopped
  source keeps it for its next start). `url` must be the absolute path of an existing file of
  the source's own format: for `video`, the codec, size, decoded pixel format and transfer of the
  file it plays (ffprobe; a still for a still), and an audio stream with `has_audio`; for
  `nv12`, `p010` and `v210`, whole pictures of its declared size. The control port sets any node
  parameter already (`node.param.set`); this command adds no other reach.
- Each stops, starts or restarts the whole group, decoder included: stopping the input node alone
  leaves queued packets and decoded frames still coming after the compositors let go, and an open
  decoder would read the next file with the old one's H.264/HEVC parameter sets (MP4/MOV
  extradata). With `decoder_park_limit` the restarted group takes its parked decoder over.

Browser pages and flattened scenes take none of these: a page is painted by the capture service,
and a restarted import shows a static page only once it reloads there; a flattened scene is
switched with `mixer.flatten`. NDI and MXL feeds, CUDA IPC sources, key and fill pairs (two files)
and image sequences stop and start but do not swap. Routed sources (`mixer.routed_source`, the
CLI's `--input` shows) are no slots: the command exists in shows built from a config.

The `nvidia_l4_cuarray` profile selects `source_fan_out: "event_loop"`,
`decoded_frames_ahead: 1`, and 16 ms Program/AUX input polling. Fan-out then runs
on the source's pacing loop instead of a dedicated thread. Its nonblocking node
requires `drop: true`: a full destination loses that destination's frame rather
than blocking the shared loop. Coalesced edge signals and event-loop registrations
reduce redundant wake-ups; compositor polling reduces scans between deadlines.
These changes do not remove decoder threads or relax frame deadlines. Generic
configuration still defaults to threaded fan-out and event-driven input waits.

For raw loops the L4 profile selects `resident` uploads and ten device frames per
source. Resident mode avoids repeated host reads, retains page-locked host memory,
and still uploads every displayed frame. Treat these as workload settings:
qualify transitions, source repeats/skips and GPU waits alongside CPU savings.

## Shared GUI and setup

Run `python -m pyplumber.mixer.gui --port 7777`: `/` controls the mixer and
`/wall` shows its outputs. Both use `pyplumber/mixer/gui/assets/`; neither needs
`demos/`. `--preview-base /preview/` supports a reverse-proxied Janus player.
The optional terminal client is `python -m pyplumber.mixer.gui.tui`.
The server has no authentication and listens on `--bind` (default `0.0.0.0`);
restrict access in the deployment. It refuses other sites' pages: POSTs and the
lever WebSocket check the Origin, and `/api/command` takes JSON only.

Embed the same server in another application:

```python
from pyplumber.mixer.gui import MixerBridge, serve

server = serve(MixerBridge("127.0.0.1", 7777, "mixer"), "127.0.0.1", 7681)
try:
    server.serve_forever()
finally:
    server.server_close()
```

Pass `setup=` to `serve` for application-owned setup. It supplies `status()`,
`apply(settings)`, `remember_aux(bus, fields)` and `page()` (HTML bytes).
Status includes `phase`, `message` and a monotonically increasing `revision`.
The `SetupController` protocol documents this interface; inheritance is not
required. The shared HTTP layer passes the application's settings object to
`apply` without interpreting its input types. Keep input discovery, credentials
and preparation in the consuming application.

GPU/NVENC and host monitoring are also usable without the server:

```python
from pyplumber.mixer.gui import GpuStats, HostStats, MixerBridge, serve

gpu = GpuStats()  # reuse one sampler across viewers/servers
host = HostStats(mixer_pid=lambda: application.mixer_pid())
host.start()
server = serve(MixerBridge("127.0.0.1", 7777, "mixer"), "127.0.0.1", 7681,
               setup=application.setup, gpu=gpu, host_stats=host)
```

The application owns these samplers. `HostStats.sample()` can instead be called
by an existing one-second scheduler. `GpuStats.snapshot()` keeps the existing
bounded sampling and caching; its NVENC session count, FPS and megapixels/second
fields are unchanged. `gpu=` also accepts a provider implementing
`GpuTelemetry.snapshot()`, for example a shared remote-host sampler.
An embedded caller owns server startup/shutdown as in the example above.

`gui.setup_runtime.SetupRuntime` provides process restart/rollback, browser
recovery and AUX persistence. Override `make_recipe`, `plan`, `prepare` and
`page`; pass `mixer_command=` to launch your application's module. Its process
can use `pyplumber.mixer.run_application(app)` for startup notification,
heartbeat, failure reporting and clean shutdown.
For CLI integration, `gui.web.main(configure=..., setup_factory=...)` handles
server startup, monitoring and shutdown; the factory receives parsed args and
the control bridge.
That CLI-managed setup also supplies `resume()`, `close()` and `process` (a
running process with a `pid`, or `None`). Embedding with `serve()` does not
require those lifecycle methods.

Custom setup pages can load `/setup.js`: `MixerSetup.canvasControls` takes
application-provided choices; `MixerSetup.encodeRow` renders codec, preset and
bitrate controls from NVENC limits. Synthetic source allocation, generated
SDR/HDR media and measured demo presets stay in `demos/mixer/`.
For a separate mixer product, reuse `/setup.js` and its NVENC encoding controls
unchanged, supply your own input controls from `SetupController.page()`, and
translate those settings into a mixer configuration in your setup implementation.
The control page, output wall and telemetry do not depend on the demo's inputs.

Python boundaries are `gui.bridge` (AVP connection and command ordering),
`gui.telemetry` (GPU/NVENC and host sampling), `gui.priority` (optional Linux
thread priority), and `gui.web` (HTTP and CLI). Existing public imports from
`gui.web` remain available; new applications can use `pyplumber.mixer.gui`.

Programs other than the control page drive the mixer through the optional
[REST API](rest_api.md): `pyplumber.mixer.rest.mixer_router(bridge)` serves the
takes, keys (including placement and source swap), scene items, live scene edits,
alpha mode, AUX buses, sources and audio as typed, OpenAPI-described routes over the same
`MixerBridge`.

### Source repoint (`mixer.source.set`)

Change the URL and loop of an existing show source pad without tearing down the
mixer. The command stops the source's input group from its terminal nodes, waits,
clears the group's own queues (so a leftover EOS cannot end the chain or the
nodes behind the compositors), sets `url` / `loop` / `loop_continuous_ts` on the
input node, resets the source's realtime team when one is wired, resumes a pause
team when one is wired, and starts the group again.

```text
mixer.source.set {"mixer":"mixer","id":"<sourceId>","url":"…","loop":true}
```

The command answers with an error, and not with the new `url`, when the input
node did not take a parameter (the group is then started again with the
parameters it has) or when the group did not stop within 5 s (the source then
stays stopped until a `mixer.source.set` succeeds: its queues were not cleared,
so starting it could end the chain with the old stream's EOS). The start itself
is a request the engine carries out afterwards: a URL that cannot be opened shows
in the engine's log and the node state, not in this answer.

Address sources by show source id (resolved to `input_<index>` the way
`build_application` names them). Supported kinds are `video`, `ndi`, raw
(`v210` / `nv12` / `p010`) and `mxl`. Raw and MXL pads keep the width, height,
pixel format and colour they were built with: only the URL changes. An MXL URL
is `mxl://<domain>?id=<flow>` (absolute domain path and a video flow id) and
`loop` must be false. Browser and VMM pads answer with a clear error. REST:
`PUT /mixer/sources/{id}` with `{"url","loop"}`. A browser page uses
`mixer.browser.navigate` (below) instead.

`mixer.sources` lists every show pad in index order (`id`, `kind`, and `url` /
`loop` when known — from the input node's params or the show config for settable
kinds, and from navigate tracking for browsers). REST: `GET /mixer/sources`.

The URL is opened by the engine, on its host: a file there, or an address that
host reaches. By default any URL is taken, as `node.param.set` on the control
port takes one. `MixerOptions.source_urls` limits what `mixer.source.set` and
`mixer.source.prepare` accept; set it when others than the host's operator can
send these commands, e.g. through the REST API. It is a list of:

* FFmpeg protocol names: `"srt"`, `"https"`, `"udp"`, `"mxl"`. `"file"` allows
  every file. The name is the URL's whole scheme, so `"https"` does not allow
  `crypto+https://…`, and `concat:` or `subfile,…:` need their own entry.
* absolute directories: `"/media/clips"` allows the files below it, given as a
  path or as `file:<path>`. `..` and symbolic links are resolved first.

```python
MixerOptions(source_urls=("srt", "mxl", "/media/clips"))
```

An empty list allows nothing. A URL outside the list is refused before the
source is stopped. The rule is about the URL the request names: a playlist in
an allowed directory may still refer to files elsewhere. The control port
itself is not limited by it.

### Browser navigate (`mixer.browser.navigate` / `refresh`)

A browser source's page lives in the DMA-BUF browser service, not on an FFmpeg
input node. Changing it does not stop the mixer's input group:

```text
mixer.browser.navigate {"mixer":"mixer","id":"<sourceId>","url":"https://…"}
mixer.browser.refresh  {"mixer":"mixer","id":"<sourceId>"}
```

`navigate` loads the URL in the existing window (`POST /window/update`);
`refresh` reloads the current page (`POST /window/refresh`). The window id is
the show source id. Size stays as the show opened it. The commands are
registered only when the show has browser sources; otherwise the engine answers
unknown command (REST: 404 `not_available`). A non-browser id is refused.
REST: `POST /mixer/sources/{id}/navigate` with `{"url"}`, and
`POST /mixer/sources/{id}/refresh`.

### Playback control (`MixerOptions.playback_control`)

Opt in so the chain of each `video` source gets a `pause` node
(`input_<tag>_pause`), a realtime sync team (`input_<tag>_av_sync` even without
audio), `pass_on_seek: false` on the pause node, and `wallclock` / `frame_ts` on
decoded frames. That is what pause / seek / `resume … at` need; ordinary demos
leave the option off. An `ndi` source's chain stays as it is without the option:
it is read by the plain `input` node, which waits on no pause team and has no
position to seek to.
Studio and other playout callers set `MixerOptions(playback_control=True)`
instead of monkeypatching `build_input`.

### Playout (`mixer.source.prepare` / `media` / `resume_at`)

Need `playback_control` and a `video` source; an `ndi` source answers with an
error (it takes `mixer.source.set` only). They also need the control port
(`MixerOptions.remote_control_port`, set by default): pause and seek are sent
through it, because the retry below acts on the engine's refusal and the Python
binding only logs one. Address sources by show source id.

```text
mixer.source.prepare {"mixer":"mixer","id":"<sourceId>","url":"…","loop":false,"cue_in_ms":0}
mixer.source.media   {"mixer":"mixer","id":"<sourceId>","action":"play"|"pause"|"seek"|"stop"|"restart",…}
mixer.source.resume_at {"mixer":"mixer","id":"<sourceId>","at_ms":<wallclock_ms>}
```

`prepare` repoints like `source.set`, probes duration when ffprobe knows it, pauses on
the first frame, then seeks to `cue_in_ms` (the pause node holds that frame). `media`
drives play / pause / seek / stop / restart; pause and seek retry while the chain has
no frame yet (`Can not determine current time`). `resume_at` schedules
`resume <pause_team> at <at_ms>`. `at_ms` is on the engine's wallclock, in
milliseconds: the clock `mixer.status` reports as `now_pts_ms` (`GET
/mixer/status`), so a client reads it there and adds its lead time.

The engine does **not** report playhead position; a client keeps its own
estimate. REST: `POST /mixer/sources/{id}/prepare`, `/media`, `/resume_at`.

## Profiling

The engine marks its timeline with NVTX ([timeline.hpp](../src/timeline.hpp)). Without a
profiler a marker costs one pointer check. Nsight attaches at launch, so start the mixer under
[Nsight Systems](https://developer.nvidia.com/nsight-systems) and pick a delay that lands after
the show is steady:

```sh
nsys profile --delay=120 --duration=30 --kill=sigkill --sample=none --cpuctxsw=none \
    --trace=cuda,nvtx,nvvideo -o mixer -f true <mixer command>
```

Keep the trace short: on a 192-source show, OS runtime tracing and long captures did not finish
writing. Tracing also slows the show and stalls it for its first second, so read the times as
relative. [A 30 s trace of the L4 show](https://amagimedia.github.io/avplumber/demos/mixer/docs/nsight/)
shows what comes out.

- Each compositor thread shows `tick` (its payload is the output tick, so outputs line up on
  it) holding `gpu wait` (for the previous tick's draw, with `gpu_handoff`), `issue`,
  `put downstream` and `commit`, and `wait inputs` between ticks.
- Every skipped tick is a mark with its cause: the time taken, the draw, the wait downstream and
  for input, and the input that held it back.
- AUX buses and browser sources draw on named CUDA streams. Program shares the default stream.
- A take is a range from its start to Program changing, or to `take dropped`. Marks show
  `cut pressed`, `fade pressed`, `wipe pressed`, `lever <position>`, `preview`, `fade on air`,
  `wipe on air`, and key changes and keys following a take.
- A decoder marks `decoder paused`, `decoder resumed` and `decoder gate gave up`; a browser source
  marks each `browser frame <count>`, `dmabuf import` ranges and refused imports.

Profiling adds load, so read its numbers for causes, not capacity.

## Native code layout

| Module | Role |
|---|---|
| `src/mixer/orchestrator/MixerOrchestrator.hpp`, `core.cpp` | `MixerOrchestrator` core: node adapters, interruption/abort, status |
| `src/mixer/orchestrator/{scene,cut,fade,wipe}.cpp` | scene operations and one take kind per file |
| `src/mixer/routing.hpp` | state → router route tables and compositor layer arrays (pure) |
| `src/mixer/graph_ops.{hpp,cpp}` | node/edge lookups, deferred `setObject`, readiness polls |
| `src/nodes/mixer_selector.cpp` | commits immediate takes on input frames; advances fades and wipes by media PTS |
| `src/mixer/MixerGraph.hpp` | weak graph handles resolved outside frame processing, avoiding shutdown lock inversion |
| `src/mixer/Playout.hpp` | clocked playout: per-input queues, deadlines, frame pick (unit-tested) |
| `src/mixer/primitives/` | headers with no graph or CUDA dependency: `TickGrid`, `Cadence`, `MonotonicClock`, `CutLatency`, `CutLatencyProbe`, `TraceRing`, `MixerState`, `TransitionGuard`, `PreviewFollow` (unit-tested where they carry logic), plus the compositor geometry headers below |
| `src/nodes/mixer_compositor.cpp`, `mixer_keyer.cpp` | mixer-owned compositor nodes: the clocked playout of the scene slots, wipe and AUX buses (`mixer_compositor`); the DSK (`mixer_keyer`) |
| `src/nodes/hwaccel/cuda_rect_compositor.hpp`, `cuda_rect_overlay.cpp` | the compositors' shared base (canvas, layers, control, drawing one frame); the generic unclocked `cuda_rect_overlay` |
| `src/nodes/mixer_pts_gate.cpp`, `mixer_pvw_follow.cpp` | mixer-owned nodes: the gate after each scene slot and before the outputs, which forwards frames in increasing pts order without blocking its producer; an AUX bus's composition writer, which draws its PVW cells on the bus frame the bus's `pvw_align` picks ([AUX bus follower](#aux-bus-follower)) |
| `src/nodes/hwaccel/cuda_rect_draw.{hpp,cpp}`, `cuda_rect_scale.cu` | kernel module, canvas clear, per-layer draw |
| `src/mixer/primitives/compositor_layers.hpp`, `pixel_layout.hpp`, `compositor_geometry.hpp` | layer parsing and draw-op resolution, format geometry, placement (pure; geometry and layout unit-tested) |

The video graph carries video frames only; audio follows video in the audio mixer
([mixer_audio_follow_video.md](mixer_audio_follow_video.md)). It has no VAD, speaker
selection, face tracking, or camera policy.

## Backend boundary and lifetime

Shared code owns scene geometry, color intent, routing, subscriptions and timing.
`pyplumber/mixer/backend.py` defines node/filter construction; `backends/cuda.py`
implements it. Native fade requests use `src/mixer/transition_control.hpp`, with
CUDA command translation in `src/mixer/backends/cuda/`. Registered CUDA nodes
and kernels remain under `src/nodes/hwaccel/`.

A future Vulkan backend belongs alongside those CUDA implementations. PGM, AUX
and wipes use the same backend; its hardware handles and synchronization stay
private. Device creation, input interop and encoders remain explicit integration
boundaries. CUDA is currently the only implemented backend.

The demo uses the instance-owned device name `mixer_gpu`. Names prefixed with
`@` are process-global and need host-managed teardown before GPU libraries exit;
they must not be introduced as a shortcut for sharing PGM/AUX resources.

## Downstream compatibility

Applications outside this repository use two mixer pieces directly rather than
`MixerGraphBuilder`: the compositor node `pyplumber.node.CudaRectOverlay`
(`cuda_rect_overlay`) and `pyplumber.mixer.dmabuf_inputs.dmabuf_cuda_input_nodes`.
Keep the node name, its Python import and parameters, and the helper's
signature and return structure stable. The compositor in particular keeps:

- unclocked composition: upstream owns pacing. The clocked modes are the
  mixer's own nodes, `mixer_compositor` (`fps`, `aux_mode`) and `mixer_keyer`
  (`clock_input`); `cuda_rect_overlay` rejects those parameters rather than
  silently dropping a caller's clock;
- per-frame `metadata_key` layers, including moving crops, contain and two-box
  layouts, with the existing source-index and z-order semantics;
- program metadata propagation with the program placed last in the input list
  but drawn first, beneath the browser overlay;
- premultiplied browser alpha, texture-backed inputs and browser surfaces
  shared across output aspects, without added copies or retained frames;
- acceptance of legacy parameters such as `scale=True`: ignored parameters do
  not become errors as incidental cleanup.

Builder-level tests do not cover these uses; check a change against the
downstream graph and layout contracts, including an unclocked metadata/alpha
case on the GPU.

Geometry on one stream (crop, scale, placement, choice of frames by rate) is the
node `cuda_transform`. Applications build its parameters with
`pyplumber.transform.transform_output` and `transform_params` instead of
writing the JSON, so the engine changes in one place; keep both signatures and
the emitted keys stable (`tests/test_transform_params.py` pins them). The demo
uses it for scaled renditions and for the sources of a large catalogue.
Scene geometry is rendered directly by the two compositors; source filters,
when needed, are fixed preprocessing before mixer fan-out.

## Graph

Each source supplies one CUDA video-frame edge. A source can either fan out to
the two mixer slots through `one_to_many`, or use `preheat_video_router` outputs
for a catalogue that exceeds the compositor input limit.

`one_to_many` takes `frame_color`, an object of colour fields it writes on every video frame it
hands out: `color_trc`, `color_primaries`, `colorspace`, `color_range` and `alpha_mode`
(`premultiplied` or `straight`), any subset, named as FFmpeg names them. `MixerGraphBuilder` sets it
for a source whose colour is declared and already matches the canvas, where the colour stage would
be a `setparams` filter and nothing else: the fan-out the source has anyway tags the frames, and the
source needs no filter graph and no thread for it. A source that declares no colour, or one that
needs converting, keeps its `mixer_color_<name>` filter.

```text
CUDA source frames
  -> source fanout (or catalogue router)
  -> mixer_compositor A / mixer_compositor B
  -> permanent transition_cuda
  -> mixer_selector
  -> NVENC
```

Each slot has its own layer rectangles because an outgoing scene and incoming
scene must remain live at the same time during a transition. Scene loads apply layout and input activation together on the compositor thread.
Each resulting frame carries the scene revision. The program selector commits a
cut on the first usable frame of that revision; fades and wipes progress by
frame PTS. There is no intentional take delay or separate transition scheduler.
A readiness timeout aborts failed takes while preserving the current program.

Takes are immediate. `start_pts_ms`, `switch_margin_ms`, the `timeline` graph
parameter and the `timeline.*` commands have been removed. Transition duration
still controls the length of a fade or wipe.

The unused `mixer.overlay.init` and `mixer.overlay` handover commands have also
been removed. Use the keyer through `mixer.dsk` for the application’s overlays.

`MixerGraphBuilder` returns the final video-frame edge. The application owns
input decode, output encoding/muxing, startup order, and shutdown.

## Preheating

Applications that need immediate transitions must preheat the complete path:

1. Start and pace all input groups; wait for input frames.
2. Start the catalogue router if used, then publish initial scene routes.
3. Start both compositors with the scaling kernel loaded and fixed output pools.
4. Temporarily feed both compositor outputs to `transition_cuda`, wait for a
   transition output frame, then restore steady routing.
5. Open the output gate for fresh frames, start the encoder/output group, wait
   for the show to be stable, release the held outputs and declare the graph
   ready.

Browser pages pause painting after their individual first usable frames arrive.
The mixer repeats those frames while output pools and encoders warm up, retires
unused imports, then resumes painting before checking stability. This bounds
capture churn while other inputs are still starting. Painting also resumes if
startup fails.

Going on air: every Janus output is built held (`output` `hold`): its chain
runs, so the encoder opens, and nothing is sent, so a deadline missed while the
show comes up is counted and never seen. Once the last bus encodes, the
application waits for `start_stable_sec` (`MixerOptions`, default 10;
`--start-stable-sec`) in which no compositor missed a deadline and every bus
and one program slot drew frames (a bus publishes its frame count every 60
frames, so a shorter window waits for that); a miss starts the window again.
Output drops are counted but do not restart it: while the GPU is time-shared
with the browser every bus drops a few frames a minute, and no start would
settle. After `start_stable_timeout_sec` (default 60;
`--start-stable-timeout-sec`) the show goes on air unsettled: a warning names
the compositor that kept counting or drew nothing. Either way, it resets every
compositor's counters and releases all outputs together on a key
frame, in that order, so what the counters say on air starts from zero and
nothing on air is reset away. `mixer.startup` answers with how it went:
`settled` (false after the timeout), `waited_sec`, `reason`, each compositor's
`counters` at the release and the `warm_up` totals the reset discarded. REST:
`GET /mixer/startup` (404 until the show is on air). Setup waits up to 180 s for
the mixer's startup: the preheat and this wait share that budget.

Sources feed the compositors directly after source normalization.
Their scene layers use `dst_x`, `dst_y`, `dst_w`, `dst_h`, optional `crop`, and
`fit` (`contain` or `stretch`). Dimensions and pitch are resolved from each
frame. Optional `source_canvas: {"w": 1920, "h": 1080}` preserves letterboxing
into that virtual source canvas without an intermediate GPU frame. Fixed
FFmpeg preprocessing graphs remain available in the application’s source configuration.
The builder’s `default_graph`, per-scene `graph`, native `cs_node_a`/`cs_node_b`
and `norm_ts` slot hooks have been removed. Scene layers carry explicit input
indices and omit unused sources; equal-z layers retain input-index order.
One routing calculation derives A/B source fan-out and router assignments for
preview, prewarm, completion and recovery.

There is no useful cold fallback for a low-latency production graph. The
generic demo fails startup when any required preheat stage times out.

## Transitions

The control protocol accepts JSON objects:

```text
mixer.preview {"mixer":"mixer","scene":"grid_4_page_0"}
mixer.cut {"mixer":"mixer","scene":"grid_4_page_0"}
mixer.fade {"mixer":"mixer","scene":"grid_4_page_0","duration_sec":0.5}
mixer.fade {"mixer":"mixer","scene":"grid_4_page_0","duration_sec":1,"color":"#000000"}
mixer.wipe {"mixer":"mixer","scene":"grid_4_page_0","wipe_file":"<path>/wipe.mov"}
mixer.lever {"mixer":"mixer","position":0.35,"duration_sec":0.5}
mixer.lever {"mixer":"mixer","position":0.35,"wipe_file":"<path>/wipe.mov","span_ms":16.7}
```

`mixer.wipe` accepts an optional `switch_at` fraction strictly between 0 and 1.
The background and associated keys switch together here. The default is 0.5.
For example, use 0.7 to switch on zero-based frame 42 of a 60-frame clip
playing at its native rate. This leaves the animation speed and duration unchanged.

`mixer.wipe` with the clip cache also accepts an optional `"hold": {"at": 0.35, "sec": 1.2}`.
The clip runs at its rate to progress `at` (the held frame's index over the clip's frame count),
stays on that frame for `sec`, then plays its exit; the take ends `sec` later than without it.
The clip player and the take follow one schedule, so the exit is never cut short, and the scene
switches at `switch_at` progress as usual. AUTO pressed again ignores a held wipe on air; a CUT
still completes it. Absent, null or `sec` 0: no hold. Decoding per take refuses a hold.
`mixer.status` shows `wipe_hold` while one is on air.

Cut, Fade and transparent media-file Wipe are supported. Fade uses the permanent
CUDA transition filter. The media wipe graph is predeclared. Decoding per take,
the orchestrator starts it on the selected clip and stops it after the wipe.
With the clip cache (`mixer.init` `wipe_cache_store` and `wipe_overlay`) the
player group runs for the life of the graph: the clip player and the wipe
compositor idle between wipes, and a take arms them in place (`scrub` on the
`clip_cache` node, a reset and `active_inputs` on the compositor), so a wipe
creates, starts or stops nothing. The clip follows the take's schedule as a
mix's alpha does: AUTO's from the clip's first tick over its `duration_sec`,
held and resumed by AUTO pressed again, the lever's as the lever moves it. A `load` on the `clip_cache` node ends on the
decode chain's end-of-stream marker (`realtime` `forward_eof`), never on
silence; its `status` names the clip still `loading`, and `forget` drops one.
`scrub` replays a cached clip at the frame a schedule (`start_ns`,
`duration_ns`, `floor_ns`, `ceiling_ns`: the lever's ramp on the output clock)
shows on each tick, holding either end until `stop`; sent without `path` it
changes the schedule from its `floor_ns` on, earlier ticks keeping the one they
had. It pushes each tick `scrub_delay_ms` (default 0; the mixer's graph sets the
wipe compositor's `latency_ms` less one frame) after the tick begins, so the
lever's wipe reaches the picture as soon as its mix would; `status` reports
the clip's `length_ns`, `scrub` and `scrub_late`, the ticks it pushed too late
and skipped.

There is one transition, and a take pressed while it is on air acts on it, as
the CUT and AUTO buttons of a vision switcher's M/E do (Grass Valley Kayenne
behaviour); nothing is captured or frozen:

| Take while a transition is on air | Result |
|---|---|
| `mixer.cut` | completes it at the next frame boundary: the preset's next ready frame goes to program; until then an AUTO for its scene is ignored |
| `mixer.fade` (or `mixer.wipe`) for the scene of a crossfade, or of a wipe of the clip cache, on air | pauses it at its position (a wipe's clip on its frame), both sources moving; the next one resumes it from there |
| `mixer.fade` or `mixer.wipe` for the scene of the lever's take on air | runs it on from where the lever has it, at AUTO's rate (a wipe's: its clip's own) |
| `mixer.fade` for the scene of a wipe decoded per take on air | ignored; the wipe runs to its end |
| any take, or `mixer.preview`, with another scene | replaces the preset picture under the running transition (as a preset-bus selection does), which then ends on that scene; a cut completes at once |
| `mixer.interrupt` | cuts back to the program as it was before the transition |

A take while a cut or transition is only being prepared, nothing of it on air
yet, replaces it. `mixer.status` reports `transition_on_air`,
`transition_paused`, `transition_manual`, `transition_progress` (at the newest
program frame), `transition_duration_ms` and the `lever`.

`mixer.lever` is a switcher's lever arm (T-bar) as a fader position in [0, 1],
for a panel, a MIDI fader or the operator page (`/api/command` `lever`). From
the end the lever rests at it starts a mix to Preview, held at the lever's
progress with the same clamp a pause uses; the other end completes it and is
where the next one starts; back at its start the mix is cancelled with Program
and Preview unchanged. `duration_sec`, `curve` and `color` are the mix's, for
AUTO: a fade take for the same Preview runs the lever's mix on from where the
lever left it, and a cut completes it. While an AUTO, a cut or a wipe is on air
the lever does nothing; a transition that ended away from the lever's far end
leaves it inactive until it is brought to one of its ends, which becomes its
start (`src/mixer/primitives/Lever.hpp`).

With a `wipe_file` (a clip of the clip cache whose `wipe_cache` entry is
`complete`; null or `""` mixes) the lever's take is a wipe of that clip instead:
the clip's frame follows the lever forward and back (from the first position,
below the clip's half until its overlay is on air), the background is Preview
past the clip's half and Program before it, both ways, and AUTO runs it on at
the clip's own rate (`transition_duration_ms` is the clip's length).
`duration_sec`, `curve` and `color` are then ignored; decoding per take, the
lever does not wipe, and a clip the cache does not hold is one error, the
Preview kept. Each position moves the picture over `span_ms` (one frame to
200 ms) when the controller sends it (the bridge's jitter pacing), else over the
time since the previous position, one frame to 100 ms. An end is reached on the picture: the take
completes or cancels on the program frame where the lever's ramp gets there,
and positions arriving meanwhile only move the lever, so a late or repeated one
never undoes that end; a take the lever ended leaves it engaged at that end,
and a lever moved off it meanwhile starts the next take from there as it lands.
The operator page's bridge sends the lever on a control connection of its own,
never replaces an end position waiting to be sent but with the same end, and turns the page's `t_ms`
(when it sampled the position) into `span_ms`, so positions delayed unevenly by
the network land at the operator's own spacing.

The keys selected for the next transition (the keyer's `prepare_inputs`)
follow the background take's own clock, which the orchestrator publishes for
the keyer (`TakeClock`): they mix, hold, follow the lever, cut with a cut and
switch at a wipe clip's cut point (with the lever's wipe, both ways where its
background does), and a cancelled take returns them to their state. Pausing re-sends only the filter's alpha with a clamped
clock, so it costs nothing on the GPU. A replaced preset that never renders
ends the transition through the take deadline, back to the program.

A fade with `"color"` (opaque RGB such as `"#000000"`, in libavutil colour
syntax) is a dip: program fades to that colour over the first half and the
colour fades to the new scene over the second. Between them the colour holds
alone for one frame period, so a frame shows it at any rate and start phase;
the halves share the rest of the duration. The `curve` shapes each half. The
colour is converted once per take for the canvas (`mixer.init` `"color"`:
`sdr`, `hlg` or `pq`, default `sdr`) with the compositor's RGB-graphics
maths, so it is never raw RGB in YUV planes: black is
Y 16 and white Y 235 (8-bit SDR), and on HLG white is graphics white (203 nits,
75% signal), not peak. The same `transition_cuda` pass does the dip, reading
only the picture still visible (none during the hold), so a dip costs no more
than a crossfade: two launches per frame, no extra buffers or passes, and
nothing while no transition runs. Readiness, timing, interruption and cleanup
are the crossfade's; a paused dip holds the picture it had reached, which at
the midpoint is the solid colour.

After a completed take the preview is the scene that left program (OBS's
"Swap Preview/Program Scenes After Transitioning", always on; a failed take,
or one dropped by `mixer.interrupt`, clears the preview instead, while a take
that replaces a pending one leaves the preview as it is until its own switch,
so an aux bus's PVW cells do not blank between takes). The swapped preview
is only shown: the slot it came from has its sources routed away, so
`mixer.status` distinguishes `pvw_scene`, what the
operator and the AUX buses see, from `pvw_slot_scene`, what is loaded in
the PVW slot (`""` while cold). A cut reuses the slot only for `pvw_slot_scene`;
any other scene, a swapped preview or `mixer.init`'s `initial_pvw_scene`
(published to the followers, not loaded) included, is loaded first, warm when it is in `mixer.prewarm`.
An AUX bus shows each preview change as described in
[AUX bus follower](#aux-bus-follower).

`mixer.status <name>` returns the current PGM/PVW scene and transition state,
and under `playout` each slot’s (`A`, `B`) node name in `compositor` and its
running `frames`, `repeats` and `missed_deadlines` counters, published every 60 output frames. When `mixer.init`
names a `wipe_cache_store`, `wipe_cache` holds that clip cache's `bytes`,
`budget` (`fixed`, or `library`: no fixed budget), `budget_bytes` (null under `library`),
`headroom_bytes` (the free device memory every new allocation must leave) and `clips`
(`path`, `frames`, `bytes`, `complete`).
`mixer.scenes <name>` lists registered scenes.

The application exposes `node.object.get mixer_delivery per_source` for source
quality on the **keyed program output**, after normalization to the canvas frame
rate so inserted repeats count too. It follows capture identities through
retiming, held copies, compositing and both sides of a fade. `repeats`
counts reuse beyond the source's native frame period; `dropped` counts capture
IDs skipped while continuously on air. Aliases count once. Prewarm, off-air gaps
and queue cleanup do not count. A producer restart establishes a new baseline.
Browser wire IDs preserve known Chromium capture gaps and locally discarded paints,
including those rejected by the sender's in-flight limit.
For a source faster than the output, only skips beyond the normal rate-conversion
allowance count; capture IDs alone cannot distinguish losses within that allowance
from intentional sampling. Matching capture and output rates have no such allowance.
The UI uses these counters, never the compositors' queue diagnostics. They measure
source selection before encoding, not packet loss or playback at a remote viewer.
For frame-by-frame diagnosis, set `mixer_delivery`'s `trace_source` object to a
source ID, then read `trace`. It retains the last 256 program timestamps and
capture identities for that source, without retaining pixel buffers. Set
`trace_source` to an empty string to disable tracing and clear the history.

Browser sources default to `capture_cadence: "continuous"`. Declare
`"on_change"` for intentional static pages: reused captures then appear only as
`static_holds`, while skipped new captures still count. NDI sources default to
`"on_change"`: NDI is variable-rate, and a graphics sender sends nothing while
its picture stands still, so the picture Program holds then is the source's, not
a Program repeat. Declare `"continuous"` on an NDI camera whose stalls should
count as repeats. An on-change source keeps its native period, so a faster
source's rate conversion is still no loss, and after a hold at most one output
tick's worth of captures may be skipped without counting. The mixer never infers
a static page from a stopped producer. The demo generator declares its static
preset automatically. The CUDA transition filter needs the source-metadata
patch in the bundled FFmpeg series to preserve both inputs' identities.


The alpha media path decodes the wipe in software and uploads it to the mixer
CUDA device. This is separate from the GPU-native program video path. Alpha
sources and wipe clips in WebM decode VP8 and VP9 with libvpx (`libvpx`,
`libvpx-vp9`): their alpha is a second stream in Matroska BlockAdditional, which
FFmpeg's native decoders and NVDEC drop. The mixer image's FFmpeg has libvpx; with
an FFmpeg without it such a source fails to open (`unknown codec: libvpx-vp9`)
instead of playing opaque.

## Flattened scenes

A scene with `"flatten": true` (`demos/mixer/docs/config.md`, "Flattened scenes (combos)") is
rendered by a compositor of its own, `mixer_flat_<scene>`: a `mixer_compositor` with
`flatten: true`. It is an AUX bus in everything but its canvas: its own CUDA stream, inputs
subscribed to the members' fan-outs (it never holds a source back), a staged `composition`, an
output that drops rather than waits. Its frames go to `otm_<scene>` like any source's, so the
scene slots, the keyer and the AUX buses read a flattened scene as they read a camera.

**The frame** is the mixer's alpha layer (`src/nodes/hwaccel/yuva_frame.hpp`): the canvas's own
semiplanar format and colour, premultiplied over video black, with an alpha plane per luma sample
(A, `data[2]`) and one per chroma pair (Ac, `data[3]`). A consumer blends it with one multiply-add
per sample and no colour maths: the packed sources inside were converted once, in the flatten
pass. Ac is not the mean of A: where two layers overlap inside one chroma block, the coverage the
chroma pass compounded differs from the mean of the luma alphas, and keying the scene would tint
that block. With Ac, keying a flattened scene equals keying its items one by one up to rounding:
at most one code where at most one soft layer covers a sample, at most three where more stack
(`tests/cuda/test_rect_flatten.cu`).

**Its own size.** The canvas is the scene's `size`, or the even rectangle of the program canvas
that holds its items. The pass writes only the tiles its layers reach, in one launch over the canvas
(`CudaRectDraw::drawFlatten`, `AvpRectAlphaOut::keep`), and names the rectangles they cover, merged
so that none overlap, in the frame's `avp.alpha.rects`; a consumer that places the frame unscaled
draws only those (`splitAlphaLayers`). A buffer remembers the rectangle of each layer it was last
drawn with, and only those no layer covers any more are cleared before it is reused
(`yuva_pool.hpp`).

**On demand.** A flatten node draws while something takes its frames: it watches the subscriptions
of its consumers (the keyer, AUX and thumbnail buses, other flattened scenes) and the slots' demand,
a subscription the orchestrator switches with the scene routes (`slotDemandName`). With none
enabled its ticks pass with no draw, no frame and no buffer; the playout goes on, so the first tick
somebody asks for is drawn from current member frames. The keyer takes a flattened scene's frames
only while a key of it shows, fades or waits for the next take (`demand_inputs`); a key that only
names it costs nothing. A key switched on from idle can miss the one program frame its flatten
node needs to start; `"pin": "hot"` on the scene draws it every tick instead. A flattened scene
that a scene of the show draws as an item is also drawn every tick (`state: "always"`): the first
program scene's routes are set before the orchestrator publishes any. The
keyer keeps the frames of a scene drawn every tick subscribed and held while its key is off, as
for any other source, so that key cuts on with the next program frame.

**Unchanged frames.** A tick whose layers and member pictures are those of the frame last handed
on hands that frame on again, restamped, and draws nothing (`unchangedOutput`; `reused` in
`mixer.flat_status`). A picture is the same when it is the same buffer, held since
(`held_picture.hpp`): a still repeated at the canvas rate, a clip that stands, a page that did not
repaint. A combo of stills therefore costs one draw and then only its key's blend, and the keyer
keeps the occupancy it reduced from a picture for as long as that picture stays.

**Timing.** Every compositor shares one tick grid. The flatten node draws tick N at
`time(N) + latency - lead`, the slots at `time(N) + latency`; `lead` is half a frame,
between 4 and 20 ms (`flatten.lead_ms`: 20 ms at 25 fps, 10 at 50, 8.3 at 60). Its frame, stamped
tick N, is therefore in the consumers' queues before they draw tick N: a flattened scene adds no
frame of latency. What it costs is slack: a member's frame has `lead` less time to arrive, and one
that arrives in that window is repeated in the flattened scene where an inline layer would show
it. With the default playout latency a member keeps a frame or more: a frame is stamped at most
half a frame after its tick, and the node draws that tick a frame after that at 25 and 30 fps, two
frames at 50 and 60. A shorter `canvas.latency_ms` shortens the lead to what leaves the node one
frame of buffer, down to a quarter of a frame (4 to 10 ms).
The lead is host time. The keyer never waits for a key, so when the host wakes the flatten node's
thread later than the lead, that program frame is keyed with the flattened frame before: one
repeated frame of the key, not a lasting delay. A loaded GPU does not do this: the flatten node
hands its frame on before the GPU has drawn it, and the consumer orders its draw after it.
On a loaded 16-CPU host with five busy processes per CPU, at most 1 program frame in 300 was keyed
with the previous flattened frame (`mixer_keyer`'s `sync_trace`, with `AVP_SYNC_TRACE=1`, shows it).

**Kernel entries.** Only these entries draw an alpha layer, and the host sends a table there only
when it holds one, so every other entry keeps its code and its registers:
`composite_planes_yuva` (bilinear, beside YUV layers: a program with a flattened key),
`composite_planes_yuva_rgb` (the same beside packed layers and faded keys),
`composite_planes_yuva_filter` (beside YUV layers under any filter, or under one itself: a key over a
PiP or a multiview cell; `composite_planes_yuv_wide_filter` with alpha layers, exact taps for decoder
surfaces) and the pair
`composite_planes_flatten` (luma) and `composite_planes_flatten_chroma`, which draw everything,
alpha layers beside a transformed layer or a packed layer under a filter included, and write A and
Ac when the table names alpha planes. They filter a packed member (a browser page, a graphic) under
area, multisample or a cubic as `composite_planes_rgb_filter` does, so a scene draws the same flattened as inline; like
the affine entries they average a `linear_light` layer on its codes and take a decoder surface's
taps exactly, without the texture unit. The pair is launched once per plane: as one entry it would be the module's largest
function, and the memory the driver needs to compile the module on a cold cache follows that. A blended alpha layer that a
canvas cannot draw (a packed canvas, another format, a frame that lost its alpha planes) is left
out, counted (`yuva_unsupported` in the node's status) and logged: never drawn as an opaque box.
That is `CudaRectDraw`'s rule. The compositor nodes refuse any YUV frame for a packed canvas
before it: there the node fails with "input hw sw_format mismatch", for an alpha layer as for a
camera.

**Every canvas format.** Alpha keys, flattened combos keyed as one key, keys in scenes and scenes
inside scenes draw on the four semiplanar canvases. Nothing in the frame, the kernel or the hosts
assumes 4:2:0: on 4:2:2 (NV16, P210) Ac has a sample per chroma pair of every row, so a key's chroma
alpha keeps the full vertical resolution, and the chroma pass covers every canvas row. The unit
tests compare each format with a float64 reference: an alpha layer within 0.5 code (mean 0.23,
`tests/cuda/test_rect_yuva.cu`), the conversion into it within 0.54 code
(`tests/cuda/test_alpha_convert.cu`), and a source converted and keyed 1:1 within one code of the
nearest code to the float64 blend of the source itself, at most 1.38 from the blend
(`tests/cuda/test_alpha_key_accuracy.cu`; on 10-bit canvases with `yuva` storage, the `auto`
default there). 10-bit canvases take exact taps only. The program rendition of a 4:2:2 canvas is
encoded 4:2:0 as every rendition is (`rendition_format`).

**Keys by canvas format.** On an RTX 5080 at 1080p, one key costs about 0.07 ms a tick on every
canvas (its conversion and occupancy included), a combo of four full-canvas clips flattened and
keyed as one 0.17 to 0.25 ms, eight full-canvas clips 0.33 to 0.36 ms; 4:2:2 costs up to 13 % over
4:2:0 and depth nothing by itself. Half or more of a playing clip's cost is its conversion, which
stills do not pay. Every sample under at most one soft layer is within one code of the float64
reference's nearest code, and where n soft layers stack within min(n, 3) codes with at most 1 % of
them over one (`tests/cuda/test_alpha_key_accuracy.cu`, `tests/cuda/test_rect_flatten.cu`). Below
one code on every sample of a 10-bit canvas would need a layer stored with more precision than the
canvas, which the alpha layer's contract (its planes are canvas codes) rules out.

**Item state.** `mixer.item` (`pyplumber/mixer/items.py`; REST: `PATCH /mixer/scenes/{scene}/items/{item}`,
`GET /mixer/scene-keys`) turns a named item on or off, fades
it and sets its opacity. The state is kept under `<scene>/<item>` by every `mixer_compositor`
(object `layer_fades`, `src/mixer/primitives/layer_fades.hpp`): both scene slots, the AUX and
thumbnail buses and the flatten nodes each hold the whole map, whether or not they draw that
scene, and a composition change does not reset it. So an item is on or off wherever its scene is
drawn: AUX and multiview cells follow Program. A compositor resolves the levels into each layer's
opacity before a move or a zoom sees the layers; a named item moves exactly like an unnamed one.
A downstream key's own on/off stays the keyer's.

**What it costs.** Flattening and keying a combo is two passes. On an RTX 5080 at 1080p, a combo
of a ticker, a lower third and two bugs flattens in about 0.024 ms (P010 PQ 0.056) and keys in
0.028 ms on any canvas (0.044 ms together), against 0.047 ms (0.096) as four separate keys; a key on a flattened scene
does no colour maths. Four playing full-canvas clips with a scaled, a turned and a key and fill
member cost 0.135 ms flattened and keyed against 0.124 ms as four keys, and the flattened scene is
cheaper from its second use in a tick (three uses: 0.203 against 0.371 ms), or from the first when
its members stand (0.030 ms: an unchanged frame is handed on). Flattening therefore stays the
operator's choice per scene and is never switched by use count.

The pass and the keyer's draw of a flattened key are one launch each over the whole canvas, in
which a tile no layer reaches (the flatten) or only the program copy reaches (the key) returns at
once (`AvpRectAlphaOut::keep`). A member that spans half the canvas or more (a full-frame clip
or page that shows a lower third) is culled by the occupancy of its own alpha, as a large key is:
`CudaRectDraw::drawFlatten` reduces it on every draw. A raw `mixer.scene` that redefines a flattened
scene reaches the slots, not the flatten node (`MixerGraphBuilder.set_flattened_layers` is the path;
`mixer.scene_edit` does both).

## Live scene edits

`mixer.scene_edit` (`pyplumber/mixer/live_scenes.py`; REST: `POST /mixer/scenes/{scene}/edits`,
`GET …/edit-options`, `GET /mixer/scenes/edits/status`; the command, what it refuses and the
Scene card are in `demos/mixer/docs/config.md`, "Live scene edits") changes a scene of the
running show: Flatten on or off, an item added or removed. Nothing on air is interrupted; what the
running graph cannot take is refused with the reason before anything is sent.

**Flatten slots.** Pads cannot be added to running compositors or fan-outs (`one_to_many` has its
destinations fixed at creation, at most 32), so a flattened scene arrives on a flatten slot built at
start (`config.FlattenSlot`): a source `~flat<k>` with its fan-out, a pad on both scene slots, an
input on every AUX bus and the keyer, and one subscribed input on its flatten node per declared
source. The scenes flattened at start take slots 0..n-1 in show order; `canvas.flatten_spare` adds
free ones. Only the flatten node comes and goes with its scene (`MixerGraphBuilder.set_flatten_scene`,
`release_flatten_slot`); its members are its active inputs, so a member added to a flattened scene is
a staged composition, like an AUX bus's. Every source with alpha feeds every slot; other sources feed
only the slots of the scenes flattened at start that draw them, so the NVDEC YUV path's fan-outs gain
nothing from spare slots. A spare slot costs each alpha source one disabled subscription check per
frame (one relaxed atomic load), and no thread and no GPU memory until a scene is flattened into it.

**The program scene.** `mixer.scene` keeps a redefined program scene on air until it is next taken.
`mixer_selector`'s `recompose` object (`MixerOrchestrator::recomposeScenes`) hands the program slot
the new composition instead, staged as a drawing slot stages one: it switches at the first tick its
new inputs are warm, with `keep_on_timeout` (it keeps its layout, no input reset, when they are not
warm in time). The program's routes carry both definitions meanwhile, so a layer the edit removes
keeps moving until the switch; the selector completes the recompose on the first program frame of
the new revision and prunes the routes, or fails it at its deadline and routes the old definition
again. A take that lands meanwhile supersedes it. A PVW slot a redefinition left cold is loaded
again, so the next take stays warm. With AUX buses a raw `mixer.scene` is refused, since their
preview layers are computed in Python; `scene_definitions {"owned": true}` opens it to the mixer's
own Python, which resends every bus's layouts after an edit.

**Order and undo.** A worker thread applies an edit so nothing waits on node creation: a newly
flattened scene's node starts first, flatten nodes take their new layers, the changed scenes are
redefined and recomposed, the AUX buses get their layouts again, and the scene items, keys and
settings follow (`mixer.scene_keys_status` `revision` counts the edits). Program decides whether it
landed; AUX buses only warn. A slot freed by Flatten off is released once Program draws the edit.
A failure undoes every step in reverse.

**Compositors created live.** The rect kernels' PTX module is loaded once per CUDA context
(`CudaRectDraw::SharedModule`), so a flatten node started while the show runs loads nothing under
the driver's context lock and holds back no launch of the running compositors.

## Downstream keyer

The keyer (`mixer_keyer`, `pyplumber/mixer/dsk.py`) is one compositor pass over the finished
program, clocked by it: each program frame is drawn at once over every key's newest frame for its
tick, so keys add no latency and never stall the program. With no key visible the frame passes
through with no GPU work.

**Key slots over a pool of sources.** The keyer subscribes once per source a key may draw (its
pool, `dsk.sources`, by default every source with alpha), as an AUX bus subscribes once per
source, and keeps subscribed exactly the sources some key names. A key is a layer (a slot) that
names one pool input (`key_sources`), so two keys may share a source and a flattened scene used by
several keys renders once. Inputs are 0 the program, 1..P the pool, P+1 the fade to black; layers
and mask bits are 0 the program, 1..K the keys in show order, K+1 the fade to black, so every
fade, take and Next Transition mask is per key whatever it draws. `mixer.dsk {"key", "source"}`
switches a key's input (`key_slots.hpp`): on air, the old source stays until the new one has a
frame for the tick, at most `timeout_ms`, so no output frame lacks the key. Each key's layer is the
shared layer model's (`layer_model.py`), its opacity its envelope times the item's. Where a key is
drawn may depend on its source (position and scale take the source's size, fit `cover` its crop, a
flattened scene's 1:1 copy an even place), so a switch that changes the key's row carries it
(`key_sources` `layer`) and the keyer draws the new row from the frame it draws the new source; a
geometry change sent while a swap waits joins that swap. No frame shows one source in the other's place. A key frame the
canvas cannot draw is dropped and reported on the key (`error`); only a bad program frame stops the
keyer. A source's queue is 6 frames, 2 for a flattened scene, whose pool is small.

**Cost follows what is visible.** Every key is composed within its rectangles over a copy of the
program while they cover under 60 % of the canvas, in up to `min(16, K + 1)` launches whose tables
hold only the layers that reach them; a frame with a flattened key in one launch over the copy
that leaves the tiles only the program reaches, however many rectangles (see Flattened scenes). Within a launch, a tile of a blended layer whose source
pixels are all transparent is skipped (alpha occupancy, `AvpRectLayer::occ`): the keyer reduces a
source's alpha to one byte per 32x16 pixels when its picture changes (a still, or a flattened scene
handed on unchanged, is reduced once; a frame that names its rectangles not at all) and the key
covers at least an eighth of the canvas (`alpha_occupancy`, about 0.008 ms per 1080p page), and the culling test grows
each tile's source footprint by what the layer's filter reaches, so the output is the same byte for
byte (`tests/cuda/test_rect_occupancy.cu`: 1:1, 2:1, 1:1.5 and 8:1 under bilinear, area, 8 samples
and the cubic, packed and alpha layers, NV12, NV16, P010 and P210, one launch and viewports). Only the entries
that draw blended layers test it; the lean YUV entries are unchanged.

**Budget instead of a number of keys** (`key_budget.py`, checked when a show is parsed and when
Setup applies one). The estimate is in megapixels: per key, its rectangle's area (a combo: the
share of it its items cover) times a cost by how the source is sampled, 1.5x when scaled, 2x under
a filter other than bilinear, plus 0.004 ms a key and the program copy, all times `gpu_factor`
(default 3, an L4-class GPU). It is checked with every
key on against `dsk.budget_ms` (a tenth of the frame period): over it, a show of more than four keys
is refused naming the estimate, one of four or fewer builds with a warning.

| sampled as | ms per Mpx, RTX 5080, 1:1, drawn whole |
| --- | --- |
| a browser page (texture over its DMA-BUF) | 0.035 |
| packed RGBA in device memory (NDI, an uploaded clip) | 0.027 |
| an alpha layer (a flattened scene, a converted clip) | 0.030 |

On an RTX 5080 at 1080p, four full-canvas, mostly transparent pages cost 0.078 ms with occupancy
against 0.159 ms without (P010 PQ 0.190 and 0.268), and a page's occupancy reduction 0.008 ms.
Full-canvas alpha clips are cheapest kept as separate keys with occupancy (four: 0.075 ms against
0.092 as a combo); a combo of them pays off when it is used more than once a tick. An NV16 canvas
costs 13 to 17 % more than NV12; depth costs next to nothing beside subsampling.

## Scenes inside scenes

A scene item may name another scene (`demos/mixer/docs/config.md`, "Scenes inside scenes"). One
module expands it, `pyplumber/mixer/scene_refs.py`, and every consumer of scene layers goes through
it: the slots (`config.scene_layers`), flatten nodes (`flatten.flat_layers`), AUX and multiview
cells, the pad counts (`alias_counts`) and the AUX z reserve. A child whose `flatten` is off is
re-expressed as layers of the parent: no node, edge or kernel change, no added latency, and takes into the
parent, its previews and its AUX cells are those of an ordinary scene with more layers. A flattened child is a source, one layer.

**Placement.** The child's canvas (its `size`, or its items' bounds) is placed by the compositor's
own rule (`place()`, mirrored in Python and pinned against the C++ by
`tests/mixer/test_scene_refs.py`), so the inline and the flattened child land on the same pixels.
Each child layer's box is scaled with its edges rounded separately, so abutting layers still abut;
the parent's flips mirror the box and toggle the layer's flip; two rotations compose into one
about the point both leave fixed, so no rounding is added for a turned layer. A layer that hangs off
the child's canvas is trimmed by its box and source crop (a fractional crop takes the affine
entry). What layers cannot draw (a shear; a turned layer cut by the canvas edge) is refused with
`"flatten": true` as the remedy, never flattened behind the operator's back.

**Control.** A layer answers to every named item on its way down. One key keeps the plain
`fade_key`/`off`; two or more go in `fade_keys` (`[{"key", "off"?}]`, outermost first), each with
its own described state, and `layer_fades.hpp` multiplies their levels and opacities. One `off`
per layer cannot say "parent on, child off" once either is commanded. Like `fade_key`, `fade_keys`
is control identity and left out of `LayerSpec::operator==`.

**Validation.** At parse, children first whatever the document order: cycles over inline and
flattened uses (one DFS, `flatten.check_nesting`, the error names the path), depth
(`canvas.scene_max_depth`), a flattened scene reached through inline scenes inside another
flattened scene (flattened scenes nest one level deep), and layer and pad budgets after the
expansion. What needs source sizes (cover crops, a contain layer scaled unevenly) is resolved once
the videos are probed, when the layers are built. A show without scenes in scenes keeps its layer
JSON, composition revisions, pads and AUX layouts byte for byte.

**Cost.** Inline, a child costs its layers in each compositor that draws the parent, the same as
the items authored there (bit-identical pictures). Flattened,
it costs one pass per frame plus a layer per use: see "Flattened scenes" for when that pays.

## AUX bus follower

Every AUX bus (`demos/mixer/docs/config.md`, `aux_buses`) with the default
`mode: "follow"` has a `mixer_pvw_follow` node, `aux_<id>_pvw`, the only writer
of its compositor's `composition`. The control side (`pyplumber/mixer/aux.py`)
turns the bus's layout, a list of cells by role (`pyplumber/mixer/aux_layout.py`),
into the node's `layout` object: every scene's layers in the `pvw` cells (empty
when there are none) and the base, everything else, with a revision. The node
sets pvw[shown] followed by the base with that revision; the compositor reports
the revision it draws (`composition_revision`), and the bus is
`composition_pending` until it is the bus's own. A slot assignment, a layout
switch and a page turn are each a new layout object; one Python thread for all
buses resends the layout to a follower that restarted with the one it was built
with. The timing of the PVW cells is
`src/mixer/primitives/PreviewFollow.hpp`.

### External AUX mode (`mode: "external"`)

An external bus builds the same clocked compositor and Janus/MXL outputs, but
omits the follower and does **not** register the compositor with the mixer
(registering freezes `mixer.scene`). The client writes the picture:

```text
mixer.aux_composition {"bus":"<id>","composition":{"layers":[…],"active_inputs":…}}
```

REST: `PUT /mixer/aux/{bus}/composition` with `{"composition":…}`. Slot / layout
/ page commands refuse on an external bus. Studio monitor buses use this mode
instead of monkeypatching `AuxBus`.

Until the first composition the bus draws the layout and scenes it was built
with. `mixer.aux_status` reports them for an external bus too, and beside them
`composition`: null until one is set, then the one last handed to the
compositor.

The answer means the composition was handed to the compositor, not that it is
drawn. The command refuses a composition without `layers` or `active_inputs`
and a bus whose compositor is not running. The compositor then stages the
composition until its inputs have frames: `mixer.aux_status` (`GET /mixer/aux`)
reports `composition_pending` meanwhile, and `composition_error` when it kept
the previous picture. What the compositor itself refuses (a layer naming an
input the bus does not have, more layers than `max_layers`) is in the engine's
log only: the Python binding does not return a control command's error.

Every preview change is one `MixerState::PreviewChange` (revision, the pts of
the first program frame of the new program, the take command's receipt and
kind), published under the feed's own `preview_mutex`, which wakes the
`preview_followers`. A cut or fade publishes it right after the selector
switch, before its routing; `mixer.status` still reports the swap and the ended
transition together, since the take holds the mixer's `mutex` throughout. A
change therefore reaches the bus compositor without waiting on that `mutex`.
While the node is unreachable (its group still starting) a layout object sent
to it is dropped and the bus keeps its previous composition until the resend.

The PGM pad carries the program frames with the selector's pts. The bus draws
the frame stamped with main tick K on aux tick `aux.nearestIndex(pts)` +
`pgm_delay_frames`, at that tick's deadline (aux time plus the bus latency).
The compositor swaps a pending composition at the top of every iteration,
before it prepares a tick, so a composition set inside
(deadline(N−1), deadline(N)] is first drawn on tick N; the follower sets it
half an aux tick before deadline(N). For a take whose first new program frame
is K, the bus's `pvw_align` picks N:

- `program` (the default): the first aux tick whose deadline is at or after
  the program frame's own, main.time(K) + main latency, the instant that frame
  leaves the main compositor. The PVW cells then change with the program if
  that frame sits on an aux tick (every K at equal rates and latencies, an even
  K at 60 → 30), and half an aux tick later otherwise (16.7 ms at 60 → 30, 20
  at 50 → 25). The PGM cells of the same bus frame trail the program by
  `pgm_delay_frames` aux ticks (plus the latency difference), so the PVW cells
  lead them.
- `pgm_tile`: the tick whose PGM cells show frame K, so the PVW and PGM cells
  change together, `pgm_delay_frames` later than the program (33 ms at 30 aux
  fps with the default 1).

The error, in aux frames, for a cut or fade is 0 nominally, and:

- +1 when the follower is woken more than half an aux tick late (16 ms at 30
  aux fps, 20 ms at 25) or the compositor's render thread is that late to tick
  N; −1 when the render thread draws tick N−1 more than half a tick late (the
  set lands in that iteration).
- ±1 main tick of the change's own pts when the first new program frame is not
  one main tick after the selector's last output (a missed main deadline before
  the cut, or a frame emitted between the selector switch and the read that
  follows it at once): half an aux tick at 50/60 fps, a whole one at 25/30.
- In `program` mode, +1 when the set misses a tick whose deadline equals the
  program frame's. The change is published at a random phase between the
  emission of frames K−1 and K, so the follower has what is left of one main
  tick (0 to 16.7 ms at 60 fps) minus the main compositor's render time, its
  own wake and the composition set. The host's `cut_spam.py` `late` count
  measures how often; no fraction is claimed.
- A fade's change is published from a frame already presented, so such a tick
  has passed by construction (`target_unreachable`) and the change lands on
  the next: a tick after the program, not a miss.
- The timed composition only drops inputs (the previewed scene's are active;
  the program scene's stay warm for the swap), so the compositor applies it at
  once. When it does add one the bus was not receiving (a source that stalled,
  or takes faster than the warm-up settle, about one aux tick), the compositor
  stages it until that input has a frame for the tick, and past its staging
  deadline (max(250 ms, 2× latency)) keeps the previous layout: the change is
  dropped, not late, until the next preview change.

A PGM frame that misses the aux deadline moves the PGM cells, not the PVW cells.
Wipes and explicit `mixer.preview` changes are not timed: they draw on the next
tick. After a take the program scene's sources keep flowing to the bus, so the
swapped preview is warm: one subscription push per source per aux frame per
bus, no compositing.

Every timed change is measured from the take command's receipt:
`pvw_latency_ms` to the deadline of the bus frame the change is first
drawn on, `pgm_latency_ms` to the program frame's deadline at the main
compositor, and `pvw_minus_pgm_ms` their difference (0 aligned; one aux frame
when the change missed its tick, `last_target_error_ticks` 1, or when its tick
had passed at publish, `target_unreachable`), with the take's `kind` (`cut`,
`fade`; a fade's latencies include the fade). Both end at compositor
deadlines, before the encoders; the cut probe's `mixer.status` `cut_latency`
ends at the program encoder's output, so it exceeds a cut's `pgm_latency_ms`
by the encoder's share. `mixer.aux_status` reports them under `follower` with
`align`, `last_change_to_apply_ms`, `last_target_error_ticks`, the
`layout_revision` it holds and `error`; `mixer.status` `pvw_latency` carries every follower's
last timed change keyed by its node name, for a script polling the status
alone (`tests/mixer/cut_spam.py` reports them per kind, `late` counting
reachable misses only).

## Upstream keys

An upstream key is a scene item that blends a source with alpha (`blend`, on by default for a
source declared with `alpha`, for a browser page and for a flattened scene; `"blend": false`
draws it opaque). It is a layer of its scene like any other, so whichever compositor draws the scene draws
the key: both scene slots, AUX and multiview cells, thumbnail banks. It therefore cuts, fades,
dips and wipes with its scene, and a move glides a key that both scenes have, paired by source
like every layer (an item's `id` is control identity only: it is sent as `fade_key`, never as
`move_id`, so naming a key does not turn a glide into a fade). A key in one scene only fades or
cuts by `move_unmatched`. `blend` on a source without alpha is refused when the show is parsed:
the compositor would draw it opaque.

**State belongs to the scene.** A key's on/off, fade and opacity are kept under
`<scene>/<item>` (`mixer.item`, "Flattened scenes" above, `src/mixer/primitives/layer_fades.hpp`)
by every compositor, whether or not it draws the scene now. The two slots swap Program and
Preview on every take; a state kept per slot or per bus would depend on where the scene lands. So
a key switched on Program stays on when the scene goes to Preview and comes back in the other
slot, and AUX cells showing the scene show it the same (a bus starts a fade at its next tick, so
buses may differ by a frame at its start). `mixer.item {"bus": "pgm" | "pvw", "item"}` resolves
the bus to the scene on it at that moment (the output selector's object `scenes`, the
orchestrator's `pgm_scene` and `pvw_scene`, as `mixer.status` names them) and then acts on that
scene's key. A key switched on Program mixes in its slot: no take, Preview stays as it is.

`settings.scene_keys` lists every scene's keys; `mixer.scene_keys_status` (polled, not logged)
adds `on`, `opacity` and `level` (the compositors' fade level) and a `revision` for the scene
redefinitions to come. On the web page a keyed scene's tile, and the Program and Preview titles
while they show one, carry a small key icon: the number of keys when more than one, lit while any
is on, the keys and their state on a hover. A click on it (or U for the selected scene) opens the
scene's keys in a popover by the icon: per key a switch that fades it at the popover's rate (Shift
cuts) and an opacity slider. A switch names the scene, not the bus, so a take between the poll and
the click cannot switch another scene's key of the same name. The "Keyed" filter group is the
demo's overlay family (`alpha_overlay_`) and any other scene with keys outside the demo's families; a
grid, PiP or random scene with a key stays in its family with its key icon. The AUX cells showing a
keyed scene carry the first key's badge and the number of keys.

**Kinds.** Every alpha input arrives as one of the compositor's layer kinds: browser pages as
premultiplied BGRA textures, NDI with alpha and the fallback chain as packed RGBA, alpha clips,
stills, sequences and key and fill pairs as packed BGRA or, with `canvas.alpha_layer: "yuva"` (by
default on 10-bit canvases), as the alpha layer, and flattened scenes as the alpha layer. The kernel blends each kind in the
canvas's own code space (checked at 1:1 and half size through
cut, fade, wipe and move). Setup's "Keyed scenes" (Scene mix) builds keyed scenes over one video
background from every source with alpha, the pages or the alpha clips, with one to three keys
named `key1`.. placed over the whole canvas or in the top corners.

## Zero-copy contract

The generic demo's production video-frame path stays in CUDA memory from
hardware decode through normalization, routing, geometry, composition,
transition, and NVENC. It must not contain `hwdownload`, `hwupload`, or
`hwupload_cuda` filters. Packet edges before decode and after encode, RTP/RTCP,
muxing, and control messages are not video-frame memory paths.

The demo uses these CUDA operations:

- `mixer_compositor` for per-layer scaling and scene composition;
- `cuda_transform` for a rendition whose size differs from the canvas: one node per
  feed, one draw per distinct size, before the rendition's color conversion;
- `cuda_transform` for each source of a catalogue of more than 32 `--input`
  sources: the source is fitted into 1920x1080 with black bars, in the decoders'
  4:2:0 storage at the working depth, so the router's inputs all have one format.
  A source already of that size and storage is passed on undrawn. The node does
  not reduce bit depth: a 10-bit source needs a 10-bit `--working-format` there;
- `transition_cuda` for fades and dips;
- NVDEC and NVENC at the graph boundaries.

## Generic demo

`pyplumber/mixer/cli.py` accepts a repeated `--input` option. File paths and URLs
are runtime configuration and are never embedded in the repository. File
inputs are paced in realtime and can be looped with `--loop-inputs`.

The fixed portrait canvas is 1080x1920. The scene set contains one fullscreen
scene per input plus paged 2-, 4-, 8-, and 16-box layouts
(`pyplumber/mixer/tools/layouts.py`). Grid layers use the `area` filter, as the
recipe's grids do: a cell shrinks a 1920x1080 source by up to 4.5:1, which
aliases under bilinear (a 2-box cell, under 2:1, is still one bilinear tap).
Fullscreen scenes stay bilinear. Manual control is
available through `pyplumber/mixer/gui/tui.py`; output can be a video-only recording or
a video-only Janus RTP mountpoint.

Browser overlays use the same application API: declare `kind: "browser"` sources
and configure `MixerOptions.dmabuf_rest` / `dmabuf_socket_dir`.
Set `"has_audio": true` on a browser source or browser recipe input to mix sound from
the page’s `<audio>` and `<video>` elements into one stereo mixer input under the
source ID. Browser audio defaults to off.
[Shared DMA-BUF services and Chromium notes](dmabuf.md) live outside demos.
