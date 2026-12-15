# Mixer configuration

[Quick start](../README.md) · [Example show](../config.example.json) ·
[HTML cookbook](https://amagimedia.github.io/avplumber/demos/mixer/docs/cookbook/)

`--config mixer.json` supplies sources, scenes, canvas and outputs. `canvas`,
`sources` and `scenes` are required. The [parser](../../../pyplumber/mixer/config.py)
is the validation authority; the example is the full editable starting point.

Top-level `initial_scene` defaults to the first scene. `max_compositor_layers`
defaults to 640. `browser_frame_queue` (formerly `browser_ring_size`, still read) is 1–9, default 9.
`wipe_color: "sdr"` overrides wipe tags; `--wipe-color` takes precedence.

## canvas

HLG/PQ require 10-bit storage. Browser graphics are SDR; the compositor converts them to the canvas color.

| field | default | meaning |
| --- | --- | --- |
| `width`, `height` | — | the program raster the compositor draws into |
| `fps` | `30` | **how often the compositor renders**, and the clock the whole mixer runs on: inputs are re-timed to it and browser pages are asked to paint at it. A whole number, or an exact NTSC rate as a string: `"30000/1001"` (29.97), `"60000/1001"` (59.94); decimals such as `29.97` are rejected. Browser pages paint at the next whole rate (30 for 29.97) |
| `working_format` | `nv12` | compositor and transition pixel storage: `nv12` (8-bit 4:2:0), `nv16` (8-bit SDR 4:2:2), `p010le` (10-bit 4:2:0) or `p210le` (10-bit 4:2:2). 8-bit sources are promoted onto a 10-bit canvas; `p210le` keeps 4:2:2 through conversion and compositing. Renditions are 4:2:0 for NVENC, subsampled once |
| `raw_upload` | `hwupload` | `hwupload`, `pinned` (`hwupload_cuda=pinned=1`, requires the FFmpeg patch), `direct` (one `raw_video_file_cuda` node per source: the file is read into page-locked memory and uploaded from there, no staging copy) or `resident` (as `direct`, and a looped file's pictures stay in that memory after their first showing, so later passes read nothing; the memory is the size of the file and is not swappable). Setup uses `resident` for `nvidia_l4_cuarray`, otherwise `direct`. Every mode still uploads each displayed raw frame to the GPU. [Details](https://amagimedia.github.io/avplumber/demos/mixer/docs/cookbook/raw-uploads.html) |
| `mxl_reader` | `native` | what reads an `mxl` source: `native` (one `raw_video_file_cuda` node copies each grain once into page-locked memory and the GPU unpacks it) or `demuxer` (FFmpeg's `mxl` demuxer, `dec_video` and `hwupload_cuda=v210_width`: two CPU copies of each grain; the fallback) |
| `input_routing` | `input` | which node hands a file's video stream to its decoder: `input` (the reading node sends it to the decoder's edge itself) or `demux` (a `demux` node per source between the two, the earlier wiring: one more thread and two more hand-offs per packet) |
| `color` | `sdr` | canvas color contract: `sdr` (BT.709), `hlg` or `pq` (BT.2020). HLG/PQ need a 10-bit `working_format`. Every source is converted to it on the GPU; renditions convert from it |
| `alpha_layer` | `auto` | what sources declared with alpha are stored as on the GPU: `bgra` (8-bit premultiplied), `yuva` (the canvas's own format with alpha planes) or `auto`: `yuva` on `p010le`/`p210le`, where `bgra` keys land up to 2 to 3.5 ten-bit codes off, `bgra` on `nv12`/`nv16`. Browser pages stay packed either way |
| `raw_pool_frames` | unset | `direct` and `resident` raw sources and native MXL sources: at most this many device frames per source. Unset, a source's pool grows to the most frames ever out at once (a stall of the compositors at start sets it) and keeps them; bounded, the source waits for a frame to come back |
| `decoder_pool_budget_mib` | unset | all CUarray decoder pools of the show together, in MiB. Each decoder sizes its pool when it opens (the codec's references and reorder delay, FFmpeg's working surfaces and `extra_hw_frames`) and fails, naming the totals, when the pools would exceed the budget, before the GPU runs out of memory. The decoders count three surfaces fewer than FFmpeg allocates (the base work surfaces); see [CUarray decoder pools](../../../doc/mixer.md#cuarray-decoder-pools-and-real-feeds) |
| `pinned_frames_budget_mib` | unset (a quarter of the host's memory) | alpha clips decoded into page-locked host memory, which the GPU reads where the decoder wrote it: all such memory of the show together, in MiB, the uploaders' staging blocks included. Past it a clip's frames are decoded into ordinary memory and copied, as without page-locked memory, and the log names the clip once. Blocks are made ahead when a decoder opens and kept for its restart, and given back to the driver one at a time after half a minute unused, so that no burst of driver calls stalls the compositors |
| `decoder_park_limit` | unset | CUarray sources: a decoder that closes during the show (a source leaving, restarting or changing its SPS) is parked with its pool instead of destroyed under the driver lock, which stalls every thread using the GPU, and the next source of that format takes it over. A show that shrinks keeps every decoder it ran; beyond that, at most this many stay parked, the oldest go first. Linear decoders have no pool to park |
| `decoded_frames_ahead` | unset (3) | how many decoded frames of a file or stream source may wait in front of its pacing node. Each is a decoder output frame in GPU memory (3.1 MB at 1080p) held for slack; `1` keeps the next frame ready and nothing more |
| `source_fan_out` | `thread` | what hands each source's frames to the compositors and AUX buses: `thread` (a `one_to_many` node per source, woken once per frame) or `event_loop` (`one_to_many_nb` on the loop that paces the source: no thread per source) |
| `input_poll_ms` | unset | unset or `0`: each program compositor is woken by every frame any source gives. A number: it sleeps to its next deadline and looks for frames at most that often in between (and at once for a cut). A tick is drawn at its deadline either way, so with many sources this only removes wake-ups; a source's queue (three frames) must hold what arrives within one interval. Setup uses `16` for the L4 CUarray profile (rates up to 60 fps) |
| `aux_input_poll_ms` | unset | the AUX buses' input polling interval, independent of `input_poll_ms`. Setup uses `16` ms for the L4 CUarray profile. Buses still wake at their output deadlines and immediately for control changes; polling less often reduces queue checks between ticks. Keep the interval below the fastest subscribed input's frame period |
| `scene_max_depth` | 4 | how deep [scenes inside scenes](#scenes-inside-scenes) may nest, 1 to 8: a scene with no scene among its items has depth 0 |
| `flatten_spare` | 0 | free flatten slots, 0 to 8, for scenes flattened while the show runs ([live scene edits](#live-scene-edits)). Each is a pad on every compositor with its fan-out, and one subscription (off until a scene is flattened into it) on the fan-out of every source with alpha; cameras without alpha gain nothing. Setup's shows have 2 |
| `latency_ms` | 2 frames up to 30 fps, 3 at 50/60 | playout buffer between a source frame's arrival and its tick (80 ms at 25 fps, 50 ms at 60). A frame later than that is skipped and the previous one repeated, so set it just above the worst source jitter; must stay below six frames. `--mixer-latency-ms` on the command line overrides it |

## Live scene edits

Every scene edit the web UI's Scene card offers applies to the running show at once, and Setup keeps it for a restart (`scene_edits`, [recipe.md](recipe.md)). One command does it, also for a script:

```
mixer.scene_edit {"scene": "studio", "add": {"source": "lower_third_page", "place": "lower_third", "id": "lt", "on": false}}
mixer.scene_edit {"scene": "studio", "add": {"source": "pip_scene", "place": "custom", "box": {"x": 1240, "y": 60, "w": 640, "h": 360}}}
mixer.scene_edit {"scene": "studio", "remove": "lt"}
mixer.scene_edit {"scene": "pip_scene", "flatten": true}
```

An edit is one change of one scene: `flatten`, an item added (another scene, drawn inline or flattened as its own `flatten` says, or a source with alpha of the show: an upstream key, which Scene keys and `mixer.item` then switch) or an item removed by its id. Places are `full` (a scene where it was authored, 1:1; a source over the whole canvas), `lower_third`, `ticker`, the four corners and `custom` with a `box` of even canvas pixels. `"dry_run": true` only checks. The command answers at once: a refusal is its error and changes nothing; otherwise `{"edit", "state": "applying"}`, and `mixer.scene_edit_status` says how it ended (`applied`, or `failed` with the reason, everything undone) and counts the edits applied. `mixer.scene_edit_options {"scene"}` lists what may be added to a scene, flattened and removed now, each with the reason when not.

What is refused, because the running graph cannot take it without a restart: a scene that would contain itself (the path is named) or nest deeper than `scene_max_depth`; a flattened scene inside a flattened one; a source drawn in one scene more times than the show has pads for it (one per use in one scene, fixed at start); a flattened scene whose size would change (give it a `size`, or add within its bounds); flatten on with no free flatten slot, or for a scene drawing a camera no free slot takes; flatten off while a downstream key draws the scene or `dsk.sources` names it; anything over a layer budget or an AUX bus's `max_layers` (the bus is named); a scene's last item; a second edit while one is being applied; an edit that redefines the scene a running take brings to Program, itself or one drawing it inline (the take loaded it as it was: edit it again when the take lands).

How it applies: the scenes whose layers change are redefined and the scene slots draw them live. The scene on Program switches at the first frame its new inputs are ready (a removed layer keeps moving until then) or keeps what it showed, and the edit fails, if they are not ready within 1.5 s; the Preview slot loads it again; a take landing meanwhile simply shows the edited scene, and one that starts towards an edited scene before it is redefined fails the edit, undone. A scene flattened live gets its node on a free flatten slot before anything draws it, on demand, and a slot freed is released only once nothing draws it. AUX buses and multiviews follow on their own frame boundary. Program, Preview and each AUX output switch at their own frame; there is no same-frame guarantee across outputs, as there is none for takes.

## renditions

The program is composited once. Each rendition adds an encode. With no renditions, CLI output flags apply. Each Janus output needs a separate RTP/RTCP pair and matching mountpoint; Setup manages these, standalone callers must supply them.

| field | default | meaning |
| --- | --- | --- |
| `id` | — | unique; names the nodes and edges of this output |
| `target` | `"janus"` | `"janus"` for the WebRTC RTP output, or a file path to record |
| `width`, `height` | canvas size | when they differ, both must be even; scaled on the GPU by `cuda_transform`, stretched to the given size (bilinear over four neighbours, as the compositor: a large reduction can alias). Renditions of one size and feed share one scaled picture; color conversion follows on that smaller picture |
| `aspect` | — | optional, e.g. `"9:16"`; checked against `width:height` |
| `fps` | canvas fps | may only re-time **downwards**; a higher rate is rejected. Whole or exact NTSC, as `canvas.fps` |
| `bitrate_kbps` | `3000` | CBR target, also the `maxrate` and `bufsize` |
| `codec` | from canvas depth | `h264_nvenc` for 8-bit or `hevc_nvenc` for 10-bit by default; applies to Janus and file targets |
| `profile` | from codec/depth | HEVC `main`/`main10`; H.264 `baseline` for Janus, `high` for files. No B-frames |
| `preset` | `"p7"` | NVENC quality preset. The setup page sets p1, p3 or p5 on every output it generates ([NVENC costs](capacity.md#reading-the-limits)) |
| `port` | — | Janus target: overrides the RTP port from the command line |
| `color` | automatic | `sdr`, `hlg`, or `pq`; H.264 always requires SDR, HEVC otherwise inherits the canvas |
| `feed` | `"dirty"` | `"clean"` encodes the program without the [downstream keys](#dsk); without keys both are the program |
| `tonemap` | none | requests an SDR output from an HDR canvas: `clip` (exact SDR, hard-clipped highlights), `mobius` (see `tonemap_param`), `hable`, `reinhard`, `gamma`, `linear`, `none` |
| `tonemap_peak` | `10` | HDR peak in units of 100 nits, minimum `2.03` |
| `tonemap_desat` | `0` | highlight desaturation; `0` keeps saturation |
| `max_cll`, `max_fall` | derived | PQ metadata in nits: MaxCLL = `tonemap_peak` × 100, MaxFALL = 40% of MaxCLL; MaxFALL cannot exceed MaxCLL. Requires compatible NVENC headers/driver. |
| `tonemap_param` | `0` | operator knee in reference-white units; `0` = operator default (0.3 mobius/reinhard, 1.8 gamma). mobius must be below 1.0; `0.9` keeps 90% of SDR white untouched |
| `dpb_size` | `0` | NVENC reference frames kept, 0–16; `0` lets NVENC choose. Without B-frames `1` is enough and frees the other reference surfaces; it may cost quality at low bitrates, so measure before setting it on a program output. Aux monitors default to `1` |

Janus RTP uses 1200-byte UDP packets and a pacing rate of three times the encoder bitrate.
Literal loopback destinations allow an initial burst of 24 packets (28.8 kB); other addresses
and hostnames allow four. The larger local allowance reduces timer wakes with many outputs,
while longer keyframe bursts remain paced.

## sources

One source ID opens one decoder or browser window; scenes and aliases reuse it. Repeated locations require `independent: true` on every declaration. Browser import is provided by the [shared DMA-BUF integration](../../../doc/dmabuf.md). CUarray requires compatible FFmpeg/consumers and a fixed surface budget; it has no copy fallback or decoder auto-restart. See the [CUarray cookbook](https://amagimedia.github.io/avplumber/demos/mixer/docs/cookbook/nvdec-cuarray.html).

| field | applies to | meaning |
| --- | --- | --- |
| `id` | both | referenced from scenes; no `#` |
| `kind` | all | `"video"`, `"browser"`, `"nv12"` (raw SDR 8-bit 4:2:0), `"p010"` (raw 10-bit 4:2:0), `"v210"` (headerless packed 10-bit 4:2:2, e.g. generated HDR test content), `"mxl"` (see [MXL sources](../../../doc/mixer.md#mxl-sources-and-outputs)) or `"ndi"` (an NDI sender, in an image built with `ENABLE_NDI=1`) |
| `path` | video, v210, nv12, p010 | file or stream |
| `width`, `height` | v210, nv12, p010 | required: raw bytes carry no header; NV12/P010 dimensions must be positive and even |
| `name`, `width`, `height`, `extra_ips` | ndi | the NDI source's name as discovery lists it (`HOST (stream)`) and its picture size (required), and optionally the comma-separated addresses to look for it at besides mDNS. Its packed 4:2:2 is converted to NV12 on the CPU and uploaded; it never loops, and a lost source restarts its chain |
| `color` | browser, v210, nv12, p010, ndi | required color contract (`sdr`, `hlg`, `pq`); browser, NV12 and NDI sources must be `sdr`. Optional for `video`: by default the decoded frame tags decide and untagged files are treated as BT.709 SDR |
| `url`, `width`, `height` | browser | page and the window it is rendered in (all three required) |
| `fps` | browser | the rate its frames are numbered at, whole or exact NTSC; defaults to the canvas rate. The window paints at the next whole rate |
| `capture_cadence` | browser, ndi | `continuous` (browser default) checks repeated captures on program; `on_change` (NDI default) records held pictures as static holds instead of repeats. Does not alter capture or pacing |
| `hold_last_frame` | browser | default `true`: while a failed or crashed page reloads, repeat its last frame. `false` shows Chromium's empty error page (transparent or black) instead |
| `width`, `height` | video | optional; probed with ffprobe at load when absent |
| `loop` | both | default `true` |
| `decode_storage` | video | default `cuda`; experimental `cuarray` requires the patched upstream FFmpeg build and compatible array consumers, and selects zero-copy NVDEC without CPU fallback |
| `decoded_format` | video | optional `nv12` or `p010le`: what the decoder is known to yield (8-bit or 10-bit 4:2:0 from NVDEC). With a declared `color` that matches the canvas and this equal to the canvas storage, the source's frames are tagged by its fan-out and it needs no colour filter and no thread for one. Leave it out for media of unknown depth: the colour filter then converts when it must. Not with `filter` |
| `extra_hw_frames` | CUarray video | default `3`, at most `27` (the L4 profile uses `12`): fixed application headroom beyond codec and FFmpeg working surfaces. Too little makes the decoders pace on the compositors' tick, a CPU burst every frame; see [CUarray decoder pools](../../../doc/mixer.md#cuarray-decoder-pools-and-real-feeds). While consumers hold `extra_hw_frames` + 1 of the source's decoded frames, its decoder waits, and the compositors repeat what they hold, instead of decoding without a free surface and corrupting the picture until the next keyframe. Size it for the graph's retained-frame demand: a consumer that keeps more for over a second, waiting for a newer frame, makes the decoder go on and logs a warning. The pool (the stream's references and reorder depth + 5 + this) must fit NVDEC's 32 surfaces or the source does not decode; see [CUarray decoder pools](../../../doc/mixer.md#cuarray-decoder-pools-and-real-feeds) |
| `deinterlace` | video | default `false`: a field-coded or MBAFF (interlaced) stream. It is decoded on linear CUDA (`decode_storage` must be `cuda`: the CUDA deinterlacers read no CUarray) and `bwdif_cuda=mode=send_frame:parity=auto:deint=interlaced` runs as its source filter, so `decoded_format` is required and `filter` excluded. Frames the decoder does not flag interlaced pass unchanged. HEVC field-coded streams (half-height field pictures) are not handled |
| `transform` | video/v210/nv12/p010 | optional geometry applied once before the source filter, color and fan-out: `{"width", "height", "fit", "crop", "sw_format"}`. The frame, or its `crop` `[x, y, w, h]`, is scaled onto a canvas of that even size by `cuda_transform`; `fit` is `contain` (default, black bars) or `stretch`. `sw_format` (`nv12`, `nv16`, `p010le`, `p210le`) is the source's own storage: raw kinds supply it, a `video` source must state it. A frame that already has the size and storage is passed on undrawn; one of lower depth is promoted, one of higher depth is an error |
| `filter` | video/v210/nv12/p010 | optional CUDA source graph, before automatic normalization; preserve dimensions and correct output metadata |
| `alpha` | video, ndi | `true`, or an object: the source's own alpha is kept, so a scene item with `blend` or a downstream key draws it over what is beneath. See [Alpha inputs](../../../doc/mixer.md#alpha-inputs) for the formats. A `video` source with alpha of its own (`layout` `native`) is decoded on the CPU in its codec's own layout (NVDEC drops alpha), copied once to the GPU and converted and premultiplied there; an `ndi` source's receiver is asked for BGRA. SDR only; no `filter`, `transform`, `decode_storage`, `decoded_format` or `deinterlace` (each would drop the alpha). A browser page has alpha as it is and takes no `alpha`. Object fields, all optional: `mode` (`auto`, `straight`, `premultiplied`: how the colour relates to the alpha; `auto` follows the file's tag and takes untagged frames, and NDI, as straight); `decode_threads` (`0` to `16` libavcodec threads, `0` = 4, fewer when the show's alpha clips would want more than the host's CPUs); `still` (`auto`, `true`, `false`: one picture, decoded and uploaded once and held; `auto` goes by the file name: `.png`, `.tga`, `.tif`, `.webp`...); `decoder` (`auto` or an FFmpeg decoder name). A `path` with a printf pattern (`lower_%04d.png`) is an image sequence, played and looped at the source's `fps` (the canvas rate by default). A key and fill pair is `layout: "key_fill"` (the default is `native`) with `key`: this source's `path` is the fill's file and `key` (`<path>`) the key's, whose luma is the fill's alpha. `key` is mandatory with `key_fill` and refused without it. `key_range`: `auto` (= `limited`: a key signal, 16 clear and 235 opaque at 8 bits) or `full`. `pairing`: `auto` (= `pts`: a fill frame leaves with the key frame of its own timestamp, and a frame without its partner is dropped) or `latest` (the newest key frame not later than the fill's, meant for feeds whose timestamps do not match; files should keep `pts`). `mode: "premultiplied"` declares a shaped fill, already multiplied by its key. A pair is two `video` files of one picture size, each decoded on the GPU (no CPU decode): a pair of `ndi` or `mxl` feeds and an image sequence are refused, and `decoder`, `decode_threads` and `still` do not apply. A key of another size than its fill stops the source when its first frames arrive, with an error naming both sizes |
| `colorspace`, `color_range` | alpha video | optional: the Y'CbCr matrix (`bt709`, `smpte170m`, `bt470bg`, `smpte240m`, `bt2020nc`) and range (`tv`, `pc`) an alpha file is read with, for one that carries no tags of its own or wrong ones. Untagged files are read as BT.709 from 720 rows up and BT.601 below, limited range |
| `filter_output_format` | custom filters | required CUDA YUV output storage, e.g. `p010le` or `p210le` |

## wipes

Alpha clips must cover the picture at the switch midpoint. `wipe_dir` adds clips by filename. `--wipe-cache-mb` defaults to 640; zero decodes per take. Incomplete clips or an insufficient cache budget fail startup.

| field | default | meaning |
| --- | --- | --- |
| `id` | — | referenced by `control.default_wipe` |
| `path` | — | clip with alpha, on the mixer host |
| `name` | the id | label shown on the web UI button and in the TUI picker |
| `duration_seconds` | probed | how long the take runs |

## control

Starting defaults for the web UI and TUI; operator choices take precedence. Published as `mixer.settings`.

| field | default | meaning |
| --- | --- | --- |
| `direct` | `true` | a scene pick goes straight to program rather than loading preview |
| `transition` | `"cut"` | what a direct-mode pick takes with: `cut`, `fade` or `wipe` |
| `fade_seconds` | `0.5` | length of a fade |
| `fade_curve` | `linear` | `linear`, `ease-in`, `ease-out`, `ease-in-out`; per-take `curve` overrides it. |
| `fade_color` | `null` | `null` mixes; `#RRGGBB` dips through a color at the midpoint. Per-take `color` overrides it. |
| `default_wipe` | first wipe | the clip a direct-mode wipe uses |

## scenes

Each scene has an `id` and ordered `items`; later items draw above earlier ones. Padding is black. `cover` requires a known source size. A scene may also set `flatten` (below), a `label` (the name control surfaces show; the `id` is a protocol name without spaces) and a `description` (what its items are, for the operator: the web UI shows it in the scene's tooltip and Scene card). Both are strings and change nothing that is drawn; `mixer.settings` exports them under `scene_info` with each scene's flatten, the scenes it draws and is drawn in, and its items (`id`, `source`), for the scenes that have any of these. Scene items and the items of flattened scenes are one model (`pyplumber/mixer/layer_model.py`): every field below means the same in both.

| field | default | meaning |
| --- | --- | --- |
| `source` | — | a source id, or the id of another scene: [drawn inline](#scenes-inside-scenes), or as its picture when that scene is [flattened](#flattened-scenes-combos) |
| `dst` | — | `x`, `y`, `w`, `h` on the canvas. Either this or `position`; an item of a scene may give neither and then sits where that scene was authored, unscaled |
| `position`, `scale` | — | another way to write the box: `position` (`[x, y]`) is its top-left corner and its size is the item's `crop`, else the source's declared size, times `scale` (one number, or `[x, y]`; default 1). The source's size must be known |
| `pad` | none | a transparent margin inside the box, in pixels: one number or `{"l", "t", "r", "b"}`. The item is fitted into what is left |
| `fit` | `"contain"` | `stretch`, `contain` (letterbox/pillarbox), `cover` (fill and crop the overflow) |
| `blend` | see below | honour source alpha: the item is an upstream key, drawn over what is beneath. Only for a source with alpha (a browser page, a source with `alpha`, a flattened scene): on any other source it is an error, since it would be drawn opaque |
| `crop` | whole frame | region of the source in source pixels, applied before the fit |
| `filter` | bilinear | how the compositor resamples the item: `auto`, `bilinear`, `bicubic`, `multisample` (8 samples) or `area`, as the `filter` of a [`cuda_rect_overlay` layer](../../../doc/NODES.md#cuda_rect_overlay). `auto` picks by scale: bilinear up to 2:1 shrink, `multisample` beyond, `area` beyond 4:1, `bicubic` above 1.3x enlarge. YUV sources only: packed RGB (browser, alpha) items stay bilinear, silently for `auto`. One item with a wider filter puts that program or preview compositor's whole frame on its slower filter path. Not the source's `filter` graph. AUX multiview tiles of the scene stay bilinear |
| `rotation`, `pivot` | 0 | degrees clockwise about `pivot` (`[x, y]` on the canvas; the box's centre when omitted) |
| `flip_h`, `flip_v` | `false` | mirrored in its box, before the rotation |
| `id` | — | a name for the item, unique in its scene, without `/`. `mixer.item` controls an item by it; an item without one cannot be controlled |
| `on` | `true` | `false`: defined but not drawn until `mixer.item` turns it on |
| `opacity` | 1 | above 0, at most 1. A blended item's alpha is weighted; an opaque item is mixed with what is beneath, which draws it through the slower transformed path while below 1 |

`blend` defaults to `true` for a source declared with `alpha` and for a scene, flattened or drawn inline: such a source is drawn for its alpha. A browser page stays opaque unless the item says `"blend": true`: most pages are opaque, only an opaque page takes the compositor's hardware-filtered path, and a page with transparent regions would start showing what is beneath where it showed black. `"blend": false` on a source with alpha draws its colour over black.

**Upstream keys.** An item that blends is an upstream key: part of its scene, drawn by whichever compositor draws the scene, so it cuts, fades, dips, wipes and moves with it (a move glides a key both scenes have, matched by source as any layer). Any source with alpha can be one: a browser page, an NDI source with alpha, an alpha clip, still, image sequence or key and fill pair, a flattened scene. Give it an `id` to switch it live; `mixer.settings` lists each scene's keys under `scene_keys` (`id`, `source`, `alpha_label`, `on`, `opacity`, `z`, in draw order), and `mixer.scene_keys_status` adds the state now (`on`, `opacity`, `level`). The web page marks a keyed scene's tile, and the Program and Preview titles while they show one, with a key icon; a click on it (or U for the selected scene) opens that scene's keys, each a switch and an opacity.

Change a named item while the show runs with `mixer.item {"scene": "graphics", "item": "bug_right", "on": false}`, or name the bus instead of the scene, `{"bus": "pgm" | "pvw", "item": ...}`: the scene on that bus at that moment. `fade_seconds` (default `dsk.fade_seconds`; `0` cuts) and `curve` shape the change; `{"scene", "item", "opacity": 0.6}` applies at once; `{"scene", "item", "reset": true}` returns the item to what the show says. The state belongs to the scene's item, not to an output: Program, Preview, AUX and multiview cells and a flattened scene all show it the same, and it survives takes. Nothing is rebuilt. It is not saved: a restart begins from the show document.

### Flattened scenes (combos)

`"flatten": true` on a scene makes the mixer render it once per frame into one picture with alpha, which can then be used under the scene's `id` wherever a source is expected: as a downstream key's `source`, as an item of another scene. Naming a scene as a key's source turns its flattening on. The scene stays an ordinary scene as well and can be taken to program.

This is how several alpha inputs become one key, a combo: a lower third, a ticker and two corner bugs, each with its own position, scale, crop, rotation, flip, opacity and filter, composed together, then keyed, faded and placed as one. [config.example.json](../config.example.json) has one (`graphics`, key `GFX`).

| field | default | meaning |
| --- | --- | --- |
| `flatten` | `false` | render the scene once per frame and share the result |
| `size` | the items' bounds | `[width, height]`, both even: the flattened picture's own canvas, with the items' coordinates on it. Omitted, it is the rectangle of the program canvas that holds every item, and a key or item without a box draws it there unscaled. Memory and work follow this size, not the program's |
| `label` | — | a name for control surfaces |
| `pin` | — | `hot`: render it every frame, so a key on it shows from the very next frame. Otherwise it is rendered only while something shows it (`off` and `warm` mean the same) |

- A flattened scene that no key and no scene uses is not rendered and costs nothing; `mixer.flat_status` lists it with `built: false`.
- One that is used is rendered only while something shows it: a key that is on, fading or waiting for the next take, a scene in Program or Preview, an AUX or multiview cell. `mixer.flat_status` says `rendering` or `idle`, and counts the frames it drew (`renders`), handed on unchanged (`reused`) and passed idle (`idle_ticks`). While nothing in it changes (stills, a page that does not repaint) it is not drawn again. A key switched on from idle can appear one frame later than a key on a `"pin": "hot"` scene. A flattened scene that is an item of another scene, directly or through scenes drawn inline, is rendered every frame (`always`).
- A flattened scene inside a flattened scene is refused, directly or through scenes drawn inline, as is a scene that contains itself (the error names the path). It may draw unflattened scenes: their items become its members.
- A flattened scene is composed only where its items are, and a key shows only those rectangles, so graphics that span the frame but cover little of it cost what they cover.
- Fading a flattened key fades the group as one graphic: where its items overlap, the lower one does not show through the upper one as it would if each were a key of its own. Per-item changes go through `mixer.item`.
- Flatten a scene when it is used more than once per frame (a key and a scene item, several outputs) or to key several inputs as one. Used once, it costs one more pass than drawing its items directly; [doc/mixer.md](../../../doc/mixer.md#flattened-scenes) has the costs.
- `mixer.flatten {"scene": "graphics"}` answers whether a scene is flattened; with `"flatten": true | false` it turns it on or off while the show runs, as a [live scene edit](#live-scene-edits).
- A flattened scene's frames arrive on a **flatten slot**: a pad of the scene slots, AUX buses and keyer, built at start. The scenes flattened at start take one each, `canvas.flatten_spare` adds free ones; only the slot's flatten node comes and goes with its scene. A slot takes every source with alpha, and other sources only when its scene is flattened at start and draws them, so a scene flattened live draws sources with alpha and scenes inline of them. In `mixer.scene` and the settings' `inputs` a flattened scene is named by its slot's pad, `~flat<k>`; source and scene ids may not start with `~`.

### Scenes inside scenes

An item's `source` may name another scene. The scene's own `flatten` decides how it is drawn; using it never changes that:

- **flatten off**: its items are drawn as layers of the scene that uses it, mapped through the item's box, `pad`, `fit`, `crop` (on the child's canvas), flips, rotation about the pivot, `opacity` (multiplied) and `filter` (the item's, when it names one). Nothing new runs: the outputs draw a longer list of layers.
- **flatten on**: it is rendered once per frame and drawn as one picture (above).

```json
{"id": "pack", "items": [
  {"id": "lt",  "source": "lower_third", "position": [32, 764]},
  {"id": "bug", "source": "logo", "position": [1700, 40], "scale": 0.5}]},
{"id": "cam1_gfx", "items": [{"source": "cam1"}, {"id": "gfx", "source": "pack"}]},
{"id": "studio", "items": [
  {"source": "set"},
  {"id": "monitor", "source": "two_box", "dst": {"x": 1100, "y": 120, "w": 640, "h": 360}, "rotation": -4}]}
```

The child's canvas is its `size` at (0, 0), or the even rectangle of the program canvas that holds its items, as for a flattened scene: an item without a box draws it there unscaled, so switching flatten never moves the picture. What hangs off that canvas, or off the item's `crop` of it, is cut off as the flattened picture would cut it.

| | flatten off (inline) | flatten on |
| --- | --- | --- |
| drawn | its items, in every output that shows the scene using it | once per frame, then one layer per use |
| the item's `opacity` or a fade of it | applies to each layer: where the child's layers overlap, the lower one shows through mid-fade | applies to the group, one graphic |
| scaled by the item | each layer resampled once from its source | the picture resampled again |
| latency | none | none; its members have half a frame less slack |
| in a move | its layers glide one by one | it glides as one layer |
| a source in pickers and thumbnails | no | yes |

`mixer.item` on the item that names the scene turns, fades or weights all of the child's layers; the child's own named items keep their own state (`<child>/<item>`) inside it. Inline, a source the parent and the child both draw has two pads, as any source drawn twice in one scene, so a move from one to the other cross-fades it instead of gliding it.

Refused, naming the scenes on the way (`scene studio -> two_box: ...`), each with `"flatten": true` on the child as one remedy, never applied by itself: a turned item in a box the item scales unevenly (a shear); a turned item that crosses the edge of the child's canvas or of the item's `crop`; a `contain` item scaled unevenly or cut off, when its source's size is not declared. Also refused: a scene that contains itself (`a scene cannot contain itself: a -> b -> a`), scenes nested deeper than `canvas.scene_max_depth`, `"blend": false` or `debug` on an item naming a scene, and a scene whose layers with the scenes inside it exceed `max_compositor_layers` (the error names them). A name that is both a source id and a scene id means the source.

A raw `mixer.scene` command sends layers and does none of this; scenes inside scenes are expanded from the show document.


## dsk

Downstream keys over the finished program. `feed: "clean"` omits them. A key is a layer of any source with alpha (a browser page, a source declared with `alpha`, an NDI source with alpha, a flattened scene: a combo), placed and transformed with every option a [scene item](#scenes) has. There is no fixed number of keys: the keyer composes only the rectangles its keys cover, and the show is checked against a cost budget instead (below). Change a key with `mixer.dsk {"key": "bug", "on": true}`. The first table describes the DSK block; the second describes each entry in `keys`.

| field | default | meaning |
| --- | --- | --- |
| `fade_seconds` | `0.4` | initial shared ALL key rate, 0 to 10 seconds; `0` cuts. Keys start by following ALL |
| `fade_curve` | `"linear"` | easing of a key fade, the same presets as `control.fade_curve` |
| `sources` | every source with alpha | the keyer's pool: the sources a key may be switched to while the show runs (`mixer.dsk {"key", "source"}`). The keys' own sources join it. Naming a flattened scene here builds it, so a key can switch to it |
| `max_keys` | `16`, or the number of keys | key slots the show may use, up to 254 |
| `budget_ms` | a tenth of the frame period | what the keys, all on at once, may cost the GPU a frame |
| `gpu_factor` | `3` | the show's GPU against the RTX 5080 the cost model was measured on (an L4: about 3) |

| field | default | meaning |
| --- | --- | --- |
| `id` | — | unique key name, used by `mixer.dsk` and the control page |
| `source` | — | a source with alpha (a browser page, a source declared with `alpha`), or a scene id: the scene is then [flattened](#flattened-scenes-combos) and keyed as one, a combo. Two keys may name the same source; it is rendered and subscribed once |
| `dst` | whole canvas; a flattened scene: where it was authored | `x`, `y`, `w`, `h` on the canvas, or `position` with an optional `scale`. A flattened scene keyed unscaled is moved to even coordinates |
| `fit`, `crop`, `pad`, `rotation`, `pivot`, `flip_h`, `flip_v`, `filter`, `opacity` | as a scene item's; `fit` `"stretch"` | the shared layer options. `opacity` multiplies the key's fade |
| `label` | the id | the key's name on the control page |
| `on` | `false` | on air at start |
| `bounded` | — | accepted and ignored: every key is composed within its rectangle while that is cheaper than the whole canvas (the same picture) |

**Budget.** The show is refused when the keys, all on, are estimated above `budget_ms`, naming the estimate and the biggest keys; a show of four keys or fewer (valid before the budget) builds with a warning instead. The estimate is in megapixels, so a 4K canvas costs four times 1080p: per key its rectangle's area (a combo: the area its items cover) times a cost per megapixel by how the source is sampled, more when scaled or filtered, times `gpu_factor` (`pyplumber/mixer/key_budget.py`; numbers in [doc/mixer.md](../../../doc/mixer.md#downstream-keyer)). Twenty corner bugs fit where four full-frame pages may not. The control page's settings carry the estimate (`dsk_budget`).

### Switching a key's source and placing it

```text
mixer.dsk {"key":"lower_third","source":"graphics"}
mixer.dsk {"key":"lower_third","source":"clip_2","swap":"cut"}
mixer.dsk {"key":"bug","dst":{"x":1700,"y":40,"w":160,"h":90},"fit":"contain"}
mixer.dsk {"key":"bug","position":[1700,40],"scale":0.5,"crop":null}
mixer.dsk {"key":"bug","label":"Sponsor"}
```

A key switched to another source on air keeps showing the old one until the new one has a frame for the program tick, at most `timeout_ms` (default 1000, at most 5000); then it switches anyway and its status shows `available: false`. `"swap":"cut"` switches on the next frame. A key that is off switches at once. Where the key is drawn moves with the source when it depends on it (with `position` and `scale` the key takes the new source's size; with fit `cover` its crop follows the new source's shape): the key moves on the frame that shows the new source. A source must be in the keyer's pool; a scene that is not built as a key source is refused with that reason. Layer fields replace the key's own (`dst` replaces `position` and `scale`; `null` removes a `crop` or `pad`). These changes are not saved to the show: Setup is where keys are kept. A key whose source sends frames the canvas cannot draw shows its reason as `error` in `mixer.dsk_status`; the program goes on.

A combo key lists its named items in `mixer.dsk_status` (`items`, with `on`); `mixer.item {"scene":"graphics","item":"bug_right","on":false}` takes one out of the combo without touching the key or the graph.

### Runtime key rates and takes

Rates are mixer state shared by all controllers. They are separate from the background
Fade rate. These control commands use seconds; replace `lower_third` with a configured key ID:

```text
mixer.dsk {"all_rate":0.4}
mixer.dsk {"key":"lower_third","rate":1.0}
mixer.dsk {"key":"lower_third","on":true}
mixer.dsk {"key":"lower_third","on":false,"fade_seconds":0}
mixer.dsk {"key":"lower_third","rate":null}
```

`rate: null` restores inheritance from ALL. Changing a rate does not change visibility.
An explicit `fade_seconds` overrides the saved rate for that command only. A group request
with `keys: [...]` and `toggle: true` changes the named keys together; it uses `all_rate`
unless `fade_seconds` is supplied. The UI's ALL/K action instead sends each key at its own
rate, preserving overrides.

```text
mixer.dsk {"keys":["lower_third","ticker"],"toggle":true,"fade_seconds":0.5}
mixer.dsk {"keys":["lower_third"],"prepare":true}
mixer.dsk {"keys":[],"prepare":true}
```

`prepare: true` selects the keys for subsequent background takes (NEXT); an empty list
clears the selection. Prepared keys follow the background take's clock instead of their
independent rates: fades, holds, manual lever progress, cuts and wipe cut points remain
aligned. See [operator controls](guide.md#next-combine-background-and-key-takes) for the
separate key-only Auto behavior and the distinction between ALL and NEXT.

## aux_buses

Each bus has an `id`, layouts, scene assignments and Janus renditions (`port`, optional `codec`, `preset`, `bitrate_kbps`). It reuses source frames and drops output rather than blocking Program. SDR only; half canvas rate above 30 fps unless `full_rate` (`60000/1001` halves to `30000/1001`). Canvas rates: 25, 30000/1001, 30, 50, 60000/1001 and 60. Commands: `mixer.aux_layout`, `mixer.aux`, `mixer.aux_page`, `mixer.aux_status`; external buses also take `mixer.aux_composition`. Assignment updates include the current `expected_revision`. Layout changes stage new sources; status exposes `composition_pending` and `composition_error`. See [timing details](../../../doc/mixer.md#aux-bus-follower).

| role | draws |
| --- | --- |
| `pvw` | the mixer's preview scene, changed with the program on a take (see `pvw_align`) |
| `pgm` | the finished, keyed program, `pgm_delay_frames` behind the other cells |
| `slot` (+ `"slot": n`) | the scene assigned to slot `n` |
| `source` (+ `"source": i`) | source `i` (its index in `sources`) |


| layout | cells |
| --- | --- |
| `{"preset": "pgm_pvw_grid"}` (default) | PVW and PGM on top, slots 0–7 below in two rows of four |
| `{"preset": "source_pages", "page": 0}` | one page of source cells, 12 per page (2 × 6 portrait, 4 × 3 landscape): page `page`, 0 by default |
| `{"cells": [{"role": "slot", "slot": 0, "x": 0, "y": 0, "w": 540, "h": 960}, ...]}` | exactly these: even `x`, `y`, `w`, `h` inside the canvas, slots numbered 0 to n−1, each once; any number of `pvw` and `pgm` cells, including none |


| field | default | meaning |
| --- | --- | --- |
| `layout` | `{"preset": "pgm_pvw_grid"}` | the layout the bus starts with |
| `layouts` | `source_pages`, and `pgm_pvw_grid` when `layout` has a `pgm` cell | further layouts the control page offers besides `layout` (at most 16) |
| `scenes` | none | slot assignments by slot index, `null` for an empty slot; padded with `null` to the layout's slot count |
| `max_layers` | `max_compositor_layers` | Fixed layer budget for PVW reserves, slots, sources and PGM; oversized layouts are rejected. |
| `latency_ms` | program latency | AUX playout buffer; combined with PGM delay must remain below six AUX frames. |
| `pgm_delay_frames` | 1; 2 at 50/60 fps AUX | Delay only the PGM tile. Bus latency + delay must exceed program latency by at least one program frame, and remain below six AUX frames. |
| `pvw_align` | `program` | Change PVW alongside Program, or `pgm_tile` to align with the delayed PGM cell. |
| `label` | `Program preview`, `Multiviewer` or `Aux <id>` by its initial layout | the bus's name on the control page |
| `full_rate` | `false` | Keep canvas rate above 30 fps; increases compositor/encoder work. |
| `mode` | `"follow"` | `"follow"`: a `mixer_pvw_follow` node writes composition from slot/layout/page. `"external"`: clocked compositor + outputs only; the client sets the picture with `mixer.aux_composition` (studio monitor buses). External mode does not freeze `mixer.scene`. |

## Known limitations

- **256 sources per show, or 255 with an aux bus that can draw the program.** Every
  source is a pad on the compositor; a bus with a `pgm` cell in its `layout` or
  `layouts` (by default, a `pgm_pvw_grid` bus) reserves one additional pad for PGM. 8-bit or 10-bit makes no difference;
  scenes and aliases are free. Sources cannot be added while running: the
  pads are wired at build time. A document with more sources is rejected at load.
- **16 boxes per scene** in the built-in `--input` layouts; a `--config` scene has no box limit.
- **All sources run all the time.** A source not on screen is still decoded
  and converted. Budget GPU for the whole catalogue, not the scene.
- **`--input` with more than 32 files** switches to a router that converts
  only the 16 on-screen sources. It needs all inputs in one size, format and
  frame rate, and it does not take `v210` or browser sources.
- **The mixer sends 4:2:0 to NVENC.** The `nv16` and `p210le` canvases preserve 4:2:2 through compositing. Each H.264 or HEVC rendition converts to 4:2:0 on the GPU.
- **HLG and PQ need a 10-bit canvas.** Browser pages are SDR only.
- **Alpha sources are SDR graphics, decoded on the CPU** (but for key and fill pairs, which take two GPU decoder
  sessions instead). Their layouts are packed 8-bit RGB(A) (`rgba`, `bgra`,
  `argb`, `abgr`) and planar Y'CbCr with alpha (`yuva420p`, `yuva422p`, `yuva444p` at 8 to 16 bits); 16-bit RGBA,
  gray with alpha, planar GBRA and float (16-bit PNG, CineForm, UT Video, EXR) and paletted PNG play through
  a fallback that converts each frame to RGBA on the CPU first (more CPU per source; `mixer.alpha_status`
  shows `layout: "fallback"`). A key and fill pair is two video files: a pair of live feeds (NDI, MXL) is not
  supported. WebM VP8/VP9 alpha needs an
  FFmpeg with libvpx (`alpha.decoder: "libvpx-vp9"`). Converted sources are stored as `canvas.alpha_layer` says:
  `auto` (the default) is `yuva` on `p010le`/`p210le` and `bgra` on `nv12`/`nv16`. `bgra` is 8-bit premultiplied,
  so a 10- or 12-bit ProRes 4444 loses its extra bits and a key on a 10-bit canvas lands up to 2 to 3.5 codes off;
  `yuva` stores the canvas's own format with alpha planes: a keyed sample within one code of the nearest code to
  the exact blend (at most 1.4 codes from the exact value: the layer is stored at canvas depth), and where soft keys
  overlap a few samples in ten thousand up to two. A `yuva` key costs an eighth to a quarter more GPU than a `bgra`
  one; set `bgra` on a 10-bit show that prefers that cost to the accuracy. A `yuva` source placed 1:1 moves to
  an even x (and y on 4:2:0) by at most one pixel. Keys draw on every `working_format` (`nv12`, `nv16`, `p010le`,
  `p210le`).

More than 256 pads and runtime source addition are not supported.

## Generating one

[make_config.py](../../../pyplumber/mixer/tools/make_config.py) emits the built-in layouts as JSON,
with `"filter": "area"` on the grid items as the generic CLI draws them:

```sh
python3 -m pyplumber.mixer.tools.make_config --fps 30 cam0=/media/camera.mp4 > mixer.json
```

For generated workloads use a [recipe](recipe.md). Other mixer applications use
`pyplumber.mixer.build_application` directly; see the [base API](../../../doc/mixer.md).

## Input cadence and colour-tag guarantees

Mixer file sources retain native cadence; the compositor samples them at the
canvas rate. Keep rational source rates exact (for example `30000/1001` or
`60000/1001`) instead of substituting decimal approximations. The input
`realtime` node still paces/rebases timestamps, using a 1/120000 time base.
Per-input `force_fps` is omitted; output/AUX normalization remains. The shared
input helper's default normalized behavior for other applications is unchanged.
Browser sources retain their separate timestamp smoothing/repeat chain.

`canvas.raw_upload: "direct"` reads each NV12/P010 file with one
`raw_video_file_cuda` node, which uploads from page-locked memory and stamps the
declared YUV tags itself. `"pinned"` uses patched FFmpeg's `hwupload_cuda`, as the
v210 builder always does; those two stamp the tags in the upload graph. The
application bypasses a standalone tag-only colour filter only when no user filter
or processing callback can invalidate that promise. Real colour conversion and alpha processing remain. A source
`transform` preserves the tags, while an arbitrary `filter_graph` or
`process_source` callback disables automatic eligibility.

The library's `color_tagged` source contract is not a request to infer colour
from content. See [the mixer API](../../../doc/mixer.md#pacing-loops-and-redundant-colour-tags)
when integrating custom inputs in another repository.
