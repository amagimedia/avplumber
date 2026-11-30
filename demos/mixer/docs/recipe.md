# Demo recipes

A recipe generates test media and a [mixer show](config.md). Setup handles this
automatically; for manual preparation on the NVIDIA host:

```sh
python3 -m demos.mixer.prepare_demo media/demo.json --media-dir media
python3 -m pyplumber.mixer.cli --config media/mixer.demo.json --janus-output
```

Edit `media/demo.json`; `media/mixer.demo.json` is generated. Preparation needs
NumPy and FFmpeg with NVENC. `--runtime-media-dir /media` writes container paths.

## Counts and proportions

| Field | Meaning |
| --- | --- |
| `source_count` | Independent source chains; hardware/profile limits also apply |
| `scene_count` | Number of named scenes, independent of source count |
| `inputs[].weight` | Relative share of sources; zero disables the entry |
| `layouts` | Layout names and relative shares of scenes |
| `seed` | Reproduces scene selection and geometry |
| `canvas` | Dimensions, rate, format and color; see [config](config.md#canvas) |
| `generation` | `seconds` (default 2), optional source `width` and `height`; `short`: quarter-length graphics pack loops |
| `alpha_background` | Allocated video source used behind transparent pages |
| `renditions`, `clean_rendition`, `aux_buses`, `dsk` | Output/key settings copied into the show |
| `graphics_pack` | `{"gallery": true \| false}` adds the [broadcast graphics pack](../../mixer_alpha/README.md) (11 file graphics with alpha as sources, 7 keys, 11 scenes, 12 with the format gallery's 16 more sources, and a stinger wipe) over the first six sources without alpha; landscape 8-bit 4:2:0 (`nv12`) canvases only. Its package and ticker keys start on unless `dsk` lists pages. Omitted or `false`: no pack. Setup's **Broadcast graphics pack** toggle |
| `scene_edits` | Per scene id, the edits the web UI's Scene card applied live and Setup keeps for a restart; the planner applies them before the show is parsed (`pyplumber/mixer/scene_edits.py`): `flatten` (true/false), `added` (`[{"id", "source": <scene or source id>, "place": "full" \| "lower_third" \| "ticker" \| "top_left" \| "top_right" \| "bottom_left" \| "bottom_right" \| "custom", "box"?: {x, y, w, h}, "on"?}]`) and `removed` (item ids). `full` puts a scene where it was authored, 1:1, and a source over the canvas. An edit of a scene the show no longer has is dropped |
| `browser_frame_queue` | Ordinary capture's outstanding-frame limit: 1–9, default 9. Formerly `browser_ring_size`, still read. See [configuration](config.md) |

Largest-remainder rounding makes the weighted allocations sum to the total;
ties follow recipe order. Weights summing to `source_count` give exact counts.
The graph accepts 256 sources, or 255 with an AUX program pad. Setup also
applies the selected [instance profile](../instance_profiles.py).

## Example presets

- [demo.example.json](../demo.example.json): generated video, no browsers.
- [demo.equal.json](../demo.equal.json): video and browser sources with equal weights.
- [demo.browser-alpha.json](../demo.browser-alpha.json): transparent overlay checks.

Copy a preset to `media/demo.json`, edit it, then restart the Compose mixer.
Disable `alpha_overlay` layouts if there are no browser inputs; remove
`alpha_background` if its source no longer exists.

## Input entries

Every entry has an `id`, `kind` and `weight`.

| Kind | Fields |
| --- | --- |
| `generated` | `color`: `sdr`/`hlg`; `chroma`: `420`/`422`; optional `pattern` or `patterns` |
| `browser` | `url` or `pattern: "alpha"`; optional `width`, `height`. The alpha pattern defaults to a centered static transparent card; `motion: "dynamic"` enables the moving preset (`"static"` restores the default). `motion: "half"` alternates six seconds moving and six seconds paused, resuming at the held position. Intentional holds use `on_change` delivery accounting. |
| `file` | `path` relative to media directory; optional `color` |
| `download` | Direct media-file `url`; optional `color` |

Generated 4:2:0 media defaults to H.264 for SDR and HEVC for HLG. Set `codec`
to select encoded storage, or `storage: "nv12"` / `"p010"` for raw uploads.
`mxl: true` on a 4:2:0 input without `storage` makes each of its sources an MXL flow that
`mxl_writers.py` publishes from the source's clip, which is then stored as packed v210 (`codec` and `gop` do not apply) ([MXL sources](../../../doc/mixer.md#mxl-sources-and-outputs)).
`ndi: true` on an SDR 4:2:0 input instead makes each of its sources an NDI source that the same process
(`ndi_senders.py`) sends on this host from the source's clip, stored as packed UYVY; the setup puts the
full NDI names (machine and stream) in the show once the senders report them ([NDI sources](../../../doc/mixer.md#ndi-sources)).
The NDI SDK encodes and the mixer decodes each one on the CPUs, about 0.7 of a core per 1080p30 source,
so an instance profile offers only a few (`ndi_sources`: 3 at 25/30 fps on the L4's 12 vCPUs), and a
show has MXL or NDI sources, not both.
`codecs` (a list, like `patterns`) gives the group's sources codecs in turn, and
`gop` or `gops` their reference structure: `low_delay` (the default: two references,
no B-frames) or `b_frames` (three B-frames in a pyramid over four references). Setup's
`decode_mix` setting uses these on the SDR 4:2:0 group (`h264`, or `mixed` for both
codecs and both structures); HLG clips stay HEVC. Generated 4:2:2 uses v210. Encoded
entries may select `decode_storage: "cuarray"` and `extra_hw_frames`; see
[decoder requirements](config.md#sources).

Interlaced inputs cannot be generated: NVENC codes frames only. A `file` or
`download` entry with `interlaced: true` (and optionally `decoded_format`, `nv12` by
default) is decoded on linear CUDA and deinterlaced per source (`deinterlace` in
[sources](config.md#sources)); a 1080i H.264 transport stream from a broadcast encoder,
or `x264 --interlaced --tff`, with its parameter sets in band, is the sample to supply.

## Generated media

Each generated source has a separate file with its ID burned into moving frames.
Assets and two alpha wipes are cached under `media/`. Scene-only changes reuse
assets; changing dimensions, rate or storage generates new ones. Unused assets
are not pruned. Raw loops consume disk/cache space and upload bandwidth every frame;
`resident` additionally retains each loop in page-locked host memory to avoid
repeated file reads after the first pass.

## Scene compositions

Layouts: `fullscreen`, `grid_2`, `grid_4`, `grid_8`, `grid_16`, `grid_32`,
`grid_64`, `pip`, `random`, `alpha_overlay`. Grid orientation follows the canvas;
later items draw above earlier ones. Alpha layouts require video and browser inputs.
Grid items ask for `"filter": "area"`: every source pixel under a cell counts, so
shrunk cells do not alias (a 2:1 or enlarged cell is one bilinear tap); the other
layouts draw bilinear.

## Movie inputs

A `file` or `download` entry may allocate only one source; duplicate clips are
rejected. For capacity comparisons use separate clips of at least 1080p25 and
record attribution/license with each URL. See the [HTML cookbook](https://amagimedia.github.io/avplumber/demos/mixer/docs/cookbook/)
for workload rules and implementation notes.

## Capacity fixtures and mixed-rate correctness

The balanced capacity recipe generates a show at its chosen canvas rate. It
does not by itself test a mixture of native source rates. Use
[the mixed-rate smoke](../../../tests/cuda/smoke_mixed_fps.py) on an NVIDIA host
for that check, and keep its small barcoded fixture separate from full-resolution
capacity results. Generated source counts include reserved browser keys when
comparing them with profile totals; the 192-source CUarray profile has
188 catalogue sources plus four keys.
