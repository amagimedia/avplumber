# FFmpeg patch series

`9/` is the one patch series. It targets the official FFmpeg 9.1 release
(`n9.1`, commit `74e4393595cf2b5857f0da925c4e0dd74ea306e5`), with libavcodec 63,
libavfilter 12 and libavutil 61, and includes opt-in pinned CUDA upload and GPU v210
unpacking. It does **not** apply to release n9.0.2; that release also lacks the
opaque CUDA array decode path.
`9/bases.env` pins the base commit and the exact patched tree; `patch_count` guards
against stray files.

```bash
deps/ffmpeg/apply.sh <ffmpeg-checkout>
deps/ffmpeg/verify.sh n9.1 <ffmpeg-repo>
```

Build it with nv-codec-headers **n13.1.15.0**
(`0a6fba9a2820628b8103464f4c8753ee05838baa`) to enable its SDK 13.1 CUARRAY path.
The Fedora mixer Dockerfile fetches both pinned revisions.
Rebuild avcpp, the AVP binary and Python module against the selected library ABI, and
keep runtime library selection consistent.

## What the series changes

Live SRT outputs with explicit positive `linger` drain the sender buffer and
keep the connection open for the negotiated peer latency plus two measured
RTTs, within that total linger deadline. This protects the receiver's final
TSBPD-buffered packets; asynchronous socket linger alone does not. Timeout is
reported as an error. Unset/zero linger, SRT inputs and file-mode sockets retain
their previous close behavior. See the upstream [live shutdown discussion](https://github.com/Haivision/srt/issues/2760#issuecomment-1625033028).

The series carries seven custom CUDA filters: `convert_cuda`, `crop_cuda`,
`overlay_many_cuda`, `pad_cuda`, `transition_cuda` (including 10-bit and dip),
`tonemap_cuda` and `band_blur_cuda`, plus the RFC 4175, V4L2, optional NDI input
and AArch64 patches, and the opt-in [libmxl demuxer and muxer](#the-series)
(`--enable-libmxl`; nothing of it is compiled otherwise). Notes:

- NPP compatibility is omitted because upstream removed NPP filter support.
  `--enable-libnpp` now only warns and does nothing. This is a feature removal
  for consumers using NPP; the mixer demo already disables it.
- CUDA frame formats are checked generically upstream, including YUVA444P,
  so the old format-list addition is redundant.
- Upstream `scale_cuda` has a new antialiasing/filter path and already clips
  and rounds scaled samples. Keep that implementation; port explicit texture
  edge clamping and the stable Lanczos coefficient calculation without the
  old duplicate sample-conversion helpers. Pixel-reference and timing tests
  must cover the changed upstream scaler.
- Registration context and the AArch64 helper insertion point changed.
  The retained CUVID intra-only patch still recognizes the existing
  `gop_size=100000` convention to set `ulIntraDecodeOnly`, with the existing
  decoder-initialization logging.
- `0012`, `0014a` and `0014b` are the NVDEC changes as prepared for upstream, without
  the `Changelog`, `doc/APIchanges` and library version hunks of those submissions:
  they number entries after the 9.1 release and do not belong on its tag. They
  change no default: each control is an `hwaccel_flags` opt-in, and both flags are
  rejected for caller-supplied frame pools and other NVDEC output modes. The mixer
  sets both (`pyplumber/mixer/config.py`); any other decoder using `unsafe_output`
  must opt in the same way. Linear CUDA, CPU and copying CUARRAY modes are unchanged.
- `extra_hw_frames_only` makes NVDEC zero-copy CUARRAY output honor the
  `options.extra_hw_frames` budget, already included by FFmpeg's frame-context
  setup, instead of reserving another 16 surfaces. It needs a nonnegative budget, and
  pools above the registration limit fail before allocating arrays. Without the flag
  upstream's padding and capping apply. Three extra frames are the opt-in source default, in addition to codec and
  FFmpeg working surfaces, not a full-mixer sizing recommendation. The measured
  192-input / 20-output graph used eight extras (17 surfaces for its HEVC
  clips); 28 outputs needed twelve extras (21 surfaces). Twelve total surfaces
  exhausted during 20-output startup, and seventeen exhausted with 28 outputs.
  Size a fixed pool for the
  complete downstream graph. The FFmpeg CLI adds its own queue allowance, so
  CLI pool counts are not directly comparable to an AVP decoder node.
- `private_stream` gives each internally allocated zero-copy CUARRAY pool a private
  nonblocking CUDA stream, sharing the parent CUDA context; `0014a` adds the
  device-owned stream it uses (`AVCUDADeviceContext.create_stream`). The output frames
  expose that producer stream through their device context so consumers can order
  reads with events. This path requires `cuvidDecodePictureAsync`; it does not
  fall back to synchronous decoding.
- `0023` lets a stream take over a closed decoder's session: with unsafe CUarray
  output, `get_format()` may set `hwaccel_context` to an output frame of that
  decoder, which is what keeps the session alive. A session that does not fit
  (codec, coded size, format, fewer surfaces than needed) is ignored with a warning.
  The surface indices stay with the session, so frames of the old stream that
  consumers still hold keep their surfaces. It also adds
  `AVCUDAFramesContext.cuarray_free_pace_us`, a rest between the surfaces of a pool
  being freed, so that freeing one does not hold the driver lock end to end.

- The HEVC decoder does not clear its five per-picture software tables
  (`horizontal_bs`, `vertical_bs`, `cbf_luma`, `is_pcm`, `tab_slice_address`,
  about 650 KB for a 1080p picture) when a hwaccel decodes the frame. Only the
  software CTB decode and its loop filters read them, and with a hwaccel
  `decode_slice_data()` returns before either runs. On NVDEC HEVC sources the
  clears were a quarter of the decoder thread's CPU. Software decoding is
  unchanged.
- `0031`: a frame `tonemap_cuda` forwards unchanged in auto mode (the input
  already in the output's transfer, depth and chroma layout) takes the filter's
  frames context, as every frame on its output link must (`hwdownload` rejects any
  other), but its buffer stays in the pool of the context it came with. A pool
  frees its buffers through its frames context, and a frame's `hw_frames_ctx` is
  what keeps that context alive; the filter used to drop that reference. A decoder
  that closed while a compositor still held its last pictures was therefore freed
  under them, and dropping the last picture ran `cuda_buffer_free()` on freed
  memory: the mixer's crash in `frame_retirement` after a source group restart.
  The forwarded frame's buffer now holds the original buffer and a reference to
  its context, released in that order; nothing is copied. So the last picture a
  consumer holds keeps its producer's pool allocated until it is dropped.
  `tests/cuda/smoke_source_restart_frames.py` restarts a source under a compositor
  that holds its pictures.
- `0032` adds a connection watchdog to `libndi_newtek`. With `disconnect_timeout`
  set, sustained SDK disconnection fails the read with `ETIMEDOUT`. The default
  is disabled. The device reports connection state, received and dropped video
  counts and reconnects via the `NDIS` control message during reads, even when
  no picture arrives. The optional `video_only` mode skips audio capture so the
  first packet of a graphics input can supply its video parameters.
- Upstream rejects a frame whose size differs from its link's (since
  `f2bf7a2440`). A writable copy of a decoded hardware frame comes from the
  decoder's pool, whose surfaces have the coded size (1920x1088 for 1080p
  HEVC), so CUDA filters fed by NVDEC that copy their input or make it
  writable (`overlay_cuda`, `transition_cuda`) failed. Pool frames from
  `ff_default_get_video_buffer2()` and `av_frame_make_writable()` now keep
  the requested size.

CUARRAY is a separate opt-in pixel format. Linear `AV_PIX_FMT_CUDA` and CPU
decoding remain upstream options. The series permits `scale_cuda`
to forward matching-size, matching-format CUARRAY frames with passthrough enabled.
Array resizing or format conversion fails explicitly; the scaling kernels are
unchanged. Identity passthrough returns before loading unused scaling kernels.
The `pad_cuda`, `crop_cuda` and `transition_cuda` extensions consume NV12/P010/P210
arrays and produce ordinary linear CUDA output. Pad and transition sample array
planes; crop copies its rectangle directly into the final output. Mixed
array/linear transition inputs and different producer streams in the same CUDA
context are supported without an intermediate image copy. Completion fences
keep source frames alive through GPU reads. `tonemap_cuda` likewise reads arrays
in its color/depth/chroma conversion kernel and writes the final linear output,
without an intermediate input image. Declared identity conversions with no format
request preserve opaque frames; auto mode negotiates stable linear output and
retains zero-copy identity only for linear input. Known matching source colors
should bypass the conversion filter to preserve opaque storage. Other custom
filters retain their existing linear-input contracts; array support is not
enabled globally.
Upstream supplies a GPU-to-GPU
`av_hwframe_transfer_data()` path into a linear CUDA frame; its CUDA context
does not supply the map callbacks needed by `hwmap`. Direct array consumption
needs an explicit compatible consumer and lifetime handling. Do not label
array handles as linear device pointers or enable opaque output globally.

`verify.sh` proves exact patch application only. Compilation, custom-filter
pixel tests, CPU/linear-NVDEC regressions and resource/latency comparisons on an
NVIDIA host are separate acceptance gates; patch application is not evidence
of a performance improvement.

The [L4 capacity validation](../../doc/research/2026-10-03-cuarray-capacity.md)
records the matched 20-output comparison and 28-output capacity result, including
fixed-pool sizing failures and the zero-copy boundary.

## The series

The first ten patches, in order:

1. **swscale aarch64 ARGB→YUVA420P** — uses `SwsInternal`/`opts` and the
   unscaled callback signature; algorithms unchanged.
2. **CUDA composition suite** — `convert_cuda`, `crop_cuda`, `overlay_many_cuda`,
   `pad_cuda` (intentionally replaces upstream's), `transition_cuda`, plus the
   scaling-edge/overlay-context fixes and YUVA444P CUDA frames.
3. **NVDEC intra-only handling.**
4. **RFC 4175 RTP frame handling.**
5. **V4L2 source timestamps.**
6. **NDI input** — the `libndi_newtek` input device, receiving audio and video
   with the official NDI 6.4 SDK (`--enable-libndi_newtek`; nothing of it is
   compiled otherwise). `install-ndi-sdk.sh` installs the checksum-pinned SDK
   under `/opt/ndi/6.4`, which accepts its license; build the Fedora mixer image
   with `--build-arg ENABLE_NDI=1` to include it.
7. **10-bit CUDA transitions** — YUV420P10/422P10/444P10, P010 and P210 (plus
   8-bit 4:2:2/4:4:4) in a word-sample `transition_cuda` kernel.
8. **`tonemap_cuda`** — SDR BT.709 / HLG / PQ conversion on CUDA semiplanar
   frames (NV12/P010 4:2:0, NV16/P210 4:2:2, resampled in the same pass) in
   both directions: display-light conversion with configurable SDR
   white and HDR peak, HDR-to-SDR operators with a knee parameter, automatic
   per-frame contract resolution (untagged frames are BT.709 SDR), zero-copy
   identity frames and fixed NV12/P010 output storage.
9. **`band_blur_cuda`** — configurable vertical-band blur and luma gradient
    on NV12 CUDA frames; pixels outside the band are unchanged. Carries forward
    the filter from `1876208` and its FFmpeg 8.1 adaptation in `6dcda46` without
    changing its kernel or option defaults.
10. **`transition_cuda` dip** — mode `dip` fades main to a solid colour over
    alpha 0–0.5 and the colour to overlay over 0.5–1; the runtime `color`
    option takes `Y:Cb:Cr` as 8-bit limited-range codes (fractions allowed),
    which the filter scales to each frame's depth and range. A dip sample
    reads only the picture still visible, none at 0.5; fade and wipe modes
    are unchanged.

### MXL shared-memory transport

Patch `0026` imports the MXL muxer, demuxer and tests from
[CBC's FFmpeg fork](https://github.com/cbcrc/FFmpeg/tree/16abbf041307fd08db2566e488c1f4e0714a158a).
Build the Fedora mixer image with `--build-arg WITH_MXL=1` to include the SDK.
The image runs `fate-mxl-video-encdec`, which publishes five v210 frames and
checks the decoded hashes. AVPlumber's existing `input` and `output` nodes
select the transport with `format="mxl"`.

Outside the fork's own files, `0026` only adds the `configure`,
`libavformat/Makefile` and `allformats.c` registration for this series.
Patch `0027` resumes at the end of the preceding packet after a ring reset, so
PTS stays monotonic. Patch `0028` starts tail reads at the oldest readable
grain in SDK 1.1.0. The five-frame FATE fixture uses six slots
because the SDK reserves one for the next write. Its hashes match a direct
v210 encode and decode.

To move the pin, apply `0001`–`0025`, run `git restore --source=<pin>` on the
fork's files listed in `0026`'s diffstat, keep `0026`'s registration hunks,
commit, re-apply `0027`–`0029`, regenerate the series with
`git format-patch --zero-commit --no-numbered --no-signature`, then update
`9/bases.env` from `verify.sh`.

## Notes

- `AVFrame.pkt_pos` is gone: `transition_cuda`'s legacy `pos` expression
  variable evaluates to `NAN`; `crop_cuda` guards it by API version.
- The `C` command-support marker left `-filters` output; the mixer Dockerfile
  checks the transition's runtime `mode` and `color` options and the `dip`
  mode in filter help instead.
- FFmpeg validates CUDA input formats at filter init, so the AVP filter node
  attaches `hw_frames_ctx` / `hw_device_ctx` between allocation and
  initialisation (segmented graph parser); the metadata-driven crop node does
  the same.
- When reusing a build tree with different GL flags, rebuild
  `deps/cuda_loader/cuda_drvapi_dynlink.o`; a loader built without GL lacks the
  EGL function-pointer variables, and linking `libcuda` directly to paper over
  that crashes during DMA-BUF import.

## Validation

Compilation, linking and filter registration are the acceptance criteria for
the series itself; runtime behaviour is covered by the demo and `tests/cuda`
suites. The AArch64 path is not compiled in the demo images, and NDI only with
`ENABLE_NDI=1`; `WITH_MXL=1` and `ENABLE_NDI=1` may be combined.

For the band-blur pixel smoke on an NVIDIA host (requires NumPy):

```bash
python3 tests/cuda/smoke_band_blur.py /path/to/patched/ffmpeg
```

This synthetic-input test intentionally uploads/downloads frames to compare
identity, band boundaries, luma gradients, neutral chroma and blur-radius
endpoints. For a GPU-native decode/crop/filter/encode check, use
`tests/cuda/smoke_crop_filter_chain.py --band-blur` with a bounded video fixture.

## Pinned CPU-to-CUDA upload

The series extends `hwupload_cuda` with `pinned=1` for
software NV12/P010 frames and RGBA with alpha preserved,
which the mixer uses for decoded alpha wipes. It reuses the supplied filter CUDA device, copies
active pixels into reusable pinned host staging, and uploads on a private
nonblocking stream. The default transfer path is unchanged. An event orders
writes into recycled output frames after readers on the device stream, and
stream synchronization completes each output before it is forwarded. This
preserves the custom packet uploader's synchronization contract; moving it
into FFmpeg does not by itself eliminate driver locks or CPU waits.

`hwupload_cuda=v210_width=<picture-width>` accepts rawvideo/gray frames whose
width is the packed v210 byte stride, a multiple of 32 (the standard row is
padded to 128). It uploads the packed bytes and unpacks them on the GPU, without
CPU v210 decoding, into `v210_format`: `p210le` (the default, every code as it
is), `nv16` (8-bit 4:2:2), `p010le` or `nv12`, written by the one kernel pass with no P210
intermediate. A thread owns 12 pixels of one row (of the row pair for 4:2:0):
two aligned 128-bit loads a row, word-sized stores. NV12 and NV16 samples are rounded; a
4:2:0 chroma row is the rounded mean of its two rows, of the chroma row's own
field in a frame flagged interlaced. A `scale_cuda=format=` after the unpack
instead re-reads the P210 frame on its filtered path (bicubic, a horizontal and
a vertical pass through an intermediate) and is field-unaware. This mode implies pinned
staging and requires NVCC or CUDA LLVM at build time; ordinary pinned upload
does not require a CUDA compiler. Set color and chroma tags with `setparams`.
The mixer uses this mode for v210 files and, with `canvas.mxl_reader: "demuxer"`,
for MXL sources, unpacking into the canvas's storage when the source's colour is
the canvas's, and `pinned=1` for pinned NV12/P010 sources. An MXL source is read
by `raw_video_file_cuda` by default, which launches the same kernels from
`src/nodes/hwaccel/v210_pack.cu`: the two copies are to be kept alike.

On an NVIDIA host, `tests/cuda/smoke_nv12_input.py` checks both ordinary and
pinned uploads, looping timestamps, and exact v210 samples including padded
rows. `tests/cuda/smoke_rgba_upload.py` verifies FFmpeg 9 RGBA uploads, alpha,
negative row strides and GPU consumers. `tests/cuda/benchmark_raw_upload.py` compares pinned and pageable filter uploads
with matched input counts, pacing and downstream GPU reads. CPU comparisons
must also retain the same output frame rate.
