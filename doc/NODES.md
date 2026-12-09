### `input`

Live ingest: reads one input once, forward, as it arrives (SRT, UDP, RTP, RIST, RTMP, RTSP, an MXL
or NDI flow). It has no seeking or playback control and keeps the source's own timestamps. It may
also read a file once, front to back, when nothing plays it back. Use `input_rec` for files,
recordings and replays. In Python, `pyplumber.live_inputs.is_live_input` decides from the URL
which of the two reads it; a live feed its URL does not show (a FIFO, live HLS) is named live by
the caller.

1 output: `av::Packet`

-   `url` (string of URL)
-   `options` (dictionary) - options for libavformat
-   `timeout` (float, seconds) - packet read timeout
-   `initial_timeout` (float, seconds) - URL open timeout
-   `wait_for_video_headers` (bool, default false) - on a live MPEG-TS input, keep reading
    the same connection if stream discovery ends before the first video stream has dimensions
    and a pixel format. Discard incomplete probe windows. The initial timeout covers the entire wait.
-   `eof_mode` (`drain` (default) or `none`) - whether the end of the input sends an EOF marker downstream
-   `stop_delay` (int, milliseconds) - time to wait after the EOF marker before finishing
-   `routing` (dictionary of string => string) and `streams_filter` (string) - as in `demux`, given instead
    of `dst`: each routed stream goes straight to its own queue

Runtime control: `node.object.set <name> request-eof true` ends a live input whose publisher has
finished: as on `input_rec` (below), it drains the buffered packets, then sends EOF and finishes.

### `decklink_input`

1 output: `av::Packet`

Blackmagic DeckLink SDI/HDMI capture through FFmpeg's `decklink` input device. The FFmpeg in use
must be built with `--enable-decklink` against the DeckLink SDK (see
[DeckLink I/O](../README.md#decklink-sdihdmi-io)); without it the node fails to create and says so.
Packets carry raw video (v210 for `raw_format: "yuv422p10"`, otherwise UYVY 4:2:2) and PCM audio, so
decode them like any other capture:

    node.add {"type": "decklink_input", "device": "DeckLink SDI 4K", "dst": "capture"}
    node.add {"type": "demux", "src": "capture", "routing": {"v:0": "video", "a:0": "audio"}}
    node.add {"type": "dec_video", "src": "video", "dst": "frames"}
    node.add {"type": "dec_audio", "src": "audio", "dst": "samples"}

The card is selected by the name printed by `ffmpeg -sources decklink`, which the node logs with
`"list_devices": true` (node creation then stops), not by an index. Unlike `input`, a live capture
never ends by itself: `eof_mode` is `none` and both timeouts default to waiting forever.

-   `device` (string) - mandatory, display name or unique handle of the card (alias: `url`)
-   `format_code` (string) - fourcc of the video mode (`ffmpeg -f decklink -list_formats 1 -i <device>`
    lists them, or pass `"list_formats": true`). Without it the mode is detected from the signal when
    the node opens, which needs a locked signal
-   `raw_format` (string, default `auto`) - pixel format the card returns: `auto` and `uyvy422` are
    8-bit, `yuv422p10` is 10-bit v210 and is what an SDI workflow should use, `argb`, `bgra` and
    `rgb10` are computer formats
-   `video_input` (string) - `unset`, `sdi`, `hdmi`, `optical_sdi`, `component`, `composite`, `s_video`
-   `audio_input` (string) - `unset`, `embedded`, `aes_ebu`, `analog`, `analog_xlr`, `analog_rca`,
    `microphone`
-   `channels` (int, 2, 8 or 16, default 2) - number of embedded audio channels to capture
-   `audio_depth` (int, 16 or 32, default 16) - bits per audio sample
-   `video_pts`, `audio_pts` (string) - timestamp source: `audio`, `video`, `reference`, `wallclock`,
    `abs_wallclock`
-   `timecode_format` (string) - `none`, `rp188vitc`, `rp188vitc2`, `rp188ltc`, `rp188any`, `vitc`,
    `vitc2`, `serial`, `rp188hfr`; `wait_for_tc` (bool) drops frames until a timecode arrives
-   `signal_loss_action` (string, default `repeat`) - `none`, `bars` (only in an 8-bit `raw_format`) or
    `repeat`, which holds the last frame and is the default so that a 10-bit capture keeps sending
    frames without a signal
-   `timestamp_align` (duration), `queue_size` (int), `enable_klv` (bool), `teletext_lines` (int),
    `duplex_mode` (string) - passed to the device as in FFmpeg
-   `list_formats` (bool) - logs the modes the card supports and stops node creation
-   `options` (dictionary) - anything else, passed to libavdevice as is
-   `timeout`, `initial_timeout` (int, seconds, default `-1`) - wait forever for a packet or for the
    device to open

### `dektec_input`

1 output: `av::Packet`

DekTec SDI and SMPTE ST 2110 capture through FFmpeg's `dektec` input device. The FFmpeg in use must
include DekTec's device sources and be built with `--enable-libcdtapi` against CDTAPI (see
[DekTec I/O](../README.md#dektec-sdi--smpte-st-2110-io)); without it the node fails to create and
says so. The sources are in this repository's FFmpeg patch series; CDTAPI and the DekTec driver
remain external.

On an SDI port the packets carry `yuv422p10le` `wrapped_avframe` video and `pcm_s24le` audio, in as
many channels as the signal carries (up to 16), so decode them like any other capture. With `v210`
the video is `v210` packets instead, which can be recorded without a conversion. A SMPTE 2110 port
is selected with `url:v` and `url:a` and gives the same streams.

    node.add {"type": "dektec_input", "device": "2178000132:4", "dst": "capture"}
    node.add {"type": "demux", "src": "capture", "routing": {"v:0": "video", "a:0": "audio"}}
    node.add {"type": "dec_video", "src": "video", "dst": "frames"}
    node.add {"type": "dec_audio", "src": "audio", "dst": "samples"}

A port is addressed as `<serial>[:<port>]`; without a port the device uses port 1. The names are
printed by `"list_devices": true` (node creation then stops) and by `ffmpeg -sources dektec`. Unlike
`input`, a live capture never ends by itself: `signal_timeout` defaults to waiting forever and both
read timeouts default to `-1`. On a 3G level B port each field is a picture (50 to 60 a second),
with its own audio.

-   `device` (string) - mandatory, the card's serial number and port (alias: `url`)
-   `sdi_standard` (string) - the SDI standard to expect, e.g. `HD1080i29_97` or, for 3G level B,
    `3GB1080p50`; frames of another standard are left out. Unset: the standard the card detects
-   `v210` (bool, default false) - give SDI video as `v210` packets instead of `wrapped_avframe`
-   `smpte2038` (bool, default false) - give the ancillary data as an `smpte_2038` data stream
-   `signal_timeout` (duration, default `-1`) - how long to wait for an SDI signal; negative waits
    without a limit
-   `timestamp_align` (duration) - start capture at a multiple of this wall-clock duration
-   `threads` (string/int, default `auto`) - threads the SDI parser takes a frame apart over
-   `url:v`, `url:a`, `url:a:0` ... `url:a:7` (string) - SMPTE 2110 stream addresses, e.g.
    `239.0.0.5:5678`; `nmos` with `nmos_registry` lets a controller choose
-   `pt` (int) - RTP payload type for SMPTE 2110, 96-127
-   `sample_rate`, `bps`, `n_channels` (int) - audio format for a SMPTE 2110 audio stream;
    `sample_rate` is 32000, 44100, 48000 or 96000, `bps` 16 or 24
-   `nmos_registry`, `nmos_label`, `nmos_host`, `nmos_port`, `nmos_wait` - NMOS registration
    (`--enable-libcdtapi-nmos`)
-   `list_devices` (bool) - logs the ports and stops node creation
-   `options` (dictionary) - anything else, passed to libavdevice as is
-   `timeout`, `initial_timeout` (int, seconds, default `-1`) - wait forever for a packet or for the
    device to open

### `input_rec`

1 output: `av::Packet`

Playback of files, recordings and replays: seeking, start/stop, loop, speed, pause and seek teams.
It opens and reads its input the same way as `input` (`url`, `options`, `timeout`, `initial_timeout`,
`wait_for_video_headers`); the other parameters control playback.

-   `url` (string of URL)
-   `options` (dictionary) - options for libavformat
-   `timeout` (float, seconds) - packet read timeout
-   `initial_timeout` (float, seconds) - URL open timeout
-   `live_delay` (float, seconds) - time to delay between latest available packet and currently displayed in live mode (default `1`)
-   `start_ts` (string) - start timestamp
-   `stop_ts` (string) - stop timestamp
-   `wait_for_video_headers` (bool, default false) - as in `input`
-   `loop` (bool) - if set to true, video will be played in a loop. A loop to the start seeks to the
    first video packet's decode timestamp (a transport stream with B-frames seeks by decode time, so the
    first picture's presentation time lies past the opening keyframe). A new pass that begins with a
    picture that is not a keyframe (a transport stream cut mid-GOP) is marked as a stream restart
    (packet side data): `dec_video` hands on the pictures it still holds, then resets, so no picture
    of the new pass predicts from the last one; FFmpeg then shows nothing until a keyframe. A pass that
    begins with a keyframe is not reset (an H.264 reset renegotiates the hardware decoder); after an
    open-GOP keyframe (HEVC CRA, H.264 recovery point) its leading pictures still predict across the loop
-   `loop_continuous_ts` (bool, default false) - with `loop`, shift each forward pass by the span of the previous one
    (earliest timestamp to latest timestamp + duration of the video stream, or of all streams in a file without video), so timestamps
    keep rising across loops instead of jumping back to the start. All streams get the same shift to stay in sync.
    Seek targets and `stop_ts` still refer to file timestamps, while output packets carry the shifted ones; intended for free-running loops.
-   `stop_delay` (int, miliseconds) - time to hold on last read frame before reporting end od processing
-   `seek_table` (string of URL) - file with fast-seek offsets (may be generated by the `output` node)
-   `ts_offsets` (string of URL) - file with timestamp offsets (may be generated by the `sentinel` node)
-   `timestamp_source` (string) - timestamp source used to synchronize multiple videos. Possible values are `wallclock` and `input`. Both values are calculated from the timestamps offsets file (`ts_offsets`)
-   `preseek` (float, seconds, default 0) - how many seconds to preseek back to increase chance of finding a keyframe, when seek to timestamp (`seek` command) is requested
-   `team` (string, name of instance-shared object) - if specified, seeks on the `input` nodes may be synchronized inside specified team 
-   `frame_metadata` (list of strings, default: all of them) - which keys the node stamps on the frames its decoders hand back:
    `video_ts`, `video_pts`, `input_ts`, `output_ts`, `wallclock_ts`, `wallclock`, `frame_no`, `frame_ts` on video frames
    (`frame_no`, and `frame_ts` from the table, need `seek_table`), `frame_ts` and `sample_rate` on audio frames.
    `realtime` reads `frame_no`, `frame_ts` and `wallclock` for its team and playback info and `speed_video` reads `frame_ts`;
    a graph that reads none of them may pass `[]` and spare every frame the stamping and every hop the dictionary copy
-   `routing` (dictionary of string => string) and `streams_filter` (string) - as in `demux`: each routed stream goes
    straight to its own queue, given instead of `dst`. Packets of streams without a route are dropped and the EOF marker
    goes to every routed queue. Spares the `demux` hop for a file whose streams the node reads anyway; `wait_for_keyframe`
    stays with `demux`

Runtime control: `node.object.set <name> request-eof true` interrupts further
input reads while keeping the producer alive to drain buffered demux/parser
packets. It then sends one common packet EOF and finishes (respecting
`stop_delay`), even if looping or ordinary EOF notification was disabled.
This is irreversible and intended for a running forward input whose live
publisher has finished but whose relay keeps the connection open. It preserves
normal downstream backpressure; the caller must keep consumers running and
enforce a shutdown deadline. `node.stop` remains an immediate abort.

### `realtime`

Rate limit output packets/frames to wallclock. This way, DTS (in
packets) or PTS (in frames) differences will equal wallclock differences
at this node's sink.

Also, allows inter-stream synchronization (as long as timestamps in them are synchronized) and automatic flushing if too much data is buffered in queues before this node.

This node is non-blocking.

1 input, 1 output: anything

-   `leak_after` (float, seconds) - if specified, bypass rate limiting
    after having input packets available immediately (in other words, at
    least one packet was always enqueued) for specified time. Intended
    for segmented inputs for which realtime node is useful to prevent
    bursts, while we don't want clock drift problems and missed segments
    in long running streams.
-   `speed` (float) - default 1, implemented by scaling wallclock's
    timebase (millisecond precision) so values between ~0.9995 and
    ~1.0006 are treated as 1.
-   `tick_period` (string of rational, seconds) - if specified and [`tick_source`](#non-blocking-nodes) is also specified, anti-jitter filter will be enabled, assuming that tick source emits a tick every `tick_period`. Generally should be set to 1/FPS, e.g. `1/60`. The filter maintains its own clock independent of wallclock, but will resync to the wallclock if it drifts too much. Without `tick_source`, pacing still follows wallclock, but a specified
    `tick_period` selects an internal time base of one quarter of that period.
    To choose only the time base, use `time_base`.
-   `time_base` (string of rational, seconds, optional) - the unit the node counts in and `set_pts`
    stamps in. Default: the millisecond wallclock time base. `1/120000` represents 1/30, 1001/30000,
    1001/60000 and 1001/24000 exactly. Nothing ticks at this rate: the node still wakes for a frame
    and for its release time. The clock it reads counts milliseconds, so a frame whose release time
    falls inside the current millisecond is released then, up to a millisecond early, and stamped
    with its exact time. Not together with `tick_period`. With a finer time base, set
    `negative_time_tolerance` and `discontinuity_threshold` explicitly, in seconds, to keep their
    durations; the built-in values assume milliseconds.
-   `set_pts` (bool, default false) - set PTS to wallclock timestamps corresponding to time when packets are outputted (or, more precisely, when they would be outputted if there was no jitter)
-   `forward_eof` (bool, default false) - pass the end-of-stream marker on to the output, in order behind the last frame and never stamped by `set_pts`. By default the marker is consumed here; a consumer that must tell the end of a file from a stalled producer (`clip_cache`) needs it. Do not enable it in front of a node that finishes on the marker unless that is intended.

Input tolerance parameters:

-   `negative_time_tolerance` (float, seconds) - default `0.25`. Do not
    resync if newly arrived packet should have been emitted at most that
    much time in the past. 0 to disable and always resync in such
    situation - effectively increasing latency until sufficient
    buffering for smooth output is achieved.
-   `negative_time_discard` (float, seconds) - if specified, if newly
    arrived packet should have been emitted at least that much time in
    the past, discard this packet. Discarding has lower priority than
    resyncing (`negative_time_tolerance`), so the value must be less
    than `negative_time_tolerance` to make sense, equal or higher values
    disable discarding.
-   `discontinuity_threshold` (float, seconds) - default `1`. If we need to
    wait for more than specified time, treat as discontinuity and
    resync. Default value may be unsuitable (too small) for multiple
    source synchronization in case more data is buffered.
-   `jitter_margin` (float, seconds) - default `0`. When (re)syncing, add
    this value to the time to be waited. This prevents frequent
    resyncing and visible jitter at the cost of higher latency. It makes
    sense only with unbuffered output (e.g. display)
-   `initial_jitter_margin` (float, seconds) - default = `jitter_margin`.
    `jitter_margin` to use for the first frame received after node start,
    after discontinuity or after `leak_after`-triggered bypass, **but
    not** after "*negative time to wait (...), resyncing*"
-   `tai_delay` (float, seconds) - the source's timestamps are TAI times, as
    `raw_video_file_cuda`'s of an MXL flow are, and each frame is released
    this long after its own time on this host's clock, never after its
    arrival: a frame that arrives later goes at once (or is dropped past
    `negative_time_tolerance`) and the next one is on time again. It fixes
    the offset of the node's `team`, which must be its own and carry no
    `sync`, at `CLOCK_TAI` - `CLOCK_MONOTONIC` minus the delay; a step of the
    system clock moves it along within a few seconds.

Inter-stream synchronization parameters:

-   `team` (string, name of instance-shared object) - if specified,
    realtime nodes with the same team will cooperate to have their
    output synchronized. Use only if timestamps are synchronized.
-   `master` (bool) - default `true`. Only masters are allowed to resync in
    case of discontinuity. A team can have multiple masters.

Automatic flushing parameters (experimental):

-   `input_ts_queue` (string, name of queue) - which queue should be treated as the beginning of buffering chain. Usually should be set to the output of the demuxer. If unspecified, automatic flushing is disabled.
-   `intermediate_queues` (list of strings) - list of intermediate queues that will be examined whether they contain packets
-   `max_buffered` (float, seconds, default 5.5) - start flushing when the buffering chain has more than this amount buffered (calculated as difference between timestamp of last packet inserted into the `input_ts_queue` and timestamp of the frame coming to this node)
-   `min_buffered` (float, seconds, default 0.5) - stop flushing when the buffering chain has less than this amount buffered, or `input_ts_queue` and `intermediate_queues` are all empty

For each passing packet, time to wait is computed (how long should we
sleep before outputting that packet, to maintain realtime output rate)
and different actions are performed based on its value

-   if **timeToWait &lt;= 0**:
    -   if **timeToWait &lt; -negative\_time\_tolerance**:
        -   resync and emit packet
    -   else if **timeToWait &lt; -negative\_time\_discard**:
        -   discard this packet
    -   else: /\* **-negative\_time\_discard &lt;= timeToWait &lt;= 0**
        \*/
        -   emit packet immediately
-   else: /\* **timeToWait &gt; 0** \*/
    -   if **timeToWait &lt; discontinuity\_threshold**:
        -   *normal behavior* - wait timeToWait and emit packet
    -   else: /\* **timeToWait &gt;= discontinuity\_threshold** \*/
        -   resync and emit packet

Note: This pseudocode omits `leak_after` logic.

Recommended options for encoding from segmented input (HLS, DASH):

-   speed: 1.01
-   leak\_after: segment length \* 2

Recommended options for displaying live video:

-   negative\_time\_tolerance: 0.001 - 0.02 depending on clock precision of your system
-   jitter\_margin: 0.1 or some more

### `demux`

1 input, many outputs: `av::Packet`

-   `streams_filter` (string): if present, filter input streams according
    to ffmpeg syntax (for example "`p:1`" to select Program 1 - useful
    for HLSes) before parsing routing keys
-   `routing` (dictionary of string => string): stream mapping, keys are
    streams in input file, values are queues, like
    `{ "v:0": "videoin", "a:0": "audioin" }`, used instead of `dst`
    -   keys may be prefixed with `?` to indicate optional input (ignore
        the route if stream not found)
-   `wait_for_keyframe` (bool): default false, discard packets until a
    keyframe appears in any video stream

`input_rec` accepts the same `routing` and `streams_filter` and then needs no `demux`.

### `dec_video`, `dec_audio`

1 input: `av::Packet`, 1 output: `av::VideoFrame` or `av::AudioSamples` respectively

-   `codec` (string) - optional, codec name, auto-detected by libavcodec
    if not specified
-   `codec_map` (dictionary of string => string) - optional, use
    specified decoder for matching stream's codec, for example to use
    cuvid for h264 and hevc streams:
    `"codec_map": {"h264": "h264_cuvid", "hevc": "hevc_cuvid"}`
-   `pixel_format` (string) - optional, if unspecified, libavcodec and/or
    codec will select best possible pixel format for given input stream.
    As seen in `pix_fmt` field of FFmpeg's `AVPacket`, so it doesn't have to be any
    real pixel format (e.g. `yuv420p`) but can also be hardware
    acceleration specification (e.g. `cuda`)
    -   if starts with `?`, prefer specified pixel format, e.g. `?cuda`,
        but allow use of any
    -   if doesn't start with `?`, force specified pixel format, fail if
        it's incompatible with codec or stream
-   `codec: rawvideo` on a video stream of another codec reads its packets as raw
    bytes; give their geometry and format in `options` (`video_size`,
    `pixel_format`). An MXL flow reports `v210` at the picture width, so
    `video_size: <v210 row stride>x<height>` with `pixel_format: gray` hands each
    grain to `hwupload_cuda=v210_width=<picture width>` for unpacking on the GPU
    (`raw_video_file_cuda`, the mixer's default reader of MXL sources, reads a flow itself
    with one CPU copy of each grain instead of two)
-   `hwaccel` (string, name of instance-shared object) - optional, name of
    hwaccel previously created with `hwaccel.init`
-   `hwaccel_only_for_codecs` (list of strings) - use hwaccel only for
    specified input stream codecs, useful because apparently setting
    `hw_device_ctx` in normally-software libavcodecs triggers frame
    corruption bugs
-   `pinned_frames` (bool or object, default `false`) - allocate software-decoded video frames in
    page-locked host memory of the CUDA device `hwaccel` names (whether or not that device
    decodes the stream), so that `host_to_cuda` hands them to the GPU without copying them.
    The frames are laid out as libavcodec's own and are ordinary memory to every other
    consumer; as many stay page-locked as are ever out at once. Hardware and paletted frames,
    and decoders that take no caller's buffers, keep libavcodec's allocation. An object is
    `true` with settings: `blocks`, how many frames the decoder will have out at once, made
    from the stream's parameters when the node is created, before its first frame; `name`, what
    the log calls the decoder (default the node's name); `budget_mib`, the device's page-locked
    memory of all decoders and uploaders together (default a quarter of the host's memory): a
    setting of the device, not of the decoder, so the first decoder that gives one replaces the
    default and later ones only raise it (0, no limit, the highest). The device's blocks are made
    and freed by one thread, one at a time with a rest after each (each such driver call stalls
    every kernel launch of the process for milliseconds), and a closed decoder's are kept for
    half a minute for the next decoder of that layout (a restart's). A frame that finds no
    block ready (the first ones while the blocks are made, or past the budget, which the log
    says by `name` once each time the decoder runs short) is decoded into libavcodec's buffers
    and copied. Needs a `HAVE_CUDA=1` build.
-   `options` (dictionary) - optional, options passed to libavcodec. For NVDEC CUarray output
    (`pixel_format` `cuarray` with `hwaccel_flags` `unsafe_output`) the decoded frames are the
    decoder's own fixed pool of surfaces, sized by the codec plus `extra_hw_frames`; the node
    holds the next packet back while consumers hold `extra_hw_frames + 1` frames.
-   `pool_budget_mib` (int, CUarray decoders) - all CUarray decoder pools of the instance,
    parked ones included, must fit this many MiB; a pool that would not is refused and the
    source shows nothing until one fits (`status` says `degraded`, with the reason).
-   `park` (bool, default `false`, CUarray decoders) - when the node is destroyed, keep its NVDEC
    session and pool alive instead of destroying them: that destruction takes a driver lock
    every thread using the device waits on, in the middle of a show. One decoded frame per
    parked decoder is held, in an instance-wide lot; its pool stays counted in the budget until
    the decoder is taken over or freed. A new stream that fits a parked decoder (same codec,
    coded size and pixel format, and no more surfaces than it has) takes it over instead of
    creating one, as does a decoder whose stream changes parameters: `status` says `took_over`.
    A `mixer_compositor` publishes the lot (`parked`, `parked_mib`, `parked_reused`) and frees
    one at a time on `free_parked_decoder`.
-   `park_limit` (int, default `8`) - how many decoders the lot keeps beyond the most the
    instance ever ran at once: a show that shrinks keeps every decoder it ran, and only decoders
    left behind by streams of another format count. Past it, and when a new pool would not fit
    the budget beside them, the oldest are freed; each free stalls the device for about 50 ms.

The node never ends over what its stream gives it: a packet that fails to decode, a refused
pool or a surface shortage costs that source pictures, which its consumers repeat, while the
next packet is tried, paced at the picture rate. A CUarray decoder out of surfaces ("No decoder
surfaces left") sends each packet only once the consumers hold fewer than `extra_hw_frames + 1`
frames again (or after 100 ms), until a picture is shown. HEVC reports the shortage, so the
packet is kept and sent again, and dropped after a second of that; H.264 goes on without the
surface and fails later, the picture lost. After a lost picture nothing is shown until a
keyframe.

Objects (`node.object.get <name> status`): `degraded` with a `reason` (packets failing in a
row, or the pool refused), `decode_errors`, `consecutive_errors`, `frames`, `stream_restarts`
(an input's loops: see `input_rec` `loop`),
`last_frame_age_ms`, and for CUarray decoders `surfaces`: `held`, `limit`, `pool`, `pauses`,
`exhaustions` (episodes), `exhausted_now`, `retries` (packets sent while out of surfaces),
`packets_dropped`, `pictures_lost`, `pictures_hidden`, `hiding`, `recoveries`, `repeats` (the
episodes that ended, in the stream's picture periods from the first failure to the next picture
shown: about the pictures the consumers repeated meanwhile). The instance's totals (`degraded_now`,
`surface_exhaustions`, `surface_exhausted_now`, `surface_repeats` (also counting an episode cut
short by its decoder closing), `pools_mib`, the lot) are in every `mixer_compositor`'s `status`
under `decoders`, and in `mixer.status`.

### `extract_timestamps`

Set PTS to timecode from video frame's side data.

1 input, 1 output: `av::VideoFrame`

-   `team` (string, name of instance-shared object) - if specified,
    multiple `extract_timestamps` and `extract_timestamps_slave` nodes
    within the same team will share the same offset, so streams not
    containing timecode side data (e.g. audio) will be synchronized to
    the same timecode, too (as long as their PTSes are synchronized to
    each other).
-   `passthrough_before_available` (bool) - default `false`, meaning that
    processing will be blocked (and input queue will grow) as long as
    timecode isn't available. If true, frames will be passed through
    with PTS unchanged in such case.
-   `drop_before_available` (bool) - discard incoming packets before
    timecode is available. Disabled by default. Has lower priority than
    `passthrough_before_available`.
-   `timecodes` (list of strings), default `["S12M"]` - side data to get
    timecodes from. If specified timecode doesn't exist, next one in the
    list is tried. Possible items:
    -   `S12M.1` or `S12M` - SMPTE 12M = SEI
    -   `S12M.2`
    -   `S12M.3`
    -   `GOP`
-   `liveu` (bool, default false) - workaround for LiveU-encoded SMPTE
    12M. Treat drop bit as a part of frames field.
-   `frame_rate_source` (string) - timecodes have frame numbers, so to
    calculate PTS from them, number of frames per second must be known.
    Possible values:
    -   `fps` - default. Use FPS from nearest node implementing
        IFrameRateSource (decoder, filter or `force_fps`)
    -   `timebase` - use 1/timebase from nearest node implementing
        ITimeBaseSource (decoder, filter or `force_fps`)
    
    both values may yield the same or different results depending on
    input stream. Some video streams are generated by skipping every
    second frame from higher FPS stream, with S12M side-data preserved
    in remaining frames. In such cases `fps` is wrong and `timebase` is
    correct.

### `extract_timestamps_slave`

Set PTS to timecode extracted by `extract_timestamps` node.

1 input, 1 output: `av::VideoFrame` or `av::AudioSamples`

Supports parameters working the same as in `extract_timestamps` node:

-   `team` - mandatory
-   `passthrough_before_available`
-   `drop_before_available`

### `filter_video`, `filter_audio`

1 input, 1 output: `av::VideoFrame` or `av::AudioSamples`, respectively

-   `graph` (string) - [FFmpeg filter
    graph](https://ffmpeg.org/ffmpeg-filters.html#Filtergraph-description)
-   `hwaccel` (string, name of instance-shared object) - optional
    (mandatory for some filters), name of hwaccel previously created
    with `hwaccel.init`
-   `threads` (int >= 0, default 0) - slice threads of the FFmpeg filter graph
    (`nb_threads`); 0 starts one per CPU for every graph. Set 1 for graphs
    of GPU filters, `setparams`, `settb` and the like, which do no CPU slice work.

### `speed_video`, `speed_audio`

Change timestamps so that playback speed changes in real-time.

1 input, 1 output: `av::VideoFrame` or `av::AudioSamples`, respectively

-   `team` (string, name of instance-shared object, default `"default"`) - team name that will be used for changing the speed using `speed.set` command
-   `discard_when_speed_changed` (bool, default false) - discard frames when speed isn't equal to 1. Intended for audio streams.
-   `timebase` (string of rational) - optional, if specified, will scale incoming timestamps to this timebase. Otherwise original timebase will be preserved. To get as smooth output as possible, set it to your native output timebase (1/fps).
-   `speed` (float) - initial speed, default: 1
-   `sync_team` (string, name of instance-shared object) - `realtime` team name. Required by smooth change playback direction (eg. from forward to backward) to flush all the queues betweeen input and the `realtime` nodes.

### `pause`

Stop passing through frames/packets and resume on request (`pause`, `resume` commands).

1 input, 1 output: anything

-   `team` (string, name of instance-shared object, default `"default"`) - team name that will be used for control
-   `paused` (bool) - sets the team initially in paused state

### `force_fps`

Duplicate and drop frames to achieve requested FPS

1 input, 1 output: `av::VideoFrame`

-   `fps` (string of rational) - target FPS as a string, e.g. `25` or `30000/1001`
-   `center_phase` (bool, default `false`) - shift input timestamps by a constant, chosen on the first frame and again after a discontinuity, so that frame lands exactly on an output tick. Timestamp jitter below half a frame (e.g. from `realtime` with `set_pts`) then never duplicates or drops frames, whatever the source's phase. Output timestamps move by less than half a frame.

### `smooth_timestamps`

Overwrite timestamps with a smoothed monotonic timeline (previous + duration), while keeping A/V sync by resyncing to input timestamps when averaged drift grows too large.

This node is non-blocking.

1 input, 1 output: `av::VideoFrame` or `av::AudioSamples`

For video:
- `duration` (string of rational, seconds) - frame duration, typically `1/FPS` (e.g. `1/25`, `1001/30000`), **or**
- `fps` (string of rational) - frames per second (alternative to `duration`)

For both video and audio:
- `resync_threshold` (float seconds, default `0.02`) - resync output timeline to input PTS when averaged drift exceeds this
- `drift_window` (int, default `300`) - drift averaging window size (samples); larger = smoother, smaller = more reactive
- `min_samples_before_resync` (int, default `150`) - ignore drift until this many frames/samples have been observed
- `discontinuity_threshold` (float seconds, default `2.0`) - hard reset (resync) when input PTS jump exceeds this

### `assume_video_format` / `assume_audio_format`

Set initial metadata to allow nodes that rely on them to start
when real metadata aren't available yet.

1 input, 1 output: `av::VideoFrame` or `av::AudioSamples`

Shared parameter (also supported by `fake_video_format` / `fake_audio_metadata`):

- `ignore_eof` (bool, default `false`) - discard upstream EOF markers and keep
  processing subsequent frames. Enable only at a live reconnect boundary before
  a sentinel. The default forwards EOF and finishes; explicit shutdown and errors
  are unaffected.

Parameters for video:
-   `width` (int) - default 1920
-   `height` (int) - default 1080
-   `pixel_format` (string) - default `yuv420p`
-   `real_pixel_format` (string) - specify only if `pixel_format` is hardware-accelerated (e.g. `cuda`)

Parameters for audio:
-   `sample_rate` (int) - default 48000
-   `sample_format` (string) - default `s32p`
-   `channel_layout` (string) - default `stereo`

### `sentinel_video` / `sentinel_audio`

A sentinel
* guards streams against wild timestamps - PTSes jumping forward or backward, or repeating timestamps
* inserts backup frames when input signal is not available for specified time:
  * in audio stream: silence
  * in video stream, for maximum time of `freeze` parameter: repeated last frame
  * in video stream: custom slate, can be used for adding "we'll be back shortly" card

Sentinel's output has "ideal" timestamps with tolerance specified in sentinel's parameters. In other words, it ensures output stream continuity.

1 input, 1 output: `av::VideoFrame`/`av::AudioSamples`

-   `timeout` (float, seconds) - default 1, seconds to wait for input frame before
    inserting frozen or backup frame
-   `correction_group` (string, name of instance-shared object) -
    optional, defaults to `"default"`, used for sharing the clock between
    streams
-   `forward_start_shift` (bool):
    -   `true`: if input streams are present when starting the sentinels,
        forward relative shifts of their first packets (i.e. A-V offset)
        to output.
    -   `false` (default): start all output streams at exact PTS = `start_ts`
-   `max_streams_diff` (float, seconds) - default `0.001`, tolerance in seconds
-   `start_ts` (float, seconds) - default `10`, first output timestamp
-   `lock_timeshift` (bool) - after receiving first PTS, maintain constant input-output PTS difference. Disabled by default. Enable only if you're sure that input timestamps are synchronized to a real-time clock.
-   `eof_passthrough` (bool) - default `false`. When `true`, an upstream EOF marker is forwarded downstream and this node finishes instead of treating EOF as a stall and generating backup frames. Use for VOD / faster-than-realtime graphs that need encoder flush and output trailers. Live graphs should leave this off.
-   `reporting_url` (optional, string of URL) - if specified, correction
    time shift changes will be reported to this URL as HTTP POST with
    JSON body:
      
    `{"changed_at":128.1,"input_pts_offset":126.75999999999999,"output_pts_offset":10.0}`

    -   `changed_at` - output timestamp of the change relative to first
        output PTS (`output_pts_offset`)
    -   `input_pts_offset` - what sentinel needs to add to input
        timestamp to achieve output PTS, minus `output_pts_offset`
    -   `output_pts_offset` = first output PTS, constant through
        processing, changeable using `start_ts` parameter

For video only:

-   `freeze` (float) - default 5, seconds to duplicate last good frame
    before outputting backup frame
-   `backup_image` (string of URL) - backup frame (slate) image
-   `backup_picture_buffer` (string, name of instance-shared object) - read backup frame (slate) from this buffer. Use `picture_buffer_sink` to write frame to the buffer. Sentinel will reload the slate from the picture buffer every 64 frames and on every input signal break triggering slate insertion.
-   `initial_picture_buffer` (string, name of instance-shared object) - initialize last frame buffer with this buffer, so that at the beginning of stream it will be used for at most `freeze` duration. Useful to insert black frame instead of slate at the beginning when `forward_start_shift` is set to false. If unspecified, regular `backup_image` or `backup_picture_buffer` will be used.

For `sentinel_video`, either `backup_image` or `backup_picture_buffer` must be provided.

### `rescale_video`

Dynamic video scaler, maintains constant output dimensions and pixel
format even if input stream changes parameters. **Does not resample
FPS** (see `force_fps` node)

1 input, 1 output: `av::VideoFrame`

-   `dst_width` (int)
-   `dst_height` (int)
-   `dst_pixel_format` (string)
-   `flags` (list of strings) - list of possible flags:
    <https://www.ffmpeg.org/doxygen/3.2/swscale_8h_source.html#l00057>

### `audio_mixer`

Multi-input AFV consumer for the mixer’s `transition_ended` /
`transition_progress` events (`doc/mixer_audio_follow_video.md`). Sums
`av::AudioSamples` (fltp) with per-bus gains scheduled at event `pts`. The
floating-point output is not clipped; consumers converting it to an integer
sample format should apply their required limiter first.

Clocked by the program's video ticks, never by its inputs: each block of
`frame_samples` leaves at the deadline of the video tick holding its last
sample (tick time + `latency_ms`), with that tick's picture, stamped with its
media time. Inputs are placed by their `realtime` `set_pts` timestamps; a source
that is late or gone is silence in the block (faded out and back in over 3 ms),
so it never holds the other sources or the buses back. An AUX bus takes its own
timing from its follower's `transition_ended` (`latency_ns`, `program_delay_ns`):
its `"program"` audio is the program mix that far back, as its `pgm` cell is, and
its blocks are held until its own, later deadline. The `status` object counts
blocks, skipped blocks, output drops and, per source, `dropped` (late),
`missing` (filled with silence) and `jumps` (timestamp discontinuities); per bus,
`program_delay_ms` and `extra_latency_ms`.

`set_source_gain`, `{"source": <id>, "gain": <linear>}`, is a persistent
operator volume for one source, kept apart from the gains a take moves: it
multiplies into them, so a crossfade still ends with each source at its own
level rather than at 1. Negative values are clamped to zero and there is no
ceiling; an unknown id is ignored. Like an AFV event it is queued and applied
on the mix thread, and the applied value glides to the new one over the same
few tens of milliseconds, so a change does not click.

`status.sources[]` reports it as `gain`, linear. That is the level last asked
for, not the one in force at that instant — a glide still on its way is not
visible there. `pyplumber.mixer.audio_gain` is the controller built on these
two, converting to and from dB and treating this `gain` as its stored state.

`connections` fixes what a bus carries. A bus without an entry carries every
source, each following that bus's takes (AFV). A bus with an entry carries only
the sources it lists. A source with `"afv": true` (the default) follows the takes
as before. A source with `"afv": false` plays at full level, times
`set_source_gain`, whatever is on air. Takes still move the other connected
sources and the AUX `"program"` audio. `status.buses[].connections` reports
`"auto"` or the list.

`processors` puts sidechain duckers on buses. A ducker lowers its `target`
sources on that bus by `depth_db` while the sum of its `sidechain` sources
peaks at or above `threshold_db`, and for `hold_ms` after. Its gain moves
linearly in dB, the full depth in `attack_ms` down and in `release_ms` back,
and multiplies into the targets' gains on that bus only. With
`"sidechain_tap": "post"` (the default) the sidechain is heard as that bus mixes
it, after the take's gains and `set_source_gain`, so a target alone on air plays
in full. With `"pre"`, only `set_source_gain` applies, whether the sidechain is on
air or not. Every sidechain on a bus is read before any target is lowered, so
duckers do not chain. An AUX bus's `"program"` audio was ducked on the program
bus and is not ducked again. `set_processor`, `{"output", "id", ...}`, changes
`enabled` and the five dynamics of an existing ducker on the mix thread. Which
duckers exist is fixed at creation. `status.buses[].processors[]` reports each
one's parameters and its current `gain_db` (0 when not ducking).
`pyplumber.mixer.audio_processors` builds this parameter from a show's `audio`
section.

-   `src` (list of edges) and `source_ids` (same length; logical mixer source ids)
-   `outputs` (object: bus id → output edge), e.g. `{"program": "audio_mixer_program"}`
-   `processors` (optional object: bus id → list of
    `{"id", "type": "ducker", "target": [source ids], "sidechain": [source ids],
    "sidechain_tap": "post"|"pre", "enabled", "threshold_db", "depth_db",
    "attack_ms", "hold_ms", "release_ms"}`). Defaults: post, enabled, -40 dB,
    -20 dB, 10 ms, 300 ms, 500 ms. An unknown bus or source is an error.
-   `connections` (optional object: bus id → non-empty list of
    `{"source": <id>, "afv": <bool, default true>}`). An unknown bus or source,
    or a source listed twice for one bus, is an error.
-   `dst_channel_layout` (string, default `stereo`), `dst_sample_rate` (default 48000),
    `frame_samples` (default 960; 20 ms at 48 kHz for Opus)
-   `fps` (string, e.g. `30000/1001`) and `latency_ms`: the program compositor's;
    `latency_ms` must exceed one video frame

Wire via `pyplumber.mixer.audio_mixer.wire_audio_mixer` /
`MixerOptions.audio_router_node`.

### `resample_audio`

Dynamic audio resampler, maintains continuity of output stream even if
input stream changes parameters.

1 input, 1 output: `av::AudioSamples`

-   `dst_sample_rate` (int)
-   `dst_channel_layout` (string)
-   `dst_sample_format` (string)
-   `compensation` (float)
    -   `0` (default) means brutal compensation using built-in avplumber's
        sample dropping algorithm
    -   any negative value means brutal compensation using
        libswresample, **may not work correctly**
    -   positive value between 0 and 1 means soft compensation using
        libswresample, value means fraction of samples to compensate,
        **may not work correctly**

### `split`

1 input, multi outputs: anything

-   `drop` (bool, or a list of names from `dst`; default `false`) - drop a packet for an output
    whose queue is full instead of waiting for room. `true` applies to every output, a list to the
    outputs it names. An output that waits holds back the input and every other output for as long
    as its consumer is stopped or slow; one that drops loses only its own packets, counted in
    `dropped_total` of its queue in `queues.json`. EOF is never dropped.

### `one_to_many`, `one_to_many_nb`

1 input, multi outputs (at most 32): anything. Each frame is handed to the outputs selected by a
mask that can change while the node runs.

-   `outputs` (int or bit string, default `1`) - the outputs that receive frames, bit *n* for the
    *n*-th name in `dst`; `node.object.set <node> outputs <mask>` changes it
-   `drop` (bool, default `false`) - drop a frame for an output whose queue is full instead of
    waiting for room
-   `frame_color` (object, optional) - colour fields written on every video frame before it is
    handed out: `color_trc`, `color_primaries`, `colorspace`, `color_range`
-   `subscribed_outputs` (object, optional) - output name => frame subscription name: that output
    receives frames while its subscription is enabled, whatever the mask says, and never waits

`one_to_many` runs on a thread of its own, woken by every frame. `one_to_many_nb` runs on an event
loop (`event_loop`, as `realtime` does) when its input signals a frame, so a graph with many of them
has no thread per fan-out; it cannot wait for room in an output, so it requires `drop: true`.

### `join_metadata`

Join metadata from an auxiliary stream into a primary stream by exact timestamp match.

2 inputs, 1 output: `av::VideoFrame` or `av::AudioSamples`

-   `src` must contain exactly 2 queues in this order: `[primary, auxiliary]`
-   timestamps are compared exactly (`primary.pts == auxiliary.pts`)
-   empty queue is treated as "not ready yet" (the node waits), not as missing frame
-   when both heads are present:
    - if timestamps match: copy auxiliary metadata to primary (`av_dict_copy`) and emit primary
    - if `primary.pts < auxiliary.pts`: emit primary unchanged (auxiliary missing for that primary timestamp)
    - if `auxiliary.pts < primary.pts`: drop auxiliary frame (primary missing for that auxiliary timestamp)
-   output timestamp/timebase remains the same as primary input

Useful for running heavy processing (e.g. neural network inference) on downscaled frames and merge produced metadata back onto original-resolution frames.

### `soft_join_metadata_frame` / `soft_join_video_frame`

Hold-last join of auxiliary `MetadataFrame` streams onto a primary stream. The two nodes
share parameters and timing rules; they differ only by **primary and output** type:

| Type | Primary + output | Aux |
|------|------------------|-----|
| `soft_join_metadata_frame` | `MetadataFrame` | `MetadataFrame…` |
| `soft_join_video_frame` | `av::VideoFrame` | `MetadataFrame…` |

Alias: `soft_join_metadata` → `soft_join_metadata_frame`.

Primary PTS drives emission; auxiliaries may use other timebases and unequal PTS
(e.g. audio events). Empty auxiliary queues do **not** block.

Shared parameters:

-   `src`: `[primary, aux1, aux2, ...]` — at least one auxiliary
-   `dst`: output queue (same edge type as primary)
-   `into` (optional): string (one aux) or array parallel to auxiliaries.
    Each entry is a nest key, or `null` for flat merge of that aux's held object.
    Prefer nest keys so producers cannot clobber each other (`event`/`engine`/`pts`/`sec`).
-   `max_age` (optional float, seconds): clear an aux's held state when
    `primary_sec - held_pts_sec` exceeds this; omit to keep held forever

Behaviour (both):

-   wait only for primary
-   when primary is ready, drain every usable aux frame with `pts_aux <= pts_primary` into that aux's held snapshot (replace)
-   emit primary with each held blob applied; leave later aux frames at the head
-   aux EOF: keep emitting primary with last held; primary EOF: drop remaining aux, then EOF
-   PTS compared in seconds (cross-timebase safe)

How held data is written:

-   **metadata_frame:** nest/flat merge into the JSON `Parameters` object
-   **video_frame:** `AVDictionary` on the frame — with `into`, the whole held object is
    `json.dumps`'d under that key (eka-style); flat merge writes each top-level key as a
    string (JSON-encoded if not already a string)

Example (`MetadataFrame` primary):

```json
{
  "type": "soft_join_metadata_frame",
  "src": ["video_md", "asr_events", "tagging_events"],
  "dst": "joined_md",
  "into": ["asr", "tags"]
}
```

Primary `{"hls_chunk_index": 42}` with held ASR/tags becomes
`{"hls_chunk_index": 42, "asr": {...}, "tags": {...}}`.

Example (`VideoFrame` primary, before a MetadataEmitter):

```json
{
  "type": "soft_join_video_frame",
  "src": ["pictures", "asr_events"],
  "dst": "pictures_with_asr",
  "into": ["asr"]
}
```

Downstream reads `frame.metadata["asr"]` as a JSON string.

### `crop_metadata_cuda`

Metadata-driven CUDA crop. Reads a bounding-box from per-frame metadata (e.g. produced by a detection node) and crops the frame to that region using an FFmpeg CUDA filter graph. Intended for reframing workflows such as face-detection crop.

Requires `HAVE_CUDA=1`.

1 input, 1 output: `av::VideoFrame` (CUDA)

-   `metadata_key` (string, default `"reframer_bbox"`) - frame metadata key containing the crop coordinates. Expected value format: `{"x": 100, "y": 50, "w": 640, "h": 360}` (pixel coordinates in input frame space).
-   `dst_width` (int) - fallback output width used when no valid metadata is present on a frame
-   `dst_height` (int) - fallback output height used when no valid metadata is present on a frame
-   `offset_log_path` (string, default `"reframer.log"`) - path to write per-frame crop offset log (for debugging)
-   `debug_log_every_n` (int, default `0`) - if nonzero, log crop parameters every N frames to the avplumber log

### `force_keyframe`

Set keyframe flag in frame to make encoder output keyframe. Unlike `-g`
encoder option in FFmpeg, works with non-integer FPS.

1 input, 1 output: `av::VideoFrame`

-   `interval_sec` (int / float / string of rational) - optional, keyframe
    interval, in seconds. If omitted, periodic forcing is disabled and the
    node acts as a pass-through until triggered externally.
-   `min_interval_ms` (non-negative int, default `0`) - minimum media-PTS
    spacing between forced keyframes, shared by periodic and external requests.
    `0` preserves unrestricted forcing. Requires valid PTS when enabled; a
    backwards jump before the last forced PTS resets the limiter. The Janus
    mixer output defaults to `150` (9 frames at 60 fps), configurable with
    `--keyframe-min-interval-ms` or `JanusVideoConfig.keyframe_min_interval_ms`.

While rate-limited, ordinary frames pass through without waiting. Requests
coalesce and remain pending until the first eligible frame, including requests
from RTCP PLI/FIR; these may wait up to the minimum interval plus frame rounding.
Periodic forcing cannot bypass the limit. This limits the node's forced frames,
not keyframes independently inserted by an encoder, and is not a wall-clock RTP
packet pacer.

Runtime control (via `node.object.set` / `node.object.get`):

-   `node.object.set <name> trigger true` — request one keyframe on the next
    eligible frame (one-shot, edge-triggered). Also accepted as key `force`
    or `request`.
-   `node.object.get <name> status` — returns a JSON object:
    ```json
    {
      "requested_generation": 3,
      "forced_generation": 3,
      "pending": false,
      "triggered_frames": 2,
      "periodic_frames": 60,
      "interval_enabled": true,
      "min_interval_ms": 150
    }
    ```
-   `node.object.get <name> pending` — bool, `true` if a trigger has been
    requested but not yet applied to a frame.

### `nvjpeg2k_enc`

GPU-only JPEG 2000 encoder. Requires `HAVE_CUDA=1 HAVE_NVJPEG2K=1`.

1 input: `av::VideoFrame` (CUDA `yuv444p`, `yuv444p10le`, `yuv444p12le` or `yuv444p16le`),
1 output: `av::Packet` (`AV_CODEC_ID_JPEG2000`).

-   `lossless` (bool, default `true`) - reversible 5/3 wavelet. When `false`, the
    encoder uses the irreversible 9/7 wavelet and `psnr`.
-   `high_throughput` (bool, default `false`) - encode HTJ2K (ISO/IEC 15444-15) instead of
    JPEG 2000 Part 1: the same wavelet and codestream structure with the fast block coder in
    place of the arithmetic one, which is what makes J2K viable at video rates, for a few
    percent in size. Lossless still applies. Only an HT-capable decoder reads the result -
    `nvjpeg2k_dec` takes it from the codestream and needs no setting, but libavcodec's
    `jpeg2000` decoder cannot read it, and the packets are still `AV_CODEC_ID_JPEG2000`, so
    nothing warns a Part 1 consumer. Keep it off when anything outside nvJPEG2000 decodes the
    stream. Measured on 1080p camera footage, HT encoded lossless 4:4:4 at 577 fps against 60 fps
    for Part 1, for 14% more bytes. Requires `lossless` - nvJPEG2000 has no target-PSNR rate
    control for HT codestreams, so `high_throughput` with `lossless: false` is rejected.
-   `psnr` (float, default `50`) - target PSNR in dB, used only when `lossless` is `false`.
-   `stream_type` (`j2k` or `jp2`, default `j2k`) - raw codestream or JP2 container.
-   `num_resolutions` (int, default `6`) - clamped to what the image dimensions allow.
-   `code_block_w` / `code_block_h` (32 or 64, default `64`) - JPEG 2000 code-block size.
    nvJPEG2000 also documents a width of 128, but takes it only on the HT coder with NLT type 3
    float samples, which this node does not encode, so it is rejected.
-   `real_pixel_format` (string) - optional override when the upstream metadata does not
    describe the planar 4:4:4 CUDA frame.

Match the pixel format to the depth of the content. The component precision is taken from the
format, and encoding at a precision above the content costs multiples rather than being absorbed:
`scale_cuda` fills a deeper container by shifting left (8-bit to `yuv444p16le` is exactly
`v << 8`), and nvJPEG2000 codes those known-zero low bit-planes anyway. Measured on 1080p
footage, the same 8-bit frames cost 1102 KiB as `yuv444p` and 5082 KiB as `yuv444p16le` - 4.6x for
no added information.

This matters beyond 8-bit, because `scale_cuda` cannot output `yuv444p10le`: a 10-bit 4:4:4 source
can only reach this node as MSB-aligned `yuv444p16le`, which it must encode as 16-bit. A
`precision` override would not help - the samples are not LSB-aligned, so declaring 10 bits would
misread them. For lossless 10-bit (or deeper) 4:4:4, prefer `enc_video` with `hevc_nvenc`
(`profile: rext`, `tune: lossless`, `qp: 0`): NVENC takes the top 10 bits, which is bit-exact for
the content - verified sample-for-sample across all three planes of a 1080p frame of native
10-bit 4:4:4. On that content it measured 2420 KiB/frame (3.14:1) against 4158 for Part 1 (1.83:1)
and 5445 for HT (1.39:1), at 4x Part 1's throughput. At native 8-bit the ranking reverses and this
node wins - see `examples/redundancy/jpeg2000_lossless/`.

### `nvjpeg2k_dec`

GPU-only JPEG 2000 decoder. Requires `HAVE_CUDA=1 HAVE_NVJPEG2K=1`.

1 input: `av::Packet`, 1 output: `av::VideoFrame` (CUDA, planar 4:4:4).

-   `hwaccel` (string) - mandatory, name of a `hwaccel.init` CUDA device.
-   `width` / `height` (int) - optional before the first frame arrives.
-   `real_pixel_format` (string, default from upstream) - `yuv444p`, `yuv444p10le`,
    `yuv444p12le` or `yuv444p16le`. What the node advertises to the nodes built below it, so it
    has to match what the producer sends: a bitstream whose size or component precision differs
    is an error naming both, not a new output format, because the graph downstream was already
    built for the declared one.
-   `frame_color` (object, optional) - colour fields written on every decoded frame, as
    `one_to_many` takes them (`color_range`, `colorspace`, `color_primaries`, `color_trc`).
    A JPEG 2000 codestream carries no colour tags, so a decoded frame is untagged unless this
    declares what the encoder was fed: the samples survive the round trip bit for bit, their
    meaning does not. Tag a limited-range source `{"color_range": "tv"}`, or anything
    downstream that converts it reads the samples as full range.

### `enc_video`, `enc_audio`

Encodes video or audio frames.

1 input: `av::VideoFrame` or `av::AudioSamples`, 1 output: `av::Packet`

-   `codec` (string) - mandatory
-   `options` (dictionary) - options passed to libavcodec
-   `hwaccel` (string, name of instance-shared object) - optional
    (mandatory for some encoders), name of hwaccel previously created
    with `hwaccel.init`
-   `hdr_metadata` (object, `enc_video` only; `enc_audio` rejects it) - static HDR metadata serialised
    verbatim as side data before the encoder opens: `primaries` (three `[x, y]`
    pairs), `white_point` (`[x, y]`), `max_luminance` / `min_luminance` and
    `max_cll` / `max_fall` in nits. `hevc_nvenc` and `av1_nvenc` emit the HDR10
    SEIs from it when FFmpeg is built against nv-codec-headers 13 (driver >= 570);
    older headers silently emit none. The mixer fills it for PQ renditions
    (BT.2020 / D65) from `pyplumber.mixer.color.hdr_metadata`.
-   `timestamps_passthrough` (bool) - default `false`, intended for codecs
    that don't buffer data (otherwise bad things like repeated
    timestamps may happen), replace PTS & DTS in outgoing packet with
    incoming PTS

### `packet_relay`

Insert it between demuxer and muxer to remux packets without
transcoding.

1 input, 1 output: `av::Packet`

no parameters

### `bsf`

[BitStream filter](https://ffmpeg.org/ffmpeg-bitstream-filters.html)

1 input, 1 output: `av::Packet`

-   `bsf` (string) - name of bsf to use

### `mux`

multiple inputs, 1 output: `av::Packet`

-   `fix_timestamps` (bool) - shift PTSes and DTSes so
    that DTSes are always increasing and (PTS &gt;= DTS). Disabled by default.
-   `ts_sort_wait` (float, seconds) - default `2.5`, maximum time to wait
    for all streams to select the packet with least DTS. Set to `0` to
    emit packets as soon as they arrive.
-   `stream_ids` (list of positive integers) - if specified, will set custom stream ids in output container. Useful for `mpegts` format output.
-   `metadata` (list of dictionaries) - if specified, will set metadata in output container's streams.

`mux` runs on a thread of its own. `mux_nb` takes the same parameters and runs on an event loop
(`event_loop`, as `realtime` does) when an input signals a packet, so many outputs need no thread
each. A loop cannot sleep for another stream's packet, so it requires `ts_sort_wait: 0`; it takes a
packet only when its output queue has room.

### `output`

1 input: `av::Packet`

-   `format` (string) - mandatory
-   `url` (string of URL) - mandatory
-   `options` (dictionary) - format options that will be passed to libavformat
-   `seek_table` (string of file name) - if specified, binary file with native endianness with seek table will be written.
-   `seek_table_text` (string of file name) - if specified, text file with seek table will be written.
-   `hold` (boolean, optional, default `false`) - start held: packets are taken from the input and not
    written, so everything before the output runs (an encoder opens on its first frame) while nothing
    leaves. `node.object.set <name> hold false` releases it; writing then starts at the next key packet,
    so ask the encoder for one. `hold true` holds it again.

`output` runs on a thread of its own. `output_nb` takes the same parameters and runs on an event loop
(`event_loop`) when the muxer signals a packet. Its write must not block the loop: use it for a URL
whose protocol queues or drops (UDP), not one that waits for a peer. An event loop only logs a node's
exception, so `on_error` and `auto_restart` have no effect on `mux_nb` and `output_nb`.

Format of binary seek table: 16-byte records containing:
* timestamp of the frame in milliseconds: int64_t
* bytes offset in the output file: uint64_t

Format of text seek table: values as above separated by space, each record in one line

Pending seek-table entries are flushed and the canonical seek-table links are
published when a finite input reaches EOF, including a final partial batch.

### `decklink_output`

1 input: `av::Packet` from `mux`

Blackmagic DeckLink SDI/HDMI playout through FFmpeg's `decklink` output device. The FFmpeg in use
must be built with `--enable-decklink` against the DeckLink SDK (see
[DeckLink I/O](../README.md#decklink-sdihdmi-io)).

The muxer takes raw packets, not a bitstream: video must be v210 (`enc_video` with
`"codec": "v210"` over `yuv422p10le` frames) and audio `pcm_s16le` at 48 kHz with 2, 8 or 16
channels. The video stream's width, height, frame rate and field order select the output mode, so the
rate must be an exact SMPTE one (`30000/1001`, not `30`): set it with `force_fps` or a source that
already carries it. A card whose signal path has no audio may be fed video alone.

    node.add {"type": "mux", "src": ["video_packets", "audio_packets"], "dst": "muxed"}
    node.add {"type": "decklink_output", "device": "DeckLink SDI 4K", "src": "muxed"}

The card plays each frame on its own clock and buffers about a second of video, so the graph must
deliver packets at the signal rate; without a `realtime` node or a live input, the buffer fills and
the whole graph stalls. `preroll` (seconds, default 0.5) covers the start of playout.

-   `device` (string) - mandatory, display name or unique handle of the card (alias: `url`);
    `"list_devices": true` logs the names and stops node creation
-   `duplex_mode` (string) - `unset`, `half`, `full`, `one_sub_device_full`, `one_sub_device_half`,
    `two_sub_device_full`, `four_sub_device_half`
-   `link` (string) - `unset`, `single`, `dual`, `quad`: SDI link configuration for 4K modes
-   `sqd` (bool) - square division instead of 2-sample interleave for a dual/quad link
-   `level_a` (bool) - SMPTE 425 Level A mapping instead of Level B
-   `timing_offset` (int) - genlock timing offset in pixels
-   `preroll` (float, seconds), `vanc_queue_size` (int) - as in FFmpeg
-   `list_formats` (bool) - logs the modes the card supports and stops node creation
-   `options` (dictionary) - anything else, passed to libavdevice as is

### `dektec_output`

1 input: `av::Packet` from `mux`

DekTec SDI and SMPTE ST 2110 playout through FFmpeg's `dektec` output device. The FFmpeg in use
must include DekTec's device sources and be built with `--enable-libcdtapi` against CDTAPI (see
[DekTec I/O](../README.md#dektec-sdi--smpte-st-2110-io)).

The muxer takes `yuv422p10le` `wrapped_avframe` video or `v210`, and `pcm_s24le`, `pcm_s24be` or
`pcm_s32le` audio at 48 kHz with up to 16 channels; each image goes out with the audio of its time.
A mux of `v210` packets plays without a conversion, as does an `.sdi` recording copied through the
graph. The video's width, height, frame rate and field order select the SDI mode, so the rate must
be an exact SMPTE one (`30000/1001`, not `30`); `sdi_standard` forces one, `3GB...` for 3G level B.
On a SMPTE 2110 port, `url:v` and `url:a` name the destinations.

    node.add {"type": "mux", "src": ["video_packets", "audio_packets"], "dst": "muxed"}
    node.add {"type": "dektec_output", "device": "2178000132:4", "src": "muxed"}

The device plays in real time: it fills three quarters of its buffer before it starts sending, so
the graph must deliver packets at the signal rate (a `realtime` node or a live input). A frame that
comes too late drains the card; playout then restarts after refilling the buffer, and the node logs
it.

-   `device` (string) - mandatory, `<serial>[:<port>]` (alias: `url`); `"list_devices": true` logs
    the ports and stops node creation
-   `sdi_standard` (string) - force the output standard, e.g. `HD1080i50`, `3GB1080p50`, `12G2160p50`
-   `threads` (string/int, default `auto`) - threads the SDI builder puts a frame together over
-   `pf` (string, default `auto`) - `auto`, `8` or `10`: force an 8- or 10-bit output format
-   `aspp` (int, default 48) - audio samples per RTP packet for SMPTE 2110
-   `pm` (string, default `block`) - SMPTE 2110 packing mode: `block`, `line`, `general`
-   `ps` (int) - RTP payload size for SMPTE 2110
-   `pt` (int) - RTP payload type for SMPTE 2110, 96-127
-   `sch` (string, default `gapped`) - SMPTE 2110 scheduling mode: `gapped`, `linear`
-   `url:v`, `url:a`, `url:a:0` ... `url:a:7` (string) - SMPTE 2110 destinations
-   `nmos_registry`, `nmos_label`, `nmos_host`, `nmos_port` - NMOS registration
    (`--enable-libcdtapi-nmos`)
-   `list_devices` (bool) - logs the ports and stops node creation
-   `options` (dictionary) - anything else, passed to libavdevice as is

### `jack_sink`

1 input: `av::AudioSamples` (sample format must be `fltp`, sample rate must be equal to JACK's)

Output audio to [JACK Audio Connection Kit](https://jackaudio.org/) server. Can be used for both inter-app routing and outputting audio to the sound card. Note that JACK has its own clock (soundcard clock or in case of dummy device - OS monotonic clock) so in long running streams underruns or overruns may occur, unless the stream's clock and JACK clock are synchronized (for example, input is AES67 RTP and the hardware audio interface is synchronized to AES67 master clock using wordclock or S/PDIF).

Both sample format and sample rate must match configuration of the JACK server (sample format is always `fltp` in JACK). Use [`resample_audio`](#resample_audio) node to convert.

This node has an internal buffer to ensure that JACK thread can run in real time. In case of bursty streams (e.g. coming from the Internet) this buffering may be insufficinent. The [`realtime`](#realtime) node with a small `negative_time_tolerance` (below JACK period size) will help in such cases.

-   `channels_count` (int, default 2) - number of JACK ports to create. If incoming audio stream has less channels, the remaining ones will be filled with silence. If more, the excessive channels will be discarded.
-   `port_prefix` (string, default empty string) - if specified, will append channel index to this string and it'll become the JACK port name. If unspecified, JACK port name will be only the channel index.
-   `connect_port_prefix` (string) - if specified, will append port number to this string and try to connect to an input port with that name in the JACK graph
-   `client_name` (string) - mandatory, name of the JACK client. If multiple `jack_sink` nodes are created with the same client name, ports will belong to the same JACK client (make sure to set `port_prefix` in such cases). If they have different client names, multiple JACK clients will be created. What is better depends on the use case - multiple JACK clients allow parallel processing but put more overhead on the CPU.

### `raw_output`

Write stream of raw packets or frames to file or pipe. Unlike `output`
node, can be used anywhere in graph. Outputs whatever will be thrown on
it. Use nodes `rescale_video` or `resample_audio` to convert to required
format.

1 input: anything

-   `path` (string) - file/pipe name, **not** URL, must be reachable via
    Unix file structure, libavformat protocols like `tcp://` aren't
    supported
-   `output_group` (string) - default "`default`". Name of output group
    for control (see `output.start` and `output.stop` commands) and
    synchronization. Since raw output doesn't have PTSes, avplumber will try
    to synchronize audio with video by cutting first audio frame to make
    it start together with first video frame.

### `reinterpret_planes_video` / `reinterpret_planes_audio`

Reinterpret plane pointers (like [`reinterpret_cast`](https://en.cppreference.com/w/cpp/language/reinterpret_cast.html)) without copying data. Works like a controlled cast of frame layout:
- For video, re-map data planes and change destination pixel format metadata.
- For audio (not tested yet), re-map planar channels and change destination sample format metadata.

No memory copies are performed. Plane pointers and buffer references are reused. Dimensions and linesizes are validated using `av_pix_fmt_` functions.

Intended as a more versatile alternative to [`shuffleplanes`](https://ffmpeg.org/ffmpeg-filters.html#shuffleplanes) which does not support hardware frames.

1 input, 1 output: `av::VideoFrame` or `av::AudioSamples` respectively

-   `plane_map` (object) - optional, `{ "dst_plane": src_plane }` mapping. If omitted, planes are mapped 1:1 up to the minimum plane count (e.g. `yuva420p` -> `yuv420p` drops alpha by default).

For video only:

-   `dst_pixel_format` (string, required) - destination software pixel format name (e.g. `gray`, `yuv420p`). When using hardware frames, this updates only `hw_frames_ctx->sw_format`; `AVFrame::format` (the hardware pixel format, e.g. `cuda`) stays unchanged.
-   `hw_frames` (bool, video) - default `false`. If `true`, the node expects a hardware input frame and keeps the hardware `AVFrame::format` unchanged. It clones `hw_frames_ctx` and sets its `sw_format` to `dst_pixel_format`.

For audio only:

-   `dst_sample_format` (string, required) - destination sample format name (e.g. `fltp`). Interleaved audio is supported only when source and destination sample formats match exactly (no copying is performed).

Constraints:
-   No conversions are performed. The node does not copy, up/download, or resample; it only reinterprets pointers and metadata.
-   For video, mapping between hardware and non-hardware must be consistent: `hw_frames=true` is required for hardware inputs; `hw_frames=false` rejects hardware inputs. Otherwise pointers would become invalid.
-   For audio, planar-to-planar remaps are supported; interleaved requires identical formats and is effectively pass-through.

Examples:

Map V component of `yuv420p` to grayscale:

```
{"type":"reinterpret_planes_video","name":"v_to_gray","group":"proc",
 "src":"v_in","dst":"v_out",
 "dst_pixel_format":"gray",
 "plane_map":{"0":2}}
```

Drop alpha from `yuva420p` to `yuv420p` (default plane map) in hardware frames:

```
{"type":"reinterpret_planes_video","name":"drop_alpha","group":"proc",
 "src":"v_in","dst":"v_out",
 "dst_pixel_format":"yuv420p",
 "hw_frames":true}
```

Audio: select channel 1 (second plane) as mono FLT planar:

```
{"type":"reinterpret_planes_audio","name":"pick_ch1","group":"proc",
 "src":"a_in","dst":"a_out",
 "dst_sample_format":"fltp",
 "plane_map":{"0":1}}
```

### `picture_buffer_sink`

Take a frame and write it to picture buffer that can be later used by `sentinel_video`.

1 input: `av::VideoFrame`

-   `buffer` (string, name of instance-shared object) - mandatory, picture buffer name
-   `once` (bool) - default true, finish after getting a single frame

### `null_sink`

Discards incoming packets just like `/dev/null`.

1 input: anything

no parameters


### `write_audio_envelope`

Writes audio envelope data for waveform display (no images; data only). One binary file per granularity level (like mipmaps for different zoom), plus an `index.json` describing layout. Files are appended incrementally; recording length need not be known in advance. To align envelope samples to video frames, use the video frame duration as one of the granularities (e.g. `"1/25"` for 25 fps).

1 input: `av::AudioSamples`

-   `path` (string) - directory (or base path) for output files; must be a filesystem path
-   `granularities` (list of strings) - segment duration per envelope sample, as rationals in seconds (e.g. `["1/25", "1/2", "1"]`). One file per entry

The node writes `index.json` (version, sample_rate, channels, **levels** map keyed by duration_sec with file name per level, **metrics** map keyed by id with offset_bytes and stride_bytes).

#### Binary layout

Each sample is stored as interleaved records with channel data, currently containing: positive peak, negative peak, RMS. To read one metric across channels, use `offset_bytes` and `stride_bytes` from `index.json`. For forward compatibility, do not assume that each channel's record will always contain 3 bytes.

Example for 2 channels (one envelope sample = currently 6 bytes):

```
  byte index:   0     1     2   |  3     4     5   |  6   ...
                ^     ^     ^   |  ^     ^     ^   |  ^
  metric:      pos   neg   rms  | pos   neg   rms  | pos
  channel:     ch0   ch0   ch0  | ch1   ch1   ch1  | ch0
  time range:  \________________________________/    \____...
                               0..1                     1...   (unit: segment duration)

  positive_peak: offset_bytes=0, stride_bytes=3  -->  read at 0, 3
  negative_peak: offset_bytes=1, stride_bytes=3  -->  read at 1, 4
  rms:           offset_bytes=2, stride_bytes=3  -->  read at 2, 5
```

Each envelope sample is 1 byte per value, 0.5 dB resolution, -127..0 dB range: 0 = -127dB or less, 254 = -0.5..=0dB, 255 = clip

#### Example `index.json`
```
{
  "channels": 2,
  "levels": {
    "1": { "file": "level_2.bin" },
    "1/60": { "file": "level_0.bin" },
    "1/8": { "file": "level_1.bin" }
  },
  "metrics": {
    "negative_peak": { "offset_bytes": 1, "stride_bytes": 3 },
    "positive_peak": { "offset_bytes": 0, "stride_bytes": 3 },
    "rms": { "offset_bytes": 2, "stride_bytes": 3 }
  },
  "sample_rate": 48000,
  "version": 1
}
```

#### Rendering envelope image recommendations

The renderer needs to:
1. read `index.json`
2. open binary file corresponding to the needed time resolution (recommended: greater or equal to waveform image resolution), specified in `levels` map
3. for each needed metric, initially jump to the `offset_bytes` and then jump by `stride_bytes` to read subsequent interleaved samples (so the actual stride for a single channel is `stride_bytes*channels`)
4. if waveform is to be rectified, compute `max(positive_peak, negative_peak)`
5. if mono waveform is to be displayed, compute maximum (for peaks) or RMS (for RMS) of all channels
6. if the read time resolution was greater than resolution of the waveform to be displayed, compute maximum or RMS of waveform values that correspond to the same “pixel” on the resulting image


### `cuda_ipc_sink` and `cuda_ipc_source`

Build these optional nodes with `HAVE_CUDA=1 HAVE_CUDA_VMM_IPC=1` and the CUDA SDK
headers under `CUDA_ROOT` or on the compiler include path. The default CUDA build
includes the legacy `ipc_cuda_source` using the bundled CUDA loader.

Share linear CUDA video frames between Linux processes on the same GPU. Use
`src` on the sink, `dst` on the source, and the same absolute `socket` path
on both. Set `hwaccel` to the CUDA device name in each graph. For containers,
mount the socket directory in both and assign the same GPU UUID.

The sink accepts NV12, P010LE and RGBA from the CUDA VMM allocator. Set
`vmm_slots` to a capacity from 2 to 32 on a CUDA `mixer_compositor` to render to
this allocator. Size the pool to cover frames held by both graphs. If every
slot is busy, the compositor drops the current tick. The sink rejects frames
from the default CUDA allocator.

The Unix socket transfers allocation descriptors and frame metadata. The source
publishes read-only CUDA frames. Nodes that submit asynchronous reads must
retain the frame until their GPU work completes. A release acknowledgement
permits the sink to reuse the slot. Reconnection creates a new allocation
generation and old frames retain their mappings until released.

With the Python module built, run this example in two shells (or two containers
with the same GPU and a shared, writable socket directory):

```sh
PYTHONPATH=. python3 tests/cuda/smoke_cuda_ipc.py producer /tmp/frames.sock --duration 15
PYTHONPATH=. python3 tests/cuda/smoke_cuda_ipc.py consumer /tmp/frames.sock
```

### `ipc_cuda_source`

Get video frames from CUDA IPC memory. Frame pointer and parameters are read from named pipe. See `src/nodes/cuda/ipc_cuda_source.cpp` for structure.

1 output: `av::VideoFrame` (frame's pixel format will always be `cuda`)

-   `pipe` (string) - mandatory, path to named pipe
-   `hwaccel` (string, name of instance-shared object) - mandatory, name of
    hwaccel previously created with `hwaccel.init`

### `raw_video_file_cuda`

Play a headerless raw NV12, P010 or v210 file, or a live MXL flow, as CUDA frames. Each picture is
read from the file straight into page-locked host memory and the device takes it from there, so the samples are
copied once on the CPU (page cache to that memory). The chain `input_rec` (`rawvideo`) → `demux`
→ `dec_video` → `filter_video` (`hwupload_cuda=pinned=1`) copies them twice and runs four
threads; this node runs one. Nothing is kept between passes: every picture shown is read from
the file and transferred for that showing.

`pixel_format: v210` is packed 10-bit 4:2:2 at the standard row stride (128 bytes per 48 pixels):
the device takes the packed picture and one kernel pass unpacks it there into `storage`. It needs a
`HAVE_NVCC=1` build.

With `url: mxl://<domain directory>?id=<video flow id>` (a `HAVE_MXL=1` build, which links libmxl)
the pictures are the grains of that [MXL](https://github.com/dmf-mxl/mxl) flow instead: each is
copied once out of the flow's shared-memory ring into the page-locked memory (CUDA does not register
the ring's own mapping). The flow must exist when the node starts and be progressive `video/v210` of
`video_size`; timestamps are its grains' indices, their times on the flow's clock (TAI) in grain
periods, to be paced by `realtime` with `tai_delay`, which releases each picture at its own time
(paced by arrival, a source whose start stalled leaves grains out and freezes). The node starts at the
newest grain and waits for the next one for as long as a stalled writer takes. When it falls out of
the ring it returns to the newest grain, and the grains it left behind are a gap in the timestamps.
A grain the writer overwrote during the copy is dropped. When the flow is gone or was created again the node fails, for
`auto_restart` to open it again. All such nodes of a process share one libmxl instance per domain
(each instance holds an inotify instance, of which a user has 128 by default). `stats` adds `lapped`
(grains dropped as overwritten), `resets` (returns to the newest grain) and `skipped` (grains the
writer left out), `read_us` is the copy of a grain without the wait for it, and `due_us` is how long
after its grain's time the last picture went out (`due_max_us` the longest since `stats` was last
read): what `tai_delay` must cover. `loop`, `resident` and `send_eof` do not apply to a flow.

1 output: `av::VideoFrame` (hardware "pixel format" `cuda`). The node blocks while its output
queue is full, so the consumer (typically `realtime`) paces the reading; give the queue a
capacity of 1 to hold one uploaded picture ahead. Timestamps count pictures in a time base of
one frame period.

Parameters:
-   `url` (string, required) - path of the file, or `mxl://<domain directory>?id=<video flow id>`.
    A trailing part of a picture of a file is not shown.
-   `pixel_format` (string, required) - `nv12` or `p010le`, whose rows carry no padding, or `v210`
-   `storage` (string, default `p210le`) - what v210 is unpacked into: `p210le` (every sample as it
    is), `nv16` (4:2:2 rounded to 8 bits), `p010le` or `nv12` (4:2:0: a chroma row is the rounded mean of its two rows; NV12 samples
    are rounded to 8 bits)
-   `field_order` (string, default `progressive`) - `tff` or `bff`: the rows are two woven fields.
    Frames are flagged interlaced with that field order, and 4:2:0 chroma unpacked from v210 is taken
    from the two nearest rows of the chroma row's own field.
-   `video_size` (string, required) - `WIDTHxHEIGHT`; an even width for v210
-   `framerate` (string, required) - rational, e.g. `30000/1001`. For an MXL flow it only stands
    until the flow is open, whose grain rate replaces it.
-   `hwaccel` (string, required) - CUDA device created with `hwaccel.init`
-   `loop` (bool, default `false`) - start again after the last picture. Without it the node
    sends the end-of-file marker (unless `send_eof` is `false`) and finishes, which
    `auto_restart` acts on.
-   `loop_continuous_ts` (bool, default `false`) - timestamps count on across passes instead
    of starting from zero at each one
-   `frame_color` (object, optional) - colour fields written on every frame, as for
    `one_to_many`: `color_trc`, `color_primaries`, `colorspace`, `color_range`
-   `write_combined` (bool, default `false`) - allocate the page-locked memory write-combined.
    Whether that makes the read cheaper depends on the host; measure before using it.
-   `pool_frames` (int, default `0`: no bound) - at most this many device frames. FFmpeg's pool
    grows to the most frames ever out at once and keeps them; bounded, the node waits until one
    comes back, for as long as that takes (as it does for device memory): its last picture stays
    on air meanwhile, and the wait is logged every five seconds. `stats` reports
    `frames_allocated`, `frame_waits` (pictures that had to wait), `waiting` (one does now) and
    `longest_wait_ms`.
-   `resident` (bool, default `false`) - with `loop`: keep the file's pictures in the
    page-locked memory. Each is read when it is first shown and only transferred after that,
    so a pass after the first reads nothing. Where a pass starts the node compares the file's
    modification time and reads the pictures again if it has changed. The memory is the size
    of the file and cannot be swapped out; the node fails to start if it cannot be had.

The read is a blocking local `pread`; there is no read timeout, and a file that ends inside a
picture after it was opened stops the node with an error. `node.object.get <node> stats`
returns `frames`, `passes`, the number of pictures read from the file (`file_reads`) and the
duration of the last read and upload (`read_us`, `upload_us`).

The upload half is `src/nodes/hwaccel/CudaPinnedUploader.hpp`, which any source able to write
its samples where it is told can use.

### `packed_to_cuda`

Packed frames in host memory as CUDA frames: UYVY (8-bit 4:2:2, `uyvy422`: what an NDI receiver or a
capture card delivers) and 8-bit RGB with a fourth byte (`bgra`, `bgr0`, `rgba`, `rgb0`: what an NDI
receiver delivers for a sender with alpha). Each picture is copied once, as it is, into page-locked
host memory; the device takes it from there and one kernel pass unpacks it into the frame. The filter
graph for the same, `format=nv12,hwupload_cuda`, converts every picture with swscale on the CPU
first. Timestamps, metadata and side data pass through. It needs a `HAVE_NVCC=1` build.

-   `src`, `dst` (string) - mandatory, video frame edges
-   `hwaccel` (string, name of instance-shared object) - mandatory, a CUDA device
-   `storage` (string) - what the frames are, whatever arrives: `nv12` (default) or `bgra`.
    `nv12`: 4:2:0 chroma is the mean of two rows (of the same field in an interlaced frame), of 2x2
    pixels for RGB, whose alpha is dropped. `bgra`: for a source keyed or blended by its alpha;
    `bgra` frames are uploaded as they are, alpha straight or premultiplied as it came, and frames
    without alpha (`uyvy422`, `bgr0`, `rgb0`) become opaque.
-   `frame_color` (object) - colour tags to stamp on the frames, as `raw_video_file_cuda`'s. Its
    `colorspace` and `color_range` are also the matrix and range between RGB and Y'CbCr (BT.709,
    limited range without them).

`stats` (`node.object.get`): `frames`, the last picture's `copy_us` and `upload_us`, and the
`pixel_format` that arrives.

### `host_to_cuda`

Frames with alpha in host memory as the mixer's alpha layer on a CUDA device. A frame goes to the
device in the layout its decoder made it, and one kernel pass converts and premultiplies it there.
No CPU converts a sample. A frame decoded into page-locked memory of the device (`dec_video`'s
`pinned_frames`) is read by the device where it is, and the node's thread only queues that and
waits; any other frame is first copied once, as it is, into page-locked memory: a block the
node takes from the device's memory after 50 such frames in a row (the ones before go up through
the driver's own staging) and gives back after 50 read where they are, so that a pinned decoder's
first frames, which come while its blocks are made, do not keep a block for good. The layouts
it reads: packed 8-bit RGB(A) in any byte order (`rgba`, `bgra`, `argb`, `abgr` and their opaque
twins), planar Y'CbCr with or without alpha (4:2:0, 4:2:2, 4:4:4 at 8 to 16 bits, either byte
order: ProRes 4444's `yuva444p12le`, libvpx's `yuva420p`...), semiplanar Y'CbCr and packed 8-bit
4:2:2. A frame in any other layout stops the node with an error naming its pixel format, at
creation when the node upstream knows the format by then: this node never converts on the CPU.
Timestamps, metadata and side data pass through; the frames leave tagged premultiplied. It needs a
`HAVE_NVCC=1` build. `packed_to_cuda` is the node for sources shown as video, without alpha.

-   `src`, `dst` (string) - mandatory, video frame edges
-   `hwaccel` (string, name of instance-shared object) - mandatory, a CUDA device
-   `storage` (string) - what the frames are:
    -   `bgra` (default): 8-bit premultiplied BGRA. Frames without alpha become opaque; alpha 0
        stores zeros, whatever colour the file keeps there.
    -   `yuva`: `canvas_format` with its Y and CbCr premultiplied over video black and an alpha and
        a chroma alpha plane in `data[2]` and `data[3]` (`src/nodes/hwaccel/yuva_frame.hpp`).
-   `alpha_mode` (string) - `auto` (default: as each frame is tagged, straight without a tag),
    `straight` or `premultiplied`: whether the frames' colour is still to be multiplied by their alpha.
-   `canvas_format` (string), `canvas_color` (string) - `yuva`: `nv12`, `nv16`, `p010le` or `p210le`,
    and `sdr` (default), `hlg` or `pq` (10-bit formats), which SDR graphics are converted to.
-   `source_color` (object) - `colorspace` and `color_range` the frames' Y'CbCr is read with
    instead of their own tags (untagged: BT.709 from 720 rows up, BT.601 below; limited range).
-   `source` (string) - whose frames these are, for the error that names an unreadable format.
-   `frame_color` (object) - colour tags to stamp on the frames, as `raw_video_file_cuda`'s.

`stats` (`node.object.get`): `frames`, `direct_frames` (those read where they were decoded),
`pinned_mib` (the page-locked decoder frames of the whole device, every source's), the
last picture's `copy_us` (0 for a direct one), `upload_us` and `convert_us` (the conversion's time
on the device), the `pixel_format` that arrives, the `storage`, the `alpha_mode` and
`premultiplied_source` (the last frame's). `conversion` (`node.object.set`): `{"alpha_mode": ...}` from the next frame on.

### `cuda_alpha_layer`

A key and fill pair as one alpha layer: two inputs of GPU-decoded video, the fill and the key,
whose luma is the fill's alpha, become the frames `host_to_cuda` makes of a picture with alpha of
its own. Neither is decoded on the CPU or uploaded: one kernel pass reads both decoded frames where
they are. The fill is any semiplanar or planar Y'CbCr layout (`nv12`, `p010le`...), the key any
whose luma is a plane of its own; both are CUDA frames with device pointers (not CUarray-backed)
of one size. A frame whose partner never comes is dropped and counted, so a key never slides
against its fill. Timestamps, metadata and side data are the fill's. It needs a `HAVE_NVCC=1` build.

-   `src` (list of 2 strings) - mandatory: the fill's edge, then the key's
-   `dst` (string) - mandatory, video frame edge
-   `hwaccel` (string, name of instance-shared object) - mandatory, a CUDA device
-   `fps` (string) - mandatory, the pair's frame rate (`50`, `60000/1001`)
-   `pairing` (string) - `pts` (default): a fill frame leaves with the key frame of its own
    timestamp and no other, for two files paced by one clock. `latest`: with the newest key frame
    not later than it, for two live feeds.
-   `tolerance` (float, seconds) - how far apart two timestamps of one instant may be; half a frame
    of `fps` by default. `max_skew` (int, default 2) - frames a side may wait for the other.
-   `key_range` (string) - `limited` (default: a key signal, 16 clear and 235 opaque at 8 bits) or `full`.
-   `alpha_mode` (string) - `premultiplied` for a shaped fill (already multiplied by its key);
    `auto` and `straight` multiply it.
-   `storage`, `canvas_format`, `canvas_color`, `source_color`, `source`, `frame_color` - as `host_to_cuda`'s.

`stats` (`node.object.get`): `frames`, `convert_us`, `storage`, `pixel_format` and `key_format`,
`alpha_mode` and `pairing`: `paired`, `dropped_fill`, `dropped_key`, `waiting_key`, `waiting_fill`,
`resets` (timestamps went back), `skew_max_us`, `held_fill` and `held_key`. `conversion`
(`node.object.set`): as `host_to_cuda`'s.

### `ipc_audio_source`

Get audio frames from named pipe. See `src/nodes/ipc_audio_source.cpp` for header structure. Header must be followed by interleaved audio samples.

1 output: `av::AudioSamples`

-   `pipe` (string) - mandatory, path to named pipe

### `extract_cc_data`

1 input: `av::VideoFrame`, 1 output: `av::Packet`

Extract ATSC A53 Part 4 Closed Captions data from video frame. Subtitle codec is usually EIA-708 or 608 in such side data. When outputted to UDP with libavformat's [special `data` 'muxer'](https://ffmpeg.org/ffmpeg-formats.html#Raw-muxers) (see [`examples/extract_cc_data.avplumber`](../examples/extract_cc_data.avplumber)), subtitles can be parsed using [CCExtractor](https://ccextractor.org/) or GStreamer (YMMV).

no parameters

### `firewall`

Drop data with invalid timestamps; pass through otherwise. Useful to prevent malformed inputs from propagating downstream.

1 input, 1 output: anything

no parameters

### `ipc_dmabuf_source`

Receive GPU frames via a UNIX domain socket with FD passing (DMA-BUF). Produces DRM PRIME frames with metadata taken from the sender.

Frame references retain their release-ACK connection through node shutdown or
reconnection. The matching dma-browser sender stops deliveries on `Drain` and
reclaims outstanding frames on `Drained`, sent after the last reference is freed.
An unclean disconnect quarantines unacknowledged browser textures; see
[DMA-BUF recovery and counters](../deps/dma-browser/README.md#frame-lifetime-and-transport-counters).

Each frame is a 48-byte `TexInfo` header with one DMA-BUF fd sent via `SCM_RIGHTS`.
Stock Electron waits for its GPU work before delivering the paint event.

1 output: `av::VideoFrame` (hardware "pixel format" `DRM_PRIME`)

Parameters:
-   `socket` (string, required) - path to the UNIX domain socket
-   `hwaccel` (string, optional) - name of `hwaccel` object; when set, a matching `hw_frames_ctx` is attached for downstream filters/encoders
-   `fps` (rational string, optional) - publishes the sender's requested frame rate to downstream nodes; frame timestamps use a `1/1000000` time base
-   `hold_frames` (integer 0 to 63, optional, default `0`) - frames the sender always has out with this
    node. `0` sends each release ACK when the graph lets its frame go. With `N`, a frame the graph lets go
    waits until more than `N` are out, which the next arriving frame makes so: one buffer goes back per
    buffer handed out, and frames let go together after a stall go back one per new frame. Chromium's
    capture pool keeps two idle buffers, destroys the rest and allocates when it has none, so its size
    follows how many frames the consumer holds; a constant `N` keeps it on a fixed set of buffers, and
    downstream imports are never released or registered again. Set `N` below the sender's `ringSize`
    (the mixer uses `ringSize` − 1) so the sender keeps delivering. Retiring a connection returns
    everything at once. The removed `return_queue` parameter is refused.

`node.object.get <node> frame_stats` reports the received-frame count, plus
released frames, sent ACK messages, pending ACK messages, frames let go and waiting (`returns_queued`) and frames out with this node (`outstanding`) on the current
connection. ACK counters reset on reconnection; the received count does
not. Lifecycle drain markers also count as sent messages. Pending ACKs distinguish
frames already released by the graph from frames still referenced downstream.

### `ipc_socket_audio_source`

Receive audio frames over a UNIX domain socket. Expects a simple header followed by interleaved float32 PCM.

1 output: `av::AudioSamples`

Parameters:
-   `socket` (string, required) - path to the UNIX domain socket
-   `sample_rate` (int, default `48000`)
-   `channels` (int, default `2`)
<!-- -   `bytes_per_sample` (int, default `4` for float32) CHANGING NOT IMPLEMENTED -->
-   `reconnect_delay_ms` (int, default `50`)

### `cuda_to_egl_image`

Convert CUDA `av::VideoFrame` to `EglImageFrame` (RGBA) using CUDA kernels and an EGL-backed texture pool. Intended for zero-copy rendering paths (e.g. OBS).

1 input: `av::VideoFrame` (pixel format `cuda`), 1 output: `EglImageFrame`

Parameters:
-   `pool_id` (name of instance-shared object, default `"default"`) - shared EGL image pool id
-   `pool_size` (int, default `8`) - pool capacity

### `drm_prime_to_cuda`

Import DRM PRIME frames into CUDA frames via EGL/GL interop, without copying: the output
frame is the mapped buffer and keeps the input frame, and with it the producer's buffer,
until the last consumer releases it. Non-DRM PRIME frames are passed through unchanged.
A tiled (array) import is a texture-backed frame that only the CUDA compositor's
RGB-to-YUV path samples; the compositor rejects other combinations before submitting
draw work.

1 input: `av::VideoFrame` (expects `DRM_PRIME` hardware "pixel format", pass-through otherwise), 1 output: `av::VideoFrame` (hardware "pixel format" `cuda`)

Parameters:
-   `hwaccel` (string, required) - CUDA device created with `hwaccel.init`

Retired imports are released on a cleanup worker shared by the instance. Incoming
frames needing a new import are dropped while cleanup is pending or their import
budget is full; cached imports continue normally. Dropped inputs release their
browser capture slots.

`node.object.set <node> purge_idle <ms>` releases, within a quarter of a second, every import that
no frame holds and none has used for that many milliseconds, without waiting for `import_ttl_ms`
or for the next frame: for a caller that knows a burst of allocations is over, such as a show that
has finished starting. They count as `expired`.

`node.object.get <node> import_stats` includes an `admission_dropped` frame
counter, a `texture_failed` frame counter (an array import whose texture object
could not be created; the frame is dropped) and instance-wide cleanup counts. These counters distinguish admission
drops from EGL/CUDA import work without per-frame logs. `allocations` counts the distinct producer
allocations ever imported and `reimports` the registrations of one seen before (it had expired or
been evicted): a producer recycling a fixed pool stops adding `allocations` once its pool is seen.

### `cuda_to_v210`

Packs CUDA frames into headerless `v210` packets with a CUDA kernel, one packet per frame, and DMAs each one into pinned memory the muxer reads directly - so a GPU graph can publish uncompressed video (an MXL flow, an SDI-style feed) without `hwdownload` and without the CPU `v210` encoder.

The node acts as the encoder for the muxer below it, so no `enc_video` belongs in between. Geometry, frame rate and time base are taken from the nodes above at creation time, because the `output` node opens its format context then; the parameters override them, or stand in when the node above reports none.

1 input: `av::VideoFrame` (hardware "pixel format" `cuda`; `p210le`, `yuv422p10le`, `nv12` or `p010le`), 1 output: `av::Packet` (`stride * height` bytes each)

10-bit 4:2:2 input (`p210le`, `yuv422p10le`) is packed as it is. What NVDEC decodes 4:2:0 video to is converted in the same kernel, so a decoder feeds the node without a `scale_cuda` in between and its frame pool: `nv12` samples get two zero low bits (limited range stays exact: 16..235 becomes 64..940), and the chroma of `nv12` and `p010le` is interpolated linearly between its two nearest rows (weights 3:1, chroma sited midway between two luma rows, picture taken as progressive).

Parameters:
-   `width`, `height` (int) - even width, default the geometry reported from above
-   `stride` (int) - row pitch in bytes, default the 128-byte aligned v210 pitch
-   `fps` (rational string) - stream frame rate, default the frame rate reported from above; required if nothing above reports one, because the MXL muxer derives the flow's grain rate from it
-   `timebase` (rational string) - default the time base reported from above, else `1/fps`

### `object_tracker`

Apply ByteTrack to object detections already attached to a video frame. The node is
model- and domain-neutral: by default it tracks every detection in `yolo_detections`.

1 input: `av::VideoFrame`, 1 output: the same frame with track annotations added

Parameters:
- `metadata_key` (string, optional, default `yolo_detections`) - detection payload to update
- `target_labels` (array of strings, optional) - track only matching labels
- `target_class` (int, optional) - track only this class ID
- `min_conf` (number, optional, default `0.01`) - minimum detection confidence
- `frame_rate`, `track_buffer`, `track_thresh`, `high_thresh`, `match_thresh`, `low_match_thresh` - ByteTrack tuning
- `camera_shot_metadata_key` (string, optional) - reset tracks on shot transitions
- `predict_on_empty`, `emit_lost_tracks` (bool, optional) - lost-track output behavior

### `draw_bbox`, `draw_bbox_labels`, `draw_trail`, `draw_keypoints`, `draw_segmask`

Draw detection results that are already attached to a video frame as JSON
metadata: boxes, labels of 5x7 bitmap text (`A`-`Z`, `0`-`9`, `: _ - .`), a
trail of line segments, pose keypoints, segmentation masks. Built with
`HAVE_CUDA=1` and `NEURAL_NET=1`. The box and label parameter tables are in
[draw_bbox](../node_documentation/draw_bbox.md) and
[draw_bbox_labels](../node_documentation/draw_bbox_labels.md).

1 input: `av::VideoFrame`, hardware "pixel format" `cuda` or `cuarray`, software
format `nv12` (anything else is an error), 1 output: `av::VideoFrame`, always
`cuda`, with the input's timestamps, metadata and side data

The node never draws on a frame another reader may hold. Which frame it draws
on depends on its input:
-   `cuda` from the picture pool of a draw node above, when no other frame
    references it: the input frame itself, without a copy. This is checked for
    every frame. A `split`, a wiretap or a node that keeps frames between two
    draw nodes leaves a second reference, and the node then copies, into a
    frame of the pool the picture came from.
-   any other `cuda` frame: a copy in a frame of a pool the node owns. The pool
    has the device, the software format and the width and height of the input's
    frames context, so the copy has the layout and the size a frame of the
    input's own pool has (the size of the frames context, which for a decoder
    can be the coded size, 1088 lines for 1080p H.264). Both planes are copied
    with one call when the two frames hold them in a single buffer at one
    pitch, otherwise with one call each.
-   `cuarray` (an NVDEC surface, which is also the decoder's reference
    picture): a linear picture of it at the frame's size, read once through
    the rect compositor's array reader (`cuda_rect_draw`, so it needs
    `HAVE_NVCC=1`) into a frame of the same pool. The stream is synchronized
    and the surface released before the frame is put, also when the draw
    fails, so a draw node holds one decoder surface while it processes a frame
    and none while it waits.

So the first draw node of a chain makes the picture and the nodes below draw
on it: one picture per frame and chain, whatever the input storage. This is
the usual case, not a guarantee: a node releases its own reference to a frame
only after it has put it, and a node below that takes the frame before that
sees two references and copies. The `pictures` object counts both.

The output frames of a chain belong to the frames context of its first node's
pool, not to the one the input came from. It is recreated when the input's
device, width or height changes and when the node is restarted. A consumer
that binds to one frames context, such as an `hwdownload` filter, has to be
set up again then, as it has to when the context of its input changes.

All nodes of a chain run on the CUDA stream of the frame's device, for a
CUarray decoder its own stream; the nodes take no `hwaccel` parameter. A node
synchronizes that stream after its kernels. A node with nothing to draw on a
linear frame launches nothing and does not synchronize: a copy it made is
still queued on that stream when the frame is put.

`node.object.get <node> pictures` returns how many frames the node drew on a
picture made of a CUarray (`from_array`), on a copy (`copied`) and on its input
frame (`in_place`).

Coordinates: `detections[].xyxy` is in model pixels unless the payload has a
`coord_space` other than `model`, in which case it is in pixels of the frame
the node receives. Model pixels are mapped with `model_content_width`,
`model_content_height`, `model_content_offset_x`, `model_content_offset_y` when
set (a letterboxed model input), otherwise scaled by the frame size over the
payload's `model_width`, `model_height`.

Parameters common to all:
-   `metadata_key` (string) - the frame metadata entry to draw; default
    `reframer_bbox` (`draw_bbox`), `yolo_players` (`draw_bbox_labels`),
    `yolo_detections` (`draw_trail`, `draw_segmask`), `yolo_pose`
    (`draw_keypoints`). `draw_bbox` and `draw_bbox_labels` also take
    `metadata_keys` (array).
-   `model_content_width`, `model_content_height`, `model_content_offset_x`,
    `model_content_offset_y` (number, default `0`: unused)
-   `debug_log_every_n` (int, default `0`)

### `ml_debug`

Everything a model says about a frame, drawn in one pass: detection boxes,
their labels, pose or face keypoints and a trail. `layers` (array, required)
are painted in the order given. A layer has a `kind` and the parameters of the
draw node of that kind, which reads the frame's metadata for it:

| `kind` | Reads and takes the parameters of |
|---|---|
| `boxes` | `draw_bbox` |
| `labels` | `draw_bbox_labels` |
| `keypoints` | `draw_keypoints` |
| `trail` | `draw_trail` |

```json
{"type": "ml_debug", "src": "detected", "dst": "drawn", "layers": [
  {"kind": "boxes", "metadata_key": "yolo_players", "label_colors": {"Player": "green"}},
  {"kind": "labels", "metadata_key": "yolo_players", "label_template": "ID:{track_id}", "font_scale": 1},
  {"kind": "keypoints", "metadata_key": "yolo_pose", "radius": 3, "color": "green"},
  {"kind": "trail", "metadata_key": "ball_trail", "thickness": 1, "color": "light_blue"}
]}
```

The frame comes out as it would from a chain of those draw nodes in the same
order, pixel for pixel, and the node handles frames as they do (input and
output formats, the picture it draws on, the `pictures` object). What differs
is the work: a metadata key that several layers read is parsed once; the items
are sorted on the CPU into the 16x16-pixel tiles they touch, and one kernel
launch visits only those tiles, each thread only the items of its tile; the
stream is synchronized once. A draw node launches a thread for every pixel of
the frame and every thread tests every item, so 118 face landmarks on a
1920x1080 frame are 306 million tests there and some tens of thousands here.

`node.object.get <node> draw` returns the `items` and `tiles` of the last frame
and the `frames` that had anything drawn on them.

`tests/cuda/nvdec/draw_arrays.py` runs chains on linear and on CUarray decode
on an NVIDIA GPU: an undrawn chain against the plain decode, three `draw_bbox`
against one, one `ml_debug` against the chain of four draw nodes and against
three `draw_bbox`, CUarray against linear, the `pictures` counters, and with
`--expect` the linear cases against a report of another build.
`tests/test_draw_picture_frame.py` checks without a GPU which frames count as
private, which pool a copy comes from, when one call may copy both planes, and
that mask side data keeps its buffer.

### `drm_prime_to_egl_image`

Import DRM PRIME (DMA-BUF) frames into an `EGLImageKHR` via `EGL_EXT_image_dma_buf_import` and output them as `EglImageFrame` (no CUDA processing).

1 input: `av::VideoFrame` (expects `DRM_PRIME` hardware "pixel format"; non-DRM PRIME frames are dropped), 1 output: `EglImageFrame`

Supported DRM formats (layer0/plane0 only):
- `DRM_FORMAT_ABGR8888`
- `DRM_FORMAT_ARGB8888`

Cache behavior:
- Identifies a physical allocation by `st_dev`, `st_ino`, dimensions, DRM fourcc,
  modifier, plane offset, and plane pitch. FD integers are not identity because
  they can be reused.
- Keeps a duplicated DMA-BUF FD alive with every cached `EGLImageKHR`.
- Reuses the same immutable `EGLImageKHR` when that allocation returns. The
  producer/consumer protocol must retain each delivered frame until downstream
  GPU reads finish; `ipc_dmabuf_source` provides that ordering through release
  acknowledgements.
- Evicts idle entries after `ttl` and the least-recently-used entry at the configured limit.

Parameters:
- `cache_mode` (string, optional, default `"reuse"`) - `reuse` or `off`
- `ttl` (float seconds, optional, default `3.0`) - cache entry time-to-live
- `max_cache_entries` (integer, optional, default `64`) - maximum retained imports
- `debug_log_every_n` (integer, optional, default `0`) - periodically log aggregate cache counters

### `egl_image_cuda_overlay`

Scale and compose multiple cached `EglImageFrame` inputs directly into one
pitched CUDA RGB0 frame (or RGBA with `output_alpha`). Each stable input image
is registered once with
`cuGraphicsEGLRegisterImage`; its `CUeglFrame` and CUDA texture object are then
kept for that physical allocation. CUDA EGL image resources do not require
per-frame map/unmap. Every output tick samples the cached texture objects with
bilinear scaling and writes the configured rectangles directly. There are no
per-input CUDA frames, scale filters, or pixel copies.

The node owns its output clock. It keeps the latest frame independently for
each input, so a stalled input repeats its last image without blocking other
inputs or the program output. The frame lifetime holders are released only
after a CUDA event confirms that the sampling kernels have completed.

N inputs: `EglImageFrame`, 1 output: CUDA `av::VideoFrame` with RGB0 or RGBA
software format

Parameters:
- `src` (array of edge names, required) - input EGL image edges
- `dst` (string, required) - output CUDA video edge
- `hwaccel` (string, required) - CUDA device created with `hwaccel.init`
- `width`, `height` (integers, required) - output canvas dimensions
- `layers` (array, required, one per input) - objects containing `dst_x`, `dst_y`, `dst_w`, and `dst_h`
- `fps` (ratio string, optional, default `"60/1"`) - independent compositor output rate
- `output_alpha` (boolean, optional, default `false`) - advertise RGBA output,
  clear uncovered pixels to transparent black, and copy each layer's source
  alpha when its EGL format exposes one (otherwise opaque). The default keeps
  the existing opaque RGB0 output for encoder compatibility. Layers overwrite
  earlier rectangles; this option preserves alpha for downstream composition,
  it does not add source-over blending between overlapping layers.
- `cache_ttl` (float seconds, optional, default `3.0`) - idle interop-slot lifetime
- `max_cache_entries` (integer, optional, default `440`) - maximum registered slots
- `debug_log_every_n` (integer, optional, default `0`) - periodically log aggregate compositor counters

`tests/cuda/test_egl_overlay_alpha.cu` checks the production kernels on an
NVIDIA GPU, including opaque compatibility, alpha lane layouts, transparent
uncovered pixels, bilinear alpha sampling, and pitched output. It does not
replace an end-to-end DMA-BUF/browser interop test.

### `cuda_rect_overlay`

Compose CUDA frames into one canvas: each layer scales one input's frame, or a
crop of it, into a rectangle; the background and every layer are drawn in one
kernel launch. The node has no clock: each output frame draws the active
inputs' frames of one timestamp, matched across inputs, and an input without a
frame at that timestamp repeats its previous one. Upstream owns pacing. The
mixer's clocked compositor is [`mixer_compositor`](#mixer_compositor), its
downstream keyer [`mixer_keyer`](#mixer_keyer).

N inputs: CUDA `av::VideoFrame` (`src`, at most 256), 1 output: CUDA `av::VideoFrame` with software format `sw_format`

Parameters:
-   `hwaccel` (string, required) - CUDA device created with `hwaccel.init`
-   `width`, `height` (int, required) - canvas size
-   `sw_format` (string, default `nv12`) - canvas storage: semiplanar YUV
    (`nv12`, `p010le`, `p210le`) or packed 8-bit RGB (`rgb0`, `bgr0`, `rgba`, `bgra`).
    A semiplanar YUV input of another depth or chroma subsampling is converted
    as it is drawn: 8-bit codes are multiplied up to a 10-bit canvas, 10-bit
    codes divided down to an 8-bit one and rounded to nearest
    (`min(255, (v + 2) >> 2)`), without dithering. That is a depth change
    only, not tone mapping, so a deeper input tagged PQ or HLG is an error on
    an 8-bit canvas (the text carries `hdr_source_transfer=pq` or `=hlg`):
    tone map it before the node. With `color` set it is refused like any
    input whose colour tags differ from the canvas's.
-   `layers` (array of objects, required) - at most `max_layers`; each draws
    `input` (an index in `src`; omitted, the layer's position) at `dst_x`,
    `dst_y`, `dst_w`, `dst_h` (size omitted: the source's), optionally from
    `crop` (`{"x", "y", "w", "h"}`, in the picture left after the decoder's
    own crop), with `fit` `stretch` (default) or
    `contain` (`source_canvas` `{"w", "h"}` letterboxes into a virtual source
    canvas), in `z` order (lower first), `blend` honouring the source's alpha.
    `filter` resamples a source on a YUV canvas with `bilinear` (default),
    `bicubic` (4x4 cubic, no prefilter when shrinking), `multisample` (the
    mean of `samples` bilinear samples, `4` (default) or `8`, spread over the
    source area of one output pixel), `area` (the mean of bilinear taps about
    two source pixels apart over that whole area, so every source pixel
    counts) or `auto`: `area` when the layer shrinks by more than `area_above`
    (default `4.0`, never below `multisample_above`), `multisample` when it
    shrinks by more than `multisample_above` (default `2.0`), `bicubic` when
    it enlarges by more than `bicubic_above` (default `1.3`), else `bilinear`;
    the axis with the larger factor decides, shrinking first. `bicubic_param`
    (default `0`) is the cubic's coefficient as FFmpeg `scale_cuda`'s `param`:
    `0` is that filter's default bicubic, which weighs only the two inner taps
    per axis (Hermite), `0.5` is Catmull-Rom. Packed RGB(A) sources (linear or
    DMA-BUF textures) are filtered before their conversion to YUV, on
    alpha-premultiplied colour, so transparent edges do not darken. A chroma
    sample is the mean of its block's luma positions, each sampled with the
    layer's filter, so colour detail is filtered as finely as luma.
    `multisample` and `area` taps use the GPU texture unit's four-texel blend
    (8 fractional weight bits) where that stays within one 8-bit code of the
    exact taps: on an 8-bit SDR canvas, for an opaque or premultiplied 4-byte
    packed layer or a YUV source in CUDA arrays, unrotated or turned by
    quarter turns, shrinking by 2:1 or more on both axes (4:1 for
    `linear_light`), and a linear buffer the driver can bind as a texture
    (pitch a multiple of 32 bytes; logged once otherwise). Elsewhere,
    including 10-bit and HDR canvases, the node takes exact texels, which cost several times the GPU time under `area`
    (`tests/cuda/test_rect_filters.cu` checks both).
    `linear_light` (bool, default `false`) averages a packed RGB(A) source
    under `multisample` or `area` in linear light (through the sRGB
    transfer), so thin light strokes on a dark page keep their weight when it
    shrinks, and thin dark strokes on a light page get lighter. YUV sources,
    the other filters and every layer of a frame holding a transformed layer
    ignore it, so it suits static layouts like thumbnail banks. Layers with
    alpha and linear buffers convert every texel in the kernel under it,
    about three times the plain filter's cost.
    Packed RGB canvases are always bilinear. Per-frame metadata keeps a layer's
    filter settings unless it names them.
    The format is parsed in `src/mixer/primitives/compositor_layers.hpp`.
-   `max_layers` (int, default `256`) - layers per frame; sizes the GPU rect table
-   `active_inputs` (mask, default all) - inputs drawn: a JSON number, or a
    least-significant-bit-first bit string (`"1011"`) beyond 64 inputs
-   `metadata_key` (string, default `rect_overlay_v1`) - frame metadata key
    with per-frame layer changes, `{"layers": [...]}` in `src` order or
    `{"<index>": {...}}`, read from the frame the output copies its properties from
-   `color` (`sdr`, `hlg` or `pq`, optional) - canvas colour contract: inputs'
    colour tags are checked against it and the output carries it; HDR needs
    10-bit storage. Unset, the output takes its tags from that metadata frame.
-   `sdr_white`, `hdr_peak` (float nits, default `203`, `1000`) - graphics
    white and peak with `color`
-   `warmup_timeout_ms` (int, default `0`: no bound) - how long to wait for
    every active input's first frame before drawing without the missing ones
-   `debug_log_every_n` (int, default `0`) - log every n-th output frame

`node.object.set <node> active_inputs <mask>` and
`node.object.set <node> layers [...]` change the mask and the layers. The
parameters `fps`, `aux_mode`, `clock_input`, `subscriptions` and
`pgm_delay_frames` fail, as do the objects `prewarm_inputs`, `warm_reset`,
`composition` and `fade_inputs`: they belong to `mixer_compositor` and `mixer_keyer`.

### `mixer_compositor`

The mixer's clocked compositor: its scene slots, the wipe overlay and the AUX
buses. Parameters as for [`cuda_rect_overlay`](#cuda_rect_overlay), but the node
owns its output clock: inputs are live with monotonic timestamps, and for every
tick of `fps` a shared playout (`src/mixer/Playout.hpp`) picks each input's
frame stamped nearest that tick, drawn `latency_ms` after it. A late input
repeats its previous frame rather than delaying the output. See
[mixer.md](mixer.md).

Parameters, in addition:
-   `fps` (ratio string, required) - output rate
-   `latency_ms` (float, default two frames, at most six) - how long after a
    tick its frame is drawn: the inputs' arrival budget
-   `pgm_delay_frames` (int, optional) - match the last input that many ticks
    back (a Program preview's finished program arrives one frame after its sources)
-   `input_poll_ms` (int, default `0`) - `0`: the output thread is woken by every
    frame an input gives. Above `0`: it sleeps until the next deadline or a control
    change and looks for frames at most this often in between. A tick is drawn at its
    deadline in both cases; the second spares a compositor with many inputs thousands
    of wake-ups a second. Each input's queue must hold what arrives within one interval.
    `node.object.get <node> status` reports the setting and `input_passes`, how often
    the thread has looked.
-   `gpu_handoff` (bool, default `true`) - hand each frame on once its draw is queued, without
    waiting for the GPU: the next tick waits for the draw before it (normally long finished) and
    the source frames a draw reads stay held until then. Consumers order on the frame's CUDA
    stream (FFmpeg filters and NVENC use it, compositors wait for their producers' streams), so
    a draw that the GPU starts late, behind another process's work, no longer lengthens the
    tick. `false` waits for each draw before handing its frame on.
-   `aux_mode` (bool, default `false`) - an AUX bus: a private CUDA stream,
    subscribed inputs, layers from `composition` only (no per-frame metadata
    layers), and frames dropped rather than waited for when the output edge is full
-   `output_hwaccel` (string, required with `aux_mode`) - name the bus's device
    with that stream is published under, for its conversion and encoder
-   `subscriptions` (array of strings, required with `aux_mode`) - one shared
    frame subscription per input, in `src` order; sources never wait for the bus
-   `mixer` (string, optional with `aux_mode`) - the mixer whose scene
    definitions are frozen from then on

`clock_input` fails: it is `mixer_keyer`'s.

Objects (`node.object.set`):
-   `active_inputs`, `layers` - as for `cuda_rect_overlay`
-   `prewarm_inputs` (mask) - inputs whose frames advance through the playout
    without being drawn, so a switch to them is immediate
-   `warm_reset` - reject frames stamped over a tick before the one being
    drawn; prewarmed inputs keep their held pictures
-   `release_input` (input index) - the source left the show: its frames are let go of
    instead of its last picture being held, no tick waits for it, and when it comes back it
    shows from its first frame's own tick on, without delaying a tick for it
-   `free_parked_decoder` - destroy one parked decoder (`dec_video` `park`) now, oldest
    first, on the control thread; fails when none is parked
-   `composition` (`aux_mode` only) - `{"layers": [...], "active_inputs": <mask>,
    "revision": "<string>"}`: applied on the tick its new inputs are ready; if
    they are not ready within max(250 ms, twice `latency_ms`), the previous
    layout stays and `composition_error` says so. `revision` (optional) names it
    in the status once it is drawn.

`node.object.get <node> status`: `output_drops` (frames dropped for a full
output edge; the bus keeps playing and draws again once it has room), `playout`
(`frames`, `repeats`, `discarded`, `overflow`, `missed_deadlines`: totals over the inputs; `node.object.get
<node> per_input` gives `repeats`, `discarded` and `overflow` of each input, for finding the one that
misbehaves), with `aux_mode` `composition_pending`, `composition_error` and
`composition_revision`, the revision of the composition being drawn (set when
one is applied at once or a staged one becomes ready, unchanged when a staged
one is dropped; empty for one without a revision). `decoders`, the same from every
compositor, is the show's decoder health (see `dec_video`): `degraded_now`,
`surface_exhaustions`, `surface_exhausted_now`, `surface_repeats`, `pools_mib` and, with parking, `parked`,
`parked_mib`, `parked_total`, `parked_freed`, `parked_reused`.

`node.object.set <node> reset_counters true` starts `missed_deadlines`, the per-input counters,
`output_drops` and `playout.timing` again from zero, for a caller that has finished starting the
show; `frames` keeps counting and the playout is not disturbed.

`playout.timing` says where each drawn tick's time went: `period_ms`, `bounds_ms` (the upper
bounds of all buckets but the last: a quarter, a half, three quarters, one, one and a quarter,
one and a half, two and three frame periods) and four histograms, each with `counts` per bucket,
`count`, `mean_ms` and `max_ms` since the node started, and `p95_ms` and `p99_ms` over the last
`recent` ticks (at most 600): `draw` (the whole draw), `issue` (queueing
it: the node's own work and the CUDA library's locking), `gpu_wait` (waiting for the GPU to finish
it and the frames it reads; with `gpu_handoff`, the previous tick's draw) and `downstream` (waiting for room on the output edge). A draw in the
first four buckets fitted its slot.

### `mixer_keyer`

The mixer's downstream keyer (DSK): blended key layers over the program.
Parameters as for [`cuda_rect_overlay`](#cuda_rect_overlay); the program input
drives the output. Each program frame is drawn at once over every key above
fade level 0, with each key's newest frame stamped at or before that program
tick. Keys are never waited for; with no key visible the program frame passes
through untouched.

With keys visible the whole canvas is composed in one pass. Keys named in
`bounded_keys` may instead be composed alone: when every visible key is one of
them, the output is a copy of the program frame on which only the rectangles
those keys cover are composed, so a key on a third of the picture costs a third
of the compositing. Keys that overlap share a rectangle. This needs the program
layer to be the program frame unchanged (the canvas's format and size, drawn
whole and unscaled) and the keys to lie in at most four separate rectangles
covering at most 60 % of the canvas; otherwise the whole canvas is composed.
The picture is the same either way.

Parameters, in addition:
-   `clock_input` (int, required) - the program's index in `src`
-   `bounded_keys` (array of ints or bool, default none) - the inputs of the
    keys whose rectangles may be composed alone; `true` names every key
-   `fps` (ratio string, required) - the program's rate; paces the key
    subscriptions and the fades
-   `subscriptions` (array of strings, optional) - one shared frame
    subscription per input, in `src` order; an empty name (the program)
    subscribes nothing
-   `mixer` (string, optional) - the mixer whose background transitions the
    Next Transition keys follow (see `prepare_inputs`)
-   `ftb_input` (int, optional) - an input nothing feeds: the keyer holds one
    opaque black frame there, which its layer stretches over the canvas above
    every key. Its key fade is the fade to black of the keyed program; the
    clean feed, taken before the keyer, is never faded.

`aux_mode`, `latency_ms` and `pgm_delay_frames` fail: the keyer has no playout.

Objects (`node.object.set`):
-   `active_inputs <mask>` cuts the keys to the mask; `fade_inputs {"active_inputs":
    <mask>, "duration_ms": 0..10000, "curve": <name>}` fades the keys the mask
    changes (0 cuts)
-   `key_changes {"inputs": <mask>, "active_inputs": <mask>, "toggle": bool,
    "duration_ms": 0..10000, "curve": <name>}` changes the keys in `inputs`
    together on the next program frame, to the mask or (`toggle`) to the
    opposite of their state; a cut also ends a fade they are running
-   `prepare_inputs {"inputs": <mask>}` selects the Next Transition keys. From
    the first program frame of each following background take of `mixer`, a
    key turning on is at the take's progress and one turning off at its
    complement: they mix with a mix, hold when it is held, follow the lever, cut
    with a cut and switch at a wipe clip's cut point, both ways with the lever's
    wipe. A completed take leaves
    them switched; a cancelled one returns them to the state they had. A
    command for such a key during the take ends the take for it first.

`node.object.get <node> keys` lists, per key input, what the last program frame
showed: `on` (the key's state), `on_air`, `phase` (`on`, `off`, `fading-in`,
`fading-out`, or `unknown` before the first frame), `opacity`, `available` (it
has a frame), `pending` (the state is not on air yet) and `next_take`.

### `mixer_pvw_follow`

The only writer of an AUX bus compositor's `composition`: each one is the
layers of the mixer's preview scene followed by a base, so the preview changes
on the bus frame that leaves it with the take's first program frame (see
[mixer.md](mixer.md#aux-bus-follower)). What the layers draw is the control
side's: this node knows no cells. No edges.

Parameters:
-   `mixer` (string, required) - the mixer whose preview changes it follows
-   `compositor` (string, required) - the bus's `mixer_compositor` (`aux_mode`),
    resolved once at creation
-   `fps` (ratio string, required), `latency_ms` (float, required) - the bus
    compositor's rate and playout latency
-   `main_latency_ms` (float, default `latency_ms`) - the main mixer's playout
    latency: when a program frame leaves its compositor
-   `pgm_delay_frames` (int, default 0) - the bus's program input delay
-   `align` (string, default `program`) - `program`: change with the program
    output; `pgm_tile`: with the bus's program input, `pgm_delay_frames` later
-   `layout` (object, optional) - the initial `layout` object

Objects (`node.object.set`):
-   `layout` - `{"revision": "<string>", "pvw": {"<scene>": {"layers": [...],
    "active_inputs": <mask>}, ...}, "base": {"layers": [...], "active_inputs":
    <mask>}}`, replaced as a whole and applied at the next wake. Every
    composition carries its `revision`.

`node.object.get <node> status`: the last change's `pvw_scene`, `pgm_scene`,
`kind`, `align`, `target_tick` and latencies (`pvw_latency_ms`,
`pgm_latency_ms`, `pvw_minus_pgm_ms`, `last_change_to_apply_ms`,
`last_target_error_ticks`, `target_unreachable`), the `layout_revision` it
holds and `error`.

Objects (`node.object.set`):
-   `active_inputs` (mask) - the keys on air, switched with a cut
-   `fade_inputs` (`{"active_inputs": <mask>, "duration_ms": 0..10000, "curve":
    "linear"}`) - the keys the mask switches fade over `duration_ms`; `curve`
    is `linear`, `ease-in`, `ease-out` or `ease-in-out`
-   `layers` - as for `cuda_rect_overlay`

### `jittergen`

Enabled only if avplumber is compiled with `BUILD_TYPE=Debug`. Delay packets
or frames for a random time. Timestamps aren't modified. Delay will be
gradually decreased down to 1ms if a congestion is detected.

1 input, 1 output: anything

### `delaygen`

Enabled only if avplumber is compiled with `BUILD_TYPE=Debug`. Delay packets or frames for specified time. Timestamps aren't modified.

1 input, 1 output: anything

-   `delay` (float) - mandatory, delay in seconds
