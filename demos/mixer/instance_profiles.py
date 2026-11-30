"""Source capacity of each instance type the mixer setup supports.

The T4 and L4 entries record measurements (docs/capacity.md), with derived values noted
beside them. GeForce uses the L4 workload as an editable experiment. Per-rate
tables cover every frame rate the setup offers; a profile's "mode_limits" replace, on one canvas
("bit_depth:chroma"), the limits measured apart there. setup_runtime.py applies the selected profile
and serves it to setup.html. Standard library only: tests/check_setup.cjs loads it with any
python3.
"""

from copy import deepcopy
from enum import Enum


class InstanceType(str, Enum):
    TESLA_T4 = "tesla_t4"
    NVIDIA_L4 = "nvidia_l4"
    NVIDIA_L4_CUARRAY = "nvidia_l4_cuarray"
    GEFORCE = "geforce"


# Not capacities: the range the setup offers per output, and each output's encode until the setup
# sets another: the programs (sdr, hdr) and the clean feed (sdr_clean) at p3, every aux bus at p1.
_BITRATE_KBPS = [250, 20000]
_ENCODE_DEFAULTS = {
    "sdr": {"codec": "h264_nvenc", "preset": "p3", "bitrate_kbps": 6000},
    "hdr": {"codec": "hevc_nvenc", "preset": "p3", "bitrate_kbps": 8000},
    "sdr_clean": {"codec": "h264_nvenc", "preset": "p3", "bitrate_kbps": 6000},
    "aux": {"codec": "h264_nvenc", "preset": "p1", "bitrate_kbps": 4000},
}

INSTANCE_PROFILES = {
    # GCP: one Tesla T4 (one Turing NVENC, 15 GB), 16 vCPU; 1920x1080 inputs.
    InstanceType.TESLA_T4: {
        # Unique sources on an SDR canvas, keys included: 110 is the 30 fps baseline and covers 25
        # (fewer frames on every engine), 75 measured at 60. 50 fps scales the 60 fps total by frame
        # rate (90, not measured); the caps below bound it to 82, which passed.
        "sources": {25: 110, 30: 110, 50: 90, 60: 75},
        # Share of that total a "bit_depth:chroma" canvas carries. HLG 4:2:0: 90 of 110 at 30 fps,
        # above which the GPU-side SDR-to-HLG work saturates NVDEC, and 61 of 75 at 60, where 64 ran
        # out of GPU compute. HLG 4:2:2 costs more GPU per source: 55 at 60 fps keeps the margin of
        # 61 at 4:2:0 (61 and 57 ran at GPU p95 92-96%); 81 at 25/30 fps is not measured (90 passed).
        "mode_share": {"8:420": 1.0, "8:422": 0.74, "10:420": 0.82, "10:422": 0.74},
        # SDR + HLG decodes: about 1100 decoded frames/s keeps NVDEC near 90% (40 streams at 25 fps
        # measured 81%), at most 40 streams.
        "nvdec_decodes": {25: 40, 30: 36, 50: 22, 60: 18},
        # Five browser workers of eight windows (compose.yaml) at every rate, keys included.
        "browser_windows": 40,
        # NV12 = 1 unit, P010 = 2 (twice the bytes, not measured). 30 and 34 with pinned uploads at
        # 25 and 30 fps; 17 at 60 (1020 frames/s), scaled by frame rate to 20 at 50.
        "raw_upload_units": {25: 30, 30: 34, 50: 20, 60: 17},
        # Combined SDR/HLG v210 inputs, unpacked on the GPU (the 60 fps limit was measured with four).
        "hlg_v210": 4,
        # NVENC share of one 1920x1080 encode per encoded frame/s (the cost follows the pixel count),
        # by codec and preset: the offered presets are the h264 keys. Extra aux outputs fill what the
        # program, clean feed and aux encodes leave of budget_pct (setup_runtime.extra_aux_limit).
        # Bitrate does not enter: CBR NVENC time is roughly independent of bitrate (to be verified).
        "nvenc": {
            "budget_pct": 80,
            "pct_per_fps": {
                # Measured 2026-10-02, 1080p30, tune ull, CBR, no B-frames: H.264 p3 and p5 on the live
                # show (5 encodes took 32.8% and 70.0%), the others from two real-time 1080p30 test
                # encodes beside it (per encode: H.264 p1 6.0%, p3 6.5%, p5 14.9%; HEVC Main10 p1
                # 4.5%, p3 9.0%, p5 13.1%), anchored to the show's 0.219 for H.264 p3.
                "h264": {"p1": 0.204, "p3": 0.219, "p5": 0.466},
                "hevc": {"p1": 0.153, "p3": 0.305, "p5": 0.442},   # Main10, the HLG program
            },
            "bitrate_kbps": _BITRATE_KBPS,
            "defaults": _ENCODE_DEFAULTS,
        },
    },
    # GCP g2-standard-16: one L4 (Ada: 2 NVENC, 4 NVDEC, 24 GB), 16 vCPU; 1920x1080 inputs.
    # Measured 2026-10-02 beside the full outputs (program at p5, clean feed, Program preview,
    # Multiviewer and three extra aux at p3, four keys), with synthetic inputs of 3-10 Mbit/s (16
    # peak) and grain. A limit keeps NVDEC and the GPU at 90% of the idle show and 10% of the CPU idle.
    # NVDEC fills first, then the browser windows, raw uploads last: an upload raises the NVDEC load
    # of the same decodes (48 at 60 fps: 91% beside none, 95% beside four v210, 98% beside eight).
    # 25 fps keeps the 30 fps numbers; 50 fps scales the 60 fps decodes and uploads by frame rate
    # (not measured).
    InstanceType.NVIDIA_L4: {
        "max_scenes": 256,
        # SDR canvas, keys included: 170 at 30 fps (83 NVDEC, 40 browser, 47 NV12), where the CPU is
        # the limit (46% idle), and 100 at 60 (41, 40, 19; CPU 47% idle) less the decode below.
        "sources": {25: 170, 30: 170, 50: 110, 60: 99},
        # The 10-bit canvases have their own limits (mode_limits), not a share of the SDR total.
        "mode_share": {"8:420": 1.0, "8:422": 1.0, "10:420": 1.0, "10:422": 1.0},
        # H.264: 83 decodes at 30 fps ran NVDEC at 88-89%; 41 at 60 fps ran it at 91% beside 15 and
        # beside 19 uploads, so 40.
        "nvdec_decodes": {25: 83, 30: 83, 50: 48, 60: 40},
        # Main10 surfaces use more VRAM: bound their count even when NVDEC has throughput left.
        "nvdec_hdr_decodes": {25: 53, 30: 53, 50: 32, 60: 27},
        "browser_windows": 40,
        "raw_upload_units": {25: 47, 30: 47, 50: 22, 60: 19},   # NV12 = 1, P010 = 2, MXL = 1
        # NDI: the demo's sender encodes each source (SpeedHQ) and the mixer decodes it, both on the
        # host's 12 vCPUs: about 0.7 of a core per 1080p30 source in all (decode 0.38, encode 0.28,
        # NV12 upload 0.05). A show has MXL or NDI sources: beside the full 188-source show with the
        # NDI scene on program, 3 NDI sources kept the host 60% busy (load 9, CPU pressure 19%), 4
        # took it to 85% (load 25, pressure 47%), both with no missed deadlines or repeat/drop pairs;
        # 16 MXL sources as well took 2 NDI to 92% and flipped. A 50/60 fps source costs about twice
        # as much (not measured). Offered where FFmpeg receives NDI.
        "ndi_sources": {25: 3, 30: 3, 50: 1, 60: 1},
        # Beside 44 decodes and the browsers at 60 fps (88 inputs): NVDEC 84%, GPU 75%. Eight ran
        # NVDEC at 86% and the GPU at 81%, 98% while cutting.
        "hlg_v210": 4,
        "mode_limits": {
            # Full 256-scene cuts at 25 fps need margin below 30 outputs; 30/50 fps
            # retain the conservative count of the neighboring validated rate.
            "8:420": {"nvenc_max_outputs": {25: 26, 30: 26, 50: 22, 60: 22}},
            # Half the decodes of an HLG canvas are HEVC Main10, which loads NVDEC less than H.264:
            # 48 at 60 fps beside the browsers (88 inputs) ran it at 89-91%, 44 at 78%, 52 at 98%
            # (gate failed). No raw upload fits beside them. The 25/30 fps counts scale the 60 fps
            # ones by frame rate (not measured).
            "10:420": {"nvdec_decodes": {25: 96, 30: 96, 50: 57, 60: 48},
                       "raw_upload_units": {25: 0, 30: 0, 50: 0, 60: 0},
                       # 88 sources and 13 extra AUX passed the 60 fps cut test with zero
                       # misses; 15 missed two deadlines. Presets match the 4:2:2 test below.
                       "nvenc_budget_pct": {60: 75},
                       "nvenc_max_outputs": {25: 20, 30: 20, 50: 18, 60: 18}},
            # NVDEC decodes 4:2:0 only, so a 4:2:2 canvas takes its native 4:2:2 inputs as v210
            # uploads (hlg_v210) and no 4:2:0 upload; four decodes make room for them.
            "10:422": {"nvdec_decodes": {25: 88, 30: 88, 50: 52, 60: 44},
                       "raw_upload_units": {25: 0, 30: 0, 50: 0, 60: 0},
                       # 88 sources, SDR p5 / HLG and AUX p3: 15 extra AUX missed deadlines
                       # on cuts; 12 held 60 fps, zero misses and 34-48 ms encoded cut latency.
                       # This modeled budget reserves the measured margin at 60 fps.
                       "nvenc_budget_pct": {60: 70},
                       "nvenc_max_outputs": {25: 20, 30: 20, 50: 17, 60: 17}},
        },
        # Not measured per preset: the T4's costs over 2.2 (two NVENC engines). The full outputs'
        # totals agree within 5 points: 22% on SDR at 30 fps, 30% at 60, 49% on HLG at 60.
        "nvenc": {
            "budget_pct": 80,
            # Largest validated output count; mode/rate limits may lower this ceiling to
            # reserve memory for input frames. Faster presets cannot bypass either limit.
            "max_outputs": 30,
            "pct_per_fps": {
                "h264": {"p1": 0.093, "p3": 0.100, "p5": 0.212},
                "hevc": {"p1": 0.070, "p3": 0.139, "p5": 0.201},
            },
            "bitrate_kbps": _BITRATE_KBPS,
            "defaults": _ENCODE_DEFAULTS,
        },
    },
}

# Until NV16 capacity is measured, use the P210 limits for the same chroma sampling.
l4_modes = INSTANCE_PROFILES[InstanceType.NVIDIA_L4]["mode_limits"]
l4_modes["8:422"] = deepcopy(l4_modes["10:422"])

# Opt-in measured HEVC fixtures and fixed CUarray pools; the linear
# profiles retain their decoder contracts and capacities.
INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY] = deepcopy(INSTANCE_PROFILES[InstanceType.NVIDIA_L4])
# Moving 1080p windows, including cropped DSKs, in workers of at most ten.
# Measured in short transition checks on the since-removed fixed nine-buffer browser build (with a copy
# on import) and CUDA queues 32/8; not yet re-measured with Chromium's ordinary capture.
INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY]["browser_windows_by_fps"] = {25: 40, 30: 40, 50: 40, 60: 30}
INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY]["sources"][25] = 192
INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY]["nvdec_decodes"][25] = 120
INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY]["raw_upload_units"][25] = 32
# 30 fps carries the same 192 sources with fewer decodes and more raw uploads: 105 NVDEC, 40
# browser and 47 NV12 ran 40 minutes at 1080p30 with 24 encodes and no missed deadline or AUX
# drop (2026-10-12), once browser frames were returned one per new frame (then return_queue, now hold_frames).
INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY]["sources"][30] = 192
INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY]["nvdec_decodes"][30] = 105
INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY]["generated_decode"] = {
    "codec": "hevc", "decode_storage": "cuarray", "extra_hw_frames": 12,
}
# These bounds and scheduling settings are part of the measured source capacities.
# Setup Apply must generate the same runtime as the qualified show.
# The 105-decode 1080p30 show above keeps 105 HEVC pools logged as 18 surfaces (53 MiB each)
# and used 18.3 GB of the L4's 23 GiB in all (2026-10-30). The log (avcodec_get_hw_frames_parameters)
# leaves out the three base work surfaces FFmpeg adds when it allocates: the clips' DPB of 4
# (sps_max_dec_pic_buffering_minus1 2, NVENC -dpb_size 2) + 5 working + 12 = 21 surfaces, 63 MiB
# at 1080p NV12, 6.5 GiB for the show (config.nvdec_pool_surfaces); H.264 and B-frame clips of the
# decode_mix setting claim more. 9 GiB for every decoder pool together, as the decoders count
# them, stops a show that would need more at decoder open instead of running the GPU out of memory.
INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY]["canvas"] = {
    "raw_upload": "resident", "input_poll_ms": 16, "aux_input_poll_ms": 16,
    "source_fan_out": "event_loop", "decoded_frames_ahead": 1, "raw_pool_frames": 10,
    "decoder_pool_budget_mib": 9216,
    # A removed source's decoder is parked, not destroyed, for the next source of that format:
    # destroying one stalls every thread on the driver. Parked decoders beyond the show's peak
    # cost memory it never used: at about 30 of them this show ran the L4 out of memory inside
    # the budget.
    "decoder_park_limit": 12,
}


# Reuse the reference show's input bounds and estimated encode costs. GeForce has a
# separate driver session limit across the system (NVIDIA Video Codec SDK 13.1).
geforce = deepcopy(INSTANCE_PROFILES[InstanceType.NVIDIA_L4_CUARRAY])
geforce["reference_profile"] = InstanceType.NVIDIA_L4_CUARRAY.value
geforce["nvenc"]["max_outputs"] = 12
for limits in geforce["mode_limits"].values():
    limits.pop("nvenc_max_outputs")
INSTANCE_PROFILES[InstanceType.GEFORCE] = geforce

# Alpha clips (ProRes 4444, QuickTime Animation...) are decoded by libavcodec on the host's CPUs,
# four threads a clip, beside the show: by rate, how many Setup offers, on every canvas (no mode_limits
# entry: the decode does not depend on the canvas format, the GPU's conversion is a small share). Conservative
# figures, not yet measured beside a full show on these instances; a desktop has the cores for twice as many.
for _type, _profile in INSTANCE_PROFILES.items():
    _profile["alpha_clips"] = ({25: 4, 30: 4, 50: 2, 60: 2} if _type is InstanceType.GEFORCE
                               else {25: 2, 30: 2, 50: 1, 60: 1})

# Reference points for a GPU without measurements: Turing and Ampere scale from the T4, Ada and
# newer from the L4 with CUarray decode, by their NVDEC and NVENC counts (gpu_spec, from NVIDIA's
# support matrix) and the VRAM free at start, and never above the reference. The T4's peak memory
# was not recorded: its 15 GiB stands in for it. Unmeasured: estimates until a card is measured.
_REFERENCES = {
    False: (InstanceType.TESLA_T4, {"nvdec": 2, "nvenc": 1, "peak_mib": 15360}),
    True: (InstanceType.NVIDIA_L4_CUARRAY, {"nvdec": 4, "nvenc": 2, "peak_mib": 19295}),   # the 192-input peak
}
HEADROOM_MIB = 1024


def geforce_profile(spec):
    """The GeForce profile for the GPU *spec* describes (gpu_spec.GpuSpec), or the unscaled one
    without a spec. The T4 and L4 profiles are never changed."""
    if spec is None:
        return INSTANCE_PROFILES[InstanceType.GEFORCE]
    reference, ref = _REFERENCES[spec.ada_or_newer]
    shares = {"decode": min(1.0, spec.nvdec / ref["nvdec"]), "encode": min(1.0, spec.nvenc / ref["nvenc"]),
              "memory": min(1.0, max(0, spec.free_mib - HEADROOM_MIB) / ref["peak_mib"])}

    def scale(table, share):
        return {key: max(1, int(value * share)) if value else 0 for key, value in table.items()}

    profile = deepcopy(INSTANCE_PROFILES[reference])
    for limits in (profile, *profile.get("mode_limits", {}).values()):
        for key, share in (("nvdec_decodes", "decode"), ("nvdec_hdr_decodes", "decode"),
                           ("nvenc_budget_pct", "encode"), ("sources", "memory"),
                           ("raw_upload_units", "memory"), ("browser_windows_by_fps", "memory")):
            if key in limits:
                limits[key] = scale(limits[key], shares[share])
        limits.pop("nvenc_max_outputs", None)   # the GeForce session limit below applies
    profile["browser_windows"] = max(1, int(profile["browser_windows"] * shares["memory"]))
    if "decoder_pool_budget_mib" in profile.get("canvas", {}):
        profile["canvas"]["decoder_pool_budget_mib"] = int(profile["canvas"]["decoder_pool_budget_mib"] * shares["memory"])
    profile["nvenc"]["budget_pct"] = round(profile["nvenc"]["budget_pct"] * shares["encode"])
    profile["nvenc"]["max_outputs"] = 12
    # The desktop's CPUs decode the alpha clips, whatever the GPU: its own figures, not the reference instance's.
    profile["alpha_clips"] = dict(INSTANCE_PROFILES[InstanceType.GEFORCE]["alpha_clips"])
    profile["reference_profile"] = reference.value
    profile["scaled_from"] = {"name": spec.name, "nvdec": spec.nvdec, "nvenc": spec.nvenc,
                              "free_mib": spec.free_mib, "known": spec.known, "reference": reference.value,
                              **{key: round(share, 3) for key, share in shares.items()}}
    return profile


def mxl_sources(compute_capability):
    """How many of the raw upload units may be MXL inputs on a GPU of this compute capability
    (nvidia-smi's compute_cap, such as "8.9"), cloud and desktop alike, in two classes for now.
    Ada Lovelace and newer (8.9 up: L4, L40S, RTX 40 and 50, Hopper, Blackwell) take the big setup,
    measured on the L4 beside the full 192-source show at 1080p30 with the demo's earlier writers, an
    FFmpeg per flow on the CPUs of the same host (2026-11-20); Turing and Ampere (T4, A10, RTX 20 and 30), or an unknown GPU, the small
    one, not measured. 50/60 fps halve it (not measured)."""
    try:
        big = float(compute_capability) >= 8.9
    except (TypeError, ValueError):
        big = False
    n = 16 if big else 8
    return {25: n, 30: n, 50: n // 2, 60: n // 2}
