"""A wipe clip is cached whole or startup fails: pyplumber.mixer.clipcache.preload."""
from pathlib import Path

import pytest

from pyplumber.mixer import clipcache
from wipe_loader_sim import WipeLoaderSim

CLIP = "/media/media_wipes/diagonal.mov"
SHORT = {"decoded": 120, "cached": 2}      # the load a stalled upload used to leave behind
LONG = {"decoded": 120, "cached": 129}     # the next clip, with the first one's late frames


def preload(sim, clip=CLIP, timeout_sec=5.0):
    return clipcache.preload(sim, "mixer", clip, timeout_sec=timeout_sec, poll_sec=0.001)


def test_a_whole_clip_is_loaded_once_and_its_loader_stopped():
    sim = WipeLoaderSim()
    assert preload(sim)["frames"] == 120
    assert sim.events[:3] == [f"load {CLIP}", "start", "stop"]
    assert sim.loads == [CLIP]


def test_a_clip_already_cached_is_returned_without_a_load():
    sim = WipeLoaderSim()
    sim.clips[CLIP] = 120
    assert preload(sim)["frames"] == 120
    assert sim.events == []


@pytest.mark.parametrize("bad", (SHORT, LONG))
def test_a_clip_with_the_wrong_frame_count_is_dropped_and_loaded_again(bad):
    sim = WipeLoaderSim()
    sim.script = [bad]
    assert preload(sim)["frames"] == 120
    assert sim.loads == [CLIP, CLIP]
    assert sim.events.index(f"forget {CLIP}") < len(sim.events) - sim.events[::-1].index(f"load {CLIP}") - 1


@pytest.mark.parametrize("bad, cached", ((SHORT, 2), (LONG, 129)))
def test_a_clip_wrong_twice_fails_startup_naming_the_clip_and_both_counts(bad, cached):
    sim = WipeLoaderSim()
    sim.script = [bad, bad]
    with pytest.raises(RuntimeError, match=rf"{CLIP}.* {cached} .* 120 "):
        preload(sim)
    assert sim.loads == [CLIP, CLIP] and CLIP not in sim.clips


def test_silence_is_not_the_end_and_the_timeout_is_a_failure():
    sim = WipeLoaderSim()
    sim.script = [{"decoded": 2, "cached": 2, "ends": False}]   # two frames, then nothing
    with pytest.raises(RuntimeError, match=f"timed out.*{CLIP}"):
        preload(sim, timeout_sec=0.05)
    assert sim.loads == [CLIP]


def test_a_clip_that_ends_uncached_is_loaded_again_like_a_short_one():
    nothing = {"decoded": 120, "cached": 0}   # over the budget, or no picture at all
    sim = WipeLoaderSim()
    sim.script = [nothing]
    assert preload(sim)["frames"] == 120

    sim = WipeLoaderSim()
    sim.script = [nothing, nothing]
    with pytest.raises(RuntimeError, match=f"{CLIP}.*without being cached"):
        preload(sim, timeout_sec=60.0)
    assert sim.loads == [CLIP, CLIP]


def test_the_next_load_waits_until_the_earlier_chain_and_its_frames_are_gone():
    sim = WipeLoaderSim()
    sim.script = [{**SHORT, "stop_polls": 4, "leftover": 3}]
    preload(sim)
    assert sim.dirty_loads == []
    second = len(sim.events) - sim.events[::-1].index(f"load {CLIP}") - 1
    before = sim.events[:second]
    assert before.index("stop") < before.index("clear mixer_wipe_dec_out")
    assert {e for e in before if e.startswith("clear ")} == {"clear mixer_" + e for e in clipcache.LOADER_EDGES}


def test_a_failing_node_aborts_the_wait():
    sim = WipeLoaderSim()
    sim.script = [{"decoded": 2, "cached": 2, "ends": False}]
    def check():
        raise RuntimeError("Mixer startup failed at mixer_wipe_dec")
    with pytest.raises(RuntimeError, match="mixer_wipe_dec"):
        clipcache.preload(sim, "mixer", CLIP, timeout_sec=60.0, poll_sec=0.001, check=check)


REJECTED = {"decoded": 120, "cached": 0, "failed": {"frame": 37, "error": "nvJPEG rejected the cached bitstream, status 3"}}


@pytest.mark.parametrize("strict", (False, True))
def test_a_failed_clip_is_never_loaded_again_and_names_its_frame(strict):
    sim = WipeLoaderSim()
    sim.script = [REJECTED]
    with pytest.raises(clipcache.ClipFailed, match=rf"{CLIP}: frame 37: nvJPEG rejected") as failed:
        clipcache.preload(sim, "mixer", CLIP, timeout_sec=5.0, poll_sec=0.001, strict=strict)
    assert (failed.value.clip, failed.value.frame) == (CLIP, 37)
    assert sim.loads == [CLIP]                         # no second load to hide the cause
    assert f"forget {CLIP}" not in sim.events          # the failure stays for status and the take's refusal
    assert sim.events[-1] != "start" and "stop" in sim.events


def test_strict_require_reports_failed_and_missing_clips_without_raising():
    sim = WipeLoaderSim()
    other = "/media/media_wipes/other.mov"
    sim.clips[CLIP] = 120
    sim.failed[other] = {"frame": 3, "error": "not enough free VRAM for the cache"}
    missing = "/media/media_wipes/missing.mov"
    assert clipcache.require_cached(sim, "mixer", [CLIP, other, missing], strict=True) == {
        other: "frame 3: not enough free VRAM for the cache", missing: "not cached"}
    with pytest.raises(RuntimeError, match="does not hold every clip"):
        clipcache.require_cached(sim, "mixer", [CLIP, other])   # not strict: as before


def test_a_missing_clip_without_a_fixed_budget_is_named_not_divided_by_null():
    # budget_mb 0 (fallback none): status reports budget "library" and budget_bytes null.
    sim = WipeLoaderSim()
    sim.budget_frames, sim.headroom_mb = None, 1024
    sim.clips[CLIP] = 120
    status = sim.status()
    assert (status["budget"], status["budget_bytes"], status["headroom_bytes"]) == ("library", None, 1 << 30)
    with pytest.raises(RuntimeError, match=r"other\.mov evicted to make room; 120 MiB cached, no fixed budget$"):
        clipcache.require_cached(sim, "mixer", [CLIP, "/media/media_wipes/other.mov"])


def test_strict_never_keeps_a_clip_with_raw_frames():
    sim = WipeLoaderSim()
    sim.script = [{"decoded": 120, "cached": 120, "raw": 1}]
    with pytest.raises(clipcache.ClipFailed, match="1 raw frame"):
        clipcache.preload(sim, "mixer", CLIP, timeout_sec=5.0, poll_sec=0.001, strict=True)
    assert CLIP not in sim.clips and sim.loads == [CLIP]

    sim = WipeLoaderSim()
    sim.clips[CLIP], sim.raw[CLIP] = 120, 120
    assert clipcache.require_cached(sim, "mixer", [CLIP], strict=True) == {CLIP: "held as raw with 120 raw frame(s)"}
    assert CLIP not in sim.clips   # forgotten: no take can air it


def test_strict_require_passes_whole_compressed_clips():
    sim = WipeLoaderSim()
    assert preload(sim)["frames"] == 120
    assert clipcache.require_cached(sim, "mixer", [CLIP], strict=True) == {}


def test_compiled_gpu_kernels_are_kept_on_the_media_volume():
    # deploy/l4/compose.yaml is layered over this file, so one entry covers both.
    compose = (Path(__file__).resolve().parents[2] / "docker-compose/mixer/compose.yaml").read_text()
    assert "CUDA_CACHE_PATH: /media/" in compose and ":/media:rw" in compose
