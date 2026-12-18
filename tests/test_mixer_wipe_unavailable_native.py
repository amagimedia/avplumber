"""A wipe of a clip the clip cache does not hold, through the native module's control commands
on a mixer with no nodes: refused before the take begins, with the cache's reason, and Program,
Preview and the transition stay as they were (a director then cuts instead)."""
import importlib.util
import json
from pathlib import Path

import pytest


def test_wipe_of_an_unavailable_clip_is_refused_before_the_take(run_script):
    if importlib.util.find_spec("_avplumber") is None:
        pytest.skip("requires the native extension")
    result = run_script(Path(__file__).resolve(), timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    status = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(status) == 1, result.stdout
    assert "mixer: wipe clip unavailable: /clips/not-cached.mov: not cached" in result.stdout + result.stderr
    assert status[0]["pgm_scene"] == "a" and status[0]["pvw_scene"] == "b"
    assert status[0]["transition"] == "idle"
    assert status[0]["wipe_cache"]["failed_clips"] == []


def run():
    from pyplumber import AVPlumber
    avp = AVPlumber()
    try:
        wipe = {"wipe_otm": "wipe_otm", "wipe_selector": "wipe_selector", "wipe_group": "wipe",
                "wipe_input_node": "wipe_clip", "wipe_cache_store": "wipe_refusal_clips"}
        avp.executeCommandsFromString(
            "mixer.init m " + json.dumps({"initial_pgm_scene": "a", "initial_pvw_scene": "b", **wipe}) + "\n"
            'mixer.scene m a {"sources":{}}\n'
            'mixer.scene m b {"sources":{}}\n'
            'mixer.wipe {"mixer":"m","scene":"b","wipe_file":"/clips/not-cached.mov","duration_sec":1.0}\n'
            "mixer.status m\n")
    finally:
        avp.shutdown()


if __name__ == "__main__":
    run()
