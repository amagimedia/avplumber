"""mixer.wipe "hold" through the native module's control commands on mixers with no nodes: the
parser hands it to the orchestrator, which refuses a bad one and a hold it cannot play (decoding per
take) before the take begins; a good one on an uncached clip gets the cache's refusal, as without it."""
import importlib.util
import json
from pathlib import Path

import pytest


def test_wipe_hold_is_parsed_validated_and_refused_before_the_take(run_script):
    if importlib.util.find_spec("_avplumber") is None:
        pytest.skip("requires the native extension")
    result = run_script(Path(__file__).resolve(), timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout + result.stderr
    for message in ("mixer: wipe hold.at must be between 0 and 1",
                    "mixer: wipe hold.sec must be >= 0",
                    'mixer.wipe: hold must be {"at": <float>, "sec": <float>}',
                    "mixer: wipe hold needs the clip cache",
                    "mixer: wipe clip unavailable: /clips/held.mov: not cached"):
        assert message in out, out
    status = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(status) == 2, result.stdout
    for s in status:
        assert s["transition"] == "idle" and s["pgm_scene"] == "a" and s["pvw_scene"] == "b"
        assert "wipe_hold" not in s


def run():
    from pyplumber import AVPlumber
    avp = AVPlumber()
    try:
        names = {"wipe_otm": "wipe_otm", "wipe_selector": "wipe_selector", "wipe_group": "wipe",
                 "wipe_input_node": "wipe_clip"}
        scenes = 'mixer.scene {m} a {{"sources":{{}}}}\nmixer.scene {m} b {{"sources":{{}}}}\n'
        wipe = 'mixer.wipe {{"mixer":"{m}","scene":"b","wipe_file":"/clips/held.mov","duration_sec":1.0,"hold":{hold}}}\n'
        commands = (
            "mixer.init m " + json.dumps({"initial_pgm_scene": "a", "initial_pvw_scene": "b", **names,
                                          "wipe_cache_store": "wipe_hold_clips"}) + "\n"
            + scenes.format(m="m")
            + "mixer.init d " + json.dumps({"initial_pgm_scene": "a", "initial_pvw_scene": "b", **names}) + "\n"
            + scenes.format(m="d"))
        avp.executeCommandsFromString(commands)
        for m, hold in (("m", '{"at":1.5,"sec":0.2}'), ("m", '{"at":0.5,"sec":-1}'), ("m", '{"at":0.5}'),
                        ("d", '{"at":0.5,"sec":0.2}'), ("m", '{"at":0.5,"sec":0.2}')):
            avp.executeCommandsFromString(wipe.format(m=m, hold=hold))
        avp.executeCommandsFromString("mixer.status m\nmixer.status d\n")
    finally:
        avp.shutdown()


if __name__ == "__main__":
    run()
