"""Short NVIDIA check of rendered key tally and frame-synchronized key operations.

Uses the isolated 640x360 recovery graph, never the running demo's control port.
Pass two frame_codes.py clips. Status is sampled while draining actual output frames.
Next Transition keys follow the background take's clock: they mix, hold, follow the lever, cut,
and return when the take is cancelled. The fade to black covers the keyed picture. A key switched
to another source on air (key_sources) shows one source or the other on every output frame, read
from the frame codes, and never neither; a switch that carries the key's row moves the key on the
frame its source changes, so no frame shows a source in the other's place.
"""
import argparse
import json
import time

import numpy as np

from check_transition_recovery import recovery_graph
from frame_codes import read_code


def check(avp, mixer, output, errors):
    node = avp.node('test_keyer')

    def send(key, value):
        avp.executeCommandsFromString(f'node.object.set test_keyer {key} ' + json.dumps(value))

    def wait(predicate, timeout=3):
        deadline, rows = time.monotonic() + timeout, None
        while time.monotonic() < deadline:
            output.get(100)
            rows = node.getObject('keys')[:2]   # the two keys; the fade to black is the third input
            assert not errors, errors
            if predicate(rows):
                return rows
        raise AssertionError(('key state did not arrive', rows))

    def ftb_row():
        return node.getObject('keys')[2]

    wait(lambda rows: all(r['phase'] == 'on' for r in rows))
    send('key_changes', {'inputs': 6, 'active_inputs': 1, 'duration_ms': 1000})
    rows = wait(lambda rows: all(r['phase'] == 'fading-out' and .3 < r['opacity'] < .7 for r in rows))
    assert all(not r['on'] and r['on_air'] and 0 < r['opacity'] < 1 for r in rows), rows
    assert rows[0]['opacity'] == rows[1]['opacity'] and rows[0]['pts_ns'] == rows[1]['pts_ns'], rows
    # Reverse one key while the other continues out; the latter must not restart.
    before = rows[1]['opacity']
    send('key_changes', {'inputs': 2, 'active_inputs': 3, 'duration_ms': 1000})
    rows = wait(lambda rows: rows[0]['phase'] == 'fading-in' and rows[1]['phase'] == 'fading-out')
    assert rows[1]['opacity'] < before, rows
    # Explicit cut to an already requested target completes that key's envelope.
    send('key_changes', {'inputs': 2, 'active_inputs': 3, 'duration_ms': 0})
    rows = wait(lambda rows: rows[0]['phase'] == 'on')
    assert rows[0]['opacity'] == 1, rows
    wait(lambda rows: rows[1]['phase'] == 'off')
    # Preparation does not alter air. Only a successfully started background take fires it.
    send('prepare_inputs', {'inputs': 6})
    rows = wait(lambda rows: all(r['next_take'] for r in rows))
    assert rows[0]['on'] and not rows[1]['on'], rows
    mixer.preview('full1')
    rows = wait(lambda rows: all(r['next_take'] for r in rows))
    assert rows[0]['phase'] == 'on' and rows[1]['phase'] == 'off', rows
    mixer.fade('full1', duration_sec=1)
    rows = wait(lambda rows: rows[0]['phase'] == 'fading-out' and rows[1]['phase'] == 'fading-in')
    assert abs(rows[0]['opacity'] + rows[1]['opacity'] - 1) < 1e-6, rows
    mixer.cut('full1')
    rows = wait(lambda rows: rows[0]['phase'] == 'off' and rows[1]['phase'] == 'on')
    assert not rows[0]['on_air'] and rows[1]['on_air'], rows
    # The persistent selection toggles again on the next cut, once, with no fade.
    mixer.cut('full0')
    wait(lambda rows: rows[0]['phase'] == 'on' and rows[1]['phase'] == 'off')
    # A held mix holds its keys too; running it on finishes them with the background.
    mixer.preview('full1')
    mixer.fade('full1', duration_sec=1)
    wait(lambda rows: rows[0]['phase'] == 'fading-out' and .3 < rows[0]['opacity'] < .6)
    mixer.fade('full1', duration_sec=1)   # AUTO again: held
    held = wait(lambda rows: rows[0]['phase'] == 'fading-out')
    time.sleep(0.5)
    later = wait(lambda rows: True)
    assert abs(later[0]['opacity'] - held[0]['opacity']) < 0.05, ('keys moved while the mix was held', held, later)
    mixer.fade('full1', duration_sec=1)   # and on
    wait(lambda rows: rows[0]['phase'] == 'off' and rows[1]['phase'] == 'on')
    # The lever moves the keys with the background; back at its start they return.
    mixer.preview('full0')

    def lever(position):
        avp.executeCommandsFromString(f'mixer.lever {{"mixer":"recovery","position":{position},"duration_sec":1}}')

    lever(0.0)
    lever(0.5)
    rows = wait(lambda rows: rows[0]['phase'] == 'fading-in' and .4 < rows[0]['opacity'] < .6)
    assert abs(rows[0]['opacity'] + rows[1]['opacity'] - 1) < 1e-6, rows
    lever(0.0)
    wait(lambda rows: rows[0]['phase'] == 'off' and rows[1]['phase'] == 'on')
    send('prepare_inputs', {'inputs': 0})
    # Fade to black over the keyed program, and back; the keys keep their state.
    send('key_changes', {'inputs': 8, 'active_inputs': 15, 'duration_ms': 500})
    deadline = time.monotonic() + 3
    while not (ftb_row()['phase'] == 'on' and ftb_row()['opacity'] == 1):
        output.get(100)
        assert time.monotonic() < deadline, ftb_row()
    frame = output.get(100)
    luma = np.frombuffer(frame.data[0], dtype=np.uint8).reshape(360, frame.linesize[0])[:, :640]
    assert luma.max() <= 20, ('not black under the fade to black', int(luma.max()))   # limited range black: 16
    send('key_changes', {'inputs': 8, 'active_inputs': 7, 'duration_ms': 0})
    rows = wait(lambda rows: True)
    assert ftb_row()['phase'] == 'off' and rows[1]['on'], (ftb_row(), rows)
    print('PASS: rendered tally, atomic group, reversal, forced completion, preparation, fade, cut, '
          'held mix, lever, cancel and fade to black')


def check_swap(avp, output, errors):
    """Key 1 shows its source in the top-left quarter over a program of the other camera; switched
    to that camera on air, every frame shows key 1 with one camera's code until it shows the other's."""
    node = avp.node('test_keyer')

    def send(key, value):
        avp.executeCommandsFromString(f'node.object.set test_keyer {key} ' + json.dumps(value))

    def quarters():
        """The codes in the top-left and bottom-right quarters: a quarter of the program reads none."""
        frame = output.get(100)
        luma = np.frombuffer(frame.data[0], dtype=np.uint8).reshape(360, frame.linesize[0])[:, :640]
        return read_code(luma[:180, :320]), read_code(luma[180:, 320:])

    def key_code():
        return quarters()[0]

    program = read_code(np.frombuffer(output.get(100).data[0], dtype=np.uint8).reshape(360, -1)[:, :640])
    assert program, 'the program shows no frame code'
    key_source, other = (1, 2) if program[0] == 1 else (2, 1)   # inputs: camera0 is 1, camera1 is 2
    send('layers', [{'dst_w': 640, 'dst_h': 360},
                    {'input': 1, 'dst_w': 320, 'dst_h': 180, 'blend': True, 'z': 1},
                    {'input': 2, 'dst_x': 400, 'dst_y': 200, 'dst_w': 64, 'dst_h': 64, 'blend': True, 'z': 2},
                    {'input': 3, 'dst_w': 640, 'dst_h': 360, 'blend': True, 'z': 3}])
    send('key_sources', {'slot': 1, 'input': key_source, 'swap': 'cut'})
    send('active_inputs', 3)
    deadline = time.monotonic() + 3
    while (key_code() or (None,))[0] != key_source - 1:
        assert time.monotonic() < deadline and not errors, ('key 1 does not show its source', errors)
    send('key_sources', {'slot': 1, 'input': other, 'swap': 'ready', 'timeout_ms': 1000})
    seen = []
    deadline = time.monotonic() + 3
    while not seen or seen[-1] != other - 1:
        code = key_code()
        assert code, ('an output frame lacks key 1', seen)
        seen.append(code[0])
        assert time.monotonic() < deadline and not errors, ('the swap did not happen', seen, errors)
    switched = seen.index(other - 1)
    assert set(seen[:switched]) <= {key_source - 1} and set(seen[switched:]) == {other - 1}, seen
    for _ in range(30):
        code = key_code()
        assert code and code[0] == other - 1, ('key 1 left its new source', code)
    row = node.getObject('keys')[0]
    assert row['source_input'] == other and row['pending_input'] is None and row['error'] is None, row
    print(f'PASS: an on-air key switched source with no frame lacking it ({switched} frames before the switch)')

    # Back to the first source, carrying a row that puts the key in the bottom-right quarter.
    send('key_sources', {'slot': 1, 'input': key_source, 'swap': 'ready', 'timeout_ms': 1000,
                         'layer': {'input': key_source, 'dst_x': 320, 'dst_y': 180, 'dst_w': 320, 'dst_h': 180,
                                   'blend': True, 'z': 1}})
    placed = []
    deadline = time.monotonic() + 3
    while not placed or placed[-1] != 'moved':
        old, new = quarters()
        where = ('kept' if old and old[0] == other - 1 and not new else
                 'moved' if new and new[0] == key_source - 1 and not old else None)
        assert where, ('a frame shows a source in the other one\'s place, or no key', old, new, placed)
        placed.append(where)
        assert time.monotonic() < deadline and not errors, ('the move did not happen', placed, errors)
    for _ in range(30):
        old, new = quarters()
        assert not old and new and new[0] == key_source - 1, ('key 1 left its new place', old, new)
    print(f'PASS: the key moved with its new source on the same frame ({placed.count("kept")} frames before)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs=2)
    args = parser.parse_args()
    with recovery_graph(args.inputs, keyer=True) as graph:
        check(*graph)
        avp, _, output, errors = graph
        check_swap(avp, output, errors)
