"""MixerControl (pyplumber/mixer/control.py) has one method per mixer.* control command, and its
methods format each command as the command's handler reads it."""
import asyncio
import inspect
import json
import pathlib
import re
from types import SimpleNamespace

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer.items import register_item_commands
from pyplumber.mixer.control import MixerControl, parse_scene_list

ROOT = pathlib.Path(__file__).resolve().parents[2]


def engine_commands() -> set:
    return set(re.findall(r'commands_\["(mixer\.[\w.]+)"\]', (ROOT / "src/avplumber.cpp").read_text()))


def show_commands() -> set:
    found = set()
    for path in (ROOT / "pyplumber").rglob("*.py"):
        found |= set(re.findall(r'registerControlCommand\(\s*"(mixer\.[\w.]+)"', path.read_text()))
    return found


def methods() -> set:
    return {name for name, member in vars(MixerControl).items() if inspect.isfunction(member) and not name.startswith("_")}


def method_of(command: str) -> str:
    return command.removeprefix("mixer.").replace(".", "_")


def test_every_mixer_command_has_one_method_and_every_method_a_command():
    engine, show = engine_commands(), show_commands()
    assert len(engine) >= 18 and len(show) >= 25 and "mixer.input" in show   # the parsers still find them
    assert not engine & show, "a command registered twice"
    commands = {method_of(c): c for c in engine | show}
    assert len(commands) == len(engine | show), "two commands map to one method name"
    assert sorted(set(commands) - methods()) == [], "commands without a MixerControl method"
    assert sorted(methods() - set(commands)) == [], "MixerControl methods without a command"


class Recorder:
    """A transport that keeps each line and answers what it was given."""
    def __init__(self, reply=None):
        self.lines, self.reply = [], reply

    def __call__(self, line):
        self.lines.append(line)
        return self.reply


def sent(call, reply=None):
    transport = Recorder(reply)
    result = call(MixerControl(transport, "m"))
    (line,) = transport.lines
    return line, result


@pytest.mark.parametrize("call,command,payload", [
    (lambda c: c.cut("s"), "mixer.cut", {"mixer": "m", "scene": "s"}),
    (lambda c: c.cut("s", zoom={"duration_sec": 1}), "mixer.cut", {"mixer": "m", "scene": "s", "zoom": {"duration_sec": 1}}),
    (lambda c: c.fade("s", duration_sec=2, color=None), "mixer.fade", {"mixer": "m", "scene": "s", "duration_sec": 2, "color": None}),
    (lambda c: c.lever(0.5, move=True), "mixer.lever", {"mixer": "m", "position": 0.5, "move": True}),
    (lambda c: c.wipe("s", "/w.mov"), "mixer.wipe", {"mixer": "m", "scene": "s", "wipe_file": "/w.mov"}),
    (lambda c: c.wipe("s", "/w.mov", duration_sec=1.2, hold={"at": 0.5, "sec": 0.36}), "mixer.wipe",
     {"mixer": "m", "scene": "s", "wipe_file": "/w.mov", "duration_sec": 1.2, "hold": {"at": 0.5, "sec": 0.36}}),
    (lambda c: c.wipe_warmup("/w.mov"), "mixer.wipe.warmup", {"mixer": "m", "wipe_file": "/w.mov"}),
    (lambda c: c.interrupt(), "mixer.interrupt", {"mixer": "m"}),
    (lambda c: c.prewarm(["a", "b"]), "mixer.prewarm", {"mixer": "m", "scenes": ["a", "b"]}),
    # The show's commands name no mixer: dsk's edit form refuses a field it does not know.
    (lambda c: c.dsk("k", rate=None), "mixer.dsk", {"key": "k", "rate": None}),
    (lambda c: c.dsk("k", source="s", crop=None), "mixer.dsk", {"key": "k", "source": "s", "crop": None}),
    (lambda c: c.input("cam", "swap", url="/m/c.mp4"), "mixer.input", {"source": "cam", "op": "swap", "url": "/m/c.mp4"}),
    (lambda c: c.audio_processor("program", "duck", enabled=False), "mixer.audio_processor",
     {"output": "program", "id": "duck", "enabled": False}),
])
def test_json_commands_carry_only_the_fields_given(call, command, payload):
    line, _ = sent(call)
    name, _, argument = line.partition(" ")
    assert (name, json.loads(argument)) == (command, payload)


def test_positional_commands_are_laid_out_as_the_engine_reads_them():
    # src/avplumber.cpp: `ss >> mixer >> name` then the rest of the line as JSON, or words.
    assert sent(lambda c: c.status())[0] == "mixer.status m"
    assert sent(lambda c: c.scenes(), '["a"]') == ("mixer.scenes m", ["a"])
    assert sent(lambda c: c.source("cam", "otm_cam", 2))[0] == "mixer.source m cam otm_cam 2"
    line, _ = sent(lambda c: c.scene("s", {"sources": {"cam": {"dst_x": 0}}}))
    assert line.split(" ", 3)[:3] == ["mixer.scene", "m", "s"] and json.loads(line.split(" ", 3)[3]) == {"sources": {"cam": {"dst_x": 0}}}
    assert sent(lambda c: c.settings())[0] == "mixer.settings"


def test_replies_are_parsed_and_an_async_transport_gives_awaitables():
    assert sent(lambda c: c.status(), '{"pgm_scene": "a"}\n')[1] == {"pgm_scene": "a"}
    assert sent(lambda c: c.cut("a"))[1] is None   # 200 without content

    async def send(line):
        return '["b", "a"]'
    reply = MixerControl(send).scenes()
    assert inspect.isawaitable(reply) and asyncio.run(reply) == parse_scene_list('["b", "a"]')


def test_a_show_command_reaches_its_handler_as_sent():
    """The transport hands each line's argument to the registered handler, as the control server does."""
    class Engine:
        def __init__(self):
            self.handlers, self.sent = {}, []

        def registerControlCommand(self, name, handler, *_):
            self.handlers[name] = handler

        def executeCommandsFromString(self, text):
            self.sent.append(text)

        def node(self, _name):
            return SimpleNamespace(getObject=lambda _key: [])

    engine = Engine()
    cfg = mixer_config.parse({
        "canvas": {"width": 1920, "height": 1080, "fps": 50},
        "sources": [{"id": "lt", "kind": "video", "path": "/media/lt.mov", "alpha": True, "color": "sdr", "width": 200, "height": 100}],
        "scenes": [{"id": "x", "items": [{"id": "lt", "source": "lt", "blend": True, "dst": {"x": 0, "y": 0, "w": 200, "h": 100}}]}]})
    register_item_commands(engine, SimpleNamespace(compositors=["mixer_comp_a"]), cfg)

    def transport(line):
        name, _, argument = line.partition(" ")
        return engine.handlers[name](argument)

    control = MixerControl(transport)
    row = control.item("x", "lt", opacity=0.5)
    assert (row["key"], row["opacity"]) == ("x/lt", 0.5)
    assert json.loads(engine.sent[-1].split(" ", 3)[3]) == {"key": "x/lt", "opacity": 0.5}
    assert control.scene_keys_status()["scenes"]["x"][0]["id"] == "lt"


def test_a_blocking_connection_answers_a_caller_without_an_event_loop():
    """MixerApplication.control()'s transport: one connection per command to the control server."""
    import socket
    import threading

    from pyplumber.mixer.control import BlockingConnection

    server = socket.create_server(("127.0.0.1", 0))
    lines = []

    def serve():
        for _ in range(2):
            client, _ = server.accept()
            with client, client.makefile("rwb") as stream:
                stream.write(b"100 ready\n")
                stream.flush()
                lines.append(stream.readline().decode().rstrip("\n"))
                stream.write(b'201 ok\n["a"]\n\n' if lines[-1].startswith("mixer.scenes") else b"200 ok\n")
                stream.flush()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    control = MixerControl(BlockingConnection("127.0.0.1", server.getsockname()[1]).command)
    assert control.scenes() == ["a"] and control.interrupt() is None
    thread.join(5)
    server.close()
    assert lines == ["mixer.scenes mixer", 'mixer.interrupt {"mixer":"mixer"}']
