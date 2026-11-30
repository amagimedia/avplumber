"""Automatic GUI selection needs a seat and a real display socket."""
import os
from pathlib import Path
import socket
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "demos/mixer/desktop/session.sh"


def test_local_login_and_display(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loginctl = tmp_path / "loginctl"
    loginctl.write_text('#!/bin/sh\nprintf "%s\\n" "User=$(id -u)" "Active=yes" "Remote=$REMOTE" "Seat=seat0" "Type=wayland"\n')
    loginctl.chmod(0o755)
    env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "XDG_SESSION_ID": "2",
           "XDG_RUNTIME_DIR": str(tmp_path), "WAYLAND_DISPLAY": "desktop", "REMOTE": "no"}

    def selected(**changes):
        return subprocess.run(["bash", "-c", 'source "$1"; local_graphical_login && desktop_display',
                               "bash", str(SCRIPT)], env={**env, **changes}).returncode == 0

    assert not selected()
    with socket.socket(socket.AF_UNIX) as display:
        display.bind("desktop")
        assert selected()
        assert not selected(REMOTE="yes")
        assert not selected(SSH_CONNECTION="forwarded")
        assert not selected(WAYLAND_DISPLAY="missing")


DESKTOP = SCRIPT.parents[1] / "desktop.sh"


def fake_docker(tmp_path, mixer, compose='printf "%s\\n" "$MIXER_MEDIA_DIR" "$MIXER_MONITOR_DIR"'):
    """A `docker` whose Compose project's mixer container is *mixer* ("true /media/dir", "false ..."
    or None) and whose `compose` runs *compose*: by default it prints the media and monitor directories."""
    docker = tmp_path / "docker"
    state, _, media = (mixer or "").partition(" ")
    docker.write_text(f"""#!/bin/sh
case "$1" in
    ps) [ -n "{state}" ] && echo 0123abcd ;;
    inspect) echo "{state} {media}" ;;
    compose) {compose} ;;
esac
""")
    docker.chmod(0o755)
    return {"PATH": f"{tmp_path}:{os.environ['PATH']}", "HOME": str(tmp_path), "COMPOSE_PROJECT_NAME": "desk"}


def test_the_show_keeps_its_media_directory(tmp_path):
    """A rerun without MIXER_MEDIA_DIR stays on the show's directory (running or stopped), an explicit
    one moves it, and the repository's media/desktop is the default only without a show."""
    def dirs(mixer, **env):
        out = subprocess.run([str(DESKTOP), "ps"], env={**fake_docker(tmp_path, mixer), **env},
                             capture_output=True, text=True, check=True).stdout.splitlines()
        return out[0], out[1]

    assert dirs("true /srv/show media") == ("/srv/show media", "/srv/show media/.desktop-monitors")
    assert dirs("false /srv/show") == ("/srv/show", "/srv/show/.desktop-monitors")
    assert dirs("true /srv/show", MIXER_MEDIA_DIR="/srv/other") == ("/srv/other", "/srv/other/.desktop-monitors")
    assert dirs(None)[0] == str(DESKTOP.parents[2] / "media/desktop")


@pytest.mark.parametrize("cap, arch", [("12.0", "120"), ("8.6", "86"), ("[N/A]", "unset"), ("", "unset"), (None, "unset")])
def test_the_cuda_arch_is_this_gpus_or_the_portable_set(tmp_path, cap, arch):
    """nvidia-smi's compute capability, as digits; anything else, or a failing nvidia-smi (None),
    builds the portable set, without an error."""
    env = fake_docker(tmp_path, None, compose='echo "${MIXER_CUDA_NATIVE_ARCH-unset}"')
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\nexit 9\n" if cap is None else f"#!/bin/sh\necho '{cap}'\n")
    smi.chmod(0o755)
    out = subprocess.run([str(DESKTOP), "ps"], env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == [arch]
