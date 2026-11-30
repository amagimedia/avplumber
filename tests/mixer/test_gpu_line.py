"""stack.sh sizes a redeploy by the GPU without the stack it replaces (deploy/l4/gpu_line.sh)."""
import os
from pathlib import Path
import subprocess

import pytest

L4 = Path(__file__).resolve().parents[2] / "docker-compose/mixer/deploy/l4"
OURS, OTHER = "a" * 64, "b" * 64

PIDS = """
==============NVSMI LOG==============

Attached GPUs                                          : 1
GPU 00000000:2B:00.0
    Processes
        GPU instance ID                   : N/A
        Compute instance ID               : N/A
        Process ID                        : 101
            Type                          : C+G
            Name                          : /usr/sbin/python3
            Used GPU Memory               : 7431 MiB
        GPU instance ID                   : N/A
        Compute instance ID               : N/A
        Process ID                        : 102
            Type                          : G
            Name                          : /opt/dma-browser/electron --type=gpu-process: 1
            Used GPU Memory               : 493 MiB
        Process ID                        : 103
            Type                          : G
            Name                          : /usr/bin/plasmashell
            Used GPU Memory               : 134 MiB
        Process ID                        : 104
            Type                          : C
            Name                          : /usr/bin/python3
            Used GPU Memory               : 2000 MiB
        Process ID                        : 105
            Type                          : C
            Name                          : /usr/bin/python3
            Used GPU Memory               : N/A
        Process ID                        : 106
            Type                          : C
            Name                          : gone
            Used GPU Memory               : 50 MiB
"""

# 101 and 102 run in this stack's containers, 104 in another project's, 103 on the desktop.
CGROUPS = f"""
pid_cgroup() {{
    case $1 in
        101|105) echo "0::/system.slice/docker-{OURS}.scope" ;;
        102) echo "0::/docker/{OURS}" ;;
        103) echo "0::/user.slice/user-1000.slice/session-2.scope" ;;
        104) echo "0::/system.slice/docker-{OTHER}.scope" ;;
        *) return 1 ;;
    esac
}}
"""


def fake(tmp_path, name, script):
    path = tmp_path / name
    path.write_text("#!/bin/sh\n" + script)
    path.chmod(0o755)


@pytest.fixture
def nvidia_smi(tmp_path):
    (tmp_path / "pids.txt").write_text(PIDS)
    fake(tmp_path, "nvidia-smi", f"""case "$*" in
    *--query-gpu=*) [ -n "$GPU_LINE" ] && echo "$GPU_LINE" ;;
    *"-q -d PIDS"*) cat {tmp_path}/pids.txt ;;
    *) exit 6 ;;
esac
""")
    return {"PATH": f"{tmp_path}:{os.environ['PATH']}", "GPU_LINE": "NVIDIA GeForce RTX 5080, 12.0, 16303, 3844"}


def gpu_line(env, *ids):
    return subprocess.run(["bash", "-c", f'source "$1"\n{CGROUPS}\nshift; gpu_line "$@"', "bash",
                           str(L4 / "gpu_line.sh"), *ids], env=env, capture_output=True, text=True, check=True).stdout


@pytest.mark.parametrize("gpu, ids, line", [
    # 7431 + 493 free again: the mixer and its browser's GPU process, which nvidia-smi lists as graphics only.
    (None, [OURS], "NVIDIA GeForce RTX 5080, 12.0, 16303, 11768\n"),
    (None, [], "NVIDIA GeForce RTX 5080, 12.0, 16303, 3844\n"),   # no running stack
    ("NVIDIA L4, 8.9, [N/A], [N/A]", [OURS], "NVIDIA L4, 8.9, [N/A], [N/A]\n"), ("", [OURS], "")])
def test_the_stacks_own_processes_count_as_free(nvidia_smi, gpu, ids, line):
    assert gpu_line(nvidia_smi if gpu is None else {**nvidia_smi, "GPU_LINE": gpu}, *ids) == line


def test_stack_sh_discounts_its_compose_projects_containers(tmp_path, nvidia_smi):
    # stack.sh reads the real /proc: this test's own process stands in for a container process,
    # its cgroup's last component for the container ID that `docker compose ps -q` prints.
    scope = Path(f"/proc/{os.getpid()}/cgroup").read_text().strip().rsplit("/", 1)[-1]
    if len(scope) < 8:
        pytest.skip("this process has no cgroup of its own")
    (tmp_path / "pids.txt").write_text(f"""
        Process ID                        : {os.getpid()}
            Used GPU Memory               : 7000 MiB
        Process ID                        : 1
            Used GPU Memory               : 900 MiB
""")
    fake(tmp_path, "docker", f"""case "$*" in
    *" ps -q") echo {scope} ;;
    *) echo "$MIXER_GPU" ;;
esac
""")
    env = {**nvidia_smi, "HOME": str(tmp_path), "MIXER_STACK_ENV_FILE": "/dev/null"}
    out = subprocess.run([str(L4 / "stack.sh"), "config"], env=env, capture_output=True, text=True, check=True).stdout
    assert out == "NVIDIA GeForce RTX 5080, 12.0, 16303, 10844\n"
    out = subprocess.run([str(L4 / "stack.sh"), "config"], env={**env, "MIXER_GPU": "set by the operator"},
                         capture_output=True, text=True, check=True).stdout
    assert out == "set by the operator\n"
