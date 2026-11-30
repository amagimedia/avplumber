"""The operator page's Node checks (tests/mixer/check_*.cjs, check_*.mjs) under pytest.

The Playwright checks find Playwright on NODE_PATH and drive Chrome: CHROMIUM names its binary, else google-chrome,
chromium or Playwright's own browser is used. Without Node, Playwright or a browser the checks skip. A check that
asks Python for the instance profiles (check_setup.cjs) runs this interpreter (PYTHON)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


def node(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(["node", *args], capture_output=True, text=True, env=env, timeout=600)


@pytest.fixture(scope="session")
def node_env() -> dict[str, str]:
    if not shutil.which("node"):
        pytest.skip("requires Node.js")
    return {"PYTHON": sys.executable, **os.environ}


@pytest.fixture(scope="session")
def browser_env(node_env) -> dict[str, str]:
    """The environment of a Playwright check: Playwright resolvable and CHROMIUM naming an existing browser."""
    if node("-e", "require.resolve('playwright')", env=node_env).returncode:
        pytest.skip("requires Playwright on NODE_PATH")
    env = dict(node_env)
    browser = env.get("CHROMIUM") or shutil.which("google-chrome") or shutil.which("chromium") or \
        node("-e", "process.stdout.write(require('playwright').chromium.executablePath())", env=env).stdout
    if not browser or not Path(browser).is_file():
        pytest.skip("requires Chrome or Chromium (CHROMIUM, or Playwright's browser)")
    env["CHROMIUM"] = browser
    return env


def run_check(script: str, env: dict[str, str]) -> None:
    result = node(str(HERE / script), env=env)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("script", ["check_outputs.mjs", "check_workspace.cjs"])
def test_the_node_check_passes(script, node_env):
    run_check(script, node_env)


@pytest.mark.parametrize("script", ["check_mute.cjs", "check_thumbnails.cjs", "check_alpha.cjs", "check_dsk_picker.cjs",
                                    "check_scene_keys.cjs", "check_scene_editor.cjs", "check_layout.cjs", "check_deck.cjs",
                                    "check_meters.cjs", "check_setup.cjs", "check_help.cjs"])
def test_the_browser_page_check_passes(script, browser_env):
    run_check(script, browser_env)
