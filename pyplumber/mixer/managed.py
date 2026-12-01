"""`python -m pyplumber.mixer.managed`: REST gateway that owns the mixer process.

Serves `/api/v1/projects` (save / apply / status) and `/api/v1/mixer` + `/api/v1/engine` once a
project is on air. Apply restarts the child `pyplumber.mixer` via ProjectSetupRuntime.
Independent of demos/mixer and of application packs (avplumber-mixer, …).
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
from pathlib import Path

from pyplumber.mixer.gui.bridge import MixerBridge
from pyplumber.mixer.project_runtime import DEFAULT_PROFILE, ProjectSetupRuntime
from pyplumber.mixer.projects_rest import projects_router
from pyplumber.mixer.rest import mixer_router
from pyplumber.rest import create_app, serve_in_thread


log = logging.getLogger("managed")


def build_app(runtime: ProjectSetupRuntime, bridge: MixerBridge, *, token: str | None = None):
    starting = runtime.starting_reason
    return create_app(
        bridge,
        [mixer_router(bridge, starting=starting), projects_router(runtime)],
        token=token,
        title="avplumber managed mixer",
        starting=starting,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m pyplumber.mixer.managed",
        description="Own a mixer process and serve /api/v1 (projects + mixer + engine)")
    parser.add_argument("--media-dir", type=Path, default=Path("./media"),
                        help="Projects and the live mixer.json (default: ./media)")
    parser.add_argument("--control-port", type=int, default=7777,
                        help="Loopback control port for the child mixer (default: 7777)")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--http-port", type=int, default=7682)
    parser.add_argument("--token-env", metavar="VAR",
                        help="Require Authorization: Bearer from this environment variable")
    parser.add_argument("--dmabuf-rest", default="http://127.0.0.1:9009",
                        help="Browser capture service URL passed to the child mixer")
    parser.add_argument("--janus-api", metavar="URL",
                        help="Janus HTTP API for Streaming mountpoints, e.g. http://127.0.0.1:8088/janus")
    parser.add_argument("--resume", action="store_true",
                        help="On start, re-apply the last active project if present")
    parser.add_argument("--mixer-args", nargs=argparse.REMAINDER, default=[],
                        help="Extra args after -- passed to pyplumber.mixer (use: --mixer-args -- --janus-output)")
    args = parser.parse_args(argv)

    token = None
    if args.token_env:
        token = os.environ.get(args.token_env)
        if not token:
            parser.error(f"--token-env: environment variable {args.token_env} is empty or not set")

    mixer_args = list(args.mixer_args)
    if mixer_args and mixer_args[0] == "--":
        mixer_args = mixer_args[1:]
    # Preview clients need Janus RTP; default it on when a Janus API is configured.
    if args.janus_api and "--janus-output" not in mixer_args:
        mixer_args.append("--janus-output")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    bridge = MixerBridge("127.0.0.1", args.control_port, "mixer")
    runtime = ProjectSetupRuntime(
        args.media_dir, bridge, profile=DEFAULT_PROFILE, mixer_args=mixer_args,
        browser_url=args.dmabuf_rest, janus_api=args.janus_api)
    if args.resume:
        runtime.resume()

    app = build_app(runtime, bridge, token=token)
    server = serve_in_thread(app, args.bind, args.http_port)
    log.info("Managed mixer REST on http://%s:%d/api/v1 (control %d, media %s)",
             args.bind, server.port, args.control_port, args.media_dir.resolve())

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        if hasattr(signal, "pause"):
            while True:
                signal.pause()
        else:
            import time
            while True:
                time.sleep(3600)
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        runtime.close()


if __name__ == "__main__":
    main()
