"""The ``source_input`` hook: a caller builds a source's whole chain and the mixer skips its default one."""
from pyplumber.mixer import SourceInputContext, SourceInputResult, build_application, config

from test_graph import CONFIG, fake_api


def _show():
    return config.parse({
        "canvas": CONFIG["canvas"],
        "sources": [{"id": "gfx", "kind": "ndi", "name": "ndicuda://TEST", "width": 1920, "height": 1080, "color": "sdr"}],
        "scenes": [{"id": "full", "items": [{"source": "gfx", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}}]}],
        "initial_scene": "full",
        "renditions": [{"id": "record", "target": "program.ts"}],
    })


def test_source_input_replaces_the_default_chain():
    seen = []

    def hook(ctx):
        seen.append(ctx)
        return SourceInputResult(edge="custom_gfx", alpha_node="alpha_upload_0")

    app = build_application(_show(), api=fake_api(), source_input=hook)

    assert len(seen) == 1
    ctx = seen[0]
    assert isinstance(ctx, SourceInputContext)
    assert ctx.source.location == "ndicuda://TEST" and ctx.index == 0 and ctx.group == "input_0"
    # The hook's edge is the source's input edge, and the default input node was never built.
    assert "custom_gfx" in app.input_edges
    names = {n.parameters["name"] for n in app.avp.nodes}
    assert "input_0" not in names


def test_source_input_none_builds_the_default_chain():
    app = build_application(_show(), api=fake_api(), source_input=lambda ctx: None)

    names = {n.parameters["name"] for n in app.avp.nodes}
    assert "input_0" in names