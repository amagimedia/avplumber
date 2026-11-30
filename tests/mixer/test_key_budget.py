"""The downstream keys' cost budget (pyplumber/mixer/key_budget.py)."""
import logging

import pytest

from pyplumber.mixer import config as mixer_config
from pyplumber.mixer import key_budget

PAGE = {"id": "page", "kind": "browser", "color": "sdr", "url": "https://example.org/", "width": 1920, "height": 1080}
CAM = {"id": "cam", "kind": "video", "path": "/media/cam.mp4", "width": 1920, "height": 1080}


def show(keys, *, width=1920, height=1080, fps=50, **dsk):
    return {"canvas": {"width": width, "height": height, "fps": fps}, "sources": [CAM, {**PAGE, "width": width, "height": height}],
            "scenes": [{"id": "full", "items": [{"source": "cam", "dst": {"x": 0, "y": 0, "w": width, "h": height}}]}],
            "dsk": {"keys": keys, **dsk}}


def full(n):
    return [{"id": f"k{i}", "source": "page"} for i in range(n)]


def test_more_than_four_keys_over_the_budget_are_refused_naming_the_estimate():
    with pytest.raises(mixer_config.ConfigError, match=r"estimated at \d+\.\d+ ms a frame against a budget of 2\.00 ms"):
        mixer_config.parse(show(full(16)))
    with pytest.raises(mixer_config.ConfigError, match="biggest: 'k0'"):
        mixer_config.parse(show(full(5), width=3840, height=2160))


def test_many_small_keys_and_the_demo_pages_on_4k_are_within_the_budget():
    from demos.mixer.demo_recipe import DSK_WINDOWS
    bugs = [{"id": f"bug{i}", "source": "page", "dst": {"x": (i % 5) * 384, "y": (i // 5) * 216, "w": 384, "h": 216}}
            for i in range(20)]
    cfg = mixer_config.parse(show(bugs))
    assert len(cfg.dsk_keys) == 20 and cfg.dsk_max_keys == 20 and not cfg.dsk_budget.over
    pages = [{"id": name, "source": "page", "dst": {"x": 0, "y": 0, "w": 2 * w, "h": 2 * h}} for name, (w, h) in DSK_WINDOWS.items()]
    assert not mixer_config.parse(show(pages, width=3840, height=2160)).dsk_budget.over


@pytest.mark.parametrize("width,height,gpu_factor,over", [(3840, 2160, None, True), (1920, 1080, 3.0, False),
                                                          (3840, 2160, 6.0, True)])
def test_a_show_of_four_keys_over_the_budget_builds_with_a_warning(caplog, width, height, gpu_factor, over):
    """Valid before the budget: warned about, never refused."""
    extra = {} if gpu_factor is None else {"gpu_factor": gpu_factor}
    with caplog.at_level(logging.WARNING, logger="mixer"):
        cfg = mixer_config.parse(show(full(4), width=width, height=height, fps=60, **extra))
    assert len(cfg.dsk_keys) == 4 and cfg.dsk_budget.over == over
    assert ("allowed for a show of 4 keys or fewer" in caplog.text) == over


def test_the_estimate_follows_the_area_and_the_canvas():
    one = mixer_config.parse(show(full(1)))
    quarter = mixer_config.parse(show([{"id": "q", "source": "page", "dst": {"x": 0, "y": 0, "w": 960, "h": 540}}]))
    uhd = mixer_config.parse(show(full(1), width=3840, height=2160))
    key = lambda cfg: cfg.dsk_budget.keys[0]   # noqa: E731
    assert key(one).mpx == pytest.approx(1920 * 1080 / 1e6)
    assert key(quarter).mpx == pytest.approx(key(one).mpx / 4)
    assert key(uhd).ms > 3.5 * key(one).ms
    # A key scaled or filtered costs more than the same area drawn 1:1.
    scaled = mixer_config.parse(show([{"id": "s", "source": "page", "dst": {"x": 0, "y": 0, "w": 1920, "h": 1080}, "filter": "bicubic",
                                       "crop": {"x": 0, "y": 0, "w": 960, "h": 540}}]))
    assert key(scaled).ms > key(one).ms
    # The budget: a tenth of the frame unless the show sets it; the GPU factor scales the estimate.
    assert one.dsk_budget.budget_ms == pytest.approx(2.0)
    assert mixer_config.parse(show(full(1), budget_ms=5)).dsk_budget.budget_ms == 5
    assert mixer_config.parse(show(full(1), gpu_factor=1.0)).dsk_budget.ms == pytest.approx(one.dsk_budget.ms / 3)


def test_a_combo_costs_what_its_items_cover():
    items = [{"source": "page", "dst": {"x": 0, "y": 980, "w": 1920, "h": 100}},
             {"source": "page", "dst": {"x": 1700, "y": 0, "w": 220, "h": 120}}]
    doc = show([{"id": "gfx", "source": "gfx"}])
    doc["scenes"].append({"id": "gfx", "flatten": True, "size": [1920, 1080], "items": items})
    cfg = mixer_config.parse(doc)
    share = (1920 * 100 + 220 * 120) / (1920 * 1080)
    assert cfg.dsk_budget.keys[0].mpx == pytest.approx(1920 * 1080 / 1e6 * share, rel=0.05)


@pytest.mark.parametrize("dsk,message", [({"gpu_factor": 0}, "gpu_factor"), ({"budget_ms": -1}, "budget_ms"),
                                         ({"max_keys": 255}, "max_keys")])
def test_invalid_budget_settings(dsk, message):
    with pytest.raises(mixer_config.ConfigError, match=message):
        mixer_config.parse(show(full(1), **dsk))


def test_check_is_one_rule_for_parse_and_setup():
    over = key_budget.Estimate(3.0, 2.0, 3.0, ())
    assert "allowed" in (key_budget.check(over, 4) or "")
    with pytest.raises(mixer_config.ConfigError, match="estimated at 3.00 ms"):
        key_budget.check(over, 5)
    assert key_budget.check(key_budget.Estimate(1.0, 2.0, 3.0, ()), 50) is None
