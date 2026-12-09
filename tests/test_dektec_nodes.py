"""The dektec nodes check their parameters before they touch a card."""

import pytest

pytest.importorskip("_avplumber")

from pyplumber import AVPlumber
from pyplumber.node import DekTecInput, DekTecOutput


def test_input_rejects_an_unknown_option_value_without_a_card(require_device_node):
    require_device_node(DekTecInput, {"device": "2178000132:4", "dst": "captured"})
    avp = AVPlumber()
    try:
        with pytest.raises(RuntimeError, match="sample_rate"):
            avp.addNode(DekTecInput({"device": "2178000132:4", "dst": "captured",
                                     "sample_rate": "bogus"}), early_create=True)
    finally:
        avp.shutdown()


def test_input_rejects_a_malformed_device_without_a_card(require_device_node):
    require_device_node(DekTecInput, {"device": "2178000132:4", "dst": "captured"})
    avp = AVPlumber()
    try:
        with pytest.raises(RuntimeError, match="serial"):
            avp.addNode(DekTecInput({"device": "port 4", "dst": "captured"}), early_create=True)
    finally:
        avp.shutdown()


def test_output_rejects_an_unknown_option_value_without_a_card(require_device_node):
    require_device_node(DekTecOutput, {"device": "2178000132:4", "src": "muxed"})
    avp = AVPlumber()
    try:
        with pytest.raises(RuntimeError, match="not a valid pf"):
            avp.addNode(DekTecOutput({"device": "2178000132:4", "src": "muxed",
                                      "pf": "bogus"}), early_create=True)
    finally:
        avp.shutdown()
