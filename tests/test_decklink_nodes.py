"""The decklink nodes check their parameters before they touch a card."""

import pytest

pytest.importorskip("_avplumber")

from pyplumber import AVPlumber
from pyplumber.node import DeckLinkInput, DeckLinkOutput


def test_input_rejects_an_unknown_option_value_without_a_card(require_device_node):
    require_device_node(DeckLinkInput, {"device": "DeckLink SDI 4K", "dst": "captured"})
    avp = AVPlumber()
    try:
        with pytest.raises(RuntimeError, match="raw_format"):
            avp.addNode(DeckLinkInput({"device": "DeckLink SDI 4K", "dst": "captured",
                                       "raw_format": "bogus"}), early_create=True)
    finally:
        avp.shutdown()


def test_output_rejects_an_unknown_option_value_without_a_card(require_device_node):
    require_device_node(DeckLinkOutput, {"device": "DeckLink SDI 4K", "src": "muxed"})
    avp = AVPlumber()
    try:
        with pytest.raises(RuntimeError, match="not a valid link"):
            avp.addNode(DeckLinkOutput({"device": "DeckLink SDI 4K", "src": "muxed",
                                        "link": "bogus"}), early_create=True)
    finally:
        avp.shutdown()
