"""Which input node reads a source: ``input`` for a live feed, ``input_rec`` for playback.

Kept free of the native engine, so the mixer can import it without loading ``pyplumber.node``.
"""

from __future__ import annotations

from urllib.parse import urlsplit

# What makes an input live: its URL scheme, or the libavformat format it is read with.
LIVE_URL_SCHEMES = frozenset({"srt", "udp", "rtp", "rist", "rtmp", "rtmps", "rtsp", "rtsps", "mxl"})
LIVE_INPUT_FORMATS = frozenset({"mxl", "libndi_newtek"})


def is_live_input(url: str, input_format: str | None = None) -> bool:
    """Whether *url* is a live feed, read once, forward, as it arrives by ``input``: a network
    stream or an MXL/NDI flow. Anything else counts as played back by ``input_rec``: a file, a
    recording, an HTTP URL. A live feed this cannot tell from its URL (a FIFO, live HLS) must be
    named live by the caller (``build_input(live=True)``)."""
    return input_format in LIVE_INPUT_FORMATS or urlsplit(url).scheme.lower() in LIVE_URL_SCHEMES
