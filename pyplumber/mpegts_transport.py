"""Broadcast MPEG-TS settings shared by AVP outputs and standalone FFmpeg workers."""
from urllib.parse import parse_qsl, urlencode, urlsplit


def mux_rate(video_bps):
    """Transport bits/sec including room for AAC, tables and encoder bursts."""
    if type(video_bps) is not int or not 0 <= video_bps <= 1_000_000_000:
        raise ValueError("video_bps must be an integer from 0 to 1000000000")
    return max(14_000_000, video_bps * 7 // 4)


def mux_options(rate):
    return {"muxrate": rate, "pcr_period": 20, "pes_payload_size": 0,
            "max_delay": 350000, "mpegts_flags": "+initial_discontinuity+resend_headers",
            "flush_packets": 1, "max_interleave_delta": 100000}


def paced_udp_url(url, rate):
    parsed = urlsplit(url)
    if parsed.scheme != "udp" or not parsed.hostname:
        raise ValueError("Expected a UDP destination for the MPEG-TS pacer")
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update(pkt_size=1316, bitrate=rate, burst_bits=10528, buffer_size=8388608)
    return parsed._replace(query=urlencode(query)).geturl()


def broadcast_parameters(parameters, video_bps):
    rate = mux_rate(video_bps)
    url = parameters["url"]
    if urlsplit(url).scheme == "udp":
        url = paced_udp_url(url, rate)
    return {**parameters, "url": url, "format": "mpegts",
            "options": {**parameters.get("options", {}), **mux_options(rate), "mpegts_copyts": 1}}
