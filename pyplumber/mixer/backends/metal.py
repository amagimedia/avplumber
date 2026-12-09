"""Metal construction policy for the macOS local mixer.

The compositor and the downstream keyer draw VideoToolbox frames on a Metal canvas. The mixer's
CUDA filters, NVENC encoders and Janus outputs are not available on macOS, so a local show is
expected to output through ``iosurface_sink``. Media wipes are supported: their alpha clips decode
on the CPU and a ``MetalUpload`` node hands them to the compositor as BGRA VideoToolbox frames.
"""
from ..color import Color, validate_conversion


class MetalMixerBackend:
    name = "metal"
    hardware_format = "metal"
    graph_threads = 1

    def compositor(self, params, *, keyer=False, api=None):
        from pyplumber import node
        api = api or node
        if keyer:
            return api.MetalKeyer(params)
        return api.MetalCompositor(params)

    def source_compositor(self, params, *, api=None):
        from pyplumber import node
        api = api or node
        return api.MetalRectOverlay(params)

    def transition(self, params):
        from pyplumber import node
        return node.MetalTransition(params)

    def scale(self, *, width=None, height=None, pixel_format=None, interpolation=None):
        values = {"w": width, "h": height, "format": pixel_format}
        return "scale=" + ":".join(f"{key}={value}" for key, value in values.items()
                                   if value is not None)

    def conversion(self, target, pixel_format, **options):
        if pixel_format in ("bgra", "rgba"):
            # Packed 8-bit output; the mixer's YUV storage validation does not list it.
            colour = Color.parse(target).setparams
            return ",".join(part for part in (colour, f"format={pixel_format}") if part)
        target = validate_conversion(
            target, pixel_format,
            source_format=options.get("source_format"),
            tonemap=options.get("tonemap", "clip"),
            sdr_white=options.get("sdr_white", 203.0),
            hdr_peak=options.get("hdr_peak", 1000.0),
            desat=options.get("desat", 0.0),
            param=options.get("param", 0.0))
        parts = [target.setparams]
        if pixel_format:
            parts.append(f"scale=format={pixel_format}")
        return ",".join(parts)

    def wipe_upload(self, color):
        # Alpha media codecs (qtrle, ProRes 4444) decode on the CPU; the filter converts to
        # packed BGRA with its alpha and a MetalUpload node hands it to the compositor.
        return (color.setparams + "," if color else "") + "format=bgra"
