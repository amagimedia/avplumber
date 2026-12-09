"""Construction contract for one mixer backend shared by PGM, aux and wipes."""
from typing import Protocol, runtime_checkable


@runtime_checkable
class MixerBackend(Protocol):
    """Construct processing nodes/filters; callers own device lifetime and timing.

    PGM, AUX and wipes share one backend. Hardware handles and synchronization
    stay inside its implementations; ``params`` refer to devices by graph name.
    """
    name: str
    hardware_format: str
    graph_threads: int  # filter_video "threads" for the graphs below

    def compositor(self, params, *, keyer=False, api=None): ...  # with keyer, the DSK's keyer
    def transition(self, params): ...
    def scale(self, *, width=None, height=None, pixel_format=None, interpolation=None): ...
    def conversion(self, target, pixel_format, **options): ...
    def wipe_upload(self, color): ...


def mixer_backend(backend=None) -> MixerBackend:
    if backend is None or backend == "cuda":
        from .backends.cuda import CudaMixerBackend
        return CudaMixerBackend()
    if backend == "metal":
        from .backends.metal import MetalMixerBackend
        return MetalMixerBackend()
    if isinstance(backend, str):
        raise ValueError(f"Unsupported mixer backend: {backend}")
    if not isinstance(backend, MixerBackend):
        raise TypeError("Expected a mixer backend name or implementation")
    return backend
