"""The mixer library: graph construction, show configuration, control client, color contracts
and Janus output, on top of the pyplumber engine API.

``MixerGraphBuilder`` needs the native ``_avplumber`` module; it is imported lazily so that
``pyplumber.mixer.control`` and the other pure-Python helpers work without it.
"""

from typing import TYPE_CHECKING

from .models import MixerScene, MixerSource

if TYPE_CHECKING:   # what __getattr__ imports when first used, named for type checkers
    from .application import (MixerApplication, MixerOptions, SourceContext, SourceInputContext,
                              SourceInputResult, build_application, run_application)
    from .graph import MixerGraphBuilder
    from .source import SourceMove, source_compositor

__all__ = ["MixerGraphBuilder", "MixerScene", "MixerSource", "MixerOptions", "MixerApplication",
           "SourceContext", "SourceInputContext", "SourceInputResult", "build_application",
           "run_application", "SourceMove", "source_compositor"]


def __getattr__(name):
    if name in {"SourceMove", "source_compositor"}:
        from . import source
        return getattr(source, name)
    if name == "MixerGraphBuilder":
        from .graph import MixerGraphBuilder
        return MixerGraphBuilder
    if name in {"MixerOptions", "MixerApplication", "SourceContext", "SourceInputContext",
                "SourceInputResult", "build_application", "run_application"}:
        from . import application
        return getattr(application, name)
    raise AttributeError(name)
