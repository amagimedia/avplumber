"""Scene definitions and source routing descriptions."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class MixerSource:
    name: str
    pre_otm_edge: Optional[str]
    input_group: str
    pre_filter_edge_a: Optional[str] = None
    pre_filter_edge_b: Optional[str] = None
    route_router: Optional[str] = None
    route_output_label_a: Optional[str] = None
    route_output_label_b: Optional[str] = None
    color: Any = None
    pixel_format: Optional[str] = None
    packed_rgb: bool = False
    premultiplied_alpha: bool = False
    color_tagged: bool = False
    picture: Optional[dict] = None   # mixer.source_picture: a layer zoom's picture (config.Source.picture)
    # Set by the builder: the colour fields this source's fan-out stamps on every frame, when
    # that is all its colour stage would do.
    frame_color: Optional[Dict[str, str]] = None
    # The event loop this source's fan-out runs on; None: on a thread of its own.
    fan_out_loop: Optional[str] = None
    # A live source whose input group restarts when its writer comes back (MXL): its (width,
    # height). The builder keeps the restart's EOF from reaching the compositor.
    reconnects: Optional[tuple] = None
    # The frames are alpha layers in the canvas's own format and colour (a flattened scene; a
    # converted alpha input): they take no colour stage, which would hand on frames without their
    # alpha planes.
    alpha_layer: bool = False


@dataclass
class MixerScene:
    name: str
    # source_name -> compositor geometry
    sources: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    controls: List[Dict[str, Any]] = field(default_factory=list)
    routes: Dict[str, int] = field(default_factory=dict)


