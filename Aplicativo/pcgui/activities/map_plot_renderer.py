from __future__ import annotations

from ..core.map_plotting import MapPlotParams, draw_map
from .base import Activity
from .registry import register_activity


@register_activity
class MapPlotRenderer(Activity):
    """Plot Renderer for phase diagrams (separate parameters from the equilibrium plot renderer)."""
    type_id = "map_plot"
    title = "Plot Renderer"
    Params = MapPlotParams
    accepts = ("phase_diagram",)
    computes = False
    renderer = "plot"
    result_kinds = ("map",)

    @classmethod
    def draw(cls, fig, result, params: dict):
        return draw_map(fig, result, MapPlotParams(**params))
