from __future__ import annotations

from ..core.scheil_plotting import ScheilPlotParams, draw_scheil
from .base import Activity
from .registry import register_activity


@register_activity
class ScheilPlotRenderer(Activity):
    """Plot Renderer for Scheil results (Claude 2026-12-06)."""
    type_id = "scheil_plot"
    title = "Plot Renderer"
    Params = ScheilPlotParams
    accepts = ("scheil",)
    computes = False
    renderer = "plot"
    result_kinds = ("scheil",)

    @classmethod
    def draw(cls, fig, result, params: dict):
        return draw_scheil(fig, result, ScheilPlotParams(**params))
