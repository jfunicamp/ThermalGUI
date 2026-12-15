from __future__ import annotations

from ..core.plotting import PlotParams, draw
from .base import Activity
from .registry import register_activity


@register_activity
class PlotRenderer(Activity):
    type_id = "plot"
    title = "Plot Renderer"
    Params = PlotParams
    accepts = ("equilibrium",)
    computes = False
    renderer = "plot"
    result_kinds = ("single", "step")        # drawn in the GUI from the parent's Result (pcgui.core.plotting.draw)

    @classmethod
    def draw(cls, fig, result, params: dict):
        return draw(fig, result, PlotParams(**params))
