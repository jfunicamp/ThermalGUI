from __future__ import annotations

from ..core.tables import TableParams, blocks
from .base import Activity
from .registry import register_activity


@register_activity
class TableRenderer(Activity):
    type_id = "table"
    title = "Table Renderer"
    Params = TableParams
    accepts = ("equilibrium", "phase_diagram", "scheil", "mat2mat", "ms")
    computes = False
    renderer = "table"
    result_kinds = ("single", "step", "map", "scheil", "ms")        # pcgui.core.tables.blocks

    @classmethod
    def blocks(cls, result, params: dict):
        return blocks(result, TableParams(**params))
