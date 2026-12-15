from __future__ import annotations

from ..core.system import SystemSpec
from .base import Activity
from .registry import register_activity


@register_activity
class SystemDefiner(Activity):
    type_id = "system"
    title = "System Definer"
    Params = SystemSpec
    accepts = ()            # root node
    computes = False
