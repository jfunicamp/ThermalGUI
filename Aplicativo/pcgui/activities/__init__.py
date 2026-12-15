"""Activities = node types of the project tree (Thermo-Calc 'activities').

To add a calculation type: create a module here with a class derived from Activity, decorate it with @register_activity,
and import the module in load_all() below. The GUI builds menus and editors from the registry.
"""
from .registry import ACTIVITY_REGISTRY, get_activity, register_activity  # noqa: F401


def load_all():
    from . import (equilibrium, map_plot_renderer, martensite, material_to_material, phase_diagram,  # noqa: F401
                   plot_renderer, scheil, scheil_plot_renderer, system_definer, table_renderer)
    return ACTIVITY_REGISTRY
