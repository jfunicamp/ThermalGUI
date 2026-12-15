"""Phase Diagram Calculator: binary T-x, ternary isothermal section, isopleth (display units converted to SI here).
Engines (2026-12-06): "opencalphad" (default; grid of point equilibria, core/ocmap.py) or "pycalphad" (pycalphad.mapping,
core/mapping.py)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..core import units
from ..core.mapping import MapAxis, MapOptions, MapSpec, calc_map
from ..core.ocmap import OCMapOptions, calc_grid_map
from ..core.system import SystemSpec
from .base import Activity
from .registry import register_activity


class PhaseDiagramParams(BaseModel):
    x_variable: str = ""                      # 'T' or an element ('' = first element that is not the balance)
    x_start: float = 0.0
    x_stop: float = 1.0
    x_step: float = 0.01
    y_variable: str = "T"
    y_start: float = 500.0
    y_stop: float = 1800.0
    y_step: float = 10.0                      # temperature steps are differences: same in K and °C
    T: float = 1000.0                         # used when no axis is T (isothermal section)
    T_unit: Literal["K", "°C"] = "°C"
    P: float = 1.0
    P_unit: Literal["Pa", "bar", "atm"] = "atm"
    comp_unit: Literal["mole fraction", "at.%", "mass fraction", "wt.%"] = "mole fraction"   # mass: grid engine
    dependent: str = ""                       # balance element ('' = last element not on an axis)
    composition: dict[str, float] = Field(default_factory=dict)   # fixed compositions (isopleths)
    engine: Literal["opencalphad", "pycalphad"] = "opencalphad"
    grid: OCMapOptions = Field(default_factory=OCMapOptions)      # engine "opencalphad" (grid of point equilibria)
    options: MapOptions = Field(default_factory=MapOptions)       # engine "pycalphad" (pycalphad.mapping)


def resolve(p: PhaseDiagramParams, elements: list[str]):
    """-> (x variable, y variable, balance element) with the defaults filled in."""
    els = sorted(elements)
    axes = [a for a in (p.x_variable, p.y_variable) if a and a != "T"]
    dep = p.dependent if p.dependent in els and p.dependent not in axes else \
        next((e for e in reversed(els) if e not in axes), "")
    xv = p.x_variable or next((e for e in els if e != dep and e != p.y_variable), "")
    return xv, p.y_variable or "T", dep


def to_spec(p: PhaseDiagramParams, system: SystemSpec) -> MapSpec:
    els = sorted(system.elements)
    if len(els) < 2:
        raise ValueError("the System Definer needs at least two elements")
    xv, yv, dep = resolve(p, els)
    for name in (xv, yv):
        if name != "T" and name not in els:
            raise ValueError(f"axis variable '{name}' is not T or an element of the system")
        if name == dep:
            raise ValueError("the balance element cannot be an axis")
    cs = 0.01 if p.comp_unit in ("at.%", "wt.%") else 1.0
    mass = p.comp_unit in ("mass fraction", "wt.%")
    kind = "W" if mass else "X"

    def axis(name, a, b, st):
        if name == "T":
            return MapAxis(variable="T", start=units.t_to_K(a, p.T_unit), stop=units.t_to_K(b, p.T_unit), step=st)
        return MapAxis(variable=f"{kind}({name})", start=a * cs, stop=b * cs, step=st * cs)
    fixed = {e: float(p.composition[e]) * cs for e in els if e not in (xv, yv, dep) and e in p.composition}
    missing = [e for e in els if e not in (xv, yv, dep) and e not in p.composition]
    if missing:
        raise ValueError(f"fixed composition missing for {missing}")
    path = None
    if mass:     # Claude 2026-12-12: diagram in mass fractions (the other mass fractions fixed); grid engine only
        from ..core.composition import mass_path
        from ..core.system import element_masses, load_database
        masses = element_masses(load_database(system.tdb_path))
        comp_axis = next(n for n in (xv, yv) if n != "T")
        path = mass_path(comp_axis, fixed, dep, els, masses)
        fixed = {}
    return MapSpec(x=axis(xv, p.x_start, p.x_stop, p.x_step), y=axis(yv, p.y_start, p.y_stop, p.y_step),
                   T=units.t_to_K(p.T, p.T_unit), P=units.p_to_Pa(p.P, p.P_unit), X=fixed, path=path)


@register_activity
class PhaseDiagramCalculator(Activity):
    type_id = "phase_diagram"
    title = "Phase Diagram Calculator"
    Params = PhaseDiagramParams
    accepts = ("system",)
    computes = True

    @classmethod
    def run(cls, params, context, progress, cancelled, log):
        p = PhaseDiagramParams(**params)
        system = SystemSpec(**context["system"])
        spec = to_spec(p, system)
        log(f"phase diagram: {spec.x.variable} [{spec.x.start:g}, {spec.x.stop:g}] x {spec.y.variable} "
            f"[{spec.y.start:g}, {spec.y.stop:g}], P = {spec.P:.0f} Pa, fixed X = {spec.X}")
        if p.engine == "opencalphad":
            return calc_grid_map(system, spec, p.grid, engine="opencalphad", progress=progress, cancelled=cancelled,
                                 log=log)
        return calc_map(system, spec, p.options, progress=progress, cancelled=cancelled, log=log)
