"""Equilibrium Calculator: single point or one-axis step (display units are converted to SI here)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..core import units
from ..core.calc import Conditions, SolverOptions, StepAxis, calc_single, calc_step
from ..core.system import SystemSpec, element_masses, load_database
from .base import Activity
from .registry import register_activity


class EquilibriumParams(BaseModel):
    mode: Literal["single", "step"] = "single"
    T: float = 1000.0
    T_unit: Literal["K", "°C"] = "°C"
    P: float = 1.0
    P_unit: Literal["Pa", "bar", "atm"] = "atm"
    comp_unit: Literal["mole fraction", "at.%", "mass fraction", "wt.%"] = "mole fraction"
    dependent: str = ""                                     # balance element ('' = last element)
    composition: dict[str, float] = Field(default_factory=dict)
    axis_variable: str = "T"                                # 'T' or an element name (composition axis, in comp_unit)
    axis_start: float = 800.0
    axis_stop: float = 1600.0
    axis_step: float = 10.0
    solver: SolverOptions = Field(default_factory=SolverOptions)


def to_si(p: EquilibriumParams, system: SystemSpec):
    """-> (Conditions, StepAxis | None) in SI / mole fractions."""
    els = sorted(system.elements)
    if not els:
        raise ValueError("the System Definer has no elements")
    dep = p.dependent if p.dependent in els else els[-1]
    indep = [e for e in els if e != dep]
    missing = [e for e in indep if e not in p.composition]
    if missing:
        raise ValueError(f"composition missing for {missing}")
    masses = {}
    if p.comp_unit in ("mass fraction", "wt.%"):
        masses = element_masses(load_database(system.tdb_path))
    X = units.composition_to_X({e: float(p.composition[e]) for e in indep}, p.comp_unit, dep, masses)
    cond = Conditions(T=units.t_to_K(p.T, p.T_unit), P=units.p_to_Pa(p.P, p.P_unit), X=X)
    axis = None
    if p.mode == "step":
        if p.axis_variable == "T":
            axis = StepAxis(variable="T", start=units.t_to_K(p.axis_start, p.T_unit),
                            stop=units.t_to_K(p.axis_stop, p.T_unit), step=p.axis_step)
        else:
            if p.axis_variable not in indep:
                raise ValueError(f"axis element must be one of the independent elements {indep}")
            scale = 0.01 if p.comp_unit in ("at.%", "wt.%") else 1.0
            kind = "W" if p.comp_unit in ("mass fraction", "wt.%") else "X"    # W: mass-fraction axis (2026-12-12)
            axis = StepAxis(variable=f"{kind}({p.axis_variable})", start=p.axis_start * scale,
                            stop=p.axis_stop * scale, step=p.axis_step * scale)
    return cond, axis


@register_activity
class EquilibriumCalculator(Activity):
    type_id = "equilibrium"
    title = "Equilibrium Calculator"
    Params = EquilibriumParams
    accepts = ("system",)
    computes = True

    @classmethod
    def run(cls, params, context, progress, cancelled, log):
        p = EquilibriumParams(**params)
        system = SystemSpec(**context["system"])
        cond, axis = to_si(p, system)
        log(f"conditions: T = {cond.T:.2f} K, P = {cond.P:.0f} Pa, X = {cond.X}")
        if p.mode == "single":
            return calc_single(system, cond, p.solver, log=log, cancelled=cancelled)
        log(f"one-axis: {axis.variable} from {axis.start:g} to {axis.stop:g} step {axis.step:g}")
        if axis.variable.startswith("W("):
            return mass_axis_step(p, system, cond, axis, progress, cancelled, log)
        return calc_step(system, cond, axis, p.solver, progress=progress, cancelled=cancelled, log=log)


def mass_axis_step(p: EquilibriumParams, system: SystemSpec, cond, axis, progress, cancelled, log):
    """one-axis step in the mass fraction of one element, the other mass fractions fixed (Claude 2026-12-12)"""
    from ..core.calc import calc_path
    from ..core.composition import mass_path, path_X
    els = sorted(system.elements)
    dep = p.dependent if p.dependent in els else els[-1]
    el = axis.variable[2:-1]
    scale = 0.01 if p.comp_unit == "wt.%" else 1.0
    fixed = {e: float(p.composition[e]) * scale for e in els if e not in (dep, el)}
    masses = element_masses(load_database(system.tdb_path))
    path = mass_path(el, fixed, dep, els, masses)
    vals = axis.values()
    if vals.min() < 0 or vals.max() + sum(fixed.values()) > 1.0 + 1e-12:
        raise ValueError(f"mass-fraction axis {axis.variable} leaves the composition simplex "
                         f"(max {vals.max():g}, other elements {sum(fixed.values()):g})")
    Xs = path_X(path, vals)
    comps = [{e: float(x) for e, x in zip(els, row)} for row in Xs]
    return calc_path(system, [cond.T] * len(vals), comps, axis.variable, vals, p.solver, P=cond.P, path=path,
                     progress=progress, cancelled=cancelled, log=log)
