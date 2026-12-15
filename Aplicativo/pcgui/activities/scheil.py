"""Scheil Calculator (Claude 2026-12-06): Scheil-Gulliver solidification of one alloy (core/scheil.py).
Display units are converted to SI here; the composition input is the same as the Equilibrium Calculator's."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..core import units
from ..core.scheil import ScheilOptions, calc_scheil
from ..core.system import SystemSpec
from .base import Activity
from .equilibrium import EquilibriumParams, to_si
from .registry import register_activity


class ScheilParams(BaseModel):
    engine: Literal["opencalphad", "pycalphad"] = "opencalphad"
    T_unit: Literal["K", "°C"] = "°C"
    T_start: float = 2000.0
    T_min: float = 300.0
    step: float = 1.0                          # K (a difference: same in K and °C)
    liquid_fraction_stop: float = 0.01
    P: float = 1.0
    P_unit: Literal["Pa", "bar", "atm"] = "atm"
    comp_unit: Literal["mole fraction", "at.%", "mass fraction", "wt.%"] = "mole fraction"
    dependent: str = ""
    composition: dict[str, float] = Field(default_factory=dict)
    equilibrium_curve: bool = True
    equilibrium_step: float = 5.0
    basin: bool = True


def to_si_scheil(p: ScheilParams, system: SystemSpec):
    ep = EquilibriumParams(mode="single", T=p.T_start, T_unit=p.T_unit, P=p.P, P_unit=p.P_unit, comp_unit=p.comp_unit,
                           dependent=p.dependent, composition=p.composition)
    cond, _ = to_si(ep, system)
    opts = ScheilOptions(T_start=units.t_to_K(p.T_start, p.T_unit), T_min=units.t_to_K(p.T_min, p.T_unit),
                         step=p.step, liquid_fraction_stop=p.liquid_fraction_stop,
                         equilibrium_curve=p.equilibrium_curve, equilibrium_step=p.equilibrium_step, basin=p.basin)
    return cond, opts


@register_activity
class ScheilCalculator(Activity):
    type_id = "scheil"
    title = "Scheil Calculator"
    Params = ScheilParams
    accepts = ("system",)
    computes = True

    @classmethod
    def run(cls, params, context, progress, cancelled, log):
        p = ScheilParams(**params)
        system = SystemSpec(**context["system"])
        cond, opts = to_si_scheil(p, system)
        return calc_scheil(system, dict(cond.X), p.engine, opts, P=cond.P, progress=progress, cancelled=cancelled,
                           log=log)
