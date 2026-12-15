"""Martensite Start (Ms) Calculator (Claude 2026-12-12): empirical equations and thermodynamic models (T0,
Ghosh-Olson) for the alloy of the System Definer plus additional elements that are not in the database."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from ..core import units
from ..core.martensite import EMPIRICAL, calc_ms
from ..core.ms_plotting import MsPlotParams, draw_ms
from ..core.system import SystemSpec, element_masses, load_database
from .base import Activity
from .registry import register_activity

MODEL_KEYS = ["t0", "ghosh_olson"] + list(EMPIRICAL)
MODEL_TITLES = {"t0": "T0 (parent = product, database)", "ghosh_olson": "Ghosh-Olson critical driving force (database)",
                **{k: m.name for k, m in EMPIRICAL.items()}}


class MsParams(BaseModel):
    comp_unit: Literal["mole fraction", "at.%", "mass fraction", "wt.%"] = "wt.%"
    dependent: str = ""
    composition: dict[str, float] = Field(default_factory=dict)
    # elements that are not in the database (empirical equations only), wt.% of the whole alloy
    additional_wt: dict[str, float] = Field(default_factory=lambda: {"C": 0.0, "N": 0.0, "SI": 0.0, "CU": 0.0,
                                                                      "B": 0.0, "SN": 0.0})
    models: list[str] = Field(default_factory=lambda: list(MODEL_KEYS))
    parent: str = "FCC_A1"
    product: str = "BCC_A2"
    T_min: float = 50.0                    # K, scan of the thermodynamic models
    T_max: float = 1500.0
    T_step: float = 2.0
    P: float = 1.0
    P_unit: Literal["Pa", "bar", "atm"] = "atm"


def alloy(p: MsParams, system: SystemSpec):
    """-> (mole fractions of the database elements, wt.% of every element incl. the additional ones)"""
    els = sorted(system.elements)
    if not els:
        raise ValueError("the System Definer has no elements")
    dep = p.dependent if p.dependent in els else els[-1]
    indep = [e for e in els if e != dep]
    missing = [e for e in indep if e not in p.composition]
    if missing:
        raise ValueError(f"composition missing for {missing}")
    masses = element_masses(load_database(system.tdb_path))
    if any(e not in masses for e in els):
        raise ValueError("element masses missing in the database (ELEMENT lines): wt.% cannot be computed")
    X = units.composition_to_X({e: float(p.composition[e]) for e in indep}, p.comp_unit, dep, masses)
    X[dep] = max(0.0, 1.0 - sum(X.values()))
    w = units.mole_to_mass({e: x for e, x in X.items() if e != dep}, dep, masses)
    w[dep] = 1.0 - sum(w.values())
    extra = {k.upper(): float(v) for k, v in p.additional_wt.items() if float(v) != 0.0}
    for k, v in extra.items():
        if v < 0:
            raise ValueError(f"additional element {k}: negative amount")
        if k in els:
            raise ValueError(f"{k} is in the database: give it in the composition table, not as an additional element")
    E = sum(extra.values())
    if E >= 100.0:
        raise ValueError("the additional elements sum to 100 wt.% or more")
    wt = {e.capitalize(): w[e] * (100.0 - E) for e in els}
    wt.update({k.capitalize(): v for k, v in extra.items()})
    return X, wt


@register_activity
class MsCalculator(Activity):
    type_id = "ms"
    title = "Martensite Start (Ms) Calculator"
    Params = MsParams
    accepts = ("system",)
    computes = True

    @classmethod
    def run(cls, params, context, progress, cancelled, log):
        p = MsParams(**params)
        system = SystemSpec(**context["system"])
        X, wt = alloy(p, system)
        bad = [m for m in p.models if m not in MODEL_KEYS]
        if bad:
            raise ValueError(f"unknown Ms models {bad}")
        if not p.models:
            raise ValueError("select at least one Ms model")
        log("alloy (wt.%): " + ", ".join(f"{e} {v:.4g}" for e, v in sorted(wt.items()) if v))
        progress(0.1, "Ms models")
        return calc_ms(system, X, wt, p.models, p.parent, p.product, p.T_min, p.T_max, p.T_step,
                       P=units.p_to_Pa(p.P, p.P_unit), log=log, cancelled=cancelled)


@register_activity
class MsPlotRenderer(Activity):
    type_id = "ms_plot"
    title = "Plot Renderer"
    Params = MsPlotParams
    accepts = ("ms",)
    computes = False
    renderer = "plot"
    result_kinds = ("ms",)

    @classmethod
    def draw(cls, fig, result, params: dict):
        return draw_ms(fig, result, MsPlotParams(**params))
