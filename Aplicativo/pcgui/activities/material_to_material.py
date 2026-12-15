"""Material to Material Calculator (Claude 2026-12-12), as Thermo-Calc's: two alloys A and B given by composition; the
system is calculated along the mixing fraction f of B, (1 - f) A + f B (mixed in mass or in mole):
  * one axis : f from start to stop at a fixed temperature (phase fractions etc. along the dilution path);
  * phase diagram: f x T grid (OpenCalphad grid engine, core/ocmap.py) - e.g. dissimilar welds, diffusion couples.
"""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from ..core import units
from ..core.calc import SolverOptions
from ..core.map_plotting import MapPlotParams, draw_map
from ..core.ocmap import OCMapOptions
from ..core.plotting import PlotParams, draw
from ..core.system import SystemSpec, element_masses, load_database
from .base import Activity
from .registry import register_activity


class MaterialSpec(BaseModel):
    comp_unit: Literal["mole fraction", "at.%", "mass fraction", "wt.%"] = "wt.%"
    dependent: str = ""                          # balance element ('' = last element)
    composition: dict[str, float] = Field(default_factory=dict)


class MaterialToMaterialParams(BaseModel):
    mode: Literal["one_axis", "phase_diagram"] = "one_axis"
    material_A: MaterialSpec = Field(default_factory=MaterialSpec)
    material_B: MaterialSpec = Field(default_factory=MaterialSpec)
    mixing_basis: Literal["mass", "mole"] = Field("mass", description="f = mass (or mole) fraction of material B")
    f_start: float = 0.0
    f_stop: float = 1.0
    f_step: float = 0.02                        # one axis; the diagram uses the grid points
    T: float = 1000.0                           # one axis
    T_unit: Literal["K", "°C"] = "°C"
    T_start: float = 500.0                      # phase diagram (same unit)
    T_stop: float = 1600.0
    P: float = 1.0
    P_unit: Literal["Pa", "bar", "atm"] = "atm"
    solver: SolverOptions = Field(default_factory=SolverOptions)       # one axis
    engine: Literal["opencalphad", "pycalphad"] = "opencalphad"         # phase diagram (grid of point equilibria)
    grid: OCMapOptions = Field(default_factory=lambda: OCMapOptions(nx=41, ny=41))


def material_X(m: MaterialSpec, elements, masses) -> dict:
    """full mole fractions (all elements, balance included) of one material"""
    els = sorted(elements)
    dep = m.dependent if m.dependent in els else els[-1]
    indep = [e for e in els if e != dep]
    missing = [e for e in indep if e not in m.composition]
    if missing:
        raise ValueError(f"composition missing for {missing}")
    X = units.composition_to_X({e: float(m.composition[e]) for e in indep}, m.comp_unit, dep, masses)
    X[dep] = 1.0 - sum(X.values())
    if X[dep] < -1e-12:
        raise ValueError("the independent fractions sum to more than 1")
    X[dep] = max(0.0, X[dep])
    return X


def build_path(p: MaterialToMaterialParams, system: SystemSpec) -> dict:
    from ..core.composition import mix_path
    els = sorted(system.elements)
    if len(els) < 2:
        raise ValueError("the System Definer needs at least two elements")
    masses = element_masses(load_database(system.tdb_path))
    need_m = p.mixing_basis == "mass" or any(m.comp_unit in ("mass fraction", "wt.%") for m in (p.material_A, p.material_B))
    if need_m and any(e not in masses for e in els):
        raise ValueError("element masses missing in the database: use mole units and mole mixing")
    XA = material_X(p.material_A, els, masses)
    XB = material_X(p.material_B, els, masses)
    return mix_path(XA, XB, p.mixing_basis, els, masses)


@register_activity
class MaterialToMaterialCalculator(Activity):
    type_id = "mat2mat"
    title = "Material to Material Calculator"
    Params = MaterialToMaterialParams
    accepts = ("system",)
    computes = True

    @classmethod
    def run(cls, params, context, progress, cancelled, log):
        from ..core.calc import StepAxis, calc_path
        from ..core.composition import path_X
        p = MaterialToMaterialParams(**params)
        system = SystemSpec(**context["system"])
        path = build_path(p, system)
        els = path["components"]
        P = units.p_to_Pa(p.P, p.P_unit)
        log("material A (mole fr.): " + ", ".join(f"{e} {path['A'][e]:.4g}" for e in els))
        log("material B (mole fr.): " + ", ".join(f"{e} {path['B'][e]:.4g}" for e in els))
        extra = {"materials": {"A": path["A"], "B": path["B"], "mixing_basis": p.mixing_basis}}
        if not (0.0 <= p.f_start < p.f_stop <= 1.0):
            raise ValueError("fraction of B: need 0 <= start < stop <= 1")
        if p.mode == "one_axis":
            vals = StepAxis(variable="F(B)", start=p.f_start, stop=p.f_stop, step=p.f_step).values()
            Xs = path_X(path, vals)
            T = units.t_to_K(p.T, p.T_unit)
            log(f"material to material: f(B) {vals[0]:g}-{vals[-1]:g} ({len(vals)} points, {p.mixing_basis} mixing) "
                f"at T = {T:.2f} K")
            res = calc_path(system, [T] * len(vals), [{e: float(x) for e, x in zip(els, r)} for r in Xs], "F(B)", vals,
                            p.solver, P=P, path=path, extra_meta=extra, progress=progress, cancelled=cancelled, log=log)
            res.meta["conditions"]["T"] = T
            return res
        from ..core.mapping import MapAxis, MapSpec
        from ..core.ocmap import calc_grid_map
        T0, T1 = units.t_to_K(p.T_start, p.T_unit), units.t_to_K(p.T_stop, p.T_unit)
        spec = MapSpec(x=MapAxis(variable="F(B)", start=p.f_start, stop=p.f_stop, step=p.f_step),
                       y=MapAxis(variable="T", start=T0, stop=T1, step=10.0), T=T0, P=P, X={}, path=path)
        log(f"material to material diagram: f(B) {p.f_start:g}-{p.f_stop:g} x T {T0:.1f}-{T1:.1f} K "
            f"({p.mixing_basis} mixing)")
        res = calc_grid_map(system, spec, p.grid, engine=p.engine, progress=progress, cancelled=cancelled, log=log)
        res.meta.update(extra)
        return res


class MaterialToMaterialPlotParams(BaseModel):
    one_axis: PlotParams = Field(default_factory=PlotParams)
    diagram: MapPlotParams = Field(default_factory=MapPlotParams)


@register_activity
class MaterialToMaterialPlotRenderer(Activity):
    """Plot Renderer of the Material to Material Calculator: one-axis plots or the f x T diagram, by result kind."""
    type_id = "mat2mat_plot"
    title = "Plot Renderer"
    Params = MaterialToMaterialPlotParams
    accepts = ("mat2mat",)
    computes = False
    renderer = "plot"
    result_kinds = ("step", "map")

    @classmethod
    def draw(cls, fig, result, params: dict):
        p = MaterialToMaterialPlotParams(**params)
        if result.kind == "map":
            return draw_map(fig, result, p.diagram)
        return draw(fig, result, p.one_axis)
