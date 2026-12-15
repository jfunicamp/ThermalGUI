"""Plots of Scheil results (Result.kind == "scheil") on a matplotlib Figure (Qt-free), Claude 2026-12-06."""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .scheil import mass_fractions

QUANTITIES = {
    "T_vs_solid": "Temperature vs fraction of solid",
    "phase_amounts": "Amount of each solid phase vs temperature",
    "liquid_composition": "Composition of the liquid vs temperature",
    "liquid_composition_fs": "Composition of the liquid vs fraction of solid",
    "solid_composition": "Composition of the solid formed (one phase) vs fraction of solid",
    "element_in_solids": "One element in every solid formed vs fraction of solid",
    "liquid_fraction": "Fraction of liquid vs temperature",
}


class ScheilPlotParams(BaseModel):
    quantity: Literal["T_vs_solid", "phase_amounts", "liquid_composition", "liquid_composition_fs",
                      "solid_composition", "element_in_solids", "liquid_fraction"] = "T_vs_solid"
    basis: Literal["mole", "mass"] = Field("mole", description="phase amounts and compositions per mole or per mass")
    T_unit: Literal["°C", "K"] = "°C"
    percent: bool = Field(False, description="fractions and compositions in %")
    equilibrium: bool = Field(True, description="show the equilibrium (lever-rule) curve when calculated")
    phase: str = ""
    element: str = ""
    phases: list[str] = Field(default_factory=list)
    line_width: float = 1.6
    font_size: float = 9.0
    log_y: bool = False
    auto_limits: bool = True
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    legend: bool = True
    grid: bool = True
    title: str = ""
    swap_axes: bool = Field(False, description="exchange the horizontal and vertical axes")


def swap_axes(ax):
    """exchange x and y of every line of `ax` and the axis labels (Claude 2026-12-12)"""
    for ln in ax.get_lines():
        x, y = ln.get_xdata(), ln.get_ydata()
        ln.set_xdata(y); ln.set_ydata(x)
    xl, yl = ax.get_xlabel(), ax.get_ylabel()
    ax.set_xlabel(yl); ax.set_ylabel(xl)
    ax.relim(); ax.autoscale_view()


def _T(a, p):
    a = np.asarray(a, float)
    return a - 273.15 if p.T_unit == "°C" else a


def _solid_fraction(result, p, eq=False):
    ds = result.dataset
    if not eq:
        fs = ds.fs.values
        if p.basis == "mass":
            # mass of the remaining liquid / total mass (solids with their mean composition so far); label 0 = liquid
            wf = mass_fractions(result, ds.NP.values, _cumulative_composition(result))
            fs = 1.0 - wf[:, 0]
        return fs
    fs = ds.eq_fs.values
    return fs


def _cumulative_composition(result):
    """mean composition of every label up to each step (liquid: current composition)."""
    ds = result.dataset
    X = ds.X.values.copy()
    dNP = ds.dNP.values
    n, L, C = X.shape
    out = np.full_like(X, np.nan)
    acc = np.zeros((L, C)); tot = np.zeros(L)
    for i in range(n):
        for k in range(1, L):
            if dNP[i, k] > 0 and np.all(np.isfinite(X[i, k])):
                acc[k] += dNP[i, k] * X[i, k]; tot[k] += dNP[i, k]
            if tot[k] > 0:
                out[i, k] = acc[k] / tot[k]
        out[i, 0] = X[i, 0] if np.all(np.isfinite(X[i, 0])) else (out[i - 1, 0] if i else np.nan)
    return out


def _eq_amounts(result, p):
    """equilibrium amounts [eq, label] in the plot basis, or None when the mass basis cannot be computed (results
    calculated before the equilibrium phase compositions were stored)"""
    ds = result.dataset
    if p.basis != "mass":
        return ds.eq_NP.values
    if "eq_X" not in ds:
        return None
    return mass_fractions(result, ds.eq_NP.values, ds.eq_X.values)


def _eq_solid_fraction(result, p):
    a = _eq_amounts(result, p)
    if a is None:
        return None
    liq = [k for k, l in enumerate(result.dataset.label.values) if "LIQ" in str(l).split("#")[0].upper()]
    return 1.0 - np.sum(a[:, liq], axis=1)        # NaN (unknown mass) stays NaN: a gap, never "100 % solid"


def _labels(result, p):
    labs = [str(l) for l in result.dataset.label.values]
    return [l for l in labs if not p.phases or l in p.phases]


def draw_scheil(fig, result, p: ScheilPlotParams):
    fig.clear()
    ax = fig.add_subplot(111)
    ds, m = result.dataset, result.meta
    sc = 100.0 if p.percent else 1.0
    q = p.quantity
    comps = [str(c) for c in ds.component.values]
    liq = m.get("liquid", str(ds.label.values[0]))
    unit_f = " (%)" if p.percent else ""
    basis = "mass" if p.basis == "mass" else "mole"
    T = _T(ds["T"].values, p)
    Tl = f"Temperature ({p.T_unit})"
    note = ""
    if q in ("T_vs_solid", "liquid_fraction"):
        fs = _solid_fraction(result, p)
        y = (1.0 - fs) if q == "liquid_fraction" else fs
        if q == "T_vs_solid":
            ax.plot(fs * sc, T, color="C0", lw=p.line_width, label="Scheil")
        else:
            ax.plot(T, y * sc, color="C0", lw=p.line_width, label="Scheil")
        if p.equilibrium and ds.sizes.get("eq", 0):
            fe = _eq_solid_fraction(result, p)
            Te = _T(ds.eq_T.values, p)
            if fe is None:
                note = "equilibrium curve not shown in mass basis (recalculate to store its phase compositions)"
            elif q == "T_vs_solid":
                ax.plot(fe * sc, Te, color="C3", lw=p.line_width, ls="--", label="Equilibrium")
            else:
                ax.plot(Te, (1 - fe) * sc, color="C3", lw=p.line_width, ls="--", label="Equilibrium")
        if q == "T_vs_solid":
            ax.set_xlabel(f"{basis.capitalize()} fraction of solid{unit_f}", fontsize=p.font_size); ax.set_ylabel(Tl, fontsize=p.font_size)
        else:
            ax.set_xlabel(Tl, fontsize=p.font_size); ax.set_ylabel(f"{basis.capitalize()} fraction of liquid{unit_f}", fontsize=p.font_size)
    elif q == "phase_amounts":
        amounts = ds.NP.values
        if p.basis == "mass":
            amounts = mass_fractions(result, amounts, _cumulative_composition(result))
        for k, l in enumerate([str(x) for x in ds.label.values]):
            if l not in _labels(result, p):
                continue
            y = amounts[:, k]
            if np.nanmax(np.nan_to_num(y)) <= 0:
                continue
            ax.plot(T, y * sc, lw=p.line_width, label=l, color=f"C{k % 10}")
        if p.equilibrium and ds.sizes.get("eq", 0):
            Te = _T(ds.eq_T.values, p)
            ea = _eq_amounts(result, p)
            if ea is None:
                note = "equilibrium curves not shown in mass basis (recalculate to store their phase compositions)"
            else:
                for k, l in enumerate([str(x) for x in ds.label.values]):
                    if l in _labels(result, p) and np.nanmax(np.nan_to_num(ea[:, k])) > 0:
                        ax.plot(Te, ea[:, k] * sc, lw=p.line_width * 0.7, ls="--", color=f"C{k % 10}")
        ax.set_xlabel(Tl, fontsize=p.font_size)
        ax.set_ylabel(f"Amount of phase ({basis} fraction{', %' if p.percent else ''}); dashed: equilibrium", fontsize=p.font_size)
    elif q in ("liquid_composition", "liquid_composition_fs"):
        k = [str(x) for x in ds.label.values].index(liq)
        X = ds.X.values[:, k, :]
        if p.basis == "mass":
            X = _mass_comp(result, X)
        xv = T if q == "liquid_composition" else _solid_fraction(result, p) * sc
        for c, el in enumerate(comps):
            ax.plot(xv, X[:, c] * sc, lw=p.line_width, label=el, color=f"C{c % 10}")
        ax.set_xlabel(Tl if q == "liquid_composition" else f"{basis.capitalize()} fraction of solid{unit_f}", fontsize=p.font_size)
        ax.set_ylabel(f"Composition of {liq} ({basis} fraction{', %' if p.percent else ''})", fontsize=p.font_size)
    elif q == "solid_composition":
        labs = [str(x) for x in ds.label.values]
        ph = p.phase if p.phase in labs else next((l for l in labs if l != liq), liq)
        k = labs.index(ph)
        X = ds.X.values[:, k, :].copy()
        X[ds.dNP.values[:, k] <= 0] = np.nan
        if p.basis == "mass":
            X = _mass_comp(result, X)
        fs = _solid_fraction(result, p) * sc
        for c, el in enumerate(comps):
            ax.plot(fs, X[:, c] * sc, lw=p.line_width, label=el, color=f"C{c % 10}", marker=".", ms=2)
        ax.set_xlabel(f"{basis.capitalize()} fraction of solid{unit_f}", fontsize=p.font_size)
        ax.set_ylabel(f"Composition of {ph} formed ({basis} fraction{', %' if p.percent else ''})", fontsize=p.font_size)
    elif q == "element_in_solids":
        el = p.element if p.element in comps else comps[0]
        c = comps.index(el)
        fs = _solid_fraction(result, p) * sc
        for k, l in enumerate([str(x) for x in ds.label.values]):
            if l == liq or l not in _labels(result, p):
                continue
            X = ds.X.values[:, k, :].copy()
            X[ds.dNP.values[:, k] <= 0] = np.nan
            if p.basis == "mass":
                X = _mass_comp(result, X)
            if np.all(np.isnan(X[:, c])):
                continue
            ax.plot(fs, X[:, c] * sc, lw=p.line_width, label=l, color=f"C{k % 10}", marker=".", ms=2)
        ax.set_xlabel(f"{basis.capitalize()} fraction of solid{unit_f}", fontsize=p.font_size)
        ax.set_ylabel(f"{el} in the solid formed ({basis} fraction{', %' if p.percent else ''})", fontsize=p.font_size)
    if p.swap_axes:
        swap_axes(ax)
    if p.log_y:      # the quantity axis (vertical, or horizontal when the axes are swapped)
        (ax.set_xscale if p.swap_axes else ax.set_yscale)("log")
    if not p.auto_limits:
        ax.set_xlim(p.x_min, p.x_max); ax.set_ylim(p.y_min, p.y_max)
    ax.tick_params(labelsize=p.font_size)
    if p.grid:
        ax.grid(alpha=0.3)
    if p.legend and ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=p.font_size - 1, loc="best")
    if note:
        ax.text(0.01, 0.01, note, transform=ax.transAxes, fontsize=p.font_size - 1, color="C3", va="bottom")
    TL = m.get("T_liquidus"); TE = m.get("T_end")
    sub = ""
    if TL is not None and TE is not None:
        sub = f"  (liquidus {_T(TL, p):.1f}, Scheil end {_T(TE, p):.1f} {p.T_unit})"
    ax.set_title(p.title or (QUANTITIES[q] + sub), fontsize=p.font_size + 1)
    fig.tight_layout()
    return ax


def _mass_comp(result, X):
    """mole fractions [n, comp] -> mass fractions"""
    m = result.meta.get("masses") or {}
    comps = [str(c) for c in result.dataset.component.values]
    w = np.array([m.get(c, np.nan) for c in comps])
    mass = np.where(np.isfinite(X), X * w, np.nan)       # a missing element mass gives NaN, never a silent drop
    return mass / np.sum(mass, axis=-1, keepdims=True)
