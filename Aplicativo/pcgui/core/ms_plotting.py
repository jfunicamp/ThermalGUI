"""Plots and tables of Ms results (Result.kind == "ms"), Claude 2026-12-12, Qt-free."""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

QUANTITIES_MS = {"driving_force": "Driving force dG(T) = G(product) - G(parent) with T0 and Ms",
                 "models": "Ms of every model (bar chart)"}


class MsPlotParams(BaseModel):
    quantity: Literal["driving_force", "models"] = "driving_force"
    T_unit: Literal["°C", "K"] = "°C"
    empirical_lines: bool = Field(True, description="mark the Ms of the empirical equations on the driving-force plot")
    swap_axes: bool = Field(False, description="exchange the horizontal and vertical axes")
    font_size: float = 9.0
    grid: bool = True
    title: str = ""


def _t(v, p):
    return v - 273.15 if p.T_unit == "°C" else v


def draw_ms(fig, result, p: MsPlotParams):
    from .scheil_plotting import swap_axes
    fig.clear()
    ax = fig.add_subplot(111)
    m = result.meta
    rows = [r for r in m.get("models", []) if r.get("Ms_K") is not None]
    if p.quantity == "models":
        if not rows:
            ax.text(0.5, 0.5, "no model gave an Ms", ha="center", va="center", transform=ax.transAxes)
        names = [r["model"] for r in rows]
        vals = [_t(r["Ms_K"], p) for r in rows]
        cols = ["C3" if r["family"] == "thermodynamic" else ("C0" if r["family"] == "steel" else "C2") for r in rows]
        if p.swap_axes:
            ax.bar(range(len(vals)), vals, color=cols)
            ax.set_xticks(range(len(vals))); ax.set_xticklabels(names, rotation=60, ha="right", fontsize=p.font_size - 1)
            ax.set_ylabel(f"Ms ({p.T_unit})", fontsize=p.font_size)
        else:
            ax.barh(range(len(vals)), vals, color=cols)
            ax.set_yticks(range(len(vals))); ax.set_yticklabels(names, fontsize=p.font_size - 1)
            ax.set_xlabel(f"Ms ({p.T_unit})", fontsize=p.font_size)
            ax.invert_yaxis()
            for i, v in enumerate(vals):
                ax.text(v, i, f" {v:.0f}", va="center", fontsize=p.font_size - 1)
        title = "Ms by model (red: thermodynamic, blue: steels, green: beta-Ti)"
    else:
        ds = result.dataset
        T = ds["T"].values.astype(float)
        dG = ds["dG"].values.astype(float)
        if not np.isfinite(dG).any():
            ax.text(0.5, 0.5, "no thermodynamic model selected (T0 / Ghosh-Olson):\nuse the bar chart",
                    ha="center", va="center", transform=ax.transAxes)
        else:
            ax.plot(_t(T, p), dG / 1000.0, color="C0", lw=1.6, label=f"G({m['product']}) - G({m['parent']})")
            ax.axhline(0.0, color="0.5", lw=0.8)
            if m.get("dG_crit"):
                ax.axhline(-m["dG_crit"] / 1000.0, color="C3", lw=1.0, ls="--",
                           label=f"Ghosh-Olson critical value ({-m['dG_crit']:.0f} J/mol)")
            for r in m.get("models", []):
                if r.get("Ms_K") is None:
                    continue
                if r["key"] == "t0":
                    ax.axvline(_t(r["Ms_K"], p), color="k", lw=1.0, label=f"T0 = {_t(r['Ms_K'], p):.0f} {p.T_unit}")
                elif r["key"] == "ghosh_olson":
                    ax.axvline(_t(r["Ms_K"], p), color="C3", lw=1.2, label=f"Ms (Ghosh-Olson) = {_t(r['Ms_K'], p):.0f} {p.T_unit}")
            if p.empirical_lines:
                for i, r in enumerate([r for r in rows if r["family"] != "thermodynamic"]):
                    ax.axvline(_t(r["Ms_K"], p), color=f"C{(i + 4) % 10}", lw=0.9, ls=":",
                               label=f"{r['model']}: {_t(r['Ms_K'], p):.0f}")
            ax.set_xlabel(f"Temperature ({p.T_unit})", fontsize=p.font_size)
            ax.set_ylabel("dG (kJ/mol)", fontsize=p.font_size)
            ax.legend(fontsize=p.font_size - 2, loc="best")
            if p.swap_axes:
                swap_axes(ax)
        title = QUANTITIES_MS["driving_force"]
    ax.tick_params(labelsize=p.font_size)
    if p.grid:
        ax.grid(alpha=0.3)
    ax.set_title(p.title or title, fontsize=p.font_size + 1)
    fig.tight_layout()
    return ax


def ms_blocks(result, digits: int = 6):
    m = result.meta
    f = lambda v: "" if v is None else f"{v:.{digits}g}"   # noqa: E731
    rows = [[r["model"], f(r["Ms_K"]), f(None if r["Ms_K"] is None else r["Ms_K"] - 273.15), r["family"], r["scope"],
             r["error"], "; ".join(r["warnings"]), r["ref"]] for r in m.get("models", [])]
    out = [("Martensite start temperature", ["model", "Ms (K)", "Ms (°C)", "family", "scope", "typical error",
                                             "warnings", "reference"], rows)]
    comp = [[e, f(v)] for e, v in sorted(m.get("wt", {}).items())]
    comp += [[f"x({e})", f(v)] for e, v in sorted(m.get("X", {}).items())]
    out.append(("Composition (wt.%; database elements also in mole fraction)", ["element", "value"], comp))
    if m.get("dG_crit"):
        out.append(("Ghosh-Olson", ["quantity", "value"], [["critical driving force -dG (J/mol)", f(m["dG_crit"])],
                                                            ["parent -> product", f"{m['parent']} -> {m['product']}"]]))
    return out
