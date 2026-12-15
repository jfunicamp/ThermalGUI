"""Scheil-Gulliver solidification (Thermo-Calc 'Scheil Calculator'), Claude 2026-12-06. Engine-agnostic (OpenCalphad
by default, pycalphad optional) through core/point_solver.py.

Classic Scheil: no diffusion in the solids, complete mixing in the liquid, local equilibrium at the interface.
  1. the liquidus is found by stepping down from the start temperature and bisecting to 0.05 K;
  2. from there T decreases by `step`; at each T the remaining liquid (composition x_L) is equilibrated: its liquid
     fraction f_loc gives f_L <- f_L * f_loc, the solids formed are added to the cumulative amounts and x_L becomes the
     new liquid composition;
  3. a step that fails is retried with half the step (up to 4 times);
  4. it stops when f_L < `liquid_fraction_stop`, when T < `T_min`, or when the liquid disappears within one step (the
     remaining liquid then solidifies at that temperature into the solids of that equilibrium, e.g. a eutectic).
Optionally the equilibrium (lever-rule) solidification of the same alloy is calculated for comparison.

Result.kind == "scheil". Dataset (point = Scheil step):
  T[point] (K), fs[point] (mole fraction solid), NP[point, label] cumulative amount of every solid formed so far and of
  the remaining liquid (label of the liquid phase), dNP[point, label] amount formed in the step, X[point, label,
  component] composition of the liquid and of the solids formed in the step (NaN when none formed);
  eq_T[eq], eq_fs[eq], eq_NP[eq, label], eq_X[eq, label, component]: equilibrium solidification (when requested).
With a liquid miscibility gap the liquid composition stored is that of all the liquid together.
meta: liquid label, T_liquidus, T_end, end reason, element masses (for mass-based plots).
"""
from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
import xarray as xr
from pydantic import BaseModel, Field

from .calc import Cancelled, SolverOptions
from .point_solver import PointSolver
from .result import Result
from .system import SystemSpec, element_masses, file_fingerprint


class ScheilOptions(BaseModel):
    T_start: float = Field(2500.0, description="start temperature (K): the alloy must be fully liquid")
    step: float = Field(1.0, gt=0, description="temperature step (K)")
    liquid_fraction_stop: float = Field(0.01, ge=0, lt=1, description="stop when the liquid fraction falls below this")
    T_min: float = Field(300.0, gt=0, description="lowest temperature (K)")
    equilibrium_curve: bool = Field(True, description="also calculate the equilibrium (lever-rule) solidification")
    equilibrium_step: float = Field(5.0, gt=0, description="largest temperature step of the equilibrium curve (K)")
    basin: bool = Field(True, description="OpenCalphad basin search at every step (robust; slower)")


def _liquid(solver: PointSolver, pt) -> tuple[float, str | None]:
    labs = solver.liquid_labels(pt["NP"])
    if not labs:
        return 0.0, None
    lab = max(labs, key=lambda l: pt["NP"][l])
    return float(sum(pt["NP"][l] for l in labs)), lab


def _liquid_comp(solver: PointSolver, pt) -> np.ndarray:
    """composition of all the liquid together (amount-weighted over the liquid composition sets): with a liquid
    miscibility gap the remaining liquid keeps the solute of every liquid (complete mixing of the remaining liquid;
    the next equilibrium splits it again)"""
    labs = [l for l in solver.liquid_labels(pt["NP"]) if pt["NP"][l] > 0]
    n = np.array([pt["NP"][l] for l in labs], float)
    X = np.array([np.asarray(pt["X"][l], float) for l in labs])
    return (n[:, None] * X).sum(0) / n.sum()


def _comp(solver: PointSolver, x) -> dict:
    return {c: float(v) for c, v in zip(solver.components, x)}


def calc_scheil(system: SystemSpec, X0: dict, engine: str, opts: ScheilOptions, P: float = 101325.0,
                progress: Callable = lambda f, s: None, cancelled: Callable = lambda: False,
                log: Callable = lambda s: None) -> Result:
    t0 = time.time()
    solver = PointSolver(system, SolverOptions(engine=engine, robust=True, escape=True), P=P, basin=opts.basin)
    comps = solver.components
    dep = [c for c in comps if c not in X0]
    if len(dep) != 1:
        raise ValueError("the composition must give every element except one (the balance)")
    log(f"Scheil ({solver.info}): X = {X0}, balance {dep[0]}, step {opts.step:g} K, "
        f"stop at liquid fraction {opts.liquid_fraction_stop:g}")
    warn: list[str] = []
    # ---- liquidus
    T = float(opts.T_start)
    pt = solver.solve(T, X0)
    fl, liq = _liquid(solver, pt)
    def diag():
        return f" (solver errors: {solver.error_summary()})" if solver.error_summary() else ""
    if not pt["valid"]:
        raise RuntimeError(f"the equilibrium at the start temperature ({T:g} K) did not converge" + diag())
    if liq is None:
        raise RuntimeError(f"no liquid at the start temperature {T:g} K: raise the start temperature or select the "
                           "liquid phase in the System Definer")
    if fl < 1.0 - 1e-6:
        raise RuntimeError(f"the alloy is not fully liquid at the start temperature {T:g} K (liquid fraction "
                           f"{fl:.4f}): raise the start temperature")
    else:
        coarse = max(5.0, 10.0 * opts.step)
        hi = cur = T          # hi: highest temperature known (valid equilibrium) to be fully liquid
        while True:
            if cancelled():
                raise Cancelled()
            lo = max(cur - coarse, opts.T_min)        # the minimum temperature itself is sampled too
            p2 = solver.solve(lo, X0)
            f2, _ = _liquid(solver, p2)
            progress(0.02, f"searching the liquidus: {lo:.1f} K")
            if p2["valid"] and f2 < 1.0 - 1e-9:
                break
            if p2["valid"]:
                hi = lo
            if lo <= opts.T_min:
                if not p2["valid"]:
                    raise RuntimeError(f"liquidus not found: the equilibrium at the minimum temperature ({lo:g} K) "
                                       "did not converge" + diag())
                raise RuntimeError("no solid formed above the minimum temperature")
            cur = lo
        while hi - lo > 0.05:
            m = 0.5 * (hi + lo)
            pm = solver.solve(m, X0)
            if not pm["valid"]:              # a failed equilibrium says nothing: stop with the current bracket
                warn.append(f"the liquidus is only bracketed to {lo:.2f}-{hi:.2f} K (failed equilibrium inside)")
                break
            fm, _ = _liquid(solver, pm)
            if fm < 1.0 - 1e-9:
                lo = m
            else:
                hi = m
        T_liq = hi
    log(f"liquidus {T_liq:.2f} K ({T_liq - 273.15:.2f} °C)")
    # ---- Scheil steps
    rows = []      # (T, f_L, {label: cumulative}, {label: formed in step}, {label: composition})
    cum: dict = {}
    f_L = 1.0
    xL = dict(X0)
    full0 = dict(X0); full0[dep[0]] = 1.0 - sum(X0.values())
    rows.append((T_liq, f_L, {}, {}, {liq: np.array([full0[c] for c in comps])}))
    T = T_liq
    reason = "liquid fraction limit"
    span = max(1.0, T_liq - opts.T_min)
    at_min = False                                     # True once the equilibrium at exactly T_min converged
    while True:
        if cancelled():
            raise Cancelled()
        if at_min:
            reason = "minimum temperature"
            break
        dT = opts.step
        if T - dT < opts.T_min:                       # the last step lands exactly on T_min
            dT = T - opts.T_min
        for attempt in range(5):
            Tn = T - dT
            if abs(Tn - opts.T_min) < 1e-9:           # land exactly on T_min (no round-off)
                Tn = opts.T_min
            p = solver.solve(Tn, xL)
            if Tn == opts.T_min and p["valid"] and not abs(p.get("T", Tn) - Tn) <= 1e-6:   # NaN: unknown, rejected
                p = dict(p, valid=False)              # the endpoint must be the equilibrium AT T_min, not a retry near it
            if p["valid"]:
                at_min = Tn == opts.T_min
                break
            if dT <= 1e-6:                            # T_min itself (or a point within 1e-6 K of it) does not converge
                break
            dT *= 0.5
        if not p["valid"]:
            if dT <= 1e-6:
                where = (f"at the minimum temperature ({opts.T_min:.2f} K)" if Tn == opts.T_min
                         else f"at {Tn:.6f} K (step reduced to {dT:.1e} K)")
                warn.append(f"the equilibrium of the remaining liquid did not converge {where}; Scheil stopped at {T:.4f} K")
            else:
                warn.append(f"the equilibrium of the remaining liquid did not converge below {T:.2f} K; Scheil stopped there")
            reason = "convergence failure"
            break
        f_loc, lab = _liquid(solver, p)
        solids = {l: n for l, n in p["NP"].items() if l not in solver.liquid_labels([l]) and n > 0}
        formed = {l: n * f_L for l, n in solids.items()}
        if lab is None or f_loc <= 1e-9:       # all remaining liquid solidified within this step
            tot = sum(solids.values()) or 1.0
            formed = {l: f_L * n / tot for l, n in solids.items()}
            for l, n in formed.items():
                cum[l] = cum.get(l, 0.0) + n
            rows.append((Tn, 0.0, dict(cum), {l: n for l, n in formed.items()}, {l: np.asarray(p["X"][l], float) for l in solids}))
            reason = "liquid exhausted (invariant)"
            T = Tn
            break
        for l, n in formed.items():
            cum[l] = cum.get(l, 0.0) + n
        f_L *= f_loc
        xLv = _liquid_comp(solver, p)                 # all the liquid, stored under the label of the first liquid
        xL = {c: float(xLv[k]) for k, c in enumerate(comps) if c != dep[0]}
        comp = {liq: xLv, **{l: np.asarray(p["X"][l], float) for l in solids}}
        rows.append((Tn, f_L, dict(cum), formed, comp))
        T = Tn
        progress(min(0.9, 0.05 + 0.85 * max(1.0 - f_L, (T_liq - T) / span)),
                 f"Scheil: T = {T - 273.15:.1f} °C, liquid {f_L:.4f}")
        if f_L < opts.liquid_fraction_stop:
            break
    log(f"Scheil: {len(rows)} steps, end at {T:.2f} K ({T - 273.15:.2f} °C), liquid {rows[-1][1]:.4g} ({reason})")
    # ---- equilibrium solidification
    eq_rows = []
    if opts.equilibrium_curve:
        # the step is at most equilibrium_step and about 1/100 of the Scheil freezing range (the equilibrium range is
        # narrower), so that a short equilibrium freezing range still gets a curve and not two or three points
        dTe = min(opts.equilibrium_step, max(0.2, (T_liq - T) / 100.0))
        Te = T_liq + dTe
        while Te > opts.T_min:
            if cancelled():
                raise Cancelled()
            pe = solver.solve(Te, X0)
            if pe["valid"]:
                fe, _ = _liquid(solver, pe)
                eq_rows.append((Te, fe, {l: n for l, n in pe["NP"].items()},
                                {l: np.asarray(x, float) for l, x in pe["X"].items()}))
                if fe <= 1e-9:
                    break
            Te -= dTe
            progress(0.95, f"equilibrium solidification: {Te - 273.15:.0f} °C")
        if eq_rows and eq_rows[-1][1] > 1e-9:
            warn.append("the equilibrium curve did not reach complete solidification")
    # ---- dataset
    labels = [liq] + sorted({l for r in rows for l in r[2]} | {l for r in rows for l in r[4]} - {liq})
    labels += sorted({l for r in eq_rows for l in r[2]} - set(labels))
    n, L, C = len(rows), len(labels), len(comps)
    NP = np.zeros((n, L)); dNP = np.zeros((n, L)); X = np.full((n, L, C), np.nan)
    for i, (Ti, fLi, cu, fo, cp) in enumerate(rows):
        NP[i, 0] = fLi
        for l, v in cu.items():
            NP[i, labels.index(l)] = v
        for l, v in fo.items():
            dNP[i, labels.index(l)] = v
        for l, v in cp.items():
            if l in labels:
                X[i, labels.index(l)] = v
    ne = len(eq_rows)
    eNP = np.zeros((ne, L)); eX = np.full((ne, L, C), np.nan)
    for i, (_, _, d, xd) in enumerate(eq_rows):
        for l, v in d.items():
            if l in labels:
                eNP[i, labels.index(l)] = v
        for l, x in xd.items():
            if l in labels:
                eX[i, labels.index(l)] = x
    ds = xr.Dataset(
        {"T": ("point", np.array([r[0] for r in rows], float)),
         "fs": ("point", 1.0 - np.array([r[1] for r in rows], float)),
         "NP": (("point", "label"), NP), "dNP": (("point", "label"), dNP),
         "X": (("point", "label", "component"), X),
         "eq_T": ("eq", np.array([r[0] for r in eq_rows], float)),
         "eq_fs": ("eq", 1.0 - np.array([r[1] for r in eq_rows], float)),
         "eq_NP": (("eq", "label"), eNP), "eq_X": (("eq", "label", "component"), eX)},
        coords={"point": np.arange(n), "label": labels, "component": comps})
    eq_sol = next((r[0] for r in eq_rows if r[1] <= 1e-9), None)
    meta = {"system": system.model_dump(), "tdb_fingerprint": file_fingerprint(system.tdb_path), "engine": engine,
            "X0": dict(X0), "balance": dep[0], "P": P, "options": opts.model_dump(), "liquid": liq,
            "T_liquidus": T_liq, "T_end": T, "end_reason": reason, "T_solidus_equilibrium": eq_sol,
            "masses": element_masses(solver.db), "phases": solver.phases}
    if solver.error_summary():
        warn.append("errors in the point solver: " + solver.error_summary())
    log(f"Scheil calculation done in {time.time() - t0:.1f} s ({solver.n_calls} equilibria)")
    progress(1.0, "done")
    return Result("scheil", ds, meta, warnings=warn)


def mass_fractions(result: Result, amounts: np.ndarray, X: np.ndarray) -> np.ndarray:
    """amounts[..., label] (moles of atoms) with compositions X[..., label, comp] -> mass fractions of each label."""
    m = result.meta.get("masses") or {}
    comps = [str(c) for c in result.dataset.component.values]
    w = np.array([m.get(c, math.nan) for c in comps])
    # absent phases (composition NaN) weigh 0; a missing element mass gives NaN instead of being dropped
    molar = np.sum(np.where(np.isfinite(X), X * w, 0.0), axis=-1)
    mass = amounts * molar
    tot = np.sum(mass, axis=-1, keepdims=True)          # a phase of unknown mass makes the row NaN
    return mass / np.where(tot > 0, tot, np.nan)
