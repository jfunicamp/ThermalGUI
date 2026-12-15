"""Engine-agnostic point equilibria (Claude 2026-12-06): one (T, X) -> one labelled point.

Used by the OpenCalphad phase-diagram grid (core/ocmap.py) and the Scheil calculator (core/scheil.py).
  engine "opencalphad": OCSession (core/oc_engine.py), fast (~15-80 ms per point in ternaries);
  engine "pycalphad":   robust or plain pycalphad equilibrium, one point per call (slow, but independent of OC).
A point is the dict of calc._Collector.make_point: {"valid", "NP": {label: amount}, "X": {label: array},
"MU": array, "props": {...}}. Labels follow pcgui.core.labelling (B2_BCC vs BCC_A2, #1/#2 for miscibility gaps,
numbered by composition at this point only: no branch tracking between points).
"""
from __future__ import annotations

from collections import Counter
from typing import Optional

import numpy as np

from .calc import Conditions, SolverOptions, _Collector, _eq_functions, _flatten, _pyc_conditions
from .system import SystemSpec, active_phases, load_database


X_MIN_OC = 1e-8      # smallest mole fraction sent to OpenCalphad


class _PointCollector(_Collector):
    """No branch tracking: every point is labelled on its own (grid points have no natural order)."""

    def _track(self, names, xs):
        return names


class PointSolver:
    def __init__(self, system: SystemSpec, opts: SolverOptions, P: float = 101325.0, basin: Optional[bool] = None):
        if not system.tdb_path:
            raise ValueError("no database selected")
        self.system, self.opts, self.P = system, opts, float(P)
        self.db = load_database(system.tdb_path)
        self.comps = system.components()
        self.phases = active_phases(self.db, system)
        if not self.phases:
            raise ValueError("no phases selected / compatible with the elements")
        self.components = [str(c) for c in sorted(self.comps) if str(c) != "VA"]
        self.col = _PointCollector(self.db, self.comps, self.components)
        self.engine = opts.engine
        self.n_calls = 0
        self.errors: Counter = Counter()      # unexpected exceptions in solve() (type: message) -> count
        if self.engine == "opencalphad":
            from . import oc_engine
            ok, info = oc_engine.available()
            if not ok:
                raise RuntimeError(info)
            self._oc = oc_engine
            self.info = f"OpenCalphad ({info})"
            self._sess = oc_engine.OCSession(system.tdb_path, self.components, self.phases,
                                             basin=True if basin is None else bool(basin))
            self._sess._load()      # database conversion/loading errors surface here, not as non-converged points
        else:
            self._eq = _eq_functions(opts)
            self.info = "pycalphad"

    def liquid_labels(self, labels) -> list[str]:
        return [l for l in labels if "LIQ" in l.split("#")[0].upper()]

    def solve(self, T: float, X: dict, seed: Optional[dict] = None) -> dict:
        """X: mole fractions of the independent elements (the balance element is 1 - sum). -> point dict.
        seed: a point of this solver (OpenCalphad) to start from without the grid minimiser (continuation); returns
        the NaN point when that fails or the seed has no OpenCalphad state."""
        self.n_calls += 1
        X = {k: float(v) for k, v in X.items() if k in self.components}
        full = dict(X)
        dep = [c for c in self.components if c not in full]
        if len(dep) == 1:
            full[dep[0]] = 1.0 - sum(full.values())
        if any(x < -1e-12 for x in full.values()) or abs(sum(full.values()) - 1.0) > 1e-9:
            return self.col.nan_point()
        target = {k: max(0.0, v) for k, v in full.items()}
        if self.engine == "opencalphad" and min(target.values()) < X_MIN_OC:
            # OC fails on a zero amount ("one component without condition") and every failure costs a chain of retries
            # with database reloads: pure-element edges of a grid become a trace X_MIN_OC (as Thermo-Calc does)
            target = {k: max(v, X_MIN_OC) for k, v in target.items()}
            s = sum(target.values())
            target = {k: v / s for k, v in target.items()}
        try:
            if seed is not None:
                if self.engine != "opencalphad" or not seed.get("_oc"):
                    return self.col.nan_point()
                r = self._sess.solve_from(float(T), target, self.P, seed["_oc"])
                if r is None:
                    return self.col.nan_point()
                fl = _oc_flatten(r, self.col.lab.layout, self.components)
            elif self.engine == "opencalphad":
                r = self._sess.solve(float(T), target, self.P)
                if r is None:
                    return self.col.nan_point()
                fl = _oc_flatten(r, self.col.lab.layout, self.components)
            else:
                cond = Conditions(T=float(T), P=self.P, X={k: v for k, v in target.items() if k != self.components[-1]})
                r = self._eq(self.db, self.comps, self.phases, _pyc_conditions(cond))
                fl = _flatten(r)
            pt = self.col.make_point(*fl, 0, keep_site=True, target=target)
            if pt.get("valid"):   # the temperature actually solved (OpenCalphad may retry at T +- 0.05 K)
                Tr = r.get("T", np.nan) if self.engine == "opencalphad" else T
                pt["T"] = float(Tr)   # NaN when OpenCalphad could not report it (unknown, not assumed)
                if self.engine == "opencalphad":
                    pt["_oc"] = r     # OpenCalphad state: seed for a continuation from this point
            return pt
        except Exception as e:  # noqa: BLE001  (a failed point is NaN, never fatal; the error is kept for the log)
            self.errors[f"{type(e).__name__}: {str(e)[:120]}"] += 1
            return self.col.nan_point()

    def error_summary(self) -> str:
        """the unexpected exceptions of solve(), most frequent first ('' when none)"""
        return "; ".join(f"{m} (x{n})" for m, n in self.errors.most_common(3))


def _oc_flatten(r: dict, layout, components):
    """One OCSession.solve() result -> (ph, NP, X, Y, MU, props) for one point (same layout as oc_engine.points)."""
    phs = r["phases"]
    nv = max(1, len(phs))
    dof = 1
    lays = []
    for p in phs:
        try:
            sl, off = layout(p["name"])
        except Exception:  # noqa: BLE001
            sl, off = None, None
        lays.append(sl)
        if off is not None:
            dof = max(dof, int(off[-1]))
    ph = np.full((1, nv), "", dtype=object)
    NP = np.full((1, nv), np.nan); Xa = np.full((1, nv, len(components)), np.nan)
    Y = np.full((1, nv, dof), np.nan)
    MU = np.array([[r["MU"].get(c, np.nan) for c in components]])
    props = {k: np.array([r.get(k, np.nan)]) for k in ("GM", "HM", "SM")}
    for k, p in enumerate(phs):
        ph[0, k] = p["name"]; NP[0, k] = p["amount"]
        Xa[0, k] = [p["x"].get(c, 0.0) for c in components]
        sl = lays[k]
        if sl is None:
            continue
        yv = []
        for j, species in enumerate(sl):
            src = p["subl"][j] if j < len(p["subl"]) else {}
            yv += [src.get(str(s).upper(), 0.0) for s in species]
        Y[0, k, :len(yv)] = yv
    return ph, NP, Xa, Y, MU, props
