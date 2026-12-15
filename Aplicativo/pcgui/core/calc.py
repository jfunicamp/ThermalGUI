"""Equilibrium calculations: single point and one-axis step (Thermo-Calc 'Equilibrium Calculator').

All inputs SI (K, Pa, mole fractions of the independent elements). Step calculations are chunked: bounded memory
(pycalphad builds the point grid for every temperature of a call) and progress/cancel points between chunks.
Chunks are assembled transactionally; points whose equilibrium did not converge are NaN (valid = False), never "zero".
"""
from __future__ import annotations

import functools
import math
import time
import traceback
from typing import Callable, Literal, Optional

import numpy as np
import xarray as xr
from pydantic import BaseModel, Field
from pycalphad import equilibrium as plain_equilibrium, variables as v

from . import memory
from .labelling import BranchTracker, Labeller, disambiguate
from .result import Result
from .robust import certified_equilibrium, robust_equilibrium
from .system import SystemSpec, active_phases, file_fingerprint, load_database

OUTPUTS = ["HM", "SM"]
MAX_POINTS = 5000


class Cancelled(Exception):
    pass


class Conditions(BaseModel):
    T: float = 1273.15                                      # K
    P: float = 101325.0                                     # Pa
    X: dict[str, float] = Field(default_factory=dict)       # mole fractions of the independent elements

    def validate_physical(self):
        if not (math.isfinite(self.T) and self.T > 0):
            raise ValueError("temperature must be a positive finite number")
        if not (math.isfinite(self.P) and self.P > 0):
            raise ValueError("pressure must be a positive finite number")
        for el, x in self.X.items():
            if not math.isfinite(x) or x < 0:
                raise ValueError(f"X({el}) must be a finite non-negative number")
        if sum(self.X.values()) > 1.0 + 1e-12:
            raise ValueError("the independent mole fractions must not sum to more than 1")


class StepAxis(BaseModel):
    variable: str = "T"                                     # 'T' or 'X(EL)'
    start: float = 1000.0
    stop: float = 2000.0
    step: float = 10.0

    def values(self) -> np.ndarray:
        """start, start+step, ... up to stop (stop included when it is within 1e-9 step of the grid)."""
        for name, val in (("start", self.start), ("stop", self.stop), ("step", self.step)):
            if not math.isfinite(val):
                raise ValueError(f"axis {name} must be finite")
        if self.step <= 0 or self.stop <= self.start:
            raise ValueError("axis: need start < stop and step > 0")
        n = int(math.floor((self.stop - self.start) / self.step + 1e-9)) + 1
        if n > MAX_POINTS:
            raise ValueError(f"axis: {n} points requested, the limit is {MAX_POINTS}")
        return self.start + self.step * np.arange(n)


class SolverOptions(BaseModel):
    # "opencalphad": OpenCalphad 7.004 + fixes (core/oc_engine.py), ~10-50x faster; pdens/robust/certified/chunk ignored
    # (default since 2026-12-06; projects saved without the field open with OpenCalphad)
    engine: Literal["opencalphad", "pycalphad"] = "opencalphad"
    pdens: int = 500
    robust: bool = True              # ordered sampler + second start (recommended for ordered phases)
    second_pdens: int = 2000
    escape: bool = True              # robust only: phase-drop escape from local minima (a phase hiding e.g. B2; ~3-5x slower)
    certified: bool = False          # driving-force certificate + re-solve (slow; per point)
    chunk: int = 10                  # axis points per pycalphad call
    # Claude 2026-12-13: driving force of every entered phase at every point (Thermo-Calc DG/DGM; both engines;
    # a minimisation per phase and point, several seconds per point)
    driving_forces: bool = False


def _pyc_conditions(cond: Conditions, axis_var: Optional[str] = None, axis_vals=None) -> dict:
    c = {v.T: cond.T, v.P: cond.P, v.N: 1}
    for el, x in cond.X.items():
        c[v.X(el)] = x
    if axis_var is not None:
        if axis_var == "T":
            c[v.T] = axis_vals
        elif axis_var.startswith("X(") and axis_var.endswith(")"):
            c[v.X(axis_var[2:-1])] = axis_vals
        else:
            raise ValueError(f"unsupported axis variable {axis_var}")
    return c


def _check_axis(cond: Conditions, axis: StepAxis, vals):
    if axis.variable == "T":
        if vals.min() <= 0:
            raise ValueError("temperature axis must stay above 0 K")
        return
    el = axis.variable[2:-1]
    others = sum(x for e, x in cond.X.items() if e != el)
    if vals.min() < 0 or vals.max() + others > 1.0 + 1e-12:
        raise ValueError(f"composition axis {axis.variable} leaves the composition triangle "
                         f"(min {vals.min():g}, max {vals.max():g}, other elements {others:g})")


def _eq_functions(opts: SolverOptions):
    if opts.robust:
        eq = functools.partial(robust_equilibrium, pdens=opts.pdens, second_pdens=opts.second_pdens,
                               escape=opts.escape, output=OUTPUTS)
    else:
        eq = lambda db, comps, phases, conds: plain_equilibrium(db, comps, phases, conds,
                                                                calc_opts={"pdens": opts.pdens}, output=OUTPUTS)
    return eq


def _certified(db, comps, phases, conds, opts: SolverOptions):
    return certified_equilibrium(db, comps, phases, conds,
                                 eq_fn=robust_equilibrium if opts.robust else plain_equilibrium,
                                 pdens=opts.pdens, second_pdens=opts.second_pdens, output=OUTPUTS,
                                 **({"escape": opts.escape} if opts.robust else {}))


def _flatten(r: xr.Dataset):
    """-> per-point arrays: phase[n,v], NP[n,v], X[n,v,c], Y[n,v,d], MU[n,c], props{name:[n]}."""
    cdims = [d for d in r.Phase.dims if d != "vertex"]
    nv = r.sizes["vertex"]
    ph = r.Phase.transpose(*cdims, "vertex").values.reshape(-1, nv)
    NP = r.NP.transpose(*cdims, "vertex").values.reshape(-1, nv)
    X = r.X.transpose(*cdims, "vertex", "component").values.reshape(ph.shape[0], nv, -1)
    Y = r.Y.transpose(*cdims, "vertex", "internal_dof").values.reshape(ph.shape[0], nv, -1)
    MU = r.MU.transpose(*cdims, "component").values.reshape(ph.shape[0], -1)
    props = {k: r[k].transpose(*cdims).values.reshape(-1) for k in ["GM"] + OUTPUTS if k in r}
    return ph, NP, X, Y, MU, props


class _Collector:
    """Builds labelled points; points are returned by make_point() and committed per chunk (transactional)."""

    def __init__(self, db, comps, components):
        self.lab = Labeller(db, comps)
        self.components = components
        self.points: list[dict] = []
        self.order: list[str] = []
        self.site: dict = {}
        self.keep_steps_site = False         # store site fractions of every point (step calculations)

    def make_point(self, ph, NP, X, Y, MU, props, i, keep_site=False, target: dict | None = None) -> dict:
        """target: requested mole fractions {element: x} (balance element included or not): mass balance check."""
        gm = props.get("GM", np.array([np.nan]))[i]
        if not np.isfinite(gm) or not np.all(np.isfinite(MU[i])):
            return self.nan_point()
        names, xs, nps, ys = [], [], [], []
        for k in range(ph.shape[1]):
            p = str(ph[i, k])
            if not p.strip() or not np.isfinite(NP[i, k]) or NP[i, k] <= 1e-10:
                continue
            sl, off = self.lab.layout(p)
            y = np.asarray(Y[i, k][:off[-1]], float)
            if y.size < off[-1] or not np.all(np.isfinite(y)) or np.any(y < -1e-8) or np.any(y > 1 + 1e-8) or any(
                    abs(y[off[j]:off[j + 1]].sum() - 1.0) > 1e-6 for j in range(len(sl))):
                return self.nan_point()
            xk = np.asarray(X[i, k], float)
            if np.any(xk < -1e-8) or np.any(xk > 1 + 1e-8):
                return self.nan_point()
            names.append(self.lab.label(p, Y[i, k])); xs.append(X[i, k]); nps.append(NP[i, k]); ys.append((p, Y[i, k]))
        if not names or abs(sum(nps) - 1.0) > 1e-4:
            return self.nan_point()
        xs_arr = np.array(xs, float)
        if not np.all(np.isfinite(xs_arr)):
            return self.nan_point()
        # degenerate duplicates: two composition sets with the same label and composition are one phase
        keep: list[int] = []
        for k in range(len(names)):
            dup = next((j for j in keep if names[j] == names[k] and ys[j][0] == ys[k][0]
                        and np.max(np.abs(xs_arr[j] - xs_arr[k])) < 1e-5), None)
            if dup is None:
                keep.append(k)
            else:
                nps[dup] += nps[k]
        if len(keep) < len(names):
            names = [names[k] for k in keep]; nps = [nps[k] for k in keep]; ys = [ys[k] for k in keep]
            xs_arr = xs_arr[keep]; xs = [xs[k] for k in keep]
        if target:
            bal = np.asarray(nps, float) @ xs_arr / max(sum(nps), 1e-300)
            idx = {c: j for j, c in enumerate(self.components)}
            full = dict(target)
            dep = [c for c in self.components if c not in full]
            if len(dep) == 1:
                full[dep[0]] = 1.0 - sum(full.values())
            if any(c in idx and abs(bal[idx[c]] - x) > 1e-4 for c, x in full.items()):
                return self.nan_point()
        names = self._track(disambiguate(names, xs_arr), xs_arr)
        pt = {"valid": True, "NP": {}, "X": {}, "MU": MU[i], "props": {k: float(a[i]) for k, a in props.items()},
              "site": {}}
        pt["raw"] = {}
        for n, x, f, (p, y) in zip(names, xs, nps, ys):
            pt["NP"][n] = pt["NP"].get(n, 0.0) + float(f)
            pt["X"][n] = x
            if n not in pt["raw"]:          # database phase and site fractions: phase properties (phase_props)
                pt["raw"][n] = (p, np.asarray(y, float))
            if keep_site:
                labels = self.lab.site_fraction_names(p)
                pt["site"][n] = {nm: float(val) for nm, val in zip(labels, y[:len(labels)])}
        return pt

    def _track(self, names: list[str], xs: np.ndarray) -> list[str]:
        if not hasattr(self, "_tracker"):
            self._tracker = BranchTracker()
        return self._tracker.track(names, xs)

    def nan_point(self) -> dict:
        return {"valid": False, "NP": {}, "X": {}, "MU": np.full(len(self.components), np.nan), "props": {}, "site": {}}

    def commit(self, pts: list[dict]):
        for pt in pts:
            for n in pt["NP"]:
                if n not in self.order:
                    self.order.append(n)
            if not self.keep_steps_site:
                self.site.update(pt.get("site", {}))
            self.points.append(pt)

    def dataset(self, axis_name: str, axis_vals) -> xr.Dataset:
        n, L, C = len(self.points), len(self.order), len(self.components)
        if n != len(axis_vals):
            raise RuntimeError(f"internal error: {n} points for {len(axis_vals)} axis values")
        NP = np.full((n, L), np.nan); X = np.full((n, L, C), np.nan); MU = np.full((n, C), np.nan)
        valid = np.zeros(n, bool)
        props = {k: np.full(n, np.nan) for k in ["GM"] + OUTPUTS}
        for i, pt in enumerate(self.points):
            if not pt["valid"]:
                continue
            valid[i] = True
            MU[i] = pt["MU"]
            for k, val in pt["props"].items():
                if k in props:                # 'T' (OC: temperature actually solved) is used by phase_props
                    props[k][i] = val
            for j, lab in enumerate(self.order):
                if lab in pt["NP"]:
                    NP[i, j] = pt["NP"][lab]; X[i, j] = pt["X"][lab]
                else:
                    NP[i, j] = 0.0
        ds = xr.Dataset(
            {"NP": (("point", "label"), NP), "X": (("point", "label", "component"), X),
             "MU": (("point", "component"), MU), "valid": (("point",), valid),
             **{k: (("point",), a) for k, a in props.items()}},
            coords={"point": np.asarray(axis_vals, float), "label": self.order, "component": self.components})
        ds["point"].attrs["name"] = axis_name
        if self.keep_steps_site:              # site fractions along the axis: Y[point, site], site = "label|Y(...)"
            keys: list = []
            for pt in self.points:
                for lab, vals in pt.get("site", {}).items():
                    for k in vals:
                        if f"{lab}|{k}" not in keys:
                            keys.append(f"{lab}|{k}")
            if keys:
                Y = np.full((n, len(keys)), np.nan)
                idx = {k: j for j, k in enumerate(keys)}
                for i, pt in enumerate(self.points):
                    for lab, vals in pt.get("site", {}).items():
                        for k, val in vals.items():
                            Y[i, idx[f"{lab}|{k}"]] = val
                ds["Y"] = (("point", "site"), Y)
                ds = ds.assign_coords(site=keys)
                ds["point"].attrs["name"] = axis_name
        return ds


def _setup(system: SystemSpec):
    if not system.tdb_path:
        raise ValueError("no database selected")
    db = load_database(system.tdb_path)
    comps = system.components()
    phases = active_phases(db, system)
    if not phases:
        raise ValueError("no phases selected / compatible with the elements")
    return db, comps, phases


def _meta(system, cond, opts, phases, **extra):
    from .system import element_masses
    try:
        masses = element_masses(load_database(system.tdb_path))
    except Exception:  # noqa: BLE001
        masses = {}
    return {"system": system.model_dump(), "tdb_fingerprint": file_fingerprint(system.tdb_path),
            "conditions": cond.model_dump(), "options": opts.model_dump(), "phases": phases, "masses": masses, **extra}


def _phase_properties(ds, col, db, comps, phases, T, P, opts, warnings, log,
                      progress=lambda f, s: None, cancelled=lambda: False):
    """Claude 2026-12-13: per-phase GM, HM, SM, CPM, TC, BMAGN, DOO (always) and the driving forces of all phases
    (option). A failure here never loses the equilibrium result: it becomes a warning."""
    from . import phase_props
    t0 = time.time()
    axis_name = ds.point.attrs.get("name")
    try:
        ds, w = phase_props.annotate(ds, col.points, db, comps, T, P, log)
        warnings.extend(w)
    except Exception as e:  # noqa: BLE001
        warnings.append(f"phase properties not computed: {e}")
    if getattr(opts, "driving_forces", False):
        log(f"driving forces of {len(phases)} phases at {ds.sizes['point']} point(s) ...")
        try:
            ds, w = phase_props.add_driving_forces(ds, col.points, db, comps, phases, T, P, progress, cancelled, log)
            warnings.extend(w)
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            warnings.append(f"driving forces not computed: {e}")
        log(f"driving forces done in {time.time() - t0:.1f} s")
    if axis_name is not None:
        ds["point"].attrs["name"] = axis_name
    return ds


def calc_single(system: SystemSpec, cond: Conditions, opts: SolverOptions,
                log: Callable[[str], None] = lambda s: None,
                cancelled: Callable[[], bool] = lambda: False) -> Result:
    cond.validate_physical()
    t0 = time.time()
    db, comps, phases = _setup(system)
    if cancelled():
        raise Cancelled()
    conds = _pyc_conditions(cond)
    meta = _meta(system, cond, opts, phases)
    if opts.engine == "opencalphad":
        return _calc_single_oc(system, cond, opts, db, comps, phases, meta, log, t0, cancelled)
    try:
        if opts.certified:
            log("certified equilibrium: driving-force check of every phase ...")
            r, rep = _certified(db, comps, phases, conds, opts)
            meta["certificate"] = rep
            log(f"certificate: {'OK' if rep['certified'] else 'NOT certified (' + rep.get('reason', '') + ')'}; "
                f"{rep['rounds']} re-solve(s)" + (f"; unchecked: {rep['unchecked']}" if rep.get("unchecked") else ""))
        else:
            r = _eq_functions(opts)(db, comps, phases, conds)
    except MemoryError as e:
        raise RuntimeError(f"out of memory in pycalphad ({e}; {memory.gb(memory.available_bytes())} free). "
                           "With many elements and phases use the OpenCalphad engine (Solver options -> Engine) "
                           "or lower pdens / second pdens") from e
    if cancelled():
        raise Cancelled()
    col = _Collector(db, comps, [str(c) for c in r.component.values])
    pt = col.make_point(*_flatten(r), 0, keep_site=True, target=dict(cond.X))
    if not pt["valid"]:
        raise RuntimeError("the equilibrium calculation did not converge (non-finite energy or mass balance error)")
    col.commit([pt])
    meta["site_fractions"] = col.site
    warnings: list[str] = []
    ds = _phase_properties(col.dataset("T", [cond.T]), col, db, comps, phases, [cond.T], cond.P, opts, warnings, log,
                           cancelled=cancelled)
    log(f"single equilibrium done in {time.time() - t0:.1f} s")
    return Result("single", ds, meta, warnings=warnings)


def _oc_ready(log):
    from . import oc_engine
    ok, info = oc_engine.available()
    if not ok:
        raise RuntimeError(info)
    log(f"engine: OpenCalphad ({info})")
    return oc_engine


def _calc_single_oc(system, cond, opts, db, comps, phases, meta, log, t0, cancelled=lambda: False) -> Result:
    oc_engine = _oc_ready(log)
    components = [str(c) for c in sorted(comps) if str(c) != "VA"]
    col = _Collector(db, comps, components)
    fl = oc_engine.points(system, db, comps, phases, col.lab.layout, [(cond.T, dict(cond.X))], P=cond.P)
    pt = col.make_point(*fl, 0, keep_site=True, target=dict(cond.X))
    if not pt["valid"]:
        raise RuntimeError("OpenCalphad did not converge at this point (try the pycalphad engine)")
    col.commit([pt])
    meta["site_fractions"] = col.site
    meta["engine"] = "opencalphad"
    warnings: list[str] = []
    ds = _phase_properties(col.dataset("T", [cond.T]), col, db, comps, phases, [cond.T], cond.P, opts, warnings, log,
                           cancelled=cancelled)
    log(f"single equilibrium (OpenCalphad) done in {time.time() - t0:.2f} s")
    return Result("single", ds, meta, warnings=warnings)


def _target(cond: Conditions, variable: str, value: float) -> dict:
    X = dict(cond.X)
    if variable.startswith("X("):
        X[variable[2:-1]] = value
    return X


def calc_step(system: SystemSpec, cond: Conditions, axis: StepAxis, opts: SolverOptions,
              progress: Callable[[float, str], None] = lambda f, s: None,
              cancelled: Callable[[], bool] = lambda: False,
              log: Callable[[str], None] = lambda s: None) -> Result:
    base = cond
    if axis.variable.startswith("X("):     # the axis element's base value is replaced along the axis
        base = cond.model_copy(update={"X": {e: x for e, x in cond.X.items() if e != axis.variable[2:-1]}})
    base.validate_physical()
    vals = axis.values()
    _check_axis(cond, axis, vals)
    t0 = time.time()
    db, comps, phases = _setup(system)
    meta = _meta(system, cond, opts, phases, axis=axis.model_dump())
    warnings: list[str] = []
    col = _Collector(db, comps, [str(c) for c in sorted(comps) if str(c) != "VA"])
    col.keep_steps_site = True
    if opts.engine == "opencalphad":
        oc_engine = _oc_ready(log)
        meta["engine"] = "opencalphad"
        for i, x in enumerate(vals):
            if cancelled():
                raise Cancelled()
            target = _target(cond, axis.variable, float(x))
            T = float(x) if axis.variable == "T" else cond.T
            try:
                fl = oc_engine.points(system, db, comps, phases, col.lab.layout, [(T, target)], P=cond.P)
                pt = col.make_point(*fl, 0, keep_site=True, target=target)
                if not pt["valid"]:
                    warnings.append(f"{axis.variable}={x:g}: OpenCalphad did not converge")
            except Exception as e:  # noqa: BLE001
                warnings.append(f"{axis.variable}={x:g}: {e}")
                pt = col.nan_point()
            col.commit([pt])
            if i % 5 == 4 or i == len(vals) - 1:
                progress(min(1.0, (i + 1) / len(vals)), f"{axis.variable} = {x:g}")
        ds = col.dataset(axis.variable, vals)
        if not bool(ds.valid.any()):
            raise RuntimeError("no point of the axis converged with OpenCalphad; see the event log")
        ds = _phase_properties(ds, col, db, comps, phases, vals if axis.variable == "T" else cond.T, cond.P, opts,
                               warnings, log, progress, cancelled)
        log(f"step calculation (OpenCalphad): {len(vals)} points ({int(ds.valid.sum())} valid) in {time.time() - t0:.1f} s")
        return Result("step", ds, meta, warnings=warnings)
    eq = _eq_functions(opts)
    # memory: pycalphad builds the grid for every temperature of a call, so the first point runs alone, its memory is
    # measured and the chunk is sized to fit in half of the free RAM (6 elements: ~4 GB per robust point)
    requested = 1 if opts.certified else max(1, int(opts.chunk))
    chunk, sized = 1, requested == 1
    start = 0
    while start < len(vals):
        if cancelled():
            raise Cancelled()
        part = vals[start:start + chunk]
        try:
            if opts.certified:
                r, rep = _certified(db, comps, phases, _pyc_conditions(cond, axis.variable, float(part[0])), opts)
                if not rep["certified"]:
                    warnings.append(f"{axis.variable}={part[0]:g}: not certified ({rep.get('reason', '')})")
            elif not sized:
                r, used = memory.measure(eq, db, comps, phases, _pyc_conditions(cond, axis.variable, part))
                chunk, sized = memory.chunk_for(used, requested), True
                log(f"memory: {memory.gb(used)} for one point, {memory.gb(memory.available_bytes())} free -> "
                    f"{chunk} point(s) per call" + (f" (requested {requested})" if chunk < requested else ""))
            else:
                r = eq(db, comps, phases, _pyc_conditions(cond, axis.variable, part))
            fl = _flatten(r)
            if fl[0].shape[0] != len(part):
                raise RuntimeError(f"pycalphad returned {fl[0].shape[0]} points for {len(part)} axis values")
            pts = [col.make_point(*fl, i, keep_site=True, target=_target(cond, axis.variable, float(x)))
                   for i, x in enumerate(part)]
            bad = sum(1 for p in pts if not p["valid"])
            if bad:
                warnings.append(f"{axis.variable} {part[0]:g}-{part[-1]:g}: {bad} point(s) did not converge")
        except MemoryError as e:    # retry this chunk point by point before giving up
            if len(part) > 1:
                chunk = 1
                log(f"out of memory with {len(part)} points per call ({e}); retrying one point per call")
                continue
            warnings.append(f"{axis.variable}={part[0]:g}: out of memory ({e}). With many elements and phases "
                            "use the OpenCalphad engine (Solver options -> Engine) or lower pdens / second pdens")
            pts = [col.nan_point() for _ in part]
        except Exception as e:      # whole chunk failed: NaN points, keep going
            warnings.append(f"chunk {part[0]:g}-{part[-1]:g} failed: {e}")
            log(traceback.format_exc(limit=2))
            pts = [col.nan_point() for _ in part]
        col.commit(pts)
        start += len(part)
        progress(min(1.0, start / len(vals)), f"{axis.variable} = {part[-1]:g}")
    if cancelled():
        raise Cancelled()
    ds = col.dataset(axis.variable, vals)
    if not bool(ds.valid.any()):
        raise RuntimeError("no point of the axis converged; see the event log")
    ds = _phase_properties(ds, col, db, comps, phases, vals if axis.variable == "T" else cond.T, cond.P, opts,
                           warnings, log, progress, cancelled)
    log(f"step calculation: {len(vals)} points ({int(ds.valid.sum())} valid) in {time.time() - t0:.1f} s")
    return Result("step", ds, meta, warnings=warnings)


def calc_path(system: SystemSpec, temps, comps_X, axis_name: str, axis_vals, opts: SolverOptions, P: float = 101325.0,
              path: dict | None = None, extra_meta: dict | None = None,
              progress: Callable[[float, str], None] = lambda f, s: None,
              cancelled: Callable[[], bool] = lambda: False,
              log: Callable[[str], None] = lambda s: None) -> Result:
    """Claude 2026-12-12: one equilibrium per point along an arbitrary path of conditions (mass-fraction axes,
    material-to-material mixing). temps[i] in K, comps_X[i] = overall mole fractions {element: x} of ALL elements
    (balance included). The result is a 'step' result whose axis is `axis_name` ('W(EL)', 'F(B)', ...) and which also
    stores the overall composition of every point (Xsys[point, component]) so plots can use any composition basis."""
    vals = np.asarray(axis_vals, float)
    if not (len(vals) == len(temps) == len(comps_X)) or len(vals) == 0:
        raise ValueError("calc_path: axis values, temperatures and compositions must have the same non-zero length")
    if len(vals) > MAX_POINTS:
        raise ValueError(f"axis: {len(vals)} points requested, the limit is {MAX_POINTS}")
    t0 = time.time()
    db, comps, phases = _setup(system)
    components = [str(c) for c in sorted(comps) if str(c) != "VA"]
    dep = components[-1]
    cond0 = Conditions(T=float(temps[0]), P=float(P), X={e: x for e, x in comps_X[0].items() if e != dep})
    meta = _meta(system, cond0, opts, phases, axis={"variable": axis_name, "start": float(vals[0]),
                                                   "stop": float(vals[-1]), "n": int(len(vals))},
                 path=path, **(extra_meta or {}))
    warnings: list[str] = []
    col = _Collector(db, comps, components)
    col.keep_steps_site = True
    Xsys = np.full((len(vals), len(components)), np.nan)
    oc = None
    if opts.engine == "opencalphad":
        oc = _oc_ready(log)
        meta["engine"] = "opencalphad"
    else:
        eq = _eq_functions(opts)
    for i, (x, T, Xi) in enumerate(zip(vals, temps, comps_X)):
        if cancelled():
            raise Cancelled()
        full = {c: float(Xi.get(c, 0.0)) for c in components}
        Xsys[i] = [full[c] for c in components]
        target = {c: max(0.0, full[c]) for c in components if c != dep}
        bad = (not np.isfinite(T) or T <= 0 or any(not np.isfinite(v_) or v_ < -1e-9 for v_ in full.values())
               or abs(sum(full.values()) - 1.0) > 1e-6)
        if bad:
            warnings.append(f"{axis_name}={x:g}: composition or temperature outside the valid range")
            col.commit([col.nan_point()])
            continue
        try:
            if oc is not None:
                tgt = dict(target)
                if min(list(tgt.values()) + [full[dep]]) < 1e-8:   # OC fails on a zero amount: trace (Thermo-Calc)
                    tr = {c: max(full[c], 1e-8) for c in components}
                    s_ = sum(tr.values())
                    tgt = {c: tr[c] / s_ for c in components if c != dep}
                fl = oc.points(system, db, comps, phases, col.lab.layout, [(float(T), tgt)], P=P)
                pt = col.make_point(*fl, 0, keep_site=True, target=tgt)
                if not pt["valid"]:
                    warnings.append(f"{axis_name}={x:g}: OpenCalphad did not converge")
            elif opts.certified:
                r, rep = _certified(db, comps, phases, _pyc_conditions(Conditions(T=float(T), P=P, X=target)), opts)
                pt = col.make_point(*_flatten(r), 0, keep_site=True, target=target)
            else:
                r = eq(db, comps, phases, _pyc_conditions(Conditions(T=float(T), P=P, X=target)))
                pt = col.make_point(*_flatten(r), 0, keep_site=True, target=target)
                if not pt["valid"]:
                    warnings.append(f"{axis_name}={x:g}: did not converge")
        except Exception as e:  # noqa: BLE001
            warnings.append(f"{axis_name}={x:g}: {e}")
            pt = col.nan_point()
        col.commit([pt])
        if i % 5 == 4 or i == len(vals) - 1:
            progress(min(1.0, (i + 1) / len(vals)), f"{axis_name} = {x:g}")
    ds = col.dataset(axis_name, vals)
    ds["Xsys"] = (("point", "component"), Xsys)
    ds["Tsys"] = (("point",), np.asarray(temps, float))
    ds["point"].attrs["name"] = axis_name
    if not bool(ds.valid.any()):
        raise RuntimeError("no point of the path converged; see the event log")
    ds = _phase_properties(ds, col, db, comps, phases, np.asarray(temps, float), P, opts, warnings, log, progress,
                           cancelled)
    ds["point"].attrs["name"] = axis_name
    log(f"path calculation: {len(vals)} points ({int(ds.valid.sum())} valid) in {time.time() - t0:.1f} s")
    return Result("step", ds, meta, warnings=warnings)
