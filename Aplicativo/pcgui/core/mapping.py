"""Phase-diagram mapping (Thermo-Calc 'Phase Diagram Calculator') on top of pycalphad.mapping (Qt-free).

Two axes. Strategy chosen from the axes:
  * tie-line diagram  - number of composition axes == number of elements - 1 (binary T-x, ternary isothermal section):
                        tie-lines lie in the plane of the diagram, boundaries are phase compositions;
  * isopleth          - T + one composition axis with the other compositions fixed (>= 3 elements):
                        boundaries are lines where one phase appears/disappears, in global coordinates.

The strategy object is not stored: the worker extracts plain arrays (ragged lines stored flat) into an xarray
Dataset, Result.kind == "map". Phases are relabelled point by point from their site fractions (B2 vs BCC_A2, L12 vs
FCC_A1), so boundaries split where the ordering changes.
"""
from __future__ import annotations

import contextlib
import functools
import math
import time
import warnings
from typing import Callable, Optional

import numpy as np
import xarray as xr
from pydantic import BaseModel, Field
from pycalphad import variables as v

from .calc import Cancelled
from .labelling import BranchTracker, Labeller, disambiguate
from .result import Result
from .system import SystemSpec, active_phases, file_fingerprint, load_database

MAX_AXIS_POINTS = 20000


class MapAxis(BaseModel):
    variable: str = "T"            # 'T' or 'X(EL)'
    start: float = 800.0           # K or mole fraction
    stop: float = 1800.0
    step: float = 10.0             # tracing step of pycalphad's mapper (K or mole fraction)

    def check(self):
        for name, val in (("start", self.start), ("stop", self.stop), ("step", self.step)):
            if not math.isfinite(val):
                raise ValueError(f"axis {self.variable}: {name} must be finite")
        if self.step <= 0 or self.stop <= self.start:
            raise ValueError(f"axis {self.variable}: need start < stop and step > 0")
        if (self.stop - self.start) / self.step > MAX_AXIS_POINTS:
            raise ValueError(f"axis {self.variable}: step too small for the range")
        if self.variable == "T" and self.start <= 0:
            raise ValueError("temperature axis must be above 0 K")
        if self.variable[:2] in ("X(", "W(", "F(") and not (0 <= self.start and self.stop <= 1):
            raise ValueError(f"axis {self.variable}: fractions must lie in [0, 1]")


class MapOptions(BaseModel):
    ordered_sampler: bool = Field(True, description="add ordered (B2/L12/L10) trial points to the mapper's global-minimum "
                                                    "checks and starting equilibria (pycalphad 0.12 only)")
    global_min_pdens: int = Field(500, gt=0, description="points per degree of freedom of the global-minimum check")
    global_min_tol: float = Field(1e-4, gt=0, allow_inf_nan=False, description="driving force (J/mol/RT) above which a node is rejected as metastable")
    max_iterations: int = Field(20000, gt=0, description="safety limit of mapping iterations")


class MapSpec(BaseModel):
    x: MapAxis
    y: MapAxis
    T: float = 1273.15             # K, used when no axis is T
    P: float = 101325.0            # Pa
    X: dict[str, float] = Field(default_factory=dict)   # fixed mole fractions of the other independent elements
    # Claude 2026-12-12: composition path (core/composition.py) for axes W(EL) (mass fractions, the other mass fractions
    # fixed) or F(B) (material to material); grid engine only
    path: Optional[dict] = None


def _element_masses(db):
    from .system import element_masses
    try:
        return element_masses(db)
    except Exception:  # noqa: BLE001
        return {}


def _var(name: str):
    return v.T if name == "T" else v.X(name[2:-1])


def plan(system: SystemSpec, spec: MapSpec):
    """Validate the axes against the system -> (strategy name, conditions dict, independent elements)."""
    els = sorted(system.elements)
    if len(els) < 2:
        raise ValueError("a phase diagram needs at least two elements")
    spec.x.check(); spec.y.check()
    names = [spec.x.variable, spec.y.variable]
    if names[0] == names[1]:
        raise ValueError("the two axes must be different variables")
    comp_axes = [n[2:-1] for n in names if n.startswith("X(")]
    if any(n != "T" and not n.startswith("X(") for n in names):
        raise ValueError("axis variables must be T or X(element)")
    if not (math.isfinite(spec.P) and spec.P > 0):
        raise ValueError("pressure must be positive")
    if "T" not in names and not (math.isfinite(spec.T) and spec.T > 0):
        raise ValueError("temperature must be positive")
    # dependent element = the element that is neither an axis nor fixed
    fixed = {e: float(x) for e, x in spec.X.items() if e in els and e not in comp_axes}
    free = [e for e in els if e not in comp_axes and e not in fixed]
    if len(free) != 1:
        raise ValueError(f"exactly one balance element is needed; free elements: {free} "
                         "(give fixed compositions for all other elements)")
    for e in comp_axes:
        if e not in els:
            raise ValueError(f"axis element {e} is not in the system")
    for e, x in fixed.items():
        if not (math.isfinite(x) and 0 <= x < 1):
            raise ValueError(f"X({e}) must be in [0, 1)")
    if sum(fixed.values()) + sum(getattr(spec, a).start for a in ("x", "y") if getattr(spec, a).variable != "T") >= 1:
        raise ValueError("fixed compositions plus the axis minima exceed 1")
    if len(comp_axes) == len(els) - 1:
        strategy = "tieline"
    elif len(comp_axes) == 1 and "T" in names:
        strategy = "isopleth"
    else:
        raise ValueError("supported diagrams: binary T-x, ternary isothermal section (two composition axes), "
                         "or isopleth (T + one composition axis, other compositions fixed)")
    conds = {v.P: float(spec.P), v.N: 1.0}
    if "T" not in names:
        conds[v.T] = float(spec.T)
    for ax in (spec.x, spec.y):
        conds[_var(ax.variable)] = (float(ax.start), float(ax.stop), float(ax.step))
    for e, x in fixed.items():
        conds[v.X(e)] = x
    return strategy, conds, free[0]


class _Extractor:
    """Turns ZPF lines / nodes of a finished strategy into flat arrays."""

    def __init__(self, strat, db, comps, elements, xname, yname, kind):
        self.s, self.kind = strat, kind
        self.lab = Labeller(db, comps)
        self.elements = elements
        self.xname, self.yname = xname, yname
        self.seg = {"phase": [], "line": [], "start": [], "len": [], "status": [], "others": []}
        self.px: list = []; self.py: list = []
        self.tie = {"x0": [], "x1": [], "y0": [], "y1": [], "line": []}
        self.inv = {"phases": [], "T": [], "x": [], "y": [], "X": []}
        self.labels_seen: set = set()
        self.tracker = None              # miscibility-branch continuity along the current ZPF line

    # ---- labels
    def _labels(self, cs_list):
        names, xs = [], []
        for cs in cs_list:
            nsv = cs.phase_record.num_statevars
            names.append(self.lab.label(cs.phase_record.phase_name, np.asarray(cs.dof)[nsv:]))
            xs.append(np.asarray(cs.X, float))
        xs = np.array(xs)
        names = disambiguate(names, xs)
        return self.tracker.track(names, xs) if self.tracker is not None else names

    # ---- coordinates
    def _coord(self, name, point, cs):
        if name == "T":
            return float(np.squeeze(point.global_conditions[v.T]))
        el = name[2:-1]
        if cs is None:   # global coordinate (isopleth)
            return float(np.squeeze(point.global_conditions[v.X(el)]))
        return float(np.asarray(cs.X)[self.elements.index(el)])

    def _add_seg(self, phase, line, xs, ys, others=""):
        if len(xs) < 1:
            return
        z = self.s.zpf_lines[line]
        self.seg["status"].append(1 if getattr(z.status, "name", "") == "FAILED" else 0)
        self.seg["others"].append(others)
        self.seg["phase"].append(phase); self.seg["line"].append(line)
        self.seg["start"].append(len(self.px)); self.seg["len"].append(len(xs))
        self.px.extend(xs); self.py.extend(ys); self.labels_seen.add(phase)

    def lines(self):
        for li, z in enumerate(self.s.zpf_lines):
            if not z.points:
                continue
            self.tracker = BranchTracker()
            if self.kind == "tieline":
                ncs = len(z.points[0].stable_composition_sets)
                cur = [None] * ncs; bufx = [[] for _ in range(ncs)]; bufy = [[] for _ in range(ncs)]
                for p in z.points:
                    css = p.stable_composition_sets
                    if len(css) != ncs:
                        continue
                    labs = self._labels(css)
                    pts = [(self._coord(self.xname, p, cs), self._coord(self.yname, p, cs)) for cs in css]
                    for k in range(ncs):
                        if cur[k] is not None and labs[k] != cur[k]:
                            # ordering changed along the boundary: close the segment, start a new one sharing the point
                            self._add_seg(cur[k], li, bufx[k] + [pts[k][0]], bufy[k] + [pts[k][1]])
                            bufx[k], bufy[k] = [], []
                        cur[k] = labs[k]; bufx[k].append(pts[k][0]); bufy[k].append(pts[k][1])
                    if ncs >= 2:
                        self.tie["x0"].append(pts[0][0]); self.tie["y0"].append(pts[0][1])
                        self.tie["x1"].append(pts[1][0]); self.tie["y1"].append(pts[1][1]); self.tie["line"].append(li)
                for k in range(ncs):
                    if cur[k] is not None:
                        self._add_seg(cur[k], li, bufx[k], bufy[k])
            else:   # isopleth: one line per ZPF line, labelled by its zero-amount (fixed) phase
                cur, free, bx, by = None, "", [], []
                for p in z.points:
                    css = p.stable_composition_sets
                    labs = self._labels(css)
                    fixed = [labs[i] for i, cs in enumerate(css) if cs.fixed]
                    lab = fixed[0] if fixed else (z.fixed_phases[0] if z.fixed_phases else "?")
                    fr = " + ".join(sorted(labs[i] for i, cs in enumerate(css) if not cs.fixed))
                    x, y = self._coord(self.xname, p, None), self._coord(self.yname, p, None)
                    if cur is not None and (lab, fr) != (cur, free):
                        self._add_seg(cur, li, bx + [x], by + [y], free); bx, by = [], []
                    cur, free = lab, fr; bx.append(x); by.append(y)
                if cur is not None:
                    self._add_seg(cur, li, bx, by, free)

    def invariants(self, num_fixed_potentials):
        from pycalphad.mapping import utils as map_utils
        self.tracker = None
        seen = set()
        for node in self.s.node_queue.nodes:
            css = node.stable_composition_sets
            if self.kind == "tieline":
                if len(css) != 3:
                    continue
            else:
                try:
                    if map_utils.degrees_of_freedom(node, self.s.components, num_fixed_potentials) != 0:
                        continue
                except Exception:
                    continue
            labs = self._labels(css)
            T = float(np.squeeze(node.global_conditions[v.T]))
            Xs = [np.asarray(cs.X, float) for cs in css]
            key = (round(T, 2),) + tuple(sorted(tuple(np.round(x, 4)) for x in Xs))
            if key in seen:
                continue
            seen.add(key)
            order = np.argsort(labs)
            self.inv["phases"].append(" + ".join(labs[i] for i in order))
            self.inv["T"].append(T)
            self.inv["X"].append([Xs[i] for i in order])
            if self.kind == "tieline":
                self.inv["x"].append([self._coord(self.xname, node, css[i]) for i in order])
                self.inv["y"].append([self._coord(self.yname, node, css[i]) for i in order])
            else:   # where this node's (p-2)-phase regions cut the isopleth plane, computed for THIS node
                gx, gy = self._isopleth_node_geometry(node)
                self.inv["x"].append(gx); self.inv["y"].append(gy)

    def _isopleth_node_geometry(self, node):
        """Corners of the isopleth section through one invariant node: for every (p-2)-phase subset with positive
        amounts at the node conditions, the phase-weighted (x, y). Same construction as pycalphad 0.12
        IsoplethStrategy.get_invariant_data, but per node, so geometry and reaction can never be mismatched."""
        import itertools
        from pycalphad.mapping.strategy import isopleth_strategy as iso
        xv, yv = _var(self.xname), _var(self.yname)
        css = node.stable_composition_sets
        pts = set()
        try:
            for trial in itertools.combinations(css, len(css) - 2):
                NP = self.s._invariant_phase_fractions(node, trial)
                if NP is None or not np.all(np.asarray(NP) > 0):
                    continue
                vals = []
                for var in (xv, yv):
                    if var is v.T:
                        vals.append(float(np.squeeze(node.global_conditions[v.T])))
                    else:
                        val = sum(node.get_local_property(cs, var) * f for cs, f in zip(trial, NP))
                        vals.append(float(np.squeeze(iso.to_display_units(
                            val, iso._composition_sets_with_phase_fractions(trial, NP), var))))
                if all(np.isfinite(vals)):
                    pts.add((round(vals[0], 9), round(vals[1], 9)))
        except Exception:
            return [], []
        pts = sorted(pts)
        return [q[0] for q in pts], [q[1] for q in pts]

    def dataset(self) -> xr.Dataset:
        nv = max([len(x) for x in self.inv["x"]] + [len(x) for x in self.inv["X"]] + [1])
        ninv = len(self.inv["T"]); ncomp = len(self.elements)
        ix = np.full((ninv, nv), np.nan); iy = np.full((ninv, nv), np.nan); iX = np.full((ninv, nv, ncomp), np.nan)
        for i in range(ninv):
            ix[i, :len(self.inv["x"][i])] = self.inv["x"][i]; iy[i, :len(self.inv["y"][i])] = self.inv["y"][i]
            for j, X in enumerate(self.inv["X"][i]):
                iX[i, j] = X
        s = self.seg
        ds = xr.Dataset(
            {"bx": ("bpt", np.asarray(self.px, float)), "by": ("bpt", np.asarray(self.py, float)),
             "seg_phase": ("seg", np.asarray(s["phase"], dtype=str) if s["phase"] else np.zeros(0, dtype=str)),
             "seg_line": ("seg", np.asarray(s["line"], dtype=np.int32)),
             "seg_start": ("seg", np.asarray(s["start"], dtype=np.int64)),
             "seg_len": ("seg", np.asarray(s["len"], dtype=np.int64)),
             "seg_status": ("seg", np.asarray(s["status"], dtype=np.int8)),      # 1 = line ended by a failed step
             "seg_others": ("seg", np.asarray(s["others"], dtype=str) if s["others"] else np.zeros(0, dtype=str)),
             "tie_x": (("tie", "end"), np.column_stack([self.tie["x0"], self.tie["x1"]]) if self.tie["x0"] else np.zeros((0, 2))),
             "tie_y": (("tie", "end"), np.column_stack([self.tie["y0"], self.tie["y1"]]) if self.tie["y0"] else np.zeros((0, 2))),
             "tie_line": ("tie", np.asarray(self.tie["line"], dtype=np.int32)),
             "inv_phases": ("inv", np.asarray(self.inv["phases"], dtype=str) if ninv else np.zeros(0, dtype=str)),
             "inv_T": ("inv", np.asarray(self.inv["T"], float)),
             "inv_x": (("inv", "vertex"), ix), "inv_y": (("inv", "vertex"), iy),
             "inv_X": (("inv", "vertex", "component"), iX)},
            coords={"component": list(self.elements)})
        return ds


@contextlib.contextmanager
def _mapper_hooks(db, comps, phases, opts, cancelled, warn, log):
    """Process-local patches of pycalphad 0.12 mapping internals (the worker runs one job at a time):
      * the edge StepStrategy runs of generate_automatic_starting_points become cancellable;
      * optionally, the ordered sampler is added to the global-minimum checks (zpf_equilibrium.calculate) and to the
        starting equilibria (starting_points.Workspace calc_opts)."""
    import pycalphad
    from pycalphad.mapping import StepStrategy, starting_points
    from pycalphad.mapping import zpf_equilibrium as zeq
    saved = []

    def patch(obj, name, new):
        saved.append((obj, name, obj.__dict__.get(name, None) if isinstance(obj, type) else getattr(obj, name)))
        setattr(obj, name, new)

    def cancellable_do_map(self, max_iter=-1):
        if not self.node_queue.nodes and not self.zpf_lines:
            self.generate_automatic_starting_points()
        finished, k = False, 0
        while not finished and (max_iter == -1 or k < max_iter):
            if cancelled():
                raise Cancelled()
            finished = self.iterate(); k += 1
        self._mapping_complete = finished
    try:
        patch(StepStrategy, "do_map", cancellable_do_map)
        if opts.ordered_sampler:
            if not str(pycalphad.__version__).startswith("0.12"):
                warn.append(f"ordered sampler disabled: written for pycalphad 0.12, found {pycalphad.__version__}")
            else:
                from .robust import ordered_samplers
                samplers = ordered_samplers(db, comps, phases)
                if samplers:
                    log(f"ordered sampler on for {sorted(samplers)}")
                    patch(zeq, "calculate", functools.partial(zeq.calculate, sampler=samplers))
                    base_ws = starting_points.Workspace

                    def ws(*a, **kw):
                        co = dict(kw.pop("calc_opts", None) or {})
                        co.setdefault("sampler", samplers)
                        return base_ws(*a, calc_opts=co, **kw)
                    patch(starting_points, "Workspace", ws)
        yield
    finally:
        for obj, name, old in reversed(saved):
            if isinstance(obj, type) and old is None:
                delattr(obj, name)          # the class inherited the attribute: remove our override
            else:
                setattr(obj, name, old)


def calc_map(system: SystemSpec, spec: MapSpec, opts: MapOptions, progress: Callable = lambda f, s: None,
             cancelled: Callable = lambda: False, log: Callable = lambda s: None) -> Result:
    from pycalphad.mapping import IsoplethStrategy, TielineStrategy
    t0 = time.time()
    if spec.path:
        raise ValueError("mass-fraction and material-to-material diagrams need the opencalphad (grid) engine")
    strategy, conds, dep = plan(system, spec)
    db = load_database(system.tdb_path)
    comps = system.components()
    phases = active_phases(db, system)
    if not phases:
        raise ValueError("no phases selected")
    log(f"phase diagram ({strategy}): axes {spec.x.variable} x {spec.y.variable}, balance {dep}, {len(phases)} phases")
    if not opts.ordered_sampler:
        log("note: ordered sampler off - pycalphad's plain global-minimum check can miss ordered phases (B2, L12)")
    Cls = TielineStrategy if strategy == "tieline" else IsoplethStrategy
    warn: list[str] = []
    with warnings.catch_warnings(), _mapper_hooks(db, comps, phases, opts, cancelled, warn, log):
        warnings.simplefilter("ignore")
        strat = Cls(db, comps, phases, conds, GLOBAL_MIN_PDENS=int(opts.global_min_pdens),
                    GLOBAL_MIN_TOL=float(opts.global_min_tol))
        progress(-1.0, "searching starting points along the axis limits")
        if cancelled():
            raise Cancelled()
        strat.generate_automatic_starting_points()
        if not strat.node_queue.nodes and not strat.zpf_lines:
            raise RuntimeError("the mapper found no starting point inside the axis limits "
                               "(check the limits, the phase selection and the fixed compositions)")
        n, finished, last = 0, False, 0.0
        try:
            while not finished:
                if cancelled():
                    raise Cancelled()
                finished = strat.iterate()
                n += 1
                if n >= opts.max_iterations and not finished:
                    warn.append(f"stopped after {n} iterations (max_iterations); the diagram may be incomplete")
                    break
                if time.time() - last > 0.5:
                    last = time.time()
                    progress(-1.0, f"mapping: {len(strat.zpf_lines)} boundary lines, {len(strat.node_queue.nodes)} nodes, "
                                   f"{strat.node_queue.size()} queued")
        finally:
            # the data getters would otherwise silently resume an unbounded, uncancellable do_map()
            strat._mapping_complete = True
    failed = sum(1 for z in strat.zpf_lines if getattr(z.status, "name", "") == "FAILED")
    if failed:
        warn.append(f"{failed} boundary line(s) ended because a step failed or a node was metastable "
                    "(drawn dashed: the true boundary may continue)")
    elements = list(strat.elements)
    ex = _Extractor(strat, db, comps, elements, spec.x.variable, spec.y.variable, strategy)
    ex.lines()
    ex.invariants(strat.num_fixed_potentials)
    if not ex.seg["phase"]:
        raise RuntimeError("the mapper produced no phase boundary")
    ds = ex.dataset()
    lims = {str(k): [float(a) for a in val] for k, val in strat.axis_lims.items()}
    meta = {"strategy": strategy, "axis_lims": lims, "schema_version": 1, "x": spec.x.model_dump(), "y": spec.y.model_dump(), "dependent": dep,
            "fixed": {"T": spec.T if "T" not in (spec.x.variable, spec.y.variable) else None, "P": spec.P,
                      "X": {e: x for e, x in spec.X.items() if e in elements}},
            "elements": elements, "phases_selected": phases, "phases_found": sorted(ex.labels_seen),
            "iterations": n, "complete": bool(finished), "failed_lines": int(failed), "ordered_sampler": bool(opts.ordered_sampler), "tdb_fingerprint": file_fingerprint(system.tdb_path),
            "options": opts.model_dump(), "masses": _element_masses(db)}
    log(f"phase diagram: {len(ds.seg)} boundary segments, {len(ds.inv)} invariants, {n} iterations "
        f"in {time.time() - t0:.1f} s")
    return Result("map", ds, meta, warnings=warn)
