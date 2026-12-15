"""Phase diagrams from a grid of point equilibria (Claude 2026-12-06), default engine OpenCalphad.

pyOC has no MAP command, so the diagram is built from point equilibria (core/point_solver.py) on a uniform grid of the
two axes, in global coordinates (T and/or the mole fractions of the axis elements; the other compositions are fixed):

* boundaries = zero-phase-fraction (ZPF) lines. On every grid edge where the number of composition sets of a phase
  label changes, the crossing is placed where the amount of the extra set extrapolates linearly to zero (lever rule,
  from the next grid point with the same phase set); when that is not possible the edge is bisected (`refine` extra
  equilibria). Crossings of one cell are joined into segments (marching squares). Each segment is labelled with the
  phase whose amount is zero along it (the phase that appears / disappears), as in isopleths;
* tie-line diagrams (binary T-x, ternary isothermal section): tie-lines from the two-phase grid points and the
  three-phase triangles from the three-phase points (all points of a three-phase field share the same vertices);
* binary T-x diagrams: invariant temperatures by bisection in T where two different two-phase fields meet;
* regions: phase set of every grid point (for region labels in the plot).

Local minima (2026-12-06, "noisy lines"): a plain OpenCalphad point can stop in a metastable phase set (e.g. ALTI3_D019
or SIGMA islands in Nb-Ti, 15-1800 J/mol above the stable BCC + HCP), which shows up as islands and zig-zags. Without
the basin option, every grid point next to a boundary is re-solved with the basin search and the lower Gibbs energy is
kept; passes repeat until no boundary moves, so a spurious island shrinks to nothing. The bisection points of the
boundaries and invariants are always solved with the basin search. The lever-rule extrapolation is used only along a
composition axis of a tie-line diagram (exact there); along T (or in isopleths) the crossing is bisected.

The result has Result.kind == "map" with the dataset layout of core/mapping.py (segments of two points), plus the
grid variables gx, gy, region and region_names. Accuracy: boundaries within ~1/20 of a grid step where the lever rule
holds; narrow fields thinner than one grid step can be missed (use a finer grid or a sub-range).
"""
from __future__ import annotations

import itertools
import math
import re
import time
from collections import Counter
from typing import Callable

import numpy as np
import xarray as xr
from pydantic import BaseModel, Field

from .calc import Cancelled, SolverOptions
from .mapping import MapSpec, plan
from .point_solver import PointSolver
from .result import Result
from .system import SystemSpec, file_fingerprint

MAX_GRID = 400 * 400


class OCMapOptions(BaseModel):
    nx: int = Field(61, ge=5, le=400, description="grid points along the x axis")
    ny: int = Field(61, ge=5, le=400, description="grid points along the y axis")
    refine: int = Field(5, ge=0, le=12, description="bisection steps per boundary crossing when the lever-rule "
                                                     "extrapolation is not possible (extra equilibria)")
    basin: bool = Field(False, description="OpenCalphad basin search at every grid point (more robust for ordered "
                                           "phases and mu/sigma, ~4x slower)")
    min_amount: float = Field(1e-6, gt=0, description="phase amounts below this are treated as absent")


INV_X_TOL = 0.002    # largest composition difference of the shared phase across a binary invariant (the bisection
                     # bracket is ~0.01 K wide there, so a true invariant gives ~1e-4; a narrow single-phase band that
                     # the bisection missed gives the band's composition width)


def _base(label: str) -> str:
    """label without the composition-set number (#1, #2: miscibility gap); ordering suffixes (#L12, #L10) are kept,
    they are different phases for the boundaries (pcgui.core.labelling)"""
    return re.sub(r"#\d+$", "", label)


def _key(pt, eps):
    """multiset of labels present -> sorted tuple of (label, count), or None for a failed point"""
    if not pt["valid"]:
        return None
    c = Counter(_base(l) for l, n in pt["NP"].items() if n > eps)
    return tuple(sorted(c.items()))


def _amounts(pt, base, eps):
    """amounts of the composition sets of one phase label, largest first"""
    return sorted((n for l, n in pt["NP"].items() if _base(l) == base and n > eps), reverse=True)


class _Grid:
    def __init__(self, solver: PointSolver, spec: MapSpec, xs, ys, eps, cancelled, progress, robust=None):
        self.s, self.spec, self.xs, self.ys, self.eps = solver, spec, xs, ys, eps
        self.sb = robust             # PointSolver with the basin search (None: `solver` is already the robust one)
        self.cancelled, self.progress = cancelled, progress
        self.cache: dict = {}
        self.robust: set = set()     # cache keys already solved / checked with the robust solver
        self.seeded: dict = {}       # cache key -> phase sets already tried as continuation seeds
        self.improved = 0            # points where the robust solver found a lower Gibbs energy (other phase set)
        self.unresolved = 0          # boundary crossings whose refinement hit a failed equilibrium

    def conditions(self, x, y):
        if getattr(self.spec, "path", None):
            return _path_conditions(self.spec, self.s.components, x, y)
        T = self.spec.T
        X = dict(self.spec.X)
        for name, val in ((self.spec.x.variable, x), (self.spec.y.variable, y)):
            if name == "T":
                T = val
            else:
                X[name[2:-1]] = val
        return T, X

    def at(self, x, y):
        k = (round(float(x), 12), round(float(y), 12))
        if k not in self.cache:
            if self.cancelled():
                raise Cancelled()
            T, X = self.conditions(x, y)
            if (not math.isfinite(T) or T <= 0 or any(not math.isfinite(v) or v < -1e-12 for v in X.values())
                    or sum(X.values()) > 1.0 + 1e-12):
                self.cache[k] = {"valid": False, "NP": {}, "X": {}, "outside": True}
            else:
                self.cache[k] = self.s.solve(T, {e: max(0.0, v) for e, v in X.items()})
        return self.cache[k]

    def probe(self, x, y, seeds=()):
        """point solved with the robust solver (boundary refinement, local-minimum check) and continued from each seed
        point whose phase set differs (neighbours); the lowest Gibbs energy wins"""
        k = (round(float(x), 12), round(float(y), 12))
        old = self.cache.get(k)
        if old is not None and old.get("outside"):
            return old
        T, X = self.conditions(x, y)
        X = {e: max(0.0, v) for e, v in X.items()}
        best = old
        if self.sb is not None and k not in self.robust:
            if self.cancelled():
                raise Cancelled()
            new = self.sb.solve(T, X)
            self.robust.add(k)
            if best is None or _better(new, best):
                best = new
        elif best is None:
            best = self.at(x, y)
        self.robust.add(k)
        if self.s.engine == "opencalphad":
            kb = _key(best, self.eps)
            tried = self.seeded.setdefault(k, set())
            for sd in seeds:
                ks = _key(sd, self.eps)
                if ks is None or ks == kb or ks in tried or not sd.get("_oc"):
                    continue
                tried.add(ks)
                new = self.s.solve(T, X, seed=sd)
                if _better(new, best) and not _gm(new) > _gm(best) - 1e-3:   # strictly lower (or best invalid)
                    best = new
        if old is not None and old.get("valid") and _key(best, self.eps) != _key(old, self.eps):
            self.improved += 1
        self.cache[k] = best
        return best


def _masses(system):
    from .system import element_masses, load_database
    try:
        return element_masses(load_database(system.tdb_path))
    except Exception:  # noqa: BLE001
        return {}


def _gm(pt):
    g = pt.get("props", {}).get("GM", math.nan) if pt.get("valid") else math.nan
    return g if math.isfinite(g) else math.nan


def _better(new, old) -> bool:
    """new point replaces old: valid and not higher in Gibbs energy (old invalid, or G(new) <= G(old) + 1e-6 J/mol)"""
    gn, go = _gm(new), _gm(old)
    if not math.isfinite(gn):
        return False
    return not math.isfinite(go) or gn <= go + 1e-6


def _verify_boundaries(g: _Grid, pts, keys, xs, ys, progress):
    """Re-solve every grid point whose phase set differs from a neighbour's with the robust solver and as a
    continuation from those neighbours, until no point changes (a spurious island shrinks pass by pass).
    -> number of re-solved points"""
    if g.s.engine != "opencalphad":
        return 0
    nx, ny = len(xs), len(ys)
    nb = ((-1, 0), (1, 0), (0, -1), (0, 1))
    n = 0
    for _pass in range(12):
        todo = []
        for j in range(ny):
            for i in range(nx):
                if pts[j][i].get("outside"):
                    continue
                k = (round(float(xs[i]), 12), round(float(ys[j]), 12))
                tried = g.seeded.get(k, set())
                other = {keys[j + dj][i + di] for di, dj in nb if 0 <= i + di < nx and 0 <= j + dj < ny} - {keys[j][i]}
                if other and (k not in g.robust or (other - {None}) - tried):
                    todo.append((i, j))
        if not todo:
            break
        for m, (i, j) in enumerate(todo):
            seeds = [pts[j + dj][i + di] for di, dj in nb if 0 <= i + di < nx and 0 <= j + dj < ny]
            pts[j][i] = g.probe(xs[i], ys[j], seeds)
            keys[j][i] = _key(pts[j][i], g.eps)
            n += 1
            if m % 20 == 0:
                progress(0.85, f"checking boundary points (pass {_pass + 1}: {m}/{len(todo)})")
    return n


def _crossing(g: _Grid, refine: int, a, b, beyond, base, lever: bool = True):
    """Edge from grid node a (fewer sets of `base`) to node b (one more set); beyond = next node after b on the same
    line or None. Nodes are (x, y, point). lever: the phase amount is linear along the edge (composition axis of a
    tie-line diagram), so the lever-rule extrapolation is exact; otherwise the edge is bisected.
    -> (x, y) of the zero-amount crossing."""
    (xa, ya, pa), (xb, yb, pb) = a, b
    kb = _key(pb, g.eps)
    nb = _amounts(pb, base, g.eps)
    if lever and beyond is not None and nb:
        xc, yc, pc = beyond
        if _key(pc, g.eps) == kb:
            nc = _amounts(pc, base, g.eps)
            if len(nc) == len(nb):
                fb, fc = nb[-1], nc[-1]               # the extra (smallest) set
                if fc > fb + 1e-12:
                    s = fb / (fc - fb)                # distance from b back towards a, in edge lengths
                    if 0.0 <= s <= 1.0:
                        return xb + s * (xa - xb), yb + s * (ya - yb)
    ka = _key(pa, g.eps)
    lo, hi = (xa, ya), (xb, yb)                       # lo on the side of a, hi on the side of b
    for _ in range(refine):
        mx, my = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
        km = _key(_probe(g, mx, my, (pa, pb)), g.eps)
        if km is None:                                # failed equilibrium: keep the last valid bracket
            g.unresolved += 1
            break
        if km == kb:
            hi = (mx, my)
        elif km == ka:
            lo = (mx, my)
        else:
            cnt = dict(km or ())
            if cnt.get(base, 0) > dict(ka or ()).get(base, 0):
                hi = (mx, my)
            else:
                lo = (mx, my)
    return 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])


def _path_conditions(spec, components, x, y):
    """(T, independent mole fractions) at grid point (x, y) of a diagram on a composition path: W(EL) axes (mass
    fractions; the other mass fractions fixed, path kind 'mass') or F(B) (material to material, path kind 'mix').
    The balance element of the solver is the last component; NaN = outside the composition simplex."""
    from .composition import full_from_axes, mass_to_mole_array, path_X
    path = spec.path
    T = spec.T
    vals = {}
    for name, val in ((spec.x.variable, x), (spec.y.variable, y)):
        if name == "T":
            T = float(val)
        else:
            vals[name] = float(val)
    comps = list(path["components"])
    if path["kind"] == "mix":
        Xrow = path_X(path, [vals.get("F(B)", math.nan)])[0]
    elif path["kind"] == "mass":
        M = np.array([path["masses"][c] for c in comps])
        W = full_from_axes(comps, path["dependent"], path["fixed"],
                           {n[2:-1]: np.array([v_]) for n, v_ in vals.items()}, 1)
        Xrow = mass_to_mole_array(W, M)[0]
    else:
        raise ValueError(f"unknown composition path {path['kind']}")
    X = {c: float(Xrow[comps.index(c)]) for c in components[:-1]}
    return T, X


def _plan_path(system: SystemSpec, spec: MapSpec):
    """strategy and balance element of a diagram on a composition path"""
    els = sorted(system.elements)
    names = [spec.x.variable, spec.y.variable]
    spec.x.check(); spec.y.check()
    if names[0] == names[1]:
        raise ValueError("the two axes must be different variables")
    path = spec.path
    if sorted(path.get("components", [])) != els:
        raise ValueError("the composition path does not match the elements of the system")
    if path["kind"] == "mix":
        if sorted(names) != ["F(B)", "T"]:
            raise ValueError("a material-to-material diagram has the axes F(B) and T")
        return "isopleth", els[-1]
    comp_axes = [n[2:-1] for n in names if n.startswith("W(")]
    if any(n != "T" and not n.startswith("W(") for n in names) or not comp_axes:
        raise ValueError("a mass-fraction diagram has W(element) axes (and T)")
    if len(comp_axes) == len(els) - 1:
        return "tieline", path["dependent"]
    if len(comp_axes) == 1 and "T" in names:
        return "isopleth", path["dependent"]
    raise ValueError("supported diagrams: binary T-w, ternary isothermal section (two mass-fraction axes), or "
                     "isopleth (T + one mass-fraction axis, other mass fractions fixed)")


def _probe(g, x, y, seeds=()):
    """refinement point: robust solver and continuation from the bracket ends when the grid has them"""
    return g.probe(x, y, seeds) if hasattr(g, "probe") else g.at(x, y)


def calc_grid_map(system: SystemSpec, spec: MapSpec, opts: OCMapOptions, engine: str = "opencalphad",
                  progress: Callable = lambda f, s: None, cancelled: Callable = lambda: False,
                  log: Callable = lambda s: None) -> Result:
    t0 = time.time()
    if spec.path:
        strategy, dep = _plan_path(system, spec)
    else:
        strategy, _conds, dep = plan(system, spec)
    nx, ny = int(opts.nx), int(opts.ny)
    if nx * ny > MAX_GRID:
        raise ValueError(f"grid too large ({nx} x {ny})")
    solver = PointSolver(system, SolverOptions(engine=engine, robust=True, escape=False), P=spec.P,
                         basin=opts.basin)
    robust = None
    if engine == "opencalphad" and not opts.basin:   # boundary points and refinements: basin search (same OC state)
        robust = PointSolver(system, SolverOptions(engine=engine, robust=True, escape=False), P=spec.P, basin=True)
    log(f"phase diagram on a {nx} x {ny} grid of point equilibria ({solver.info}, {strategy}); balance {dep}; "
        f"{len(solver.phases)} phases")
    xs = np.linspace(spec.x.start, spec.x.stop, nx)
    ys = np.linspace(spec.y.start, spec.y.stop, ny)
    g = _Grid(solver, spec, xs, ys, opts.min_amount, cancelled, progress, robust=robust)
    pts = [[None] * nx for _ in range(ny)]
    n_tot, done, last = nx * ny, 0, 0.0
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            pts[j][i] = g.at(x, y)
            done += 1
            if time.time() - last > 0.3:
                last = time.time()
                progress(0.85 * done / n_tot, f"grid point {done}/{n_tot}")
    keys = [[_key(pts[j][i], g.eps) for i in range(nx)] for j in range(ny)]
    n_checked = _verify_boundaries(g, pts, keys, xs, ys, progress)
    if n_checked:
        log(f"{n_checked} boundary points re-solved with the basin search; {g.improved} had a lower-energy phase set")
    nfail = sum(1 for j in range(ny) for i in range(nx) if keys[j][i] is None and not pts[j][i].get("outside"))
    warn = []
    if nfail:
        warn.append(f"{nfail} of {n_tot} grid points did not converge (gaps in the boundaries near them)")
    if all(k is None for row in keys for k in row):
        raise RuntimeError("no grid point converged; check the axes, the fixed compositions and the phase selection"
                           + (f" (solver errors: {solver.error_summary()})" if solver.error_summary() else ""))
    progress(0.86, "locating boundaries")

    def node(i, j):
        return xs[i], ys[j], pts[j][i]

    # ---- crossings on every edge: (edge id) -> {base: (x, y)}
    cross: dict = {}
    edges = [((i, j), (i + 1, j)) for j in range(ny) for i in range(nx - 1)] + \
            [((i, j), (i, j + 1)) for j in range(ny - 1) for i in range(nx)]
    for (i0, j0), (i1, j1) in edges:
        k0, k1 = keys[j0][i0], keys[j1][i1]
        if k0 is None or k1 is None or k0 == k1:
            continue
        c0, c1 = dict(k0), dict(k1)
        di, dj = i1 - i0, j1 - j0
        out = {}
        for base in set(c0) | set(c1):
            n0, n1 = c0.get(base, 0), c1.get(base, 0)
            if n0 == n1:
                continue
            if n1 > n0:       # base appears from node 0 to node 1
                a, b = node(i0, j0), node(i1, j1)
                ii, jj = i1 + di, j1 + dj
            else:
                a, b = node(i1, j1), node(i0, j0)
                ii, jj = i0 - di, j0 - dj
            beyond = node(ii, jj) if 0 <= ii < nx and 0 <= jj < ny else None
            axis = spec.x.variable if dj == 0 else spec.y.variable
            # the lever rule is linear in mole fractions only: bisect along mass-fraction / mixing axes
            out[base] = _crossing(g, int(opts.refine), a, b, beyond, base,
                                  lever=(strategy == "tieline" and axis != "T" and not spec.path))
        cross[((i0, j0), (i1, j1))] = out
    # ---- marching squares per cell and phase
    seg_phase, seg_xy = [], []
    for j in range(ny - 1):
        if cancelled():
            raise Cancelled()
        for i in range(nx - 1):
            cell = [((i, j), (i + 1, j)), ((i + 1, j), (i + 1, j + 1)), ((i, j + 1), (i + 1, j + 1)), ((i, j), (i, j + 1))]
            per: dict = {}
            for e in cell:
                for base, p in cross.get(e, {}).items():
                    per.setdefault(base, []).append(p)
            for base, ps in per.items():
                if len(ps) == 2:
                    seg_phase.append(base); seg_xy.append(ps)
                elif len(ps) == 4:     # saddle: the pairing with the shorter total length
                    best = min(((0, 1, 2, 3), (0, 3, 1, 2), (0, 2, 1, 3)), key=lambda q: math.dist(ps[q[0]], ps[q[1]])
                               + math.dist(ps[q[2]], ps[q[3]]))
                    seg_phase += [base, base]; seg_xy += [[ps[best[0]], ps[best[1]]], [ps[best[2]], ps[best[3]]]]
                elif len(ps) == 3:     # one crossing belongs to a failed / outside corner: keep the closest pair
                    pr = min(itertools.combinations(ps, 2), key=lambda q: math.dist(*q))
                    seg_phase.append(base); seg_xy.append(list(pr))
    progress(0.93, "tie-lines and invariants")
    # ---- tie-lines and three-phase fields (tie-line diagrams)
    comps = solver.components
    names = (spec.x.variable, spec.y.variable)

    masses_all = _masses(system)
    Mv = np.array([masses_all.get(c, np.nan) for c in comps])

    def coord(name, X, y):
        if name == "T":
            return y
        if name.startswith("W("):          # phase composition in mass fraction (mass-fraction diagrams)
            Xa = np.asarray(X, float)
            return float(Xa[comps.index(name[2:-1])] * Mv[comps.index(name[2:-1])] / np.sum(Xa * Mv))
        return float(X[comps.index(name[2:-1])])

    tie = {"x0": [], "x1": [], "y0": [], "y1": []}
    inv = {"phases": [], "T": [], "x": [], "y": [], "X": []}
    if strategy == "tieline":
        tri: dict = {}
        for j in range(ny):
            for i in range(nx):
                pt = pts[j][i]
                if not pt["valid"]:
                    continue
                labs = [l for l, n in pt["NP"].items() if n > g.eps]
                T, _ = g.conditions(xs[i], ys[j])
                if len(labs) == 2:
                    a, b = (pt["X"][l] for l in labs)
                    tie["x0"].append(coord(names[0], a, xs[i] if names[0] == "T" else None))
                    tie["y0"].append(coord(names[1], a, ys[j] if names[1] == "T" else None))
                    tie["x1"].append(coord(names[0], b, xs[i] if names[0] == "T" else None))
                    tie["y1"].append(coord(names[1], b, ys[j] if names[1] == "T" else None))
                elif len(labs) == 3 and "T" not in names:
                    tri.setdefault(tuple(sorted(labs)), []).append([np.asarray(pt["X"][l], float) for l in sorted(labs)])
        for labs, vs in tri.items():
            V = np.mean(np.array(vs), axis=0)
            inv["phases"].append(" + ".join(labs)); inv["T"].append(spec.T); inv["X"].append(list(V))
            inv["x"].append([coord(names[0], v_, None) for v_ in V]); inv["y"].append([coord(names[1], v_, None) for v_ in V])
        if "T" in names and len(comps) == 2:
            _binary_invariants(g, keys, pts, xs, ys, names, comps, inv, int(opts.refine) + 6,
                               coord=lambda v_: coord(names[1 - names.index("T")], v_, None))
    # ---- regions
    reg_names: list[str] = []
    region = np.full((ny, nx), -1, dtype=np.int32)
    for j in range(ny):
        for i in range(nx):
            k = keys[j][i]
            if k is None:
                continue
            nm = " + ".join(f"{b}" if c == 1 else f"{c}x{b}" for b, c in k)
            if nm not in reg_names:
                reg_names.append(nm)
            region[j, i] = reg_names.index(nm)
    # ---- dataset (layout of core/mapping.py: flat segments)
    bx = [p[0] for s in seg_xy for p in s]; by = [p[1] for s in seg_xy for p in s]
    nseg = len(seg_xy)
    nv = max([len(v_) for v_ in inv["x"]] + [1])
    ninv = len(inv["T"])
    ix = np.full((ninv, nv), np.nan); iy = np.full((ninv, nv), np.nan); iX = np.full((ninv, nv, len(comps)), np.nan)
    for k in range(ninv):
        ix[k, :len(inv["x"][k])] = inv["x"][k]; iy[k, :len(inv["y"][k])] = inv["y"][k]
        for m, X in enumerate(inv["X"][k]):
            iX[k, m] = X
    ds = xr.Dataset(
        {"bx": ("bpt", np.asarray(bx, float)), "by": ("bpt", np.asarray(by, float)),
         "seg_phase": ("seg", np.asarray(seg_phase, dtype=str) if nseg else np.zeros(0, dtype=str)),
         "seg_line": ("seg", np.zeros(nseg, np.int32)),
         "seg_start": ("seg", 2 * np.arange(nseg, dtype=np.int64)), "seg_len": ("seg", np.full(nseg, 2, np.int64)),
         "seg_status": ("seg", np.zeros(nseg, np.int8)),
         "seg_others": ("seg", np.full(nseg, "", dtype=str) if nseg else np.zeros(0, dtype=str)),
         "tie_x": (("tie", "end"), np.column_stack([tie["x0"], tie["x1"]]) if tie["x0"] else np.zeros((0, 2))),
         "tie_y": (("tie", "end"), np.column_stack([tie["y0"], tie["y1"]]) if tie["y0"] else np.zeros((0, 2))),
         "tie_line": ("tie", np.zeros(len(tie["x0"]), np.int32)),
         "inv_phases": ("inv", np.asarray(inv["phases"], dtype=str) if ninv else np.zeros(0, dtype=str)),
         "inv_T": ("inv", np.asarray(inv["T"], float)),
         "inv_x": (("inv", "vertex"), ix), "inv_y": (("inv", "vertex"), iy),
         "inv_X": (("inv", "vertex", "component"), iX),
         "gx": ("gxi", xs), "gy": ("gyi", ys), "region": (("gyi", "gxi"), region),
         "region_names": ("reg", np.asarray(reg_names, dtype=str) if reg_names else np.zeros(0, dtype=str))},
        coords={"component": comps})
    lims = {spec.x.variable: [float(spec.x.start), float(spec.x.stop)],
            spec.y.variable: [float(spec.y.start), float(spec.y.stop)]}
    found = sorted({b for row in keys for k in row if k for b, _ in k})
    meta = {"strategy": strategy, "engine": engine, "method": "grid", "axis_lims": lims, "schema_version": 2,
            "x": spec.x.model_dump(), "y": spec.y.model_dump(), "dependent": dep,
            "fixed": {"T": spec.T if "T" not in names else None, "P": spec.P,
                      "X": {e: x for e, x in spec.X.items() if e in comps}},
            "elements": comps, "phases_selected": solver.phases, "phases_found": found,
            "iterations": solver.n_calls, "complete": nfail == 0 and g.unresolved == 0, "failed_lines": 0, "ordered_sampler": None,
            "grid": [nx, ny], "failed_points": nfail, "unresolved_crossings": g.unresolved,
            "boundary_points_checked": n_checked, "local_minima_fixed": g.improved,
            "solver_errors": solver.error_summary(), "tdb_fingerprint": file_fingerprint(system.tdb_path),
            "options": opts.model_dump(), "masses": masses_all, "path": spec.path}
    if g.unresolved:
        warn.append(f"{g.unresolved} boundary crossings stopped at a failed equilibrium (located to a coarser bracket)")
    if solver.error_summary():
        warn.append("errors in the point solver: " + solver.error_summary())
    log(f"phase diagram: {nseg} boundary segments, {ninv} invariants, {solver.n_calls} equilibria "
        f"({nfail} failed) in {time.time() - t0:.1f} s")
    progress(1.0, "done")
    return Result("map", ds, meta, warnings=warn)


def _binary_invariants(g, keys, pts, xs, ys, names, comps, inv, steps, coord=None):
    """Binary T-x: on T-direction edges between two different two-phase fields sharing one phase, bisect T."""
    tax = names.index("T")
    xel = (names[1 - tax])[2:-1]
    found = []
    nx, ny = len(xs), len(ys)
    if tax == 1:
        vedges = [((i, j), (i, j + 1)) for j in range(ny - 1) for i in range(nx)]
    else:
        vedges = [((i, j), (i + 1, j)) for j in range(ny) for i in range(nx - 1)]
    for (i0, j0), (i1, j1) in vedges:
        k0, k1 = keys[j0][i0], keys[j1][i1]
        if not k0 or not k1 or k0 == k1:
            continue
        s0 = {b for b, c in k0 for _ in range(c)}; s1 = {b for b, c in k1 for _ in range(c)}
        if sum(c for _, c in k0) != 2 or sum(c for _, c in k1) != 2 or len(s0 | s1) != 3:
            continue
        x0, y0 = xs[i0], ys[j0]; x1, y1 = xs[i1], ys[j1]
        lo, hi = (x0, y0), (x1, y1)
        converged, three = True, None
        for _ in range(steps):
            m = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]))
            pm = _probe(g, *m, (pts[j0][i0], pts[j1][i1]))
            km = _key(pm, g.eps)
            if km == k0:
                lo = m
            elif km == k1:
                hi = m
            elif km is not None and sum(c for _, c in km) == 3 and {b for b, _ in km} == s0 | s1:
                three = (m, pm)             # the three-phase equilibrium itself (numerically rare): accept it
                break
            else:          # a third field (e.g. a single-phase band) or a failed point between them: no invariant
                converged = False
                break
        if not converged:
            continue
        if three is not None:
            T = three[0][tax]
            sides = [three[1]]
        else:
            pl, ph = _probe(g, *lo), _probe(g, *hi)
            if not (pl["valid"] and ph["valid"]):
                continue
            T = 0.5 * (lo[tax] + hi[tax])
            sides = [pl, ph]
            # the phase shared by the two fields must have the same composition on both sides (a narrow single-phase
            # band between the fields would give two different compositions: not an invariant)
            shared = s0 & s1
            if len(shared) == 1:
                b = next(iter(shared))
                xs_b = [np.asarray(p["X"][l], float) for p in sides for l, n in p["NP"].items()
                        if _base(l) == b and n > g.eps]
                if len(xs_b) == 2 and float(np.max(np.abs(xs_b[0] - xs_b[1]))) > INV_X_TOL:
                    continue
        X = {}
        for p in sides:
            for lab, n in p["NP"].items():
                if n > g.eps:
                    X.setdefault(_base(lab), []).append(np.asarray(p["X"][lab], float))
        if len(X) != 3:
            continue
        labs = sorted(X, key=lambda l: float(np.mean(X[l], axis=0)[comps.index(xel)]))
        V = [np.mean(X[l], axis=0) for l in labs]
        key = tuple(sorted(labs))
        if any(k == key and abs(t - T) < 2 * abs(ys[1] - ys[0] if tax == 1 else xs[1] - xs[0]) for k, t in found):
            continue
        found.append((key, T))
        inv["phases"].append(" + ".join(labs)); inv["T"].append(T); inv["X"].append(V)
        xv = [coord(v_) if coord else float(v_[comps.index(xel)]) for v_ in V]
        if tax == 1:
            inv["x"].append(xv); inv["y"].append([T] * 3)
        else:
            inv["x"].append([T] * 3); inv["y"].append(xv)
