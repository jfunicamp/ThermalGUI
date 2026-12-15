"""Properties of each phase at every equilibrium point (Claude 2026-12-13; Thermo-Calc style GM(ph), HM(ph), SM(ph),
CPM(ph), TC(ph), BMAGN(ph), DG(ph)).

The equilibrium engines (OpenCalphad or pycalphad) return, for every stable phase, its site fractions. The pycalphad
Model of the phase evaluated at those site fractions gives the molar Gibbs energy GM(ph) (J per mole of atoms), the
Curie/Neel temperature TC, the magnetic moment BMAGN (Bohr magnetons per atom) and pycalphad's degree of ordering DOO.
HM, SM and CPM of the phase are the symbolic temperature derivatives of the model at fixed constitution
(SM = -dGM/dT, HM = GM + T*SM, CPM = -T d2GM/dT2), exact also at the breakpoints of piecewise functions.
Driving forces of ALL entered phases (also the unstable ones), DG(ph) = -min_y [GM(y) - x(y).mu] (<= 0; 0 for the
stable phases; Thermo-Calc sign), are optional because they need a minimisation per phase and point
(core/driving_force.py), several seconds per point.

The database has no molar-volume parameters, so V, density, Helmholtz energy A = G - PV and internal energy U = H - PV
(equal to G and H without volume data) and thermal expansion are not offered."""
from __future__ import annotations

import numpy as np
import xarray as xr

_CACHE: dict = {}


def _compiled(db, comps, ph):
    """-> (f(T, P, *y) -> [GM, HM, SM, CPM, TC, BMAG, DOO, NFU], n_site_fractions, names [(sublattice, species)]).
    HM, SM, CPM are the symbolic temperature derivatives of the model (exact also at the breakpoints of piecewise
    functions); NFU = moles of atoms per formula unit at the given constitution (species stoichiometry included)."""
    import symengine as se
    from pycalphad import Model, variables as v
    key = (id(db), tuple(str(c) for c in comps), ph)
    if key not in _CACHE:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = Model(db, comps, ph)
        exprs = []
        for k in ("GM", "HM", "SM", "CPM", "TC", "BMAG", "DOO", "_site_ratio_normalization"):
            try:
                e = getattr(m, k)
                exprs.append(se.sympify(e) if e is not None else se.S(np.nan))
            except Exception:  # noqa: BLE001  (a property not defined for this phase)
                exprs.append(se.S(np.nan))
        sf = list(m.site_fractions)
        f = se.Lambdify([v.T, v.P] + sf, exprs, backend="llvm")
        names = [(int(s.sublattice_index), str(s.species.name)) for s in sf]
        _CACHE[key] = (f, len(sf), names)
    return _CACHE[key]


def _raw_phase(label: str, db) -> str:
    base = label.split("#")[0]
    return base if base in db.phases else ""


def phase_values(db, comps, ph, y, T, P):
    """dict of GM, HM, SM, CPM (J/mol of atoms, J/mol/K), TC (K), BMAG, DOO, NFU (moles of atoms per formula unit)
    of phase `ph` with site fractions `y` (pycalphad internal order) at T, P."""
    f, n, _ = _compiled(db, comps, ph)
    o = np.asarray(f([T, P] + list(np.asarray(y, float)[:n])), float).ravel()
    return dict(zip(PROPS, (float(x) for x in o)))


PROPS = ("GM", "HM", "SM", "CPM", "TC", "BMAG", "DOO", "NFU")


def pure_reference_gibbs(db, comps, ph, el, T, P=101325.0):
    """GM of pure `el` in phase `ph` (J/mol), every sublattice filled with el, or with VA where el is not a
    constituent; NaN array if the phase cannot hold the pure element (Thermo-Calc reference state of AC/MU)."""
    T = np.atleast_1d(np.asarray(T, float))
    if ph not in db.phases:
        raise ValueError(f"reference phase {ph} is not in the database")
    import itertools
    f, n, names = _compiled(db, comps, ph)
    subls = sorted({s for s, _ in names})
    options = []                      # per sublattice: the admissible occupants of a pure-element state (el or VA)
    for s in subls:
        idx = {sp: k for k, (si, sp) in enumerate(names) if si == s}
        opt = [idx[x] for x in (el, "VA") if x in idx]
        if not opt:
            return np.full(T.shape, np.nan)
        options.append(opt)
    best = np.full(T.shape, np.nan)
    # Thermo-Calc convention: the most stable pure-element state of the phase (lowest GM among the endmembers
    # made of el and vacancies, at least one site with el)
    for combo in itertools.product(*options):
        if not any(names[k][1] == el for k in combo):
            continue
        y = np.zeros(n); y[list(combo)] = 1.0
        g = np.array([float(np.asarray(f([t, P] + list(y))).ravel()[0]) for t in T])
        best = np.where(np.isnan(best) | (g < best), g, best)
    return best


def annotate(ds: xr.Dataset, points: list[dict], db, comps, T, P, log=lambda s: None) -> tuple[xr.Dataset, list[str]]:
    """Adds P_<prop>[point, label] for every stable phase (NaN where the phase is absent). points: the collector's
    points (each with pt['raw'][label] = (phase, y)). T: temperature of every point. Returns (ds, warnings)."""
    labels = [str(l) for l in ds.label.values]
    n, L = ds.sizes["point"], len(labels)
    out = {k: np.full((n, L), np.nan) for k in PROPS}
    failed: dict = {}
    T = np.broadcast_to(np.asarray(T, float), (n,))
    for i, pt in enumerate(points):
        if not pt.get("valid"):
            continue
        Ti = float(pt.get("props", {}).get("T", np.nan))
        Ti = Ti if np.isfinite(Ti) else float(T[i])     # OC may have solved at T +- 0.05 K
        for lab, (ph, y) in pt.get("raw", {}).items():
            if lab not in labels or ph in failed:
                continue
            try:
                vals = phase_values(db, comps, ph, y, Ti, float(P))
            except Exception as e:  # noqa: BLE001
                failed[ph] = str(e); continue
            j = labels.index(lab)
            for k in PROPS:
                out[k][i, j] = vals[k]
    for k in PROPS:
        ds[f"P_{k}"] = (("point", "label"), out[k])
    warns = [f"phase properties of {ph} not available: {e}" for ph, e in failed.items()]
    # consistency: sum of NP * GM(ph) must give the engine's GM (pycalphad warns about magnetic order-disorder models)
    if "GM" in ds:
        NP = np.nan_to_num(ds.NP.values.astype(float))
        gsum = np.nansum(NP * np.nan_to_num(out["GM"]), axis=1)
        ok = np.isfinite(ds.GM.values) & ds.valid.values
        if ok.any():
            dev = np.abs(gsum[ok] - ds.GM.values[ok])
            if np.nanmax(dev) > 10.0:
                worst = int(np.flatnonzero(ok)[int(np.nanargmax(dev))])
                pres = [labels[j] for j in range(L) if NP[worst, j] > 1e-10]
                warns.append(f"phase properties: sum of NP*GM(phase) differs from the system GM by up to "
                             f"{np.nanmax(dev):.0f} J/mol (point {worst}, phases {', '.join(pres)}); the pycalphad model "
                             "of an order-disorder phase with magnetism may differ from the engine's")
    if warns:
        for w in warns:
            log(w)
    return ds, warns


def driving_forces_all(db, comps, phases, T, MU, components, P, valid=None, present=None,
                       progress=lambda f, s: None, cancelled=lambda: False, log=lambda s: None, Tsolved=None):
    """DG[point, phase] = -min (GM - x.mu) for every phase (Thermo-Calc sign: 0 stable, < 0 unstable).
    present[i]: set of raw phase names stable at point i (their DG is set to 0)."""
    from .driving_force import driving_forces
    n = len(T)
    out = np.full((n, len(phases)), np.nan)
    unchecked: dict = {}
    positive: list = []
    for i in range(n):
        if cancelled():
            from .calc import Cancelled
            raise Cancelled()
        if valid is not None and not valid[i]:
            continue
        mu = {c: float(MU[i, j]) for j, c in enumerate(components)}
        Ti = float(Tsolved[i]) if Tsolved is not None and np.isfinite(Tsolved[i]) else float(T[i])
        if not all(np.isfinite(list(mu.values()))):
            continue
        checked, failed = driving_forces(db, comps, phases, Ti, mu, P=float(P), pdens=500, nstart=3)
        for j, ph in enumerate(phases):
            stable = present is not None and ph in present[i]
            if ph in checked:
                dg = -float(checked[ph][0])
                if stable:                  # the equilibrium constitution itself is on the tangent plane (DG = 0)
                    dg = max(dg, 0.0)
                out[i, j] = 0.0 if abs(dg) < 1e-3 else dg
                if dg > 1.0:
                    positive.append((ph, float(T[i]), dg))
            elif stable:
                out[i, j] = 0.0
            elif failed.get(ph) != "not_applicable":
                unchecked.setdefault(ph, failed.get(ph, "?"))
        if i % 2 == 1 or i == n - 1:
            progress((i + 1) / n, f"driving forces {i + 1}/{n}")
    warns = [f"driving force of {ph} not computed: {r}" for ph, r in unchecked.items()]
    if positive:
        ph, t, dg = max(positive, key=lambda z: z[2])
        warns.append(f"{len(positive)} positive driving force(s), up to {dg:.1f} J/mol ({ph} at {t:.1f} K): another "
                     "constitution would lower the energy, the equilibrium found is not global there")
    return out, warns


def add_driving_forces(ds, points, db, comps, phases, T, P, progress=lambda f, s: None, cancelled=lambda: False,
                       log=lambda s: None):
    components = [str(c) for c in ds.component.values]
    present = [{ph for ph, _ in pt.get("raw", {}).values()} for pt in points]
    T = np.broadcast_to(np.asarray(T, float), (ds.sizes["point"],))
    Ts = np.array([float(pt.get("props", {}).get("T", np.nan)) for pt in points])
    DG, warns = driving_forces_all(db, comps, list(phases), T, ds.MU.values, components, P, ds.valid.values, present,
                                   progress, cancelled, log, Tsolved=Ts)
    ds = ds.assign_coords(dphase=list(phases))
    ds["DG"] = (("point", "dphase"), DG)
    for w in warns:
        log(w)
    return ds, warns
