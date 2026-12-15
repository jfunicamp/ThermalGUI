"""Robust pycalphad equilibria (from the merged-TDB project, 2026-11-14/15), as explicit functions (no global patching).

Why: with pycalphad 0.12 the default Halton sampling misses ordered basins (B2 near the liquidus of Al-Cr-Fe-Ni, C14 in
CoCrFeNiNb), by 0.2-1.8 kJ/mol, and raising pdens does not cure it reliably.
  * robust_equilibrium: ordered/dominant-species sampler for phases with >= 2 mixing sublattices + a second start at
    pdens >= 2000, keeping per point the solution with the lower GM.
  * certified_equilibrium (single points): driving-force check of every phase (driving_force.py) and re-solve seeded at the
    driving-force minimum until no phase has dG < -tol.
"""
from __future__ import annotations

import itertools

import numpy as np
import xarray as xr
from pycalphad import equilibrium as _plain_equilibrium
from pycalphad.core.utils import point_sample

_SAMPLERS: dict = {}


_LAYOUTS: dict = {}


def model_layout(dbf, comps, name):
    """Species per sublattice as instantiated by pycalphad's Model (same order as the sampler columns and as the
    site fractions in equilibrium results). Shared with labelling."""
    key = (id(dbf), tuple(sorted(str(getattr(c, "name", c)).upper() for c in comps)), name)
    if key not in _LAYOUTS:
        from .driving_force import cached_model   # Claude 2026-12-13: one Model per (database, components, phase)
        m = cached_model(dbf, comps, name)
        per: dict = {}
        for sf in m.site_fractions:
            per.setdefault(sf.sublattice_index, []).append(str(sf.species.name).upper())
        _LAYOUTS[key] = tuple(tuple(per[i]) for i in sorted(per))
    return _LAYOUTS[key]


def _subl(dbf, comps, name):
    return model_layout(dbf, comps, name)


def _needs_seed(dbf, comps, name) -> bool:
    if name not in dbf.phases:
        return False
    try:
        sl = model_layout(dbf, comps, name)
    except Exception:
        return False
    return sum(1 for s in sl if len([x for x in s if x != "VA"]) > 1) >= 2


def ordered_samplers(dbf, comps, phases) -> dict:
    """{phase: ordered sampler} for every phase with >= 2 mixing sublattices."""
    return {p: make_ordered_sampler(_subl(dbf, comps, p)) for p in phases if _needs_seed(dbf, comps, p)}


def make_ordered_sampler(subl, n_total: int = 4000, max_tuples: int = 800):
    """Halton points + points with one dominant species per mixing sublattice (all tuples; covers B2, L12 3+1, L10 2+2),
    VA kept at 1e-6, plus a small constitutional-vacancy family. Deterministic."""
    key = (subl, n_total, max_tuples)
    if key in _SAMPLERS:
        return _SAMPLERS[key]

    def ordered_sample(comp_count, pdof=10):
        base = point_sample(comp_count, pdof=pdof)
        cc = list(comp_count)
        if [len(s) for s in subl] != cc:
            return base
        rng = np.random.default_rng(12345)
        off = np.concatenate([[0], np.cumsum(cc)])
        subst = [i for i, s in enumerate(subl) if len([x for x in s if x != "VA"]) > 1]
        real = {i: [j for j, x in enumerate(subl[i]) if x != "VA"] for i in range(len(cc))}
        vac = {i: [j for j, x in enumerate(subl[i]) if x == "VA"] for i in range(len(cc))}
        tuples = list(itertools.product(*[real[i] for i in subst]))
        if len(tuples) > max_tuples:
            tuples = [tuples[k] for k in np.sort(rng.choice(len(tuples), max_tuples, replace=False))]
        n = max(25, n_total // max(1, len(tuples)))

        def block(i, m, dom=None):
            blk = np.full((m, cc[i]), 1e-6)
            if real[i]:
                blk[:, real[i]] = rng.dirichlet(np.ones(len(real[i])), size=m)
            if dom is not None:
                w = rng.uniform(0.35, 0.97, size=(m, 1))
                blk[:, real[i]] *= (1 - w)
                blk[:, dom] += w[:, 0]
            if not real[i]:
                blk[:] = 1.0
            return blk / blk.sum(axis=1, keepdims=True)

        pts = [base]
        for tup in tuples:
            P = np.empty((n, sum(cc)))
            dom = dict(zip(subst, tup))
            for i in range(len(cc)):
                P[:, off[i]:off[i + 1]] = block(i, n, dom.get(i))
            pts.append(P)
        for i in subst:
            if vac[i]:
                m = max(50, n)
                for tup in tuples[:: max(1, len(tuples) // 16)]:
                    P = np.empty((m, sum(cc)))
                    dom = dict(zip(subst, tup))
                    for k in range(len(cc)):
                        P[:, off[k]:off[k + 1]] = block(k, m, dom.get(k))
                    fv = rng.uniform(0.01, 0.1, size=m)
                    sl = P[:, off[i]:off[i + 1]]
                    sl *= (1 - fv)[:, None] / sl[:, real[i]].sum(axis=1, keepdims=True)
                    sl[:, vac[i][0]] = fv
                    P[:, off[i]:off[i + 1]] = sl / sl.sum(axis=1, keepdims=True)
                    pts.append(P)
        return np.clip(np.concatenate(pts), 1e-12, 1.0)

    _SAMPLERS[key] = ordered_sample
    return ordered_sample


def _keep_lower(best, r, tol):
    """Per point, the solution with the lower GM (both results must come from the same phase list)."""
    gb = best["GM"].fillna(np.inf); gr = r["GM"].fillna(np.inf)
    better = gr < gb - tol
    if int(better.sum()):
        best = best.assign(**{k: xr.where(better, r[k], best[k]) for k in best.data_vars
                              if set(better.dims) <= set(best[k].dims)})
    return best


def _seeded(base, pts):
    """Sampler = base sampler (or Halton) + the given constitutions (sublattice-renormalised) + jittered copies."""
    rng = np.random.default_rng(11)
    arr = np.asarray(pts, float)
    arr = np.concatenate([arr] + [arr * np.exp(rng.normal(0, 0.05, arr.shape)) for _ in range(10)])

    def s(comp_count, pdof=10):
        b = base(comp_count, pdof=pdof) if base is not None else point_sample(comp_count, pdof=pdof)
        if arr.shape[1] != b.shape[1]:
            return b
        e = np.abs(arr)
        off = np.concatenate([[0], np.cumsum(comp_count)])
        for i in range(len(comp_count)):
            e[:, off[i]:off[i + 1]] /= e[:, off[i]:off[i + 1]].sum(axis=1, keepdims=True)
        return np.concatenate([b, np.clip(e, 1e-12, 1.0)])
    return s


def _present(r, eps=1e-6):
    ph = np.asarray(r.Phase.values).reshape(-1); f = np.asarray(r.NP.values, float).reshape(-1)
    return sorted({str(p) for p, x in zip(ph, f) if str(p) and np.isfinite(x) and x > eps})


def _escape(dbf, comps, phs, conditions, best, calc_opts, pdens, tol, kw, rounds: int = 3):
    """Phase-drop escape from local minima. Each solve WITHOUT one of the present phases is a feasible state of the full
    system whose constitutions are good seeds: e.g. ALNBNI2_L21 capturing the Al that belongs in B2 (missed by a higher
    pdens and by a grid driving-force check) - without L21 the solver finds B2. The constitutions of all these solves seed
    a re-solve of the FULL phase list (so the dropped phase stays available: L21 + B2 can coexist); the lower GM is kept per
    point. Repeated (dropping the newly present phases) while it improves, at most `rounds` times."""
    if len(phs) < 2:
        return best
    seeds: dict = {}
    tried: set = set()
    for _round in range(rounds):
        present = [p for p in _present(best) if p not in tried]
        if not present:
            break
        for p in present:
            tried.add(p)
            sub = [q for q in phs if q != p]
            co = dict(calc_opts); co["pdens"] = pdens
            co["sampler"] = {q: s for q, s in (calc_opts.get("sampler") or {}).items() if q in sub}
            try:
                r = _plain_equilibrium(dbf, comps, sub, conditions, calc_opts=co, **kw)
            except Exception:
                continue
            _collect_seeds(r, seeds)
        if not seeds:
            break
        co = dict(calc_opts); co["pdens"] = pdens
        smp = dict(calc_opts.get("sampler") or {})
        for name, pts in seeds.items():
            smp[name] = _seeded(smp.get(name), pts)
        co["sampler"] = smp
        try:
            r = _plain_equilibrium(dbf, comps, phs, conditions, calc_opts=co, **kw)
        except Exception:
            break
        mu_ok = np.isfinite(r["MU"]).all(dim="component")
        r = r.assign(GM=r["GM"].where(mu_ok))           # never accept a point whose chemical potentials are not finite
        g0 = np.asarray(best["GM"].fillna(np.inf).values, float)
        best = _keep_lower(best, r, tol)
        if not np.any(np.asarray(best["GM"].fillna(np.inf).values, float) < g0 - tol):
            break
        _collect_seeds(best, seeds)
    return best


def _collect_seeds(r, seeds: dict, max_per_phase: int = 400):
    """Site fractions of every phase present at any converged point of r -> seeds[phase] (deduplicated, capped)."""
    cd = [d for d in r.Phase.dims if d != "vertex"]
    nv = r.sizes["vertex"]
    PH = r.Phase.transpose(*cd, "vertex").values.reshape(-1, nv)
    NPv = r.NP.transpose(*cd, "vertex").values.reshape(-1, nv)
    Y = r.Y.transpose(*cd, "vertex", "internal_dof").values.reshape(PH.shape[0], nv, -1)
    MU = r.MU.transpose(*cd, "component").values.reshape(PH.shape[0], -1)
    for i in range(PH.shape[0]):
        if not np.all(np.isfinite(MU[i])):
            continue
        for j in range(nv):
            name = str(PH[i, j])
            if not name or not (np.isfinite(NPv[i, j]) and NPv[i, j] > 1e-8):
                continue
            y = Y[i, j]; y = y[np.isfinite(y)]
            lst = seeds.setdefault(name, [])
            if y.size and (not lst or len(lst[0]) == y.size) and len(lst) < max_per_phase \
                    and not any(np.allclose(y, z, atol=1e-6) for z in lst):
                lst.append(y)


def robust_equilibrium(dbf, comps, phases, conditions, pdens: int = 500, second_pdens: int = 2000, tol: float = 0.5,
                       escape: bool = True, **kw):
    """Drop-in replacement for pycalphad.equilibrium with the ordered sampler, a second start and (escape=True) the
    phase-drop escape from local minima."""
    phs = [phases] if isinstance(phases, str) else list(phases)
    calc_opts = dict(kw.pop("calc_opts", None) or {})
    samplers = ordered_samplers(dbf, comps, phs)
    samplers.update(calc_opts.get("sampler") or {})     # caller-supplied samplers (e.g. certification seeds) win
    calc_opts["sampler"] = samplers
    calc_opts["pdens"] = pdens
    best = _plain_equilibrium(dbf, comps, phases, conditions, calc_opts=calc_opts, **kw)
    if second_pdens and second_pdens > pdens:
        co = dict(calc_opts); co["pdens"] = second_pdens
        best = _keep_lower(best, _plain_equilibrium(dbf, comps, phases, conditions, calc_opts=co, **kw), tol)
    if escape:
        best = _escape(dbf, comps, phs, conditions, best, calc_opts, pdens, max(tol, 2.0), kw)
    return best


def certified_equilibrium(dbf, comps, phases, conds, eq_fn=robust_equilibrium, pdens: int = 500, rounds: int = 3,
                          tol: float = 1.0, df_pdens: int = 1000, second_pdens: int = 2000, **kw):
    """Single-point certified equilibrium. Returns (result, report).
    Certified only if the equilibrium is valid (finite GM and chemical potentials) and EVERY applicable phase was checked
    with a finite minimum and none has dG < -tol. Unchecked phases are reported."""
    from .driving_force import driving_forces
    from pycalphad import variables as _v
    extra: dict = {}
    rng = np.random.default_rng(7)
    P = float(conds.get(_v.P, 101325.0))

    def sampler_with(arr):
        def s(comp_count, pdof=10):
            base = point_sample(comp_count, pdof=pdof)
            if arr.shape[1] != base.shape[1]:
                return base
            e = arr.copy()
            off = np.concatenate([[0], np.cumsum(comp_count)])
            for i in range(len(comp_count)):
                e[:, off[i]:off[i + 1]] /= e[:, off[i]:off[i + 1]].sum(axis=1, keepdims=True)
            return np.concatenate([base, e])
        return s

    r = None
    for k in range(rounds + 1):
        co = {}
        if extra:
            co["sampler"] = {p: sampler_with(np.array(pts)) for p, pts in extra.items()}
        if eq_fn is robust_equilibrium:
            r = eq_fn(dbf, comps, phases, conds, pdens=pdens, second_pdens=second_pdens, calc_opts=co, **kw)
        else:
            r = eq_fn(dbf, comps, phases, conds, calc_opts=dict(co, pdens=pdens), **kw)
        mu = dict(zip([str(e) for e in r.component.values], np.asarray(r.MU.values).reshape(-1)))
        gm = float(np.asarray(r.GM.values).reshape(-1)[0])
        if not np.isfinite(gm) or not all(np.isfinite(list(mu.values()))):
            return r, {"certified": False, "reason": "equilibrium not converged (non-finite GM or MU)",
                       "min_dG": {}, "unchecked": {}, "rounds": k}
        T = float(np.asarray(r.T.values).reshape(-1)[0])
        df, failed = driving_forces(dbf, comps, phases, T, mu, P=P, pdens=df_pdens, nstart=6)
        unchecked = {p: why for p, why in failed.items() if why != "not_applicable"}
        bad = {p: d for p, d in df.items() if not np.isfinite(d[0]) or d[0] < -tol}
        if not bad or k == rounds:
            ok = not bad and not unchecked
            return r, {"certified": ok, "min_dG": {p: round(d[0], 2) for p, d in df.items()},
                       "unchecked": unchecked, "rounds": k,
                       "reason": "" if ok else ("negative driving force remains" if bad else "phases not checked")}
        for p, (dg, x, y) in bad.items():
            y = np.asarray(y, float)
            jit = [y] + [np.clip(y * np.exp(rng.normal(0, 0.05, y.size)), 1e-12, None) for _ in range(20)]
            extra.setdefault(p, []).extend(jit)
    return r, {"certified": False, "min_dG": {}, "unchecked": {}, "rounds": rounds, "reason": "no result"}
