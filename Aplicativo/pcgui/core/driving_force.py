"""Driving-force post-check: for each phase, min over the internal constitution of GM(y) - x(y).mu (local L-BFGS on
softmax-parameterised site fractions, started from the lowest sampled points and from ordered seeds).
dG < -tol means the equilibrium is not global.

Returns {phase: (dG_min, x, y)} for checked phases and a separate {phase: reason} for phases that could not be checked
(model build failure, no finite minimum). Phases that cannot exist in the component set are 'not_applicable'.

Claude 2026-12-13 (performance, T56 profile): one Model and one PhaseRecordFactory per (database, components, phase)
and process, shared by the sampling (`calculate` with `model=`/`phase_records=`) and by the minimisation, which now
uses pycalphad's compiled energy and mole gradients instead of finite differences. A failed model build is cached
too. Same objective as before; the old code rebuilt every model in each `calculate` call.
The models are built on a view of the database that holds only the phase's own parameters (and those of its
disordered part): Model.build_phase only searches parameters by phase name, and TinyDB scans every parameter on each
search, which took most of the build time on the 13-element merged database. These models are for GM and its
derivatives (equilibrium, driving forces); do not use them for _MIX properties against other phases' reference states."""
from __future__ import annotations

import itertools

import numpy as np
from tinydb import TinyDB
from tinydb.storages import MemoryStorage
from pycalphad import Model, calculate, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.errors import DofError
from scipy.optimize import minimize

_CACHE: dict = {}


def _key(db, comps, ph):
    return id(db), tuple(sorted(str(getattr(c, "name", c)).upper() for c in comps)), ph


def _phase_db(db, ph):
    """A shallow view of `db` whose parameter table holds only the rows of `ph` and of its disordered part."""
    key = ("rows", id(db))
    rows = _CACHE.get(key)
    if rows is None:
        by: dict = {}
        for r in db._parameters.all():
            by.setdefault(r["phase_name"], []).append(r)
        rows = _CACHE[key] = (db, by)
    names = [ph.upper()]
    dis = db.phases[ph.upper()].model_hints.get("disordered_phase") if ph.upper() in db.phases else None
    if dis and dis.upper() not in names:
        names.append(dis.upper())
    sub = object.__new__(type(db))
    sub.__dict__.update(db.__dict__)
    sub._parameters = TinyDB(storage=MemoryStorage)
    sub._parameters.insert_multiple([r for n in names for r in rows[1].get(n, [])])
    return sub


def models_for(db, comps, phases):
    """{phase: cached Model} for the phases whose model builds with these components (the others are left out)."""
    out = {}
    for ph in phases:
        try:
            out[ph] = cached_model(db, comps, ph)
        except Exception:   # noqa: BLE001
            pass
    return out


def cached_model(db, comps, ph):
    """Model(db, comps, ph) built once per process; raises the build error again on later calls."""
    return _entry(db, comps, ph)["model"]


def _entry(db, comps, ph):
    key = _key(db, comps, ph)
    e = _CACHE.get(key)
    if e is None:
        try:
            m = Model(_phase_db(db, ph), comps, ph)
        except Exception as err:   # noqa: BLE001  (DofError included: cached and re-raised)
            e = {"db": db, "error": err}
        else:
            # the database is kept alive in the entry so that id(db) cannot be reused by another Database
            e = {"db": db, "model": m, "sf": list(m.site_fractions)}
        _CACHE[key] = e
    if "error" in e:
        raise e["error"]
    return e


def _record(db, comps, ph, P, T):
    """(entry, PhaseRecord) with the state variables in the record's own order."""
    e = _entry(db, comps, ph)
    if "prf" not in e:
        e["prf"] = PhaseRecordFactory(db, list(comps), {v.N: 1.0, v.P: P, v.T: T}, {ph: e["model"]})
        e["prx"] = e["prf"].get(ph)
        subl: dict = {}
        for k, s in enumerate(e["sf"]):
            subl.setdefault(s.sublattice_index, []).append(k)
        e["subl"] = [subl[i] for i in sorted(subl)]
    return e, e["prx"]


def _y(z, subl, n):
    y = np.empty(n)
    for idx in subl:
        a = z[idx] - z[idx].max(); e = np.exp(a); y[idx] = e / e.sum()
    return y


class _Objective:
    """GM(y) - x(y).mu per mole of atoms and its gradient in the softmax variables z, from formula quantities:
    (G - n.mu) / S with S = sum(n), n the moles of each element per formula unit (pycalphad's compiled functions)."""

    def __init__(self, prx, subl, els, muv, P, T):
        self.prx, self.subl = prx, subl
        nsv = prx.num_statevars
        self.nsv, self.n = nsv, prx.phase_dof
        state = {"N": 1.0, "P": float(P), "T": float(T)}
        self.dof = np.empty(nsv + self.n)
        self.dof[:nsv] = [state[str(s)] for s in prx.state_variables]
        idx = {str(e): i for i, e in enumerate(prx.nonvacant_elements)}
        # elements of mu that the phase record does not know carry no moles (as Model.moles gave 0 before)
        self.cols = [(idx[e], m) for e, m in zip(els, muv) if e in idx]
        self.xmap = [idx.get(e) for e in els]
        self.ne = len(prx.nonvacant_elements)
        self._s = np.empty(1); self._g = np.empty(nsv + self.n)

    def values(self, y):
        """(G, n per element, dG/dy, dn/dy) per formula unit."""
        d = self.dof; d[self.nsv:] = y
        self.prx.formulaobj(self._s, d); G = self._s[0]
        self.prx.formulagrad(self._g, d); dG = self._g[self.nsv:].copy()
        n = np.empty(self.ne); dn = np.empty((self.ne, self.n))
        for i in range(self.ne):
            self.prx.formulamole_obj(self._s, d, i); n[i] = self._s[0]
            self.prx.formulamole_grad(self._g, d, i); dn[i] = self._g[self.nsv:]
        return G, n, dG, dn

    def x(self, y):
        """Mole fractions in the order of the elements of mu (0 for an element the phase record does not know)."""
        _, n, _, _ = self.values(y)
        return np.array([n[i] if i is not None else 0.0 for i in self.xmap]) / n.sum()

    def __call__(self, z):
        y = _y(z, self.subl, self.n)
        G, n, dG, dn = self.values(y)
        S = n.sum()
        nmu = sum(n[i] * m for i, m in self.cols)
        dnmu = sum(dn[i] * m for i, m in self.cols) if self.cols else np.zeros(self.n)
        f = (G - nmu) / S
        gy = (dG - dnmu) / S - f * dn.sum(axis=0) / S
        gz = np.empty(self.n)
        for idx in self.subl:
            gz[idx] = y[idx] * (gy[idx] - y[idx] @ gy[idx])
        return f, gz


def driving_forces(db, comps, phases, T, mu, P=101325.0, pdens=1000, nstart=6, stop_below=None):
    """-> (checked {phase: (dG, x, y)}, unchecked {phase: reason}).
    stop_below: return as soon as one phase has a (sampled or minimised) dG below it, with the phases not yet checked
    marked 'not checked: ...'. The sampled points are real constitutions, so a sampled dG below the threshold already
    settles a certificate; all phases are sampled before any minimisation."""
    els = [e for e in sorted(mu) if e != "VA"]
    muv = np.array([mu[e] for e in els])
    if not np.all(np.isfinite(muv)):
        return {}, {p: "chemical potentials not finite" for p in phases}
    out, failed, sampled = {}, {}, []

    def stop(ph, row):
        out[ph] = row
        for q in phases:
            if q not in out and q not in failed:
                failed[q] = f"not checked: {ph} is below the plane"
        return out, failed

    for ph in phases:
        try:
            e, prx = _record(db, comps, ph, P, T)
        except DofError:
            failed[ph] = "not_applicable"; continue
        except Exception as err:                        # a real failure: the certificate must not pass silently
            failed[ph] = f"model build failed: {err}"; continue
        n = len(e["sf"])
        try:
            c = calculate(db, comps, ph, T=T, P=P, N=1, pdens=pdens, output="GM",
                          model={ph: e["model"]}, phase_records=e["prf"])
        except Exception as err:
            failed[ph] = f"sampling failed: {err}"; continue
        Y = c.Y.values.reshape(-1, c.Y.shape[-1])[:, :n]; G = c.GM.values.reshape(-1)
        X = c.X.values.reshape(-1, c.X.shape[-1])
        d = G - X @ np.array([mu[str(el)] for el in c.component.values])
        ok = np.isfinite(d)
        if not ok.any():
            failed[ph] = "no finite sampled point"; continue
        d = np.where(ok, d, np.inf)
        i = int(np.argmin(d))
        if stop_below is not None and d[i] < stop_below:
            return stop(ph, (float(d[i]), X[i], Y[i]))
        sampled.append((ph, e, prx, X, Y, d))

    for ph, e, prx, X, Y, d in sampled:
        sf, subl = e["sf"], e["subl"]
        n = len(sf)
        if n == len(subl):
            i = int(np.argmin(d)); out[ph] = (float(d[i]), X[i], Y[i]); continue
        starts = [Y[i] for i in np.argsort(d)[:nstart]]
        subst = [s for s in subl if len(s) > 1][:2]
        if len(subst) == 2:
            spec = lambda k: str(sf[k].species.name)
            names = [spec(k) for k in subst[0] if spec(k) != "VA"]
            for a, b in itertools.permutations(names, 2):
                for w in (0.6, 0.85):
                    y0 = np.full(n, 1e-3)
                    for s_idx, el in ((subst[0], a), (subst[1], b)):
                        nreal = max(1, len([q for q in s_idx if spec(q) != "VA"]) - 1)
                        for k in s_idx:
                            y0[k] = w if spec(k) == el else ((1 - w) / nreal if spec(k) != "VA" else 1e-4)
                    for s_idx in subl:
                        y0[s_idx] /= y0[s_idx].sum()
                    starts.append(y0)

        obj = _Objective(prx, subl, els, muv, P, T)
        best = (float(np.min(d)), X[int(np.argmin(d))], Y[int(np.argmin(d))])   # sampled minimum
        n_ok, errors = 0, []
        for y0 in starts:
            try:
                r = minimize(obj, np.log(np.clip(y0, 1e-12, 1)), jac=True, method="L-BFGS-B")
            except Exception as err:
                errors.append(str(err)); continue
            if not (np.isfinite(r.fun) and r.success):
                continue
            n_ok += 1
            if r.fun < best[0]:
                y = _y(r.x, subl, n)
                best = (float(r.fun), obj.x(y), y)
        if not np.isfinite(best[0]):
            failed[ph] = "no finite minimum"; continue
        if n_ok == 0:
            # without a converged minimisation the phase is unchecked; a negative sampled driving force is still
            # returned as evidence of instability (used to reseed), but it never certifies anything
            failed[ph] = "all minimisations failed" + (f" ({errors[0]})" if errors else "")
            if best[0] < 0:
                out[ph] = best
                if stop_below is not None and best[0] < stop_below:
                    return stop(ph, best)
            continue
        out[ph] = best
        if stop_below is not None and best[0] < stop_below:
            return stop(ph, best)
    return out, failed
