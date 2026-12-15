"""OpenCalphad engine for single-point and step equilibria (Claude 2026-11-26).

Uses OpenCalphad 7.004 with source fixes (engines/opencalphad/oc_fixes_20261127.patch) through pyOC,
compiled for this .venv by engines/opencalphad/build_win.sh (MSYS2 UCRT64 gfortran). The TDB is converted once per
element set by engines/opencalphad/build/tdb4oc.py (long lines wrapped; phases with an empty sublattice dropped;
missing degrees of composition-dependent ternaries and the ternary node of each quaternary written as zero), so the
OC Gibbs energies equal pycalphad's.

points() returns the same per-point arrays as calc._flatten() (phase, NP, X, Y in pycalphad's sublattice layout, MU,
props GM/HM/SM), so labelling, mass-balance checks, tables and plots are shared with the pycalphad engine.
Robustness (OC's global minimiser can stop in a local minimum): on error the database is re-read and T is shifted by
+-0.05 K; then a continuation from T+10/-10/+25 K without the grid; if B2_BCC is allowed but not ordered, a second
solve starts from an ordered B2 (Al on sublattice 1, Ni/Co on 2) and the lower Gibbs energy wins. Finally a basin search
(engines/opencalphad/oc_basin.py, 2026-11-27) restarts from other site occupations of the stable ordered phases (mu with
Co instead of Cr on the first sublattice ...) and from refined constitutions of the metastable phases; the lowest Gibbs
energy wins (OCSession(..., basin=False) turns it off).
OC keeps global state: one equilibrium at a time per process (the pcgui worker runs one job at a time).
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

ENGINE_DIR = Path(__file__).resolve().parents[2] / "engines" / "opencalphad"
BUILD = ENGINE_DIR / "build"
CACHE = ENGINE_DIR / "cache"
TOL_ORDER = 0.01
_LOCK = threading.Lock()
_STATE: dict = {"key": None}
_DEBUG = bool(os.environ.get("OC_BASINDEBUG"))


def available() -> tuple[bool, str]:
    pyd = list(BUILD.glob("_rawpyOC*.pyd")) + list(BUILD.glob("_rawpyOC*.so"))
    if not pyd:
        return False, f"pyOC not built: run engines/opencalphad/build_win.sh (expected in {BUILD})"
    return True, str(pyd[0])


def _ensure_stdio():
    """OC (Fortran) writes progress to units 5/6. Under pythonw.exe (the pcgui worker) there is no console: the
    gfortran runtime cannot write to unit 6 and aborts the whole process (exit 0xC0000409, reported by the GUI as
    "process died (out of memory?)"). Point the C-level descriptors 0/1/2 at files before loading OC."""
    bad = sys.stdout is None or sys.stderr is None
    if not bad:
        try:
            os.fstat(1); os.fstat(2)
        except OSError:
            bad = True
    if not bad:
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    out = os.open(str(CACHE / "oc_output.log"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.dup2(out, 1)
    os.dup2(out, 2)
    try:
        os.fstat(0)
    except OSError:
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)


def _pyoc():
    if str(BUILD) not in sys.path:
        _ensure_stdio()
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(BUILD))
        sys.path.insert(0, str(BUILD))
    import pyOC
    return pyOC


def _pyoc_raw():
    _pyoc()
    from rawpyOC import rawopencalphad
    return rawopencalphad


def _oc_basin():
    """engines/opencalphad/oc_basin.py (copied into build/); None for an older build without it"""
    _pyoc()
    try:
        import oc_basin
    except ImportError:
        return None
    return oc_basin


def converted_tdb(path: str, elements) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    src = Path(path)
    els = ",".join(sorted(e.upper() for e in elements if e.upper() != "VA"))
    tool = BUILD / "tdb4oc.py"
    h = hashlib.sha1(src.read_bytes() + els.encode() + tool.read_bytes()).hexdigest()[:16]
    dst = CACHE / f"{src.stem}_{h}.TDB"
    if not dst.exists():
        tmp = CACHE / f"{src.stem}_{h}.{os.getpid()}.tmp"
        # all three streams are given: under pythonw (the GUI) an inherited stderr is invalid, and any
        # tdb4oc warning then ends the child with exit status 120
        r = subprocess.run([sys.executable, str(tool), str(src), str(tmp), "--elements", els],
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode:
            msg = r.stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(f"tdb4oc could not prepare {src.name} for OpenCalphad (exit {r.returncode})"
                               + (f":\n{msg[-2000:]}" if msg else ""))
        tmp.replace(dst)
    return dst


def _base(name: str) -> str:
    return re.sub(r"(_AUTO)?#\d+$", "", name.strip())


def _equal_subl(subl, k) -> bool:
    s = subl[:k]
    keys = set().union(*s) if s else set()
    return all(abs(a.get(c, 0.0) - b.get(c, 0.0)) < TOL_ORDER for i, a in enumerate(s) for b in s[:i] for c in keys)


class OCSession:
    """One loaded database + element set + phase selection; solve(T, X) -> dict or None."""

    def __init__(self, tdb_path: str, elements, phases, basin: bool = True):
        self.tdb = str(tdb_path)
        self.elements = tuple(sorted(e.upper() for e in elements if e.upper() != "VA"))
        self.phases = [p.upper() for p in phases]
        self.basin = basin and hasattr(_pyoc_raw(), "pygridcand") and _oc_basin() is not None

    def _load(self):
        key = (self.tdb, self.elements, tuple(self.phases))
        if _STATE["key"] == key:
            return _STATE["oc"]
        pyOC = _pyoc()
        oc = pyOC.opencalphad
        file = converted_tdb(self.tdb, self.elements)
        if file.is_relative_to(Path.cwd()):
            file = file.relative_to(Path.cwd())
        oc.readtdb(str(file), self.elements)
        oc.setPressure(1e5)
        from rawpyOC import rawopencalphad as raw
        n = raw.pytqgnp(oc._OpenCalphad__eq)
        known = set()
        for i in range(1, n + 1):
            nm = raw.pytqgpn(i, oc._OpenCalphad__eq)
            known.add(_base((nm.decode() if isinstance(nm, bytes) else nm)))
        wanted = [p for p in self.phases if p in known]
        raw.pytqphsts(-1, int(pyOC.PhaseStatus.Suspended), 0.0, oc._OpenCalphad__eq)
        if wanted:
            oc.setPhasesStatus(tuple(wanted), pyOC.PhaseStatus.Entered)
        _STATE.update(key=key, oc=oc, gm=pyOC.GridMinimizerStatus, raw=raw, entered=set(wanted))
        return oc

    def _solve(self, T, X, P, grid=True):
        oc = self._load()
        oc.setPressure(P)
        oc.setElementMolarAmounts(X)
        oc.setTemperature(T)
        oc.calculateEquilibrium(_STATE["gm"].On if grid else _STATE["gm"].Off)
        err = oc.getErrorCode()
        if err:
            oc.resetErrorCode()
            _STATE["key"] = None
            return None, err
        return oc, 0

    def _ordered_b2_start(self, oc):
        raw = _STATE["raw"]
        eq = oc._OpenCalphad__eq
        tup = raw.pytqgpi("B2_BCC", eq)
        cinsub = np.zeros(10, np.int32); spix = np.zeros(300, np.int32); y = np.zeros(300); sites = np.zeros(10)
        extra = np.zeros(10)
        nsub = raw.pytqgphc1(tup, cinsub, spix, y, sites, extra, eq)
        names = []
        for k in range(int(cinsub[:nsub].sum())):
            c = raw.pytqgpcn2(tup, k + 1)
            names.append((c.decode() if isinstance(c, bytes) else c).strip())
        new, k = [], 0
        for s in range(nsub):
            sl = names[k:k + cinsub[s]]
            k += cinsub[s]
            if s == 0:
                w = {c: (8.0 if c == "AL" else 0.0 if c == "VA" else 1.0) for c in sl}
            elif s == 1:
                w = {c: (4.0 if c in ("NI", "CO") else 0.0 if c == "VA" else 1.0) for c in sl}
            else:
                w = {c: 1.0 for c in sl}
            tot = sum(w.values()) or 1.0
            new += [max(w[c] / tot, 1e-6) for c in sl]
        raw.pytqsphc1(tup, np.array(new), extra, eq)

    def _restore(self, oc, state):
        _oc_basin().restore(oc, _STATE["raw"], oc._OpenCalphad__eq, state, _STATE.get("entered") or None, _base)

    def _basin_search(self, oc, first, T):
        """Basin search after the equilibrium (engines/opencalphad/oc_basin.py): start constitutions from the grid for
        the stable phases with two or more mixed sublattices and from the current constitution of the entered
        metastable phases, refined at the final chemical potentials; every one below the tangent plane is used as a
        restart without the grid, from the best state found so far. The lowest Gibbs energy wins."""
        raw = _STATE["raw"]; eq = oc._OpenCalphad__eq
        best = _oc_basin().basin_search(oc, raw, eq, first, T, _STATE.get("entered") or None, self._read,
                                       lambda st: self._restore(oc, st), _STATE["gm"].Off, base=_base, debug=_DEBUG)
        if not best.pop("state_restored", True):
            _STATE["key"] = None
        return best

    @staticmethod
    def _read(oc):
        res = oc.getPhasesAtEquilibrium()
        amounts, const, xel = (res.getPhaseMolarAmounts(), res.getPhaseConstituentComposition(),
                               res.getPhaseElementComposition())
        raw = _STATE.get("raw"); eq = oc._OpenCalphad__eq
        phases = []
        for name, amount in amounts.items():
            amount = float(amount)
            if not np.isfinite(amount) or amount <= 0:
                continue
            c = const.get(name, {})
            subl = [c[k] for k in sorted(c, key=lambda s: int(s.split()[-1]))] if c and "sublattice 0" in c else [c]
            y = afu = None
            ob = _oc_basin() if raw is not None else None
            if ob is not None:
                y, afu = ob.phase_info(raw, eq, raw.pytqgpi(name, eq))
            phases.append(dict(name=_base(name), tname=name, y=y, afu=afu, amount=amount,
                               x={k: float(v) for k, v in xel.get(name, {}).items()},
                               subl=[{k: float(v) for k, v in s.items()} for s in subl]))
        mu = {k: float(v) for k, v in oc.getChemicalPotentials().items()}
        out = dict(phases=phases, MU=mu, GM=float(oc.getGibbsEnergy()))
        # N = 1 mol in every call, so the system H is the molar value; tqgetv has no S/SM symbol: SM = (HM - GM)/T.
        # A failed getter leaves the OC error code set and every later condition fails: always reset it.
        try:
            out["HM"] = float(oc.getScalarResult("H"))
        except Exception:  # noqa: BLE001
            out["HM"] = np.nan
        if oc.getErrorCode():
            oc.resetErrorCode()
            out["HM"] = np.nan
        T = float(oc.getScalarResult("T"))
        if oc.getErrorCode():
            oc.resetErrorCode()
            T = np.nan
        out["SM"] = (out["HM"] - out["GM"]) / T if np.isfinite(out["HM"]) and T and np.isfinite(T) else np.nan
        out["T"] = T          # the temperature actually solved (solve() may retry at T +- 0.05 K)
        return out

    def solve(self, T: float, X: dict, P: float = 1e5):
        with _LOCK:
            oc, err = self._solve(T, X, P)
            for dt in (0.0, 0.05, -0.05):
                if oc is not None:
                    break
                oc, err = self._solve(T + dt, X, P)
            for up in (10.0, -10.0, 25.0):
                if oc is not None:
                    break
                near, _ = self._solve(T + up, X, P)
                if near is not None:
                    oc, err = self._solve(T, X, P, grid=False)
            if oc is None:
                return None
            first = self._read(oc)
            state_is_first = True
            if ("B2_BCC" in _STATE.get("entered", ())) and "AL" in X:
                b2 = [p for p in first["phases"] if p["name"] == "B2_BCC" and not _equal_subl(p["subl"], 2)]
                if not b2:
                    try:
                        self._ordered_b2_start(oc)
                        oc.calculateEquilibrium(_STATE["gm"].Off)
                        if not oc.getErrorCode() and oc.getGibbsEnergy() < first["GM"] - 1e-3:
                            first = self._read(oc)
                        else:
                            oc.resetErrorCode()
                            state_is_first = False
                    except Exception:  # noqa: BLE001
                        oc.resetErrorCode()
                        state_is_first = False
                    # no reload needed: the next point starts with the global grid minimiser anyway
            if self.basin:
                try:
                    if not state_is_first:
                        self._restore(oc, first)
                        oc.calculateEquilibrium(_STATE["gm"].Off)
                        if oc.getErrorCode():
                            oc.resetErrorCode()
                            return first
                    first = self._basin_search(oc, first, T)
                except Exception:  # noqa: BLE001
                    oc.resetErrorCode()
                    _STATE["key"] = None
            return first

    def solve_from(self, T: float, X: dict, P: float, state: dict):
        """Equilibrium at (T, X) started from another equilibrium `state` (a solve() result: stable phases with their
        constitutions and amounts), without the grid minimiser: continuation from a neighbouring point, the escape from
        a local minimum that the basin search keeps (it varies the constitutions, not the phase set). None on failure."""
        if _oc_basin() is None:
            return None
        with _LOCK:
            oc = self._load()
            try:
                oc.setPressure(P)
                oc.setElementMolarAmounts(X)
                oc.setTemperature(T)
                self._restore(oc, state)
                oc.calculateEquilibrium(_STATE["gm"].Off)
                if oc.getErrorCode():
                    oc.resetErrorCode()
                    _STATE["key"] = None
                    return None
                return self._read(oc)
            except Exception:  # noqa: BLE001
                oc.resetErrorCode()
                _STATE["key"] = None
                return None

    def cold_restart(self, db, T: float, X: dict, P: float):
        """Retry a failed point from nearby equilibria and check the solution at T."""
        from .driving_force import driving_forces

        mass_tol, force_tol = 1e-6, 0.1  # mol fraction, J/mol
        last_error = "no seed converged at the target temperature"
        with _LOCK:
            try:
                for offset in (-35, -55, -85, -120, -160, -220, -300, 50):
                    seed = T + offset
                    if seed <= 0:
                        continue
                    # Reload before each seed, then continue on that state without the grid.
                    _STATE["key"] = None
                    oc, _ = self._solve(seed, X, P)
                    if oc is None:
                        continue
                    oc, _ = self._solve(T, X, P, grid=False)
                    if oc is None:
                        continue
                    result = self._read(oc)
                    detail, mu = result["phases"], result["MU"]
                    if (not detail or not math.isfinite(result["GM"])
                            or not all(math.isfinite(mu.get(e, math.nan)) for e in X)):
                        last_error = "nonfinite or empty equilibrium"
                        continue
                    errors = [abs(sum(p["amount"] * p["x"].get(e, 0.0) for p in detail) - xi)
                              for e, xi in X.items()]
                    errors.append(abs(sum(p["amount"] for p in detail) - 1))
                    if not all(math.isfinite(e) and e <= mass_tol for e in errors):
                        last_error = "mass balance failed"
                        continue
                    if abs(result["GM"] - sum(xi * mu[e] for e, xi in X.items())) > force_tol:
                        last_error = "Gibbs energy differs from the tangent plane"
                        continue
                    checked, failed = driving_forces(db, [*self.elements, "VA"], self.phases, T,
                                                     {e: mu[e] for e in self.elements}, P, pdens=500,
                                                     stop_below=-force_tol)
                    forces = [row[0] for row in checked.values()]
                    # Claude 2026-12-13: a phase below the plane fails the seed first; driving_forces then stops early
                    # and leaves the other phases unchecked (same outcome, without minimising them)
                    if any(math.isfinite(dg) and dg < -force_tol for dg in forces):
                        last_error = f"unstable tangent plane (minimum driving force: {min(forces):.4g} J/mol)"
                        continue
                    unchecked = set(failed) | (set(self.phases) - checked.keys())
                    if unchecked:
                        last_error = f"unchecked driving forces: {', '.join(sorted(unchecked))}"
                        continue
                    if not forces or not all(math.isfinite(dg) and dg >= -force_tol for dg in forces):
                        last_error = f"unstable tangent plane (minimum driving force: {min(forces, default=math.nan):.4g} J/mol)"
                        continue
                    result["oc_restart"] = {"target_K": T, "seed_K": seed, "max_mass_error": max(errors),
                                            "min_driving_force_J_mol": min(forces)}
                    return result
            finally:
                _STATE["key"] = None
        raise RuntimeError(f"OC restart failed at {T:g} K: {last_error}")


def points(system, db, comps, phases, layout, conds_list, P=1e5):
    """conds_list: [(T, {element: x for independent elements})] -> (ph, NP, X, Y, MU, props) as calc._flatten.
    layout(phase) -> (species per sublattice, offsets) from the pcgui Labeller (pycalphad Model layout)."""
    elements = [str(c) for c in comps if str(c) != "VA"]
    components = sorted(elements)
    sess = OCSession(system.tdb_path, elements, phases)
    n = len(conds_list)
    results = []
    for T, X in conds_list:
        full = dict(X)
        dep = [e for e in components if e not in full]
        if len(dep) == 1:
            full[dep[0]] = max(0.0, 1.0 - sum(full.values()))
        results.append(sess.solve(float(T), {k: float(v) for k, v in full.items()}, P))
    nv = max([len(r["phases"]) for r in results if r] + [1])
    dof = 1
    for p in phases:
        try:
            dof = max(dof, int(layout(p)[1][-1]))
        except Exception:  # noqa: BLE001
            pass
    ph = np.full((n, nv), "", dtype=object)
    NP = np.full((n, nv), np.nan); Xa = np.full((n, nv, len(components)), np.nan)
    Y = np.full((n, nv, dof), np.nan); MU = np.full((n, len(components)), np.nan)
    props = {k: np.full(n, np.nan) for k in ("GM", "HM", "SM", "T")}     # T: the temperature actually solved
    for i, r in enumerate(results):
        if not r:
            continue
        for k in props:
            props[k][i] = r.get(k, np.nan)
        MU[i] = [r["MU"].get(c, np.nan) for c in components]
        for k, p in enumerate(r["phases"]):
            ph[i, k] = p["name"]; NP[i, k] = p["amount"]
            Xa[i, k] = [p["x"].get(c, 0.0) for c in components]
            try:
                sl, off = layout(p["name"])
            except Exception:  # noqa: BLE001
                continue
            yv = []
            for j, species in enumerate(sl):
                src = p["subl"][j] if j < len(p["subl"]) else {}
                yv += [src.get(str(s).upper(), 0.0) for s in species]
            Y[i, k, :len(yv)] = yv
    return ph, NP, Xa, Y, MU, props
