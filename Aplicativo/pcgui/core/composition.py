"""Composition bases and composition paths (Claude 2026-12-12), Qt-free.

* mole <-> mass conversion of full compositions (arrays, NaN-safe), used by every plot that offers a mass basis;
* composition paths: the overall composition of each point of a calculation that is not "one mole fraction varies,
  the others fixed":
    - "mass": one element varies in mass fraction, the other mass fractions are fixed (wt.% isopleths / steps);
    - "mix":  material-to-material, (1 - f) * A + f * B, mixed in mole or in mass (Thermo-Calc "Material to Material").
  A path is a plain dict (JSON, stored in the result meta), so plots can rebuild the overall composition of any point.
Axis names: "T", "X(EL)" (mole fraction), "W(EL)" (mass fraction), "F(B)" (fraction of material B).
"""
from __future__ import annotations

import numpy as np


def mass_vector(components, masses) -> np.ndarray:
    w = np.array([float(masses.get(str(c), np.nan)) for c in components])
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        missing = [str(c) for c, m in zip(components, w) if not (np.isfinite(m) and m > 0)]
        raise ValueError(f"element masses missing in the database (ELEMENT lines) for {missing}: mass basis unavailable")
    return w


def mole_to_mass_array(X, M) -> np.ndarray:
    """X[..., component] mole fractions (rows need not sum to 1) -> mass fractions; NaN rows stay NaN."""
    X = np.asarray(X, float)
    m = X * M
    tot = np.sum(m, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return m / np.where(tot > 0, tot, np.nan)


def mass_to_mole_array(W, M) -> np.ndarray:
    W = np.asarray(W, float)
    n = W / M
    tot = np.sum(n, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / np.where(tot > 0, tot, np.nan)


def axis_element(name: str) -> str:
    return name[2:-1] if name[:2] in ("X(", "W(") and name.endswith(")") else ""


def axis_basis(name: str) -> str:
    """'mole' for X(...), 'mass' for W(...), '' for T and F(B)"""
    return {"X(": "mole", "W(": "mass"}.get(name[:2], "")


def full_from_axes(components, dependent, fixed: dict, axes: dict, n: int) -> np.ndarray:
    """Overall (or phase) compositions in ONE basis: axis elements from `axes` {el: array}, the other independent
    elements fixed at `fixed` {el: value}, the balance element 1 - sum. -> array[n, component] (NaN outside [0, 1])."""
    out = np.full((n, len(components)), np.nan)
    tot = np.zeros(n)
    for j, c in enumerate(components):
        c = str(c)
        if c == dependent:
            continue
        if c in axes:
            out[:, j] = np.asarray(axes[c], float)
        else:
            out[:, j] = float(fixed.get(c, 0.0))
        tot = tot + out[:, j]
    if dependent in [str(c) for c in components]:
        out[:, [str(c) for c in components].index(dependent)] = 1.0 - tot
    out[np.any(out < -1e-9, axis=1)] = np.nan
    return out


def convert_axis_values(components, dependent, fixed: dict, native: str, names, values, target: str, masses):
    """Coordinates of a point set given in the native basis of a calculation (native 'mole' for X axes, 'mass' for
    W axes; fixed = the fixed fractions of that basis) -> the same coordinates in `target` basis.
    names/values: the composition axes ({'NI': array, ...}). Returns {el: array}."""
    els = list(names)
    if not els:
        return {}
    if native == target:
        return {e: np.asarray(v, float) for e, v in zip(els, values)}
    n = len(np.asarray(values[0]).reshape(-1))
    full = full_from_axes(components, dependent, fixed, {e: np.asarray(v, float).reshape(-1) for e, v in zip(els, values)}, n)
    M = mass_vector(components, masses)
    conv = mole_to_mass_array(full, M) if target == "mass" else mass_to_mole_array(full, M)
    idx = [str(c) for c in components]
    return {e: conv[:, idx.index(e)].reshape(np.shape(v)) for e, v in zip(els, values)}


# ---------------------------------------------------------------------------------------------------- paths
def mix_path(A: dict, B: dict, basis: str, components, masses=None) -> dict:
    """A, B: full compositions (mole fractions, all elements, sum 1). basis 'mole' | 'mass' (mixing basis)."""
    comps = [str(c) for c in components]
    for name, m in (("A", A), ("B", B)):
        if abs(sum(m.get(c, 0.0) for c in comps) - 1.0) > 1e-6:
            raise ValueError(f"material {name}: mole fractions must sum to 1")
    p = {"kind": "mix", "components": comps, "A": {c: float(A.get(c, 0.0)) for c in comps},
         "B": {c: float(B.get(c, 0.0)) for c in comps}, "basis": basis}
    if basis == "mass":
        p["masses"] = {c: float(masses[c]) for c in comps}
    return p


def mass_path(element: str, fixed_w: dict, dependent: str, components, masses) -> dict:
    """one element varies in mass fraction, the other independent elements keep the mass fractions fixed_w"""
    comps = [str(c) for c in components]
    return {"kind": "mass", "components": comps, "element": element, "fixed": {k: float(v) for k, v in fixed_w.items()},
            "dependent": dependent, "masses": {c: float(masses[c]) for c in comps}}


def path_X(path: dict, values) -> np.ndarray:
    """overall mole fractions [n, component] along the path at the path coordinates `values` (f for 'mix', mass
    fraction of the element for 'mass'); NaN where the composition leaves the simplex"""
    comps = path["components"]
    v = np.atleast_1d(np.asarray(values, float))
    if path["kind"] == "mix":
        a = np.array([path["A"][c] for c in comps]); b = np.array([path["B"][c] for c in comps])
        if path["basis"] == "mass":
            M = np.array([path["masses"][c] for c in comps])
            wa, wb = mole_to_mass_array(a, M), mole_to_mass_array(b, M)
            W = (1.0 - v)[:, None] * wa + v[:, None] * wb
            return mass_to_mole_array(W, M)
        return (1.0 - v)[:, None] * a + v[:, None] * b
    if path["kind"] == "mass":
        M = np.array([path["masses"][c] for c in comps])
        W = full_from_axes(comps, path["dependent"], path["fixed"], {path["element"]: v}, len(v))
        return mass_to_mole_array(W, M)
    raise ValueError(f"unknown composition path {path.get('kind')}")


def independent(X_row, components, dependent: str) -> dict:
    """one overall composition row -> {element: x} of the independent elements (clipped at 0), for the solvers"""
    return {str(c): max(0.0, float(x)) for c, x in zip(components, X_row) if str(c) != dependent}
