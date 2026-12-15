"""Martensite start temperature (Ms) of metal alloys (Claude 2026-12-12), Qt-free.

Two families (survey, references and typical errors: pcgui/docs/Ms_models_survey.md):

* empirical equations (composition in wt.%): steels (Andrews linear and product, Steven-Haynes, Kung-Rayment, Ishida,
  Capdevila, van Bohemen, Barbier) and beta-Ti alloys (Neelakantan; Torres-Sanchez extension with Ta, Sn). They take
  the alloy of the System Definer converted to wt.% plus "additional elements" that are not in the database (C, N,
  Si, Cu, B, Sn ...), which dilute the database alloy;
* thermodynamic, from the database: Gibbs energies of the parent and product phases at the SAME composition
  (partitionless): dG(T) = G_product - G_parent.
    T0  : dG(T0) = 0 (upper bound of Ms; any parent/product pair, e.g. FCC_A1 -> BCC_A2, BCC_A2 -> HCP_A3);
    Ghosh-Olson: dG(Ms) = -(K0 + sum_i K_i x_i^0.5), K0 = 1010 J/mol, coefficients as quoted by Capdevila et al.
         (2003) from Ghosh & Olson (1994). Fe-based fcc -> bcc only; the chemical part comes from the database, so
         elements that are not in it (C, N in this project's TDB) cannot be included.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import xarray as xr

from .result import Result


# ---------------------------------------------------------------------------------------------------- empirical
@dataclass
class EmpiricalModel:
    key: str
    name: str
    family: str                         # "steel" | "beta-Ti"
    unit: str                           # temperature unit of the equation: "C" | "K"
    coef: dict                          # linear coefficients per wt.% (element symbols, capitalised)
    const: float
    base: str                           # base element of the scope ("Fe", "Ti")
    ref: str
    scope: str
    error: str
    extra: Callable | None = None       # non-linear part f(w) (°C or K, same unit)
    extra_elements: tuple = ()          # elements used by `extra`
    note: str = ""


def _vb(w):
    return -600.0 * (1.0 - math.exp(-0.96 * w.get("C", 0.0)))


def _barbier(w):
    return -601.2 * (1.0 - math.exp(-0.868 * w.get("C", 0.0)))


def _andrews_product(w):
    c = w.get("C", 0.0)
    return 217.0 * c * c - 71.5 * c * w.get("Mn", 0.0) - 67.6 * c * w.get("Cr", 0.0)


EMPIRICAL: dict[str, EmpiricalModel] = {m.key: m for m in [
    EmpiricalModel("andrews_linear", "Andrews (1965), linear", "steel", "C",
                   {"C": -423, "Mn": -30.4, "Ni": -17.7, "Cr": -12.1, "Mo": -7.5}, 539.0, "Fe",
                   "K.W. Andrews, J. Iron Steel Inst. 203 (1965) 721-727",
                   "low-alloy steels, C < 0.6 wt.%", "about +-17 to 25 °C inside its range (secondary sources)"),
    EmpiricalModel("andrews_product", "Andrews (1965), product terms", "steel", "C",
                   {"C": -453, "Ni": -16.9, "Cr": 15.0, "Mo": -9.5}, 512.0, "Fe",
                   "K.W. Andrews, J. Iron Steel Inst. 203 (1965) 721-727 (as tabulated by Kim et al., ISIJ Int. 57 "
                   "(2017) 2229)", "low-alloy steels", "similar to the linear form",
                   extra=_andrews_product, extra_elements=("C", "Mn", "Cr"), note="Mn enters only through C*Mn"),
    EmpiricalModel("steven_haynes", "Steven & Haynes (1956)", "steel", "C",
                   {"C": -474, "Mn": -33, "Cr": -17, "Ni": -17, "Mo": -21}, 561.0, "Fe",
                   "W. Steven, A.G. Haynes, J. Iron Steel Inst. 183 (1956) 349-359",
                   "low-alloy steels, C 0.1-0.55 wt.%", "about +-15 to 25 °C inside its range"),
    EmpiricalModel("kung_rayment", "Kung & Rayment (1982)", "steel", "C",
                   {"C": -423, "Mn": -30.4, "Si": -7.5, "Cr": -12.1, "Ni": -17.7, "Mo": -7.5, "Co": 10.0}, 539.0, "Fe",
                   "C.Y. Kung, J.J. Rayment, Metall. Trans. A 13 (1982) 328-331 (Andrews with Si and Co terms)",
                   "low-alloy steels (Andrews range) with Si, Co", "as Andrews"),
    EmpiricalModel("ishida", "Ishida (1995)", "steel", "C",
                   {"C": -330, "Al": 2, "Co": 7, "Cr": -14, "Cu": -13, "Mn": -23, "Mo": -5, "Nb": -4, "Ni": -13,
                    "Si": -7, "Ti": 3, "V": 4, "W": 0}, 545.0, "Fe",
                   "K. Ishida, J. Alloys Compd. 220 (1995) 126-131",
                   "steels incl. stainless (derived from binary Fe-X data)", "not given here; widely used for stainless steels"),
    EmpiricalModel("capdevila", "Capdevila et al. (2002)", "steel", "K",
                   {"C": -302.6, "Mn": -30.6, "Ni": -16.6, "Cr": -8.9, "Mo": 2.4, "Cu": -11.3, "Co": 8.58, "W": 7.4,
                    "Si": -14.5}, 764.2, "Fe",
                   "C. Capdevila, F.G. Caballero, C. Garcia de Andres, ISIJ Int. 42 (2002) 894-902",
                   "engineering steels (Bayesian neural-network analysis, linearised)", "about +-25 K (authors)"),
    # coefficients checked against Eq. (10) of the paper (J-STAGE open access), 2026-12-12
    EmpiricalModel("van_bohemen", "van Bohemen (2012), exponential C", "steel", "C",
                   {"Mn": -31, "Si": -13, "Cr": -10, "Ni": -18, "Mo": -12}, 565.0, "Fe",
                   "S.M.C. van Bohemen, Mater. Sci. Technol. 28 (2012) 487-495",
                   "steels with 0.1-1.9 wt.% C and < 7 wt.% other elements", "about +-20 °C (author)",
                   extra=_vb, extra_elements=("C",)),
    EmpiricalModel("barbier", "Barbier (2014)", "steel", "C",
                   {"Mn": -34.4, "Si": -13.7, "Cr": -9.2, "Ni": -17.3, "Mo": -15.4, "V": 10.8, "Co": 4.7, "Al": -1.4,
                    "Cu": -16.3, "Nb": -361, "Ti": -2.44, "B": -3448}, 545.0, "Fe",
                   "D. Barbier, Adv. Eng. Mater. 16 (2014) 122-127",
                   "low-alloy and microalloyed steels", "about +-20 °C (author)",
                   extra=_barbier, extra_elements=("C",)),
    EmpiricalModel("neelakantan_ti", "Neelakantan et al. (2009), beta-Ti", "beta-Ti", "C",
                   {"Fe": -150, "Cr": -96, "Mo": -49, "V": -37, "Nb": -17, "Zr": -7, "Al": 15}, 883.0, "Ti",
                   "S. Neelakantan, P.E.J. Rivera-Diaz-del-Castillo, S. van der Zwaag, Scripta Mater. 60 (2009) "
                   "611-614 (equation as reproduced by Torres-Sanchez et al. 2021)",
                   "beta / metastable-beta Ti alloys (fitted to binaries and multicomponent data)",
                   "good for binaries; multicomponent errors of several tens of K"),
    EmpiricalModel("torres_sanchez_ti", "Neelakantan + Ta, Sn (Torres-Sanchez 2021)", "beta-Ti", "C",
                   {"Fe": -150, "Cr": -96, "Mo": -49, "V": -37, "Nb": -17, "Ta": -12, "Zr": -7, "Sn": -3, "Al": 15},
                   883.0, "Ti",
                   "C. Torres-Sanchez et al., J. Mech. Behav. Biomed. Mater. 124 (2021) 104858, eq. (3)",
                   "beta-Ti alloys with Ta and Sn (Mo/Al equivalents)", "not quantified (design use)"),
]}

STEEL_ELEMENTS_TOL = 0.1       # wt.%: an element above this that the model does not contain gives a warning


def evaluate_empirical(key: str, wt: dict) -> dict:
    """wt: composition in wt.% of every element (capitalised symbols, sum 100). -> {Ms_K, warnings}"""
    m = EMPIRICAL[key]
    w = {k.capitalize(): float(v) for k, v in wt.items()}
    warn = []
    base = w.get(m.base, 0.0)
    need = 75.0 if m.family == "steel" else 50.0
    if base < need:     # another alloy family: the equation means nothing here (no number, only the reason)
        return {"Ms_K": None, "warnings": [f"not applicable: {m.base} = {base:.1f} wt.% < {need:g} "
                                           f"({m.family} equation)"]}
    known = set(m.coef) | set(m.extra_elements) | {m.base}
    ignored = [f"{e} {v:.3g}" for e, v in w.items() if e not in known and v > STEEL_ELEMENTS_TOL]
    if ignored:
        warn.append("not in this equation (ignored): " + ", ".join(ignored) + " wt.%")
    ms = m.const + sum(c * w.get(e, 0.0) for e, c in m.coef.items())
    if m.extra:
        ms += m.extra(w)
    if m.unit == "C":
        ms += 273.15
    if ms <= 0:
        warn.append(f"the equation gives {ms:.0f} K, below 0 K: no athermal martensite expected")
        return {"Ms_K": None, "warnings": warn}
    return {"Ms_K": float(ms), "warnings": warn}


# ---------------------------------------------------------------------------------------------------- thermodynamic
GHOSH_OLSON_K0 = 1010.0
GHOSH_OLSON_K = {"C": 4009.0, "SI": 1879.0, "MN": 1980.0, "NI": 172.0, "MO": 1418.0, "CR": 1868.0, "V": 1618.0,
                 "CU": 752.0, "W": 714.0, "NB": 1653.0, "N": 3097.0, "CO": -352.0}


def ghosh_olson_critical(X: dict) -> tuple[float, list]:
    """critical driving force -dG_crit (J/mol, positive) for mole fractions X {ELEMENT: x}. -> (value, warnings)"""
    warn = []
    tot = GHOSH_OLSON_K0
    for el, x in X.items():
        el = el.upper()
        if el == "FE" or x <= 0:
            continue
        if el not in GHOSH_OLSON_K:
            if x > 1e-3:
                warn.append(f"no Ghosh-Olson friction coefficient for {el} (counted as 0)")
            continue
        tot += GHOSH_OLSON_K[el] * math.sqrt(x)
    return tot, warn


def site_fractions_for(db, comps, phase: str, X: dict):
    """site fractions of `phase` at the partitionless composition X (one substitutional sublattice, the others
    vacancy-only or containing VA). -> 1-D array in pycalphad's site-fraction order."""
    from pycalphad import Model
    mod = Model(db, comps, phase)
    sf = list(mod.site_fractions)
    subl = {}
    for k, s in enumerate(sf):
        subl.setdefault(s.sublattice_index, []).append(k)
    y = np.zeros(len(sf))
    els = {e.upper() for e, x in X.items() if x > 0}
    host = None
    for i, idx in subl.items():
        species = {str(sf[k].species.name).upper() for k in idx}
        if els <= species:
            host = i
            break
    if host is None:
        raise ValueError(f"{phase}: no sublattice holds all the elements {sorted(els)}")
    for i, idx in subl.items():
        if i == host:
            for k in idx:
                y[k] = max(float(X.get(str(sf[k].species.name).upper(), 0.0)), 1e-12)
        else:
            names = [str(sf[k].species.name).upper() for k in idx]
            if "VA" not in names:
                raise ValueError(f"{phase}: sublattice {i} has no vacancies; partitionless G is not defined here")
            for k in idx:
                y[k] = 1.0 if str(sf[k].species.name).upper() == "VA" else 1e-12
        y[idx] /= y[idx].sum()
    return y


def phase_gibbs(db, comps, phase: str, X: dict, temps, P=101325.0) -> np.ndarray:
    """molar Gibbs energy (J/mol of atoms) of `phase` at the fixed composition X over `temps`"""
    from pycalphad import calculate
    y = site_fractions_for(db, comps, phase, X)
    r = calculate(db, comps, phase, T=np.asarray(temps, float), P=P, N=1, points=np.array([y]), output="GM")
    return np.asarray(r.GM.values, float).reshape(-1)


def _roots(T, f, downward=False):
    """temperatures where f crosses zero (linear interpolation between grid points), highest first.
    downward=True keeps only the crossings where f goes from > 0 (higher T) to <= 0 (lower T), i.e. where the
    product becomes favoured on cooling."""
    out = []
    for i in range(len(T) - 1):
        a, b = f[i], f[i + 1]          # a at the lower T, b at the higher T
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        if a == 0 or a * b < 0 or (i == len(T) - 2 and b == 0):
            if downward and not (b > 0 or (b == 0 and a < 0)):
                continue
            t = T[i] + (T[i + 1] - T[i]) * a / (a - b) if a != b else T[i]
            if not out or abs(out[-1] - t) > 1e-9:
                out.append(t)
    return sorted(out, reverse=True)


def calc_ms(system, X: dict, wt: dict, models: list, parent: str = "FCC_A1", product: str = "BCC_A2",
            T_min: float = 50.0, T_max: float = 1500.0, T_step: float = 2.0, P: float = 101325.0,
            log: Callable = lambda s: None, cancelled: Callable = lambda: False) -> Result:
    """X: mole fractions of the database elements (all, sum 1); wt: wt.% of every element incl. the additional ones.
    models: keys of EMPIRICAL plus 't0' and 'ghosh_olson'."""
    from .system import load_database
    rows = []
    n = max(2, int(round((T_max - T_min) / T_step)) + 1)
    T = np.linspace(T_min, T_max, n)       # both ends included, never beyond T_max
    dG = np.full_like(T, np.nan)
    crit = None
    thermo = [m for m in models if m in ("t0", "ghosh_olson")]
    warns = []
    if thermo:
        if not system.tdb_path:
            raise ValueError("no database selected")
        db = load_database(system.tdb_path)
        comps = sorted(system.elements) + ["VA"]
        for ph in (parent, product):
            if ph not in db.phases:
                raise ValueError(f"phase {ph} is not in the database")
        log(f"Gibbs energies of {parent} and {product} at the alloy composition, {len(T)} temperatures")
        gp = phase_gibbs(db, comps, parent, X, T, P)
        if cancelled():
            from .calc import Cancelled
            raise Cancelled()
        gq = phase_gibbs(db, comps, product, X, T, P)
        dG = gq - gp
        t0 = _roots(T, dG, downward=True)
        T0 = t0[0] if t0 else None
        if "t0" in thermo:
            w = [] if T0 is not None else [f"dG does not change sign in {T_min:g}-{T_max:g} K"]
            if len(t0) > 1:
                w.append(f"{len(t0)} crossings: {', '.join(f'{t:.1f}' for t in t0)} K (highest shown)")
            rows.append({"key": "t0", "model": f"T0 ({parent} = {product})", "family": "thermodynamic",
                         "Ms_K": T0, "warnings": w, "scope": "upper bound of Ms (partitionless, no barrier)",
                         "error": "exact for the database; Ms lies below T0", "ref": "database Gibbs energies"})
        if "ghosh_olson" in thermo:
            crit, w = ghosh_olson_critical(X)
            fe = X.get("FE", X.get("Fe", 0.0))
            if fe < 0.5:
                w.append(f"x(Fe) = {fe:.2f}: the model was fitted to Fe-based alloys")
            supported = (parent.upper().startswith(("FCC", "A1_FCC")) and
                         product.upper().startswith(("BCC", "A2_BCC")))
            if not supported:
                w.append(f"not applicable: the model is defined for fcc -> bcc only ({parent} -> {product} chosen)")
            extra = [e for e, v in wt.items() if e.upper() not in X and v > 0]
            if extra:
                w.append(f"{', '.join(extra)} not in the database: not in dG nor in the friction term")
            ms = _roots(T, dG + crit, downward=True) if supported else []
            if supported and not ms:
                w.append(f"-dG never reaches the critical value {crit:.0f} J/mol in {T_min:g}-{T_max:g} K")
            rows.append({"key": "ghosh_olson", "model": "Ghosh-Olson critical driving force", "family": "thermodynamic",
                         "Ms_K": ms[0] if ms else None, "warnings": w,
                         "scope": "Fe-based fcc -> bcc (fitted on Fe-X binaries, 2-28 wt.% substitutional)",
                         "error": "about +-40 K (authors)", "dG_crit": crit,
                         "ref": "G. Ghosh, G.B. Olson, Acta Metall. Mater. 42 (1994) 3361-3370; coefficients as in "
                                "Capdevila et al., Mater. Sci. Technol. 19 (2003) 581"})
    for key in models:
        if key in EMPIRICAL:
            m = EMPIRICAL[key]
            r = evaluate_empirical(key, wt)
            if m.note and r["Ms_K"] is not None:
                r["warnings"].append(m.note)
            rows.append({"key": key, "model": m.name, "family": m.family, "Ms_K": r["Ms_K"], "warnings": r["warnings"],
                         "scope": m.scope, "error": m.error, "ref": m.ref})
    for r in rows:
        if r["Ms_K"] is not None:
            log(f"{r['model']}: Ms = {r['Ms_K']:.1f} K ({r['Ms_K'] - 273.15:.1f} °C)")
    ds = xr.Dataset({"dG": (("T",), dG)}, coords={"T": T})
    meta = {"models": rows, "X": X, "wt": wt, "parent": parent, "product": product, "dG_crit": crit,
            "elements": sorted(system.elements), "warnings": warns}
    return Result("ms", ds, meta, warnings=[f"{r['model']}: {w}" for r in rows for w in r["warnings"]])
