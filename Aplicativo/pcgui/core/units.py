"""Unit conversions at the GUI boundary. Internally everything is SI: K, Pa, mole fraction, J/mol."""
from __future__ import annotations

T_UNITS = ("K", "°C")
P_UNITS = ("Pa", "bar", "atm")
COMP_UNITS = ("mole fraction", "at.%", "mass fraction", "wt.%")

_P = {"Pa": 1.0, "bar": 1.0e5, "atm": 101325.0}


def t_to_K(value: float, unit: str) -> float:
    return value + 273.15 if unit == "°C" else value


def t_from_K(value: float, unit: str) -> float:
    return value - 273.15 if unit == "°C" else value


def p_to_Pa(value: float, unit: str) -> float:
    return value * _P[unit]


def mole_to_mass(xfracs: dict[str, float], dependent: str, masses: dict[str, float]) -> dict[str, float]:
    """Inverse of mass_to_mole (independent elements only)."""
    x = dict(xfracs)
    x[dependent] = 1.0 - sum(xfracs.values())
    m = {el: xi * masses[el] for el, xi in x.items()}
    tot = sum(m.values())
    return {el: m[el] / tot for el in xfracs}


def X_to_composition(xfracs: dict[str, float], unit: str, dependent: str, masses: dict[str, float]) -> dict[str, float]:
    """Mole fractions of the independent elements -> values in `unit`."""
    vals = mole_to_mass(xfracs, dependent, masses) if unit in ("mass fraction", "wt.%") else dict(xfracs)
    if unit in ("at.%", "wt.%"):
        vals = {k: v * 100.0 for k, v in vals.items()}
    return vals


def mass_to_mole(fracs: dict[str, float], dependent: str, masses: dict[str, float]) -> dict[str, float]:
    """fracs: mass fractions of the independent elements; the dependent element takes the balance.
    Returns mole fractions of the independent elements."""
    w = dict(fracs)
    w[dependent] = 1.0 - sum(fracs.values())
    if w[dependent] < -1e-12:
        raise ValueError("mass fractions of the independent elements sum to more than 1")
    n = {el: wi / masses[el] for el, wi in w.items()}
    tot = sum(n.values())
    return {el: n[el] / tot for el in fracs}


def composition_to_X(values: dict[str, float], unit: str, dependent: str, masses: dict[str, float]) -> dict[str, float]:
    """Convert the user's composition (independent elements only) to mole fractions."""
    import math
    if any(not math.isfinite(v) for v in values.values()):
        raise ValueError("composition values must be finite numbers")
    if unit in ("at.%", "wt.%"):
        values = {k: v / 100.0 for k, v in values.items()}
    if unit in ("mass fraction", "wt.%"):
        values = mass_to_mole(values, dependent, masses)
    if sum(values.values()) > 1.0 + 1e-12:      # closed simplex: a zero balance element is allowed
        raise ValueError("fractions of the independent elements must not sum to more than 1")
    if any(v < 0 for v in values.values()):
        raise ValueError("fractions must be non-negative")
    return values
