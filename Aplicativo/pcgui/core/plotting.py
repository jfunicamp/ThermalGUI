"""Plot rendering on a matplotlib Figure (Qt-free, so it can be tested and reused headless)."""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from .result import Result

QUANTITIES = {
    "phase_fraction": "Phase fractions",
    "phase_composition": "Composition of phases (one element)",
    "element_in_phase": "Composition of one phase (all elements)",
    "site_fraction": "Site fractions of one phase",
    "chemical_potential": "Chemical potentials",
    "activity": "Activities (reference: SER)",
    "ln_activity": "ln(activity) (reference: SER)",
    "gibbs": "Gibbs energy G (system and/or phases)",
    "enthalpy": "Enthalpy H (system and/or phases)",
    "entropy": "Entropy S (system and/or phases)",
    "heat_capacity": "Heat capacity CP (system: dH/dT; phases: fixed constitution)",
    # Claude 2026-12-13
    "driving_force": "Driving force of all phases DG (needs the solver option)",
    "driving_force_rt": "Normalised driving force DGM = DG/RT (needs the solver option)",
    "curie_temperature": "Curie/Neel temperature TC of phases",
    "magnetic_moment": "Magnetic moment BMAGN of phases (Bohr magnetons/atom)",
    "ordering": "Degree of ordering of phases (pycalphad DOO, 0-1)",
    "formula_atoms": "Atoms per formula unit of phases",
    "element_distribution": "Distribution of one element among the phases",
    "element_amount_in_phase": "Amount of one element in each phase (per mole or kg of system)",
    "partial_enthalpy": "Partial molar enthalpy of the elements (T axis)",
    "partial_entropy": "Partial molar entropy of the elements (T axis)",
}
# energies per phase: P_<key> in the dataset (core/phase_props.py)
_ENERGY = {"gibbs": "GM", "enthalpy": "HM", "entropy": "SM", "heat_capacity": "CPM"}
R = 8.314462618


class PlotParams(BaseModel):
    quantity: Literal["phase_fraction", "phase_composition", "element_in_phase", "site_fraction", "chemical_potential",
                      "activity", "ln_activity", "gibbs", "enthalpy", "entropy", "heat_capacity",
                      "driving_force", "driving_force_rt", "curie_temperature", "magnetic_moment", "ordering",
                      "formula_atoms", "element_distribution", "element_amount_in_phase", "partial_enthalpy",
                      "partial_entropy"] = "phase_fraction"
    # Claude 2026-12-13: Thermo-Calc style "of" and normalisation of G, H, S, CP; reference state of MU/activity
    of: Literal["system", "phases", "system and phases"] = Field(
        "system", description="G, H, S, CP: of the whole system, of each stable phase or both")
    per: Literal["mole", "formula unit", "mass"] = Field(
        "mole", description="G, H, S, CP, partial quantities: per mole of atoms, per mole of formula units (phases) "
                            "or per kg")
    phase_total: bool = Field(False, description="phase value times the phase amount (Thermo-Calc G(ph) instead of "
                                                 "GM(ph)): its contribution to the system")
    reference: str = Field("SER", description="reference state of chemical potentials and activities: SER or a "
                                              "phase of the database (pure element in that phase)")
    element: str = ""                    # for phase_composition
    phase: str = ""                      # for element_in_phase / site_fraction
    basis: Literal["mole", "mass"] = Field("mole", description="phase amounts and compositions (and a composition "
                                                               "axis) in mole or mass fractions")
    x_unit: Literal["K", "°C"] = "°C"    # temperature axes
    percent: bool = False                # fractions in %
    phases: list[str] = Field(default_factory=list)   # empty = all
    min_fraction: float = 1e-4           # hide phases never above this amount
    title: str = ""
    grid: bool = True
    # 2026-12-06: more options (Thermo-Calc style)
    swap_axes: bool = Field(False, description="axis variable on the vertical axis")
    line_width: float = 1.5
    markers: bool = Field(False, description="mark the calculated points")
    font_size: float = 9.0
    log_y: bool = False
    legend: Literal["best", "outside right", "none"] = "best"
    auto_limits: bool = True
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0


def _x(result: Result, p: PlotParams):
    ds = result.dataset
    x = ds.point.values.astype(float)
    name = ds.point.attrs.get("name", "T")
    if name == "T":
        if p.x_unit == "°C":
            return x - 273.15, "Temperature (°C)"
        return x, "Temperature (K)"
    if name.startswith("F("):          # material to material (Claude 2026-12-12)
        mix = (result.meta.get("path") or {}).get("basis", "mass")
        return (x * 100, f"Material B ({'wt' if mix == 'mass' else 'at'}.%)") if p.percent else \
            (x, f"Fraction of material B ({mix} basis)")
    el = name[2:-1] if name[:2] in ("X(", "W(") else name
    native = "mass" if name.startswith("W(") else "mole"
    if native != p.basis:              # composition axis in the other basis: exact, from the overall composition
        x = _axis_in_basis(result, el, p.basis)
    if p.basis == "mass":
        return (x * 100, f"{el} (wt.%)") if p.percent else (x, f"Mass fraction {el}")
    return (x * 100, f"{el} (at.%)") if p.percent else (x, f"Mole fraction {el}")


def _overall_X(result: Result):
    """overall mole fractions [point, component] of a one-axis result: stored (path results) or rebuilt from the
    conditions (X axis: the axis element varies, the other independent elements fixed, balance = 1 - sum)"""
    ds = result.dataset
    comps = [str(c) for c in ds.component.values]
    if "Xsys" in ds:
        return ds.Xsys.values.astype(float)
    from .composition import full_from_axes
    name = ds.point.attrs.get("name", "T")
    fixed = dict(result.meta.get("conditions", {}).get("X", {}))
    dep = next((c for c in comps if c not in fixed and f"X({c})" != name), comps[-1])
    axes = {name[2:-1]: ds.point.values.astype(float)} if name.startswith("X(") else {}
    return full_from_axes(comps, dep, fixed, axes, ds.sizes["point"])


def _axis_in_basis(result: Result, el: str, basis: str):
    from .composition import mass_vector, mole_to_mass_array
    comps = [str(c) for c in result.dataset.component.values]
    X = _overall_X(result)
    if basis == "mass":
        X = mole_to_mass_array(X, mass_vector(comps, result.meta.get("masses") or {}))
    return X[:, comps.index(el)]


def _labels(result: Result, p: PlotParams):
    ds = result.dataset
    labs = [str(l) for l in ds.label.values]
    keep = [l for l in labs if np.nanmax(ds.NP.sel(label=l).values) > p.min_fraction]
    if p.phases:
        keep = [l for l in keep if l in p.phases]
    return keep


def _present_only(v, eps: float = 1e-10):
    """Amounts with the zero stretches removed: NaN where the phase is absent, except the zero point right next to a
    present point, so the curve ends on the axis at the phase boundary instead of running along zero."""
    v = np.asarray(v, float).copy()
    pres = np.isfinite(v) & (v > eps)
    keep = pres.copy()
    keep[1:] |= pres[:-1]
    keep[:-1] |= pres[1:]
    v[~keep] = np.nan
    return v


def _masses(result: Result):
    m = result.meta.get("masses") or {}
    return np.array([float(m.get(str(c), np.nan)) for c in result.dataset.component.values])


def _amounts(result: Result, p: PlotParams):
    """NP[point, label] in the chosen basis (mole fraction of atoms or mass fraction)."""
    ds = result.dataset
    NP = ds.NP.values.astype(float)
    if p.basis == "mole":
        return NP
    w = _masses(result)
    if not np.all(np.isfinite(w)):
        raise ValueError("element masses are not in the database (ELEMENT lines): mass basis unavailable")
    mass = NP * np.nansum(ds.X.values * w, axis=-1)
    tot = np.nansum(mass, axis=-1, keepdims=True)
    return mass / np.where(tot > 0, tot, np.nan)


def _comp(result: Result, p: PlotParams):
    """X[point, label, component] in the chosen basis."""
    X = result.dataset.X.values.astype(float)
    if p.basis == "mole":
        return X
    w = _masses(result)
    if not np.all(np.isfinite(w)):
        raise ValueError("element masses are not in the database (ELEMENT lines): mass basis unavailable")
    m = X * w
    return m / np.nansum(m, axis=-1, keepdims=True)


def _T_of_points(result: Result):
    ds = result.dataset
    if ds.point.attrs.get("name", "T") == "T":
        return ds.point.values.astype(float)
    if "Tsys" in ds:
        return ds.Tsys.values.astype(float)
    return np.full(ds.sizes["point"], float(result.meta.get("conditions", {}).get("T", np.nan)))


def _finish(ax, fig, p: PlotParams, xlabel, ylabel, title):
    if p.swap_axes:
        for ln in ax.get_lines():
            x, y = ln.get_xdata(), ln.get_ydata()
            ln.set_xdata(y); ln.set_ydata(x)
        xlabel, ylabel = ylabel, xlabel
        ax.relim(); ax.autoscale_view()
    ax.set_xlabel(xlabel, fontsize=p.font_size); ax.set_ylabel(ylabel, fontsize=p.font_size)
    if p.log_y:
        (ax.set_xscale if p.swap_axes else ax.set_yscale)("log")
    if not p.auto_limits:
        ax.set_xlim(p.x_min, p.x_max); ax.set_ylim(p.y_min, p.y_max)
    ax.tick_params(labelsize=p.font_size)
    if p.grid:
        ax.grid(alpha=0.3)
    if p.legend != "none" and ax.get_legend_handles_labels()[0]:
        if p.legend == "outside right":
            ax.legend(fontsize=p.font_size - 1, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        else:
            ax.legend(fontsize=p.font_size - 1, loc="best")
    ax.set_title(p.title or title, fontsize=p.font_size + 1)
    fig.tight_layout()


def _cp_runs(T, H):
    """CP = dH/dT on each run of consecutive converged points (at least two); failed points and lone points are NaN"""
    cp = np.full_like(H, np.nan)
    ok = np.isfinite(H) & np.isfinite(T)
    k = 0
    while k < len(H):
        if not ok[k]:
            k += 1
            continue
        e = k
        while e + 1 < len(H) and ok[e + 1]:
            e += 1
        if e > k:
            cp[k:e + 1] = np.gradient(H[k:e + 1], T[k:e + 1])
        k = e + 1
    return cp


def _need(ds, var, what):
    if var not in ds:
        if var == "DG":
            raise ValueError("this result has no driving forces: tick 'Driving forces of all phases' in the solver "
                             "options of the calculator and perform the calculation again")
        raise ValueError(f"this result has no {what} (calculated before 2026-12-13): perform the calculation again")
    return ds[var].values.astype(float)


def _molar_masses(result: Result):
    """molar mass (g/mol) of every phase [point, label] and of the system [point]"""
    ds = result.dataset
    w = _masses(result)
    if not np.all(np.isfinite(w)):
        raise ValueError("element masses are not in the database (ELEMENT lines): per-mass values unavailable")
    Mph = np.nansum(ds.X.values.astype(float) * w, axis=-1)
    Mph = np.where(Mph > 0, Mph, np.nan)
    Msys = np.nansum(np.nan_to_num(ds.NP.values.astype(float)) * np.nan_to_num(Mph), axis=-1)
    return Mph, np.where(Msys > 0, Msys, np.nan)


def _energy_unit(key, per):
    base = {"mole": "mol", "formula unit": "mol f.u.", "mass": "kg"}[per]
    return f"J/{base}/K" if key in ("SM", "CPM") else f"kJ/{base}"


def _system_energy(result: Result, q, p: PlotParams):
    """system G, H, S or CP [point] in the plot unit"""
    ds = result.dataset
    if q == "heat_capacity":
        if ds.point.attrs.get("name", "T") != "T":
            raise ValueError("the system heat capacity needs a temperature axis")
        y = _cp_runs(ds.point.values.astype(float), ds["HM"].values.astype(float))
        if not np.isfinite(y).any():
            raise ValueError("the heat capacity needs at least two consecutive converged temperatures")
    else:
        y = ds[_ENERGY[q]].values.astype(float)
    if p.per == "formula unit":
        raise ValueError("'per formula unit' is defined for phases only: choose 'Of: phases' (or per mole / per mass "
                         "for the system)")
    if p.per == "mass":
        y = y / _molar_masses(result)[1] * 1000.0
    return y if q in ("entropy", "heat_capacity") else y / 1000.0


def _phase_energy(result: Result, q, p: PlotParams):
    """per-phase G, H, S or CPM [point, label] in the plot unit (NaN where the phase is absent)"""
    ds = result.dataset
    y = _need(ds, f"P_{_ENERGY[q]}", "phase properties").copy()
    NP = ds.NP.values.astype(float)
    if p.per == "formula unit":
        y = y * _need(ds, "P_NFU", "phase properties")
        if p.phase_total:
            raise ValueError("'phase total' needs 'per mole' or 'per mass'")
    elif p.per == "mass":
        Mph, Msys = _molar_masses(result)
        y = y / Mph * 1000.0
        if p.phase_total:
            y = y * NP * Mph / Msys[:, None]          # mass fraction of the phase
    elif p.phase_total:
        y = y * NP
    y[~(NP > 1e-10)] = np.nan
    return y if q in ("entropy", "heat_capacity") else y / 1000.0


def _reference_mu(result: Result, ref: str, T):
    """chemical potential of each pure element in its reference state [point, component] (0 for SER)"""
    ds = result.dataset
    comps = [str(c) for c in ds.component.values]
    T = np.broadcast_to(np.asarray(T, float), (ds.sizes["point"],))
    if not ref or ref.upper() == "SER":
        return np.zeros((len(T), len(comps)))
    from .phase_props import pure_reference_gibbs
    from .system import load_database
    sysd = result.meta.get("system") or {}
    if not sysd.get("tdb_path"):
        raise ValueError("the database of this result is unknown: reference states need it")
    from .system import file_fingerprint
    saved = result.meta.get("tdb_fingerprint")
    if saved and file_fingerprint(sysd["tdb_path"]).split("|")[-1] != saved.split("|")[-1]:
        raise ValueError("the database changed since this calculation: perform it again to use a reference phase")
    db = load_database(sysd["tdb_path"])
    P = float(result.meta.get("conditions", {}).get("P", 101325.0))
    out = np.column_stack([pure_reference_gibbs(db, comps + ["VA"], ref, e, T, P) for e in comps])
    return out


def _bars(ax, names, vals, color=None, ylabel="", font_size=9.0):
    """vertical bars; horizontal (first item on top) when there are many names. Sets the value-axis label."""
    color = color or [f"C{i % 10}" for i in range(len(names))]
    if len(names) > 10:
        ax.barh(names, vals, color=color)
        ax.invert_yaxis()
        ax.set_xlabel(ylabel, fontsize=font_size)
        ax._pcgui_barh = True             # draw(): keep this label size
        ax.tick_params(axis="y", labelsize=max(5.5, min(font_size - 1, 110.0 / len(names))))
        ax.axvline(0.0, color="0.3", lw=0.6)
    else:
        ax.bar(names, vals, color=color)
        ax.tick_params(axis="x", rotation=45 if len(names) > 6 else 0)
        ax.set_ylabel(ylabel, fontsize=font_size)


def draw(fig, result: Result, p: PlotParams):
    fig.clear()
    ax = fig.add_subplot(111)
    ds = result.dataset
    scale = 100.0 if p.percent else 1.0
    bas = "mass" if p.basis == "mass" else "mole"
    q = p.quantity
    if result.kind == "single":
        T = float(result.meta.get("conditions", {}).get("T", np.nan))
        labs_all = [str(l) for l in ds.label.values]
        if q == "element_in_phase":
            ph = p.phase if p.phase in labs_all else (_labels(result, p) or labs_all)[0]
            els = [str(e) for e in ds.component.values]
            X = _comp(result, p)[0, labs_all.index(ph)]
            ax.bar(els, X * scale, color="C1")
            ax.set_ylabel(f"Composition of {ph} ({bas} fraction{', %' if p.percent else ''})", fontsize=p.font_size)
        elif q == "phase_composition":
            el = p.element or str(ds.component.values[0])
            labs = _labels(result, p)
            c = [str(e) for e in ds.component.values].index(el)
            X = _comp(result, p)[0]
            ax.bar(labs, [X[labs_all.index(l), c] * scale for l in labs], color=[f"C{i % 10}" for i in range(len(labs))])
            ax.set_ylabel(f"{el} in phase ({bas} fraction{', %' if p.percent else ''})", fontsize=p.font_size)
        elif q == "chemical_potential":
            els = [str(e) for e in ds.component.values]
            mu = ds.MU.values[0] - _reference_mu(result, p.reference, [T])[0]
            ax.bar(els, mu / 1000.0, color="C2")
            ax.set_ylabel(f"Chemical potential (kJ/mol, reference {p.reference or 'SER'})", fontsize=p.font_size)
        elif q in ("activity", "ln_activity"):
            els = [str(e) for e in ds.component.values]
            lna = (ds.MU.values[0] - _reference_mu(result, p.reference, [T])[0]) / (R * T)
            ax.bar(els, lna if q == "ln_activity" else np.exp(lna), color="C2")
            ax.set_ylabel(f"{'ln(activity)' if q == 'ln_activity' else 'Activity'} (reference {p.reference or 'SER'})",
                          fontsize=p.font_size)
            if q == "activity" and p.log_y:
                ax.set_yscale("log")
        elif q in _ENERGY:
            labs = _labels(result, p)
            names, vals = [], []
            if p.of != "phases" and q != "heat_capacity":
                names.append("system"); vals.append(float(_system_energy(result, q, p)[0]))
            if p.of != "system" or q == "heat_capacity":
                y = _phase_energy(result, q, p)[0]
                names += labs; vals += [float(y[labs_all.index(l)]) for l in labs]
            key = _ENERGY[q]
            _bars(ax, names, vals, ylabel=f"{key[:-1] if key != 'CPM' else 'CP'}"
                  f"{' (phase total)' if p.phase_total else ''} ({_energy_unit(key, p.per)})", font_size=p.font_size)
        elif q in ("driving_force", "driving_force_rt"):
            dg = _need(ds, "DG", "")[0]
            phs = [str(x_) for x_ in ds.dphase.values]
            keep = [k for k, ph in enumerate(phs) if np.isfinite(dg[k]) and (not p.phases or ph in p.phases)]
            keep.sort(key=lambda k: -dg[k])
            if not p.phases and len(keep) > 15:
                keep = keep[:15]                  # the 15 phases closest to stability (phase filter shows others)
            vals = [dg[k] / (R * T) if q == "driving_force_rt" else dg[k] / 1000.0 for k in keep]
            _bars(ax, [phs[k] + (" (stable)" if abs(dg[k]) < 1e-9 else "") for k in keep], vals,
                  color=["C3" if v_ >= -1e-9 else "C0" for v_ in vals],
                  ylabel="DG/RT" if q == "driving_force_rt" else "Driving force DG (kJ/mol; 0 = stable)",
                  font_size=p.font_size)
        elif q in ("curie_temperature", "magnetic_moment", "ordering", "formula_atoms"):
            key = {"curie_temperature": "TC", "magnetic_moment": "BMAG", "ordering": "DOO", "formula_atoms": "NFU"}[q]
            y = _need(ds, f"P_{key}", "phase properties")[0]
            labs = _labels(result, p)
            _bars(ax, labs, [float(y[labs_all.index(l)]) for l in labs], ylabel=QUANTITIES[q], font_size=p.font_size)
        elif q in ("element_distribution", "element_amount_in_phase"):
            el = p.element or str(ds.component.values[0])
            labs = _labels(result, p)
            y = _element_in_phases(result, el, q, p)[0]
            _bars(ax, labs, [float(y[labs_all.index(l)]) * (scale if q == "element_distribution" else 1.0)
                             for l in labs], ylabel=_element_label(el, q, p), font_size=p.font_size)
        elif q == "phase_fraction":
            labs = _labels(result, p)
            A = _amounts(result, p)[0]
            ax.bar(labs, [A[labs_all.index(l)] * scale for l in labs], color=[f"C{i % 10}" for i in range(len(labs))])
            ax.set_ylabel(f"Amount of phase ({bas} fraction{', %' if p.percent else ''})", fontsize=p.font_size)
        elif q == "site_fraction":
            site = result.meta.get("site_fractions", {})
            ph = p.phase if p.phase in site else next(iter(site), "")
            vals = site.get(ph, {})
            ax.bar(list(vals), list(vals.values()), color="C4")
            ax.set_ylabel(f"Site fractions of {ph}", fontsize=p.font_size)
            ax.tick_params(axis="x", rotation=60)
        else:
            ax.text(0.5, 0.5, f"'{QUANTITIES[q]}' needs a one-axis calculation (temperature axis)",
                    ha="center", va="center", transform=ax.transAxes)
        ax.tick_params(axis="x" if getattr(ax, "_pcgui_barh", False) else "both", labelsize=p.font_size)
        ax.set_title(p.title or f"Single equilibrium, T = {T:.1f} K ({T - 273.15:.1f} °C)", fontsize=p.font_size + 1)
        fig.tight_layout(); return ax
    x, xlabel = _x(result, p)
    lw, mk = p.line_width, ("." if p.markers else None)
    labs_all = [str(l) for l in ds.label.values]
    if q == "phase_fraction":
        A = _amounts(result, p)
        for i, l in enumerate(_labels(result, p)):
            ax.plot(x, _present_only(A[:, labs_all.index(l)]) * scale, label=l, color=f"C{i % 10}", lw=lw, marker=mk)
        ylabel = f"Amount of phase ({bas} fraction{', %' if p.percent else ''})"
    elif q == "phase_composition":
        el = p.element or str(ds.component.values[0])
        c = [str(e) for e in ds.component.values].index(el)
        X = _comp(result, p)
        for i, l in enumerate(_labels(result, p)):
            k = labs_all.index(l)
            y = X[:, k, c].copy()
            y[~(ds.NP.values[:, k] > 1e-10)] = np.nan
            ax.plot(x, y * scale, label=l, color=f"C{i % 10}", lw=lw, marker=mk)
        ylabel = f"{el} in phase ({bas} fraction{', %' if p.percent else ''})"
    elif q == "element_in_phase":
        ph = p.phase if p.phase in labs_all else (_labels(result, p) or labs_all)[0]
        k = labs_all.index(ph)
        mask = ~(ds.NP.values[:, k] > 1e-10)
        X = _comp(result, p)
        for i, el in enumerate(ds.component.values):
            y = X[:, k, i].copy(); y[mask] = np.nan
            ax.plot(x, y * scale, label=str(el), color=f"C{i % 10}", lw=lw, marker=mk)
        ylabel = f"Composition of {ph} ({bas} fraction{', %' if p.percent else ''})"
    elif q == "site_fraction":
        if "Y" not in ds:
            raise ValueError("this result has no site fractions along the axis (calculated before 2026-12-06): "
                             "perform the calculation again")
        sites = [str(s_) for s_ in ds.site.values]
        phs = sorted({s_.split("|")[0] for s_ in sites})
        ph = p.phase if p.phase in phs else (phs[0] if phs else "")
        for i, s_ in enumerate([s_ for s_ in sites if s_.split("|")[0] == ph]):
            ax.plot(x, ds.Y.sel(site=s_).values, label=s_.split("|")[1], color=f"C{i % 10}", lw=lw, marker=mk)
        ylabel = f"Site fractions of {ph}"
    elif q == "chemical_potential":
        mu = ds.MU.values.astype(float) - _reference_mu(result, p.reference, _T_of_points(result))
        for i, el in enumerate(ds.component.values):
            ax.plot(x, mu[:, i] / 1000.0, label=str(el), color=f"C{i % 10}", lw=lw, marker=mk)
        ylabel = f"Chemical potential (kJ/mol, reference {p.reference or 'SER'})"
    elif q in ("activity", "ln_activity"):
        T = _T_of_points(result)
        mu = ds.MU.values.astype(float) - _reference_mu(result, p.reference, T)
        for i, el in enumerate(ds.component.values):
            lna = mu[:, i] / (R * T)
            ax.plot(x, lna if q == "ln_activity" else np.exp(lna), label=str(el), color=f"C{i % 10}", lw=lw, marker=mk)
        ylabel = f"{'ln(activity)' if q == 'ln_activity' else 'Activity'} (reference {p.reference or 'SER'})"
    elif q in _ENERGY:
        key = _ENERGY[q]
        k = 0
        if p.of != "phases":
            ax.plot(x, _system_energy(result, q, p), color="black" if p.of != "system" else "C0",
                    label="system", lw=lw * (1.4 if p.of != "system" else 1.0), marker=mk)
            k = 1 if p.of == "system" else 0
        if p.of != "system":
            y = _phase_energy(result, q, p)
            for i, l in enumerate(_labels(result, p)):
                ax.plot(x, y[:, labs_all.index(l)], label=l, color=f"C{i % 10}", lw=lw, marker=mk)
        name = "CP" if key == "CPM" else key[:-1]
        what = {"system": "system", "phases": "phases", "system and phases": "system and phases"}[p.of]
        ylabel = (f"{name} of {what}{' (phase totals)' if p.phase_total and p.of != 'system' else ''} "
                  f"({_energy_unit(key, p.per)})")
    elif q in ("driving_force", "driving_force_rt"):
        dg = _need(ds, "DG", "")
        phs = [str(x_) for x_ in ds.dphase.values]
        T = _T_of_points(result)
        shown = [k for k, ph in enumerate(phs) if np.isfinite(dg[:, k]).any() and (not p.phases or ph in p.phases)]
        # the least unstable phases first (most interesting), at most 12 unless a phase filter is given
        shown.sort(key=lambda k: -np.nanmax(dg[:, k]))
        if not p.phases:
            shown = shown[:12]
        for i, k in enumerate(shown):
            y = dg[:, k] / (R * T) if q == "driving_force_rt" else dg[:, k] / 1000.0
            ax.plot(x, y, label=phs[k], color=f"C{i % 10}", lw=lw, marker=mk, ls="-" if i < 10 else "--")
        ylabel = "DG/RT" if q == "driving_force_rt" else "Driving force DG (kJ/mol; 0 = stable)"
    elif q in ("curie_temperature", "magnetic_moment", "ordering", "formula_atoms"):
        key = {"curie_temperature": "TC", "magnetic_moment": "BMAG", "ordering": "DOO", "formula_atoms": "NFU"}[q]
        y = _need(ds, f"P_{key}", "phase properties")
        NP = ds.NP.values.astype(float)
        for i, l in enumerate(_labels(result, p)):
            j = labs_all.index(l)
            yy = y[:, j].copy(); yy[~(NP[:, j] > 1e-10)] = np.nan
            if key in ("TC", "BMAG") and not np.nanmax(np.abs(np.nan_to_num(yy))) > 0:
                continue                      # non-magnetic phase
            ax.plot(x, yy, label=l, color=f"C{i % 10}", lw=lw, marker=mk)
        ylabel = {"TC": "TC (K)", "BMAG": "BMAGN (Bohr magnetons/atom)", "DOO": "Degree of ordering",
                  "NFU": "Atoms per formula unit"}[key]
    elif q in ("element_distribution", "element_amount_in_phase"):
        el = p.element or str(ds.component.values[0])
        y = _element_in_phases(result, el, q, p)
        for i, l in enumerate(_labels(result, p)):
            ax.plot(x, y[:, labs_all.index(l)] * (scale if q == "element_distribution" else 1.0), label=l,
                    color=f"C{i % 10}", lw=lw, marker=mk)
        ylabel = _element_label(el, q, p)
    elif q in ("partial_enthalpy", "partial_entropy"):
        if ds.point.attrs.get("name", "T") != "T":
            raise ValueError("partial molar enthalpy and entropy need a temperature axis")
        if "Xsys" in ds and np.nanmax(np.nanmax(ds.Xsys.values, 0) - np.nanmin(ds.Xsys.values, 0)) > 1e-9:
            raise ValueError("partial molar quantities need a constant overall composition along the axis")
        T = ds.point.values.astype(float)
        w = _masses(result)
        runs = _assemblage_runs(ds)
        for i, el in enumerate(ds.component.values):
            mu = ds.MU.values[:, i].astype(float)
            s_i = -_gradient_runs(T, mu, runs)          # S_i = -d(mu_i)/dT at constant amounts, inside each phase field
            y = s_i if q == "partial_entropy" else (mu + T * s_i) / 1000.0
            if p.per == "mass":
                y = y / w[i] * 1000.0
            ax.plot(x, y, label=str(el), color=f"C{i % 10}", lw=lw, marker=mk)
        u = "kg" if p.per == "mass" else "mol"
        ylabel = (f"Partial molar entropy (J/{u}/K)" if q == "partial_entropy"
                  else f"Partial molar enthalpy (kJ/{u}; SER reference)")
    _finish(ax, fig, p, xlabel, ylabel, QUANTITIES[q])
    return ax


def _assemblage_runs(ds):
    """run index of every point: consecutive valid points with the same set of stable phases share a run (NaN-free
    derivatives never bridge a phase boundary); -1 for invalid points"""
    NP = np.nan_to_num(ds.NP.values.astype(float))
    ok = ds.valid.values if "valid" in ds else np.ones(len(NP), bool)
    run = np.full(len(NP), -1)
    k, prev = -1, None
    for i in range(len(NP)):
        if not ok[i]:
            prev = None; continue
        key = tuple(NP[i] > 1e-10)
        if key != prev:
            k += 1; prev = key
        run[i] = k
    return run


def _gradient_runs(T, y, runs):
    """dy/dT inside each run of at least two points (one-sided at the run ends); NaN elsewhere"""
    out = np.full(len(y), np.nan)
    for r in set(runs.tolist()) - {-1}:
        idx = np.flatnonzero(runs == r)
        if len(idx) >= 2 and np.all(np.isfinite(y[idx])):
            out[idx] = np.gradient(y[idx], T[idx])
    return out


def _element_in_phases(result: Result, el: str, q: str, p: PlotParams):
    """[point, label]: fraction of the element's total amount in each phase (element_distribution) or moles (kg) of
    the element in each phase per mole (kg) of system (element_amount_in_phase, basis from p.basis)"""
    ds = result.dataset
    comps = [str(c) for c in ds.component.values]
    if el not in comps:
        raise ValueError(f"element {el} is not in this result")
    c = comps.index(el)
    NP = np.nan_to_num(ds.NP.values.astype(float))
    n = NP * np.nan_to_num(ds.X.values[:, :, c].astype(float))      # moles of el in each phase per mole of system
    if q == "element_distribution":
        tot = n.sum(axis=1, keepdims=True)
        y = n / np.where(tot > 0, tot, np.nan)
    elif p.basis == "mass":
        w = _masses(result)
        Msys = _molar_masses(result)[1]
        y = n * w[c] / Msys[:, None]                                 # kg of el per kg of system
    else:
        y = n
    y = y.copy()
    y[~(NP > 1e-10)] = np.nan
    return y


def _element_label(el, q, p):
    if q == "element_distribution":
        return f"Fraction of the {el} in each phase{' (%)' if p.percent else ''}"
    return f"{el} in each phase ({'kg per kg' if p.basis == 'mass' else 'mol per mol'} of system)"
