"""Tabular views of a Result (Qt-free): list of (title, headers, rows) blocks."""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel


class TableParams(BaseModel):
    content: Literal["auto", "phases", "chemical_potentials", "site_fractions", "step_phase_fractions",
                     "invariants", "boundaries", "phase_properties", "driving_forces"] = "auto"
    percent: bool = False
    digits: int = 6


_PP = ["GM", "HM", "SM", "CPM", "TC", "BMAG", "DOO", "NFU"]
_PP_UNITS = ["J/mol", "J/mol", "J/mol/K", "J/mol/K", "K", "mu_B", "-", "atoms/f.u."]
_PP_HEAD = [f"{k} ({u})" for k, u in zip(_PP, _PP_UNITS)]


def _fmt(v, d):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}g}"


def _unavailable(what, kind):
    return [(f"'{what}' is not available", ["note"], [[f"this view is not defined for a '{kind}' result"]])]


def map_blocks(result, p: TableParams):
    ds, m, d = result.dataset, result.meta, p.digits
    sc = 100.0 if p.percent else 1.0
    cu = " (at.%)" if p.percent else " (mole fr.)"
    out = []
    if p.content not in ("auto", "invariants", "boundaries"):
        return _unavailable(p.content, "phase diagram")
    if p.content == "auto":
        fx = m.get("fixed", {})
        rows = [["diagram type", {"tieline": "tie-lines in plane (binary / ternary section)",
                                  "isopleth": "isopleth"}.get(m.get("strategy"), str(m.get("strategy")))],
                ["x axis", m["x"]["variable"]], ["y axis", m["y"]["variable"]], ["balance element", m.get("dependent", "")],
                ["P (Pa)", _fmt(fx.get("P"), d)]]
        if fx.get("T") is not None:
            rows.append(["T (K)", _fmt(fx["T"], d)])
        rows += [[f"X({e}) fixed", _fmt(x, d)] for e, x in (fx.get("X") or {}).items()]
        path = m.get("path") or {}
        if path.get("kind") == "mass":
            rows += [[f"W({e}) fixed", _fmt(x, d)] for e, x in path.get("fixed", {}).items()]
        if path.get("kind") == "mix":
            for k in ("A", "B"):
                rows.append([f"material {k} (mole fr.)", ", ".join(f"{e} {x:.4g}" for e, x in path[k].items())])
            rows.append(["mixing basis", path.get("basis", "")])
        rows += [["phases found", ", ".join(m.get("phases_found", []))],
                 ["boundary segments", str(ds.sizes["seg"])], ["invariants", str(ds.sizes["inv"])],
                 ["iterations", str(m.get("iterations"))], ["complete", str(m.get("complete"))],
                 ["truncated boundary lines", str(m.get("failed_lines", ""))],
                 ["ordered sampler", str(m.get("ordered_sampler"))]]
        out.append(("Phase diagram", ["quantity", "value"], rows))
    comps = [str(c) for c in ds.component.values]
    if p.content in ("auto", "invariants"):
        rows = []
        for k in range(ds.sizes["inv"]):
            T = float(ds.inv_T.values[k]); reac = str(ds.inv_phases.values[k])
            names = reac.split(" + ")
            for j, ph in enumerate(names):
                X = ds.inv_X.values[k, j] if j < ds.sizes["vertex"] else np.full(len(comps), np.nan)
                rows.append([_fmt(T, d), _fmt(T - 273.15, d), reac, ph] + [_fmt(float(x) * sc, d) for x in X])
        out.append(("Invariant reactions", ["T (K)", "T (°C)", "phases", "phase"] + [f"X({e}){cu}" for e in comps], rows))
    if p.content == "boundaries":
        xn, yn = m["x"]["variable"], m["y"]["variable"]

        def unit(n):
            return " (K)" if n == "T" else (" (fraction of B)" if n.startswith("F(") else
                                            ((" (wt.%)" if p.percent else " (mass fr.)") if n.startswith("W(") else cu))
        rows = []
        for i in range(ds.sizes["seg"]):
            a, n = int(ds.seg_start.values[i]), int(ds.seg_len.values[i])
            lab = str(ds.seg_phase.values[i])
            st = "truncated" if "seg_status" in ds and int(ds.seg_status.values[i]) == 1 else "ok"
            for j in range(a, a + n):
                xv, yv = float(ds.bx.values[j]), float(ds.by.values[j])
                xv = xv * sc if xn != "T" else xv
                yv = yv * sc if yn != "T" else yv
                rows.append([str(i), lab, st, _fmt(xv, d), _fmt(yv, d)])
        out.append(("Phase boundaries", ["segment", "phase", "status", xn + unit(xn), yn + unit(yn)], rows))
    return out


def scheil_blocks(result, p: TableParams):
    """Scheil summary and the step table (Claude 2026-12-06)."""
    ds, m, d = result.dataset, result.meta, p.digits
    sc = 100.0 if p.percent else 1.0
    labs = [str(l) for l in ds.label.values]
    comps = [str(c) for c in ds.component.values]
    liq = m.get("liquid", labs[0])
    if p.content not in ("auto", "phases", "step_phase_fractions"):
        return _unavailable(p.content, "Scheil")
    out = []
    if p.content in ("auto", "phases"):
        TL, TE, Ts = m.get("T_liquidus"), m.get("T_end"), m.get("T_solidus_equilibrium")
        rows = [["engine", str(m.get("engine"))], ["alloy (mole fr.)", ", ".join(f"X({k})={v:.6g}" for k, v in m.get("X0", {}).items())],
                ["balance element", str(m.get("balance"))],
                ["liquidus (K)", _fmt(TL, d)], ["liquidus (°C)", _fmt(None if TL is None else TL - 273.15, d)],
                ["Scheil end (K)", _fmt(TE, d)], ["Scheil end (°C)", _fmt(None if TE is None else TE - 273.15, d)],
                ["end reason", str(m.get("end_reason"))],
                ["remaining liquid", _fmt(float(ds.NP.values[-1, 0]) * sc, d)],
                ["equilibrium solidus (K)", _fmt(Ts, d)],
                ["equilibrium solidus (°C)", _fmt(None if Ts is None else Ts - 273.15, d)]]
        for k, l in enumerate(labs):
            if l != liq and float(ds.NP.values[-1, k]) > 0:
                rows.append([f"final amount of {l}" + (" (%)" if p.percent else " (mole fr.)"), _fmt(float(ds.NP.values[-1, k]) * sc, d)])
        out.append(("Scheil solidification", ["quantity", "value"], rows))
    if p.content in ("auto", "step_phase_fractions"):
        k0 = labs.index(liq)
        rows = []
        for i in range(ds.sizes["point"]):
            T = float(ds["T"].values[i])
            rows.append([_fmt(T, d), _fmt(T - 273.15, d), _fmt(float(ds.fs.values[i]) * sc, d)]
                        + [_fmt(float(ds.NP.values[i, k]) * sc, d) for k in range(len(labs))]
                        + [_fmt(float(ds.X.values[i, k0, c]) * sc, d) for c in range(len(comps))])
        u = " (%)" if p.percent else ""
        out.append(("Scheil steps", ["T (K)", "T (°C)", "fraction solid" + u] + [f"{l}{u}" for l in labs]
                    + [f"X({c}) in {liq}{u}" for c in comps], rows))
    return out


def blocks(result, p: TableParams):
    if result.kind == "map":
        return map_blocks(result, p)
    if result.kind == "scheil":
        return scheil_blocks(result, p)
    if result.kind == "ms":
        from .ms_plotting import ms_blocks
        return ms_blocks(result, p.digits)
    ds, d = result.dataset, p.digits
    sc = 100.0 if p.percent else 1.0
    comps = [str(c) for c in ds.component.values]
    out = []
    if result.kind == "single":
        c = result.meta.get("conditions", {})
        cert = result.meta.get("certificate")
        head = [["T (K)", _fmt(c.get("T"), d)], ["T (°C)", _fmt(c.get("T", np.nan) - 273.15, d)],
                ["P (Pa)", _fmt(c.get("P"), d)]] + [[f"X({k})", _fmt(v_, d)] for k, v_ in c.get("X", {}).items()]
        for k in ("GM", "HM", "SM"):
            if k in ds:
                head.append([f"{k} ({'J/mol/K' if k == 'SM' else 'J/mol'})", _fmt(float(ds[k].values[0]), d)])
        if cert:
            head.append(["certified", str(cert.get("certified"))])
        if p.content in ("auto", "phases"):
            out.append(("Conditions and system properties", ["quantity", "value"], head))
        rows = []
        for l in ds.label.values:
            f = float(ds.NP.sel(label=l).values[0])
            if f > 0:
                rows.append([str(l), _fmt(f * sc, d)] + [_fmt(float(ds.X.sel(label=l, component=e).values[0]) * sc, d)
                                                        for e in comps])
        cu = " (at.%)" if p.percent else " (mole fr.)"
        if p.content in ("auto", "phases"):
            out.append(("Stable phases", ["phase", "amount" + (" (%)" if p.percent else " (mole fr.)")]
                        + [f"X({e}){cu}" for e in comps], rows))
        if p.content in ("auto", "chemical_potentials"):
            out.append(("Chemical potentials", ["component", "MU (J/mol)"],
                        [[e, _fmt(float(ds.MU.sel(component=e).values[0]), d)] for e in comps]))
        if "P_GM" in ds and p.content in ("auto", "phase_properties"):
            rows = []
            for l in ds.label.values:
                if float(ds.NP.sel(label=l).values[0]) > 0:
                    rows.append([str(l)] + [_fmt(float(ds[f"P_{k}"].sel(label=l).values[0]), d) for k in _PP])
            out.append(("Phase properties (per mole of atoms; CPM at fixed constitution)", ["phase"] + _PP_HEAD, rows))
        if "DG" in ds and p.content in ("auto", "driving_forces"):
            T = float(c.get("T", np.nan))
            dg = ds.DG.values[0]
            order = np.argsort(-np.nan_to_num(dg, nan=-np.inf))
            out.append(("Driving forces (0 = stable, < 0 = unstable)", ["phase", "DG (J/mol)", "DG/RT"],
                        [[str(ds.dphase.values[k]), _fmt(float(dg[k]), d), _fmt(float(dg[k]) / (8.314462618 * T), d)]
                         for k in order if np.isfinite(dg[k])]))
        site = result.meta.get("site_fractions", {})
        if site and p.content in ("auto", "site_fractions"):
            rows = [[lab, k, _fmt(v_, d)] for lab, vals in site.items() for k, v_ in vals.items()]
            out.append(("Site fractions", ["phase", "site fraction", "value"], rows))
        return out
    if p.content in ("invariants", "boundaries", "site_fractions"):
        return _unavailable(p.content, "one-axis")
    labs = [str(l) for l in ds.label.values]
    name = ds.point.attrs.get("name", "T")
    xhead = name + {"T": " (K)", "W(": " (mass fr.)", "F(": " (fraction of B)"}.get(name if name == "T" else name[:2],
                                                                               " (mole fr.)")
    if p.content in ("auto", "phases", "step_phase_fractions"):
        rows = [[_fmt(float(x), d)] + [_fmt(float(ds.NP.sel(label=l).values[i]) * sc, d) for l in labs]
                for i, x in enumerate(ds.point.values)]
        unit = " (%)" if p.percent else " (mole fr.)"
        out.append(("Phase amounts along the axis", [xhead] + [f"{l}{unit}" for l in labs], rows))
    if p.content == "phase_properties":
        if "P_GM" not in ds:
            return [("phase properties are not available", ["note"], [["perform the calculation again (results "
                                                                         "before 2026-12-13 have none)"]])]
        head = [xhead] + [f"{k}({l}) ({u})" for l in labs for k, u in zip(_PP, _PP_UNITS)]
        rows = []
        for i, x in enumerate(ds.point.values):
            rows.append([_fmt(float(x), d)] + [_fmt(float(ds[f"P_{k}"].sel(label=l).values[i]), d)
                                               for l in labs for k in _PP])
        out.append(("Phase properties along the axis (empty where the phase is absent)", head, rows))
    if p.content == "driving_forces":
        if "DG" not in ds:
            return [("driving forces are not available", ["note"], [["tick 'Driving forces of all phases' in the "
                                                                        "solver options and perform the calculation"]])]
        phs = [str(x_) for x_ in ds.dphase.values]
        rows = [[_fmt(float(x), d)] + [_fmt(float(ds.DG.values[i, k]), d) for k in range(len(phs))]
                for i, x in enumerate(ds.point.values)]
        out.append(("Driving forces along the axis (J/mol; 0 = stable)", [xhead] + [f"DG({ph})" for ph in phs], rows))
    if p.content == "chemical_potentials":
        if "MU" not in ds:
            return _unavailable(p.content, "one-axis")
        rows = [[_fmt(float(x), d)] + [_fmt(float(ds.MU.sel(component=e).values[i]), d) for e in comps]
                for i, x in enumerate(ds.point.values)]
        out.append(("Chemical potentials along the axis", [xhead] + [f"MU({e}) (J/mol)" for e in comps], rows))
    return out
