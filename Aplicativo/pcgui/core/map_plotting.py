"""Drawing of phase-diagram results (Result.kind == "map") on a matplotlib Figure (Qt-free)."""
from __future__ import annotations

from typing import Literal

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from pydantic import BaseModel, Field

SQ3 = np.sqrt(3.0) / 2.0


class MapPlotParams(BaseModel):
    T_unit: Literal["°C", "K"] = "°C"
    percent: bool = Field(False, description="compositions in % (at.% or wt.%) instead of fractions")
    basis: Literal["mole", "mass"] = Field("mole", description="composition axes in mole or mass fractions (exact "
                                                              "conversion of every point, phase or overall composition)")
    tielines: int = Field(0, description="draw every n-th tie-line (0 = none; binary and ternary sections only)")
    invariants: bool = Field(True, description="draw invariant reactions (three-phase triangles / lines)")
    triangle: bool = Field(True, description="draw ternary isothermal sections on a Gibbs triangle")
    legend: bool = True
    phases: list[str] = Field(default_factory=list)      # empty = all
    title: str = ""
    grid: bool = True
    # 2026-12-06: more options (Thermo-Calc style)
    line_color: Literal["by phase", "black"] = Field("by phase", description="colour of the phase boundaries")
    line_width: float = Field(1.3, description="line width of the phase boundaries")
    region_labels: bool = Field(True, description="write the stable phases inside each phase field (grid diagrams)")
    min_region_points: int = Field(4, description="smallest phase field (grid points) that gets a label")
    font_size: float = Field(9.0, description="font size of labels and axes")
    auto_limits: bool = Field(True, description="axis limits from the calculation (off: use the limits below)")
    x_min: float = 0.0
    x_max: float = 1.0
    y_min: float = 0.0
    y_max: float = 1.0
    swap_axes: bool = Field(False, description="exchange the horizontal and vertical axes")


def _colors(labels):
    import matplotlib
    cmap = matplotlib.colormaps["tab10" if len(labels) <= 10 else "tab20"]
    return {lab: cmap(i % cmap.N) for i, lab in enumerate(labels)}


def _axis_label(name, p, meta=None):
    if name == "T":
        return f"Temperature ({p.T_unit})"
    if name.startswith("F("):
        mix = ((meta or {}).get("path") or {}).get("basis", "mass")
        return f"Material B ({'wt' if mix == 'mass' else 'at'}.%)" if p.percent else f"Fraction of material B ({mix} basis)"
    el = name[2:-1]
    if p.basis == "mass":
        return f"{el} (wt.%)" if p.percent else f"Mass fraction {el}"
    return f"{el} (at.%)" if p.percent else f"Mole fraction {el}"


def _converter(m, p):
    """(a, b) in the calculation's (x, y) axes -> the same points with composition axes in the plot basis.
    Composition axes are X(EL) (mole) or W(EL) (mass); T and F(B) are unchanged. The overall/phase composition of a
    point is rebuilt from the axis values, the fixed fractions and the balance element (exact)."""
    from .composition import axis_basis, axis_element, convert_axis_values
    names = (m["x"]["variable"], m["y"]["variable"])
    comp_axes = [(k, axis_element(n), axis_basis(n)) for k, n in enumerate(names) if axis_basis(n)]
    if not comp_axes or all(b == p.basis for _, _, b in comp_axes):
        return lambda a, b: (a, b)
    native = comp_axes[0][2]
    path = m.get("path") or {}
    fixed = path.get("fixed", {}) if native == "mass" else (m.get("fixed", {}).get("X") or {})
    comps, dep, masses = m.get("elements", []), m.get("dependent", ""), m.get("masses") or {}
    if not masses:
        raise ValueError("this phase diagram has no element masses stored (calculated before 2026-12-12): perform "
                         "the calculation again to plot it in the other composition basis")

    def f(a, b):
        ab = [np.asarray(a, float), np.asarray(b, float)]
        conv = convert_axis_values(comps, dep, fixed, native, [e for _, e, _ in comp_axes],
                                   [ab[k] for k, _, _ in comp_axes], p.basis, masses)
        for k, e, _ in comp_axes:
            ab[k] = conv[e]
        return ab[0], ab[1]
    return f


def _scale(name, a, p):
    a = np.asarray(a, float)
    if name == "T":
        return a - 273.15 if p.T_unit == "°C" else a
    return a * 100.0 if p.percent else a


def _title(result, p):
    if p.title:
        return p.title
    m = result.meta
    els = "-".join(e.capitalize() for e in m.get("elements", []))
    fx = m.get("fixed", {})
    path = m.get("path") or {}
    if path.get("kind") == "mass":
        bits = [f"W({e}) = {x:.4g}" for e, x in path.get("fixed", {}).items()]
    elif path.get("kind") == "mix":
        bits = ["material A to material B"]
    else:
        bits = [f"X({e}) = {x:.4g}" for e, x in (fx.get("X") or {}).items()]
    if fx.get("T") is not None:
        T = fx["T"]
        bits.append(f"T = {T - 273.15:.0f} °C" if p.T_unit == "°C" else f"T = {T:.0f} K")
    return els + (" phase diagram" if not bits else ", " + ", ".join(bits))


def draw_map(fig, result, p: MapPlotParams):
    fig.clear()
    ds, m = result.dataset, result.meta
    xname, yname = m["x"]["variable"], m["y"]["variable"]
    if xname == "T":                       # keep temperature on the vertical axis
        xname, yname, sw = yname, xname, True
    else:
        sw = False
    if p.swap_axes:
        xname, yname, sw = yname, xname, not sw
    tern = m.get("strategy") == "tieline" and "T" not in (xname, yname) and p.triangle
    ax = fig.add_subplot(111)
    labels = sorted(set(str(s) for s in ds.seg_phase.values))
    show = [l for l in labels if not p.phases or l in p.phases]
    col = _colors(labels)
    conv = _converter(m, p)
    bx, by = conv(ds.bx.values, ds.by.values)
    if sw:
        bx, by = by, bx

    def tr(x, y):
        if tern:   # Gibbs triangle: x element bottom-right, y element top, balance bottom-left
            return np.asarray(x) + np.asarray(y) / 2.0, np.asarray(y) * SQ3
        return _scale(xname, x, p), _scale(yname, y, p)

    if p.line_color == "black":
        col = {lab: "black" for lab in labels}
    grid_map = m.get("method") == "grid"
    two = {}                                # grid diagrams: many two-point segments, drawn as one collection per phase
    for i in range(ds.sizes["seg"]):
        lab = str(ds.seg_phase.values[i])
        if lab not in show:
            continue
        a, n = int(ds.seg_start.values[i]), int(ds.seg_len.values[i])
        X, Y = tr(bx[a:a + n], by[a:a + n])
        failed = "seg_status" in ds and int(ds.seg_status.values[i]) == 1
        if n == 2 and grid_map:
            two.setdefault(lab, []).append(np.column_stack([X, Y]))
        elif n >= 2:
            ax.plot(X, Y, color=col[lab], lw=p.line_width, ls="--" if failed else "-", solid_capstyle="butt", zorder=2)
        else:
            ax.plot(X, Y, "o", color=col[lab], ms=2.5, zorder=2)
    for lab, segs in two.items():
        ax.add_collection(LineCollection(segs, colors=[col[lab]], linewidths=p.line_width, zorder=2,
                                         capstyle="round"))
    if p.region_labels and "region" in ds and ds.sizes.get("reg", 0):
        _region_labels(ax, ds, sw, tr, p, conv)
    if p.tielines > 0 and ds.sizes.get("tie", 0):
        tx, ty = conv(ds.tie_x.values[::p.tielines], ds.tie_y.values[::p.tielines])
        if sw:
            tx, ty = ty, tx
        X, Y = tr(tx, ty)
        ax.add_collection(LineCollection(np.stack([X, Y], axis=-1), colors="0.6", linewidths=0.5, zorder=1))
    if p.invariants and ds.sizes.get("inv", 0):
        for k in range(ds.sizes["inv"]):
            ix, iy = conv(ds.inv_x.values[k], ds.inv_y.values[k])
            if sw:
                ix, iy = iy, ix
            ok = np.isfinite(ix) & np.isfinite(iy)
            if ok.sum() < 2:
                continue
            X, Y = tr(ix[ok], iy[ok])
            if m.get("strategy") == "tieline":
                X, Y = np.r_[X, X[0]], np.r_[Y, Y[0]]
            else:
                o = np.argsort(X); X, Y = X[o], Y[o]
            ax.plot(X, Y, color="black", lw=1.0, zorder=3)
    if tern:
        _triangle(ax, m, xname, yname, p)
    else:
        ax.set_xlabel(_axis_label(xname, p, m), fontsize=p.font_size)
        ax.set_ylabel(_axis_label(yname, p, m), fontsize=p.font_size)
        lim = m.get("axis_lims", {})
        if p.auto_limits:
            for name, setter in ((xname, ax.set_xlim), (yname, ax.set_ylim)):
                key = "T" if name == "T" else name
                if key in lim:
                    a, b = lim[key]
                    if name not in ("T",) and not name.startswith("F("):
                        # limits of the calculated range in the plot basis (other axis at its grid extremes)
                        # extremes of a mass/mole conversion over the (possibly simplex-clipped) rectangle lie on
                        # its edges: sample them densely; points outside the simplex convert to NaN
                        other = yname if name == xname else xname
                        o = lim.get(other, [0.0, 0.0])
                        s = np.linspace(0.0, 1.0, 801)
                        u = np.concatenate([a + (b - a) * s, a + (b - a) * s, np.full_like(s, a), np.full_like(s, b)])
                        v = np.concatenate([np.full_like(s, o[0]), np.full_like(s, o[1]),
                                            o[0] + (o[1] - o[0]) * s, o[0] + (o[1] - o[0]) * s])
                        pts = conv(*((u, v) if name == m["x"]["variable"] else (v, u)))
                        vals = pts[0] if name == m["x"]["variable"] else pts[1]
                        vals = vals[np.isfinite(vals)]
                        if vals.size:
                            a, b = float(vals.min()), float(vals.max())
                    setter(*_scale(name, [a, b], p))
        else:
            ax.set_xlim(p.x_min, p.x_max); ax.set_ylim(p.y_min, p.y_max)
        ax.tick_params(labelsize=p.font_size)
        ax.grid(p.grid, alpha=0.3)
    if p.legend and show and p.line_color != "black":
        handles = [Line2D([], [], color=col[l], lw=2, label=l) for l in show]
        if p.invariants and ds.sizes.get("inv", 0):
            handles.append(Line2D([], [], color="black", lw=1, label="invariant"))
        if "seg_status" in ds and int(ds.seg_status.values.sum()):
            handles.append(Line2D([], [], color="0.4", lw=1.3, ls="--", label="truncated boundary"))
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=p.font_size - 1, frameon=False)
    ax.set_title(_title(result, p), fontsize=p.font_size + 1)
    if m.get("method") == "grid":
        if m.get("failed_points"):
            ax.text(0.01, 0.01, f"{m['failed_points']} grid points did not converge", transform=ax.transAxes,
                    color="red", fontsize=8)
    elif not m.get("complete", True):
        ax.text(0.01, 0.01, "incomplete map (iteration limit)", transform=ax.transAxes, color="red", fontsize=8)
    fig.tight_layout()
    return ax


def _triangle(ax, m, xname, yname, p):
    xe, ye, dep = xname[2:-1], yname[2:-1], m.get("dependent", "")
    ax.plot([0, 1, 0.5, 0], [0, 0, SQ3, 0], color="k", lw=1)
    sc = 100 if p.percent else 1
    for t in np.arange(0.1, 1.0, 0.1):
        if p.grid:
            ax.plot([t, t + (1 - t) / 2], [0, (1 - t) * SQ3], color="0.85", lw=0.5, zorder=0)      # const x
            ax.plot([t / 2, 1 - t / 2], [t * SQ3, t * SQ3], color="0.85", lw=0.5, zorder=0)        # const y
            ax.plot([t, t / 2], [0, t * SQ3], color="0.85", lw=0.5, zorder=0)                      # const balance
        ax.text(t, -0.03, f"{t * sc:.3g}", ha="center", va="top", fontsize=7)
        ax.text(1 - t / 2 + 0.02, t * SQ3, f"{t * sc:.3g}", ha="left", va="center", fontsize=7)
    ax.text(-0.03, -0.03, dep, ha="right", va="top", fontsize=10, fontweight="bold")
    ax.text(1.03, -0.03, xe, ha="left", va="top", fontsize=10, fontweight="bold")
    ax.text(0.5, SQ3 + 0.03, ye, ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(0.5, -0.09, _axis_label(xname, p, m), ha="center", va="top", fontsize=8)
    ax.text(0.91, 0.52, _axis_label(yname, p, m), ha="center", va="center", rotation=-60, fontsize=8)
    ax.set_xlim(-0.08, 1.12); ax.set_ylim(-0.14, SQ3 + 0.08)
    ax.set_aspect("equal"); ax.axis("off")


def _region_labels(ax, ds, sw, tr, p, conv=lambda a, b: (a, b)):
    """Phase-set names at the most interior grid point of every connected phase field (grid diagrams)."""
    from scipy import ndimage
    reg = ds.region.values
    gx, gy = ds.gx.values, ds.gy.values
    names = [str(n) for n in ds.region_names.values]
    for r, name in enumerate(names):
        lab, n = ndimage.label(reg == r)
        for k in range(1, n + 1):
            mask = lab == k
            if mask.sum() < max(1, p.min_region_points):
                continue
            dist = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
            j, i = np.unravel_index(int(np.argmax(dist)), dist.shape)
            x, y = conv(np.array([gx[i]]), np.array([gy[j]]))
            x, y = float(x[0]), float(y[0])
            if not (np.isfinite(x) and np.isfinite(y)):
                continue
            if sw:
                x, y = y, x
            X, Y = tr(np.array([x]), np.array([y]))
            ax.text(float(X[0]), float(Y[0]), name.replace(" + ", "+\n") if len(name) > 22 else name.replace(" + ", "+"),
                    ha="center", va="center", fontsize=max(5.0, p.font_size - 2), color="0.25", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.6))
