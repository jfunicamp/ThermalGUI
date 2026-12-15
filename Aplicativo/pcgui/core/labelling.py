"""Composition-set labelling of ordered / disordered phases and miscibility gaps.

* An ordered phase with a disordered partner (TDB order/disorder hints) whose equivalent substitutional sublattices have
  equal occupancy is reported under the partner's name (B2_BCC -> A2_BCC, FCC_4SL -> A1_FCC), unless the phase carries a
  'never_disorder' hint.
* FCC-type 4-sublattice phases (disordered partner FCC/A1): 3+1 equal sublattices -> '#L12', 2+2 -> '#L10'.
* Several composition sets with the same label at one point -> '#1', '#2', ... sorted by the mole fraction of the component
  with the largest spread. TODO (next phase): continuity tracking along an axis by composition distance.
The sublattice layout comes from pycalphad's Model (same order as the site fractions in equilibrium results).
"""
from __future__ import annotations

import numpy as np
from pycalphad import Model

from .system import equivalent_standalone, ordered_disordered_pairs

TOL = 0.01


class Labeller:
    def __init__(self, db, comps):
        self.db, self.comps = db, comps
        self.pairs = ordered_disordered_pairs(db)
        self.equiv = equivalent_standalone(db)      # e.g. A2_BCC -> BCC_A2 when the TDB also has a standalone BCC_A2
        self._layout: dict = {}

    def layout(self, phase):
        """-> (list of species names per sublattice, offsets) from the instantiated Model."""
        if phase not in self._layout:
            from .robust import model_layout
            sl = [list(x) for x in model_layout(self.db, self.comps, phase)]
            off = np.concatenate([[0], np.cumsum([len(s) for s in sl])]).astype(int)
            self._layout[phase] = (sl, off)
        return self._layout[phase]

    def disordered_name(self, phase):
        dis = self.pairs[phase]
        return self.equiv.get(dis, dis)

    def site_fraction_names(self, phase):
        sl, _ = self.layout(phase)
        return [f"Y({phase},{i},{sp})" for i, species in enumerate(sl) for sp in species]

    def label(self, phase: str, y) -> str:
        if phase not in self.pairs:
            return phase
        hints = getattr(self.db.phases[phase], "model_hints", {}) or {}
        if hints.get("never_disorder"):
            return phase
        sl, off = self.layout(phase)
        groups: dict = {}
        for i, s in enumerate(sl):
            if len([x for x in s if x != "VA"]) > 1:
                groups.setdefault(tuple(s), []).append(i)
        subst = max(groups.values(), key=len) if groups else []
        if len(subst) < 2:
            return phase
        y = np.asarray(y, float)
        occ = [y[off[i]:off[i + 1]] for i in subst]
        if any(not np.all(np.isfinite(o)) for o in occ):
            return phase
        clusters: list[list[int]] = []
        for k, o in enumerate(occ):
            for c in clusters:
                if np.max(np.abs(occ[c[0]] - o)) < TOL:
                    c.append(k); break
            else:
                clusters.append([k])
        if len(clusters) == 1:
            return self.disordered_name(phase)
        partner = self.pairs[phase].upper()
        if len(subst) == 4 and ("FCC" in partner or "A1" in partner):
            sizes = sorted(len(c) for c in clusters)
            if sizes == [1, 3]:
                return phase + "#L12"
            if sizes == [2, 2]:
                return phase + "#L10"
        return phase


def disambiguate(labels: list[str], X: np.ndarray) -> list[str]:
    """Append #1, #2 ... to repeated labels (miscibility gaps)."""
    out = list(labels)
    for lab in set(labels):
        idx = [i for i, l in enumerate(labels) if l == lab]
        if len(idx) > 1:
            xs = X[idx]
            j = int(np.nanargmax(np.nanmax(xs, 0) - np.nanmin(xs, 0)))
            for n, i in enumerate(sorted(idx, key=lambda i: X[i, j])):
                out[i] = f"{lab}#{n + 1}"
    return out


def _split(name: str):
    base, sep, num = name.rpartition("#")
    return (base, int(num)) if sep and base and num.isdigit() else (name, None)


class BranchTracker:
    """Keeps miscibility-gap branch numbers ('PHASE#n') continuous between successive points: each composition set is
    matched to the nearest remembered branch of the same phase (last known composition), including a single set that
    survives after the gap closes, so the numbering never restarts or swaps."""

    def __init__(self):
        self.mem: dict = {}            # base -> {branch number: last composition}

    def track(self, names: list[str], xs) -> list[str]:
        import itertools
        xs = np.asarray(xs, float)
        groups: dict = {}
        for k, n in enumerate(names):
            base, num = _split(n)
            if num is not None or self.mem.get(base):
                groups.setdefault(base, []).append(k)
        out = list(names)
        for base, idx in groups.items():
            olds = list(self.mem.get(base, {}).items())
            if not olds:
                continue
            best, cost_best = None, np.inf
            if len(idx) <= len(olds):
                for perm in itertools.permutations(range(len(olds)), len(idx)):
                    c = sum(float(np.nansum(np.abs(xs[k] - olds[j][1]))) for k, j in zip(idx, perm))
                    if c < cost_best:
                        best, cost_best = perm, c
                assign = {k: olds[j][0] for k, j in zip(idx, best)}
            else:
                for perm in itertools.permutations(idx, len(olds)):
                    c = sum(float(np.nansum(np.abs(xs[k] - olds[j][1]))) for j, k in enumerate(perm))
                    if c < cost_best:
                        best, cost_best = perm, c
                assign = {k: olds[j][0] for j, k in enumerate(best)}
                used, nxt = set(assign.values()), 1
                for k in idx:
                    if k not in assign:
                        while nxt in used:
                            nxt += 1
                        assign[k] = nxt; used.add(nxt)
            for k in idx:
                out[k] = f"{base}#{assign[k]}"
        for k, n in enumerate(out):
            base, num = _split(n)
            if num is not None:
                self.mem.setdefault(base, {})[num] = xs[k]
        return out
