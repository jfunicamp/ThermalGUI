"""System definition (Thermo-Calc 'System Definer'): database, elements and phases."""
from __future__ import annotations

import hashlib
import os
from functools import lru_cache

from pydantic import BaseModel, Field
from pycalphad import Database
from pycalphad.core.utils import filter_phases          # also drops disordered parts (DIS_PART) of order/disorder models
from pycalphad.variables import unpack_components


class SystemSpec(BaseModel):
    tdb_path: str = ""
    elements: list[str] = Field(default_factory=list)          # without VA
    phases: list[str] = Field(default_factory=list)            # empty = all phases compatible with the elements
    # kept for project-file compatibility: pycalphad's filter_phases always drops the disordered parts (DIS_PART) of
    # order/disorder models, which are described through their ordered phase
    reject_disordered_parts: bool = True
    rejected_phases: list[str] = Field(default_factory=list)    # explicitly rejected by the user

    def components(self) -> list[str]:
        return sorted(self.elements) + ["VA"]


_FP_CACHE: dict = {}


def file_fingerprint(path: str) -> str:
    """'abs_path|mtime_ns|sha1[:12]' (content hash cached per (path, mtime, size))."""
    if not path or not os.path.exists(path):
        return f"{path}|missing"
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    if key not in _FP_CACHE:
        with open(path, "rb") as f:
            _FP_CACHE[key] = hashlib.sha1(f.read()).hexdigest()[:12]
    return f"{key[0]}|{st.st_mtime_ns}|{_FP_CACHE[key]}"


@lru_cache(maxsize=8)
def _load(fingerprint: str) -> Database:
    import re
    from pathlib import Path
    src = Path(fingerprint.split("|")[0])
    db = Database(str(src))
    if src.parent.parent.name.upper() == "SGTE":
        data = src.read_text(encoding="utf-8", errors="replace")
        rejected = re.findall(r"(?im)^\s*DEFAULT_COMMAND\s+REJECT_PHASE\s+([^!]+)!", data)
        db._sgte_disabled = {p.upper() for group in rejected for p in group.split()}
    return db


def load_database(path: str) -> Database:
    """Parse a TDB once per (path, mtime, content hash)."""
    return _load(file_fingerprint(path))


def database_elements(db: Database) -> list[str]:
    return sorted(str(e) for e in db.elements if str(e) not in ("VA", "/-"))


def ordered_disordered_pairs(db: Database) -> dict[str, str]:
    """{ordered_phase: disordered_phase} from the order/disorder model hints of the TDB."""
    pairs = {}
    for name, ph in db.phases.items():
        hints = getattr(ph, "model_hints", {}) or {}
        dis = hints.get("disordered_phase")
        if dis and str(hints.get("ordered_phase", name)) == name and dis != name:
            pairs[name] = str(dis)
    return pairs


def _param_keys(db: Database, phase: str) -> set:
    return {(p["parameter_type"], tuple(tuple(sorted(str(s.name) for s in sl)) for sl in p["constituent_array"]),
             int(p["parameter_order"])) for p in db._parameters.search(lambda r: r["phase_name"] == phase)}


def equivalent_standalone(db: Database) -> dict[str, str]:
    """{disordered-part phase: standalone phase with the same model}, e.g. A2_BCC -> BCC_A2, A1_FCC -> FCC_A1 in
    databases that keep a separate disordered phase next to the order/disorder model (same sublattices, constituents
    and parameter set; values may differ by a tie-breaking offset). The disordered state of the ordered phase IS that
    phase, so results are labelled with the standalone name."""
    key = ("equiv", file_fingerprint_of(db))
    if key in _EQUIV:
        return _EQUIV[key]
    pairs = ordered_disordered_pairs(db)
    dis = set(pairs.values())
    out = {}
    for d in dis:
        if d not in db.phases:
            continue
        pd = db.phases[d]
        cd = [sorted(str(s.name) for s in c) for c in pd.constituents]
        kd = None
        for name, ph in db.phases.items():
            if name in dis or name in pairs or tuple(ph.sublattices) != tuple(pd.sublattices):
                continue
            if [sorted(str(s.name) for s in c) for c in ph.constituents] != cd:
                continue
            kd = kd if kd is not None else _param_keys(db, d)
            if _param_keys(db, name) == kd:
                out[d] = name
                break
    _EQUIV[key] = out
    return out


_EQUIV: dict = {}


def file_fingerprint_of(db: Database):
    return id(db)


def candidate_phases(db: Database, elements: list[str], reject_disordered_parts: bool = True) -> list[str]:
    comps = unpack_components(sorted(elements) + ["VA"], db)   # pycalphad 0.12 order: (components, dbf)
    phases = sorted(filter_phases(db, comps, list(db.phases.keys())))
    if reject_disordered_parts:
        dis = set(ordered_disordered_pairs(db).values())
        phases = [p for p in phases if p not in dis]
    return [p for p in phases if p not in getattr(db, "_sgte_disabled", ())]


def _can_order(db: Database, phase: str, elements) -> bool:
    """True if the ordered phase has a parameter mixing two or more of the system's elements (it can order here)."""
    els = set(elements) | {"VA"}
    for p in db._parameters.search(lambda r: r["phase_name"] == phase):
        subls = [{str(s.name) for s in sl} for sl in p["constituent_array"]]
        if all(s <= els for s in subls) and len(set().union(*subls) - {"VA"}) >= 2:
            return True
    return False


def drop_duplicate_standalone(db: Database, phases: list[str], elements) -> list[str]:
    """Claude 2026-12-10: when an order/disorder model and the standalone phase identical to its disordered part are
    both entered (B2_BCC + BCC_A2, FCC_4SL + FCC_A1), keep only one: the ordered model if it can order with these
    elements, otherwise the cheaper standalone phase. Results are labelled the same either way (see labelling)."""
    equiv = equivalent_standalone(db)
    pairs = ordered_disordered_pairs(db)
    drop = set()
    for ordered, dis in pairs.items():
        alone = equiv.get(dis)
        if alone and ordered in phases and alone in phases:
            drop.add(alone if _can_order(db, ordered, elements) else ordered)
    return [p for p in phases if p not in drop]


def active_phases(db: Database, spec: SystemSpec) -> list[str]:
    cands = candidate_phases(db, spec.elements, spec.reject_disordered_parts)
    chosen = [p for p in (spec.phases or cands) if p in cands]
    chosen = [p for p in chosen if p not in set(spec.rejected_phases)]
    return drop_duplicate_standalone(db, chosen, spec.elements)


def element_masses(db: Database) -> dict[str, float]:
    out = {}
    for el, ref in getattr(db, "refstates", {}).items():
        m = ref.get("mass") if isinstance(ref, dict) else None
        if m:
            out[str(el)] = float(m)
    return out
