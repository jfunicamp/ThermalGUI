"""Check a TDB for use in pcgui and write a corrected copy (Claude 2026-12-13).

Third-party databases often carry syntax that one of the two engines reads differently or not at all. The checks are:

* text: non-ASCII characters, tabs, abbreviated keywords (FUNCT, PARA ...; pycalphad expands them, OpenCalphad does
  not), LOG( (natural log in pycalphad and Thermo-Calc; written LN( to remove any doubt), the gas constant written as
  R or R# (unknown to pycalphad), empty DATABASE_INFO, lines longer than 110 characters, "/" in expressions;
* parsing with pycalphad: the error and its line;
* contents: elements without molar mass (needed by mass fractions, wt.% and per-kg values), functions used but not
  defined, parameters of undeclared phases, disordered parts (TYPE_DEFINITION ... DIS_PART) naming a missing phase,
  magnetic parameters (TC, BMAGN) in a phase without the magnetic TYPE_DEFINITION (their contribution is ignored),
  upper temperature limits below 6000 K (both engines extrapolate the last range beyond it), duplicated
  disordered/standalone phases (BCC_A2 + A2_BCC: pcgui reports them under one name);
* deep (for a set of elements): the pycalphad model of every phase, and the OpenCalphad engine in a separate process
  (database read through the converter the calculations use, then one equilibrium).

Fixes made at calculation time by the OpenCalphad converter (engines/opencalphad/build/tdb4oc.py: long lines, missing
ternary degrees, divisions by constants, brackets) are reported as 'automatic'. `convert_tdb` writes a copy with the
text fixes applied (never over the original) and lists them in its header.

Command line: python -m pcgui.core.tdb_check <file.tdb> [EL1,EL2 ...]  (prints the report)"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

R_GAS = 8.3145          # J/mol/K, the value pycalphad gives to R (pycalphad.variables.R)
SEVERITIES = ("error", "warning", "info", "automatic")

# IUPAC standard atomic weights (abridged), g/mol: fills ELEMENT lines without mass
ATOMIC_MASS = {
    "H": 1.008, "HE": 4.0026, "LI": 6.94, "BE": 9.0122, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "NE": 20.180, "NA": 22.990, "MG": 24.305, "AL": 26.982, "SI": 28.085, "P": 30.974, "S": 32.06,
    "CL": 35.45, "AR": 39.948, "K": 39.098, "CA": 40.078, "SC": 44.956, "TI": 47.867, "V": 50.942, "CR": 51.996,
    "MN": 54.938, "FE": 55.845, "CO": 58.933, "NI": 58.693, "CU": 63.546, "ZN": 65.38, "GA": 69.723, "GE": 72.630,
    "AS": 74.922, "SE": 78.971, "BR": 79.904, "KR": 83.798, "RB": 85.468, "SR": 87.62, "Y": 88.906, "ZR": 91.224,
    "NB": 92.906, "MO": 95.95, "TC": 98.0, "RU": 101.07, "RH": 102.91, "PD": 106.42, "AG": 107.87, "CD": 112.41,
    "IN": 114.82, "SN": 118.71, "SB": 121.76, "TE": 127.60, "I": 126.90, "XE": 131.29, "CS": 132.91, "BA": 137.33,
    "LA": 138.91, "CE": 140.12, "PR": 140.91, "ND": 144.24, "PM": 145.0, "SM": 150.36, "EU": 151.96, "GD": 157.25,
    "TB": 158.93, "DY": 162.50, "HO": 164.93, "ER": 167.26, "TM": 168.93, "YB": 173.05, "LU": 174.97, "HF": 178.49,
    "TA": 180.95, "W": 183.84, "RE": 186.21, "OS": 190.23, "IR": 192.22, "PT": 195.08, "AU": 196.97, "HG": 200.59,
    "TL": 204.38, "PB": 207.2, "BI": 208.98, "TH": 232.04, "PA": 231.04, "U": 238.03, "NP": 237.0, "PU": 244.0,
}
_NOT_SYMBOLS = {"T", "P", "LN", "LOG", "EXP", "ERF", "N", "Y", "R"}


@dataclass
class Issue:
    severity: str             # error | warning | info | automatic
    category: str
    item: str
    message: str
    fix: str = ""             # what pcgui does: "convert" (convert_tdb fixes it), "automatic" (at calculation), "manual"


@dataclass
class Report:
    path: str
    issues: list = field(default_factory=list)
    elements: list = field(default_factory=list)
    phases: int = 0
    functions: int = 0
    parameters: int = 0

    def add(self, *a, **k):
        self.issues.append(Issue(*a, **k))

    def count(self, sev):
        return sum(1 for i in self.issues if i.severity == sev)

    @property
    def ok(self):
        return self.count("error") == 0

    def summary(self):
        return (f"{Path(self.path).name}: {self.count('error')} error(s), {self.count('warning')} warning(s), "
                f"{self.count('info')} note(s), {self.count('automatic')} fixed automatically at calculation; "
                f"{len(self.elements)} elements, {self.phases} phases, {self.functions} functions, "
                f"{self.parameters} parameters")

    def to_dict(self):
        return {**{k: v for k, v in asdict(self).items() if k != "issues"}, "issues": [asdict(i) for i in self.issues]}


# ------------------------------------------------------------------------------------------------------- parsing
def _entries(txt: str):
    """-> [(first line number, entry text without the final '!')] (comments and blank lines skipped)"""
    out, cur, start = [], "", 0
    for k, line in enumerate(txt.splitlines(), 1):
        s = line.strip()
        if not cur.strip() and (not s or s.startswith("$")):
            continue
        if not cur.strip():
            start = k
        cur += line + "\n"
        if "!" in line:
            out.append((start, cur[:cur.rindex("!")]))
            cur = ""
    if cur.strip():
        out.append((start, cur))
    return out


def _keyword(entry):
    from pycalphad.io.tdb_keywords import TDB_KEYWORDS, expand_keyword
    m = re.match(r"\s*([A-Za-z_]+)", entry)
    word = m.group(1).upper() if m else ""
    try:
        full = expand_keyword(TDB_KEYWORDS, word)
    except Exception:  # noqa: BLE001
        full = []
    return word, (full[0] if len(full) == 1 else (word if word in TDB_KEYWORDS else ""))


def _ranges(body: str):
    """'Tlo expr; Thi Y expr; Thi N ref' -> (Tlo, [exprs], [Thi], closed by N)"""
    m = re.match(r"\s*(?:([-+]?[0-9][-+0-9.Ee]*)\s+|,+\s*)?(.*)$", body, re.S)   # ',,' or nothing = default
    try:
        tlo = float(m.group(1)) if m.group(1) else float("nan")
    except ValueError:
        return None
    rest = m.group(2)
    pieces = rest.split(";")
    exprs, highs, closed = [pieces[0]], [], False
    for piece in pieces[1:]:
        mm = re.match(r"\s*([-+0-9.Ee]*)\s*,*\s*([YN])(.*)$", piece, re.S | re.I)    # ',,N' = default limit
        if not mm:
            break
        try:
            highs.append(float(mm.group(1)) if mm.group(1) else float("nan"))
        except ValueError:
            highs.append(float("nan"))
        if mm.group(2).upper() == "N":
            closed = True
            break
        exprs.append(mm.group(3))
    return tlo, exprs, highs, closed


def _symbols(expr: str):
    e = re.sub(r"(?<![A-Z0-9_.])(\d+\.?\d*|\.\d+)(E[+-]?\d+)?", " ", expr.upper())
    return {s.rstrip("#") for s in re.findall(r"[A-Z_][A-Z0-9_]*#?", e)} - _NOT_SYMBOLS


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).upper()


def _uses_R(expr: str) -> bool:
    return re.search(r"(?<![A-Z0-9_.])R#?(?![A-Z0-9_(])", expr.upper()) is not None


# ------------------------------------------------------------------------------------------------------- checks
def check_tdb(path: str, elements=None, deep: bool = False, oc: bool = True, log=lambda s: None) -> Report:
    rep = Report(str(path))
    raw = Path(path).read_bytes()
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("latin-1")
        rep.add("warning", "text", "encoding", "the file is not UTF-8 (read as Latin-1)", "convert")
    bad = sorted({ch for ch in txt if ord(ch) > 127})
    if bad:
        rep.add("info", "text", "characters", f"non-ASCII characters ({''.join(bad[:12])}); OpenCalphad reads ASCII",
                "convert")
    if "\t" in txt:
        rep.add("info", "text", "tabs", "tab characters (written as spaces)", "convert")
    long = sum(1 for line in txt.splitlines() if len(line) > 110 and not line.lstrip().startswith("$"))
    if long:
        rep.add("automatic", "text", "long lines", f"{long} line(s) longer than 110 characters (OpenCalphad cuts at "
                "120): wrapped by the converter at calculation time", "automatic")
    funcs: dict = {}
    funcs_text: dict = {}
    elements_txt, no_mass = [], []
    used: dict = {}
    abbrev, logs, rconst, divs = set(), 0, 0, 0
    high_limits: list = []
    phases_decl, param_phases, mag_params = set(), {}, set()
    for line_no, e in _entries(txt):
        word, kw = _keyword(e)
        if not kw:
            rep.add("warning", "syntax", f"line {line_no}", f"unknown keyword '{word}' (ignored by pycalphad)", "manual")
            continue
        if word != kw and word not in ("PARAMETER",):
            abbrev.add(f"{word}->{kw}")
        if kw == "DATABASE_INFORMATION" and not re.sub(r"[\s'\"]", "", re.sub(r"^\s*[A-Za-z_]+", "", e)):
            rep.add("info", "syntax", f"line {line_no}", "empty DATABASE_INFO", "convert")
        if kw == "ELEMENT":
            f = e.split()
            if len(f) >= 4 and f[1].upper() not in ("VA", "/-"):
                try:
                    mass = float(f[3])
                except ValueError:
                    mass = 0.0
                elements_txt.append(f[1].upper())
                if not mass > 0:
                    no_mass.append(f[1].upper())
        if kw == "PHASE":
            parts = e.split()
            if len(parts) > 1:
                name = parts[1].split(":")[0].upper()
                if name in phases_decl:
                    rep.add("error", "phases", name, f"PHASE declared twice (again at line {line_no})", "convert")
                phases_decl.add(name)
                if len(name) > 24:
                    rep.add("warning", "names", name, "phase name longer than 24 characters (OpenCalphad limit)",
                            "manual")
        if kw in ("FUNCTION", "PARAMETER"):
            if kw == "FUNCTION":
                parts = e.split(None, 2)
                if len(parts) < 3:
                    continue
                name, body = parts[1].upper().rstrip("#"), parts[2]
                if name in funcs:
                    same = _norm(funcs_text[name]) == _norm(body)
                    rep.add("error", "functions", name,       # pycalphad refuses any repeated FUNCTION
                            f"FUNCTION defined twice (lines {funcs[name]} and {line_no}"
                            + (", same expression)" if same else ", different expressions: the copy keeps the first)"),
                            "convert")
                else:
                    funcs[name] = line_no; funcs_text[name] = body
            else:
                m = re.match(r"\s*\S+\s+([A-Z0-9_]+)\(\s*([^,]+?)\s*,([^)]*)\)(.*)$", e, re.S | re.I)
                if not m:
                    rep.add("warning", "syntax", f"line {line_no}", "PARAMETER not understood here", "manual")
                    continue
                ptype, ph, body = m.group(1).upper(), m.group(2).upper().split("&")[0], m.group(4)
                name = f"{ptype}({ph},{m.group(3).strip()})"
                param_phases.setdefault(ph, line_no)
                if ptype in ("TC", "BMAGN", "BM", "BMAG", "NT"):
                    mag_params.add(ph)
            r = _ranges(body)
            if r is None:
                rep.add("warning", "syntax", f"line {line_no}", f"{name}: temperature limits not understood", "manual")
                continue
            tlo, exprs, highs, closed = r
            for ex in exprs:
                for s in _symbols(ex):
                    used.setdefault(s, (line_no, name))
                if re.search(r"(?<![A-Z_])LOG\s*\(", ex.upper()):
                    logs += 1
                if _uses_R(ex):
                    rconst += 1
                if "/" in ex:
                    divs += 1
            if not closed:
                rep.add("warning", "syntax", f"line {line_no}", f"{name}: the last range does not end with 'N'", "manual")
            elif highs and highs[-1] == highs[-1] and highs[-1] < 6000:
                high_limits.append((highs[-1], name, kw == "PARAMETER"))
    rep.functions = len(funcs)
    rep.parameters = sum(1 for _ in re.finditer(r"(?im)^\s*PAR[A-Z]*\s", txt))
    if abbrev:
        rep.add("info", "syntax", "keywords", f"abbreviated keywords ({', '.join(sorted(abbrev)[:6])}): pycalphad "
                "expands them; written in full in the copy, since not every reader does", "convert")
    if logs:
        rep.add("info", "functions", "LOG(", f"{logs} expression(s) with LOG( (natural logarithm in pycalphad and "
                "Thermo-Calc): written as LN( to remove any doubt", "convert")
    if rconst:
        rep.add("info", "functions", "R", f"{rconst} expression(s) use the gas constant as R or R# (pycalphad reads "
                f"{R_GAS}): written as the number for OpenCalphad", "convert")
    if divs:
        rep.add("automatic", "functions", "/", f"{divs} expression(s) with '/': OpenCalphad does not read it; divisions "
                "by a number are converted at calculation time and '/T' in the copy (other divisions need a manual "
                "change)", "automatic")
    if no_mass:
        known = [el for el in no_mass if el in ATOMIC_MASS]
        rep.add("warning", "elements", ", ".join(no_mass), "no molar mass in the ELEMENT line: mass fractions, wt.% "
                "and per-kg values are unavailable" + (f" (the copy gets the standard value for {', '.join(known)})"
                                                       if known else ""), "convert" if known else "manual")
    for ph, line_no in sorted(param_phases.items()):
        if phases_decl and ph not in phases_decl:
            rep.add("warning", "phases", ph, f"parameters (first at line {line_no}) for a phase that is not declared: "
                    "ignored", "manual")
    if high_limits:
        # parameters only: helper functions often cover just the low range of a piecewise function that uses them
        short = sorted((t, n) for t, n, is_par in high_limits if is_par and t < 2000)
        if short:
            names = ", ".join(f"{n} ({t:g} K)" for t, n in short[:5]) + (" ..." if len(short) > 5 else "")
            rep.add("warning", "temperature", "upper limit", f"{len(short)} parameter(s) end below 2000 K: {names}. "
                    "Above the last limit pycalphad takes the value as 0, so results there are not valid", "manual")
        top = min(t for t, _, _ in high_limits)
        rep.add("info", "temperature", "range", f"{len(high_limits)} function(s)/parameter(s) end below 6000 K (lowest "
                f"{top:g} K): calculations are valid only below the limits of the phases involved", "")
    # ---- pycalphad
    try:
        from .system import equivalent_standalone, load_database
        db = load_database(str(path))
    except Exception as e:  # noqa: BLE001
        msg = str(e).strip().splitlines()
        fixable = any(i.fix == "convert" for i in rep.issues)
        rep.add("error", "pycalphad", "parse", f"pycalphad cannot read the database: {msg[-1] if msg else e}"
                + (" (the corrected copy may fix it: write it, the copy is checked next)" if fixable else ""),
                "convert" if fixable else "manual")
        rep.elements = elements_txt
        return rep
    rep.elements = sorted(str(x) for x in db.elements if str(x) not in ("VA", "/-"))
    _undefined_symbols(rep, db, used)
    rep.phases = len(db.phases)
    for name, ph in db.phases.items():
        hints = getattr(ph, "model_hints", {}) or {}
        dis = hints.get("disordered_phase")
        if dis and str(hints.get("ordered_phase", name)) == name and dis != name and dis not in db.phases:
            rep.add("error", "order/disorder", name, f"disordered part {dis} is not declared", "manual")
        if name in mag_params and "ihj_magnetic_structure_factor" not in hints:
            rep.add("warning", "magnetism", name, "TC/BMAGN parameters but no magnetic TYPE_DEFINITION: the magnetic "
                    "contribution is ignored by both engines", "manual")
    try:
        eq = equivalent_standalone(db)
    except Exception:  # noqa: BLE001
        eq = {}
    for a, b in sorted(eq.items()):
        rep.add("info", "phases", f"{a} = {b}", f"{a} (disordered part) repeats the standalone {b}: results are "
                f"reported as {b}", "automatic")
    if deep:
        els = [e.upper() for e in (elements or rep.elements)]
        _deep_pycalphad(rep, db, els, log)
        if oc:
            _deep_oc(rep, str(path), els, log)
    return rep


def _undefined_symbols(rep: Report, db, used):
    """symbols left free in the parsed database (functions used but never defined)"""
    known = {str(k) for k in db.symbols} | {"T", "P"}
    free: dict = {}
    def scan(expr, where):
        for s in getattr(expr, "free_symbols", ()):
            n = str(s)
            if n not in known:
                free.setdefault(n, where)
    for k, val in db.symbols.items():
        scan(val, f"FUNCTION {k}")
    for prm in db._parameters.all():
        scan(prm["parameter"], f"{prm['parameter_type']}({prm['phase_name']})")
    for n, where in sorted(free.items()):
        line = used.get(n.upper(), (None,))[0]
        rep.add("error", "functions", n, f"used in {where}{f' (line {line})' if line else ''} but never defined: the "
                "phase cannot be calculated", "manual")


def _deep_pycalphad(rep: Report, db, els, log):
    import warnings
    from pycalphad import Model
    from .system import candidate_phases
    comps = sorted(set(els) | {"VA"})
    try:
        phases = candidate_phases(db, els)
    except Exception as e:  # noqa: BLE001
        rep.add("error", "pycalphad", "elements", f"cannot select the phases of {'-'.join(els)}: {e}", "manual")
        return
    log(f"building the pycalphad model of {len(phases)} phases ...")
    bad = 0
    for ph in phases:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                Model(db, comps, ph)
        except Exception as e:  # noqa: BLE001
            bad += 1
            rep.add("error", "pycalphad", ph, f"model not built for {'-'.join(els)}: {type(e).__name__}: {e}", "manual")
    rep.add("info", "pycalphad", "models", f"{len(phases) - bad} of {len(phases)} phase models built for "
            f"{'-'.join(els)}", "")


def _deep_oc(rep: Report, path, els, log):
    from . import oc_engine
    ok, info = oc_engine.available()
    if not ok:
        rep.add("info", "opencalphad", "engine", f"OpenCalphad not available here ({info}): not tested", "")
        return
    log("testing the database in OpenCalphad (separate process) ...")
    with tempfile.TemporaryDirectory() as tmp:
        out, ocl = os.path.join(tmp, "probe.json"), os.path.join(tmp, "oc_output.log")
        cmd = [sys.executable, "-m", "pcgui.core.tdb_check", "--oc-probe", path, ",".join(els), out, ocl]
        root = str(Path(__file__).resolve().parents[2])
        try:
            subprocess.run(cmd, cwd=root, timeout=300, capture_output=True, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            res = json.loads(Path(out).read_text(encoding="utf-8"))
            res["warnings"] = _oc_messages(ocl)
        except subprocess.TimeoutExpired:
            rep.add("error", "opencalphad", "load", "OpenCalphad did not finish in 300 s", "manual"); return
        except Exception as e:  # noqa: BLE001
            rep.add("error", "opencalphad", "load", f"OpenCalphad stopped while reading the database ({e})", "manual")
            return
    for w in res.get("warnings", [])[:15]:
        # lines OpenCalphad skips on purpose (defaults it sets itself)
        harmless = re.search(r"(?i)ignoring TDB file line.*(TEMP|DEFINE_SYS|DEFAULT_COM|DATABASE_INFO|VERSION|ADD_REF|"
                             r"LIST_OF_REF|ASSESSED)|is short for new phase", w)
        rep.add("info" if harmless else "warning", "opencalphad", "reader", w, "" if harmless else "manual")
    if res.get("error"):
        rep.add("error", "opencalphad", "load", res["error"], "manual")
    elif res.get("equilibrium"):
        rep.add("info", "opencalphad", "equilibrium", f"read and solved: {res['equilibrium']}", "")
    else:
        rep.add("warning", "opencalphad", "equilibrium", "database read, but the test equilibrium (1000 K, equal "
                "amounts) did not converge", "manual")


def _oc_messages(logpath):
    """reader complaints in the OpenCalphad output (solver retries and missing bibliography references left out)"""
    out = []
    try:
        lines = Path(logpath).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for line in lines:
        s = " ".join(line.split())
        if not re.search(r"(?i)(\*\*\*|error|warning|ignoring)", s):
            continue
        if "4154" in s or "4204" in s or re.search(r"(?i)convergence", s) or "BMAG" in s.upper():
            continue
        if s[:200] not in out:
            out.append(s[:200])
    return out


def _oc_probe(path, els, out, ocl):
    """child process: read the database in OpenCalphad as the calculations do, solve one equilibrium, write JSON.
    The engine output goes to `ocl` (read by the parent once this process has ended and flushed it)."""
    res: dict = {"warnings": []}
    try:
        from . import oc_engine

        def own_log():
            fd = os.open(ocl, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
            os.dup2(fd, 1); os.dup2(fd, 2)
            try:
                os.fstat(0)
            except OSError:
                os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        oc_engine._ensure_stdio = own_log
        from .system import SystemSpec, active_phases, load_database
        spec = SystemSpec(tdb_path=path, elements=els)
        phases = active_phases(load_database(path), spec)
        sess = oc_engine.OCSession(path, els, phases, basin=False)
        X = {e: 1.0 / len(els) for e in els}
        r = sess.solve(1000.0, X, 1e5)
        if r:
            res["equilibrium"] = ", ".join(f"{p['name']} {p['amount']:.3f}" for p in r["phases"])
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
    Path(out).write_text(json.dumps(res), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------- convert
def convert_tdb(src: str, dst: str) -> list[str]:
    """Writes a copy of `src` with the text fixes applied; returns the list of changes. Never writes over `src`."""
    if os.path.abspath(src) == os.path.abspath(dst):
        raise ValueError("choose another file name: the original is never overwritten")
    from pycalphad.io.tdb_keywords import TDB_KEYWORDS, expand_keyword
    raw = Path(src).read_bytes()
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("latin-1")
    changes: list[str] = []
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    asc = unicodedata.normalize("NFKD", txt).encode("ascii", "ignore").decode("ascii")
    if asc != txt:
        changes.append("non-ASCII characters removed (accents kept as plain letters)")
    txt = asc
    if "\t" in txt:
        txt = txt.replace("\t", "    "); changes.append("tabs written as spaces")
    n_kw, n_log, n_r, n_info, n_mass, n_div = 0, 0, 0, 0, [], 0
    seen_f, seen_ph, dups = set(), set(), []
    BANG = "\x00"                              # '!' inside comment lines is not a terminator
    txt = "\n".join(l.replace("!", BANG) if l.lstrip().startswith("$") else l for l in txt.split("\n"))
    entries = re.split(r"(!)", txt)            # keep the terminators
    rebuilt = []
    for chunk in entries:
        if chunk == "!":
            rebuilt.append(chunk); continue
        lines = chunk.split("\n")
        # the entry starts at the first line that is neither blank nor a comment
        k = next((i for i, l in enumerate(lines) if l.strip() and not l.lstrip().startswith("$")), None)
        if k is None:
            rebuilt.append(chunk); continue
        head, body = "\n".join(lines[:k]) + ("\n" if k else ""), "\n".join(lines[k:])
        m = re.match(r"(\s*)([A-Za-z_]+)(.*)$", body, re.S)
        if not m:
            rebuilt.append(chunk); continue
        lead, word, rest = m.groups()
        try:
            full = expand_keyword(TDB_KEYWORDS, word.upper())
        except Exception:  # noqa: BLE001
            full = []
        kw = full[0] if len(full) == 1 else word.upper()
        if kw != word.upper():
            n_kw += 1
        word = kw if kw in TDB_KEYWORDS else word
        if kw in ("FUNCTION", "PHASE"):
            f = rest.split()
            nm = (f[0].split(":")[0] if f else "").upper().rstrip("#")
            seen = seen_f if kw == "FUNCTION" else seen_ph
            if nm in seen:
                dups.append(f"{kw} {nm}")
                rebuilt.append(head + "$ (pcgui: repeated " + kw + " " + nm + " removed; the first one is kept)\n$ "
                               + (lead + word + rest).strip().replace("\n", "\n$ "))
                rebuilt.append("")          # its '!' terminator follows; an empty entry swallows nothing
                continue
            seen.add(nm)
        if kw == "DATABASE_INFORMATION" and not re.sub(r"[\s'\"]", "", rest):
            n_info += 1
            rebuilt.append(head + "$ (empty DATABASE_INFO removed by pcgui)"); rebuilt.append("")
            continue
        if kw in ("FUNCTION", "PARAMETER"):
            cut = re.search(r"\bN\b[^;]*$", rest, re.S)          # the reference after the final N stays as it is
            expr, tail = (rest[:cut.start()], rest[cut.start():]) if cut else (rest, "")
            new = re.sub(r"(?<![A-Za-z0-9_])LOG(\s*\()", r"LN\1", expr, flags=re.I)
            n_log += new != expr
            new2 = re.sub(r"(?<![A-Za-z0-9_.])R#?(?![A-Za-z0-9_(])", repr(R_GAS), new)
            n_r += new2 != new
            new3 = re.sub(r"/\s*T(?![A-Za-z0-9_*(])", "*T**(-1)", new2)        # OpenCalphad reads no '/'
            n_div += new3 != new2
            rest = new3 + tail
        if kw == "ELEMENT":
            f = rest.split()
            if len(f) >= 3 and f[0].upper() in ATOMIC_MASS:
                try:
                    mass = float(f[2])
                except ValueError:
                    mass = 0.0
                if not mass > 0:
                    f[2] = f"{ATOMIC_MASS[f[0].upper()]:.4E}"
                    n_mass.append(f[0].upper())
                    rest = " " + "  ".join(f)
        rebuilt.append(head + lead + word + rest)
    txt = "".join(rebuilt).replace(BANG, "!")
    if n_kw:
        changes.append(f"{n_kw} abbreviated keyword(s) written in full")
    if n_info:
        changes.append("empty DATABASE_INFO removed")
    if n_log:
        changes.append(f"LOG( written as LN( in {n_log} function(s)/parameter(s)")
    if n_r:
        changes.append(f"gas constant R written as {R_GAS} in {n_r} function(s)/parameter(s)")
    if n_div:
        changes.append(f"'/T' written as '*T**(-1)' in {n_div} function(s)/parameter(s)")
    if n_mass:
        changes.append(f"standard molar mass added for {', '.join(n_mass)}")
    if dups:
        changes.append(f"{len(dups)} repeated definition(s) removed, the first kept: {', '.join(dups[:6])}"
                       + (" ..." if len(dups) > 6 else ""))
    header = [f"$ Copy of {Path(src).name} prepared by pcgui (pycalphad + OpenCalphad).",
              *[f"$  - {c}" for c in (changes or ["no change was needed"])], "$"]
    with open(dst, "w", encoding="ascii", errors="replace", newline="\n") as fh:
        fh.write("\n".join(header) + "\n" + txt)
    return changes


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--oc-probe"]:
        _oc_probe(argv[1], argv[2].split(","), argv[3], argv[4]); return
    path = argv[0]
    els = argv[1].split(",") if len(argv) > 1 else None
    rep = check_tdb(path, els, deep=bool(els), log=print)
    print(rep.summary())
    for i in rep.issues:
        print(f"[{i.severity}] {i.category} | {i.item}: {i.message}" + (f"  (fix: {i.fix})" if i.fix else ""))


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------------------------------------- quality panel
PANEL_DIR = Path(__file__).resolve().parents[2] / "engines" / "opencalphad" / "regression" / "painel"
_VERSION = re.compile(r"_v(\d+\.\d+\.[0-9A-Za-z]+?)(?:_noL21)?\.tdb$", re.I)


def tdb_version(path: str) -> str:
    """'v0.13.0z8' from '..._thermo_v0.13.0z8.tdb' (also the _noL21 variant); '' if the name carries no version"""
    m = _VERSION.search(Path(path or "").name)
    return f"v{m.group(1)}" if m else ""


def quality_panel(tdb_path: str, panel_dir: Path | None = None) -> tuple[Path | None, str]:
    """-> (HTML panel to open, note for the user). The panels (validation of the merged database against the
    catalogued experimental data, made by engines/opencalphad/regression/painel/gerar_painel.py) exist only for the
    project's merged database; another TDB gets the newest panel only if nothing was chosen."""
    d = Path(panel_dir) if panel_dir else PANEL_DIR
    panels = sorted(d.glob("painel_v*.html"), key=lambda p: p.stat().st_mtime) if d.is_dir() else []
    if not panels:
        return None, f"no quality panel found in {d}"
    newest = panels[-1]
    ver = tdb_version(tdb_path)
    merged = Path(tdb_path or "").name.upper().startswith("ALCO") and bool(ver)
    if merged:
        exact = d / f"painel_{ver}.html"
        if exact.exists():
            return exact, f"quality panel of {ver}"
        return newest, (f"there is no panel for {ver} yet; showing the newest one ({newest.stem[7:]}). Generate it on "
                        f"the regression machine with: python gerar_painel.py --tdb {Path(tdb_path).name}")
    if tdb_path:
        return newest, (f"{Path(tdb_path).name} is not a version of the project's merged database: the panel shown "
                        f"({newest.stem[7:]}) does not describe it. Use Tools > Check / convert TDB for this file")
    return newest, f"no database chosen; showing the newest panel ({newest.stem[7:]})"
