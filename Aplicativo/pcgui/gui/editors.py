"""Node editors. EDITORS maps activity type_id -> editor class; other types get a generic SchemaForm editor.
Every editor exposes `changed` (Signal) and `values() -> dict` (the node params). values() raises ValueError with a
readable message when the input is invalid (the main window then refuses to run or save)."""
from __future__ import annotations

import math
import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox,
                               QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..activities.equilibrium import EquilibriumParams
from ..activities.phase_diagram import PhaseDiagramParams, resolve
from ..core.mapping import MapOptions
from ..core.ocmap import OCMapOptions
from ..core import units
from ..core.calc import SolverOptions
from ..core.system import SystemSpec, candidate_phases, database_elements, element_masses, load_database
from .schema_form import SchemaForm


def fmt(x: float) -> str:
    """Shortest text that reads back to exactly the same float (viewing an editor never alters stored values)."""
    return repr(float(x))


def _num(le: QLineEdit, what: str) -> float:
    txt = le.text().strip().replace(",", ".")
    try:
        val = float(txt)
    except ValueError:
        raise ValueError(f"{what}: '{le.text()}' is not a number")
    if not math.isfinite(val):
        raise ValueError(f"{what} must be finite")
    return val


def _numedit(val) -> QLineEdit:
    le = QLineEdit(fmt(val)); le.setValidator(QDoubleValidator()); return le


class SystemEditor(QWidget):
    changed = Signal()

    def __init__(self, params: dict, context_getter=None, result_getter=None, parent=None):
        super().__init__(parent)
        self.spec = SystemSpec(**params)
        self.db = None
        self.rejected = set(self.spec.rejected_phases)       # live phase-selection state
        self.sel_elements = set(self.spec.elements)            # live element-selection state
        self.whitelist = list(self.spec.phases)               # optional explicit phase list from older projects
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.path = QLineEdit(self.spec.tdb_path); self.path.setPlaceholderText("TDB database file")
        self.path.editingFinished.connect(lambda: self.changed.emit())
        b = QPushButton("Browse..."); b.clicked.connect(self._browse)
        ld = QPushButton("Load"); ld.clicked.connect(self._load)
        ck = QPushButton("Check..."); ck.clicked.connect(self._check)
        ck.setToolTip("check this TDB for use in pcgui (both engines) and write a corrected copy if needed")
        row.addWidget(QLabel("Database")); row.addWidget(self.path, 1); row.addWidget(b); row.addWidget(ld)
        row.addWidget(ck)
        lay.addLayout(row)
        self.db_notice = QLabel("SGTE: select pycalphad in the equilibrium calculator. OpenCalphad reported parameter or solver issues for this file.")
        self.db_notice.setWordWrap(True)
        self.db_notice.setStyleSheet("background:#fff1cd; color:#553803; padding:6px;")
        self.db_notice.hide()
        lay.addWidget(self.db_notice)
        grid = QGridLayout()
        self.els = QListWidget(); self.els.setSelectionMode(QAbstractItemView.NoSelection)
        self.els.itemChanged.connect(self._elements_changed)
        self.phs = QListWidget(); self.phs.setSelectionMode(QAbstractItemView.NoSelection)
        self.phs.itemChanged.connect(self._phase_toggled)
        grid.addWidget(QLabel("Elements"), 0, 0); grid.addWidget(QLabel("Phases"), 0, 1)
        grid.addWidget(self.els, 1, 0); grid.addWidget(self.phs, 1, 1)
        btns = QHBoxLayout()
        for txt, val in (("All phases", True), ("No phases", False)):
            bb = QPushButton(txt); bb.clicked.connect(lambda _=False, v=val: self._set_all(v)); btns.addWidget(bb)
        grid.addLayout(btns, 2, 1)
        lay.addLayout(grid, 1)
        note = QLabel("Disordered parts of order/disorder models (e.g. the A2 part of B2) are handled by their ordered "
                      "phase automatically and are not listed.")
        note.setWordWrap(True); note.setStyleSheet("color: gray"); lay.addWidget(note)
        self.info = QLabel(""); lay.addWidget(self.info)
        if self.spec.tdb_path and os.path.exists(self.spec.tdb_path):
            self._load(quiet=True)

    def _browse(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Open TDB database", os.path.dirname(self.path.text()),
                                            "Thermodynamic databases (*.tdb *.TDB);;All files (*)")
        if fn:
            self.path.setText(fn); self._load()

    def _check(self):
        win = self.window()
        if hasattr(win, "open_tdb_check"):
            self.changed.emit()
            win.open_tdb_check(self.path.text().strip())

    def _load(self, quiet=False):
        p = self.path.text().strip()
        self.db_notice.setVisible(os.path.basename(p) in ['AlCo-16Liu-old.tdb', 'AlCo-16Liu.tdb', 'AlCr-98Sau-LB.tdb', 'AlFe-09Sun-no-option-F.tdb', 'AlFe-09Sun.tdb', 'AlFe-21Mur.tdb', 'AlMn-12Dju.tdb', 'AlMn-18Zhe-mod.tdb', 'AlMn-18Zhe.tdb', 'AlMo-16Pen.tdb', 'AlNb-08Zhu.tdb', 'AlNb-09Wit.tdb', 'AlNb-23Fio.tdb', 'AlNb-98Sau.tdb', 'CoCr-16Li.tdb', 'CoCr-19Wan.tdb', 'CoTa-14Shi.tdb', 'CoTa-19Wan.tdb', 'CoTa-19Zho.tdb', 'CoZr-09Liu.tdb', 'CrNi-06Hal.tdb', 'CrNi-16Tan.tdb', 'CrNi-92Lee-LB.tdb', 'FeMn-23Wal-3g.tdb', 'FeMn-89Hua-modified.tdb', 'FeNi-03Dup-LB.tdb', 'FeNi-03Dup-mod.tdb', 'FeNi-10Cac.tdb', 'FeTi-09Key.tdb', 'MnTi-23Wal-3g.tdb', 'NiTi-09Key.tdb', 'NiTi-14Hu.tdb', 'NiZr-07Wan.tdb', 'NiZr-20Jan.tdb'])
        try:
            self.setCursor(Qt.WaitCursor)
            self.db = load_database(p)
        except Exception as e:
            self.db = None
            if not quiet:
                r = QMessageBox.warning(self, "Database", f"Could not read the database:\n{e}\n\nCheck the file and "
                                        "write a corrected copy?", QMessageBox.Yes | QMessageBox.No)
                if r == QMessageBox.Yes:
                    self._check()
            return
        finally:
            self.unsetCursor()
        self.els.blockSignals(True); self.els.clear()
        for el in database_elements(self.db):
            it = QListWidgetItem(el); it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if el in self.sel_elements else Qt.Unchecked); self.els.addItem(it)
        self.els.blockSignals(False)
        self._elements_changed()

    def _checked(self, lw):
        return [lw.item(i).text() for i in range(lw.count()) if lw.item(i).checkState() == Qt.Checked]

    def _phase_toggled(self, item):
        if item.checkState() == Qt.Checked:
            self.rejected.discard(item.text())
            if self.whitelist and item.text() not in self.whitelist:
                self.whitelist.append(item.text())
        else:
            self.rejected.add(item.text())
        self._update_info(); self.changed.emit()

    def _elements_changed(self, *_):
        if self.db is None:
            return
        els = self._checked(self.els)
        self.sel_elements = set(els)
        self.phs.blockSignals(True); self.phs.clear()
        if els:
            for ph in candidate_phases(self.db, els):
                on = ph not in self.rejected and (not self.whitelist or ph in self.whitelist)
                it = QListWidgetItem(ph); it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if on else Qt.Unchecked); self.phs.addItem(it)
        self.phs.blockSignals(False)
        self._update_info(); self.changed.emit()

    def _update_info(self):
        self.info.setText(f"{len(self._checked(self.els))} elements, {len(self._checked(self.phs))} of "
                          f"{self.phs.count()} phases selected")

    def _set_all(self, on: bool):
        self.phs.blockSignals(True)
        for i in range(self.phs.count()):
            it = self.phs.item(i); it.setCheckState(Qt.Checked if on else Qt.Unchecked)
            (self.rejected.discard if on else self.rejected.add)(it.text())
        self.phs.blockSignals(False)
        if on:
            self.whitelist = []
        self._update_info(); self.changed.emit()

    def values(self) -> dict:
        if self.db is None:
            return self.spec.model_dump() | {"tdb_path": self.path.text().strip()}
        return SystemSpec(tdb_path=self.path.text().strip(), elements=self._checked(self.els), phases=self.whitelist,
                          reject_disordered_parts=True, rejected_phases=sorted(self.rejected)).model_dump()


class EquilibriumEditor(QWidget):
    changed = Signal()

    def __init__(self, params: dict, context_getter=None, result_getter=None, parent=None):
        super().__init__(parent)
        self.p = EquilibriumParams(**params)
        self.context_getter = context_getter or (lambda: {})
        self._unit = self.p.comp_unit
        self._dep = self.p.dependent
        self._tunit = self.p.T_unit
        self._punit = self.p.P_unit
        lay = QVBoxLayout(self)
        top = QFormLayout()
        self.mode = QComboBox(); self.mode.addItems(["single", "step"]); self.mode.setCurrentText(self.p.mode)
        self.mode.currentTextChanged.connect(self._mode_changed)
        top.addRow("Calculation type", self.mode)
        trow = QHBoxLayout(); self.T = _numedit(self.p.T); self.Tu = QComboBox(); self.Tu.addItems(["K", "°C"])
        self.Tu.setCurrentText(self.p.T_unit); trow.addWidget(self.T); trow.addWidget(self.Tu)
        prow = QHBoxLayout(); self.P = _numedit(self.p.P); self.Pu = QComboBox(); self.Pu.addItems(["Pa", "bar", "atm"])
        self.Pu.setCurrentText(self.p.P_unit); prow.addWidget(self.P); prow.addWidget(self.Pu)
        top.addRow("Temperature", trow); top.addRow("Pressure", prow)
        self.cu = QComboBox(); self.cu.addItems(["mole fraction", "at.%", "mass fraction", "wt.%"])
        self.cu.setCurrentText(self.p.comp_unit); top.addRow("Composition unit", self.cu)
        self.dep = QComboBox()
        top.addRow("Dependent (balance) element", self.dep)
        lay.addLayout(top)
        self.table = QTableWidget(0, 2); self.table.setHorizontalHeaderLabels(["Element", "Amount"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); self.table.setMinimumHeight(120)
        lay.addWidget(self.table)
        self.axis_box = QGroupBox("One axis"); af = QFormLayout(self.axis_box)
        self.axv = QComboBox(); self.ax0 = _numedit(self.p.axis_start); self.ax1 = _numedit(self.p.axis_stop)
        self.axd = _numedit(self.p.axis_step)
        af.addRow("Axis variable", self.axv); af.addRow("Min", self.ax0); af.addRow("Max", self.ax1); af.addRow("Step", self.axd)
        lay.addWidget(self.axis_box)
        sbox = QGroupBox("Solver options"); sl = QVBoxLayout(sbox)
        self.solver = SchemaForm(SolverOptions, self.p.solver.model_dump(), labels={
            "engine": "Engine (opencalphad: fast; options below are pycalphad only)",
            "pdens": "Points per degree of freedom (pdens)", "robust": "Robust sampling (ordered phases, 2 starts)",
            "second_pdens": "Second-start pdens",
            "escape": "Escape local minima (drop-one-phase re-solves; slower)", "certified": "Certified equilibrium (driving-force check; slow)",
            "chunk": "Axis points per call (memory)",
            "driving_forces": "Driving forces of all phases (both engines; slow, seconds per point)"})
        sl.addWidget(self.solver); lay.addWidget(sbox)
        lay.addStretch(1)
        for w in (self.T, self.P, self.ax0, self.ax1, self.axd):
            w.editingFinished.connect(self.changed)
        self.axv.currentTextChanged.connect(self.changed)
        self.Tu.currentTextChanged.connect(self._t_unit_changed)
        self.Pu.currentTextChanged.connect(self._p_unit_changed)
        self.cu.currentTextChanged.connect(self._comp_unit_changed)
        self.dep.currentTextChanged.connect(self._dependent_changed)
        self.table.itemChanged.connect(lambda *_: self.changed.emit())
        self.solver.changed.connect(self.changed)
        self.refresh_elements()
        self._mode_changed(self.p.mode)

    # ---- helpers
    def _system(self):
        return self.context_getter().get("system", {})

    def _elements(self):
        return sorted(self._system().get("elements", []))

    def _masses(self):
        try:
            return element_masses(load_database(self._system().get("tdb_path", "")))
        except Exception:
            return {}

    def _table_values(self) -> dict:
        out = {}
        for i in range(self.table.rowCount()):
            el = self.table.item(i, 0).text()
            it = self.table.item(i, 1)
            txt = (it.text() if it else "").strip().replace(",", ".")
            try:
                val = float(txt)
            except ValueError:
                raise ValueError(f"composition of {el}: '{txt}' is not a number")
            if not math.isfinite(val):
                raise ValueError(f"composition of {el} must be finite")
            out[el] = val
        return out

    def _fill_table(self, values: dict, dep: str):
        indep = [e for e in self._elements() if e != dep]
        self.table.blockSignals(True); self.table.setRowCount(len(indep))
        default = 0.1 if self.cu.currentText() == "mole fraction" else (0.05 if self.cu.currentText() == "mass fraction" else 10.0)
        for i, el in enumerate(indep):
            it = QTableWidgetItem(el); it.setFlags(it.flags() & ~Qt.ItemIsEditable); self.table.setItem(i, 0, it)
            self.table.setItem(i, 1, QTableWidgetItem(fmt(values.get(el, default))))
        self.table.blockSignals(False)
        cur = self.axv.currentText() or self.p.axis_variable
        self.axv.blockSignals(True); self.axv.clear(); self.axv.addItems(["T"] + indep)
        self.axv.setCurrentText(cur if cur in ["T"] + indep else "T"); self.axv.blockSignals(False)

    def refresh_elements(self):
        els = self._elements()
        dep = self._dep if self._dep in els else (els[-1] if els else "")
        self.dep.blockSignals(True); self.dep.clear(); self.dep.addItems(els); self.dep.setCurrentText(dep)
        self.dep.blockSignals(False)
        self._dep = dep
        self._fill_table(dict(self.p.composition), dep)

    # ---- conversions that preserve the alloy
    def _axis_is_comp(self):
        return self.axv.currentText() not in ("", "T")

    def _comp_unit_changed(self, new):
        old = self._unit
        try:
            m = self._masses()
            X = units.composition_to_X(self._table_values(), old, self._dep, m)
            table = units.X_to_composition(X, new, self._dep, m)
            axis = None
            if self._axis_is_comp():
                # Claude 2026-12-12: composition axes in any unit; the axis ends are converted with the other
                # elements at the table composition (mass and mole axes are different paths through composition space)
                el = self.axv.currentText()
                ends = []
                for w in (self.ax0, self.ax1):
                    vals = dict(self._table_values()); vals[el] = _num(w, "axis")
                    Xe = units.composition_to_X(vals, old, self._dep, m)
                    ends.append(units.X_to_composition(Xe, new, self._dep, m)[el])
                a0, a1 = _num(self.ax0, "axis"), _num(self.ax1, "axis")
                stp = _num(self.axd, "axis step") * ((ends[1] - ends[0]) / (a1 - a0) if a1 != a0 else 1.0)
                axis = [ends[0], ends[1], abs(stp)]
        except Exception as e:
            self.cu.blockSignals(True); self.cu.setCurrentText(old); self.cu.blockSignals(False)
            QMessageBox.warning(self, "Composition", f"Unit not changed: {e}")
            return
        self._fill_table(table, self._dep)
        if axis is not None:
            for w, x in zip((self.ax0, self.ax1, self.axd), axis):
                w.setText(fmt(x))
        self._unit = new; self.changed.emit()

    def _dependent_changed(self, new):
        old = self._dep
        if not old or new == old:
            self._dep = new; self._fill_table(self._safe_values(), new); self.changed.emit(); return
        if self.axv.currentText() == new:
            self.dep.blockSignals(True); self.dep.setCurrentText(old); self.dep.blockSignals(False)
            QMessageBox.warning(self, "Composition", f"{new} is the axis variable: change the axis before making it "
                                                     "the balance element")
            return
        try:
            m = self._masses()
            X = units.composition_to_X(self._table_values(), self._unit, old, m)
            X[old] = 1.0 - sum(X.values())
            Xnew = {e: x for e, x in X.items() if e != new}
            table = units.X_to_composition(Xnew, self._unit, new, m)
        except Exception as e:
            self.dep.blockSignals(True); self.dep.setCurrentText(old); self.dep.blockSignals(False)
            QMessageBox.warning(self, "Composition", f"Balance element not changed: {e}")
            return
        self._fill_table(table, new)
        self._dep = new; self.changed.emit()

    def _safe_values(self):
        try:
            return self._table_values()
        except ValueError:
            return {}

    def _t_unit_changed(self, new):
        old = self._tunit
        for w in [self.T] + ([self.ax0, self.ax1] if self.axv.currentText() == "T" else []):
            try:
                w.setText(fmt(units.t_from_K(units.t_to_K(_num(w, "temperature"), old), new)))
            except ValueError:
                pass
        self._tunit = new; self.changed.emit()

    def _p_unit_changed(self, new):
        old = self._punit
        try:
            self.P.setText(fmt(units.p_to_Pa(_num(self.P, "pressure"), old) / units.p_to_Pa(1.0, new)))
        except ValueError:
            pass
        self._punit = new; self.changed.emit()

    def _mode_changed(self, mode):
        self.axis_box.setVisible(mode == "step"); self.changed.emit()

    def values(self) -> dict:
        return EquilibriumParams(
            mode=self.mode.currentText(), T=_num(self.T, "temperature"), T_unit=self.Tu.currentText(),
            P=_num(self.P, "pressure"), P_unit=self.Pu.currentText(), comp_unit=self.cu.currentText(),
            dependent=self.dep.currentText(), composition=self._table_values(),
            axis_variable=self.axv.currentText() or "T", axis_start=_num(self.ax0, "axis min"),
            axis_stop=_num(self.ax1, "axis max"), axis_step=_num(self.axd, "axis step"),
            solver=SolverOptions(**self.solver.values()),
        ).model_dump()


class GenericEditor(SchemaForm):
    """Schema-driven editor; offers the labels/components of the parent result as choices."""

    def __init__(self, params: dict, context_getter=None, result_getter=None, parent=None, model=None):
        res = result_getter() if result_getter else None
        choices = {}
        if res is not None:
            ds = res.dataset
            phases = ds["seg_phase"].values if res.kind == "map" else (ds["label"].values if "label" in ds else [])
            choices = {"element": [str(c) for c in ds["component"].values] if "component" in ds else [],
                       "phase": sorted({str(l) for l in phases}),
                       # reference state of MU/activity: SER or any phase of the calculation (Claude 2026-12-13)
                       "reference": ["SER"] + [str(x) for x in (res.meta or {}).get("phases", [])]}
        item_labels = {}
        if model is not None and "quantity" in model.model_fields:   # descriptive names of the plotted quantities
            from ..core import plotting, scheil_plotting
            item_labels["quantity"] = {**plotting.QUANTITIES, **scheil_plotting.QUANTITIES}
        super().__init__(model, params, choices=choices, parent=parent, item_labels=item_labels)


class PhaseDiagramEditor(QWidget):
    """Two axes (T or a composition), fixed conditions and the compositions of the remaining elements (isopleths)."""
    changed = Signal()

    def __init__(self, params: dict, context_getter=None, result_getter=None, parent=None):
        super().__init__(parent)
        self.p = PhaseDiagramParams(**params)
        self.context_getter = context_getter or (lambda: {})
        self.fixed_vals = dict(self.p.composition)     # live, in the current composition unit
        self._tunit, self._cunit = self.p.T_unit, self.p.comp_unit
        lay = QVBoxLayout(self)
        box = QGroupBox("Axes"); g = QGridLayout(box)
        for j, h in enumerate(("", "Variable", "Min", "Max", "Step")):
            g.addWidget(QLabel(f"<b>{h}</b>"), 0, j)
        self.ax = {}
        for i, (k, lab) in enumerate((("x", "X axis"), ("y", "Y axis")), start=1):
            var = QComboBox()
            a, b, st = (_numedit(getattr(self.p, f"{k}_{n}")) for n in ("start", "stop", "step"))
            g.addWidget(QLabel(lab), i, 0); g.addWidget(var, i, 1); g.addWidget(a, i, 2); g.addWidget(b, i, 3); g.addWidget(st, i, 4)
            self.ax[k] = (var, a, b, st)
            for w in (a, b, st):
                w.editingFinished.connect(self.changed)
            var.currentTextChanged.connect(lambda _t, k=k: self._axis_changed(k))
        self.axis_note = QLabel(""); self.axis_note.setStyleSheet("color: gray"); g.addWidget(self.axis_note, 3, 0, 1, 5)
        lay.addWidget(box)
        f = QFormLayout()
        trow = QHBoxLayout(); self.T = _numedit(self.p.T); self.Tu = QComboBox(); self.Tu.addItems(["K", "°C"])
        self.Tu.setCurrentText(self.p.T_unit); trow.addWidget(self.T); trow.addWidget(self.Tu)
        prow = QHBoxLayout(); self.P = _numedit(self.p.P); self.Pu = QComboBox(); self.Pu.addItems(["Pa", "bar", "atm"])
        self.Pu.setCurrentText(self.p.P_unit); prow.addWidget(self.P); prow.addWidget(self.Pu)
        self.T_label = QLabel("Temperature (fixed)")
        f.addRow(self.T_label, trow); f.addRow("Pressure", prow)
        self.cu = QComboBox(); self.cu.addItems(["mole fraction", "at.%", "mass fraction", "wt.%"])
        self.cu.setCurrentText(self.p.comp_unit)
        self.cu.setToolTip("mass units define the diagram in mass fractions (fixed wt.% of the other elements); "
                           "OpenCalphad grid engine only")
        f.addRow("Composition unit", self.cu)
        self.dep = QComboBox(); f.addRow("Dependent (balance) element", self.dep)
        lay.addLayout(f)
        self.table = QTableWidget(0, 2); self.table.setHorizontalHeaderLabels(["Fixed element", "Amount"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); self.table.setMinimumHeight(90)
        self.table.itemChanged.connect(self._table_edited)
        lay.addWidget(self.table)
        erow = QFormLayout()
        self.engine = QComboBox(); self.engine.addItems(["opencalphad", "pycalphad"]); self.engine.setCurrentText(self.p.engine)
        self.engine.setToolTip("opencalphad: grid of point equilibria (fast, default); pycalphad: pycalphad.mapping "
                               "(boundary tracing; slower)")
        erow.addRow("Engine", self.engine); lay.addLayout(erow)
        self.gbox = QGroupBox("Grid options (OpenCalphad)"); gl = QVBoxLayout(self.gbox)
        self.gopts = SchemaForm(OCMapOptions, self.p.grid.model_dump(), labels={
            "nx": "Grid points along x", "ny": "Grid points along y",
            "refine": "Bisection steps per boundary crossing", "basin": "Basin search at every point (slower)",
            "min_amount": "Smallest phase amount counted"})
        gl.addWidget(self.gopts); lay.addWidget(self.gbox)
        self.obox = QGroupBox("Mapping options (pycalphad)"); ol = QVBoxLayout(self.obox)
        self.opts = SchemaForm(MapOptions, self.p.options.model_dump(), labels={
            "ordered_sampler": "Ordered-phase sampler (B2, L12) in the global checks",
            "global_min_pdens": "Global-minimum check pdens", "global_min_tol": "Global-minimum tolerance",
            "max_iterations": "Maximum iterations"})
        ol.addWidget(self.opts); lay.addWidget(self.obox); lay.addStretch(1)
        self.engine.currentTextChanged.connect(self._engine_changed)
        self.gopts.changed.connect(self.changed)
        self._engine_changed(self.p.engine, emit=False)
        self.T.editingFinished.connect(self.changed); self.P.editingFinished.connect(self.changed)
        self.Pu.currentTextChanged.connect(self._p_unit_changed)
        self.Tu.currentTextChanged.connect(self._t_unit_changed)
        self.cu.currentTextChanged.connect(self._c_unit_changed)
        self.dep.currentTextChanged.connect(lambda *_: self._refresh(keep_dep=False))
        self.opts.changed.connect(self.changed)
        self._populate()

    def _engine_changed(self, eng, emit=True):
        self.gbox.setVisible(eng == "opencalphad"); self.obox.setVisible(eng == "pycalphad")
        if emit:
            self.changed.emit()

    # ---- element lists
    def _elements(self):
        return sorted(self.context_getter().get("system", {}).get("elements", []))

    def _populate(self):
        els = self._elements()
        xv, yv, dep = resolve(self.p, els) if els else (self.p.x_variable, self.p.y_variable, self.p.dependent)
        for k, val in (("x", xv), ("y", yv)):
            var = self.ax[k][0]
            var.blockSignals(True); var.clear(); var.addItems(["T"] + els); var.setCurrentText(val); var.blockSignals(False)
        self._dep_value = dep
        self._refresh(keep_dep=True)

    def _axis_vars(self):
        return [self.ax[k][0].currentText() for k in ("x", "y")]

    def _refresh(self, keep_dep: bool):
        els = self._elements()
        axes = [a for a in self._axis_vars() if a != "T"]
        cur = self._dep_value if keep_dep else self.dep.currentText()
        cands = [e for e in els if e not in axes]
        if cur not in cands:
            cur = cands[-1] if cands else ""
        self.dep.blockSignals(True); self.dep.clear(); self.dep.addItems(cands); self.dep.setCurrentText(cur)
        self.dep.blockSignals(False)
        self._dep_value = cur
        fixed = [e for e in cands if e != cur]
        default = 10.0 if self.cu.currentText() in ("at.%", "wt.%") else 0.1
        self.table.blockSignals(True); self.table.setRowCount(len(fixed))
        for i, el in enumerate(fixed):
            it = QTableWidgetItem(el); it.setFlags(it.flags() & ~Qt.ItemIsEditable); self.table.setItem(i, 0, it)
            self.table.setItem(i, 1, QTableWidgetItem(fmt(self.fixed_vals.setdefault(el, default))))
        self.table.blockSignals(False)
        self.table.setVisible(bool(fixed))
        isothermal = "T" not in self._axis_vars()
        self.T.setEnabled(isothermal); self.T_label.setEnabled(isothermal)
        kinds = {2: "binary T-x diagram", 3: "ternary isothermal section" if isothermal else "isopleth"}
        n = len(els)
        if isothermal and len(axes) == 2 and n == 3:
            note = "ternary isothermal section (tie-lines in the plane)"
        elif not isothermal and len(axes) == 1:
            note = kinds[2] if n == 2 else "isopleth: the other compositions are fixed below"
        else:
            note = "unsupported combination: use T + one composition (binary / isopleth) or two compositions of a ternary"
        self.axis_note.setText(note)
        self.changed.emit()

    def _axis_changed(self, k):
        var, a, b, st = self.ax[k]
        name = var.currentText()
        scale = 100.0 if self.cu.currentText() in ("at.%", "wt.%") else 1.0
        if name == "T":
            lo, hi = (500.0, 1800.0) if self.Tu.currentText() == "°C" else (773.15, 2073.15)
            a.setText(fmt(lo)); b.setText(fmt(hi)); st.setText(fmt(10.0))
        else:
            a.setText(fmt(0.0)); b.setText(fmt(1.0 * scale)); st.setText(fmt(0.01 * scale))
        self._refresh(keep_dep=False)

    def _table_edited(self, item):
        if item.column() == 1:
            el = self.table.item(item.row(), 0).text()
            try:
                self.fixed_vals[el] = float(item.text().replace(",", "."))
            except ValueError:
                self.fixed_vals[el] = float("nan")       # remembered as invalid: never silently replaced
            self.changed.emit()

    def _check_fixed(self):
        bad = [e for e in self._visible_fixed() if not math.isfinite(self.fixed_vals.get(e, float("nan")))]
        if bad:
            raise ValueError(f"invalid fixed composition for {bad}")

    def _visible_fixed(self):
        return [self.table.item(i, 0).text() for i in range(self.table.rowCount())]

    # ---- unit changes convert the displayed numbers (same physical diagram)
    def _t_unit_changed(self, new):
        old = self._tunit
        ws = [self.T] + [w for k in ("x", "y") if self.ax[k][0].currentText() == "T" for w in self.ax[k][1:3]]
        try:
            vals = [units.t_from_K(units.t_to_K(_num(w, "temperature"), old), new) for w in ws]
        except ValueError as e:
            self.Tu.blockSignals(True); self.Tu.setCurrentText(old); self.Tu.blockSignals(False)
            QMessageBox.warning(self, "Temperature", str(e)); return
        for w, x in zip(ws, vals):
            w.setText(fmt(x))
        self._tunit = new; self.changed.emit()

    def _c_unit_changed(self, new):
        old = self._cunit
        pct = ("at.%", "wt.%")
        f = 100.0 if (old not in pct and new in pct) else (0.01 if (old in pct and new not in pct) else 1.0)
        ws = [w for k in ("x", "y") if self.ax[k][0].currentText() != "T" for w in self.ax[k][1:]]
        try:
            self._check_fixed()
            vals = [_num(w, "composition axis") * f for w in ws]
        except ValueError as e:
            self.cu.blockSignals(True); self.cu.setCurrentText(old); self.cu.blockSignals(False)
            QMessageBox.warning(self, "Composition", str(e)); return
        for w, x in zip(ws, vals):
            w.setText(fmt(x))
        self.fixed_vals = {e: x * f for e, x in self.fixed_vals.items()}
        self._cunit = new
        self._refresh(keep_dep=True)

    def _p_unit_changed(self, new):
        old = self.Pu.property("unit") or self.p.P_unit
        try:
            Pa = units.p_to_Pa(_num(self.P, "pressure"), old)
        except ValueError as e:
            self.Pu.blockSignals(True); self.Pu.setCurrentText(old); self.Pu.blockSignals(False)
            QMessageBox.warning(self, "Pressure", str(e)); return
        self.P.setText(fmt(Pa / units.p_to_Pa(1.0, new)))
        self.Pu.setProperty("unit", new); self.changed.emit()

    def values(self) -> dict:
        xv, yv = self._axis_vars()
        dep = self.dep.currentText()
        comp = {}
        for i in range(self.table.rowCount()):
            el = self.table.item(i, 0).text()
            comp[el] = _num(QLineEdit(self.table.item(i, 1).text()), f"fixed composition of {el}")
        out = {"x_variable": xv, "y_variable": yv, "T": _num(self.T, "temperature"), "T_unit": self.Tu.currentText(),
               "P": _num(self.P, "pressure"), "P_unit": self.Pu.currentText(), "comp_unit": self.cu.currentText(),
               "dependent": dep, "composition": comp, "options": MapOptions(**self.opts.values()),
               "engine": self.engine.currentText(), "grid": OCMapOptions(**self.gopts.values())}
        for k in ("x", "y"):
            _, a, b, st = self.ax[k]
            out[f"{k}_start"] = _num(a, f"{k} axis min"); out[f"{k}_stop"] = _num(b, f"{k} axis max")
            out[f"{k}_step"] = _num(st, f"{k} axis step")
        return PhaseDiagramParams(**out).model_dump()


class ScheilEditor(QWidget):
    """Scheil Calculator (2026-12-06): the composition input of the Equilibrium Calculator (start temperature in the
    temperature field) plus the Scheil options."""
    changed = Signal()

    def __init__(self, params: dict, context_getter=None, result_getter=None, parent=None):
        super().__init__(parent)
        from ..activities.scheil import ScheilParams
        self.p = ScheilParams(**params)
        ep = EquilibriumParams(mode="single", T=self.p.T_start, T_unit=self.p.T_unit, P=self.p.P, P_unit=self.p.P_unit,
                               comp_unit=self.p.comp_unit, dependent=self.p.dependent, composition=self.p.composition,
                               solver=SolverOptions(engine=self.p.engine))
        lay = QVBoxLayout(self)
        self.inner = EquilibriumEditor(ep.model_dump(), context_getter, result_getter)
        form = self.inner.layout().itemAt(0).layout()
        for w in (self.inner.mode,):
            form.labelForField(w).hide(); w.hide()
        for r in range(form.rowCount()):
            it = form.itemAt(r, QFormLayout.LabelRole)
            if it is not None and it.widget() is not None and it.widget().text() == "Temperature":
                it.widget().setText("Start temperature")
        self.inner.axis_box.hide()
        for i in range(self.inner.layout().count()):          # hide the equilibrium solver options box
            w = self.inner.layout().itemAt(i).widget()
            if isinstance(w, QGroupBox) and w.title() == "Solver options":
                w.hide()
        self.inner.changed.connect(self._inner_changed)
        lay.addWidget(QLabel("Temperature = start temperature of the solidification (the alloy must be fully liquid)."))
        lay.addWidget(self.inner)
        box = QGroupBox("Scheil options"); f = QFormLayout(box)
        self.engine = QComboBox(); self.engine.addItems(["opencalphad", "pycalphad"]); self.engine.setCurrentText(self.p.engine)
        self.tmin = _numedit(self.p.T_min); self.step = _numedit(self.p.step); self.fl = _numedit(self.p.liquid_fraction_stop)
        self.eqc = QComboBox(); self.eqc.addItems(["yes", "no"]); self.eqc.setCurrentText("yes" if self.p.equilibrium_curve else "no")
        self.eqs = _numedit(self.p.equilibrium_step)
        self.basin = QComboBox(); self.basin.addItems(["yes", "no"]); self.basin.setCurrentText("yes" if self.p.basin else "no")
        f.addRow("Engine", self.engine)
        f.addRow("Minimum temperature (same unit)", self.tmin)
        f.addRow("Temperature step (K)", self.step)
        f.addRow("Stop at liquid fraction", self.fl)
        f.addRow("Equilibrium solidification curve", self.eqc)
        f.addRow("Equilibrium curve step (K)", self.eqs)
        f.addRow("OpenCalphad basin search", self.basin)
        lay.addWidget(box); lay.addStretch(1)
        for w in (self.tmin, self.step, self.fl, self.eqs):
            w.editingFinished.connect(self.changed)
        for w in (self.engine, self.eqc, self.basin):
            w.currentTextChanged.connect(self.changed)
        self.inner.Tu.currentTextChanged.connect(self._t_unit)
        self._tu = self.p.T_unit

    def _inner_changed(self):
        # during a temperature-unit switch the inner editor has converted only the start temperature: wait for
        # _t_unit (which converts the minimum temperature and emits once)
        if self.inner.Tu.currentText() != self._tu:
            return
        self.changed.emit()

    def _t_unit(self, new):
        """the start temperature is converted by the inner editor (which already emitted `changed`); convert the
        minimum temperature too and emit again, so the committed parameters never mix the two units"""
        try:
            self.tmin.setText(fmt(units.t_from_K(units.t_to_K(_num(self.tmin, "minimum temperature"), self._tu), new)))
        except ValueError:
            pass
        self._tu = new
        self.changed.emit()

    def values(self) -> dict:
        from ..activities.scheil import ScheilParams
        e = self.inner.values()
        return ScheilParams(engine=self.engine.currentText(), T_unit=e["T_unit"], T_start=e["T"],
                            T_min=_num(self.tmin, "minimum temperature"), step=_num(self.step, "temperature step"),
                            liquid_fraction_stop=_num(self.fl, "liquid fraction"), P=e["P"], P_unit=e["P_unit"],
                            comp_unit=e["comp_unit"], dependent=e["dependent"], composition=e["composition"],
                            equilibrium_curve=self.eqc.currentText() == "yes",
                            equilibrium_step=_num(self.eqs, "equilibrium step"),
                            basin=self.basin.currentText() == "yes").model_dump()


EDITORS = {"system": SystemEditor, "equilibrium": EquilibriumEditor, "phase_diagram": PhaseDiagramEditor,
           "scheil": ScheilEditor}


# ---------------------------------------------------------------------------------------------- Claude 2026-12-12
def _strip_equilibrium_editor(inner, hide=("Calculation type", "Temperature", "Pressure")):
    """hide rows of an embedded EquilibriumEditor (by label), its axis box and its solver box"""
    form = inner.layout().itemAt(0).layout()
    for r in range(form.rowCount()):
        it = form.itemAt(r, QFormLayout.LabelRole)
        fld = form.itemAt(r, QFormLayout.FieldRole)
        if it is not None and it.widget() is not None and it.widget().text() in hide:
            it.widget().hide()
            if fld is not None:
                if fld.widget() is not None:
                    fld.widget().hide()
                elif fld.layout() is not None:
                    for k in range(fld.layout().count()):
                        w = fld.layout().itemAt(k).widget()
                        if w is not None:
                            w.hide()
    inner.axis_box.hide()
    for i in range(inner.layout().count()):
        w = inner.layout().itemAt(i).widget()
        if isinstance(w, QGroupBox) and w.title() == "Solver options":
            w.hide()


class MaterialToMaterialEditor(QWidget):
    """Material A, material B (each with its own unit and balance element), mixing basis, one axis or f x T diagram."""
    changed = Signal()

    def __init__(self, params: dict, context_getter=None, result_getter=None, parent=None):
        super().__init__(parent)
        from ..activities.material_to_material import MaterialToMaterialParams
        self.p = MaterialToMaterialParams(**params)
        lay = QVBoxLayout(self)
        top = QFormLayout()
        self.mode = QComboBox()
        self.mode.addItem("One axis: fraction of B at a fixed temperature", "one_axis")
        self.mode.addItem("Phase diagram: fraction of B x temperature", "phase_diagram")
        self.mode.setCurrentIndex(max(0, self.mode.findData(self.p.mode)))
        top.addRow("Calculation type", self.mode)
        self.mix = QComboBox(); self.mix.addItems(["mass", "mole"]); self.mix.setCurrentText(self.p.mixing_basis)
        self.mix.setToolTip("f = mass fraction (dilution of a weld) or mole fraction of material B")
        top.addRow("Mixing basis of f", self.mix)
        trow = QHBoxLayout(); self.T = _numedit(self.p.T); self.Tu = QComboBox(); self.Tu.addItems(["K", "°C"])
        self.Tu.setCurrentText(self.p.T_unit); trow.addWidget(self.T); trow.addWidget(self.Tu)
        self.T_label = QLabel("Temperature")
        top.addRow(self.T_label, trow)
        prow = QHBoxLayout(); self.P = _numedit(self.p.P); self.Pu = QComboBox(); self.Pu.addItems(["Pa", "bar", "atm"])
        self.Pu.setCurrentText(self.p.P_unit); prow.addWidget(self.P); prow.addWidget(self.Pu)
        top.addRow("Pressure", prow)
        lay.addLayout(top)
        self.mat = {}
        row = QHBoxLayout()
        for k in ("A", "B"):
            spec = getattr(self.p, f"material_{k}")
            ep = EquilibriumParams(mode="single", comp_unit=spec.comp_unit, dependent=spec.dependent,
                                   composition=spec.composition)
            box = QGroupBox(f"Material {k}"); bl = QVBoxLayout(box)
            ed = EquilibriumEditor(ep.model_dump(), context_getter, result_getter)
            _strip_equilibrium_editor(ed)
            ed.changed.connect(self.changed)
            bl.addWidget(ed); row.addWidget(box)
            self.mat[k] = ed
        lay.addLayout(row)
        self.fbox = QGroupBox("Fraction of material B"); ff = QFormLayout(self.fbox)
        self.f0, self.f1, self.fd = _numedit(self.p.f_start), _numedit(self.p.f_stop), _numedit(self.p.f_step)
        ff.addRow("Start", self.f0); ff.addRow("Stop", self.f1); ff.addRow("Step (one axis)", self.fd)
        lay.addWidget(self.fbox)
        self.tbox = QGroupBox("Temperature axis (phase diagram, same unit)"); tf = QFormLayout(self.tbox)
        self.T0, self.T1 = _numedit(self.p.T_start), _numedit(self.p.T_stop)
        tf.addRow("Min", self.T0); tf.addRow("Max", self.T1)
        lay.addWidget(self.tbox)
        self.sbox = QGroupBox("Solver options (one axis)"); sl = QVBoxLayout(self.sbox)
        self.solver = SchemaForm(SolverOptions, self.p.solver.model_dump(), labels={
            "engine": "Engine (opencalphad: fast; options below are pycalphad only)"})
        sl.addWidget(self.solver); lay.addWidget(self.sbox)
        self.gbox = QGroupBox("Phase diagram (grid of point equilibria)"); gl = QFormLayout(self.gbox)
        self.engine = QComboBox(); self.engine.addItems(["opencalphad", "pycalphad"]); self.engine.setCurrentText(self.p.engine)
        gl.addRow("Engine", self.engine)
        self.gopts = SchemaForm(OCMapOptions, self.p.grid.model_dump(), labels={
            "nx": "Grid points along f", "ny": "Grid points along T", "refine": "Bisection steps per boundary crossing",
            "basin": "Basin search at every point (slower)", "min_amount": "Smallest phase amount counted"})
        gl.addRow(self.gopts)
        lay.addWidget(self.gbox); lay.addStretch(1)
        for w in (self.T, self.P, self.f0, self.f1, self.fd, self.T0, self.T1):
            w.editingFinished.connect(self.changed)
        for w in (self.mix, self.Pu, self.engine):
            w.currentTextChanged.connect(self.changed)
        self.Tu.currentTextChanged.connect(self._t_unit_changed)
        self._tunit = self.p.T_unit
        self.solver.changed.connect(self.changed); self.gopts.changed.connect(self.changed)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()

    def refresh_elements(self):
        for ed in self.mat.values():
            ed.refresh_elements()

    def _mode_changed(self, *_):
        diag = self.mode.currentData() == "phase_diagram"
        self.tbox.setVisible(diag); self.gbox.setVisible(diag); self.sbox.setVisible(not diag)
        self.T.setEnabled(not diag); self.T_label.setEnabled(not diag)
        self.changed.emit()

    def _t_unit_changed(self, new):
        old = self._tunit
        for w in (self.T, self.T0, self.T1):
            try:
                w.setText(fmt(units.t_from_K(units.t_to_K(_num(w, "temperature"), old), new)))
            except ValueError:
                pass
        self._tunit = new; self.changed.emit()

    def values(self) -> dict:
        from ..activities.material_to_material import MaterialSpec, MaterialToMaterialParams
        mats = {}
        for k, ed in self.mat.items():
            e = ed.values()
            mats[k] = MaterialSpec(comp_unit=e["comp_unit"], dependent=e["dependent"], composition=e["composition"])
        return MaterialToMaterialParams(
            mode=self.mode.currentData(), material_A=mats["A"], material_B=mats["B"], mixing_basis=self.mix.currentText(),
            f_start=_num(self.f0, "f start"), f_stop=_num(self.f1, "f stop"), f_step=_num(self.fd, "f step"),
            T=_num(self.T, "temperature"), T_unit=self.Tu.currentText(), T_start=_num(self.T0, "T min"),
            T_stop=_num(self.T1, "T max"), P=_num(self.P, "pressure"), P_unit=self.Pu.currentText(),
            solver=SolverOptions(**self.solver.values()), engine=self.engine.currentText(),
            grid=OCMapOptions(**self.gopts.values())).model_dump()


class MsEditor(QWidget):
    """Ms Calculator: alloy (database elements), additional elements in wt.%, models, parent/product phases."""
    changed = Signal()

    def __init__(self, params: dict, context_getter=None, result_getter=None, parent=None):
        super().__init__(parent)
        from ..activities.martensite import MODEL_KEYS, MODEL_TITLES, MsParams
        from ..core.martensite import EMPIRICAL
        self.p = MsParams(**params)
        self.context_getter = context_getter or (lambda: {})
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Alloy (elements of the System Definer):"))
        ep = EquilibriumParams(mode="single", comp_unit=self.p.comp_unit, dependent=self.p.dependent,
                               composition=self.p.composition, P=self.p.P, P_unit=self.p.P_unit)
        self.inner = EquilibriumEditor(ep.model_dump(), context_getter, result_getter)
        _strip_equilibrium_editor(self.inner, hide=("Calculation type", "Temperature"))
        self.inner.changed.connect(self.changed)
        lay.addWidget(self.inner)
        abox = QGroupBox("Additional elements not in the database (wt.% of the alloy; empirical equations only)")
        al = QVBoxLayout(abox)
        self.extra = QTableWidget(0, 2); self.extra.setHorizontalHeaderLabels(["Element", "wt.%"])
        self.extra.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); self.extra.setMinimumHeight(120)
        al.addWidget(self.extra)
        self.extra.itemChanged.connect(lambda *_: self.changed.emit())
        lay.addWidget(abox)
        mbox = QGroupBox("Models"); ml = QVBoxLayout(mbox)
        self.models = QListWidget(); self.models.setSelectionMode(QAbstractItemView.NoSelection)
        for k in MODEL_KEYS:
            fam = "database" if k in ("t0", "ghosh_olson") else EMPIRICAL[k].family
            it = QListWidgetItem(f"{MODEL_TITLES[k]}   [{fam}]"); it.setData(Qt.UserRole, k)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if k in self.p.models else Qt.Unchecked)
            if k in EMPIRICAL:
                it.setToolTip(f"{EMPIRICAL[k].ref}\nscope: {EMPIRICAL[k].scope}\ntypical error: {EMPIRICAL[k].error}")
            self.models.addItem(it)
        self.models.setMinimumHeight(200)
        self.models.itemChanged.connect(lambda *_: self.changed.emit())
        ml.addWidget(self.models); lay.addWidget(mbox)
        tbox = QGroupBox("Thermodynamic models (T0, Ghosh-Olson)"); tf = QFormLayout(tbox)
        self.parent_ph = QComboBox(); self.parent_ph.setEditable(True)
        self.product_ph = QComboBox(); self.product_ph.setEditable(True)
        self.tmin, self.tmax, self.tstep = _numedit(self.p.T_min), _numedit(self.p.T_max), _numedit(self.p.T_step)
        tf.addRow("Parent phase", self.parent_ph); tf.addRow("Product phase", self.product_ph)
        tf.addRow("Scan from (K)", self.tmin); tf.addRow("to (K)", self.tmax); tf.addRow("step (K)", self.tstep)
        lay.addWidget(tbox); lay.addStretch(1)
        for w in (self.tmin, self.tmax, self.tstep):
            w.editingFinished.connect(self.changed)
        for w in (self.parent_ph, self.product_ph):
            w.currentTextChanged.connect(self.changed)
        self._fill_extra(self.p.additional_wt)
        self.refresh_elements()

    def _fill_extra(self, vals: dict):
        self.extra.blockSignals(True); self.extra.setRowCount(len(vals))
        for i, (el, v) in enumerate(vals.items()):
            it = QTableWidgetItem(el.capitalize()); it.setFlags(it.flags() & ~Qt.ItemIsEditable); self.extra.setItem(i, 0, it)
            self.extra.setItem(i, 1, QTableWidgetItem(fmt(v)))
        self.extra.blockSignals(False)

    def refresh_elements(self):
        self.inner.refresh_elements()
        phases = []
        try:
            sysp = self.context_getter().get("system", {})
            db = load_database(sysp.get("tdb_path", ""))
            phases = sorted(db.phases)
        except Exception:
            pass
        for cb, val in ((self.parent_ph, self.p.parent), (self.product_ph, self.p.product)):
            cur = cb.currentText() or val
            cb.blockSignals(True); cb.clear(); cb.addItems(phases); cb.setCurrentText(cur); cb.blockSignals(False)
        els = {e.upper() for e in self.context_getter().get("system", {}).get("elements", [])}
        for i in range(self.extra.rowCount()):    # an additional element that is in the system is given in the table
            hidden = self.extra.item(i, 0).text().upper() in els
            self.extra.setRowHidden(i, hidden)

    def values(self) -> dict:
        from ..activities.martensite import MsParams
        e = self.inner.values()
        extra = {}
        for i in range(self.extra.rowCount()):
            if self.extra.isRowHidden(i):
                continue
            el = self.extra.item(i, 0).text().upper()
            extra[el] = _num(QLineEdit(self.extra.item(i, 1).text() if self.extra.item(i, 1) else ""), f"wt.% of {el}")
        models = [self.models.item(i).data(Qt.UserRole) for i in range(self.models.count())
                  if self.models.item(i).checkState() == Qt.Checked]
        return MsParams(comp_unit=e["comp_unit"], dependent=e["dependent"], composition=e["composition"],
                        additional_wt=extra, models=models, parent=self.parent_ph.currentText().strip(),
                        product=self.product_ph.currentText().strip(), T_min=_num(self.tmin, "T min"),
                        T_max=_num(self.tmax, "T max"), T_step=_num(self.tstep, "T step"), P=e["P"],
                        P_unit=e["P_unit"]).model_dump()


EDITORS.update({"mat2mat": MaterialToMaterialEditor, "ms": MsEditor})
