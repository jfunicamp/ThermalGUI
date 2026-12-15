"""TDB tools of the main window (Claude 2026-12-13): the quality panel of the merged database (Help menu) and the
dialog that checks a TDB and writes a corrected copy (Tools menu, System Definer 'Check...' button).
The checks and the conversion are in core/tdb_check.py."""
from __future__ import annotations

import gc
import os
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout)

from ..core.tdb_check import Report, check_tdb, convert_tdb, quality_panel

COLORS = {"error": "#c62828", "warning": "#b26a00", "info": "#555555", "automatic": "#2e7d32"}
FIX_TEXT = {"convert": "corrected copy", "automatic": "done at calculation", "manual": "edit the file", "": ""}


def open_quality_panel(parent, tdb_path: str | None, log=lambda s: None) -> Path | None:
    """opens the HTML quality panel in the browser; returns it (None if there is none)"""
    panel, note = quality_panel(tdb_path or "")
    log(f"TDB quality panel: {note}")
    if panel is None:
        QMessageBox.information(parent, "TDB quality panel", note)
        return None
    if "showing" in note or "does not describe" in note:
        box = QMessageBox(QMessageBox.Information, "TDB quality panel", note, QMessageBox.Ok, parent)
        box.setModal(False); box.show()
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(panel)))
    return panel


class _Relay(QObject):
    done = Signal(object, str)          # Report | None, error text
    progress = Signal(str)


# The check runs in a Python thread. A garbage collection started there could destroy Qt objects that died in the
# GUI (old windows, dialogs) outside the GUI thread, which crashes Qt (access violation, seen 14/12 in the tests).
# So the GUI thread collects first and automatic collection stays off until the check ends; the end is signalled
# through an object that lives as long as the module, so it arrives even if the dialog was closed meanwhile.
class _GcGuard(QObject):
    release = Signal()

    def __init__(self):
        super().__init__()
        self.holds = 0
        self.was_enabled = True
        self.release.connect(self._release, Qt.QueuedConnection)

    def hold(self):                      # GUI thread
        if self.holds == 0:
            gc.collect()
            self.was_enabled = gc.isenabled()
            gc.disable()
        self.holds += 1

    def _release(self):                  # GUI thread (queued from the check thread)
        self.holds = max(self.holds - 1, 0)
        if self.holds == 0 and self.was_enabled:
            gc.enable()


_GC_GUARD: _GcGuard | None = None


def _gc_guard() -> _GcGuard:
    global _GC_GUARD
    if _GC_GUARD is None:
        _GC_GUARD = _GcGuard()
    return _GC_GUARD


class TdbCheckDialog(QDialog):
    """Check a TDB (fast text and pycalphad checks; optional deep test of the phase models and OpenCalphad for a set
    of elements), list what was found and write a corrected copy that can replace the database of the project."""
    use_copy = Signal(str)               # path of a written copy the user chose for the current project

    def __init__(self, parent=None, tdb_path: str = "", elements=None, can_use: bool = True):
        super().__init__(parent)
        self.setWindowTitle("Check / convert a TDB")
        self.resize(980, 600)
        self.report: Report | None = None
        self.can_use = can_use
        self.relay = _Relay(); self.relay.done.connect(self._finished); self.relay.progress.connect(self._progress)
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.path = QLineEdit(tdb_path); self.path.setPlaceholderText("TDB file")
        b = QPushButton("Browse..."); b.clicked.connect(self._browse)
        row.addWidget(QLabel("Database")); row.addWidget(self.path, 1); row.addWidget(b)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.deep = QCheckBox("Deep test for the elements")
        self.deep.setToolTip("builds the pycalphad model of every phase of these elements and reads the database in "
                             "OpenCalphad (separate process), then solves one equilibrium; takes seconds to a minute")
        self.els = QLineEdit(", ".join(elements or [])); self.els.setPlaceholderText("e.g. CR, FE, NI (empty: all)")
        self.btn_check = QPushButton("Check"); self.btn_check.setDefault(True); self.btn_check.clicked.connect(lambda: self.run())
        row.addWidget(self.deep); row.addWidget(self.els, 1); row.addWidget(self.btn_check)
        lay.addLayout(row)
        self.summary = QLabel("Choose a database and press Check."); self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        self.tree = QTreeWidget(); self.tree.setColumnCount(5)
        self.tree.setHeaderLabels(["Severity", "Topic", "Item", "What was found", "Fix"])
        self.tree.setRootIsDecorated(False); self.tree.setWordWrap(True); self.tree.setAlternatingRowColors(True)
        h = self.tree.header()
        for c, mode in enumerate((QHeaderView.ResizeToContents, QHeaderView.ResizeToContents, QHeaderView.Interactive,
                                  QHeaderView.Stretch, QHeaderView.ResizeToContents)):
            h.setSectionResizeMode(c, mode)
        self.tree.setColumnWidth(2, 150)
        lay.addWidget(self.tree, 1)
        note = QLabel("Severity: error = the database (or a phase) cannot be used as it is; warning = it can be used "
                      "but some results may be wrong; automatic = pcgui handles it at calculation time. 'Corrected "
                      "copy' items are fixed by Write corrected copy (the original file is never changed).")
        note.setWordWrap(True); note.setStyleSheet("color: gray"); lay.addWidget(note)
        row = QHBoxLayout()
        self.btn_write = QPushButton("Write corrected copy..."); self.btn_write.clicked.connect(lambda: self.write_copy())
        self.btn_write.setEnabled(False)
        close = QPushButton("Close"); close.clicked.connect(self.close)
        row.addStretch(1); row.addWidget(self.btn_write); row.addWidget(close)
        lay.addLayout(row)

    # ------------------------------------------------------------------------------------------------ running
    def _browse(self):
        fn, _ = QFileDialog.getOpenFileName(self, "TDB to check", os.path.dirname(self.path.text()),
                                            "Thermodynamic databases (*.tdb *.TDB);;All files (*)")
        if fn:
            self.path.setText(fn); self.run()

    def elements(self):
        return [e.strip().upper() for e in self.els.text().replace(";", ",").replace(" ", ",").split(",") if e.strip()]

    def run(self, wait: bool = False):
        p = self.path.text().strip()
        if not p or not os.path.exists(p):
            self.summary.setText("File not found."); return
        self.btn_check.setEnabled(False); self.btn_write.setEnabled(False); self.tree.clear()
        self.summary.setText("Checking ...")
        deep, els = self.deep.isChecked(), self.elements() or None

        guard = _gc_guard()
        guard.hold()

        def work():
            try:
                rep = check_tdb(p, els, deep=deep, log=self.relay.progress.emit)
                self.relay.done.emit(rep, "")
            except Exception as e:  # noqa: BLE001
                self.relay.done.emit(None, f"{type(e).__name__}: {e}")
            finally:
                guard.release.emit()
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        if wait:                                   # tests: run to the end
            self._thread.join()

    def _progress(self, text):
        self.summary.setText(text)

    def _finished(self, rep, err):
        self.btn_check.setEnabled(True)
        if rep is None:
            self.summary.setText(f"The check failed: {err}"); return
        self.report = rep
        order = {s: k for k, s in enumerate(("error", "warning", "automatic", "info"))}
        for i in sorted(rep.issues, key=lambda i: order.get(i.severity, 9)):
            it = QTreeWidgetItem([i.severity, i.category, i.item, i.message, FIX_TEXT.get(i.fix, i.fix)])
            it.setForeground(0, QBrush(QColor(COLORS.get(i.severity, "#000"))))
            it.setToolTip(3, i.message)
            self.tree.addTopLevelItem(it)
        verdict = ("can be used as it is" if rep.ok and not rep.count("warning") else
                   "can be used; read the warnings" if rep.ok else "cannot be used as it is")
        fixable = any(i.fix == "convert" for i in rep.issues)
        self.summary.setText(f"{rep.summary()}.  Verdict: {verdict}."
                             + ("  A corrected copy fixes the items marked 'corrected copy'." if fixable else ""))
        self.btn_write.setEnabled(True)

    # ------------------------------------------------------------------------------------------------ copy
    def default_copy_name(self) -> str:
        p = Path(self.path.text().strip())
        return str(p.with_name(p.stem + "_pcgui" + (p.suffix or ".tdb")))

    def write_copy(self, dst: str | None = None, ask_use: bool = True):
        src = self.path.text().strip()
        if dst is None:
            dst, _ = QFileDialog.getSaveFileName(self, "Write corrected copy", self.default_copy_name(),
                                                 "Thermodynamic databases (*.tdb *.TDB)")
            if not dst:
                return None
        try:
            changes = convert_tdb(src, dst)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "Corrected copy", f"Could not write the copy:\n{e}"); return None
        self.path.setText(dst)
        self.run(wait=not ask_use)                # check the copy
        text = "Changes:\n- " + "\n- ".join(changes) if changes else "No change was needed."
        if ask_use and self.can_use:
            r = QMessageBox.question(self, "Corrected copy", f"Written: {dst}\n\n{text}\n\nUse this copy as the "
                                     "database of the current project?")
            if r == QMessageBox.Yes:
                self.use_copy.emit(dst)
        elif ask_use:
            QMessageBox.information(self, "Corrected copy", f"Written: {dst}\n\n{text}")
        return changes
