"""Main window: project tree (activities) | configuration panel | result tabs (plot, table) | event log."""
from __future__ import annotations

import os
import time
import traceback

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (QDockWidget, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMainWindow, QMenu,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSplitter,
                               QTabWidget, QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import __version__
from ..activities import get_activity, load_all
from ..core.project import Project
from .editors import EDITORS, GenericEditor
from .job_manager import JobManager
from .layouts import DEFAULT_LAYOUT, LAYOUTS, Panel, WheelGuard, build as build_layout
from .panes import PlotPane, TablePane
from . import settings as st


class MainWindow(QMainWindow):
    def __init__(self, tdb_path: str | None = None):
        super().__init__()
        self.registry = load_all()
        self.jm = JobManager(self)
        self.jm.progress.connect(self._on_progress); self.jm.log.connect(lambda j, s: self.log(s))
        self.jm.finished.connect(self._on_finished); self.jm.failed.connect(self._on_failed)
        self.jm.cancelled.connect(self._on_cancelled)
        self.jm.worker_ready.connect(lambda: self.log("calculation process ready"))
        self.items: dict[str, QTreeWidgetItem] = {}
        self.editor = None
        self.current: str | None = None
        self.running_node: str | None = None
        self.running_key: str | None = None    # lineage key captured when the job was submitted
        self.running_project = None            # project the running job belongs to
        self.after_run: str | None = None      # renderer to show when the running node finishes
        self.tree_queue: list[str] = []        # Perform tree: calculators still to run, in tree order
        self.tree_total = 0
        self.t_start = 0.0
        self.dirty = False
        self.last_input_error = ""
        self.shown: dict = {}                  # pane role -> (renderer node id, stale flag when drawn)
        self.prefs = st.load()
        self._build_ui()
        self.apply_prefs(self.prefs)
        if self.prefs.remember_geometry and self.settings.value("geometry") is not None:
            self.restoreGeometry(self.settings.value("geometry"))
        from PySide6.QtWidgets import QApplication
        QApplication.instance().styleHints().colorSchemeChanged.connect(lambda *_: self._theme_changed())
        self.new_project(tdb_path)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        self.setWindowTitle(f"pcgui {__version__} - pycalphad graphical mode")
        self.resize(1400, 900)
        self.tree = QTreeWidget(); self.tree.setHeaderHidden(True)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.currentItemChanged.connect(self._select)

        cfg = QWidget(); cl = QVBoxLayout(cfg); cl.setContentsMargins(0, 0, 0, 0)
        hdr = QWidget(); hl = QHBoxLayout(hdr); hl.setContentsMargins(4, 2, 4, 2)
        self.cfg_title = QLabel(""); self.cfg_title.setStyleSheet("font-weight: bold; font-size: 14px")
        self.btn_perform = QPushButton("Perform"); self.btn_perform.clicked.connect(self.perform_current)
        # Thermo-Calc style: "Create New Activity" on the selected node (System Definer -> calculators, calculators ->
        # renderers); the menu is filled when it opens
        self.btn_create = QToolButton(); self.btn_create.setText("Create new activity")
        self.btn_create.setPopupMode(QToolButton.InstantPopup)
        self.create_menu = QMenu(self.btn_create); self.btn_create.setMenu(self.create_menu)
        self.create_menu.aboutToShow.connect(self._fill_create_menu)
        hl.addWidget(self.cfg_title, 1); hl.addWidget(self.btn_create); hl.addWidget(self.btn_perform)
        self.cfg_area = QScrollArea(); self.cfg_area.setWidgetResizable(True); cl.addWidget(self.cfg_area, 1)
        self.tabs = QTabWidget(); self.plot = PlotPane(); self.table = TablePane()
        self.tabs.addTab(self.plot, "Plot"); self.tabs.addTab(self.table, "Table")
        self.logbox = QPlainTextEdit(); self.logbox.setReadOnly(True); self.logbox.setMaximumBlockCount(5000)
        self.panels = {"P": Panel("Project", self.tree), "C": Panel("Configuration", cfg, header_extra=hdr),
                       "R": Panel("Results", self.tabs), "L": Panel("Event log", self.logbox)}
        self.settings = st.store()
        self.layout_name = None
        start = str(self.settings.value("layout", DEFAULT_LAYOUT))
        self.apply_layout(start if start in LAYOUTS else DEFAULT_LAYOUT)
        self._wheel_guard = WheelGuard(self)
        from PySide6.QtWidgets import QApplication
        QApplication.instance().installEventFilter(self._wheel_guard)

        self.pbar = QProgressBar(); self.pbar.setMaximumWidth(260); self.pbar.setRange(0, 1000); self.pbar.hide()
        self.btn_cancel = QPushButton("Cancel"); self.btn_cancel.clicked.connect(self.cancel); self.btn_cancel.hide()
        self.status_lbl = QLabel("")
        sb = self.statusBar(); sb.addWidget(self.status_lbl, 1); sb.addPermanentWidget(self.pbar); sb.addPermanentWidget(self.btn_cancel)

        m = self.menuBar().addMenu("&File")
        for text, key, slot in (("&New equilibrium project", QKeySequence.New, lambda: self.new_project()),
                                ("New p&hase diagram project", "Ctrl+Shift+N",
                                 lambda: self.new_project(template="phase_diagram")),
                                ("New &Scheil project", "Ctrl+Alt+N", lambda: self.new_project(template="scheil")),
                                ("New &material-to-material project", "",
                                 lambda: self.new_project(template="material_to_material")),
                                ("New &Ms (martensite start) project", "", lambda: self.new_project(template="ms")),
                                ("&Open project...", QKeySequence.Open, self.open_project),
                                ("Open &recent", None, None),
                                ("&Save project", QKeySequence.Save, self.save_project),
                                ("Save project &as...", QKeySequence.SaveAs, lambda: self.save_project(ask=True))):
            if slot is None:                   # File > Open recent: filled when it opens
                self.recent_menu = m.addMenu(text); self.recent_menu.aboutToShow.connect(self._fill_recent)
                continue
            a = QAction(text, self); a.setShortcut(key); a.triggered.connect(slot); m.addAction(a)
        m.addSeparator(); a = QAction("E&xit", self); a.triggered.connect(self.close); m.addAction(a)
        calc = self.menuBar().addMenu("&Calculation")
        a = QAction("&Perform selected node", self); a.setShortcut("F5"); a.triggered.connect(self.perform_current); calc.addAction(a)
        a = QAction("&Cancel calculation", self); a.setShortcut("Esc"); a.triggered.connect(self.cancel); calc.addAction(a)
        vm = self.menuBar().addMenu("&View")
        lm = vm.addMenu("Window &layout")
        self.layout_actions = {}
        grp = QActionGroup(self); grp.setExclusive(True)
        for k, (name, key) in enumerate(LAYOUTS.items(), start=1):
            a = QAction(key[0], self); a.setCheckable(True); a.setShortcut(f"Ctrl+{k}")
            a.setChecked(name == self.layout_name)
            a.triggered.connect(lambda _=False, n=name: self.apply_layout(n))
            grp.addAction(a); lm.addAction(a); self.layout_actions[name] = a
        tm = self.menuBar().addMenu("&Tools")
        a = QAction("&Check / convert TDB...", self); a.triggered.connect(lambda: self.open_tdb_check()); tm.addAction(a)
        tm.addSeparator()
        a = QAction("&Settings...", self); a.setShortcut("Ctrl+,"); a.triggered.connect(lambda: self.open_settings())
        tm.addAction(a)
        hm = self.menuBar().addMenu("&Help")
        a = QAction("TDB &quality panel", self); a.triggered.connect(self.show_quality_panel); hm.addAction(a)
        hm.addSeparator()
        a = QAction("&About", self); a.triggered.connect(self._about); hm.addAction(a)

    # ------------------------------------------------------------------ settings
    def open_settings(self):
        """Tools > Settings: appearance, start-up and files, calculation defaults, plots."""
        dlg = st.SettingsDialog(self, self.prefs)
        dlg.applied.connect(self.apply_prefs)
        dlg.setAttribute(Qt.WA_DeleteOnClose); dlg.show()
        self.settings_dialog = dlg
        return dlg

    def apply_prefs(self, prefs):
        self.prefs = prefs
        st.apply_appearance(prefs)
        st.apply_plots(prefs)
        self.logbox.setFont(st.log_font(prefs))
        self.logbox.setMaximumBlockCount(max(prefs.log_max_lines, 100))
        self._theme_changed(force=True)

    def _theme_changed(self, force: bool = False):
        """redraw the plot when its colours depend on the theme (or the plot settings changed)"""
        dark = self.prefs.plot_theme and st.dark_now(self.prefs)
        if dark == self.plot.dark and not force:
            return
        self.plot.dark = dark
        shown = self.shown.get("plot") if hasattr(self, "project") else None
        if shown and shown[0] in self.project.nodes:
            self._render(shown[0], focus=False)

    def _fill_recent(self):
        self.recent_menu.clear()
        items = [r for r in self.prefs.recent if r][:self.prefs.recent_count]
        if not items:
            a = self.recent_menu.addAction("(no recent project)"); a.setEnabled(False); return
        for k, path in enumerate(items, start=1):
            a = self.recent_menu.addAction(f"&{k}  {path}" if k < 10 else path)
            a.setEnabled(os.path.isdir(path))
            a.triggered.connect(lambda _=False, d=path: self._open_recent(d))
        self.recent_menu.addSeparator()
        a = self.recent_menu.addAction("Clear the list"); a.triggered.connect(self._clear_recent)

    def _open_recent(self, d: str):
        if self._confirm_discard():
            self.load_project(d)

    def _clear_recent(self):
        self.prefs.recent = []; st.save(self.prefs, self.settings)

    def _remember(self, path: str):
        if self.prefs.recent_count > 0:
            st.add_recent(self.prefs, path, self.settings)

    def apply_layout(self, name: str):
        """Rearrange the four panels (project, configuration, results, event log) into one of the fixed layouts."""
        if name not in LAYOUTS or name == self.layout_name:
            return
        for p in self.panels.values():         # detach first, so replacing the central widget never deletes them
            p.setParent(None)
        old = self.centralWidget()
        self.setCentralWidget(build_layout(LAYOUTS[name][1], self.panels,
                                           (max(self.width(), 1200), max(self.height(), 800))))
        if old is not None:
            old.deleteLater()
        self.layout_name = name
        self.settings.setValue("layout", name)
        if getattr(self, "layout_actions", None) and name in self.layout_actions:
            self.layout_actions[name].setChecked(True)

    def log(self, text: str):
        self.logbox.appendPlainText(f"[{time.strftime('%H:%M:%S')}] {text}")

    # ------------------------------------------------------------------ project / tree
    TEMPLATES = {"equilibrium": ("equilibrium", "plot"), "phase_diagram": ("phase_diagram", "map_plot"),
                 "scheil": ("scheil", "scheil_plot"), "material_to_material": ("mat2mat", "mat2mat_plot"),
                 "ms": ("ms", "ms_plot")}
    PLOT_FOR = {calc: plot for calc, plot in TEMPLATES.values()}

    def new_project(self, tdb_path: str | None = None, template: str = "equilibrium"):
        if not self._confirm_discard():
            return
        if tdb_path is None and getattr(self, "project", None) is not None:
            tdb_path = self.project_tdb()          # keep the database of the current project
        self._reset_view()
        self.project = Project()
        sysp = st.new_params(get_activity("system"), self.prefs)
        if tdb_path:
            sysp["tdb_path"] = tdb_path
        s = self.project.add("system", "System Definer 1", None, sysp)
        calc, plot = self.TEMPLATES[template]
        e = self.project.add(calc, f"{get_activity(calc).title} 1", s.id, st.new_params(get_activity(calc), self.prefs))
        self.project.add(plot, "Plot Renderer 1", e.id, st.new_params(get_activity(plot), self.prefs))
        self.project.add("table", "Table Renderer 1", e.id, st.new_params(get_activity("table"), self.prefs))
        self.dirty = False
        self._rebuild_tree(select=s.id)
        self.log(f"new project ({template.replace('_', ' ')})")

    def project_tdb(self) -> str | None:
        for n in self.project.nodes.values():
            if n.type_id == "system" and n.params.get("tdb_path"):
                return n.params["tdb_path"]
        return None

    def _system_node(self):
        return next((n for n in self.project.nodes.values() if n.type_id == "system"), None)

    def show_quality_panel(self):
        """Help > TDB quality panel: the validation panel of the project's merged database (HTML, in the browser)."""
        from .tdb_tools import open_quality_panel
        self._commit_editor()
        return open_quality_panel(self, self.project_tdb(), self.log)

    def open_tdb_check(self, path: str | None = None):
        """Tools > Check / convert TDB (also the System Definer 'Check...' button)."""
        from .tdb_tools import TdbCheckDialog
        self._commit_editor()
        n = self._system_node()
        els = list(n.params.get("elements", [])) if n is not None else []
        dlg = TdbCheckDialog(self, path if path is not None else (self.project_tdb() or ""), els,
                             can_use=n is not None)
        dlg.use_copy.connect(self.use_tdb)
        dlg.setAttribute(Qt.WA_DeleteOnClose); dlg.show()
        if dlg.path.text():
            dlg.run()
        self.tdb_dialog = dlg
        return dlg

    def use_tdb(self, path: str):
        """make `path` the database of the project's system node (keeps the chosen elements and phases)"""
        self._commit_editor()
        n = self._system_node()
        if n is None:
            return
        n.params = dict(n.params) | {"tdb_path": path}
        self.dirty = True
        self.log(f"database of the project: {path}")
        if self.current == n.id and n.id in self.items:
            self.current = None
            self._select(self.items[n.id])
        self._refresh_marks()

    def _reset_view(self):
        """Forget the editor/selection and clear the result panes (used when the project object is replaced)."""
        self.editor = None; self.current = None; self.after_run = None
        self.tree_queue = []; self.tree_total = 0
        self.cfg_area.setWidget(QWidget()); self.cfg_title.setText("")
        self.plot.clear(); self.table.clear(); self.shown = {}

    @staticmethod
    def _renderer(type_id: str):
        return get_activity(type_id).renderer

    def _rebuild_tree(self, select: str | None = None):
        self.tree.blockSignals(True); self.tree.clear(); self.items.clear()
        root = QTreeWidgetItem([self.project.name]); self.tree.addTopLevelItem(root)

        def add(parent_item, node_id):
            n = self.project.nodes[node_id]
            it = QTreeWidgetItem([n.title]); it.setData(0, Qt.UserRole, n.id); parent_item.addChild(it)
            self.items[n.id] = it
            for c in self.project.children(n.id):
                add(it, c.id)
        for n in self.project.children(None):
            add(root, n.id)
        self.tree.expandAll(); self.tree.blockSignals(False)
        self._refresh_marks()
        if select and select in self.items:
            self.tree.setCurrentItem(self.items[select])

    def _refresh_marks(self):
        for nid, it in self.items.items():
            n = self.project.nodes[nid]
            mark = ""
            if get_activity(n.type_id).computes:
                mark = "  ✓" if self.project.is_fresh(nid) else ("  *" if nid in self.project.results else "")
            if nid == self.running_node and self.running_project is self.project:
                mark = "  ⏳"
            it.setText(0, n.title + mark)

    def _successor_types(self, nid):
        ptype = self.project.nodes[nid].type_id if nid else None
        return [(tid, cls) for tid, cls in self.registry.items()
                if (ptype is None and not cls.accepts) or (ptype is not None and ptype in cls.accepts)]

    def _fill_create_menu(self):
        self.create_menu.clear()
        types = self._successor_types(self.current)
        if not types:
            a = self.create_menu.addAction("(no activity can follow this node)"); a.setEnabled(False)
        for tid, cls in types:
            a = self.create_menu.addAction(cls.title)
            a.triggered.connect(lambda _=False, t=tid, p=self.current: self._add_node(t, p))

    def _tree_menu(self, pos):
        it = self.tree.itemAt(pos)
        nid = it.data(0, Qt.UserRole) if it else None
        menu = QMenu(self)
        sub = menu.addMenu("Create new activity")
        for tid, cls in self._successor_types(nid):
            a = sub.addAction(cls.title); a.triggered.connect(lambda _=False, t=tid, p=nid: self._add_node(t, p))
        if nid:
            menu.addSeparator()
            menu.addAction("Perform", self.perform_current)
            menu.addAction("Rename...", lambda: self._rename(nid))
            menu.addAction("Delete", lambda: self._delete(nid))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def _add_node(self, type_id, parent_id, renderers: bool = True):
        """New node; a new calculator also gets its Plot Renderer and Table Renderer (as in Thermo-Calc)."""
        if not self._commit_editor():      # keep the open editor (and its invalid input) instead of losing it
            self._warn("Invalid input", "Fix the invalid input before creating a new activity:\n" + self.last_input_error)
            return
        cls = get_activity(type_id)

        def add(tid, parent):
            c = get_activity(tid)
            k = 1 + sum(1 for n in self.project.nodes.values() if get_activity(n.type_id).title == c.title)
            return self.project.add(tid, f"{c.title} {k}", parent, st.new_params(c, self.prefs))
        n = add(type_id, parent_id)
        if renderers and cls.computes:
            plot = self.PLOT_FOR.get(type_id)
            if plot:
                add(plot, n.id)
            if type_id in get_activity("table").accepts:
                add("table", n.id)
        self.dirty = True; self._rebuild_tree(select=n.id)
        self.log(f"created '{n.title}'")

    def _rename(self, nid):
        n = self.project.nodes[nid]
        t, ok = QInputDialog.getText(self, "Rename", "Title:", text=n.title)
        if ok and t.strip():
            n.title = t.strip(); self.dirty = True; self._refresh_marks()

    def _delete(self, nid):
        if self.running_node and self.running_project is self.project and (
                nid == self.running_node or nid in [a.id for a in self.project.ancestors(self.running_node)]):
            QMessageBox.information(self, "Delete", "This node (or a successor) is being calculated."); return
        if QMessageBox.question(self, "Delete", f"Delete '{self.project.nodes[nid].title}' and its successors?") == QMessageBox.Yes:
            self._commit_editor(); self.current = None; self.editor = None
            self.project.remove(nid); self.dirty = True; self._rebuild_tree()

    # ------------------------------------------------------------------ editors
    def _commit_editor(self) -> bool:
        """Store the editor values in the node. False (old params kept) if the input is invalid."""
        if self.editor is None or self.current not in self.project.nodes:
            return True
        try:
            new = self.editor.values()
        except Exception as e:
            self.last_input_error = str(e)
            self.status_lbl.setText(f"invalid input: {e}"); self.log(f"invalid input: {e}")
            return False
        n = self.project.nodes[self.current]
        if new != n.params:
            n.params = new; self.dirty = True
            self._update_shown()
        self._refresh_marks()
        return True

    def _update_shown(self):
        """Redraw displayed results whose freshness changed (stale banner) or whose renderer settings changed."""
        for role, (nid, stale, rid) in list(self.shown.items()):
            if nid not in self.project.nodes:
                self.shown.pop(role, None); continue
            n = self.project.nodes[nid]
            res = self.project.results.get(n.parent_id)
            if (not self.project.is_fresh(n.parent_id)) != stale or id(res) != rid or nid == self.current:
                self._render(nid, focus=False)

    def _select(self, item, _prev=None):
        self._commit_editor()
        nid = item.data(0, Qt.UserRole) if item else None
        self.current = nid
        if not nid:
            self.cfg_title.setText(self.project.name); self.cfg_area.setWidget(QWidget()); self.editor = None
            self.btn_create.setEnabled(True); self.btn_perform.setText("Perform tree")
            return
        n = self.project.nodes[nid]
        cls = get_activity(n.type_id)
        self.cfg_title.setText(f"{n.title}   ({cls.title})")
        ctx_get = lambda nid=nid: self.project.context(nid)
        res_get = lambda nid=nid: self._parent_result(nid)
        if n.type_id in EDITORS:
            ed = EDITORS[n.type_id](n.params, ctx_get, res_get)
        else:
            ed = GenericEditor(n.params, ctx_get, res_get, model=cls.Params)
        ed.changed.connect(self._commit_editor)
        self.editor = ed; self.cfg_area.setWidget(ed)
        self.btn_perform.setText("Perform" if cls.computes or cls.renderer else "Perform tree")
        self.btn_create.setEnabled(bool(self._successor_types(nid)))
        if cls.renderer and self._parent_result(nid) is not None:
            self._render(nid)

    def _parent_result(self, nid):
        n = self.project.nodes[nid]
        return self.project.results.get(n.parent_id) if n.parent_id else None

    # ------------------------------------------------------------------ running
    def perform_current(self):
        if not self._commit_editor():
            self._warn("Invalid input", self.last_input_error); return
        if not self.current:                      # the project itself: every calculation of the project
            self.perform_tree(None); return
        n = self.project.nodes[self.current]
        cls = get_activity(n.type_id)
        if cls.computes:
            self._run(n.id)
        elif cls.renderer:
            parent = n.parent_id
            if parent and self.project.is_fresh(parent):
                self._render(n.id)
            elif parent and self._run(parent):
                self.after_run = (parent, n.id)
        else:   # e.g. System Definer: Perform tree
            self.perform_tree(n.id)

    def perform_tree(self, nid):
        """Perform tree: every calculator below `nid` (None = the whole project), one after the other in tree order.
        Calculators whose result is up to date (✓) are not run again."""
        if self.jm.busy():
            self._warn("Busy", "A calculation is already running."); return
        calcs = []

        def walk(parent):
            for c in self.project.children(parent):
                if get_activity(c.type_id).computes:
                    calcs.append(c.id)
                walk(c.id)
        walk(nid)
        todo = [c for c in calcs if not self.project.is_fresh(c)]
        if not calcs:
            self.log("perform tree: no calculation below this node"); return
        skipped = len(calcs) - len(todo)
        self.log(f"perform tree: {len(todo)} calculation(s) to run"
                 + (f", {skipped} up to date (not run again)" if skipped else ""))
        if not todo:
            self.status_lbl.setText("all calculations are up to date"); return
        self.tree_queue, self.tree_total = todo, len(todo)
        self._run_next_in_tree()

    def _run_next_in_tree(self):
        while self.tree_queue:
            nid = self.tree_queue.pop(0)
            if nid not in self.project.nodes:
                continue
            k = self.tree_total - len(self.tree_queue)
            if self._run(nid):
                self.status_lbl.setText(f"perform tree: {k} of {self.tree_total} - {self.project.nodes[nid].title}")
                return
            self.log(f"perform tree: '{self.project.nodes[nid].title}' could not start; going on with the next")
        if self.tree_total:
            self.log("perform tree: done")
        self.tree_total = 0

    def _run(self, nid) -> bool:
        if self.jm.busy():
            self._warn("Busy", "A calculation is already running."); return False
        n = self.project.nodes[nid]
        try:
            ctx = self.project.context(nid)
            sysp = ctx.get("system", {})
            if "system" in get_activity(n.type_id).accepts and not sysp.get("tdb_path"):
                raise ValueError("choose a database in the System Definer")
            key = self.project.lineage_key(nid)
            self.jm.submit(n.type_id, n.params, ctx)
        except Exception as e:
            self._warn("Cannot run", str(e)); return False
        self.running_node = nid; self.running_key = key; self.running_project = self.project
        self.t_start = time.time()
        self.log(f"performing '{n.title}' ...")
        self.pbar.setRange(0, 1000); self.pbar.setValue(0); self.pbar.show(); self.btn_cancel.show(); self.btn_perform.setEnabled(False)
        self.status_lbl.setText(f"running {n.title}"); self._refresh_marks()
        return True

    def cancel(self):
        if self.jm.busy():
            self.log("cancelling ..."); self.jm.cancel()

    def _end_run(self):
        self.running_node = None; self.running_key = None; self.running_project = None; self.pbar.hide(); self.btn_cancel.hide(); self.btn_perform.setEnabled(True)
        self.status_lbl.setText(""); self._refresh_marks()

    def _on_progress(self, job, frac, text):
        if frac < 0:
            self.pbar.setRange(0, 0)                 # busy indicator (no known fraction, e.g. phase-diagram mapping)
        else:
            self.pbar.setRange(0, 1000); self.pbar.setValue(int(1000 * frac))
        self.status_lbl.setText(text)

    def _on_finished(self, job, result):
        nid, key, proj = self.running_node, self.running_key, self.running_project
        dt = time.time() - self.t_start
        self._end_run()
        if nid is None or proj is not self.project or nid not in self.project.nodes:
            self.log("a result arrived for a node that no longer exists; discarded"); self.after_run = None
            if proj is self.project:
                self._run_next_in_tree()
            return
        # key captured at submission: if the inputs were edited meanwhile, the node shows as out of date
        self.project.set_result(nid, result, key); self.dirty = True
        self._update_shown()                     # panes showing the old result of this node are redrawn
        for w in result.warnings[:20]:
            self.log(f"warning: {w}")
        self.log(f"'{self.project.nodes[nid].title}' finished in {dt:.1f} s")
        self._refresh_marks()
        pending, self.after_run = self.after_run, None
        target = pending[1] if pending and pending[0] == nid else None
        if target is None or target not in self.project.nodes:
            kids = [c for c in self.project.children(nid) if self._renderer(c.type_id)]
            target = kids[0].id if kids else None
        if target:
            self._render(target)
        self._run_next_in_tree()

    def _on_failed(self, job, tb):
        self._end_run(); self.after_run = None
        self.log("calculation failed:\n" + tb)
        box = QMessageBox(QMessageBox.Warning, "Calculation failed",
                          tb.strip().splitlines()[-1] if tb.strip() else "error", QMessageBox.Ok, self)
        box.setModal(False); box.show()        # non-modal: never blocks the event loop (or a headless test)
        self._last_error = tb
        if self.tree_queue:
            self.log("perform tree: going on with the next calculation")
        self._run_next_in_tree()

    def _on_cancelled(self, job):
        self._end_run(); self.after_run = None; self.log("calculation cancelled")
        if self.tree_queue:
            self.log(f"perform tree stopped: {len(self.tree_queue)} calculation(s) not run")
        self.tree_queue = []; self.tree_total = 0

    def _render(self, nid, focus: bool = True):
        if nid not in self.project.nodes:
            return
        n = self.project.nodes[nid]
        res = self._parent_result(nid)
        if res is None:
            return
        cls = get_activity(n.type_id)
        if cls.result_kinds and res.kind not in cls.result_kinds:
            self.log(f"'{n.title}' cannot draw a '{res.kind}' result"); return
        pane = {"plot": self.plot, "table": self.table}.get(cls.renderer)
        if pane is None:
            return
        stale = not self.project.is_fresh(n.parent_id)
        try:
            pane.show_result(res, n.params, stale=stale, renderer=cls)
            self.shown[cls.renderer] = (nid, stale, id(res))
            if focus:
                self.tabs.setCurrentWidget(pane)
        except ValueError as e:      # an explanation for the user (option not valid for this result): no traceback
            self.log(f"cannot draw: {e}")
            if hasattr(pane, "show_message"):
                pane.show_message(str(e))
            if focus:
                self.tabs.setCurrentWidget(pane)
        except Exception:
            self.log("render failed:\n" + traceback.format_exc())

    # ------------------------------------------------------------------ files
    def _confirm_discard(self) -> bool:
        """Before closing the project (exit, new, open): 'Save the changes?' Yes = save (the save dialog when the
        project has no file yet), No = leave without saving, Cancel = stay. True = go on."""
        if not getattr(self, "dirty", False):
            return True
        name = self.project.name if getattr(self, "project", None) is not None else "the project"
        r = QMessageBox.question(self, "Unsaved changes", f"Do you want to save the changes to '{name}'?",
                                 QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.Yes)
        if r == QMessageBox.Yes:
            return self.save_project()       # False when the save dialog is cancelled or saving fails: stay
        return r == QMessageBox.No

    def save_project(self, ask=False) -> bool:
        """-> True when the project was saved"""
        if not self._commit_editor():
            self._warn("Invalid input", "Fix the invalid input before saving:\n" + self.last_input_error); return False
        path = self.project.path
        if ask or not path:
            start = path or (os.path.join(self.prefs.project_dir, self.project.name)
                             if self.prefs.project_dir and os.path.isdir(self.prefs.project_dir) else "")
            fn, _ = QFileDialog.getSaveFileName(self, "Save project", start, "pcgui project (*.pcproj)")
            if not fn:
                return False
            path = fn
        try:
            self.project.name = os.path.splitext(os.path.basename(path))[0]
            self.project.save(path); self.dirty = False
            self.log(f"project saved: {self.project.path}"); self._rebuild_tree(select=self.current)
            self._remember(str(self.project.path))
            return True
        except Exception as e:
            QMessageBox.warning(self, "Save", f"Could not save:\n{e}")
            return False

    def open_project(self):
        if not self._confirm_discard():
            return
        start = self.prefs.project_dir if os.path.isdir(self.prefs.project_dir or "") else ""
        d = QFileDialog.getExistingDirectory(self, "Open project (.pcproj folder)", start)
        if not d:
            return
        self.load_project(d)

    def load_project(self, d: str) -> bool:
        try:
            proj = Project.load(d)
        except Exception as e:
            self._warn("Open", f"Could not open:\n{e}"); return False
        self._reset_view()
        self.project = proj; self.dirty = False
        first = next(iter(self.project.nodes), None)
        self._rebuild_tree(select=first); self.log(f"project opened: {d}")
        self._remember(d)
        for w in proj.load_warnings:
            self.log(f"warning: {w}")
        return True

    def _warn(self, title: str, text: str):
        box = QMessageBox(QMessageBox.Warning, title, text, QMessageBox.Ok, self)
        box.setModal(False); box.show()        # non-modal: never blocks the event loop (or a headless test)

    def _about(self):
        QMessageBox.about(self, "About pcgui", f"pcgui {__version__}\nGraphical front end for pycalphad (equilibrium and "
                          "one-axis calculations) with robust sampling and certified equilibria.")

    def closeEvent(self, ev):
        self._commit_editor()
        if not self._confirm_discard():
            ev.ignore(); return
        if self.prefs.remember_geometry:
            self.settings.setValue("geometry", self.saveGeometry())
        self.jm.shutdown(); ev.accept()
