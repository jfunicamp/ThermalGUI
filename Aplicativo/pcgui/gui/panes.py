"""Result panes: matplotlib plot (with navigation/export toolbar) and tables (copy / CSV export)."""
from __future__ import annotations

import csv

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (QFileDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QScrollArea, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..core.plotting import PlotParams, draw
from ..core.tables import TableParams, blocks


class PlotPane(QWidget):
    dark = False                              # Settings > Plots: plots follow a dark theme

    def __init__(self, parent=None):
        super().__init__(parent)
        self.fig = Figure(figsize=(7, 5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay = QVBoxLayout(self)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)

    def clear(self):
        self.fig.clear(); self.canvas.draw_idle()

    def _style(self):
        """matplotlib style of the next drawing: the current settings, plus the dark style when asked"""
        import contextlib
        from matplotlib import style
        ctx = style.context("dark_background") if self.dark else contextlib.nullcontext()
        return ctx

    def _lighten_dark_ink(self):
        """dark plots: colours that renderers fix as black or dark grey (boundaries, invariants, labels) would vanish
        on the dark background; they are drawn light instead"""
        from matplotlib.colors import to_rgba
        from matplotlib.lines import Line2D
        from matplotlib.text import Text

        def flip(c):
            try:
                r, g, b, a = to_rgba(c)
            except (TypeError, ValueError):
                return None
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            return (1 - r, 1 - g, 1 - b, a) if lum < 0.4 and abs(r - g) < 0.08 and abs(g - b) < 0.08 else None
        for o in self.fig.findobj(lambda o: isinstance(o, (Line2D, Text))):
            new = flip(o.get_color())
            if new is not None:
                o.set_color(new)
            box = o.get_bbox_patch() if isinstance(o, Text) else None
            if box is not None:                # light label boxes (region names) become dark
                r, g, b, a = box.get_facecolor()
                if 0.299 * r + 0.587 * g + 0.114 * b > 0.6:
                    box.set_facecolor((0.12, 0.12, 0.12, a))
            if isinstance(o, Line2D):
                for get, put in ((o.get_markerfacecolor, o.set_markerfacecolor),
                                 (o.get_markeredgecolor, o.set_markeredgecolor)):
                    new = flip(get())
                    if new is not None:
                        put(new)

    def _paper(self):
        import matplotlib
        self.fig.patch.set_facecolor(matplotlib.rcParams["figure.facecolor"])

    def show_message(self, text: str):
        import textwrap
        with self._style():
            self._paper()
            self.fig.clear()
            self.fig.text(0.5, 0.5, "\n".join(textwrap.wrap(text, 80)), ha="center", va="center", fontsize=10,
                          color="0.75" if self.dark else "0.25")
        self.canvas.draw_idle()

    def show_result(self, result, params: dict, stale: bool = False, renderer=None):
        with self._style():
            self._paper()
            if renderer is not None:
                renderer.draw(self.fig, result, params)
            else:
                draw(self.fig, result, PlotParams(**params))
            if stale:
                self.fig.text(0.5, 0.995, "OUT OF DATE: parameters or database changed since this calculation "
                              "(press Perform)", ha="center", va="top", color="red", fontsize=9)
            if self.dark:
                self._lighten_dark_ink()
            self.canvas.draw()                 # inside the style: tick labels are made at drawing time


class TablePane(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._blocks = []
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        b = QPushButton("Export CSV..."); b.clicked.connect(self._export)
        row.addStretch(1); row.addWidget(b); lay.addLayout(row)
        self.area = QScrollArea(); self.area.setWidgetResizable(True)
        self.inner = QWidget(); self.inner_lay = QVBoxLayout(self.inner); self.area.setWidget(self.inner)
        lay.addWidget(self.area, 1)

    def clear(self):
        self._blocks = []
        while self.inner_lay.count():
            w = self.inner_lay.takeAt(0).widget()
            if w:
                w.deleteLater()

    def show_result(self, result, params: dict, stale: bool = False, renderer=None):
        new_blocks = renderer.blocks(result, params) if renderer is not None else blocks(result, TableParams(**params))
        if stale:
            new_blocks.insert(0, ("OUT OF DATE", ["note"], [["parameters or database changed since this calculation"]]))
        self.clear()
        self._blocks = new_blocks
        for title, headers, rows in self._blocks:
            self.inner_lay.addWidget(QLabel(f"<b>{title}</b>"))
            t = QTableWidget(len(rows), len(headers)); t.setHorizontalHeaderLabels(headers)
            for i, r in enumerate(rows):
                for j, val in enumerate(r):
                    it = QTableWidgetItem(str(val)); it.setFlags(it.flags() & ~Qt.ItemIsEditable); t.setItem(i, j, it)
            t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
            t.setMinimumHeight(min(400, 30 + 26 * max(1, len(rows))))
            sc = QShortcut(QKeySequence.Copy, t, activated=lambda t=t: self._copy(t))
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            self.inner_lay.addWidget(t)
        self.inner_lay.addStretch(1)

    @staticmethod
    def _copy(t: QTableWidget):
        rng = t.selectedRanges()
        if not rng:
            return
        r = rng[0]
        lines = ["\t".join(t.item(i, j).text() if t.item(i, j) else "" for j in range(r.leftColumn(), r.rightColumn() + 1))
                 for i in range(r.topRow(), r.bottomRow() + 1)]
        QGuiApplication.clipboard().setText("\n".join(lines))

    def _export(self):
        if not self._blocks:
            return
        fn, _ = QFileDialog.getSaveFileName(self, "Export table", "", "CSV (*.csv)")
        if not fn:
            return
        with open(fn, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for title, headers, rows in self._blocks:
                w.writerow([title]); w.writerow(headers); w.writerows(rows); w.writerow([])
