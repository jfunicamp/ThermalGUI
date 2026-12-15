"""Window arrangements (a few fixed layouts of the four panels) and the mouse-wheel guard."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (QAbstractScrollArea, QAbstractSpinBox, QApplication, QComboBox, QFrame, QLabel,
                               QSplitter, QVBoxLayout, QWidget)


class WheelGuard(QObject):
    """Combo boxes and spin boxes never change their value with the mouse wheel (only by click or arrow keys):
    the wheel scrolls the panel that contains them instead. An OPEN combo popup still scrolls normally."""

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel and isinstance(obj, (QComboBox, QAbstractSpinBox)):
            w = obj.parentWidget()
            while w is not None and not isinstance(w, QAbstractScrollArea):
                w = w.parentWidget()
            if w is not None:
                QApplication.sendEvent(w.viewport(), ev)     # scroll the surrounding panel
            return True                                       # never let the widget change its value
        return False


class Panel(QFrame):
    """A titled block of the main window (Project, Configuration, Results, Event log)."""

    def __init__(self, title: str, content: QWidget, header_extra: QWidget | None = None):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        lay = QVBoxLayout(self); lay.setContentsMargins(2, 2, 2, 2); lay.setSpacing(2)
        if header_extra is None:
            lab = QLabel(f"<b>{title}</b>"); lab.setContentsMargins(4, 2, 4, 2)
            lay.addWidget(lab)
        else:
            lay.addWidget(header_extra)
        lay.addWidget(content, 1)


# Each layout: nested splitters as (orientation, [children], [relative sizes]); leaves are panel keys.
# P = project tree, C = configuration, R = results (plot/table), L = event log
H, V = Qt.Horizontal, Qt.Vertical
LAYOUTS = {
    "classic": ("Classic: project left, configuration above results, log at the bottom",
                (V, [(H, ["P", (V, ["C", "R"], [40, 60])], [22, 78]), "L"], [82, 18])),
    "results_right": ("Results right: project and configuration stacked left, large results right",
                      (V, [(H, [(V, ["P", "C"], [35, 65]), "R"], [38, 62]), "L"], [82, 18])),
    "three_columns": ("Three columns: project | configuration | results, log at the bottom",
                      (V, [(H, ["P", "C", "R"], [18, 32, 50]), "L"], [82, 18])),
    "results_top": ("Results on top: wide results, project | configuration | log below",
                    (V, ["R", (H, ["P", "C", "L"], [22, 48, 30])], [58, 42])),
}
DEFAULT_LAYOUT = "classic"


def build(spec, panels: dict, total=(1400, 900)) -> QSplitter:
    """Build the splitter tree of a layout spec around the existing panels (they are re-parented)."""
    orient, children, sizes = spec
    sp = QSplitter(orient)
    sp.setChildrenCollapsible(False)
    for ch in children:
        sp.addWidget(panels[ch] if isinstance(ch, str) else build(ch, panels, total))
    span = total[0] if orient == H else total[1]
    tot = sum(sizes)
    sp.setSizes([int(span * s / tot) for s in sizes])
    for i, s in enumerate(sizes):
        sp.setStretchFactor(i, s)
    return sp
