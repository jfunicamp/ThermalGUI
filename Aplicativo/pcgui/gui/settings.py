"""User settings (Tools > Settings, Ctrl+,): appearance, start-up and files, calculation defaults, plots.

Stored with QSettings (on Windows: HKCU\\Software\\pcgui\\pcgui). The environment variable PCGUI_SETTINGS_FILE
points them to an .ini file instead (tests, portable use)."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields

import matplotlib
from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtGui import QFont, QFontDatabase
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
                               QFontComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox,
                               QTabWidget, QVBoxLayout, QWidget)

THEMES = {"light": "Light", "dark": "Dark", "system": "Same as the system"}
ENGINES = {"opencalphad": "OpenCalphad", "pycalphad": "pycalphad"}
T_UNITS = {"°C": "°C", "K": "K"}
SAVE_FORMATS = {"png": "PNG", "svg": "SVG", "pdf": "PDF", "jpg": "JPEG", "tif": "TIFF"}


@dataclass
class Prefs:
    # appearance
    theme: str = "light"
    font_family: str = ""                 # "" = the system font
    font_size: int = 0                    # 0 = the system size
    log_monospace: bool = True
    log_max_lines: int = 5000
    # start-up and files
    default_tdb: str = ""
    project_dir: str = ""
    reopen_last: bool = False
    recent_count: int = 8
    remember_geometry: bool = True
    # calculation defaults (new activities)
    engine: str = "opencalphad"
    plot_T_unit: str = "°C"
    # plots
    plot_theme: bool = False              # False: plots always on white (as printed); True: plots follow the theme
    plot_font_size: float = 10.0
    plot_line_width: float = 1.5
    save_dpi: int = 300
    save_format: str = "png"
    recent: list = field(default_factory=list)

    @classmethod
    def defaults(cls) -> "Prefs":
        return cls()


def store() -> QSettings:
    f = os.environ.get("PCGUI_SETTINGS_FILE")
    return QSettings(f, QSettings.IniFormat) if f else QSettings("pcgui", "pcgui")


def load(qs: QSettings | None = None) -> Prefs:
    qs = qs or store()
    p = Prefs()
    for f in fields(Prefs):
        v = qs.value(f"prefs/{f.name}")
        if v is None:
            continue
        d = getattr(p, f.name)
        try:
            if isinstance(d, bool):
                v = v if isinstance(v, bool) else str(v).lower() in ("true", "1", "yes")
            elif isinstance(d, int):
                v = int(v)
            elif isinstance(d, float):
                v = float(v)
            elif isinstance(d, list):
                v = [str(x) for x in (v if isinstance(v, list) else [v]) if str(x)]
            else:
                v = str(v)
        except (TypeError, ValueError):
            continue
        setattr(p, f.name, v)
    if p.theme not in THEMES:
        p.theme = "light"
    if p.engine not in ENGINES:
        p.engine = "opencalphad"
    return p


def save(p: Prefs, qs: QSettings | None = None):
    qs = qs or store()
    for k, v in asdict(p).items():
        qs.setValue(f"prefs/{k}", v)
    qs.sync()


def add_recent(p: Prefs, path: str, qs: QSettings | None = None):
    path = os.path.normpath(path)
    p.recent = [path] + [r for r in p.recent if os.path.normpath(r) != path]
    p.recent = p.recent[:max(p.recent_count, 0)]
    (qs or store()).setValue("prefs/recent", p.recent)


# ------------------------------------------------------------------------------------------------- applying
_SYSTEM_FONT: QFont | None = None


def apply_appearance(p: Prefs, app: QApplication | None = None):
    """Theme and interface font of the whole application."""
    global _SYSTEM_FONT
    app = app or QApplication.instance()
    if app is None:
        return
    scheme = {"light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark}.get(p.theme, Qt.ColorScheme.Unknown)
    app.styleHints().setColorScheme(scheme)          # Unknown = follow the system
    if _SYSTEM_FONT is None:
        _SYSTEM_FONT = QFont(app.font())
    f = QFont(_SYSTEM_FONT)
    if p.font_family:
        f.setFamily(p.font_family)
    if p.font_size > 0:
        f.setPointSize(p.font_size)
    app.setFont(f)


def apply_plots(p: Prefs):
    """matplotlib settings used by the plot pane (this process only: the calculation worker draws nothing)."""
    matplotlib.rcParams.update({"font.size": p.plot_font_size, "lines.linewidth": p.plot_line_width,
                                "savefig.dpi": p.save_dpi, "savefig.format": p.save_format})


def dark_now(p: Prefs, app: QApplication | None = None) -> bool:
    """is the interface dark? the user's choice, or the system's scheme for 'Same as the system'"""
    if p.theme != "system":
        return p.theme == "dark"
    app = app or QApplication.instance()
    return app is not None and app.styleHints().colorScheme() == Qt.ColorScheme.Dark


def log_font(p: Prefs) -> QFont:
    if p.log_monospace:
        f = QFont("Consolas") if "Consolas" in QFontDatabase.families() else \
            QFontDatabase.systemFont(QFontDatabase.FixedFont)
    else:
        f = QFont(QApplication.font())
    if p.font_size > 0:
        f.setPointSize(p.font_size)
    return f


def new_params(cls, p: Prefs) -> dict:
    """Default parameters of a new activity with the user's defaults: the engine of calculators (at any depth of
    the parameters) and the temperature unit and font size of plot renderers. Calculator temperature units are not changed:
    their default values (e.g. 1000) are numbers in that unit."""
    d = cls.default_params()

    def walk(x):
        if isinstance(x, dict):
            if "engine" in x and x["engine"] in ENGINES:
                x["engine"] = p.engine
            for v in x.values():
                walk(v)
    walk(d)
    if getattr(cls, "renderer", None) == "plot":
        if d.get("T_unit") in T_UNITS:
            d["T_unit"] = p.plot_T_unit
        if isinstance(d.get("font_size"), (int, float)):     # renderers with their own font size (diagrams, Ms)
            d["font_size"] = float(p.plot_font_size)
    return d


# ------------------------------------------------------------------------------------------------- dialog
def _combo(items: dict, value):
    c = QComboBox()
    for k, text in items.items():
        c.addItem(text, k)
    i = c.findData(value)
    c.setCurrentIndex(max(i, 0))
    return c


def _spin(lo, hi, value, suffix="", special=None):
    s = QSpinBox(); s.setRange(lo, hi); s.setValue(int(value)); s.setMinimumWidth(130)
    if suffix:
        s.setSuffix(suffix)
    if special:
        s.setSpecialValueText(special)
    return s


class _PathRow(QWidget):
    def __init__(self, value: str, folder: bool, caption: str):
        super().__init__()
        lay = QHBoxLayout(self); lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(value); self.edit.setClearButtonEnabled(True)
        b = QPushButton("Browse..."); b.clicked.connect(lambda: self._browse(folder, caption))
        lay.addWidget(self.edit, 1); lay.addWidget(b)

    def _browse(self, folder, caption):
        if folder:
            d = QFileDialog.getExistingDirectory(self, caption, self.edit.text())
        else:
            d, _ = QFileDialog.getOpenFileName(self, caption, self.edit.text(),
                                               "Thermodynamic databases (*.tdb *.TDB);;All files (*)")
        if d:
            self.edit.setText(d)

    def text(self):
        return self.edit.text().strip()


class SettingsDialog(QDialog):
    """Tools > Settings. OK / Apply store the settings and emit `applied(Prefs)`."""
    applied = Signal(object)

    def __init__(self, parent, prefs: Prefs):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(620, 470)
        self.prefs = prefs
        self.tabs = QTabWidget()
        lay = QVBoxLayout(self); lay.addWidget(self.tabs, 1)
        self._build(prefs)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.Apply
                              | QDialogButtonBox.RestoreDefaults)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        bb.button(QDialogButtonBox.Apply).clicked.connect(self.apply)
        bb.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.restore_defaults)
        self.buttons = bb
        lay.addWidget(bb)

    def _page(self, title):
        w = QWidget(); f = QFormLayout(w); f.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.tabs.addTab(w, title)
        return f

    def _build(self, p: Prefs):
        while self.tabs.count():
            self.tabs.widget(0).deleteLater(); self.tabs.removeTab(0)
        f = self._page("Appearance")
        self.theme = _combo(THEMES, p.theme); f.addRow("Theme", self.theme)
        self.font_family = QFontComboBox()
        self.font_default = QCheckBox("system font")
        self.font_default.setChecked(not p.font_family)
        if p.font_family:
            self.font_family.setCurrentFont(QFont(p.font_family))
        self.font_family.setEnabled(bool(p.font_family))
        self.font_default.toggled.connect(lambda on: self.font_family.setEnabled(not on))
        row = QWidget(); rl = QHBoxLayout(row); rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(self.font_family, 1); rl.addWidget(self.font_default)
        f.addRow("Interface font", row)
        self.font_size = _spin(0, 24, p.font_size, " pt", "system size"); f.addRow("Font size", self.font_size)
        self.log_mono = QCheckBox("fixed-width font"); self.log_mono.setChecked(p.log_monospace)
        f.addRow("Event log", self.log_mono)
        self.log_lines = _spin(500, 100000, p.log_max_lines, " lines"); self.log_lines.setSingleStep(500)
        f.addRow("Event log keeps", self.log_lines)

        f = self._page("Start-up and files")
        self.default_tdb = _PathRow(p.default_tdb, False, "Database for new projects")
        f.addRow("Database for new projects", self.default_tdb)
        self.project_dir = _PathRow(p.project_dir, True, "Folder of the projects")
        f.addRow("Folder of the projects", self.project_dir)
        self.reopen = QCheckBox("reopen the last project at start-up"); self.reopen.setChecked(p.reopen_last)
        f.addRow("", self.reopen)
        self.geometry = QCheckBox("remember the window size and position"); self.geometry.setChecked(p.remember_geometry)
        f.addRow("", self.geometry)
        self.recent_count = _spin(0, 30, p.recent_count, "", "none"); f.addRow("Recent projects listed", self.recent_count)

        f = self._page("Calculation")
        self.engine = _combo(ENGINES, p.engine); f.addRow("Engine of new calculations", self.engine)
        self.T_unit = _combo(T_UNITS, p.plot_T_unit); f.addRow("Temperature unit of new plots", self.T_unit)
        note = QLabel("These defaults apply to activities created from now on; existing ones keep their settings.")
        note.setWordWrap(True); note.setStyleSheet("color: gray"); f.addRow(note)

        f = self._page("Plots")
        self.plot_theme = QCheckBox("plots follow the theme (dark plots with the dark theme)")
        self.plot_theme.setChecked(p.plot_theme); f.addRow("", self.plot_theme)
        self.plot_font = _spin(6, 24, p.plot_font_size, " pt"); f.addRow("Font size", self.plot_font)
        note = QLabel("Phase-diagram and Ms plots have their own font size: this one is the default of new ones.")
        note.setWordWrap(True); note.setStyleSheet("color: gray"); f.addRow("", note)
        self.plot_lw = QDoubleSpinBox(); self.plot_lw.setRange(0.5, 6); self.plot_lw.setSingleStep(0.25); self.plot_lw.setMinimumWidth(130)
        self.plot_lw.setSuffix(" pt"); self.plot_lw.setValue(p.plot_line_width); f.addRow("Line width", self.plot_lw)
        self.dpi = _spin(72, 1200, p.save_dpi, " dpi"); self.dpi.setSingleStep(50)
        f.addRow("Resolution of saved figures", self.dpi)
        self.fmt = _combo(SAVE_FORMATS, p.save_format); f.addRow("Default format of saved figures", self.fmt)

    def values(self) -> Prefs:
        p = Prefs(**asdict(self.prefs))
        p.theme = self.theme.currentData()
        p.font_family = "" if self.font_default.isChecked() else self.font_family.currentFont().family()
        p.font_size = self.font_size.value()
        p.log_monospace = self.log_mono.isChecked(); p.log_max_lines = self.log_lines.value()
        p.default_tdb = self.default_tdb.text(); p.project_dir = self.project_dir.text()
        p.reopen_last = self.reopen.isChecked(); p.remember_geometry = self.geometry.isChecked()
        p.recent_count = self.recent_count.value(); p.recent = p.recent[:p.recent_count]
        p.engine = self.engine.currentData(); p.plot_T_unit = self.T_unit.currentData()
        p.plot_theme = self.plot_theme.isChecked()
        p.plot_font_size = float(self.plot_font.value()); p.plot_line_width = float(self.plot_lw.value())
        p.save_dpi = self.dpi.value(); p.save_format = self.fmt.currentData()
        return p

    def apply(self):
        self.prefs = self.values()
        save(self.prefs)
        self.applied.emit(self.prefs)

    def accept(self):
        self.apply()
        super().accept()

    def restore_defaults(self):
        d = Prefs(); d.recent = list(self.prefs.recent)
        cur = self.tabs.currentIndex()
        self._build(d)
        self.tabs.setCurrentIndex(cur)
