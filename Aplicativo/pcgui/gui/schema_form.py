"""Builds an editor widget from a pydantic model (bool, int, float, str, Literal, list[str], nested models).
Optional `choices` turn str fields into editable combo boxes; `labels` override field captions; `item_labels`
({field: {value: text}}) show descriptive texts in Literal combo boxes (the stored value is unchanged)."""
from __future__ import annotations

import typing

from pydantic import BaseModel
from PySide6.QtCore import Signal
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFormLayout, QGroupBox, QLineEdit, QSpinBox, QVBoxLayout,
                               QWidget)


def _caption(name: str) -> str:
    return name.replace("_", " ").capitalize()


class SchemaForm(QWidget):
    changed = Signal()

    def __init__(self, model: type[BaseModel], values: dict | None = None, choices: dict | None = None,
                 labels: dict | None = None, parent=None, item_labels: dict | None = None):
        super().__init__(parent)
        self.model = model
        self.choices = choices or {}
        self.labels = labels or {}
        self.item_labels = item_labels or {}
        self._getters: dict = {}
        lay = QFormLayout(self)
        lay.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        values = values if values is not None else model().model_dump()
        self._passthrough: dict = {}      # fields without a widget keep their stored value (never silently dropped)
        for name, field in model.model_fields.items():
            w, getter = self._widget(name, field.annotation, values.get(name, field.default))
            if w is None:
                if name in values:
                    self._passthrough[name] = values[name]
                continue
            if field.description:
                w.setToolTip(field.description)
            lay.addRow(self.labels.get(name, _caption(name)), w)
            self._getters[name] = getter

    def _widget(self, name, ann, val):
        origin = typing.get_origin(ann)
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            box = QGroupBox(_caption(name)); v = QVBoxLayout(box)
            sub = SchemaForm(ann, val if isinstance(val, dict) else (val.model_dump() if val is not None else None))
            sub.changed.connect(self.changed); v.addWidget(sub)
            return box, sub.values
        if origin is typing.Literal and name in self.item_labels:
            cb = QComboBox(); texts = self.item_labels[name]
            for a in typing.get_args(ann):
                cb.addItem(texts.get(a, str(a)), a)
            cb.setCurrentIndex(max(0, cb.findData(val))); cb.currentIndexChanged.connect(self.changed)
            return cb, cb.currentData
        if origin is typing.Literal:
            cb = QComboBox(); opts = [str(a) for a in typing.get_args(ann)]
            cb.addItems(opts); cb.setCurrentText(str(val)); cb.currentTextChanged.connect(self.changed)
            return cb, cb.currentText
        if ann is bool:
            ck = QCheckBox(); ck.setChecked(bool(val)); ck.toggled.connect(self.changed)
            return ck, ck.isChecked
        if ann is int:
            sp = QSpinBox(); sp.setRange(-10**9, 10**9); sp.setValue(int(val)); sp.valueChanged.connect(self.changed)
            return sp, sp.value
        if ann is float:
            le = QLineEdit(repr(float(val))); le.setValidator(QDoubleValidator()); le.editingFinished.connect(self.changed)

            def get(le=le, name=name):
                try:
                    return float(le.text().replace(",", "."))
                except ValueError:
                    raise ValueError(f"{name}: '{le.text()}' is not a number")
            return le, get
        if ann is str and name in self.choices:
            cb = QComboBox(); cb.setEditable(True); cb.addItems([""] + list(self.choices[name]))
            cb.setCurrentText(str(val or "")); cb.currentTextChanged.connect(self.changed)
            return cb, cb.currentText
        if ann is str:
            le = QLineEdit(str(val or "")); le.editingFinished.connect(self.changed)
            return le, le.text
        if origin in (list, typing.List) and typing.get_args(ann) == (str,):
            le = QLineEdit(", ".join(val or [])); le.setPlaceholderText("comma separated (empty = all)")
            le.editingFinished.connect(self.changed)
            return le, lambda le=le: [s.strip() for s in le.text().split(",") if s.strip()]
        return None, None

    def values(self) -> dict:
        return {**self._passthrough, **{k: g() for k, g in self._getters.items()}}
