"""Generic calculation result: a tidy xarray Dataset + metadata + log. Renderers only consume this object.

Dataset layout (phase 1):
  coords : point (axis value, SI), label (phase label), component (element)
  NP[point, label]            phase amount (mole fraction of atoms)
  X[point, label, component]  phase composition (mole fraction)
  MU[point, component]        chemical potentials (J/mol)
  GM, HM, SM [point]          system molar properties (per mole of atoms) when available
  Y_<phase>[point, label?]    stored in meta['site_fractions'] for single points (table renderer)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import xarray as xr


@dataclass
class Result:
    kind: str                       # 'single' | 'step' (future: 'scheil', 'map', ...)
    dataset: xr.Dataset
    meta: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def to_netcdf(self, path: str) -> None:
        ds = self.dataset.copy()
        ds.attrs = {"pcgui_kind": self.kind, "pcgui_meta": json.dumps(self.meta, default=str),
                    "pcgui_log": json.dumps(self.log), "pcgui_warnings": json.dumps(self.warnings)}
        ds.to_netcdf(path)

    @classmethod
    def from_netcdf(cls, path: str) -> "Result":
        ds = xr.load_dataset(path)
        a = dict(ds.attrs); ds.attrs = {}
        return cls(a.get("pcgui_kind", "single"), ds, json.loads(a.get("pcgui_meta", "{}")),
                   json.loads(a.get("pcgui_log", "[]")), json.loads(a.get("pcgui_warnings", "[]")))
