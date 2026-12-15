from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..observables.base import InstrumentObservable
from .registry import Citation, DatasetKind, ObservationalDataset, _file_sha256


def load_spectrum_csv(
    path: str | Path,
    *,
    dataset_id: str,
    observatory: str,
    domain: str,
    kind: DatasetKind,
    version: str,
    citation: Citation | None = None,
    axis_col: str = "frequency_hz",
    value_col: str = "omega_gw_h2",
    sigma_col: str = "sigma",
    units: dict[str, str] | None = None,
) -> ObservationalDataset:
    """Import a real, mock, or synthetic spectral dataset from a user-supplied CSV file."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Dataset CSV not found: {p}")
    axis_vals, vals, sigs = [], [], []
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            axis_vals.append(float(row[axis_col]))
            vals.append(float(row[value_col]))
            sigs.append(float(row[sigma_col]))
    return ObservationalDataset(
        dataset_id=dataset_id,
        observatory=observatory,
        domain=domain,
        kind=kind,
        version=version,
        schema="spectrum_csv_v1",
        frequency_or_axis=np.asarray(axis_vals, dtype=np.float64),
        values=np.asarray(vals, dtype=np.float64),
        sigma=np.asarray(sigs, dtype=np.float64),
        units=units or {"axis": axis_col, "values": value_col},
        citation=citation,
        external_path=p,
        sha256=_file_sha256(p),
    )


def from_instrument_observable(
    obs: InstrumentObservable,
    *,
    dataset_id: str,
    domain: str = "gravitational_waves",
    version: str = "synthetic-1.0",
) -> ObservationalDataset:
    """Wrap a simulated InstrumentObservable explicitly as a SYNTHETIC ObservationalDataset."""
    return ObservationalDataset(
        dataset_id=dataset_id,
        observatory=obs.instrument_name,
        domain=domain,
        kind=DatasetKind.SYNTHETIC,
        version=version,
        schema="kosmic_instrument_observable_v1",
        frequency_or_axis=obs.frequency_hz.copy(),
        values=obs.observed_data.copy(),
        sigma=obs.sigma.copy(),
        units=dict(obs.units),
        metadata={"provenance": obs.provenance.to_dict(), "snr": obs.snr},
    )


def load_nanograv_free_spectrum_json(
    path: str | Path,
    *,
    dataset_id: str = "nanograv_user_dataset",
    kind: DatasetKind = DatasetKind.REAL,
    version: str = "15yr",
) -> ObservationalDataset:
    """Load a NANOGrav-format free-spectrum JSON file (user-supplied; no real data is fabricated)."""
    p = Path(path).expanduser().resolve()
    raw = json.loads(p.read_text(encoding="utf-8"))
    return ObservationalDataset(
        dataset_id=dataset_id,
        observatory="NANOGrav",
        domain="pulsar_timing",
        kind=kind,
        version=version,
        schema="nanograv_free_spectrum_json_v1",
        frequency_or_axis=np.asarray(raw["frequency_hz"], dtype=np.float64),
        values=np.asarray(raw["omega_gw_h2"], dtype=np.float64),
        sigma=np.asarray(raw["sigma"], dtype=np.float64),
        units={"frequency_hz": "Hz", "omega_gw_h2": "dimensionless"},
        citation=Citation(
            title="The NANOGrav 15 yr Data Set: Evidence for a Gravitational-wave Background",
            authors="Agazie et al. (NANOGrav Collaboration)",
            year=2023,
            doi="10.3847/2041-8213/acdac6",
        ),
        external_path=p,
        sha256=_file_sha256(p),
        metadata=raw.get("metadata", {}),
    )
