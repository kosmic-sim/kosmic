from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Provenance:
    source: str
    transforms: tuple[str, ...] = ()
    run_id: str | None = None
    config_fingerprint: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    citations: tuple[str, ...] = ()

    def with_transform(self, name: str, params: dict[str, Any] | None = None) -> Provenance:
        merged = dict(self.parameters)
        if params:
            merged[name] = params
        return Provenance(
            source=self.source,
            transforms=self.transforms + (name,),
            run_id=self.run_id,
            config_fingerprint=self.config_fingerprint,
            parameters=merged,
            citations=self.citations,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "transforms": list(self.transforms),
            "run_id": self.run_id,
            "config_fingerprint": self.config_fingerprint,
            "parameters": self.parameters,
            "citations": list(self.citations),
        }


@dataclass(frozen=True)
class NumericalValidity:
    valid: bool = True
    warnings: tuple[str, ...] = ()
    k_nyquist: float | None = None
    k_fundamental: float | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "warnings": list(self.warnings),
            "k_nyquist": self.k_nyquist,
            "k_fundamental": self.k_fundamental,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class TheoreticalObservable:
    """Observable derived purely from simulation outputs (no instrument response applied)."""

    name: str
    kind: str  # e.g. "power_spectrum", "gw_spectrum", "energy_budget", "cosmic_string_winding"
    axes: dict[str, np.ndarray]
    values: dict[str, np.ndarray | float]
    units: dict[str, str]
    conventions: dict[str, str]
    provenance: Provenance
    uncertainty: dict[str, np.ndarray | float] = field(default_factory=dict)
    validity: NumericalValidity = field(default_factory=NumericalValidity)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def product_level(self) -> str:
        return "theoretical"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "product_level": self.product_level,
            "units": dict(self.units),
            "conventions": dict(self.conventions),
            "provenance": self.provenance.to_dict(),
            "validity": self.validity.to_dict(),
            "metadata": dict(self.metadata),
            "axes_shapes": {k: list(v.shape) for k, v in self.axes.items()},
            "value_keys": sorted(self.values.keys()),
        }


@dataclass(frozen=True)
class InstrumentObservable:
    """Instrument-level observable produced after detector response, noise, and cadence/windowing."""

    name: str
    instrument_name: str
    observable_kind: str
    frequency_hz: np.ndarray
    signal: np.ndarray
    noise_psd: np.ndarray
    observed_data: np.ndarray
    sigma: np.ndarray
    snr: float
    observation_duration_s: float
    units: dict[str, str]
    provenance: Provenance
    is_synthetic: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def product_level(self) -> str:
        return "instrument"

    def gaussian_log_likelihood(self, model_signal: np.ndarray) -> float:
        """Diagonal Gaussian log-likelihood against this instrument observable."""
        m = np.asarray(model_signal, dtype=np.float64)
        if m.shape != self.observed_data.shape:
            raise ValueError(f"Model shape {m.shape} != observed shape {self.observed_data.shape}")
        inv_var = 1.0 / np.maximum(self.sigma ** 2, 1e-300)
        resid = self.observed_data - m
        return float(-0.5 * np.sum(resid * resid * inv_var + np.log(2.0 * np.pi * (self.sigma ** 2))))

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "instrument_name": self.instrument_name,
            "observable_kind": self.observable_kind,
            "product_level": self.product_level,
            "snr": self.snr,
            "observation_duration_s": self.observation_duration_s,
            "units": dict(self.units),
            "is_synthetic": self.is_synthetic,
            "provenance": self.provenance.to_dict(),
            "n_frequency_bins": int(self.frequency_hz.size),
        }


class ObservableTransform(ABC):
    name: str = "transform"

    @abstractmethod
    def apply(self, data: Any) -> TheoreticalObservable:
        raise NotImplementedError

    def __call__(self, data: Any) -> TheoreticalObservable:
        return self.apply(data)


class TransformPipeline:
    """Composable sequence of ObservableTransforms."""

    def __init__(self, transforms: list[ObservableTransform]) -> None:
        self.transforms = list(transforms)

    def apply(self, data: Any) -> TheoreticalObservable:
        cur = data
        for tr in self.transforms:
            cur = tr.apply(cur)
        return cur

    def __call__(self, data: Any) -> TheoreticalObservable:
        return self.apply(data)
