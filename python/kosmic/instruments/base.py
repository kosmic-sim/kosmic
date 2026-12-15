from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..observables.base import InstrumentObservable, TheoreticalObservable


@dataclass(frozen=True)
class InstrumentConfig:
    name: str
    observation_duration_s: float
    f_min_hz: float
    f_max_hz: float
    n_channels: int = 1
    cadence_s: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SensitivityCurve:
    instrument_name: str
    frequency_hz: np.ndarray
    strain_psd_hz_inv: np.ndarray
    omega_sensitivity_h2: np.ndarray
    units: dict[str, str] = field(default_factory=lambda: {"frequency_hz": "Hz", "strain_psd": "1/Hz", "omega_sensitivity_h2": "dimensionless"})


class Detector(ABC):
    """Modular detector interface decoupled from physical theories."""

    def __init__(self, config: InstrumentConfig) -> None:
        self.config = config

    @abstractmethod
    def noise_psd(self, frequency_hz: np.ndarray) -> np.ndarray:
        """One-sided effective strain noise PSD S_n(f) in Hz^-1."""
        raise NotImplementedError

    def omega_noise_h2(self, frequency_hz: np.ndarray, h0: float = 0.674) -> np.ndarray:
        """Convert strain noise PSD S_n(f) to effective Omega_n(f) h^2.

        Omega_n(f) h^2 = (2 pi^2 / (3 H_100^2)) * f^3 * S_n(f), with H_100 = 3.24078e-18 s^-1.
        """
        f = np.asarray(frequency_hz, dtype=np.float64)
        H100_sq = (3.240779289e-18) ** 2
        return (2.0 * (np.pi ** 2) / (3.0 * H100_sq)) * (f ** 3) * self.noise_psd(f)

    def sensitivity_curve(self, n_points: int = 200) -> SensitivityCurve:
        f = np.geomspace(self.config.f_min_hz, self.config.f_max_hz, n_points)
        sn = self.noise_psd(f)
        om = self.omega_noise_h2(f)
        return SensitivityCurve(
            instrument_name=self.config.name,
            frequency_hz=f,
            strain_psd_hz_inv=sn,
            omega_sensitivity_h2=om,
        )

    def compute_snr(self, frequency_hz: np.ndarray, omega_gw_h2: np.ndarray) -> float:
        """Integrated stochastic background SNR = sqrt(n_channels * T_obs * integral (Omega_GW / Omega_n)^2 df)."""
        f = np.asarray(frequency_hz, dtype=np.float64)
        om = np.asarray(omega_gw_h2, dtype=np.float64)
        mask = (f >= self.config.f_min_hz) & (f <= self.config.f_max_hz) & (f > 0)
        if np.count_nonzero(mask) < 2:
            return 0.0
        fm = f[mask]
        ratio_sq = (om[mask] / np.maximum(self.omega_noise_h2(fm), 1e-300)) ** 2
        integral = float(np.trapz(ratio_sq, fm))
        return float(np.sqrt(max(0.0, self.config.n_channels * self.config.observation_duration_s * integral)))

    def observe(
        self,
        observable: TheoreticalObservable,
        *,
        frequency_grid_hz: np.ndarray | None = None,
        add_noise: bool = True,
        seed: int = 0,
    ) -> InstrumentObservable:
        """Apply detector response, band-pass windowing, and noise model to a TheoreticalObservable."""
        if observable.kind != "gw_spectrum_today":
            raise ValueError(f"Detector '{self.config.name}' requires 'gw_spectrum_today', got {observable.kind!r}")

        src_f = np.asarray(observable.axes["frequency_hz"], dtype=np.float64)
        src_om = np.asarray(observable.values["omega_gw_h2"], dtype=np.float64)

        if frequency_grid_hz is None:
            in_band = (src_f >= self.config.f_min_hz) & (src_f <= self.config.f_max_hz)
            f_eval = src_f[in_band] if np.count_nonzero(in_band) >= 2 else np.geomspace(self.config.f_min_hz, self.config.f_max_hz, 32)
        else:
            f_eval = np.asarray(frequency_grid_hz, dtype=np.float64)

        # Log-log interpolation inside source domain, zero outside
        sig = np.interp(np.log10(f_eval), np.log10(np.maximum(src_f, 1e-300)), src_om, left=0.0, right=0.0)
        om_noise = self.omega_noise_h2(f_eval)
        # Per-bin uncertainty scales with 1 / sqrt(2 * T_obs * df)
        df = np.gradient(f_eval) if f_eval.size > 1 else np.array([f_eval[0] * 0.1])
        sigma = om_noise / np.sqrt(np.maximum(2.0 * self.config.n_channels * self.config.observation_duration_s * np.abs(df), 1.0))

        rng = np.random.default_rng(seed)
        obs_data = sig + rng.normal(0.0, sigma) if add_noise else sig.copy()
        snr = self.compute_snr(f_eval, sig)

        prov = observable.provenance.with_transform(
            f"detector:{self.config.name}",
            {"observation_duration_s": self.config.observation_duration_s, "add_noise": add_noise, "seed": seed},
        )
        return InstrumentObservable(
            name=f"{self.config.name}_observation",
            instrument_name=self.config.name,
            observable_kind="omega_gw_h2",
            frequency_hz=f_eval,
            signal=sig,
            noise_psd=self.noise_psd(f_eval),
            observed_data=obs_data,
            sigma=sigma,
            snr=snr,
            observation_duration_s=self.config.observation_duration_s,
            units={"frequency_hz": "Hz", "signal": "Omega_GW h^2", "noise_psd": "1/Hz"},
            provenance=prov,
            is_synthetic=True,
            metadata={"instrument_config": self.config.metadata},
        )
