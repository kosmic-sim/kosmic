from __future__ import annotations

import numpy as np

from .base import Detector, InstrumentConfig

YEAR_S = 365.25 * 86400.0


class LISAInstrument(Detector):
    """LISA space-based interferometer (Robson, Cornish & Liu 2019 analytical sensitivity curve)."""

    def __init__(self, observation_years: float = 4.0, arm_length_m: float = 2.5e9) -> None:
        self.arm_length_m = float(arm_length_m)
        super().__init__(
            InstrumentConfig(
                name="LISA",
                observation_duration_s=observation_years * YEAR_S,
                f_min_hz=1e-4,
                f_max_hz=1e-1,
                n_channels=2,
                metadata={"reference": "Robson, Cornish & Liu (2019), CQG 36, 105011", "arm_length_m": arm_length_m},
            )
        )

    def noise_psd(self, frequency_hz: np.ndarray) -> np.ndarray:
        f = np.asarray(frequency_hz, dtype=np.float64)
        L = self.arm_length_m
        f_star = 19.09e-3  # c / (2 pi L) for L = 2.5e9 m
        p_oms = (1.5e-11 ** 2) * (1.0 + (2e-3 / f) ** 4)
        p_acc = (3.0e-15 ** 2) * (1.0 + (0.4e-3 / f) ** 2) * (1.0 + (f / 8e-3) ** 4)
        s_n = (10.0 / (3.0 * L ** 2)) * (p_oms + 4.0 * p_acc / ((2.0 * np.pi * f) ** 4)) * (1.0 + 0.6 * (f / f_star) ** 2)
        return s_n


class PTAInstrument(Detector):
    """Pulsar Timing Array detector model (NANOGrav/IPTA-like white timing noise + Hellings-Downs factor)."""

    def __init__(
        self,
        name: str = "PTA-NANOGrav-like",
        observation_years: float = 15.0,
        n_pulsars: int = 67,
        cadence_days: float = 14.0,
        rms_timing_noise_s: float = 100e-9,
    ) -> None:
        self.n_pulsars = int(n_pulsars)
        self.cadence_s = float(cadence_days * 86400.0)
        self.rms_timing_noise_s = float(rms_timing_noise_s)
        t_obs = observation_years * YEAR_S
        super().__init__(
            InstrumentConfig(
                name=name,
                observation_duration_s=t_obs,
                f_min_hz=1.0 / t_obs,
                f_max_hz=1.0 / (2.0 * self.cadence_s),
                n_channels=1,
                cadence_s=self.cadence_s,
                metadata={
                    "n_pulsars": self.n_pulsars,
                    "cadence_days": cadence_days,
                    "rms_timing_noise_ns": rms_timing_noise_s * 1e9,
                },
            )
        )

    def noise_psd(self, frequency_hz: np.ndarray) -> np.ndarray:
        f = np.asarray(frequency_hz, dtype=np.float64)
        # Effective array strain PSD from white timing noise across N*(N-1)/2 pairs with HD factor ~ 1/sqrt(48)
        n_pairs = max(1, self.n_pulsars * (self.n_pulsars - 1) // 2)
        hd_eff = 1.0 / np.sqrt(48.0)
        p_white = 2.0 * (self.rms_timing_noise_s ** 2) * self.cadence_s
        s_h_single = 12.0 * (np.pi ** 2) * (f ** 2) * p_white
        return s_h_single / (hd_eff * np.sqrt(float(n_pairs)))


class GroundInterferometerInstrument(Detector):
    """Ground-based GW interferometer (LIGO-O4-like or Einstein Telescope analytical PSD approximation)."""

    def __init__(self, preset: str = "ET-D", observation_years: float = 1.0) -> None:
        self.preset = preset
        if preset == "ET-D":
            f_min, f_max, scale = 2.0, 2000.0, 1.0e-49
        elif preset == "LIGO-O4":
            f_min, f_max, scale = 15.0, 2000.0, 1.0e-46
        else:
            raise ValueError(f"Unknown ground interferometer preset {preset!r} (expected 'ET-D' or 'LIGO-O4')")
        self._scale = scale
        super().__init__(
            InstrumentConfig(
                name=preset,
                observation_duration_s=observation_years * YEAR_S,
                f_min_hz=f_min,
                f_max_hz=f_max,
                n_channels=2,
                metadata={"preset": preset},
            )
        )

    def noise_psd(self, frequency_hz: np.ndarray) -> np.ndarray:
        f = np.asarray(frequency_hz, dtype=np.float64)
        x = f / 100.0
        # Smooth analytical bucket approximating seismic + thermal + shot noise
        return self._scale * ((x ** -4.0) * 0.2 + 1.0 + 0.5 * (x ** 2.0))
