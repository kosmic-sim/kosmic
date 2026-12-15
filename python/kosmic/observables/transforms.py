from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..runtime.execution import RunHandle
from .base import NumericalValidity, ObservableTransform, Provenance, TheoreticalObservable


class FieldPowerSpectrumTransform(ObservableTransform):
    """Extract isotropic 3D field power spectrum P(k) from a RunHandle or 3D NumPy array."""

    name = "field_power_spectrum"

    def __init__(self, field_name: str = "phi", num_bins: int = 8) -> None:
        self.field_name = field_name
        self.num_bins = int(num_bins)

    def apply(self, data: RunHandle) -> TheoreticalObservable:
        diag = data.latest_diagnostics
        k_bin = np.asarray(diag["k_bin"], dtype=np.float64)
        power = np.asarray(diag["power"], dtype=np.float64)
        dx = min(data.config.spacing)
        k_fund = 2.0 * math.pi / data.config.box_length
        k_nyq = math.pi / dx
        prov = Provenance(
            source=f"simulation:{data.config.experiment_name}",
            transforms=(self.name,),
            run_id=data.run_id,
            config_fingerprint=data.config.fingerprint,
            parameters={"field": self.field_name, "num_bins": self.num_bins},
        )
        return TheoreticalObservable(
            name=f"{self.field_name}_power_spectrum",
            kind="power_spectrum",
            axes={"k": k_bin},
            values={"P_k": power, "Delta2_k": (k_bin ** 3) * power / (2.0 * math.pi ** 2)},
            units={"k": "1/L_sim", "P_k": "L_sim^3", "Delta2_k": "dimensionless"},
            conventions={"fourier": "1/N^3 forward normalization", "units": data.config.theory.units},
            provenance=prov,
            validity=NumericalValidity(valid=bool(k_bin.size > 0), k_fundamental=k_fund, k_nyquist=k_nyq),
        )


class EnergyBudgetTransform(ObservableTransform):
    """Extract scalar/field energy budget time series from RunHandle telemetry."""

    name = "energy_budget"

    def apply(self, data: RunHandle) -> TheoreticalObservable:
        metrics = data.metrics
        t = np.array([m.get("t", 0.0) for m in metrics], dtype=np.float64)
        total = np.array([m.get("total_density", 0.0) for m in metrics], dtype=np.float64)
        values: dict[str, np.ndarray | float] = {"rho_total": total}
        if metrics and "kinetic_density" in metrics[0]:
            values["rho_kinetic"] = np.array([m["kinetic_density"] for m in metrics], dtype=np.float64)
            values["rho_gradient"] = np.array([m["gradient_density"] for m in metrics], dtype=np.float64)
            values["rho_potential"] = np.array([m["potential_density"] for m in metrics], dtype=np.float64)
            values["w_eff"] = np.array([m["equation_of_state"] for m in metrics], dtype=np.float64)
        prov = Provenance(
            source=f"simulation:{data.config.experiment_name}",
            transforms=(self.name,),
            run_id=data.run_id,
            config_fingerprint=data.config.fingerprint,
        )
        return TheoreticalObservable(
            name="energy_budget",
            kind="energy_budget",
            axes={"t": t},
            values=values,
            units={"t": "L_sim", "rho_total": "E_sim/L_sim^3"},
            conventions=dict(data.config.theory.conventions),
            provenance=prov,
            validity=NumericalValidity(valid=bool(np.all(np.isfinite(total)))),
        )


class CosmicStringWindingTransform(ObservableTransform):
    """Extract topological U(1) cosmic-string winding & length density evolution."""

    name = "cosmic_string_winding"

    def apply(self, data: RunHandle) -> TheoreticalObservable:
        metrics = data.metrics
        if not metrics or "pierced_plaquettes" not in metrics[0]:
            raise ValueError("CosmicStringWindingTransform requires an Abelian-Higgs simulation run.")
        t = np.array([m["t"] for m in metrics], dtype=np.float64)
        pierced = np.array([m["pierced_plaquettes"] for m in metrics], dtype=np.float64)
        length = np.array([m["string_length"] for m in metrics], dtype=np.float64)
        density = np.array([m["string_length_density"] for m in metrics], dtype=np.float64)
        prov = Provenance(
            source=f"simulation:{data.config.experiment_name}",
            transforms=(self.name,),
            run_id=data.run_id,
            config_fingerprint=data.config.fingerprint,
        )
        return TheoreticalObservable(
            name="cosmic_string_network",
            kind="cosmic_string_winding",
            axes={"t": t},
            values={
                "pierced_plaquettes": pierced,
                "string_length": length,
                "string_length_density": density,
            },
            units={"t": "L_sim", "string_length": "L_sim", "string_length_density": "1/L_sim^2"},
            conventions={"isotropic_correction": "2/3 Manhattan-to-Euclidean", "units": data.config.theory.units},
            provenance=prov,
            validity=NumericalValidity(valid=bool(np.all(np.isfinite(density)))),
        )


class GravitationalWaveSpectrumTransform(ObservableTransform):
    """Extract emission-epoch theoretical GW energy density spectrum Omega_GW(k) from a RunHandle."""

    name = "gw_spectrum_emission"

    def apply(self, data: RunHandle) -> TheoreticalObservable:
        diag = data.latest_diagnostics
        k_bin = np.asarray(diag["gw_k_bin"], dtype=np.float64)
        omega = np.asarray(diag["omega_gw"], dtype=np.float64)
        rho_gw = float(diag["total_gw_energy_density"])
        dx = min(data.config.spacing)
        prov = Provenance(
            source=f"simulation:{data.config.experiment_name}",
            transforms=(self.name,),
            run_id=data.run_id,
            config_fingerprint=data.config.fingerprint,
        )
        return TheoreticalObservable(
            name="gw_spectrum_emission",
            kind="gw_spectrum_emission",
            axes={"k": k_bin},
            values={"omega_gw": omega, "total_gw_energy_density": rho_gw},
            units={"k": "1/L_sim", "omega_gw": "dimensionless", "total_gw_energy_density": "E_sim/L_sim^3"},
            conventions={"projection": "transverse-traceless Lambda_{ij,lm}(k_hat)"},
            provenance=prov,
            validity=NumericalValidity(
                valid=bool(k_bin.size > 0 and np.all(np.isfinite(omega))),
                k_fundamental=2.0 * math.pi / data.config.box_length,
                k_nyquist=math.pi / dx,
            ),
        )


class CosmologicalPropagationTransform(ObservableTransform):
    """Redshift an emission-epoch GW spectrum Omega_GW(k) to present-day Omega_GW,0 h^2(f).

    Uses standard radiation-dominated cosmological transfer (Caprini & Figueroa 2018):
      f_0            = f_scale_hz * (k / k_ref)
      Omega_GW,0 h^2 = Omega_rad,0 h^2 * (g_* / g_{*,0})^(-1/3) * Omega_GW,emit(k)
    """

    name = "cosmological_gw_propagation"

    def __init__(
        self,
        *,
        f_pivot_hz: float = 1e-3,
        omega_rad_h2: float = 4.18e-5,
        g_star: float = 106.75,
        g_star_0: float = 3.36,
        amplitude_scale: float = 1.0,
    ) -> None:
        self.f_pivot_hz = float(f_pivot_hz)
        self.omega_rad_h2 = float(omega_rad_h2)
        self.g_star = float(g_star)
        self.g_star_0 = float(g_star_0)
        self.amplitude_scale = float(amplitude_scale)

    def apply(self, obs: TheoreticalObservable) -> TheoreticalObservable:
        if obs.kind != "gw_spectrum_emission":
            raise ValueError(f"CosmologicalPropagationTransform expects 'gw_spectrum_emission', got {obs.kind!r}")
        k = np.asarray(obs.axes["k"], dtype=np.float64)
        omega_emit = np.asarray(obs.values["omega_gw"], dtype=np.float64)
        k_ref = float(k[0]) if k.size > 0 and k[0] > 0 else 1.0
        freq_hz = self.f_pivot_hz * (k / k_ref)
        transfer = self.omega_rad_h2 * ((self.g_star / self.g_star_0) ** (-1.0 / 3.0)) * self.amplitude_scale
        omega_today_h2 = transfer * omega_emit
        prov = obs.provenance.with_transform(
            self.name,
            {
                "f_pivot_hz": self.f_pivot_hz,
                "omega_rad_h2": self.omega_rad_h2,
                "g_star": self.g_star,
                "g_star_0": self.g_star_0,
                "amplitude_scale": self.amplitude_scale,
            },
        )
        return TheoreticalObservable(
            name="gw_spectrum_today",
            kind="gw_spectrum_today",
            axes={"frequency_hz": freq_hz},
            values={"omega_gw_h2": omega_today_h2},
            units={"frequency_hz": "Hz", "omega_gw_h2": "dimensionless (Omega_GW h^2)"},
            conventions={"transfer": "radiation-era entropy conservation (Caprini & Figueroa 2018)"},
            provenance=prov,
            validity=obs.validity,
            metadata={"transfer_factor": transfer},
        )
