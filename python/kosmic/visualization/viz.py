from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..instruments.base import Detector
from ..observables.base import InstrumentObservable, TheoreticalObservable
from ..runtime.configuration import ExecutionPlan, ResolvedConfiguration
from ..runtime.execution import RunHandle


def render_pipeline_mermaid(cfg: ResolvedConfiguration, plan: ExecutionPlan) -> str:
    """Level 1 (Configuration): Mermaid diagram of theory sectors, fields, and execution stages."""
    lines = ["graph LR"]
    for sec, fields in cfg.theory.sectors.items():
        flabel = ", ".join(fields)
        lines.append(f'    sec_{sec}["Sector: {sec}<br/>({flabel})"] --> stage_initialize')
    for st in plan.stages:
        lines.append(f'    stage_{st}["Stage: {st}"]')
    for st, deps in plan.dependencies.items():
        for dep in deps:
            lines.append(f"    stage_{dep} --> stage_{st}")
    return "\n".join(lines)


def plot_runtime_diagnostics(run: RunHandle, save_path: str | Path | None = None):
    """Level 2 (Runtime): Plot simulation evolution, energy/string diagnostics, and throughput."""
    metrics = run.metrics
    t = [m.get("t", 0.0) for m in metrics]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if metrics and "string_length_density" in metrics[0]:
        axes[0].plot(t, [m["string_length_density"] for m in metrics], marker="o")
        axes[0].set_ylabel("String length density")
        axes[0].set_title(f"{run.config.experiment_name}: String Network")
    else:
        axes[0].plot(t, [m.get("total_density", 0.0) for m in metrics], marker="o")
        axes[0].set_ylabel("Total energy density")
        axes[0].set_title(f"{run.config.experiment_name}: Energy Evolution")
    axes[0].set_xlabel("Simulation time t")

    axes[1].plot(t, [m.get("total_gw_energy_density", 0.0) for m in metrics], marker="s", color="tab:orange")
    axes[1].set_xlabel("Simulation time t")
    axes[1].set_ylabel("Total GW energy density")
    axes[1].set_title("Passive GW Sourcing")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_field_slice(field_3d: np.ndarray, *, axis: int = 2, index: int | None = None, title: str = "Field Slice", save_path: str | Path | None = None):
    """Level 3 (Scientific): Zero-copy 2D slice of a 3D lattice field."""
    arr = np.asarray(field_3d)
    idx = arr.shape[axis] // 2 if index is None else index
    slc = np.take(arr, idx, axis=axis)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(slc, origin="lower", cmap="viridis")
    fig.colorbar(im, ax=ax)
    ax.set_title(f"{title} (axis={axis}, slice={idx})")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_detector_comparison(
    theoretical_gw: TheoreticalObservable,
    detectors: list[Detector],
    *,
    instrument_obs: InstrumentObservable | None = None,
    save_path: str | Path | None = None,
):
    """Level 3 (Scientific): Compare theoretical Omega_GW h^2(f) against detector sensitivity curves and observations."""
    fig, ax = plt.subplots(figsize=(7, 5))
    f_th = theoretical_gw.axes["frequency_hz"]
    om_th = theoretical_gw.values["omega_gw_h2"]
    ax.loglog(f_th, np.maximum(om_th, 1e-30), label="Theoretical $\Omega_{\mathrm{GW}} h^2$", linewidth=2.0)

    for det in detectors:
        sc = det.sensitivity_curve()
        ax.loglog(sc.frequency_hz, sc.omega_sensitivity_h2, linestyle="--", label=f"{det.config.name} sensitivity")

    if instrument_obs is not None:
        ax.errorbar(
            instrument_obs.frequency_hz,
            np.maximum(instrument_obs.observed_data, 1e-30),
            yerr=instrument_obs.sigma,
            fmt="o",
            markersize=4,
            label=f"{instrument_obs.instrument_name} ({'synthetic' if instrument_obs.is_synthetic else 'real'})",
        )

    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("$\Omega_{\mathrm{GW}}(f) h^2$")
    ax.set_title("Stochastic GW Spectrum vs. Detector Sensitivity")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_posterior_corner(result: Any, save_path: str | Path | None = None, truth: dict[str, float] | None = None):
    """Level 3 (Inference): Marginal and pairwise posterior corner plot."""
    names = result.parameter_space.names
    d = len(names)
    fig, axes = plt.subplots(d, d, figsize=(3.2 * d, 3.0 * d), squeeze=False)
    for i in range(d):
        for j in range(d):
            ax = axes[i, j]
            if i < j:
                ax.axis("off")
            elif i == j:
                col = result.samples[:, i]
                use_log = result.parameter_space.priors[names[i]].kind == "log_uniform"
                vals = np.log10(col) if use_log else col
                ax.hist(vals, bins=25, density=True, alpha=0.75, color="steelblue")
                if truth and names[i] in truth:
                    tv = np.log10(truth[names[i]]) if use_log else truth[names[i]]
                    ax.axvline(tv, color="crimson", linestyle="--", linewidth=1.5)
                ax.set_xlabel(f"log10({names[i]})" if use_log else names[i])
            else:
                ci = result.samples[:, i]
                cj = result.samples[:, j]
                li = result.parameter_space.priors[names[i]].kind == "log_uniform"
                lj = result.parameter_space.priors[names[j]].kind == "log_uniform"
                xi = np.log10(cj) if lj else cj
                yi = np.log10(ci) if li else ci
                ax.scatter(xi, yi, s=4, alpha=0.3, color="steelblue")
                if truth and names[i] in truth and names[j] in truth:
                    ax.scatter(
                        [np.log10(truth[names[j]]) if lj else truth[names[j]]],
                        [np.log10(truth[names[i]]) if li else truth[names[i]]],
                        color="crimson",
                        s=40,
                        marker="x",
                    )
                ax.set_xlabel(f"log10({names[j]})" if lj else names[j])
                ax.set_ylabel(f"log10({names[i]})" if li else names[i])
    fig.suptitle(f"Posterior ({result.method}, N_sim={result.n_simulations})")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
