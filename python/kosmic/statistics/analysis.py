from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class ParameterEstimate:
    name: str
    mean: float
    median: float
    std: float
    ci_low: float
    ci_high: float
    credibility: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mean": self.mean,
            "median": self.median,
            "std": self.std,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "credibility": self.credibility,
        }


@dataclass(frozen=True)
class StatisticalResult:
    analysis_name: str
    metrics: dict[str, Any]
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "analysis_name": self.analysis_name,
            "metrics": self.metrics,
            "provenance": self.provenance,
        }


def descriptive_stats(samples: np.ndarray) -> dict[str, float]:
    arr = np.asarray(samples, dtype=np.float64).ravel()
    return {
        "n": float(arr.size),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "skewness": float(stats.skew(arr)) if arr.size > 2 else 0.0,
        "kurtosis": float(stats.kurtosis(arr)) if arr.size > 3 else 0.0,
    }


def credible_interval(samples: np.ndarray, credibility: float = 0.68, method: str = "eti") -> tuple[float, float]:
    arr = np.sort(np.asarray(samples, dtype=np.float64).ravel())
    if not (0.0 < credibility < 1.0):
        raise ValueError("credibility must lie in (0, 1)")
    alpha = 1.0 - credibility
    if method == "eti":
        lo, hi = np.quantile(arr, [0.5 * alpha, 1.0 - 0.5 * alpha])
        return float(lo), float(hi)
    if method == "hdi":
        n = arr.size
        k = max(1, int(np.floor(credibility * n)))
        widths = arr[k:] - arr[: n - k]
        idx = int(np.argmin(widths))
        return float(arr[idx]), float(arr[idx + k])
    raise ValueError(f"Unknown interval method {method!r} (expected 'eti' or 'hdi')")


def confidence_interval_mean(samples: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    arr = np.asarray(samples, dtype=np.float64).ravel()
    mean = float(np.mean(arr))
    sem = float(stats.sem(arr))
    lo, hi = stats.t.interval(confidence, df=max(1, arr.size - 1), loc=mean, scale=sem)
    return float(lo), float(hi)


def gaussian_log_likelihood(observed: np.ndarray, predicted: np.ndarray, sigma: np.ndarray) -> float:
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    inv_var = 1.0 / np.maximum(sig ** 2, 1e-300)
    resid = obs - pred
    return float(-0.5 * np.sum(resid * resid * inv_var + np.log(2.0 * np.pi * (sig ** 2))))


def goodness_of_fit(observed: np.ndarray, predicted: np.ndarray, sigma: np.ndarray, n_params: int = 0) -> StatisticalResult:
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    chi2 = float(np.sum(((obs - pred) / np.maximum(sig, 1e-300)) ** 2))
    dof = max(1, int(obs.size) - int(n_params))
    p_val = float(stats.chi2.sf(chi2, df=dof))
    return StatisticalResult(
        analysis_name="goodness_of_fit",
        metrics={
            "chi2": chi2,
            "dof": dof,
            "reduced_chi2": chi2 / float(dof),
            "p_value": p_val,
            "log_likelihood": gaussian_log_likelihood(obs, pred, sig),
        },
        provenance={"n_observations": int(obs.size), "n_params": int(n_params)},
    )


def model_comparison(
    log_likelihood_a: float,
    k_a: int,
    log_likelihood_b: float,
    k_b: int,
    n_data: int,
    name_a: str = "model_a",
    name_b: str = "model_b",
) -> StatisticalResult:
    """Compare two models via AIC, BIC, and BIC-approximated log Bayes factor."""
    aic_a = 2.0 * k_a - 2.0 * log_likelihood_a
    aic_b = 2.0 * k_b - 2.0 * log_likelihood_b
    bic_a = k_a * float(np.log(max(n_data, 1))) - 2.0 * log_likelihood_a
    bic_b = k_b * float(np.log(max(n_data, 1))) - 2.0 * log_likelihood_b
    delta_bic = bic_b - bic_a  # positive favors A
    log_bf_a_vs_b = 0.5 * delta_bic
    return StatisticalResult(
        analysis_name="model_comparison",
        metrics={
            name_a: {"aic": aic_a, "bic": bic_a, "log_likelihood": log_likelihood_a, "k": k_a},
            name_b: {"aic": aic_b, "bic": bic_b, "log_likelihood": log_likelihood_b, "k": k_b},
            "delta_aic_b_minus_a": aic_b - aic_a,
            "delta_bic_b_minus_a": delta_bic,
            "approx_log_bayes_factor_a_over_b": log_bf_a_vs_b,
            "preferred": name_a if delta_bic > 0 else name_b,
        },
        provenance={"n_data": int(n_data)},
    )


def covariance_and_correlation(samples: np.ndarray, param_names: list[str]) -> StatisticalResult:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(param_names):
        raise ValueError("samples must have shape (n_samples, len(param_names))")
    cov = np.cov(arr, rowvar=False)
    corr = np.corrcoef(arr, rowvar=False)
    return StatisticalResult(
        analysis_name="covariance_and_correlation",
        metrics={
            "param_names": list(param_names),
            "covariance": np.atleast_2d(cov).tolist(),
            "correlation": np.atleast_2d(corr).tolist(),
        },
        provenance={"n_samples": int(arr.shape[0])},
    )


def posterior_predictive_check(
    observed: np.ndarray,
    predictive_samples: np.ndarray,
) -> StatisticalResult:
    """Compute Bayesian posterior predictive p-values (tail probabilities) per bin and overall chi2 discrepancy."""
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predictive_samples, dtype=np.float64)
    if pred.ndim != 2 or pred.shape[1] != obs.size:
        raise ValueError(f"predictive_samples shape {pred.shape} incompatible with observed shape {obs.shape}")
    mean_pred = np.mean(pred, axis=0)
    std_pred = np.maximum(np.std(pred, axis=0, ddof=1), 1e-12)
    z_scores = (obs - mean_pred) / std_pred
    # Overall squared Mahalanobis-diagonal discrepancy
    disc_obs = float(np.mean(z_scores ** 2))
    disc_rep = np.mean(((pred - mean_pred) / std_pred) ** 2, axis=1)
    ppc_p_value = float(np.mean(disc_rep >= disc_obs))
    coverage_95 = float(np.mean((obs >= np.quantile(pred, 0.025, axis=0)) & (obs <= np.quantile(pred, 0.975, axis=0))))
    return StatisticalResult(
        analysis_name="posterior_predictive_check",
        metrics={
            "ppc_p_value": ppc_p_value,
            "mean_abs_z_score": float(np.mean(np.abs(z_scores))),
            "coverage_95": coverage_95,
            "discrepancy_observed": disc_obs,
        },
        provenance={"n_predictive_draws": int(pred.shape[0]), "n_bins": int(obs.size)},
    )


def sensitivity_analysis(
    model_fn: Callable[[dict[str, float]], float],
    nominal: dict[str, float],
    rel_step: float = 0.05,
) -> StatisticalResult:
    """One-at-a-time normalized local sensitivity S_i = (theta_i / y_0) * (dy / dtheta_i)."""
    y0 = float(model_fn(dict(nominal)))
    sensitivities: dict[str, float] = {}
    for k, v in nominal.items():
        h = max(abs(v) * rel_step, 1e-8)
        p_plus = dict(nominal); p_plus[k] = v + h
        p_minus = dict(nominal); p_minus[k] = v - h
        dy_dtheta = (float(model_fn(p_plus)) - float(model_fn(p_minus))) / (2.0 * h)
        sensitivities[k] = float(dy_dtheta * (v / y0)) if abs(y0) > 1e-30 else float(dy_dtheta)
    return StatisticalResult(
        analysis_name="local_sensitivity",
        metrics={"nominal_output": y0, "normalized_sensitivities": sensitivities},
        provenance={"rel_step": rel_step, "parameters": dict(nominal)},
    )
