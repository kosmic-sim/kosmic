from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..observatories.registry import ObservationalDataset
from ..statistics.analysis import (
    ParameterEstimate,
    StatisticalResult,
    covariance_and_correlation,
    credible_interval,
    posterior_predictive_check,
)
from .priors import ParameterSpace, Prior


class _ConditionalMDN(nn.Module):
    """Conditional Mixture Density Network p(y | x) with diagonal Gaussian components."""

    def __init__(self, x_dim: int, y_dim: int, hidden_dim: int = 64, n_components: int = 4) -> None:
        super().__init__()
        self.y_dim = y_dim
        self.n_components = n_components
        self.net = nn.Sequential(
            nn.Linear(x_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.logits = nn.Linear(hidden_dim, n_components)
        self.means = nn.Linear(hidden_dim, n_components * y_dim)
        self.log_stds = nn.Linear(hidden_dim, n_components * y_dim)

    def _params(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(x)
        log_pi = F.log_softmax(self.logits(h), dim=-1)
        mu = self.means(h).view(-1, self.n_components, self.y_dim)
        log_std = torch.clamp(self.log_stds(h).view(-1, self.n_components, self.y_dim), -5.0, 2.0)
        return log_pi, mu, log_std

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        log_pi, mu, log_std = self._params(x)
        y_exp = y.unsqueeze(1)
        inv_std = torch.exp(-log_std)
        z = (y_exp - mu) * inv_std
        comp_lp = -0.5 * torch.sum(z * z + 2.0 * log_std + math.log(2.0 * math.pi), dim=-1)
        return torch.logsumexp(log_pi + comp_lp, dim=-1)

    @torch.no_grad()
    def sample(self, x: torch.Tensor, n_samples: int) -> torch.Tensor:
        # x has shape (1, x_dim)
        log_pi, mu, log_std = self._params(x)
        probs = torch.exp(log_pi[0])
        comp_idx = torch.multinomial(probs, num_samples=n_samples, replacement=True)
        chosen_mu = mu[0, comp_idx]
        chosen_std = torch.exp(log_std[0, comp_idx])
        return chosen_mu + chosen_std * torch.randn_like(chosen_mu)


class _RatioClassifier(nn.Module):
    """Neural log-ratio estimator log [p(theta, x) / (p(theta) p(x))] for SNRE."""

    def __init__(self, theta_dim: int, x_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(theta_dim + x_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([theta, x], dim=-1)).squeeze(-1)


class _Standardizer:
    def __init__(self, data: np.ndarray) -> None:
        arr = np.atleast_2d(np.asarray(data, dtype=np.float64))
        self.mean = np.mean(arr, axis=0)
        self.std = np.maximum(np.std(arr, axis=0), 1e-8)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=np.float64) * self.std + self.mean


@dataclass
class PosteriorResult:
    method: str
    parameter_space: ParameterSpace
    samples: np.ndarray  # physical parameter space, shape (N, D)
    samples_internal: np.ndarray  # internal (e.g. log10) space, shape (N, D)
    observed_summary: np.ndarray
    train_losses: list[float]
    val_losses: list[float]
    n_simulations: int
    seed: int
    provenance: dict[str, Any] = field(default_factory=dict)
    _sample_fn: Callable[[np.ndarray, int, int], np.ndarray] | None = None
    _simulator_fn: Callable[[dict[str, float]], np.ndarray] | None = None

    @property
    def posterior(self) -> np.ndarray:
        return self.samples

    def summary(self, credibility: float = 0.68) -> dict[str, ParameterEstimate]:
        out: dict[str, ParameterEstimate] = {}
        for i, name in enumerate(self.parameter_space.names):
            col = self.samples[:, i]
            lo, hi = credible_interval(col, credibility=credibility, method="eti")
            out[name] = ParameterEstimate(
                name=name,
                mean=float(np.mean(col)),
                median=float(np.median(col)),
                std=float(np.std(col, ddof=1)),
                ci_low=lo,
                ci_high=hi,
                credibility=credibility,
            )
        return out

    def diagnostics(self, *, n_ppc: int = 32, seed: int = 123) -> dict[str, Any]:
        cov = covariance_and_correlation(self.samples, list(self.parameter_space.names))
        diag: dict[str, Any] = {
            "method": self.method,
            "n_simulations": self.n_simulations,
            "n_posterior_samples": int(self.samples.shape[0]),
            "final_train_loss": float(self.train_losses[-1]) if self.train_losses else None,
            "final_val_loss": float(self.val_losses[-1]) if self.val_losses else None,
            "covariance": cov.metrics,
        }
        if self._simulator_fn is not None and n_ppc > 0:
            rng = np.random.default_rng(seed)
            idx = rng.choice(self.samples.shape[0], size=min(n_ppc, self.samples.shape[0]), replace=False)
            preds = []
            for k in idx:
                pdict = {name: float(self.samples[k, j]) for j, name in enumerate(self.parameter_space.names)}
                preds.append(np.asarray(self._simulator_fn(pdict), dtype=np.float64).ravel())
            ppc = posterior_predictive_check(self.observed_summary, np.vstack(preds))
            diag["posterior_predictive_check"] = ppc.metrics
        return diag

    def simulation_based_calibration(self, n_sbc_trials: int = 30, n_posterior_draws: int = 100, seed: int = 777) -> StatisticalResult:
        """Talts et al. (2018) Simulation-Based Calibration rank statistic uniformity check."""
        if self._sample_fn is None or self._simulator_fn is None:
            raise RuntimeError("SBC requires an active posterior sampler and simulator.")
        rng = np.random.default_rng(seed)
        theta_true = self.parameter_space.sample(rng, n_sbc_trials)
        ranks = np.zeros((n_sbc_trials, self.parameter_space.dim), dtype=np.int64)
        for i in range(n_sbc_trials):
            pdict = {name: float(theta_true[i, j]) for j, name in enumerate(self.parameter_space.names)}
            x_sim = np.asarray(self._simulator_fn(pdict), dtype=np.float64).ravel()
            draws = self._sample_fn(x_sim, n_posterior_draws, seed + i + 1)
            for d in range(self.parameter_space.dim):
                ranks[i, d] = int(np.sum(draws[:, d] < theta_true[i, d]))

        from scipy import stats as sp_stats
        ks_pvalues: dict[str, float] = {}
        rank_means: dict[str, float] = {}
        for d, name in enumerate(self.parameter_space.names):
            norm_ranks = ranks[:, d] / float(n_posterior_draws)
            ks_pvalues[name] = float(sp_stats.kstest(norm_ranks, "uniform").pvalue)
            rank_means[name] = float(np.mean(norm_ranks))

        return StatisticalResult(
            analysis_name="simulation_based_calibration",
            metrics={
                "n_trials": n_sbc_trials,
                "n_posterior_draws": n_posterior_draws,
                "ks_pvalues": ks_pvalues,
                "normalized_rank_means": rank_means,
                "ranks": ranks.tolist(),
                "calibrated": all(p > 0.01 for p in ks_pvalues.values()),
            },
            provenance={"method": self.method, "seed": seed},
        )

    def plot(self, save_path: str | Path | None = None, truth: dict[str, float] | None = None):
        from ..visualization.viz import plot_posterior_corner
        return plot_posterior_corner(self, save_path=save_path, truth=truth)


class SBI:
    """PyTorch-backed Simulation-Based Inference engine supporting SNPE, SNLE, and SNRE."""

    def __init__(
        self,
        *,
        simulator: Callable[[dict[str, float]], np.ndarray],
        parameters: dict[str, Prior],
        observations: np.ndarray | ObservationalDataset,
        method: str = "SNPE",
        seed: int = 42,
        cache_dir: str | Path | None = None,
    ) -> None:
        method_u = method.upper()
        if method_u not in ("SNPE", "SNLE", "SNRE"):
            raise ValueError(f"Unsupported SBI method {method!r} (expected 'SNPE', 'SNLE', or 'SNRE')")
        self.simulator = simulator
        self.parameter_space = ParameterSpace(parameters)
        self.method = method_u
        self.seed = int(seed)
        self.cache_dir = Path(cache_dir) if cache_dir else None

        if isinstance(observations, ObservationalDataset):
            if observations.values is None:
                raise ValueError("ObservationalDataset has no in-memory values loaded.")
            self.observed_summary = np.asarray(observations.values, dtype=np.float64).ravel()
            self._obs_provenance = observations.to_provenance_dict()
        else:
            self.observed_summary = np.asarray(observations, dtype=np.float64).ravel()
            self._obs_provenance = {"kind": "array", "shape": list(self.observed_summary.shape)}

    def _simulate_batch(self, n_simulations: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        cache_file = None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(
                json.dumps({"params": self.parameter_space.to_dict(), "n": n_simulations, "seed": self.seed}, sort_keys=True).encode()
            ).hexdigest()[:16]
            cache_file = self.cache_dir / f"sbi_sim_cache_{key}.npz"
            if cache_file.is_file():
                d = np.load(cache_file)
                return d["theta"], d["x"]

        theta = self.parameter_space.sample(rng, n_simulations)
        xs = []
        for i in range(n_simulations):
            pdict = {name: float(theta[i, j]) for j, name in enumerate(self.parameter_space.names)}
            xs.append(np.asarray(self.simulator(pdict), dtype=np.float64).ravel())
        x = np.vstack(xs)
        if cache_file is not None:
            np.savez(cache_file, theta=theta, x=x)
        return theta, x

    def run(
        self,
        *,
        n_simulations: int = 300,
        n_posterior_samples: int = 1000,
        epochs: int = 120,
        batch_size: int = 64,
        lr: float = 3e-3,
        hidden_dim: int = 64,
        n_components: int = 4,
    ) -> PosteriorResult:
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)

        theta_phys, x_raw = self._simulate_batch(n_simulations, rng)
        z_raw = self.parameter_space.to_internal(theta_phys)

        z_std = _Standardizer(z_raw)
        x_std = _Standardizer(x_raw)
        Z = z_std.transform(z_raw)
        X = x_std.transform(x_raw)

        n_val = max(16, int(0.15 * n_simulations))
        perm = rng.permutation(n_simulations)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        Z_tr = torch.tensor(Z[tr_idx], dtype=torch.float32)
        X_tr = torch.tensor(X[tr_idx], dtype=torch.float32)
        Z_val = torch.tensor(Z[val_idx], dtype=torch.float32)
        X_val = torch.tensor(X[val_idx], dtype=torch.float32)

        train_losses: list[float] = []
        val_losses: list[float] = []

        if self.method == "SNPE":
            model = _ConditionalMDN(X.shape[1], Z.shape[1], hidden_dim=hidden_dim, n_components=n_components)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            for _ in range(epochs):
                model.train()
                order = torch.randperm(Z_tr.shape[0])
                ep_loss, n_b = 0.0, 0
                for start in range(0, Z_tr.shape[0], batch_size):
                    idx = order[start : start + batch_size]
                    opt.zero_grad()
                    loss = -model.log_prob(X_tr[idx], Z_tr[idx]).mean()
                    loss.backward()
                    opt.step()
                    ep_loss += float(loss.item()); n_b += 1
                train_losses.append(ep_loss / max(n_b, 1))
                model.eval()
                with torch.no_grad():
                    val_losses.append(float(-model.log_prob(X_val, Z_val).mean().item()))

            def sample_for_obs(x_obs: np.ndarray, n_draws: int, draw_seed: int) -> np.ndarray:
                torch.manual_seed(draw_seed)
                xo = torch.tensor(x_std.transform(x_obs.reshape(1, -1)), dtype=torch.float32)
                accepted = []
                total = 0
                for _ in range(20):
                    cand_std = model.sample(xo, max(n_draws * 2, 256)).numpy()
                    cand_int = z_std.inverse(cand_std)
                    mask = self.parameter_space.in_support_internal(cand_int)
                    if np.any(mask):
                        accepted.append(cand_int[mask])
                        total += int(np.sum(mask))
                        if total >= n_draws:
                            break
                if not accepted:
                    cand_int = z_std.inverse(model.sample(xo, n_draws).numpy())
                else:
                    cand_int = np.vstack(accepted)[:n_draws]
                return self.parameter_space.from_internal(cand_int)

        elif self.method == "SNLE":
            model = _ConditionalMDN(Z.shape[1], X.shape[1], hidden_dim=hidden_dim, n_components=n_components)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            for _ in range(epochs):
                model.train()
                order = torch.randperm(Z_tr.shape[0])
                ep_loss, n_b = 0.0, 0
                for start in range(0, Z_tr.shape[0], batch_size):
                    idx = order[start : start + batch_size]
                    opt.zero_grad()
                    loss = -model.log_prob(Z_tr[idx], X_tr[idx]).mean()
                    loss.backward()
                    opt.step()
                    ep_loss += float(loss.item()); n_b += 1
                train_losses.append(ep_loss / max(n_b, 1))
                model.eval()
                with torch.no_grad():
                    val_losses.append(float(-model.log_prob(Z_val, X_val).mean().item()))

            def sample_for_obs(x_obs: np.ndarray, n_draws: int, draw_seed: int) -> np.ndarray:
                srng = np.random.default_rng(draw_seed)
                n_pool = max(n_draws * 8, 4096)
                pool_phys = self.parameter_space.sample(srng, n_pool)
                pool_int = self.parameter_space.to_internal(pool_phys)
                pool_z = torch.tensor(z_std.transform(pool_int), dtype=torch.float32)
                xo = torch.tensor(np.repeat(x_std.transform(x_obs.reshape(1, -1)), n_pool, axis=0), dtype=torch.float32)
                model.eval()
                with torch.no_grad():
                    log_lik = model.log_prob(pool_z, xo).numpy()
                lw = log_lik - np.max(log_lik)
                w = np.exp(lw); w /= np.sum(w)
                chosen = srng.choice(n_pool, size=n_draws, replace=True, p=w)
                return pool_phys[chosen]

        else:  # SNRE
            model = _RatioClassifier(Z.shape[1], X.shape[1], hidden_dim=hidden_dim)
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            bce = nn.BCEWithLogitsLoss()
            for _ in range(epochs):
                model.train()
                order = torch.randperm(Z_tr.shape[0])
                ep_loss, n_b = 0.0, 0
                for start in range(0, Z_tr.shape[0], batch_size):
                    idx = order[start : start + batch_size]
                    zb, xb = Z_tr[idx], X_tr[idx]
                    shuf = torch.randperm(zb.shape[0])
                    opt.zero_grad()
                    logits_pos = model(zb, xb)
                    logits_neg = model(zb[shuf], xb)
                    loss = 0.5 * (bce(logits_pos, torch.ones_like(logits_pos)) + bce(logits_neg, torch.zeros_like(logits_neg)))
                    loss.backward()
                    opt.step()
                    ep_loss += float(loss.item()); n_b += 1
                train_losses.append(ep_loss / max(n_b, 1))
                model.eval()
                with torch.no_grad():
                    shuf_v = torch.randperm(Z_val.shape[0])
                    lp_v = model(Z_val, X_val)
                    ln_v = model(Z_val[shuf_v], X_val)
                    val_losses.append(float(0.5 * (bce(lp_v, torch.ones_like(lp_v)) + bce(ln_v, torch.zeros_like(ln_v))).item()))

            def sample_for_obs(x_obs: np.ndarray, n_draws: int, draw_seed: int) -> np.ndarray:
                srng = np.random.default_rng(draw_seed)
                n_pool = max(n_draws * 8, 4096)
                pool_phys = self.parameter_space.sample(srng, n_pool)
                pool_int = self.parameter_space.to_internal(pool_phys)
                pool_z = torch.tensor(z_std.transform(pool_int), dtype=torch.float32)
                xo = torch.tensor(np.repeat(x_std.transform(x_obs.reshape(1, -1)), n_pool, axis=0), dtype=torch.float32)
                model.eval()
                with torch.no_grad():
                    log_ratio = model(pool_z, xo).numpy()
                lw = log_ratio - np.max(log_ratio)
                w = np.exp(lw); w /= np.sum(w)
                chosen = srng.choice(n_pool, size=n_draws, replace=True, p=w)
                return pool_phys[chosen]

        post_samples = sample_for_obs(self.observed_summary, n_posterior_samples, self.seed + 1)
        post_internal = self.parameter_space.to_internal(post_samples)

        return PosteriorResult(
            method=self.method,
            parameter_space=self.parameter_space,
            samples=post_samples,
            samples_internal=post_internal,
            observed_summary=self.observed_summary.copy(),
            train_losses=train_losses,
            val_losses=val_losses,
            n_simulations=n_simulations,
            seed=self.seed,
            provenance={
                "method": self.method,
                "parameters": self.parameter_space.to_dict(),
                "observations": self._obs_provenance,
                "torch_version": torch.__version__,
                "n_simulations": n_simulations,
                "epochs": epochs,
                "seed": self.seed,
            },
            _sample_fn=sample_for_obs,
            _simulator_fn=self.simulator,
        )
