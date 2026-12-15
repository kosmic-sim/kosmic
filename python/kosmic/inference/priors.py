from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Prior:
    """1D continuous prior distribution with exact sampling, log_prob, and unconstrained transform."""

    kind: str  # "uniform" | "log_uniform" | "normal"
    low: float = 0.0
    high: float = 1.0
    mean: float = 0.0
    std: float = 1.0

    @classmethod
    def uniform(cls, low: float, high: float) -> Prior:
        if not (high > low):
            raise ValueError("uniform prior requires high > low")
        return cls(kind="uniform", low=float(low), high=float(high))

    @classmethod
    def log_uniform(cls, low: float, high: float) -> Prior:
        if not (low > 0.0 and high > low):
            raise ValueError("log_uniform prior requires 0 < low < high")
        return cls(kind="log_uniform", low=float(low), high=float(high))

    @classmethod
    def normal(cls, mean: float, std: float) -> Prior:
        if not (std > 0.0):
            raise ValueError("normal prior requires std > 0")
        return cls(kind="normal", mean=float(mean), std=float(std))

    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray:
        if self.kind == "uniform":
            return rng.uniform(self.low, self.high, size=size)
        if self.kind == "log_uniform":
            return 10.0 ** rng.uniform(math.log10(self.low), math.log10(self.high), size=size)
        if self.kind == "normal":
            return rng.normal(self.mean, self.std, size=size)
        raise ValueError(f"Unknown prior kind: {self.kind}")

    def to_internal(self, theta: np.ndarray) -> np.ndarray:
        """Map physical parameter into training space (log10 for log_uniform)."""
        arr = np.asarray(theta, dtype=np.float64)
        if self.kind == "log_uniform":
            return np.log10(np.maximum(arr, 1e-300))
        return arr

    def from_internal(self, z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        if self.kind == "log_uniform":
            return 10.0 ** arr
        return arr

    def in_support_internal(self, z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        if self.kind == "uniform":
            return (arr >= self.low) & (arr <= self.high)
        if self.kind == "log_uniform":
            return (arr >= math.log10(self.low)) & (arr <= math.log10(self.high))
        return np.ones_like(arr, dtype=bool)

    def log_prob_internal(self, z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        if self.kind == "uniform":
            lp = np.full_like(arr, -math.log(self.high - self.low))
            return np.where(self.in_support_internal(arr), lp, -np.inf)
        if self.kind == "log_uniform":
            span = math.log10(self.high) - math.log10(self.low)
            lp = np.full_like(arr, -math.log(span))
            return np.where(self.in_support_internal(arr), lp, -np.inf)
        if self.kind == "normal":
            return -0.5 * ((arr - self.mean) / self.std) ** 2 - math.log(self.std * math.sqrt(2.0 * math.pi))
        raise ValueError(f"Unknown prior kind: {self.kind}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "low": self.low, "high": self.high, "mean": self.mean, "std": self.std}


class ParameterSpace:
    def __init__(self, priors: dict[str, Prior]) -> None:
        if not priors:
            raise ValueError("ParameterSpace requires at least one parameter.")
        self.names: tuple[str, ...] = tuple(priors.keys())
        self.priors: dict[str, Prior] = dict(priors)

    @property
    def dim(self) -> int:
        return len(self.names)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        cols = [self.priors[name].sample(rng, n) for name in self.names]
        return np.column_stack(cols)

    def to_internal(self, theta: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        cols = [self.priors[name].to_internal(arr[:, i]) for i, name in enumerate(self.names)]
        return np.column_stack(cols)

    def from_internal(self, z: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(z, dtype=np.float64))
        cols = [self.priors[name].from_internal(arr[:, i]) for i, name in enumerate(self.names)]
        return np.column_stack(cols)

    def in_support_internal(self, z: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(z, dtype=np.float64))
        mask = np.ones(arr.shape[0], dtype=bool)
        for i, name in enumerate(self.names):
            mask &= self.priors[name].in_support_internal(arr[:, i])
        return mask

    def log_prob_internal(self, z: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(z, dtype=np.float64))
        lp = np.zeros(arr.shape[0], dtype=np.float64)
        for i, name in enumerate(self.names):
            lp += self.priors[name].log_prob_internal(arr[:, i])
        return lp

    def to_dict(self) -> dict[str, Any]:
        return {name: self.priors[name].to_dict() for name in self.names}
