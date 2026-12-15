from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..io.gateway import Dataset, MeasurementFrame


@dataclass(frozen=True)
class MeasurementSpec:
    name: str
    fn: Callable[[MeasurementFrame], dict[str, Any]]
    stride: int = 1
    needs: tuple[str, ...] = ()

    def __call__(self, frame: MeasurementFrame) -> dict[str, Any]:
        return self.fn(frame)


def measurement(name: str | None = None, stride: int = 1, needs: list[str] | tuple[str, ...] = ()):
    def decorator(fn: Callable[[MeasurementFrame], dict[str, Any]]) -> MeasurementSpec:
        return MeasurementSpec(name=name or fn.__name__, fn=fn, stride=stride, needs=tuple(needs))
    return decorator


def run_measurements(dataset: Dataset, measurements: list[MeasurementSpec]) -> dict[str, list[dict[str, Any]]]:
    results: dict[str, list[dict[str, Any]]] = {m.name: [] for m in measurements}
    for idx, step in enumerate(dataset.steps()):
        frame = dataset.frame(step)
        for m in measurements:
            if idx % max(m.stride, 1) == 0:
                results[m.name].append(m(frame))
    return results


def radial_power_spectrum(field: np.ndarray, box: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(field, dtype=np.float64)
    fluct = arr - np.mean(arr)
    fk = np.fft.fftn(fluct)
    pk_grid = (np.abs(fk) ** 2) / float(arr.size ** 2)
    ks = [2.0 * np.pi * np.fft.fftfreq(n, d=L / n) for n, L in zip(arr.shape, box)]
    mesh = np.meshgrid(*ks, indexing="ij")
    kmag = np.sqrt(sum(k**2 for k in mesh)).ravel()
    p_flat = pk_grid.ravel()
    k_max = float(kmag.max())
    n_bins = max(min(arr.shape) // 2, 1)
    edges = np.linspace(0.0, k_max, n_bins + 1)
    bin_idx = np.clip(np.digitize(kmag, edges) - 1, 0, n_bins - 1)
    sums = np.bincount(bin_idx, weights=p_flat, minlength=n_bins)
    counts = np.bincount(bin_idx, minlength=n_bins)
    k_centers = 0.5 * (edges[:-1] + edges[1:])
    p_avg = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return k_centers, p_avg
