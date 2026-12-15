from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np


class DatasetKind(str, Enum):
    REAL = "real"
    SYNTHETIC = "synthetic"
    MOCK = "mock"


@dataclass(frozen=True)
class Citation:
    title: str
    authors: str
    year: int
    doi: str = ""
    url: str = ""


@dataclass(frozen=True)
class ObservationalDataset:
    """Standardized observational dataset handle with strict REAL/SYNTHETIC/MOCK separation."""

    dataset_id: str
    observatory: str
    domain: str  # "gravitational_waves", "pulsar_timing", "cmb", "lss", "hep"
    kind: DatasetKind
    version: str
    schema: str
    frequency_or_axis: np.ndarray | None
    values: np.ndarray | None
    sigma: np.ndarray | None
    units: dict[str, str]
    citation: Citation | None = None
    external_path: Path | None = None
    sha256: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_lazy_external(self) -> bool:
        return self.external_path is not None and self.values is None

    def to_provenance_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "observatory": self.observatory,
            "domain": self.domain,
            "kind": self.kind.value,
            "version": self.version,
            "schema": self.schema,
            "units": dict(self.units),
            "external_path": str(self.external_path) if self.external_path else None,
            "sha256": self.sha256,
            "citation": (
                {"title": self.citation.title, "authors": self.citation.authors, "year": self.citation.year, "doi": self.citation.doi}
                if self.citation
                else None
            ),
            "metadata": dict(self.metadata),
        }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class DatasetRegistry:
    """Offline-capable registry for real, synthetic, and mock observational datasets."""

    def __init__(self) -> None:
        self._datasets: dict[str, ObservationalDataset] = {}

    def register(self, dataset: ObservationalDataset) -> None:
        self._datasets[dataset.dataset_id] = dataset

    def register_external_file(
        self,
        *,
        dataset_id: str,
        observatory: str,
        domain: str,
        kind: DatasetKind,
        version: str,
        schema: str,
        path: str | Path,
        units: dict[str, str],
        citation: Citation | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ObservationalDataset:
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"External dataset file not found: {p}")
        ds = ObservationalDataset(
            dataset_id=dataset_id,
            observatory=observatory,
            domain=domain,
            kind=kind,
            version=version,
            schema=schema,
            frequency_or_axis=None,
            values=None,
            sigma=None,
            units=units,
            citation=citation,
            external_path=p,
            sha256=_file_sha256(p),
            metadata=dict(metadata or {}),
        )
        self.register(ds)
        return ds

    def get(self, dataset_id: str) -> ObservationalDataset:
        if dataset_id not in self._datasets:
            raise KeyError(f"Dataset {dataset_id!r} is not registered. Available: {sorted(self._datasets)}")
        return self._datasets[dataset_id]

    def list(self, *, domain: str | None = None, kind: DatasetKind | None = None) -> list[str]:
        out = []
        for did, ds in sorted(self._datasets.items()):
            if domain is not None and ds.domain != domain:
                continue
            if kind is not None and ds.kind != kind:
                continue
            out.append(did)
        return out


GLOBAL_REGISTRY = DatasetRegistry()
