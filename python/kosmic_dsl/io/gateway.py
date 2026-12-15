from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class DataGateway(Protocol):
    @classmethod
    def probe(cls, uri: str | Path) -> bool: ...
    def metadata(self) -> dict[str, Any]: ...
    def steps(self) -> list[int]: ...
    def clock(self, step: int) -> dict[str, float]: ...
    def field(self, step: int, sector: str, name: str) -> np.ndarray: ...
    def close(self) -> None: ...


_GATEWAY_REGISTRY: dict[str, type[DataGateway]] = {}


def register_gateway(name: str):
    def decorator(cls: type[DataGateway]) -> type[DataGateway]:
        _GATEWAY_REGISTRY[name] = cls
        return cls
    return decorator


@dataclass
class MeasurementFrame:
    step: int
    clock: dict[str, float]
    meta: dict[str, Any]
    _gateway: DataGateway

    def __getitem__(self, key: str) -> np.ndarray:
        if "." not in key:
            raise KeyError("Field key must be formatted as 'sector.field'")
        sector, name = key.split(".", 1)
        return self._gateway.field(self.step, sector, name)

    @property
    def box(self) -> tuple[float, ...]:
        return tuple(float(x) for x in self.meta.get("box", ()))


class Dataset:
    def __init__(self, gateway: DataGateway) -> None:
        self._gateway = gateway
        self.meta = gateway.metadata()

    def steps(self) -> list[int]: return self._gateway.steps()

    def frame(self, step: int) -> MeasurementFrame:
        return MeasurementFrame(step, self._gateway.clock(step), self.meta, self._gateway)

    def __enter__(self) -> Dataset: return self
    def __exit__(self, *args: Any) -> None: self._gateway.close()


@register_gateway("directory_npy")
class DirectoryNpyGateway:
    def __init__(self, uri: str | Path) -> None:
        self.root = Path(uri)
        self._meta = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))

    @classmethod
    def probe(cls, uri: str | Path) -> bool:
        p = Path(uri)
        return p.is_dir() and (p / "manifest.json").is_file()

    def metadata(self) -> dict[str, Any]: return dict(self._meta)
    def steps(self) -> list[int]: return [int(s["step"]) for s in self._meta.get("snapshots", [])]
    def clock(self, step: int) -> dict[str, float]:
        for s in self._meta.get("snapshots", []):
            if int(s["step"]) == step:
                return {k: float(v) for k, v in s.get("clock", {}).items()}
        raise KeyError(f"Unknown step {step}")
    def field(self, step: int, sector: str, name: str) -> np.ndarray:
        return np.load(self.root / f"step_{step:06d}" / f"{sector}.{name}.npy")
    def close(self) -> None: pass


def open_data(uri: str | Path, format: str = "auto") -> Dataset:
    if format != "auto":
        if format not in _GATEWAY_REGISTRY:
            raise ValueError(f"Unknown DataGateway format {format!r}")
        return Dataset(_GATEWAY_REGISTRY[format](uri))
    for cls in _GATEWAY_REGISTRY.values():
        if cls.probe(uri):
            return Dataset(cls(uri))
    raise ValueError(f"No registered DataGateway could open {uri!r}")
