from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

from .backends import Backend
from .models import TheorySpec


@dataclass(frozen=True)
class ResolvedConfiguration:
    experiment_name: str
    theory: TheorySpec
    grid: tuple[int, int, int]
    box_length: float
    dt: float
    steps: int
    seed: int
    diagnostic_every: int
    checkpoint_every: int
    backend: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def spacing(self) -> tuple[float, float, float]:
        return tuple(self.box_length / float(n) for n in self.grid)

    @property
    def fingerprint(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "theory": self.theory.to_dict(),
            "grid": list(self.grid),
            "box_length": self.box_length,
            "dt": self.dt,
            "steps": self.steps,
            "seed": self.seed,
            "diagnostic_every": self.diagnostic_every,
            "checkpoint_every": self.checkpoint_every,
            "backend": self.backend,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ValidationIssue:
    severity: str  # "error" | "warning"
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    issues: tuple[ValidationIssue, ...]

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "errors": [{"code": e.code, "message": e.message} for e in self.errors],
            "warnings": [{"code": w.code, "message": w.message} for w in self.warnings],
        }


@dataclass(frozen=True)
class ExecutionPlan:
    fingerprint: str
    backend_name: str
    stages: tuple[str, ...]
    dependencies: dict[str, list[str]]
    required_ghost_width: int
    total_lattice_sites: int
    estimated_memory_bytes: int
    cfl_number: float
    prerequisites: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "fingerprint": self.fingerprint,
            "backend_name": self.backend_name,
            "stages": list(self.stages),
            "dependencies": self.dependencies,
            "required_ghost_width": self.required_ghost_width,
            "total_lattice_sites": self.total_lattice_sites,
            "estimated_memory_bytes": self.estimated_memory_bytes,
            "cfl_number": self.cfl_number,
            "prerequisites": list(self.prerequisites),
        }


def validate_configuration(cfg: ResolvedConfiguration, backend: Backend) -> ValidationReport:
    issues: list[ValidationIssue] = []
    caps = backend.capabilities()
    if not caps.available:
        issues.append(ValidationIssue("error", "BACKEND_UNAVAILABLE", f"Backend '{caps.name}' is not available: {caps.device_description}"))

    for axis, n in enumerate(cfg.grid):
        if n < 4:
            issues.append(ValidationIssue("error", "GRID_TOO_SMALL", f"Grid axis {axis} has {n} < 4 nodes."))
        if (n & (n - 1)) != 0:
            issues.append(ValidationIssue("warning", "NON_POWER_OF_TWO", f"Grid axis {axis}={n} is not a power of 2; built-in radix-2 FFT diagnostics require power-of-2 extents."))

    if cfg.box_length <= 0.0 or not math.isfinite(cfg.box_length):
        issues.append(ValidationIssue("error", "INVALID_BOX_LENGTH", "box_length must be positive and finite."))
    if cfg.dt <= 0.0 or not math.isfinite(cfg.dt):
        issues.append(ValidationIssue("error", "INVALID_DT", "dt must be positive and finite."))
    if cfg.steps < 0:
        issues.append(ValidationIssue("error", "INVALID_STEPS", "steps must be >= 0."))

    dx_min = min(cfg.spacing)
    cfl = cfg.dt * math.sqrt(3.0) / dx_min if dx_min > 0 else float("inf")
    if cfl >= 1.0:
        issues.append(ValidationIssue("error", "CFL_VIOLATION", f"Courant number {cfl:.3f} >= 1.0 (dt={cfg.dt}, dx_min={dx_min:.3f})."))
    elif cfl > 0.5:
        issues.append(ValidationIssue("warning", "CFL_HIGH", f"Courant number {cfl:.3f} > 0.5; consider reducing dt for symplectic stability."))

    return ValidationReport(valid=not any(i.severity == "error" for i in issues), issues=tuple(issues))


def build_execution_plan(cfg: ResolvedConfiguration, backend: Backend) -> ExecutionPlan:
    nx, ny, nz = cfg.grid
    sites = nx * ny * nz
    # Scalar fields (8 B/site) + SymTensor3 GW fields (2 * 6 * 8 = 96 B/site)
    scalar_count = sum(len(fs) for sec, fs in cfg.theory.sectors.items() if sec != "gw")
    bytes_per_site = scalar_count * 8 + (96 if "gw" in cfg.theory.sectors else 0)
    est_bytes = sites * bytes_per_site
    dx_min = min(cfg.spacing)
    cfl = cfg.dt * math.sqrt(3.0) / dx_min
    stages = ("initialize", "evolve", "diagnostics")
    deps = {
        "initialize": [],
        "evolve": ["initialize"],
        "diagnostics": ["evolve"],
    }
    prereqs = (
        f"native extension kosmic._native ({backend.capabilities().device_description})",
        "periodic 3D uniform lattice",
    )
    return ExecutionPlan(
        fingerprint=cfg.fingerprint,
        backend_name=backend.name,
        stages=stages,
        dependencies=deps,
        required_ghost_width=1,
        total_lattice_sites=sites,
        estimated_memory_bytes=est_bytes,
        cfl_number=cfl,
        prerequisites=prereqs,
    )
