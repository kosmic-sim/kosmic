from __future__ import annotations

from pathlib import Path
from typing import Any

from .backends import Backend, Serial
from .configuration import (
    ExecutionPlan,
    ResolvedConfiguration,
    ValidationReport,
    build_execution_plan,
    validate_configuration,
)
from .events import EventBus
from .execution import InProcessEngine, RunHandle
from .models import TheorySpec


class Experiment:
    """High-level scientific experiment interface separating configuration, validation, planning, and execution."""

    def __init__(
        self,
        name: str,
        theory: TheorySpec,
        backend: Backend | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.theory = theory
        self.backend: Backend = backend or Serial()
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._grid: tuple[int, int, int] = (16, 16, 16)
        self._box_length: float = 16.0
        self._dt: float = 0.05
        self._steps: int = 20
        self._seed: int = 42
        self._diagnostic_every: int = 5
        self._checkpoint_every: int = 0
        self.event_bus = EventBus()

    def configure(
        self,
        *,
        grid: tuple[int, int, int] | None = None,
        box_length: float | None = None,
        dt: float | None = None,
        steps: int | None = None,
        seed: int | None = None,
        diagnostic_every: int | None = None,
        checkpoint_every: int | None = None,
    ) -> Experiment:
        if grid is not None:
            self._grid = (int(grid[0]), int(grid[1]), int(grid[2]))
        if box_length is not None:
            self._box_length = float(box_length)
        if dt is not None:
            self._dt = float(dt)
        if steps is not None:
            self._steps = int(steps)
        if seed is not None:
            self._seed = int(seed)
        if diagnostic_every is not None:
            self._diagnostic_every = int(diagnostic_every)
        if checkpoint_every is not None:
            self._checkpoint_every = int(checkpoint_every)
        return self

    def inspect(self) -> ResolvedConfiguration:
        return ResolvedConfiguration(
            experiment_name=self.name,
            theory=self.theory,
            grid=self._grid,
            box_length=self._box_length,
            dt=self._dt,
            steps=self._steps,
            seed=self._seed,
            diagnostic_every=self._diagnostic_every,
            checkpoint_every=self._checkpoint_every,
            backend=self.backend.to_dict(),
            metadata=dict(self.metadata),
        )

    def validate(self) -> ValidationReport:
        return validate_configuration(self.inspect(), self.backend)

    def plan(self) -> ExecutionPlan:
        return build_execution_plan(self.inspect(), self.backend)

    def run(self, *, archive_path: str | Path | None = None) -> RunHandle:
        cfg = self.inspect()
        rep = validate_configuration(cfg, self.backend)
        if not rep.valid:
            msg = "; ".join(f"[{e.code}] {e.message}" for e in rep.errors)
            raise ValueError(f"Experiment validation failed: {msg}")
        plan = build_execution_plan(cfg, self.backend)
        return InProcessEngine.run(cfg, plan, self.backend, event_bus=self.event_bus, archive_path=archive_path)

    def submit(self, *, archive_path: str | Path | None = None) -> RunHandle:
        cfg = self.inspect()
        rep = validate_configuration(cfg, self.backend)
        if not rep.valid:
            msg = "; ".join(f"[{e.code}] {e.message}" for e in rep.errors)
            raise ValueError(f"Experiment validation failed: {msg}")
        plan = build_execution_plan(cfg, self.backend)
        return InProcessEngine.submit(cfg, plan, self.backend, event_bus=self.event_bus, archive_path=archive_path)
