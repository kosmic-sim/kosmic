from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from .context import KernelContext
from .expr import ScalarLike
from .laws import BackgroundSpec, EvolverSpec, MinkowskiBackground
from .model import DomainSpec, Sector, SpacetimeSpec, UniformGridSpec
from .types import BoundaryPolicy, MetricSignature, ViolationAction, normalize_signature, normalize_violation_action

KernelFn = Callable[[KernelContext], ScalarLike]


@dataclass(frozen=True)
class InitialClock:
    t: float = 0.0
    a: float = 1.0
    a_dot: float = 0.0


@dataclass(frozen=True)
class FieldAssignment:
    sector: str
    field: str
    value: KernelFn | ScalarLike


@dataclass(frozen=True)
class FieldInitializer:
    name: str
    assignments: tuple[FieldAssignment, ...] = ()

    def set(self, sector: str, field: str, value: KernelFn | ScalarLike) -> FieldInitializer:
        return replace(self, assignments=self.assignments + (FieldAssignment(sector, field, value),))


InitializerSpec = InitialClock | FieldInitializer


@dataclass(frozen=True)
class FixedLattice: pass
@dataclass(frozen=True)
class TimeLimit: t_end: float
@dataclass(frozen=True)
class ScaleFactorLimit: a_end: float
@dataclass(frozen=True)
class StepLimit: steps: int
@dataclass(frozen=True)
class AnyOfLimit: limits: tuple[StageLimitSpec, ...]
@dataclass(frozen=True)
class PredicateLimit: name: str; predicate: KernelFn

StageLimitSpec = TimeLimit | ScaleFactorLimit | StepLimit | AnyOfLimit | PredicateLimit


@dataclass(frozen=True)
class FixedTimestep: dt: float
@dataclass(frozen=True)
class AdaptiveTimestep: name: str; dt_expr: KernelFn

TimestepSpec = FixedTimestep | AdaptiveTimestep


@dataclass(frozen=True)
class Constraint:
    name: str
    tolerance: float = 0.0
    every: int = 1
    on_violation: ViolationAction = ViolationAction.WARN
    residual_fn: KernelFn | None = None

    def __post_init__(self) -> None:
        if isinstance(self.on_violation, str):
            object.__setattr__(self, "on_violation", normalize_violation_action(self.on_violation))

    def residual(self, fn: KernelFn) -> Constraint:
        return replace(self, residual_fn=fn)


@dataclass(frozen=True)
class Stage:
    name: str
    stage_evolver: EvolverSpec | None = None
    lattice_strategy: FixedLattice = FixedLattice()
    stage_limit: StageLimitSpec | None = None
    stage_timestep: TimestepSpec | None = None
    constraints: tuple[Constraint, ...] = ()
    active_sectors: tuple[str, ...] | None = None

    def evolver(self, ev: EvolverSpec) -> Stage: return replace(self, stage_evolver=ev)
    def limit(self, lim: StageLimitSpec) -> Stage: return replace(self, stage_limit=lim)
    def timestep(self, ts: TimestepSpec) -> Stage: return replace(self, stage_timestep=ts)
    def sectors(self, *names: str) -> Stage: return replace(self, active_sectors=tuple(names))
    def add_constraint(self, c: Constraint) -> Stage: return replace(self, constraints=self.constraints + (c,))


@dataclass(frozen=True)
class PassThrough: pass


@dataclass(frozen=True)
class CustomTransition:
    name: str
    assignments: tuple[FieldAssignment, ...] = ()
    def set(self, sector: str, field: str, value: KernelFn | ScalarLike) -> CustomTransition:
        return replace(self, assignments=self.assignments + (FieldAssignment(sector, field, value),))


TransitionSpec = PassThrough | CustomTransition


@dataclass(frozen=True)
class Simulation:
    name: str
    spacetime_spec: SpacetimeSpec = SpacetimeSpec()
    domain_spec: DomainSpec | None = None
    grid_spec: UniformGridSpec | None = None
    sectors: tuple[Sector, ...] = ()
    default_background: BackgroundSpec = MinkowskiBackground()
    initializers: tuple[InitializerSpec, ...] = ()
    stages: tuple[Stage, ...] = ()
    transitions: tuple[TransitionSpec, ...] = ()

    def spacetime(self, dim: int, signature: MetricSignature | str = MetricSignature.MOSTLY_PLUS) -> Simulation:
        return replace(self, spacetime_spec=SpacetimeSpec(dim=dim, signature=normalize_signature(signature)))

    def domain(
        self,
        lower: tuple[float, ...],
        upper: tuple[float, ...],
        periodic: tuple[bool, ...] | bool = True,
        boundaries: tuple[tuple[BoundaryPolicy, BoundaryPolicy], ...] | BoundaryPolicy | None = None,
    ) -> Simulation:
        per = tuple(periodic for _ in lower) if isinstance(periodic, bool) else tuple(periodic)
        bnds = tuple((boundaries, boundaries) for _ in lower) if isinstance(boundaries, BoundaryPolicy) else boundaries
        return replace(self, domain_spec=DomainSpec(tuple(lower), tuple(upper), per, bnds))

    def periodic_box(
        self,
        length: float,
        extents: tuple[int, ...],
        process_grid: tuple[int, ...] | None = None,
        ghost_width: tuple[int, ...] | None = None,
    ) -> Simulation:
        d = self.spacetime_spec.dim
        dom = DomainSpec(tuple(0.0 for _ in range(d)), tuple(float(length) for _ in range(d)), tuple(True for _ in range(d)), None)
        return replace(self, domain_spec=dom, grid_spec=UniformGridSpec(tuple(extents), process_grid, ghost_width))

    def grid(
        self,
        extents: tuple[int, ...],
        process_grid: tuple[int, ...] | None = None,
        ghost_width: tuple[int, ...] | None = None,
    ) -> Simulation:
        return replace(self, grid_spec=UniformGridSpec(tuple(extents), process_grid, ghost_width))

    def add_sector(self, sector: Sector) -> Simulation: return replace(self, sectors=self.sectors + (sector,))
    def add_background(self, bg: BackgroundSpec) -> Simulation: return replace(self, default_background=bg)
    def add_initializer(self, init: InitializerSpec) -> Simulation: return replace(self, initializers=self.initializers + (init,))
    def add_stage(self, stage: Stage) -> Simulation: return replace(self, stages=self.stages + (stage,))
    def add_transition(self, transition: TransitionSpec) -> Simulation: return replace(self, transitions=self.transitions + (transition,))

    def validate(self) -> "ValidatedSimulation":
        from .validate import validate_simulation
        return validate_simulation(self)

    def emit_headers(self, output_dir: str | Path) -> Path:
        from ..codegen.bundle import emit_plugin_headers
        return emit_plugin_headers(self, output_dir)
