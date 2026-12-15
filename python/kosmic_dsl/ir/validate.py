from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .context import KernelContext
from .expr import Expr, ensure_expr
from .laws import (
    ButcherEvolver, HamiltonianLaw, LowStorage2NEvolver, RateLaw,
    ResolvedLawTerm, SelfConsistentBackground, SplittingEvolver, StdlibFixedFlrwBackground,
)
from .model import Sector
from .stages import Constraint, Simulation, Stage
from .types import BoundaryKind, ExprType, FieldRead, LatticePlacement, StencilKind, WriteKind

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class DslValidationError(ValueError):
    """Raised when a Simulation violates a kosmic::core compile-time or setup invariant."""


@dataclass(frozen=True)
class ValidatedConstraint:
    spec: Constraint
    expr: Expr
    reads: tuple[FieldRead, ...]


@dataclass(frozen=True)
class ValidatedStage:
    spec: Stage
    sector_names: tuple[str, ...]
    law_terms: tuple[ResolvedLawTerm, ...]
    constraints: tuple[ValidatedConstraint, ...]
    max_radius: int


@dataclass(frozen=True)
class ValidatedSimulation:
    sim: Simulation
    sector_map: dict[str, Sector]
    stages: tuple[ValidatedStage, ...]
    required_ghost_width: int
    stdlib_modules: tuple[str, ...]
    stdlib_headers: tuple[str, ...]


def _check_ident(name: str, kind: str) -> None:
    if not name or not _IDENT_RE.match(name):
        raise DslValidationError(f"Invalid {kind} identifier {name!r}")


def validate_simulation(sim: Simulation) -> ValidatedSimulation:
    _check_ident(sim.name, "simulation")
    dim = sim.spacetime_spec.dim
    if dim < 1:
        raise DslValidationError("Spacetime: spatial dimension must be >= 1")
    if sim.domain_spec is None or sim.grid_spec is None:
        raise DslValidationError("Simulation requires both domain and grid")

    dom, grid = sim.domain_spec, sim.grid_spec
    if len(dom.lower) != dim or len(dom.upper) != dim or len(dom.periodic) != dim:
        raise DslValidationError(f"CoordinateDomain dimensions must match dim={dim}")
    for a in range(dim):
        if not (math.isfinite(dom.lower[a]) and math.isfinite(dom.upper[a])) or not (dom.upper[a] > dom.lower[a]):
            raise DslValidationError(f"CoordinateDomain: invalid bounds on axis {a}")
        if not dom.periodic[a]:
            if dom.boundaries is None or dom.boundaries[a][0].kind == BoundaryKind.UNSPECIFIED or dom.boundaries[a][1].kind == BoundaryKind.UNSPECIFIED:
                raise DslValidationError(f"Bounded axis {a} requires explicit BoundaryPolicy on both faces")

    if len(grid.extents) != dim:
        raise DslValidationError(f"UniformParameters: extents length != dim={dim}")
    for a in range(dim):
        if grid.extents[a] < (1 if dom.periodic[a] else 2):
            raise DslValidationError(f"UniformLattice: axis {a} too few nodes")

    if not sim.sectors:
        raise DslValidationError("Simulation must define at least one Sector")

    stdlib_modules: set[str] = set()
    stdlib_headers: set[str] = set()
    sector_map: dict[str, Sector] = {}

    for sec in sim.sectors:
        _check_ident(sec.name, "sector")
        if sec.name in sector_map:
            raise DslValidationError(f"Duplicate sector name {sec.name!r}")
        if not sec.fields:
            raise DslValidationError(f"Sector {sec.name!r} has no fields")
        fmap = {}
        for f in sec.fields:
            _check_ident(f.name, "field")
            if f.name in fmap:
                raise DslValidationError(f"Duplicate field {f.name!r} in sector {sec.name!r}")
            fmap[f.name] = f
            if f.stdlib_module: stdlib_modules.add(f.stdlib_module)
            if f.stdlib_header: stdlib_headers.add(f.stdlib_header)

        used: set[str] = set()
        for c in sec.conjugates:
            if c.coordinate not in fmap or c.momentum not in fmap:
                raise DslValidationError(f"Sector {sec.name!r}: conjugate pair not in FieldSet")
            if fmap[c.coordinate].placement != fmap[c.momentum].placement:
                raise DslValidationError(f"Conjugate<{c.coordinate}, {c.momentum}>: placement mismatch")
            if c.coordinate in used or c.momentum in used or c.coordinate == c.momentum:
                raise DslValidationError(f"Sector {sec.name!r}: field appears in > 1 conjugate pair")
            used.add(c.coordinate); used.add(c.momentum)
        sector_map[sec.name] = sec

    if not sim.stages:
        raise DslValidationError("SimulationSpec: at least one stage is required")
    if len(sim.transitions) not in (0, len(sim.stages) - 1):
        raise DslValidationError("SimulationSpec: transitions count must equal stages - 1")

    def _validate_bg(bg, stage_sectors: dict[str, Sector]) -> None:
        if isinstance(bg, SelfConsistentBackground):
            if bg.sector not in stage_sectors:
                raise DslValidationError(f"SelfConsistentBackground: unknown sector {bg.sector!r}")
            fmap = stage_sectors[bg.sector].field_map()
            for fn in (bg.a_field, bg.a_dot_field):
                if fn not in fmap or fmap[fn].placement != LatticePlacement.HOMOGENEOUS:
                    raise DslValidationError(f"SelfConsistentBackground: {bg.sector}.{fn} must be a HOMOGENEOUS field")
        elif isinstance(bg, StdlibFixedFlrwBackground):
            if bg.mode not in ("radiation", "matter", "de_sitter"):
                raise DslValidationError(f"FixedFlrwBackground: unknown mode {bg.mode!r}")
            if bg.time_coord not in ("COSMIC", "CONFORMAL"):
                raise DslValidationError(f"FixedFlrwBackground: unknown time_coord {bg.time_coord!r}")
            stdlib_modules.add("Kosmic::Stdlib::Background")
            stdlib_headers.add("Kosmic/Stdlib/Background/FlrwBackgroundLaws.h")

    validated_stages: list[ValidatedStage] = []
    global_max_radius = 0

    for st in sim.stages:
        _check_ident(st.name, "stage")
        if st.stage_evolver is None or st.stage_limit is None or st.stage_timestep is None:
            raise DslValidationError(f"Stage {st.name!r} requires evolver, limit, and timestep")
        active_names = st.active_sectors if st.active_sectors is not None else tuple(sector_map.keys())
        stage_sectors = {sn: sector_map[sn] for sn in active_names}
        ev = st.stage_evolver
        _validate_bg(ev.background or sim.default_background, stage_sectors)

        resolved_terms: list[ResolvedLawTerm] = []
        if isinstance(ev, SplittingEvolver):
            if not isinstance(ev.law, HamiltonianLaw):
                raise DslValidationError(f"Stage {st.name!r}: SplittingEvolver requires HamiltonianLaw")
            if len(ev.scheme.drift) != len(ev.scheme.kick) + 1:
                raise DslValidationError("SplittingScheme: drift.size() != kick.size() + 1")
            if abs(sum(ev.scheme.drift) - 1.0) >= 1e-14 or abs(sum(ev.scheme.kick) - 1.0) >= 1e-14:
                raise DslValidationError("SplittingScheme: coefficients must sum to 1")
            kick_count = drift_count = 0
            drift_targets: set[tuple[str, str]] = set()
            for t in ev.law.terms:
                rt = t.resolve(stage_sectors, dim)
                sec = stage_sectors[rt.sector]
                coords = {c.coordinate for c in sec.conjugates}
                moms = {c.momentum for c in sec.conjugates}
                if rt.write_kind == WriteKind.MOMENTUM:
                    kick_count += 1
                    if rt.target_field not in moms:
                        raise DslValidationError(f"Kick {rt.name!r}: target is not a canonical momentum")
                    for r in rt.reads:
                        if r.field not in {c.coordinate for c in stage_sectors[r.sector].conjugates}:
                            raise DslValidationError(f"Kick {rt.name!r}: may read only canonical coordinates")
                elif rt.write_kind == WriteKind.COORDINATE:
                    drift_count += 1
                    if rt.target_field not in coords:
                        raise DslValidationError(f"Drift {rt.name!r}: target is not a canonical coordinate")
                    if (rt.sector, rt.target_field) in drift_targets:
                        raise DslValidationError(f"Coordinate {rt.sector}.{rt.target_field} written by multiple drifts")
                    drift_targets.add((rt.sector, rt.target_field))
                    for r in rt.reads:
                        if r.field not in {c.momentum for c in stage_sectors[r.sector].conjugates} or r.stencil.kind != StencilKind.POINT or r.stencil.collective:
                            raise DslValidationError(f"Drift {rt.name!r}: may read only canonical momenta at Point")
                else:
                    raise DslValidationError("SplittingEvolver rejects Rate terms")
                resolved_terms.append(rt)
            if kick_count == 0 or drift_count == 0:
                raise DslValidationError(f"Stage {st.name!r}: SeparableHamiltonianLaw requires >= 1 kick and >= 1 drift")
        elif isinstance(ev, (ButcherEvolver, LowStorage2NEvolver)):
            if not isinstance(ev.law, RateLaw) or not ev.law.terms:
                raise DslValidationError(f"Stage {st.name!r}: RK evolver requires non-empty RateLaw")
            for t in ev.law.terms:
                rt = t.resolve(stage_sectors, dim)
                if rt.write_kind != WriteKind.RATE:
                    raise DslValidationError(f"RateLaw rejects non-rate term {rt.name!r}")
                resolved_terms.append(rt)

        val_constraints: list[ValidatedConstraint] = []
        stage_max_radius = max((r.stencil.radius for rt in resolved_terms for r in rt.reads), default=0)
        for c in st.constraints:
            _check_ident(c.name, "constraint")
            if not math.isfinite(c.tolerance) or c.tolerance < 0.0 or c.every < 1 or c.residual_fn is None:
                raise DslValidationError(f"Constraint {c.name!r}: invalid policy or missing residual")
            c_ctx = KernelContext(stage_sectors, dim, placement=LatticePlacement.SITE, index_name="s")
            c_expr = ensure_expr(c.residual_fn(c_ctx))
            if c_expr.infer_type() != ExprType.FLOAT64:
                raise DslValidationError(f"Constraint {c.name!r}: residual must return FLOAT64")
            c_reads = tuple(sorted(c_expr.collect_reads()))
            for r in c_reads:
                stage_max_radius = max(stage_max_radius, r.stencil.radius)
            val_constraints.append(ValidatedConstraint(c, c_expr, c_reads))

        global_max_radius = max(global_max_radius, stage_max_radius)
        validated_stages.append(ValidatedStage(st, active_names, tuple(resolved_terms), tuple(val_constraints), stage_max_radius))

    if grid.ghost_width is not None:
        if len(grid.ghost_width) != dim:
            raise DslValidationError(f"ghost_width length != dim={dim}")
        for a, gw in enumerate(grid.ghost_width):
            if gw < global_max_radius:
                raise DslValidationError(f"allocate: ghost_width[{a}]={gw} < requiredGhostWidth={global_max_radius}")

    return ValidatedSimulation(sim, sector_map, tuple(validated_stages), global_max_radius, tuple(sorted(stdlib_modules)), tuple(sorted(stdlib_headers)))
