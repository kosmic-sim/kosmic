from __future__ import annotations

from dataclasses import dataclass, replace

from .types import BoundaryPolicy, LatticePlacement, MetricSignature, normalize_placement


@dataclass(frozen=True)
class SpacetimeSpec:
    dim: int = 3
    signature: MetricSignature = MetricSignature.MOSTLY_PLUS


@dataclass(frozen=True)
class DomainSpec:
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    periodic: tuple[bool, ...]
    boundaries: tuple[tuple[BoundaryPolicy, BoundaryPolicy], ...] | None = None


@dataclass(frozen=True)
class UniformGridSpec:
    extents: tuple[int, ...]
    process_grid: tuple[int, ...] | None = None
    ghost_width: tuple[int, ...] | None = None


@dataclass(frozen=True)
class FieldSpec:
    name: str
    placement: LatticePlacement = LatticePlacement.SITE
    value_type: str = "double"
    stdlib_header: str | None = None
    stdlib_module: str | None = None


@dataclass(frozen=True)
class ConjugateSpec:
    coordinate: str
    momentum: str


@dataclass(frozen=True)
class ParamSpec:
    name: str
    default: float | int | bool
    cpp_type: str = "double"


@dataclass(frozen=True)
class Sector:
    name: str
    fields: tuple[FieldSpec, ...] = ()
    conjugates: tuple[ConjugateSpec, ...] = ()
    params: tuple[ParamSpec, ...] = ()

    def add_field(
        self,
        name: str,
        placement: LatticePlacement | str = LatticePlacement.SITE,
        value_type: str = "double",
        stdlib_header: str | None = None,
        stdlib_module: str | None = None,
    ) -> Sector:
        spec = FieldSpec(
            name=name,
            placement=normalize_placement(placement),
            value_type=value_type,
            stdlib_header=stdlib_header,
            stdlib_module=stdlib_module,
        )
        return replace(self, fields=self.fields + (spec,))

    def add_homogeneous(self, name: str, value_type: str = "double") -> Sector:
        return self.add_field(name=name, placement=LatticePlacement.HOMOGENEOUS, value_type=value_type)

    def add_conjugate(self, coordinate: str, momentum: str) -> Sector:
        return replace(self, conjugates=self.conjugates + (ConjugateSpec(coordinate, momentum),))

    def add_param(
        self,
        name: str,
        default: float | int | bool = 0.0,
        cpp_type: str | None = None,
    ) -> Sector:
        if cpp_type is None:
            if isinstance(default, bool):
                cpp_type = "bool"
            elif isinstance(default, int):
                cpp_type = "std::int64_t"
            else:
                cpp_type = "double"
        return replace(self, params=self.params + (ParamSpec(name, default, cpp_type),))

    def field_map(self) -> dict[str, FieldSpec]:
        return {f.name: f for f in self.fields}

    def param_map(self) -> dict[str, ParamSpec]:
        return {p.name: p for p in self.params}
