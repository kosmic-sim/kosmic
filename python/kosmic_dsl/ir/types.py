from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class MetricSignature(str, Enum):
    MOSTLY_PLUS = "MOSTLY_PLUS"
    MOSTLY_MINUS = "MOSTLY_MINUS"

    def to_cpp(self) -> str:
        return f"kosmic::core::theory::MetricSignature::{self.value}"


class LatticePlacement(str, Enum):
    SITE = "SITE"
    LINK = "LINK"
    CELL = "CELL"
    HOMOGENEOUS = "HOMOGENEOUS"

    def to_cpp(self) -> str:
        return f"kosmic::core::lattice::LatticePlacement::{self.value}"

    def local_index_cpp(self) -> str:
        if self == LatticePlacement.HOMOGENEOUS:
            return "kosmic::core::lattice::Index<kosmic::core::lattice::IndexSpace::LOCAL, kosmic::core::lattice::LatticePlacement::HOMOGENEOUS>"
        return {
            LatticePlacement.SITE: "kosmic::core::lattice::LocalSite",
            LatticePlacement.LINK: "kosmic::core::lattice::LocalLink",
            LatticePlacement.CELL: "kosmic::core::lattice::LocalCell",
        }[self]

    def global_index_cpp(self) -> str:
        if self == LatticePlacement.HOMOGENEOUS:
            return "kosmic::core::lattice::Index<kosmic::core::lattice::IndexSpace::GLOBAL, kosmic::core::lattice::LatticePlacement::HOMOGENEOUS>"
        return {
            LatticePlacement.SITE: "kosmic::core::lattice::GlobalSite",
            LatticePlacement.LINK: "kosmic::core::lattice::GlobalLink",
            LatticePlacement.CELL: "kosmic::core::lattice::GlobalCell",
        }[self]


class Side(str, Enum):
    LOWER = "LOWER"
    UPPER = "UPPER"

    def to_cpp(self) -> str:
        return f"kosmic::core::lattice::Side::{self.value}"


class BoundaryKind(str, Enum):
    UNSPECIFIED = "UNSPECIFIED"
    ZERO_GRADIENT = "ZERO_GRADIENT"
    REFLECT_EVEN = "REFLECT_EVEN"
    REFLECT_ODD = "REFLECT_ODD"
    DIRICHLET = "DIRICHLET"

    def to_cpp(self) -> str:
        return f"kosmic::core::context::BoundaryKind::{self.value}"


@dataclass(frozen=True)
class BoundaryPolicy:
    kind: BoundaryKind = BoundaryKind.UNSPECIFIED
    value: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.kind, str):
            object.__setattr__(self, "kind", BoundaryKind(self.kind.upper()))


class WriteKind(str, Enum):
    MOMENTUM = "MOMENTUM"
    COORDINATE = "COORDINATE"
    RATE = "RATE"

    def to_cpp_template(self) -> str:
        return {
            WriteKind.MOMENTUM: "kosmic::core::law::AccumulatesMomentum",
            WriteKind.COORDINATE: "kosmic::core::law::AccumulatesCoordinate",
            WriteKind.RATE: "kosmic::core::law::AccumulatesRate",
        }[self]


class ViolationAction(str, Enum):
    WARN = "WARN"
    CHECKPOINT_AND_WARN = "CHECKPOINT_AND_WARN"
    ABORT = "ABORT"

    def to_cpp(self) -> str:
        return f"kosmic::core::stage::ViolationAction::{self.value}"


class ExprType(str, Enum):
    FLOAT64 = "double"
    INT64 = "std::int64_t"
    UINT64 = "std::size_t"
    BOOL = "bool"
    LOCAL_SITE = "kosmic::core::lattice::LocalSite"
    LOCAL_LINK = "kosmic::core::lattice::LocalLink"
    LOCAL_CELL = "kosmic::core::lattice::LocalCell"
    LOCAL_HOMOGENEOUS = "kosmic::core::lattice::Index<kosmic::core::lattice::IndexSpace::LOCAL, kosmic::core::lattice::LatticePlacement::HOMOGENEOUS>"


class StencilKind(str, Enum):
    POINT = "Point"
    STAR = "Star"
    BOX = "Box"


@dataclass(frozen=True, order=True)
class Stencil:
    kind: StencilKind
    radius: int = 0
    collective: bool = False

    def __post_init__(self) -> None:
        if self.kind == StencilKind.POINT and self.radius != 0:
            raise ValueError("Point stencil must have radius 0")
        if self.kind in (StencilKind.STAR, StencilKind.BOX) and self.radius < 1:
            raise ValueError(f"{self.kind.value} stencil requires radius >= 1")

    @staticmethod
    def point(collective: bool = False) -> Stencil:
        return Stencil(StencilKind.POINT, 0, collective=collective)

    @staticmethod
    def star(radius: int = 1, collective: bool = False) -> Stencil:
        return Stencil(StencilKind.STAR, radius, collective=collective)

    @staticmethod
    def box(radius: int = 1, collective: bool = False) -> Stencil:
        return Stencil(StencilKind.BOX, radius, collective=collective)

    def as_global(self) -> Stencil:
        if self.collective:
            raise ValueError("Nested Global<Global<...>> footprints are forbidden by kosmic::core")
        return Stencil(self.kind, self.radius, collective=True)

    @staticmethod
    def from_offset(offsets: tuple[int, ...]) -> Stencil:
        non_zero = [abs(d) for d in offsets if d != 0]
        if not non_zero:
            return Stencil.point()
        r = max(non_zero)
        if len(non_zero) == 1:
            return Stencil.star(r)
        return Stencil.box(r)

    def to_cpp(self) -> str:
        inner = (
            "kosmic::core::law::Point"
            if self.kind == StencilKind.POINT
            else f"kosmic::core::law::{self.kind.value}<{self.radius}>"
        )
        if self.collective:
            return f"kosmic::core::law::Global<{inner}>"
        return inner


@dataclass(frozen=True, order=True)
class FieldRead:
    sector: str
    field: str
    stencil: Stencil


def normalize_placement(p: LatticePlacement | str) -> LatticePlacement:
    return p if isinstance(p, LatticePlacement) else LatticePlacement(p.upper())


def normalize_signature(s: MetricSignature | str) -> MetricSignature:
    return s if isinstance(s, MetricSignature) else MetricSignature(s.upper())


def normalize_side(s: Side | str) -> Side:
    return s if isinstance(s, Side) else Side(s.upper())


def normalize_violation_action(a: ViolationAction | str) -> ViolationAction:
    return a if isinstance(a, ViolationAction) else ViolationAction(a.upper())
