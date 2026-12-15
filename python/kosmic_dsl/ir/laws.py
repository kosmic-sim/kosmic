from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from .context import KernelContext
from .expr import Expr, ScalarLike, TimeArgRef, ensure_expr
from .model import Sector
from .types import FieldRead, LatticePlacement, WriteKind

KernelFn = Callable[[KernelContext], ScalarLike]
AnalyticFn = Callable[[TimeArgRef], ScalarLike]


@dataclass(frozen=True)
class LawTermSpec:
    name: str
    sector: str
    target_field: str
    write_kind: WriteKind
    builder: KernelFn | ScalarLike

    def resolve(self, sectors: dict[str, Sector], dim: int) -> ResolvedLawTerm:
        if self.sector not in sectors:
            raise KeyError(f"Law term {self.name!r} references unknown sector {self.sector!r}")
        fmap = sectors[self.sector].field_map()
        if self.target_field not in fmap:
            raise KeyError(f"Law term {self.name!r} references unknown field {self.sector}.{self.target_field}")
        placement = fmap[self.target_field].placement
        ctx = KernelContext(sectors=sectors, dim=dim, placement=placement, index_name="s")
        raw = self.builder(ctx) if callable(self.builder) else self.builder
        expr = ensure_expr(raw)
        expr.infer_type()
        reads = tuple(sorted(expr.collect_reads()))
        return ResolvedLawTerm(
            name=self.name,
            sector=self.sector,
            target_field=self.target_field,
            placement=placement,
            write_kind=self.write_kind,
            expr=expr,
            reads=reads,
        )


@dataclass(frozen=True)
class ResolvedLawTerm:
    name: str
    sector: str
    target_field: str
    placement: LatticePlacement
    write_kind: WriteKind
    expr: Expr
    reads: tuple[FieldRead, ...]


@dataclass(frozen=True)
class HamiltonianLaw:
    terms: tuple[LawTermSpec, ...] = ()

    def add_drift(self, sector: str, coordinate: str, velocity: KernelFn | ScalarLike, name: str | None = None) -> HamiltonianLaw:
        term_name = name or f"Drift_{sector}_{coordinate}_{len(self.terms)}"
        return replace(self, terms=self.terms + (LawTermSpec(term_name, sector, coordinate, WriteKind.COORDINATE, velocity),))

    def add_kick(self, sector: str, momentum: str, force: KernelFn | ScalarLike, name: str | None = None) -> HamiltonianLaw:
        term_name = name or f"Kick_{sector}_{momentum}_{len(self.terms)}"
        return replace(self, terms=self.terms + (LawTermSpec(term_name, sector, momentum, WriteKind.MOMENTUM, force),))


@dataclass(frozen=True)
class RateLaw:
    terms: tuple[LawTermSpec, ...] = ()

    def add_rate(self, sector: str, field: str, rhs: KernelFn | ScalarLike, name: str | None = None) -> RateLaw:
        term_name = name or f"Rate_{sector}_{field}_{len(self.terms)}"
        return replace(self, terms=self.terms + (LawTermSpec(term_name, sector, field, WriteKind.RATE, rhs),))


@dataclass(frozen=True)
class MinkowskiBackground:
    name: str = "MinkowskiBackground"


@dataclass(frozen=True)
class AnalyticBackground:
    name: str
    scale_factor: AnalyticFn | ScalarLike
    scale_factor_rate: AnalyticFn | ScalarLike


@dataclass(frozen=True)
class SelfConsistentBackground:
    sector: str
    a_field: str
    a_dot_field: str


@dataclass(frozen=True)
class StdlibFixedFlrwBackground:
    mode: str = "radiation"
    a0: float = 1.0
    h0: float = 1.0
    t0: float = 0.0
    time_coord: str = "COSMIC"
    name: str = "FixedFlrw"


BackgroundSpec = MinkowskiBackground | AnalyticBackground | SelfConsistentBackground | StdlibFixedFlrwBackground


@dataclass(frozen=True)
class SplittingSchemeSpec:
    name: str
    order: int
    drift: tuple[float, ...]
    kick: tuple[float, ...]
    builtin_cpp: str | None = None


LEAPFROG_SCHEME = SplittingSchemeSpec("Leapfrog", 2, (0.5, 0.5), (1.0,), "kosmic::core::evolution::Leapfrog")
YOSHIDA4_SCHEME = SplittingSchemeSpec(
    "Yoshida4", 4,
    (0.6756035959798289, -0.17560359597982886, -0.17560359597982886, 0.6756035959798289),
    (1.3512071919596578, -1.7024143839193153, 1.3512071919596578),
    "kosmic::core::evolution::Yoshida4",
)


@dataclass(frozen=True)
class ButcherTableauSpec:
    name: str
    order: int
    a: tuple[tuple[float, ...], ...]
    b: tuple[float, ...]
    c: tuple[float, ...]
    builtin_cpp: str | None = None


CLASSIC_RK4_TABLEAU = ButcherTableauSpec(
    "ClassicRK4", 4,
    ((0.0, 0.0, 0.0, 0.0), (0.5, 0.0, 0.0, 0.0), (0.0, 0.5, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)),
    (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
    (0.0, 0.5, 0.5, 1.0),
    "kosmic::core::evolution::ClassicRK4",
)
SSPRK3_TABLEAU = ButcherTableauSpec(
    "SSPRK3", 3,
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.25, 0.25, 0.0)),
    (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0),
    (0.0, 1.0, 0.5),
    "kosmic::core::evolution::SSPRK3",
)
HEUN2_TABLEAU = ButcherTableauSpec(
    "Heun2", 2,
    ((0.0, 0.0), (1.0, 0.0)),
    (0.5, 0.5),
    (0.0, 1.0),
    "kosmic::core::evolution::Heun2",
)


@dataclass(frozen=True)
class LowStorage2NSchemeSpec:
    name: str
    order: int
    A: tuple[float, ...]
    B: tuple[float, ...]
    C: tuple[float, ...]
    builtin_cpp: str | None = None


CARPENTER_KENNEDY_RK45_SCHEME = LowStorage2NSchemeSpec(
    "CarpenterKennedyRK45", 4,
    (0.0, -567301805773.0 / 1357537059087.0, -2404267990393.0 / 2016746695238.0, -3550918686646.0 / 2091501179385.0, -1275806237668.0 / 842570457699.0),
    (1432997174477.0 / 9575080441755.0, 5161836677717.0 / 13612068292357.0, 1720146321549.0 / 2090206949498.0, 3134564353537.0 / 4481467310338.0, 2277821191437.0 / 14882151754819.0),
    (0.0, 1432997174477.0 / 9575080441755.0, 2526269341429.0 / 6820363183101.0, 2006345519317.0 / 3224310063776.0, 2802321613138.0 / 2924317926251.0),
    "kosmic::core::evolution::CarpenterKennedyRK45",
)


@dataclass(frozen=True)
class SplittingEvolver:
    law: HamiltonianLaw
    scheme: SplittingSchemeSpec = LEAPFROG_SCHEME
    background: BackgroundSpec | None = None


@dataclass(frozen=True)
class ButcherEvolver:
    law: RateLaw
    tableau: ButcherTableauSpec = CLASSIC_RK4_TABLEAU
    background: BackgroundSpec | None = None


@dataclass(frozen=True)
class LowStorage2NEvolver:
    law: RateLaw
    scheme: LowStorage2NSchemeSpec = CARPENTER_KENNEDY_RK45_SCHEME
    background: BackgroundSpec | None = None


def LeapfrogEvolver(law: HamiltonianLaw, background: BackgroundSpec | None = None) -> SplittingEvolver:
    return SplittingEvolver(law=law, scheme=LEAPFROG_SCHEME, background=background)
def Yoshida4Evolver(law: HamiltonianLaw, background: BackgroundSpec | None = None) -> SplittingEvolver:
    return SplittingEvolver(law=law, scheme=YOSHIDA4_SCHEME, background=background)
def RK4Evolver(law: RateLaw, background: BackgroundSpec | None = None) -> ButcherEvolver:
    return ButcherEvolver(law=law, tableau=CLASSIC_RK4_TABLEAU, background=background)
def SSPRK3Evolver(law: RateLaw, background: BackgroundSpec | None = None) -> ButcherEvolver:
    return ButcherEvolver(law=law, tableau=SSPRK3_TABLEAU, background=background)
def Heun2Evolver(law: RateLaw, background: BackgroundSpec | None = None) -> ButcherEvolver:
    return ButcherEvolver(law=law, tableau=HEUN2_TABLEAU, background=background)
def CarpenterKennedyRK45Evolver(law: RateLaw, background: BackgroundSpec | None = None) -> LowStorage2NEvolver:
    return LowStorage2NEvolver(law=law, scheme=CARPENTER_KENNEDY_RK45_SCHEME, background=background)


EvolverSpec = SplittingEvolver | ButcherEvolver | LowStorage2NEvolver
