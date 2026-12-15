from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .expr import (
    CellFromSite, ClockRef, CounterRngNormal, CounterRngUniform, DomainLengthRef,
    Expr, FieldAccess, GlobalIndexRef, HomogeneousZeroIndex, IndexRef,
    IsBoundaryRef, LinkAxisRef, LinkFromSite, OperatorCall, ParamRef,
    PositionCoord, ScalarLike, ScaleRef, SiteFromCell, SiteFromLink, SiteShift,
    SpacingRef, SumOverOwned, ValidSiteCountRef, ensure_expr,
)
from .model import Sector
from .types import ExprType, LatticePlacement, Side, Stencil, normalize_placement, normalize_side


class ClockHandle:
    @property
    def t(self) -> ClockRef: return ClockRef("t")
    @property
    def dt(self) -> ClockRef: return ClockRef("dt")
    @property
    def a(self) -> ClockRef: return ClockRef("a")
    @property
    def aDot(self) -> ClockRef: return ClockRef("aDot")
    @property
    def step(self) -> ClockRef: return ClockRef("step")
    @property
    def hubble(self) -> ClockRef: return ClockRef("hubble")


class RngHandle:
    def __init__(self, default_index: Expr) -> None:
        self._default_index = default_index

    def uniform(self, seed: int, stream: str, draw: int = 0, index: Expr | None = None) -> CounterRngUniform:
        return CounterRngUniform(seed=seed, stream=stream, index=index or self._default_index, draw=draw)

    def normal(self, seed: int, stream: str, draw: int = 0, index: Expr | None = None) -> CounterRngNormal:
        return CounterRngNormal(seed=seed, stream=stream, index=index or self._default_index, draw=draw)


@dataclass(frozen=True)
class FieldHandle:
    sector: str
    name: str
    placement: LatticePlacement
    dim: int

    def at(self, index: Expr) -> FieldAccess:
        return FieldAccess(self.sector, self.name, self.placement, index, Stencil.point())

    def value(self) -> FieldAccess:
        if self.placement != LatticePlacement.HOMOGENEOUS:
            raise TypeError(f"Field {self.sector}.{self.name} is not HOMOGENEOUS; use .at(index)")
        return FieldAccess(self.sector, self.name, self.placement, HomogeneousZeroIndex(), Stencil.point())

    def __getitem__(self, index: Expr) -> FieldAccess:
        return self.at(index)

    def shift(self, site: Expr, offsets: tuple[int, ...]) -> FieldAccess:
        if len(offsets) != self.dim:
            raise ValueError(f"Expected {self.dim}D offset tuple, got {offsets}")
        stencil = Stencil.from_offset(offsets)
        shifted = site if stencil.radius == 0 else SiteShift(site=site, offsets=offsets)
        return FieldAccess(self.sector, self.name, self.placement, shifted, stencil)

    def neighbour(self, site: Expr, axis: int, side: Side | str) -> FieldAccess:
        s = normalize_side(side)
        offsets = tuple((1 if s == Side.UPPER else -1) if a == axis else 0 for a in range(self.dim))
        return self.shift(site, offsets)

    def laplacian(self, site: Expr) -> OperatorCall:
        if self.placement != LatticePlacement.SITE:
            raise TypeError("Laplacian2 is defined on SITE fields")
        return OperatorCall("Laplacian2", self.sector, self.name, site)

    def laplacian4(self, site: Expr) -> OperatorCall:
        if self.placement != LatticePlacement.SITE:
            raise TypeError("Laplacian4 is defined on SITE fields")
        return OperatorCall("Laplacian4", self.sector, self.name, site)

    def central_diff(self, site: Expr, axis: int) -> OperatorCall:
        if self.placement != LatticePlacement.SITE:
            raise TypeError("CentralDifference is defined on SITE fields")
        return OperatorCall("CentralDifference", self.sector, self.name, site, axis=axis)

    def forward_diff(self, site: Expr, axis: int) -> OperatorCall:
        if self.placement != LatticePlacement.SITE:
            raise TypeError("ForwardDifference is defined on SITE fields")
        return OperatorCall("ForwardDifference", self.sector, self.name, site, axis=axis)

    def backward_diff(self, site: Expr, axis: int) -> OperatorCall:
        if self.placement != LatticePlacement.SITE:
            raise TypeError("BackwardDifference is defined on SITE fields")
        return OperatorCall("BackwardDifference", self.sector, self.name, site, axis=axis)

    def forward_grad_sq(self, site: Expr) -> OperatorCall:
        if self.placement != LatticePlacement.SITE:
            raise TypeError("ForwardGradientSquared is defined on SITE fields")
        return OperatorCall("ForwardGradientSquared", self.sector, self.name, site)


class KernelContext:
    def __init__(
        self,
        sectors: dict[str, Sector],
        dim: int,
        placement: LatticePlacement = LatticePlacement.SITE,
        index_name: str = "s",
    ) -> None:
        self._sectors = sectors
        self.dim = dim
        self.clock = ClockHandle()
        self.scale = ScaleRef()
        self._index = IndexRef(name=index_name, placement=placement)
        self.rng = RngHandle(self._index)

    @property
    def index(self) -> IndexRef: return self._index

    @property
    def site(self) -> IndexRef:
        if self._index.placement != LatticePlacement.SITE:
            raise TypeError("Current kernel iterates over non-SITE elements")
        return self._index

    @property
    def link(self) -> IndexRef:
        if self._index.placement != LatticePlacement.LINK:
            raise TypeError("Current kernel iterates over non-LINK elements")
        return self._index

    @property
    def cell(self) -> IndexRef:
        if self._index.placement != LatticePlacement.CELL:
            raise TypeError("Current kernel iterates over non-CELL elements")
        return self._index

    def field(self, sector: str, name: str) -> FieldHandle:
        if sector not in self._sectors:
            raise KeyError(f"Unknown sector {sector!r}")
        fmap = self._sectors[sector].field_map()
        if name not in fmap:
            raise KeyError(f"Sector {sector!r} has no field {name!r}")
        return FieldHandle(sector, name, fmap[name].placement, self.dim)

    def param(self, sector: str, name: str) -> ParamRef:
        if sector not in self._sectors:
            raise KeyError(f"Unknown sector {sector!r}")
        pmap = self._sectors[sector].param_map()
        if name not in pmap:
            raise KeyError(f"Sector {sector!r} has no parameter {name!r}")
        cpp_t = pmap[name].cpp_type
        dtype = ExprType.BOOL if cpp_t == "bool" else (ExprType.INT64 if "int" in cpp_t else ExprType.FLOAT64)
        return ParamRef(sector, name, dtype=dtype)

    def link_from(self, site: Expr, axis: int) -> LinkFromSite: return LinkFromSite(site, axis)
    def link_site(self, link: Expr) -> SiteFromLink: return SiteFromLink(link)
    def link_axis(self, link: Expr) -> LinkAxisRef: return LinkAxisRef(link)
    def cell_from(self, site: Expr) -> CellFromSite: return CellFromSite(site)
    def cell_site(self, cell: Expr) -> SiteFromCell: return SiteFromCell(cell)
    def pos(self, index: Expr, axis: int) -> PositionCoord: return PositionCoord(index, axis)
    def spacing(self, axis: int) -> SpacingRef: return SpacingRef(axis)
    def domain_length(self, axis: int) -> DomainLengthRef: return DomainLengthRef(axis)
    def valid_site_count(self) -> ValidSiteCountRef: return ValidSiteCountRef()
    def is_boundary(self, site: Expr, axis: int, side: Side | str) -> IsBoundaryRef:
        return IsBoundaryRef(site, axis, normalize_side(side))
    def global_index(self, index: Expr | None = None) -> GlobalIndexRef:
        return GlobalIndexRef(index or self._index)

    def sum_owned(
        self,
        placement: LatticePlacement | str,
        fn: Callable[[IndexRef], ScalarLike],
        index_name: str = "idx",
        collective: bool = True,
    ) -> SumOverOwned:
        p = normalize_placement(placement)
        idx = IndexRef(name=index_name, placement=p)
        body = ensure_expr(fn(idx))
        return SumOverOwned(placement=p, index_name=index_name, body=body, mark_collective=collective)

    def mean_owned(
        self,
        placement: LatticePlacement | str,
        fn: Callable[[IndexRef], ScalarLike],
        index_name: str = "idx",
        collective: bool = True,
    ) -> Expr:
        return self.sum_owned(placement, fn, index_name=index_name, collective=collective) / self.valid_site_count()
