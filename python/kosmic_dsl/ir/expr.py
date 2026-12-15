from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from .types import ExprType, FieldRead, LatticePlacement, Side, Stencil

ScalarLike = Union["Expr", float, int, bool]


class DslTypeError(TypeError):
    """Raised when a typed DSL expression has incompatible operand types."""


def ensure_expr(val: ScalarLike) -> Expr:
    if isinstance(val, Expr):
        return val
    if isinstance(val, bool):
        return Const(val, ExprType.BOOL)
    if isinstance(val, int):
        return Const(float(val), ExprType.FLOAT64)
    if isinstance(val, float):
        return Const(val, ExprType.FLOAT64)
    raise DslTypeError(f"Cannot convert {type(val).__name__} into a typed DSL Expr")


def const_uint(val: int) -> Const:
    if val < 0:
        raise DslTypeError(f"Expected non-negative integer for UINT64, got {val}")
    return Const(val, ExprType.UINT64)


class Expr:
    def infer_type(self) -> ExprType: raise NotImplementedError
    def collect_reads(self) -> set[FieldRead]: return set()
    def bind(self, name: str) -> LetBinding: return LetBinding(name=name, value=self)

    def __neg__(self) -> UnaryOp: return UnaryOp("-", self)
    def __pos__(self) -> Expr: return self
    def __add__(self, other: ScalarLike) -> BinaryOp: return BinaryOp("+", self, ensure_expr(other))
    def __radd__(self, other: ScalarLike) -> BinaryOp: return BinaryOp("+", ensure_expr(other), self)
    def __sub__(self, other: ScalarLike) -> BinaryOp: return BinaryOp("-", self, ensure_expr(other))
    def __rsub__(self, other: ScalarLike) -> BinaryOp: return BinaryOp("-", ensure_expr(other), self)
    def __mul__(self, other: ScalarLike) -> BinaryOp: return BinaryOp("*", self, ensure_expr(other))
    def __rmul__(self, other: ScalarLike) -> BinaryOp: return BinaryOp("*", ensure_expr(other), self)
    def __truediv__(self, other: ScalarLike) -> BinaryOp: return BinaryOp("/", self, ensure_expr(other))
    def __rtruediv__(self, other: ScalarLike) -> BinaryOp: return BinaryOp("/", ensure_expr(other), self)
    def __pow__(self, other: ScalarLike) -> MathCall: return MathCall("pow", (self, ensure_expr(other)))
    def __rpow__(self, other: ScalarLike) -> MathCall: return MathCall("pow", (ensure_expr(other), self))
    def __lt__(self, other: ScalarLike) -> CompareOp: return CompareOp("<", self, ensure_expr(other))
    def __le__(self, other: ScalarLike) -> CompareOp: return CompareOp("<=", self, ensure_expr(other))
    def __gt__(self, other: ScalarLike) -> CompareOp: return CompareOp(">", self, ensure_expr(other))
    def __ge__(self, other: ScalarLike) -> CompareOp: return CompareOp(">=", self, ensure_expr(other))
    def eq(self, other: ScalarLike) -> CompareOp: return CompareOp("==", self, ensure_expr(other))
    def ne(self, other: ScalarLike) -> CompareOp: return CompareOp("!=", self, ensure_expr(other))
    def __and__(self, other: ScalarLike) -> LogicalOp: return LogicalOp("&&", self, ensure_expr(other))
    def __or__(self, other: ScalarLike) -> LogicalOp: return LogicalOp("||", self, ensure_expr(other))
    def __invert__(self) -> LogicalNot: return LogicalNot(self)


@dataclass(frozen=True)
class Const(Expr):
    value: float | int | bool
    dtype: ExprType = ExprType.FLOAT64
    def infer_type(self) -> ExprType: return self.dtype


@dataclass(frozen=True)
class ClockRef(Expr):
    member: str
    def __post_init__(self) -> None:
        if self.member not in {"t", "dt", "a", "aDot", "step", "hubble"}:
            raise ValueError(f"Unknown Clock member: {self.member!r}")
    def infer_type(self) -> ExprType:
        return ExprType.UINT64 if self.member == "step" else ExprType.FLOAT64


@dataclass(frozen=True)
class TimeArgRef(Expr):
    def infer_type(self) -> ExprType: return ExprType.FLOAT64


@dataclass(frozen=True)
class ParamRef(Expr):
    sector: str
    name: str
    dtype: ExprType = ExprType.FLOAT64
    def infer_type(self) -> ExprType: return self.dtype


@dataclass(frozen=True)
class ScaleRef(Expr):
    def infer_type(self) -> ExprType: return ExprType.FLOAT64


@dataclass(frozen=True)
class IndexRef(Expr):
    name: str = "s"
    placement: LatticePlacement = LatticePlacement.SITE
    def infer_type(self) -> ExprType:
        return {
            LatticePlacement.SITE: ExprType.LOCAL_SITE,
            LatticePlacement.LINK: ExprType.LOCAL_LINK,
            LatticePlacement.CELL: ExprType.LOCAL_CELL,
            LatticePlacement.HOMOGENEOUS: ExprType.LOCAL_HOMOGENEOUS,
        }[self.placement]


@dataclass(frozen=True)
class HomogeneousZeroIndex(Expr):
    def infer_type(self) -> ExprType: return ExprType.LOCAL_HOMOGENEOUS


@dataclass(frozen=True)
class LinkFromSite(Expr):
    site: Expr
    axis: int
    def infer_type(self) -> ExprType:
        if self.site.infer_type() != ExprType.LOCAL_SITE:
            raise DslTypeError("LinkFromSite requires a LocalSite index")
        return ExprType.LOCAL_LINK


@dataclass(frozen=True)
class SiteFromLink(Expr):
    link: Expr
    def infer_type(self) -> ExprType:
        if self.link.infer_type() != ExprType.LOCAL_LINK:
            raise DslTypeError("SiteFromLink requires a LocalLink index")
        return ExprType.LOCAL_SITE


@dataclass(frozen=True)
class LinkAxisRef(Expr):
    link: Expr
    def infer_type(self) -> ExprType:
        if self.link.infer_type() != ExprType.LOCAL_LINK:
            raise DslTypeError("LinkAxisRef requires a LocalLink index")
        return ExprType.UINT64


@dataclass(frozen=True)
class CellFromSite(Expr):
    site: Expr
    def infer_type(self) -> ExprType:
        if self.site.infer_type() != ExprType.LOCAL_SITE:
            raise DslTypeError("CellFromSite requires a LocalSite index")
        return ExprType.LOCAL_CELL


@dataclass(frozen=True)
class SiteFromCell(Expr):
    cell: Expr
    def infer_type(self) -> ExprType:
        if self.cell.infer_type() != ExprType.LOCAL_CELL:
            raise DslTypeError("SiteFromCell requires a LocalCell index")
        return ExprType.LOCAL_SITE


@dataclass(frozen=True)
class SiteShift(Expr):
    site: Expr
    offsets: tuple[int, ...]
    def infer_type(self) -> ExprType:
        if self.site.infer_type() != ExprType.LOCAL_SITE:
            raise DslTypeError("SiteShift requires a LocalSite base index")
        return ExprType.LOCAL_SITE


@dataclass(frozen=True)
class PositionCoord(Expr):
    index: Expr
    axis: int
    def infer_type(self) -> ExprType:
        if self.index.infer_type() not in (ExprType.LOCAL_SITE, ExprType.LOCAL_LINK, ExprType.LOCAL_CELL):
            raise DslTypeError("PositionCoord requires a LocalSite, LocalLink, or LocalCell")
        return ExprType.FLOAT64


@dataclass(frozen=True)
class SpacingRef(Expr):
    axis: int
    def infer_type(self) -> ExprType: return ExprType.FLOAT64


@dataclass(frozen=True)
class DomainLengthRef(Expr):
    axis: int
    def infer_type(self) -> ExprType: return ExprType.FLOAT64


@dataclass(frozen=True)
class ValidSiteCountRef(Expr):
    def infer_type(self) -> ExprType: return ExprType.FLOAT64


@dataclass(frozen=True)
class IsBoundaryRef(Expr):
    site: Expr
    axis: int
    side: Side
    def infer_type(self) -> ExprType:
        if self.site.infer_type() != ExprType.LOCAL_SITE:
            raise DslTypeError("IsBoundaryRef requires a LocalSite index")
        return ExprType.BOOL


@dataclass(frozen=True)
class GlobalIndexRef(Expr):
    index: Expr
    def infer_type(self) -> ExprType: return ExprType.UINT64


@dataclass(frozen=True)
class FieldAccess(Expr):
    sector: str
    field: str
    placement: LatticePlacement
    index: Expr
    stencil: Stencil
    dtype: ExprType = ExprType.FLOAT64

    def infer_type(self) -> ExprType:
        expected = {
            LatticePlacement.SITE: ExprType.LOCAL_SITE,
            LatticePlacement.LINK: ExprType.LOCAL_LINK,
            LatticePlacement.CELL: ExprType.LOCAL_CELL,
            LatticePlacement.HOMOGENEOUS: ExprType.LOCAL_HOMOGENEOUS,
        }[self.placement]
        actual = self.index.infer_type()
        if actual != expected:
            raise DslTypeError(
                f"Field {self.sector}.{self.field} has placement {self.placement.value} "
                f"(expects {expected.value}), but was indexed with {actual.value}"
            )
        return self.dtype

    def collect_reads(self) -> set[FieldRead]:
        return {FieldRead(self.sector, self.field, self.stencil)}


@dataclass(frozen=True)
class OperatorCall(Expr):
    op_name: str
    sector: str
    field: str
    site: Expr
    axis: int | None = None

    def infer_type(self) -> ExprType:
        if self.site.infer_type() != ExprType.LOCAL_SITE:
            raise DslTypeError(f"{self.op_name} requires a LocalSite index")
        return ExprType.FLOAT64

    def collect_reads(self) -> set[FieldRead]:
        st = Stencil.star(2) if self.op_name == "Laplacian4" else Stencil.star(1)
        return {FieldRead(self.sector, self.field, st)}


@dataclass(frozen=True)
class CounterRngUniform(Expr):
    seed: int
    stream: str
    index: Expr
    draw: int = 0
    def infer_type(self) -> ExprType: return ExprType.FLOAT64


@dataclass(frozen=True)
class CounterRngNormal(Expr):
    seed: int
    stream: str
    index: Expr
    draw: int = 0
    def infer_type(self) -> ExprType: return ExprType.FLOAT64


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str
    operand: Expr
    def infer_type(self) -> ExprType:
        t = self.operand.infer_type()
        if t not in (ExprType.FLOAT64, ExprType.INT64):
            raise DslTypeError(f"Unary '{self.op}' requires numeric operand, got {t.value}")
        return t
    def collect_reads(self) -> set[FieldRead]: return self.operand.collect_reads()


@dataclass(frozen=True)
class BinaryOp(Expr):
    op: str
    left: Expr
    right: Expr
    def infer_type(self) -> ExprType:
        lt, rt = self.left.infer_type(), self.right.infer_type()
        numeric = {ExprType.FLOAT64, ExprType.INT64, ExprType.UINT64}
        if lt not in numeric or rt not in numeric:
            raise DslTypeError(f"Binary '{self.op}' requires numeric operands, got {lt.value} and {rt.value}")
        if ExprType.FLOAT64 in (lt, rt): return ExprType.FLOAT64
        if ExprType.INT64 in (lt, rt): return ExprType.INT64
        return ExprType.UINT64
    def collect_reads(self) -> set[FieldRead]:
        return self.left.collect_reads() | self.right.collect_reads()


@dataclass(frozen=True)
class CompareOp(Expr):
    op: str
    left: Expr
    right: Expr
    def infer_type(self) -> ExprType:
        self.left.infer_type(); self.right.infer_type()
        return ExprType.BOOL
    def collect_reads(self) -> set[FieldRead]:
        return self.left.collect_reads() | self.right.collect_reads()


@dataclass(frozen=True)
class LogicalOp(Expr):
    op: str
    left: Expr
    right: Expr
    def infer_type(self) -> ExprType:
        if self.left.infer_type() != ExprType.BOOL or self.right.infer_type() != ExprType.BOOL:
            raise DslTypeError(f"Logical '{self.op}' requires BOOL operands")
        return ExprType.BOOL
    def collect_reads(self) -> set[FieldRead]:
        return self.left.collect_reads() | self.right.collect_reads()


@dataclass(frozen=True)
class LogicalNot(Expr):
    operand: Expr
    def infer_type(self) -> ExprType:
        if self.operand.infer_type() != ExprType.BOOL:
            raise DslTypeError("Logical '~' requires BOOL operand")
        return ExprType.BOOL
    def collect_reads(self) -> set[FieldRead]: return self.operand.collect_reads()


@dataclass(frozen=True)
class Select(Expr):
    cond: Expr
    when_true: Expr
    when_false: Expr
    def infer_type(self) -> ExprType:
        if self.cond.infer_type() != ExprType.BOOL:
            raise DslTypeError("Select condition must be BOOL")
        t1, t2 = self.when_true.infer_type(), self.when_false.infer_type()
        if t1 != t2:
            raise DslTypeError(f"Select branches must match: {t1.value} vs {t2.value}")
        return t1
    def collect_reads(self) -> set[FieldRead]:
        return self.cond.collect_reads() | self.when_true.collect_reads() | self.when_false.collect_reads()


@dataclass(frozen=True)
class MathCall(Expr):
    func: str
    args: tuple[Expr, ...]
    _ALLOWED = {
        "sin": 1, "cos": 1, "tan": 1, "asin": 1, "acos": 1, "atan": 1, "atan2": 2,
        "sinh": 1, "cosh": 1, "tanh": 1, "exp": 1, "log": 1, "log10": 1,
        "sqrt": 1, "abs": 1, "floor": 1, "ceil": 1, "pow": 2, "min": 2, "max": 2, "hypot": 2,
    }
    def __post_init__(self) -> None:
        if self.func not in self._ALLOWED or len(self.args) != self._ALLOWED[self.func]:
            raise ValueError(f"Invalid math call {self.func!r} with {len(self.args)} args")
    def infer_type(self) -> ExprType:
        for a in self.args: a.infer_type()
        return ExprType.FLOAT64
    def collect_reads(self) -> set[FieldRead]:
        out: set[FieldRead] = set()
        for a in self.args: out |= a.collect_reads()
        return out


@dataclass(frozen=True)
class LetBinding(Expr):
    name: str
    value: Expr
    def infer_type(self) -> ExprType: return self.value.infer_type()
    def collect_reads(self) -> set[FieldRead]: return self.value.collect_reads()


@dataclass(frozen=True)
class SumOverOwned(Expr):
    placement: LatticePlacement
    index_name: str
    body: Expr
    mark_collective: bool = True

    def infer_type(self) -> ExprType:
        if self.body.infer_type() != ExprType.FLOAT64:
            raise DslTypeError("SumOverOwned body must evaluate to FLOAT64")
        return ExprType.FLOAT64

    def collect_reads(self) -> set[FieldRead]:
        inner = self.body.collect_reads()
        if not self.mark_collective:
            return inner
        return {
            FieldRead(r.sector, r.field, r.stencil.as_global() if not r.stencil.collective else r.stencil)
            for r in inner
        }


@dataclass(frozen=True)
class RawCppExpr(Expr):
    code: str
    dtype: ExprType = ExprType.FLOAT64
    reads: tuple[FieldRead, ...] = ()
    def infer_type(self) -> ExprType: return self.dtype
    def collect_reads(self) -> set[FieldRead]: return set(self.reads)


def sin(x: ScalarLike) -> MathCall: return MathCall("sin", (ensure_expr(x),))
def cos(x: ScalarLike) -> MathCall: return MathCall("cos", (ensure_expr(x),))
def tan(x: ScalarLike) -> MathCall: return MathCall("tan", (ensure_expr(x),))
def asin(x: ScalarLike) -> MathCall: return MathCall("asin", (ensure_expr(x),))
def acos(x: ScalarLike) -> MathCall: return MathCall("acos", (ensure_expr(x),))
def atan(x: ScalarLike) -> MathCall: return MathCall("atan", (ensure_expr(x),))
def atan2(y: ScalarLike, x: ScalarLike) -> MathCall: return MathCall("atan2", (ensure_expr(y), ensure_expr(x)))
def sinh(x: ScalarLike) -> MathCall: return MathCall("sinh", (ensure_expr(x),))
def cosh(x: ScalarLike) -> MathCall: return MathCall("cosh", (ensure_expr(x),))
def tanh(x: ScalarLike) -> MathCall: return MathCall("tanh", (ensure_expr(x),))
def exp(x: ScalarLike) -> MathCall: return MathCall("exp", (ensure_expr(x),))
def log(x: ScalarLike) -> MathCall: return MathCall("log", (ensure_expr(x),))
def log10(x: ScalarLike) -> MathCall: return MathCall("log10", (ensure_expr(x),))
def sqrt(x: ScalarLike) -> MathCall: return MathCall("sqrt", (ensure_expr(x),))
def abs_(x: ScalarLike) -> MathCall: return MathCall("abs", (ensure_expr(x),))
def floor(x: ScalarLike) -> MathCall: return MathCall("floor", (ensure_expr(x),))
def ceil(x: ScalarLike) -> MathCall: return MathCall("ceil", (ensure_expr(x),))
def pow_(x: ScalarLike, y: ScalarLike) -> MathCall: return MathCall("pow", (ensure_expr(x), ensure_expr(y)))
def min_(a: ScalarLike, b: ScalarLike) -> MathCall: return MathCall("min", (ensure_expr(a), ensure_expr(b)))
def max_(a: ScalarLike, b: ScalarLike) -> MathCall: return MathCall("max", (ensure_expr(a), ensure_expr(b)))
def hypot(a: ScalarLike, b: ScalarLike) -> MathCall: return MathCall("hypot", (ensure_expr(a), ensure_expr(b)))
def where(cond: Expr, when_true: ScalarLike, when_false: ScalarLike) -> Select:
    return Select(cond, ensure_expr(when_true), ensure_expr(when_false))
