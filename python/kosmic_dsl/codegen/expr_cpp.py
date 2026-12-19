from __future__ import annotations

from ..ir.expr import (
    BinaryOp, CellFromSite, ClockRef, CompareOp, Const, CounterRngNormal,
    CounterRngUniform, DomainLengthRef, Expr, FieldAccess, GlobalIndexRef,
    HomogeneousZeroIndex, IndexRef, IsBoundaryRef, LetBinding, LinkAxisRef,
    LinkFromSite, LogicalNot, LogicalOp, MathCall, OperatorCall, ParamRef,
    PositionCoord, RawCppExpr, ScaleRef, Select, SiteFromCell, SiteFromLink,
    SiteShift, SpacingRef, SumOverOwned, TimeArgRef, UnaryOp, ValidSiteCountRef,
)
from ..ir.types import ExprType, LatticePlacement


def field_var_name(sector: str, field: str) -> str:
    return f"f_{sector}_{field}"


def param_var_name(sector: str) -> str:
    return f"p_{sector}"


def format_double(v: float) -> str:
    s = repr(float(v))
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


class CppExprEmitter:
    def __init__(self, config_var: str = "config", lattice_var: str = "lat", interior_operators: bool = False) -> None:
        self.config_var = config_var
        self.lattice_var = lattice_var
        self.interior_operators = interior_operators
        self.bindings: list[tuple[str, str]] = []
        self._seen_bindings: dict[str, str] = {}
        self.used_fields: set[tuple[str, str]] = set()
        self.used_params: set[str] = set()
        self.uses_stencil_geom: bool = False
        self.uses_rng: bool = False

    def emit(self, expr: Expr) -> str:
        if isinstance(expr, Const):
            if expr.dtype == ExprType.BOOL: return "true" if expr.value else "false"
            if expr.dtype == ExprType.UINT64: return f"std::size_t{{{int(expr.value)}ull}}"
            if expr.dtype == ExprType.INT64: return f"std::int64_t{{{int(expr.value)}ll}}"
            return format_double(float(expr.value))

        if isinstance(expr, ClockRef):
            return f"{self.config_var}.clock.hubble()" if expr.member == "hubble" else f"{self.config_var}.clock.{expr.member}"
        if isinstance(expr, TimeArgRef): return "t"
        if isinstance(expr, ParamRef):
            self.used_params.add(expr.sector)
            return f"{param_var_name(expr.sector)}.{expr.name}"
        if isinstance(expr, ScaleRef): return "scale"
        if isinstance(expr, IndexRef): return expr.name
        if isinstance(expr, HomogeneousZeroIndex):
            return f"{LatticePlacement.HOMOGENEOUS.local_index_cpp()}{{0u}}"
        if isinstance(expr, LinkFromSite): return f"{self.lattice_var}.link({self.emit(expr.site)}, {expr.axis}u)"
        if isinstance(expr, SiteFromLink): return f"{self.lattice_var}.linkSite({self.emit(expr.link)})"
        if isinstance(expr, LinkAxisRef): return f"{self.lattice_var}.linkAxis({self.emit(expr.link)})"
        if isinstance(expr, CellFromSite): return f"{self.lattice_var}.cell({self.emit(expr.site)})"
        if isinstance(expr, SiteFromCell): return f"{self.lattice_var}.cellSite({self.emit(expr.cell)})"
        if isinstance(expr, SiteShift):
            cur = self.emit(expr.site)
            for axis, delta in enumerate(expr.offsets):
                side = "kosmic::core::lattice::Side::UPPER" if delta > 0 else "kosmic::core::lattice::Side::LOWER"
                for _ in range(abs(delta)):
                    cur = f"{self.lattice_var}.neighbour({cur}, {axis}u, {side})"
            return cur
        if isinstance(expr, PositionCoord): return f"{self.lattice_var}.position({self.emit(expr.index)})[{expr.axis}u]"
        if isinstance(expr, SpacingRef): return f"{self.lattice_var}.global().spacing({expr.axis}u)"
        if isinstance(expr, DomainLengthRef): return f"{self.lattice_var}.global().geometry().domain().length({expr.axis}u)"
        if isinstance(expr, ValidSiteCountRef): return f"static_cast<double>({self.lattice_var}.global().validSiteCount())"
        if isinstance(expr, IsBoundaryRef):
            return (
                f"{self.lattice_var}.global().isBoundary("
                f"{self.lattice_var}.toGlobal({self.emit(expr.site)}).index, "
                f"{expr.axis}u, {expr.side.to_cpp()})"
            )
        if isinstance(expr, GlobalIndexRef):
            return f"static_cast<std::uint64_t>({self.lattice_var}.toGlobal({self.emit(expr.index)}).index.value)"
        if isinstance(expr, FieldAccess):
            self.used_fields.add((expr.sector, expr.field))
            return f"{field_var_name(expr.sector, expr.field)}({self.emit(expr.index)})"
        if isinstance(expr, OperatorCall):
            self.used_fields.add((expr.sector, expr.field))
            self.uses_stencil_geom = True
            fv = field_var_name(expr.sector, expr.field)
            s = self.emit(expr.site)
            if expr.axis is not None:
                return f"kosmic::core::operators::{expr.op_name}::apply({self.lattice_var}, sgeom, {fv}, {s}, {expr.axis}u)"
            fn = "applyInterior" if (self.interior_operators and expr.op_name in ("Laplacian2", "Laplacian4")) else "apply"
            return f"kosmic::core::operators::{expr.op_name}::{fn}({self.lattice_var}, sgeom, {fv}, {s})"
        if isinstance(expr, CounterRngUniform):
            self.uses_rng = True
            idx = self.emit(expr.index)
            return (
                f"kosmic::utils::CounterRNG({expr.seed}ull).uniformDouble("
                f"{self.lattice_var}.toGlobal({idx}).index.value, "
                f'kosmic::utils::streamId("{expr.stream}"), {expr.draw}u)'
            )
        if isinstance(expr, CounterRngNormal):
            self.uses_rng = True
            idx = self.emit(expr.index)
            return (
                f"kosmic::utils::standardNormal(kosmic::utils::CounterRNG({expr.seed}ull), "
                f"{self.lattice_var}.toGlobal({idx}).index.value, "
                f'kosmic::utils::streamId("{expr.stream}"), {expr.draw}ull)'
            )
        if isinstance(expr, UnaryOp): return f"({expr.op}{self.emit(expr.operand)})"
        if isinstance(expr, BinaryOp): return f"({self.emit(expr.left)} {expr.op} {self.emit(expr.right)})"
        if isinstance(expr, CompareOp): return f"({self.emit(expr.left)} {expr.op} {self.emit(expr.right)})"
        if isinstance(expr, LogicalOp): return f"({self.emit(expr.left)} {expr.op} {self.emit(expr.right)})"
        if isinstance(expr, LogicalNot): return f"(!{self.emit(expr.operand)})"
        if isinstance(expr, Select): return f"({self.emit(expr.cond)} ? {self.emit(expr.when_true)} : {self.emit(expr.when_false)})"
        if isinstance(expr, MathCall):
            if expr.func == "pow" and len(expr.args) == 2 and isinstance(expr.args[1], Const):
                exp_val = float(expr.args[1].value)
                base_cpp = self.emit(expr.args[0])
                if exp_val == 0.0:
                    return "1.0"
                if exp_val == 1.0:
                    return f"({base_cpp})"
                if exp_val == 2.0:
                    return f"(KOSMIC_LAMBDA(double _x) {{ return _x * _x; }}({base_cpp}))"
                if exp_val == 3.0:
                    return f"(KOSMIC_LAMBDA(double _x) {{ return _x * _x * _x; }}({base_cpp}))"
                if exp_val == 4.0:
                    return f"(KOSMIC_LAMBDA(double _x) {{ const double _x2 = _x * _x; return _x2 * _x2; }}({base_cpp}))"
                if exp_val == 0.5:
                    return f"std::sqrt({base_cpp})"
                if exp_val == -1.0:
                    return f"(1.0 / ({base_cpp}))"
                if exp_val == -2.0:
                    return f"(KOSMIC_LAMBDA(double _x) {{ return 1.0 / (_x * _x); }}({base_cpp}))"
            return f"std::{expr.func}({', '.join(self.emit(a) for a in expr.args)})"
        if isinstance(expr, LetBinding):
            if expr.name not in self._seen_bindings:
                val_cpp = self.emit(expr.value)
                self._seen_bindings[expr.name] = val_cpp
                self.bindings.append((expr.name, val_cpp))
            return expr.name
        if isinstance(expr, SumOverOwned):
            sub = CppExprEmitter(config_var=self.config_var, lattice_var=self.lattice_var, interior_operators=self.interior_operators)
            body_cpp = sub.emit(expr.body)
            self.used_fields |= sub.used_fields
            self.used_params |= sub.used_params
            self.uses_stencil_geom = self.uses_stencil_geom or sub.uses_stencil_geom
            self.uses_rng = self.uses_rng or sub.uses_rng
            let_lines = "".join(f"const auto {k} = {v}; " for k, v in sub.bindings)
            idx_cpp = expr.placement.local_index_cpp()
            return (
                f"kosmic::core::configuration::sumOverOwnedElements<{expr.placement.to_cpp()}>("
                f"ctx.backend(), {self.lattice_var}, "
                f"KOSMIC_LAMBDA({idx_cpp} {expr.index_name}) -> double {{ {let_lines}return {body_cpp}; }})"
            )
        if isinstance(expr, RawCppExpr):
            return f"({expr.code})"
        raise TypeError(f"Unsupported Expr node: {type(expr).__name__}")
