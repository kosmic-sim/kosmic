from __future__ import annotations

import json
from typing import Any

from ..ir.context import KernelContext
from ..ir.expr import TimeArgRef, ensure_expr
from ..ir.laws import (
    AnalyticBackground, BackgroundSpec, ButcherEvolver, LowStorage2NEvolver,
    MinkowskiBackground, ResolvedLawTerm, SelfConsistentBackground,
    SplittingEvolver, StdlibFixedFlrwBackground,
)
from ..ir.stages import (
    AnyOfLimit, FieldInitializer, FixedTimestep, InitialClock,
    ScaleFactorLimit, Simulation, StepLimit, TimeLimit,
)
from ..ir.types import FieldRead, LatticePlacement, WriteKind
from ..ir.validate import ValidatedSimulation, validate_simulation
from .expr_cpp import CppExprEmitter, field_var_name, format_double, param_var_name


def _pascal(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_") if part)

def _field_alias(sector: str, field: str) -> str:
    return f"{_pascal(sector)}{_pascal(field)}Field"

def _sector_alias(sector: str) -> str:
    return f"{_pascal(sector)}Sector"

def _params_struct(sector: str) -> str:
    return f"{_pascal(sector)}Params"

def _readset_cpp(reads: tuple[FieldRead, ...]) -> str:
    if not reads:
        return "kosmic::core::law::ReadSet<>"
    items = [
        f"kosmic::core::law::Reads<{_sector_alias(r.sector)}, {_field_alias(r.sector, r.field)}, {r.stencil.to_cpp()}>"
        for r in reads
    ]
    return "kosmic::core::law::ReadSet<" + ", ".join(items) + ">"

def _bg_type_cpp(bg: BackgroundSpec) -> str:
    if isinstance(bg, MinkowskiBackground):
        return "kosmic::core::law::MinkowskiBackground"
    if isinstance(bg, AnalyticBackground):
        return f"kosmic::core::law::AnalyticBackground<{_pascal(bg.name)}ScaleFactorModel>"
    if isinstance(bg, SelfConsistentBackground):
        return (
            f"kosmic::core::law::SelfConsistentBackground<"
            f"{_sector_alias(bg.sector)}, {_field_alias(bg.sector, bg.a_field)}, {_field_alias(bg.sector, bg.a_dot_field)}>"
        )
    if isinstance(bg, StdlibFixedFlrwBackground):
        return f"kosmic::core::law::AnalyticBackground<{_pascal(bg.name)}StdlibFlrwModel>"
    raise TypeError(f"Unsupported BackgroundSpec: {type(bg).__name__}")


def _emit_theory_h(vs: ValidatedSimulation) -> str:
    sim = vs.sim
    ns = f"kosmic::plugins::{sim.name}"
    dim = sim.spacetime_spec.dim
    lines = [
        "#pragma once",
        "",
        "#include <Kosmic/Configuration/FieldConfiguration.h>",
        "#include <Kosmic/Lattice/LocalLattice.h>",
        "#include <Kosmic/Lattice/UniformDiscretizer.h>",
        "#include <Kosmic/Lattice/UniformLattice.h>",
        "#include <Kosmic/Spacetime/Geometry.h>",
        "#include <Kosmic/Spacetime/Spacetime.h>",
        "#include <Kosmic/Theory/Conjugate.h>",
        "#include <Kosmic/Theory/Field.h>",
        "#include <Kosmic/Theory/Sector.h>",
    ]
    for hdr in vs.stdlib_headers:
        if "FlrwBackgroundLaws.h" not in hdr:
            lines.append(f"#include <{hdr}>")
    lines += [
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        f"namespace {ns} {{",
        "",
        f"using Spacetime = kosmic::core::theory::Spacetime<{dim}u, {sim.spacetime_spec.signature.to_cpp()}>;",
        "using Geometry = kosmic::core::spacetime::EuclideanGeometry<Spacetime>;",
        "using Discretizer = kosmic::core::lattice::UniformDiscretizer<Geometry>;",
        "using GlobalLattice = kosmic::core::lattice::UniformLattice<Geometry>;",
        "using LocalLattice = kosmic::core::lattice::LocalLattice<GlobalLattice>;",
        "",
    ]

    for sec in sim.sectors:
        for f in sec.fields:
            alias = _field_alias(sec.name, f.name)
            lines.append(f'using {alias} = kosmic::core::theory::Field<"{f.name}", {f.placement.to_cpp()}, {f.value_type}>;')
            lines.append(f"static_assert(kosmic::core::theory::FieldType<{alias}>);")
        lines.append("")

        pstruct = _params_struct(sec.name)
        if sec.params:
            lines.append(f"struct {pstruct} {{")
            for p in sec.params:
                val = ("true" if p.default else "false") if p.cpp_type == "bool" else (
                    format_double(float(p.default)) if p.cpp_type == "double" else str(int(p.default))
                )
                lines.append(f"  {p.cpp_type} {p.name} = {val};")
            lines.append("};")
        else:
            lines.append(f"using {pstruct} = kosmic::core::theory::NoParameters;")
        lines.append("")

        fset = ", ".join(_field_alias(sec.name, f.name) for f in sec.fields)
        cset = ", ".join(
            f"kosmic::core::theory::Conjugate<{_field_alias(sec.name, c.coordinate)}, {_field_alias(sec.name, c.momentum)}>"
            for c in sec.conjugates
        )
        salias = _sector_alias(sec.name)
        lines.append(
            f'using {salias} = kosmic::core::theory::Sector<"{sec.name}", '
            f"kosmic::core::theory::FieldSet<{fset}>, "
            f"kosmic::core::theory::ConjugateSet<{cset}>, {pstruct}>;"
        )
        lines.append(f"static_assert(kosmic::core::theory::SectorType<{salias}>);")
        lines.append("")

    all_sec_list = ", ".join(_sector_alias(s.name) for s in sim.sectors)
    lines.append("template <kosmic::core::execution::BackendType BackendT>")
    lines.append(f"using FullConfig = kosmic::core::configuration::FieldConfiguration<LocalLattice, BackendT, {all_sec_list}>;")
    for i, vst in enumerate(vs.stages):
        st_secs = ", ".join(_sector_alias(sn) for sn in vst.sector_names)
        lines.append("template <kosmic::core::execution::BackendType BackendT>")
        lines.append(f"using Stage{i}Config = kosmic::core::configuration::FieldConfiguration<LocalLattice, BackendT, {st_secs}>;")
    lines += ["", f"}} // namespace {ns}", ""]
    return "\n".join(lines)


def _emit_law_term(rt: ResolvedLawTerm, struct_name: str) -> list[str]:
    em = CppExprEmitter(config_var="config", lattice_var="lat", interior_operators=(rt.placement == LatticePlacement.SITE))
    expr_cpp = em.emit(rt.expr)
    idx_cpp = rt.placement.local_index_cpp()
    writes_cpp = (
        f"kosmic::core::law::WriteSet<{rt.write_kind.to_cpp_template()}<"
        f"{_sector_alias(rt.sector)}, {_field_alias(rt.sector, rt.target_field)}>>"
    )
    lines = [
        f"struct {struct_name} {{",
        f"  using reads = {_readset_cpp(rt.reads)};",
        f"  using writes = {writes_cpp};",
        "",
    ]

    if rt.write_kind == WriteKind.MOMENTUM:
        sig = "  template <typename Context, typename Config>\n  void kick(Context& ctx, Config& config, double scale) const {"
        dst_cfg = "config"
    elif rt.write_kind == WriteKind.COORDINATE:
        sig = "  template <typename Context, typename Config>\n  void drift(Context& ctx, Config& config, double scale) const {"
        dst_cfg = "config"
    else:
        sig = "  template <typename Context, typename Config>\n  void accumulate(Context& ctx, const Config& config, Config& rates, double scale) const {"
        dst_cfg = "rates"

    lines.append(sig)
    lines.append("    (void)ctx;")
    lines.append("    const auto& lat = config.lattice();")
    lines.append("    (void)lat;")
    if em.uses_stencil_geom:
        lines.append("    const auto sgeom = kosmic::core::operators::stencilGeometry(lat);")
    for sn, fn in sorted(em.used_fields):
        lines.append(f"    const auto {field_var_name(sn, fn)} = config.template field<{_sector_alias(sn)}, {_field_alias(sn, fn)}>();")
    lines.append(f"    const auto dst = {dst_cfg}.template field<{_sector_alias(rt.sector)}, {_field_alias(rt.sector, rt.target_field)}>();")
    for sn in sorted(em.used_params):
        lines.append(f"    const auto {param_var_name(sn)} = config.template sector<{_sector_alias(sn)}>().parameters;")

    if rt.placement == LatticePlacement.HOMOGENEOUS:
        lines.append(f"    const {idx_cpp} s{{0u}};")
        lines.append("    (void)s;")
        for k, v in em.bindings:
            lines.append(f"    const auto {k} = {v};")
        lines.append(f"    dst(s) += scale * ({expr_cpp});")
    else:
        lines.append(f"    kosmic::core::configuration::forEachOwnedElement<{rt.placement.to_cpp()}>(ctx.backend(), lat, KOSMIC_LAMBDA({idx_cpp} s) {{")
        for k, v in em.bindings:
            lines.append(f"      const auto {k} = {v};")
        lines.append(f"      dst(s) += scale * ({expr_cpp});")
        lines.append("    });")

    lines += ["  }", "};", ""]
    return lines


def _emit_laws_h(vs: ValidatedSimulation) -> str:
    sim = vs.sim
    ns = f"kosmic::plugins::{sim.name}"
    lines = [
        "#pragma once",
        "",
        f'#include "{sim.name}/Theory.h"',
        "",
        "#include <Kosmic/Configuration/Traversal.h>",
        "#include <Kosmic/Evolution/RungeKuttaEvolver.h>",
        "#include <Kosmic/Evolution/SplittingEvolver.h>",
        "#include <Kosmic/Law/BackgroundLaw.h>",
        "#include <Kosmic/Law/DynamicalLaw.h>",
        "#include <Kosmic/Law/RateLaw.h>",
        "#include <Kosmic/Law/SeparableHamiltonianLaw.h>",
        "#include <Kosmic/Operators/FiniteDifference.h>",
        "#include <Kosmic/Operators/StencilGeometry.h>",
        "#include <Kosmic/Utils/Portability.h>",
    ]
    if "Kosmic/Stdlib/Background/FlrwBackgroundLaws.h" in vs.stdlib_headers:
        lines.append("#include <Kosmic/Stdlib/Background/FlrwBackgroundLaws.h>")
    lines += ["", "#include <array>", "#include <cmath>", "#include <cstddef>", "", f"namespace {ns} {{", ""]

    seen_models: set[str] = set()
    bgs = [sim.default_background] + [
        st.spec.stage_evolver.background
        for st in vs.stages
        if st.spec.stage_evolver is not None and st.spec.stage_evolver.background is not None
    ]
    for bg in bgs:
        if isinstance(bg, AnalyticBackground) and bg.name not in seen_models:
            seen_models.add(bg.name)
            mname = f"{_pascal(bg.name)}ScaleFactorModel"
            t_arg = TimeArgRef()
            em_a = CppExprEmitter()
            a_cpp = em_a.emit(ensure_expr(bg.scale_factor(t_arg) if callable(bg.scale_factor) else bg.scale_factor))
            em_ad = CppExprEmitter()
            ad_cpp = em_ad.emit(ensure_expr(bg.scale_factor_rate(t_arg) if callable(bg.scale_factor_rate) else bg.scale_factor_rate))
            lines += [
                f"struct {mname} {{",
                f"  double scaleFactor(double t) const {{ (void)t; return {a_cpp}; }}",
                f"  double scaleFactorRate(double t) const {{ (void)t; return {ad_cpp}; }}",
                "};",
                f"static_assert(kosmic::core::law::ScaleFactorModel<{mname}>);",
                "",
            ]
        elif isinstance(bg, StdlibFixedFlrwBackground) and bg.name not in seen_models:
            seen_models.add(bg.name)
            mname = f"{_pascal(bg.name)}StdlibFlrwModel"
            factory = {"radiation": "radiation", "matter": "matter", "de_sitter": "deSitter"}[bg.mode]
            lines += [
                f"struct {mname} {{",
                f"  kosmic::stdlib::background::FixedFlrwBackground inner = "
                f"kosmic::stdlib::background::FixedFlrwBackground::{factory}("
                f"{format_double(bg.a0)}, {format_double(bg.h0)}, {format_double(bg.t0)}, "
                f"kosmic::stdlib::background::FlrwTimeCoordinate::{bg.time_coord});",
                "  double scaleFactor(double t) const { return inner.evaluate(t).a; }",
                "  double scaleFactorRate(double t) const { return inner.evaluate(t).a_prime; }",
                "};",
                f"static_assert(kosmic::core::law::ScaleFactorModel<{mname}>);",
                "",
            ]

    for i, vst in enumerate(vs.stages):
        term_names: list[str] = []
        for j, rt in enumerate(vst.law_terms):
            sname = f"Stage{i}_{_pascal(rt.name)}_{j}"
            term_names.append(sname)
            lines.extend(_emit_law_term(rt, sname))
        if len(term_names) == 1:
            lines.append(f"using Stage{i}Law = {term_names[0]};")
        else:
            lines.append(f"using Stage{i}Law = kosmic::core::law::LawSum<{', '.join(term_names)}>;")
        lines.append(f"static_assert(kosmic::core::law::DynamicalLaw<Stage{i}Law>);")
        lines.append("")

    lines += [f"}} // namespace {ns}", ""]
    return "\n".join(lines)


def _emit_strategies_h(vs: ValidatedSimulation) -> str:
    sim = vs.sim
    ns = f"kosmic::plugins::{sim.name}"
    dim = sim.spacetime_spec.dim
    lines = [
        "#pragma once",
        "",
        f'#include "{sim.name}/Theory.h"',
        "",
        "#include <Kosmic/Configuration/Traversal.h>",
        "#include <Kosmic/Operators/FiniteDifference.h>",
        "#include <Kosmic/Operators/StencilGeometry.h>",
        "#include <Kosmic/Setup/Initializer.h>",
        "#include <Kosmic/Simulation/Transition.h>",
        "#include <Kosmic/Stage/Constraint.h>",
        "#include <Kosmic/Stage/StageLimit.h>",
        "#include <Kosmic/Stage/TimeStepController.h>",
        "#include <Kosmic/Strategy/Sequence.h>",
        "#include <Kosmic/Utils/CounterRNG.h>",
        "#include <Kosmic/Utils/Gaussian.h>",
        "#include <Kosmic/Utils/Portability.h>",
        "",
        "#include <cmath>",
        "#include <cstdint>",
        "#include <string_view>",
        "",
        f"namespace {ns} {{",
        "",
    ]

    init_types: list[str] = []
    init_ctors: list[str] = []

    for idx, init in enumerate(sim.initializers):
        if isinstance(init, InitialClock):
            init_types.append("kosmic::core::setup::InitialClock<Config>")
            init_ctors.append(
                f"kosmic::core::setup::InitialClock<Config>{{{format_double(init.t)}, {format_double(init.a)}, {format_double(init.a_dot)}}}"
            )
        elif isinstance(init, FieldInitializer):
            sname = f"Init_{_pascal(init.name)}_{idx}"
            init_types.append(f"{sname}<Config>")
            init_ctors.append(f"{sname}<Config>{{}}")
            lines += [
                "template <typename Config>",
                f"struct {sname} {{",
                "  using input = Config;",
                "  using output = Config;",
                "",
                "  template <typename Context>",
                "  void apply(Context& ctx, Config& config) const {",
                "    (void)ctx;",
                "    const auto& lat = config.lattice();",
                "    (void)lat;",
            ]
            for a in init.assignments:
                sec = vs.sector_map[a.sector]
                fspec = sec.field_map()[a.field]
                kctx = KernelContext(vs.sector_map, dim, placement=fspec.placement, index_name="s")
                raw = a.value(kctx) if callable(a.value) else a.value
                em = CppExprEmitter(config_var="config", lattice_var="lat")
                e_cpp = em.emit(ensure_expr(raw))
                idx_cpp = fspec.placement.local_index_cpp()
                lines.append("    {")
                if em.uses_stencil_geom:
                    lines.append("      const auto sgeom = kosmic::core::operators::stencilGeometry(lat);")
                for sn, fn in sorted(em.used_fields):
                    lines.append(f"      const auto {field_var_name(sn, fn)} = config.template field<{_sector_alias(sn)}, {_field_alias(sn, fn)}>();")
                for sn in sorted(em.used_params):
                    lines.append(f"      const auto {param_var_name(sn)} = config.template sector<{_sector_alias(sn)}>().parameters;")
                lines.append(f"      const auto dst = config.template field<{_sector_alias(a.sector)}, {_field_alias(a.sector, a.field)}>();")
                if fspec.placement == LatticePlacement.HOMOGENEOUS:
                    lines.append(f"      const {idx_cpp} s{{0u}}; (void)s;")
                    for k, v in em.bindings:
                        lines.append(f"      const auto {k} = {v};")
                    lines.append(f"      dst(s) = {e_cpp};")
                else:
                    lines.append(f"      kosmic::core::configuration::forEachOwnedElement<{fspec.placement.to_cpp()}>(ctx.backend(), lat, KOSMIC_LAMBDA({idx_cpp} s) {{")
                    for k, v in em.bindings:
                        lines.append(f"        const auto {k} = {v};")
                    lines.append(f"        dst(s) = {e_cpp};")
                    lines.append("      });")
                lines.append("    }")
            lines += ["  }", "};", ""]

    if init_types:
        lines.append("template <typename Config>")
        lines.append(f"using InitializerSequence = kosmic::core::strategy::Sequence<{', '.join(init_types)}>;")
        lines.append("template <typename Config>")
        lines.append("inline InitializerSequence<Config> makeInitializers() {")
        lines.append(f"  return InitializerSequence<Config>{{{', '.join(init_ctors)}}};")
        lines.append("}")
        lines.append("")

    for i, vst in enumerate(vs.stages):
        for j, vc in enumerate(vst.constraints):
            cname = f"Stage{i}Constraint_{_pascal(vc.spec.name)}_{j}"
            em = CppExprEmitter(config_var="config", lattice_var="lat")
            e_cpp = em.emit(vc.expr)
            lines += [
                f"struct {cname} {{",
                f"  using reads = {_readset_cpp(vc.reads)};",
                f'  static constexpr std::string_view name = "{vc.spec.name}";',
                "",
                "  template <typename Context, typename Config>",
                "  double evaluate(Context& ctx, const Config& config) const {",
                "    (void)ctx;",
                "    const auto& lat = config.lattice();",
                "    (void)lat;",
            ]
            if em.uses_stencil_geom:
                lines.append("    const auto sgeom = kosmic::core::operators::stencilGeometry(lat);")
            for sn, fn in sorted(em.used_fields):
                lines.append(f"    const auto {field_var_name(sn, fn)} = config.template field<{_sector_alias(sn)}, {_field_alias(sn, fn)}>();")
            for sn in sorted(em.used_params):
                lines.append(f"    const auto {param_var_name(sn)} = config.template sector<{_sector_alias(sn)}>().parameters;")
            for k, v in em.bindings:
                lines.append(f"    const auto {k} = {v};")
            lines += [f"    return {e_cpp};", "  }", "};", ""]

    lines += [f"}} // namespace {ns}", ""]
    return "\n".join(lines)


def _limit_cpp(lim: Any) -> tuple[str, str]:
    if isinstance(lim, TimeLimit):
        return ("kosmic::core::stage::TimeLimit", f"kosmic::core::stage::TimeLimit{{{format_double(lim.t_end)}}}")
    if isinstance(lim, ScaleFactorLimit):
        return ("kosmic::core::stage::ScaleFactorLimit", f"kosmic::core::stage::ScaleFactorLimit{{{format_double(lim.a_end)}}}")
    if isinstance(lim, StepLimit):
        return ("kosmic::core::stage::StepLimit", f"kosmic::core::stage::StepLimit{{{int(lim.steps)}ull}}")
    if isinstance(lim, AnyOfLimit):
        sub = [_limit_cpp(x) for x in lim.limits]
        t = "kosmic::core::stage::AnyOf<" + ", ".join(s[0] for s in sub) + ">"
        v = f"{t}{{std::tuple{{{', '.join(s[1] for s in sub)}}}}}"
        return (t, v)
    raise TypeError(f"Unsupported StageLimit: {type(lim).__name__}")


def _emit_simulation_h(vs: ValidatedSimulation) -> str:
    sim = vs.sim
    ns = f"kosmic::plugins::{sim.name}"
    dim = sim.spacetime_spec.dim
    dom, grid = sim.domain_spec, sim.grid_spec
    assert dom is not None and grid is not None

    lines = [
        "#pragma once",
        "",
        f'#include "{sim.name}/Theory.h"',
        f'#include "{sim.name}/Laws.h"',
        f'#include "{sim.name}/Strategies.h"',
        "",
        "#include <Kosmic/Context/BoundaryCondition.h>",
        "#include <Kosmic/Context/SingleProcessContext.h>",
        "#include <Kosmic/Setup/SimulationSetup.h>",
        "#include <Kosmic/Simulation/SimulationSpec.h>",
        "#include <Kosmic/Simulation/Simulator.h>",
        "#include <Kosmic/Stage/LatticeStrategy.h>",
        "#include <Kosmic/Stage/Stage.h>",
        "",
        "#include <array>",
        "#include <optional>",
        "#include <tuple>",
        "",
        f"namespace {ns} {{",
        "",
    ]

    stage_types: list[str] = []
    stage_ctors: list[str] = []

    for i, vst in enumerate(vs.stages):
        ev = vst.spec.stage_evolver
        bg = ev.background or sim.default_background
        bg_cpp = _bg_type_cpp(bg)

        if isinstance(ev, SplittingEvolver):
            scheme_cpp = ev.scheme.builtin_cpp or ev.scheme.name
            ev_type = f"kosmic::core::evolution::SplittingEvolver<Stage{i}Config<BackendT>, Stage{i}Law, {bg_cpp}, {scheme_cpp}>"
        elif isinstance(ev, ButcherEvolver):
            tab_cpp = ev.tableau.builtin_cpp or ev.tableau.name
            ev_type = f"kosmic::core::evolution::ButcherEvolver<Stage{i}Config<BackendT>, Stage{i}Law, {bg_cpp}, {tab_cpp}>"
        else:
            sch_cpp = ev.scheme.builtin_cpp or ev.scheme.name
            ev_type = f"kosmic::core::evolution::LowStorage2NEvolver<Stage{i}Config<BackendT>, Stage{i}Law, {bg_cpp}, {sch_cpp}>"

        lim_t, lim_v = _limit_cpp(vst.spec.stage_limit)
        ts = vst.spec.stage_timestep
        if isinstance(ts, FixedTimestep):
            ts_t = "kosmic::core::stage::FixedTimestep"
            ts_v = f"kosmic::core::stage::FixedTimestep{{{format_double(ts.dt)}}}"
        else:
            raise TypeError(f"Unsupported TimestepController: {type(ts).__name__}")

        c_types = [f"Stage{i}Constraint_{_pascal(vc.spec.name)}_{j}" for j, vc in enumerate(vst.constraints)]
        c_suffix = (", " + ", ".join(c_types)) if c_types else ""
        c_inits = [
            f"kosmic::core::stage::ScheduledConstraint<{ct}>{{{ct}{{}}, "
            f"kosmic::core::stage::ConstraintPolicy{{{format_double(vc.spec.tolerance)}, "
            f"{vc.spec.on_violation.to_cpp()}, {int(vc.spec.every)}ull}}}}"
            for ct, vc in zip(c_types, vst.constraints)
        ]

        lines.append("template <kosmic::core::execution::BackendType BackendT>")
        lines.append(
            f"using Stage{i}Spec = kosmic::core::stage::StageSpec<"
            f"Stage{i}Config<BackendT>, {ev_type}, "
            f"kosmic::core::stage::FixedLattice<Stage{i}Config<BackendT>>, "
            f"{lim_t}, {ts_t}{c_suffix}>;"
        )
        stage_types.append(f"Stage{i}Spec<BackendT>")
        stage_ctors.append(
            f'Stage{i}Spec<BackendT>{{"{vst.spec.name}", '
            f"{ev_type}{{Stage{i}Law{{}}, {bg_cpp}{{}}}}, "
            f"kosmic::core::stage::FixedLattice<Stage{i}Config<BackendT>>{{}}, "
            f"{lim_v}, {ts_v}, std::tuple{{{', '.join(c_inits)}}}}}"
        )

    trans_types = [f"kosmic::core::simulation::PassThrough<Stage{i}Config<BackendT>>" for i in range(len(vs.stages) - 1)]
    trans_ctors = [f"{tt}{{}}" for tt in trans_types]

    lines += [
        "",
        "template <kosmic::core::execution::BackendType BackendT>",
        f"using Spec = kosmic::core::simulation::SimulationSpec<std::tuple<{', '.join(stage_types)}>, std::tuple<{', '.join(trans_types)}>>;",
        "",
        "template <kosmic::core::execution::BackendType BackendT>",
        "inline Spec<BackendT> makeSimulationSpec() {",
        f"  return Spec<BackendT>{{std::tuple{{{', '.join(stage_ctors)}}}, std::tuple{{{', '.join(trans_ctors)}}}}};",
        "}",
        "",
        f"inline kosmic::core::context::BoundaryPolicies<{dim}u> makeBoundaryPolicies() {{",
        f"  kosmic::core::context::BoundaryPolicies<{dim}u> p{{}};",
    ]
    if dom.boundaries is not None:
        for a, (lo, hi) in enumerate(dom.boundaries):
            lines.append(f"  p[{a}u][0u] = {{{lo.kind.to_cpp()}, {format_double(lo.value)}}};")
            lines.append(f"  p[{a}u][1u] = {{{hi.kind.to_cpp()}, {format_double(hi.value)}}};")
    lines += ["  return p;", "}", ""]

    s0_secs = ", ".join(_sector_alias(sn) for sn in vs.stages[0].sector_names)
    pgrid = grid.process_grid if grid.process_grid is not None else tuple(1 for _ in range(dim))
    gw_cpp = (
        f"std::array<std::size_t, {dim}u>{{{', '.join(f'{g}ull' for g in grid.ghost_width)}}}"
        if grid.ghost_width is not None
        else "std::nullopt"
    )
    param_inits = ", ".join(f"{_params_struct(sn)}{{}}" for sn in vs.stages[0].sector_names)

    lines += [
        "template <kosmic::core::execution::BackendType BackendT>",
        f"inline kosmic::core::setup::SetupRequest<Discretizer, BackendT, {s0_secs}> makeSetupRequest(BackendT backend) {{",
        f"  kosmic::core::spacetime::CoordinateDomain<{dim}u> dom;",
        f"  dom.lower = {{{', '.join(format_double(x) for x in dom.lower)}}};",
        f"  dom.upper = {{{', '.join(format_double(x) for x in dom.upper)}}};",
        f"  dom.periodic = {{{', '.join('true' if b else 'false' for b in dom.periodic)}}};",
        "  const Geometry geom(dom);",
        f"  return kosmic::core::setup::SetupRequest<Discretizer, BackendT, {s0_secs}>{{",
        "      .discretizer = Discretizer{},",
        f"      .discretization = kosmic::core::lattice::Discretization<Geometry, kosmic::core::lattice::UniformParameters<{dim}u>>"
        f"{{geom, kosmic::core::lattice::UniformParameters<{dim}u>{{{{{', '.join(f'{n}ull' for n in grid.extents)}}}}}}},",
        f"      .processGrid = {{{', '.join(f'{p}ull' for p in pgrid)}}},",
        f"      .ghostWidth = {gw_cpp},",
        "      .backend = std::move(backend),",
        "      .clock = kosmic::core::configuration::Clock{},",
        f"      .parameters = std::tuple{{{param_inits}}}}};",
        "}",
        "",
        f"inline constexpr unsigned kDerivedGhostWidth = {vs.required_ghost_width}u;",
        "",
        f"}} // namespace {ns}",
        "",
    ]
    return "\n".join(lines)


def emit_manifest(vs: ValidatedSimulation) -> dict[str, Any]:
    sim = vs.sim
    return {
        "schema_version": "2.0",
        "plugin_name": sim.name,
        "cpp_standard": "c++20",
        "artifact_kind": "header_only",
        "required_modules": {
            "core": ["Kosmic::Core"],
            "stdlib": list(vs.stdlib_modules),
        },
        "headers": [
            f"include/{sim.name}/Theory.h",
            f"include/{sim.name}/Laws.h",
            f"include/{sim.name}/Strategies.h",
            f"include/{sim.name}/Simulation.h",
        ],
        "derived_ghost_width": vs.required_ghost_width,
        "spacetime": {"dim": sim.spacetime_spec.dim, "signature": sim.spacetime_spec.signature.value},
        "sectors": [
            {
                "name": s.name,
                "fields": [{"name": f.name, "placement": f.placement.value, "value_type": f.value_type} for f in s.fields],
                "conjugates": [{"coordinate": c.coordinate, "momentum": c.momentum} for c in s.conjugates],
                "parameters": {p.name: p.default for p in s.params},
            }
            for s in sim.sectors
        ],
        "stages": [st.spec.name for st in vs.stages],
    }


def generate_headers(sim: Simulation) -> dict[str, str]:
    vs = validate_simulation(sim)
    return {
        f"include/{sim.name}/Theory.h": _emit_theory_h(vs),
        f"include/{sim.name}/Laws.h": _emit_laws_h(vs),
        f"include/{sim.name}/Strategies.h": _emit_strategies_h(vs),
        f"include/{sim.name}/Simulation.h": _emit_simulation_h(vs),
        "kosmic_plugin.json": json.dumps(emit_manifest(vs), indent=2) + "\n",
    }
