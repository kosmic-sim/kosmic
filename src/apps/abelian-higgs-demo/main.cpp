#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Evolution/RungeKuttaEvolver.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformDiscretizer.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Plugins/AbelianHiggs/AbelianHiggsConstraints.h>
#include <Kosmic/Plugins/AbelianHiggs/AbelianHiggsInitializer.h>
#include <Kosmic/Plugins/AbelianHiggs/AbelianHiggsLaw.h>
#include <Kosmic/Plugins/AbelianHiggs/AbelianHiggsSector.h>
#include <Kosmic/Plugins/Friedmann/FriedmannConstraints.h>
#include <Kosmic/Plugins/Friedmann/FriedmannInitializer.h>
#include <Kosmic/Plugins/Friedmann/FriedmannLaw.h>
#include <Kosmic/Plugins/Friedmann/FriedmannSector.h>
#include <Kosmic/Setup/Initializer.h>
#include <Kosmic/Setup/SimulationSetup.h>
#include <Kosmic/Simulation/SimulationSpec.h>
#include <Kosmic/Simulation/Simulator.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Stage/Stage.h>
#include <Kosmic/Strategy/Sequence.h>

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

// Hand-wired end-to-end run of self-consistent FLRW Abelian-Higgs U(1):
// writes CosmoLattice v2.0-compatible average_*.txt files for direct validation
// alongside live stdout diagnostics (scale factor, energy components, Gauss law,
// and First Friedmann residual).

namespace k = kosmic::core;
namespace ah = kosmic::plugins::abelian_higgs;
namespace friedmann = kosmic::plugins::friedmann;

using Space = k::theory::Spacetime<3, k::theory::MetricSignature::MOSTLY_PLUS>;
using Geometry = k::spacetime::EuclideanGeometry<Space>;
using Discretizer = k::lattice::UniformDiscretizer<Geometry>;
using Backend = k::execution::SerialBackend;
using Context = k::context::SerialContext<3>;
using Config =
    k::setup::ConfigurationFor<Discretizer, Backend, ah::AbelianHiggsSector, friedmann::FriedmannSector>;

using MatterLaw = ah::AbelianHiggsRateLaw;
using MetricLaw = friedmann::FriedmannLaw<MatterLaw, ah::AbelianHiggsEnergyReads>;
using CoupledLaw = k::law::LawSum<MatterLaw, MetricLaw>;
using HubbleGuard = friedmann::FriedmannConstraint<MatterLaw, ah::AbelianHiggsEnergyReads>;

using Evolver =
    k::evolution::LowStorageRK4Evolver<Config, CoupledLaw, friedmann::FriedmannBackground>;
using Stage = k::stage::StageSpec<Config, Evolver, k::strategy::Identity<Config>, k::stage::StepLimit,
                                  k::stage::FixedTimestep, ah::GaussLawConstraint, HubbleGuard>;
using Spec = k::simulation::SimulationSpec<std::tuple<Stage>, std::tuple<>>;

/// Emits CosmoLattice v2.0-compatible average_*.txt files.
struct CosmoLatticeRecorder {
  std::uint64_t every = 100;
  std::ofstream fEnergies;
  std::ofstream fScalarNorm;
  std::ofstream fU1Norm;
  std::ofstream fGauss;
  std::ofstream fScaleFactor;
  std::ofstream fEnergyCons;

  explicit CosmoLatticeRecorder(std::uint64_t stride, const std::string& prefix = "")
      : every(stride),
        fEnergies(prefix + "average_energies.txt"),
        fScalarNorm(prefix + "average_norm_cmplx_scalar_0.txt"),
        fU1Norm(prefix + "average_norm_U1_0.txt"),
        fGauss(prefix + "average_gauss_U1_0.txt"),
        fScaleFactor(prefix + "average_scale_factor.txt"),
        fEnergyCons(prefix + "average_energy_conservation.txt") {
    for (auto* f : {&fEnergies, &fScalarNorm, &fU1Norm, &fGauss, &fScaleFactor, &fEnergyCons}) {
      *f << std::scientific << std::setprecision(12);
    }
    fEnergies << "# t E_K(phi) E_G(phi) E_K(A) E_G(A) E_V rho\n";
    fScalarNorm << "# t <|phi|> <|phi'|> <|phi|^2> <|phi'|^2> rms(|phi|) rms(|phi'|)\n";
    fU1Norm << "# t <|E|> <|B|> <|E|^2> <|B|^2> rms(|E|) rms(|B|)\n";
    fGauss << "# t rel_gauss diff_rms sum_rms\n";
    fScaleFactor << "# t a a' H\n";
    fEnergyCons << "# t (LHS-RHS)/(LHS+RHS) LHS RHS\n";
  }

  template <typename Ctx, typename Cfg>
  void record(Ctx& ctx, const Cfg& config) {
    if (config.clock.step % every == 0) emit(ctx, config);
  }

  template <typename Ctx, typename Cfg>
  void recordFinal(Ctx& ctx, const Cfg& config) {
    emit(ctx, config);
  }

private:
  static double rmsFromMoments(double mean, double meanSq) {
    const double var = meanSq - mean * mean;
    return var > 0.0 ? std::sqrt(var) : 0.0;
  }

  template <typename Ctx, typename Cfg>
  void emit(Ctx& ctx, const Cfg& config) {
    Cfg view = config;
    ctx.template synchronize<ah::AbelianHiggsEnergyReads>(view);

    const double t = view.clock.t;
    const double a = ctx.hostRead(view.template field<friedmann::FriedmannSector, friedmann::ScaleFactor>());
    const double aDot =
        ctx.hostRead(view.template field<friedmann::FriedmannSector, friedmann::ScaleFactorDot>());
    const double H = aDot / a;
    const double mPl = view.template sector<friedmann::FriedmannSector>().parameters.mPl;

    // 1. Energies (average_energies.txt)
    const auto en = ah::computeEnergies(ctx, view);
    const double rho = en.total();
    fEnergies << t << ' ' << en.scalarKinetic << ' ' << en.scalarGradient << ' '
              << en.gaugeElectric << ' ' << en.gaugeMagnetic << ' ' << en.potential << ' '
              << rho << '\n';

    // 2. Complex scalar norms (average_norm_cmplx_scalar_0.txt)
    using L = typename Cfg::lattice_type;
    const L l = view.lattice();
    const auto g = k::operators::stencilGeometry(l);
    const auto phi = view.template field<ah::AbelianHiggsSector, ah::HiggsPhi>();
    const auto pi = view.template field<ah::AbelianHiggsSector, ah::HiggsPi>();
    const auto A = view.template field<ah::AbelianHiggsSector, ah::GaugeA>();
    const auto piA = view.template field<ah::AbelianHiggsSector, ah::GaugePi>();
    const double volume = static_cast<double>(l.global().validSiteCount());
    const double invA = 1.0 / a;
    const double invA3 = invA * invA * invA;
    using Site = typename std::remove_cvref_t<decltype(phi)>::index;
    const auto& b = ctx.backend();

    const double meanAbsPhi = k::configuration::sumOverOwnedElements<k::lattice::LatticePlacement::SITE>(
                                  b, l, KOSMIC_LAMBDA(Site s) { return std::abs(phi(s)); }) /
                              volume;
    const double meanSqPhi = k::configuration::sumOverOwnedElements<k::lattice::LatticePlacement::SITE>(
                                 b, l, KOSMIC_LAMBDA(Site s) { return k::operators::normSquared(phi(s)); }) /
                             volume;
    const double meanAbsPhiDot =
        k::configuration::sumOverOwnedElements<k::lattice::LatticePlacement::SITE>(
            b, l, KOSMIC_LAMBDA(Site s) { return std::abs(pi(s)) * invA3; }) /
        volume;
    const double meanSqPhiDot =
        k::configuration::sumOverOwnedElements<k::lattice::LatticePlacement::SITE>(
            b, l, KOSMIC_LAMBDA(Site s) { return k::operators::normSquared(pi(s)) * invA3 * invA3; }) /
        volume;

    fScalarNorm << t << ' ' << meanAbsPhi << ' ' << meanAbsPhiDot << ' ' << meanSqPhi << ' '
                << meanSqPhiDot << ' ' << rmsFromMoments(meanAbsPhi, meanSqPhi) << ' '
                << rmsFromMoments(meanAbsPhiDot, meanSqPhiDot) << '\n';

    // 3. U(1) electric & magnetic norms (average_norm_U1_0.txt)
    const double meanAbsE = k::configuration::sumOverOwnedElements<k::lattice::LatticePlacement::SITE>(
                                b, l, KOSMIC_LAMBDA(Site s) {
                                  double e2 = 0.0;
                                  for (std::size_t i = 0; i < 3; ++i) {
                                    const double ei = piA(l.link(s, i)) * invA;
                                    e2 += ei * ei;
                                  }
                                  return std::sqrt(e2);
                                }) /
                            volume;
    const double meanSqE = k::configuration::sumOverOwnedElements<k::lattice::LatticePlacement::SITE>(
                               b, l, KOSMIC_LAMBDA(Site s) {
                                 double e2 = 0.0;
                                 for (std::size_t i = 0; i < 3; ++i) {
                                   const double ei = piA(l.link(s, i)) * invA;
                                   e2 += ei * ei;
                                 }
                                 return e2;
                               }) /
                           volume;
    const double meanAbsB = k::configuration::sumOverOwnedElements<k::lattice::LatticePlacement::SITE>(
                                b, l, KOSMIC_LAMBDA(Site s) {
                                  const double bx = ah::detail::fieldStrength(l, g, A, s, 1, 2);
                                  const double by = ah::detail::fieldStrength(l, g, A, s, 2, 0);
                                  const double bz = ah::detail::fieldStrength(l, g, A, s, 0, 1);
                                  return std::sqrt(bx * bx + by * by + bz * bz);
                                }) /
                            volume;
    const double meanSqB = k::configuration::sumOverOwnedElements<k::lattice::LatticePlacement::SITE>(
                               b, l, KOSMIC_LAMBDA(Site s) {
                                 const double bx = ah::detail::fieldStrength(l, g, A, s, 1, 2);
                                 const double by = ah::detail::fieldStrength(l, g, A, s, 2, 0);
                                 const double bz = ah::detail::fieldStrength(l, g, A, s, 0, 1);
                                 return bx * bx + by * by + bz * bz;
                               }) /
                           volume;

    fU1Norm << t << ' ' << meanAbsE << ' ' << meanAbsB << ' ' << meanSqE << ' ' << meanSqB << ' '
            << rmsFromMoments(meanAbsE, meanSqE) << ' ' << rmsFromMoments(meanAbsB, meanSqB) << '\n';

    // 4. U(1) Gauss law (average_gauss_U1_0.txt)
    const auto gauss = ah::evaluateGaussLaw(ctx, view);
    fGauss << t << ' ' << gauss.relative << ' ' << gauss.diffRms << ' ' << gauss.sumRms << '\n';

    // 5. Scale factor (average_scale_factor.txt)
    fScaleFactor << t << ' ' << a << ' ' << aDot << ' ' << H << '\n';

    // 6. Energy / Friedmann conservation (average_energy_conservation.txt)
    const double lhs = 3.0 * mPl * mPl * H * H;
    const double rhs = rho;
    const double friedRel = (lhs - rhs) / (lhs + rhs);
    fEnergyCons << t << ' ' << friedRel << ' ' << lhs << ' ' << rhs << '\n';

    std::printf(
        "step %5llu  t %7.3f  a %8.5f  rho %.4e  E_E %.3e  E_M %.3e  gauss %.2e  fried %.2e\n",
        static_cast<unsigned long long>(view.clock.step), t, a, rho, en.gaugeElectric,
        en.gaugeMagnetic, gauss.relative, std::abs(lhs - rhs) / rhs);
  }
};

struct StdoutLogger {
  void log(k::stage::LogLevel, std::string_view message) {
    std::printf("[log] %.*s\n", static_cast<int>(message.size()), message.data());
  }
  void violation(const k::stage::Violation& v) {
    std::printf("[violation] %.*s residual %.3e > tolerance %.3e at step %llu\n",
                static_cast<int>(v.name.size()), v.name.data(), v.residual, v.tolerance,
                static_cast<unsigned long long>(v.step));
  }
};

int main() {
  // ── Physical and numerical parameters ────────────────────────────────────
  // Matches CosmoLattice v2.0 lphi4U1 (V = lambda |phi|^4, alpha = 0, f_* = omega_* = 1).
  constexpr std::size_t N = 24;
  constexpr double boxLength = 12.0;  // dx = 0.5
  constexpr double dt = 0.01;
  constexpr std::uint64_t steps = 1200;

  // ── Setup ────────────────────────────────────────────────────────────────
  Geometry geometry(k::spacetime::periodicBox<3>(boxLength));

  k::setup::SetupRequest<Discretizer, Backend, ah::AbelianHiggsSector, friedmann::FriedmannSector>
      request{
          .discretizer = {},
          .discretization = {geometry, k::lattice::UniformParameters<3>{{N, N, N}}},
          .processGrid = {1, 1, 1},
          .ghostWidth = std::nullopt,
          .backend = Backend{},
          .clock = {},
          .parameters = {ah::AbelianHiggsParameters{.mass2 = 0.0, .lambda = 1.0, .vev = 0.0, .charge = 0.5},
                         friedmann::FriedmannParameters{.mPl = 2.0}},
      };

  Context ctx{Backend{}};

  using InitSeq = k::strategy::Sequence<
      k::setup::InitialClock<Config>,
      ah::AbelianHiggsInitializer<Config>,
      friedmann::FriedmannInitializer<Config, MatterLaw, ah::AbelianHiggsEnergyReads>>;

  InitSeq initializer(
      k::setup::InitialClock<Config>{},
      ah::AbelianHiggsInitializer<Config>{
          .phi0 = {1.0, 0.0}, .piRatio = 0.0, .phiAmplitude = 0.0, .gaugeAmplitude = 0.0, .seed = 20261205},
      friedmann::FriedmannInitializer<Config, MatterLaw, ah::AbelianHiggsEnergyReads>{
          .matter = MatterLaw{}, .a0 = 1.0});

  auto setup = k::setup::initialize<Spec>(request, initializer, ctx);
  Config& config = setup.configuration;

  // ── Simulation specification ─────────────────────────────────────────────
  const CoupledLaw dynamics{{MatterLaw{}, MetricLaw{MatterLaw{}}}};

  Spec spec{
      std::tuple<Stage>{Stage{
          .name = "flrw-abelian-higgs",
          .evolver = Evolver(dynamics, friedmann::FriedmannBackground{}),
          .latticeStrategy = k::strategy::Identity<Config>{},
          .limit = k::stage::StepLimit{steps},
          .timestep = k::stage::FixedTimestep{dt},
          .constraints = {
              k::stage::ScheduledConstraint<ah::GaussLawConstraint>{
                  ah::GaussLawConstraint{},
                  k::stage::ConstraintPolicy{1e-7, k::stage::ViolationAction::WARN, 10}},
              k::stage::ScheduledConstraint<HubbleGuard>{
                  HubbleGuard{MatterLaw{}},
                  k::stage::ConstraintPolicy{1e-6, k::stage::ViolationAction::WARN, 10}},
          },
      }},
      std::tuple<>{},
  };

  // ── Run ──────────────────────────────────────────────────────────────────
  k::simulation::Simulator simulator(spec);
  std::tuple<CosmoLatticeRecorder> recorders{CosmoLatticeRecorder{20}};
  StdoutLogger logger;

  const auto result = simulator.run(ctx, config, recorders, logger);
  return result.outcome == k::simulation::SimulationOutcome::COMPLETED ? 0 : 1;
}
