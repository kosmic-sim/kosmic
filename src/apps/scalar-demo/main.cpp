#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Evolution/SplittingEvolver.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformDiscretizer.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Plugins/Scalar/ScalarConstraints.h>
#include <Kosmic/Plugins/Scalar/ScalarInitializer.h>
#include <Kosmic/Plugins/Scalar/ScalarLaw.h>
#include <Kosmic/Plugins/Scalar/ScalarSector.h>
#include <Kosmic/Setup/Initializer.h>
#include <Kosmic/Setup/SimulationSetup.h>
#include <Kosmic/Simulation/SimulationSpec.h>
#include <Kosmic/Simulation/Simulator.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Stage/Stage.h>
#include <Kosmic/Strategy/Sequence.h>

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string_view>
#include <tuple>

// Hand-wired end-to-end run of the reference scalar plugin:
// serial CPU, periodic box, Minkowski background, leapfrog, energy guard.

namespace k = kosmic::core;
namespace scalar = kosmic::plugins::scalar;

using Space = k::theory::Spacetime<3, k::theory::MetricSignature::MOSTLY_PLUS>;
using Geometry = k::spacetime::EuclideanGeometry<Space>;
using Discretizer = k::lattice::UniformDiscretizer<Geometry>;
using Backend = k::execution::SerialBackend;
using Context = k::context::SerialContext<3>;
using Config = k::setup::ConfigurationFor<Discretizer, Backend, scalar::ScalarSector>;

using Evolver = k::evolution::LeapfrogEvolver<Config, scalar::ScalarLaw, k::law::MinkowskiBackground>;
using Stage = k::stage::StageSpec<Config, Evolver, k::strategy::Identity<Config>, k::stage::StepLimit,
                                  k::stage::FixedTimestep, scalar::EnergyConservation>;
using Spec = k::simulation::SimulationSpec<std::tuple<Stage>, std::tuple<>>;

/// Prints step, time and energy density every `every` steps and at the end.
struct EnergyPrinter {
  scalar::ScalarLaw dynamics;
  std::uint64_t every = 100;

  template <typename Ctx, typename Cfg>
  void record(Ctx& ctx, const Cfg& config) {
    if (config.clock.step % every == 0) print(ctx, config);
  }

  template <typename Ctx, typename Cfg>
  void recordFinal(Ctx& ctx, const Cfg& config) {
    print(ctx, config);
  }

private:
  template <typename Ctx, typename Cfg>
  void print(Ctx& ctx, const Cfg& config) {
    Cfg view = config;  // handle copy: shares field data, fills ghosts for the energy
    ctx.template synchronize<scalar::ScalarEnergyReads>(view);
    const double e = scalar::totalEnergy(dynamics, ctx, view);
    std::printf("step %8llu  t %10.4f  rho %.12e\n",
                static_cast<unsigned long long>(config.clock.step), config.clock.t, e);
  }
};

/// Writes log messages and violations to stdout.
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
  constexpr std::size_t N = 64;      // sites per axis
  constexpr double boxLength = 32.0; // dx = 0.5
  constexpr double dt = 0.01;        // omega_max dt ~ 0.07
  constexpr std::uint64_t steps = 5000;

  // ── Setup ────────────────────────────────────────────────────────────────
  Geometry geometry(k::spacetime::periodicBox<3>(boxLength));

  k::setup::SetupRequest<Discretizer, Backend, scalar::ScalarSector> request{
      .discretizer = {},
      .discretization = {geometry, k::lattice::UniformParameters<3>{{N, N, N}}},
      .processGrid = {1, 1, 1},
      .ghostWidth = std::nullopt,
      .backend = Backend{},
      .clock = {},
      .parameters = {scalar::ScalarParameters{1.0, 0.1}},
  };

  Context ctx{Backend{}};

  k::strategy::Sequence<k::setup::InitialClock<Config>, scalar::WhiteNoiseInitializer<Config>> initializer(
      k::setup::InitialClock<Config>{},
      scalar::WhiteNoiseInitializer<Config>{.phi0 = 1.0, .pi0 = 0.0, .phiAmplitude = 0.1,
                                            .piAmplitude = 0.1, .seed = 20261205});

  auto setup = k::setup::initialize<Spec>(request, initializer, ctx);
  Config& config = setup.configuration;

  // ── Reference energy (Minkowski: conserved) ──────────────────────────────
  const scalar::ScalarLaw dynamics{};
  Config view = config;
  ctx.template synchronize<scalar::ScalarEnergyReads>(view);
  const double referenceEnergy = scalar::totalEnergy(dynamics, ctx, view);
  std::printf("initial rho %.12e\n", referenceEnergy);

  // ── Simulation specification ─────────────────────────────────────────────
  Spec spec{
      std::tuple<Stage>{Stage{
          .name = "minkowski-relaxation",
          .evolver = Evolver(dynamics, k::law::MinkowskiBackground{}),
          .latticeStrategy = k::strategy::Identity<Config>{},
          .limit = k::stage::StepLimit{steps},
          .timestep = k::stage::FixedTimestep{dt},
          .constraints = {k::stage::ScheduledConstraint<scalar::EnergyConservation>{
              scalar::EnergyConservation{dynamics, referenceEnergy},
              k::stage::ConstraintPolicy{5e-3, k::stage::ViolationAction::WARN, 10}}},
      }},
      std::tuple<>{},
  };

  // ── Run ──────────────────────────────────────────────────────────────────
  k::simulation::Simulator simulator(spec);
  std::tuple<EnergyPrinter> recorders{EnergyPrinter{dynamics, 500}};
  StdoutLogger logger;

  const auto result = simulator.run(ctx, config, recorders, logger);
  return result.outcome == k::simulation::SimulationOutcome::COMPLETED ? 0 : 1;
}
