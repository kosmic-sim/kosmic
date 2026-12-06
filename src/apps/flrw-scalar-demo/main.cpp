#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Evolution/RungeKuttaEvolver.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformDiscretizer.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/LawCapabilities.h>
#include <Kosmic/Plugins/Friedmann/FriedmannConstraints.h>
#include <Kosmic/Plugins/Friedmann/FriedmannInitializer.h>
#include <Kosmic/Plugins/Friedmann/FriedmannLaw.h>
#include <Kosmic/Plugins/Friedmann/FriedmannSector.h>
#include <Kosmic/Plugins/Scalar/ScalarInitializer.h>
#include <Kosmic/Plugins/Scalar/ScalarRateLaw.h>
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

// Hand-wired end-to-end run of a self-consistent FLRW scalar field:
// serial CPU, periodic box, homogeneous Friedmann sector + ScalarRateLaw,
// 2N low-storage Carpenter-Kennedy RK45, First Friedmann constraint guard.

namespace k = kosmic::core;
namespace scalar = kosmic::plugins::scalar;
namespace friedmann = kosmic::plugins::friedmann;

using Space = k::theory::Spacetime<3, k::theory::MetricSignature::MOSTLY_PLUS>;
using Geometry = k::spacetime::EuclideanGeometry<Space>;
using Discretizer = k::lattice::UniformDiscretizer<Geometry>;
using Backend = k::execution::SerialBackend;
using Context = k::context::SerialContext<3>;
using Config =
    k::setup::ConfigurationFor<Discretizer, Backend, scalar::ScalarSector, friedmann::FriedmannSector>;

using MatterLaw = scalar::ScalarRateLaw;
using MetricLaw = friedmann::FriedmannLaw<MatterLaw, scalar::ScalarEnergyReads>;
using CoupledLaw = k::law::LawSum<MatterLaw, MetricLaw>;
using HubbleGuard = friedmann::FriedmannConstraint<MatterLaw, scalar::ScalarEnergyReads>;

using Evolver =
    k::evolution::LowStorageRK4Evolver<Config, CoupledLaw, friedmann::FriedmannBackground>;
using Stage = k::stage::StageSpec<Config, Evolver, k::strategy::Identity<Config>, k::stage::StepLimit,
                                  k::stage::FixedTimestep, HubbleGuard>;
using Spec = k::simulation::SimulationSpec<std::tuple<Stage>, std::tuple<>>;

/// Prints step, time, scale factor a, Hubble rate H, rho, equation of state w,
/// and First Friedmann residual every `every` steps and at the end.
struct CosmologyPrinter {
  MatterLaw matter{};
  HubbleGuard guard{};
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
    Cfg view = config;  // handle copy: shares field data, fills ghosts for energy
    ctx.template synchronize<scalar::ScalarEnergyReads>(view);
    const auto em = k::law::totalEnergyMomentum(matter, ctx, view);
    const double rho = em.total();
    const double w = em.pressure / rho;
    const double a = ctx.hostRead(view.template field<friedmann::FriedmannSector, friedmann::ScaleFactor>());
    const double aDot =
        ctx.hostRead(view.template field<friedmann::FriedmannSector, friedmann::ScaleFactorDot>());
    const double H = aDot / a;
    const double res = guard.evaluate(ctx, view);
    std::printf("step %6llu  t %8.4f  a %10.6f  H %10.6f  rho %.6e  w %+7.4f  friedmann %.3e\n",
                static_cast<unsigned long long>(config.clock.step), config.clock.t, a, H, rho, w, res);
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
  constexpr std::size_t N = 32;      // sites per axis
  constexpr double boxLength = 16.0; // dx = 0.5
  constexpr double dt = 0.01;
  constexpr std::uint64_t steps = 2000;

  // ── Setup ────────────────────────────────────────────────────────────────
  Geometry geometry(k::spacetime::periodicBox<3>(boxLength));

  k::setup::SetupRequest<Discretizer, Backend, scalar::ScalarSector, friedmann::FriedmannSector> request{
      .discretizer = {},
      .discretization = {geometry, k::lattice::UniformParameters<3>{{N, N, N}}},
      .processGrid = {1, 1, 1},
      .ghostWidth = std::nullopt,
      .backend = Backend{},
      .clock = {},
      .parameters = {scalar::ScalarParameters{.mass2 = 1.0, .lambda = 0.1},
                     friedmann::FriedmannParameters{.mPl = 2.0}},
  };

  Context ctx{Backend{}};

  // Order matters: set clock -> populate scalar fields -> solve First Friedmann for aDot(0).
  using InitSeq = k::strategy::Sequence<
      k::setup::InitialClock<Config>,
      scalar::WhiteNoiseInitializer<Config>,
      friedmann::FriedmannInitializer<Config, MatterLaw, scalar::ScalarEnergyReads>>;

  InitSeq initializer(
      k::setup::InitialClock<Config>{},
      scalar::WhiteNoiseInitializer<Config>{
          .phi0 = 1.0, .pi0 = 0.0, .phiAmplitude = 0.1, .piAmplitude = 0.1, .seed = 20261205},
      friedmann::FriedmannInitializer<Config, MatterLaw, scalar::ScalarEnergyReads>{
          .matter = MatterLaw{}, .a0 = 1.0});

  auto setup = k::setup::initialize<Spec>(request, initializer, ctx);
  Config& config = setup.configuration;

  // ── Simulation specification ─────────────────────────────────────────────
  const CoupledLaw dynamics{{MatterLaw{}, MetricLaw{MatterLaw{}}}};

  Spec spec{
      std::tuple<Stage>{Stage{
          .name = "flrw-scalar-expansion",
          .evolver = Evolver(dynamics, friedmann::FriedmannBackground{}),
          .latticeStrategy = k::strategy::Identity<Config>{},
          .limit = k::stage::StepLimit{steps},
          .timestep = k::stage::FixedTimestep{dt},
          .constraints = {k::stage::ScheduledConstraint<HubbleGuard>{
              HubbleGuard{MatterLaw{}},
              k::stage::ConstraintPolicy{1e-6, k::stage::ViolationAction::WARN, 10}}},
      }},
      std::tuple<>{},
  };

  // ── Run ──────────────────────────────────────────────────────────────────
  k::simulation::Simulator simulator(spec);
  std::tuple<CosmologyPrinter> recorders{CosmologyPrinter{MatterLaw{}, HubbleGuard{MatterLaw{}}, 200}};
  StdoutLogger logger;

  const auto result = simulator.run(ctx, config, recorders, logger);
  return result.outcome == k::simulation::SimulationOutcome::COMPLETED ? 0 : 1;
}
