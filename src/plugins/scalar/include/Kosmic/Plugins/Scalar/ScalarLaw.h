#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/LawCapabilities.h>
#include <Kosmic/Law/SeparableHamiltonianLaw.h>
#include <Kosmic/Operators/FiniteDifference.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Plugins/Scalar/ScalarSector.h>
#include <Kosmic/Utils/Portability.h>

#include <type_traits>

/// Separable Hamiltonian law of the reference scalar:
///
///   H = sum_x [ pi^2 / (2 a^3) + (a / 2) (grad phi)^2 + a^3 V(phi) ]
///
///   drift : dphi/dt = pi / a^3                      (reads pi at Point)
///   kick  : dpi/dt  = a lap(phi) - a^3 V'(phi)      (reads phi, Laplacian2 footprint)
///
/// Separable for a prescribed a(t). Energy-momentum is physical and
/// volume-averaged:
///   rho = < pi^2/(2 a^6) + (grad phi)^2/(2 a^2) + V >
///   p   = < pi^2/(2 a^6) - (grad phi)^2/(6 a^2) - V >
/// with the gradient on forward differences. The drift term provides the
/// kinetic part, the kick term the gradient and potential parts.
///
/// Requires configurations on rank-local lattices (OwnershipLattice).
namespace kosmic::plugins::scalar {

namespace detail {

/// Number of physical sites of the global lattice.
template <typename Config>
double globalSiteCount(const Config& config) {
  return static_cast<double>(config.lattice().global().validSiteCount());
}

} // namespace detail

/// Kick: pi += h (a lap(phi) - a^3 V'(phi)).
struct ScalarKick {
  using reads = core::law::ReadSet<
      core::law::Reads<ScalarSector, Phi, core::operators::Laplacian2::footprint>>;
  using writes = core::law::WriteSet<core::law::AccumulatesMomentum<ScalarSector, Pi>>;

  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  void kick(Context& ctx, Config& config, double h) const {
    using L = typename Config::lattice_type;
    const L l = config.lattice();
    const auto g = core::operators::stencilGeometry(l);
    const auto phi = config.template field<ScalarSector, Phi>();
    const auto pi = config.template field<ScalarSector, Pi>();
    const ScalarParameters params = config.template sector<ScalarSector>().parameters;
    const double a = config.clock.a;
    const double a3 = a * a * a;
    using Index = typename std::remove_cvref_t<decltype(phi)>::index;

    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double x = phi(s);
          const double lap = core::operators::Laplacian2::apply(l, g, phi, s);
          pi(s) += h * (a * lap - a3 * potentialDerivative(params, x));
        });
  }

  /// Gradient and potential parts. Requires phi ghosts synchronized
  /// (forward differences).
  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  core::law::EnergyMomentum energyMomentum(Context& ctx, const Config& config) const {
    using L = typename Config::lattice_type;
    const L l = config.lattice();
    const auto g = core::operators::stencilGeometry(l);
    const auto phi = config.template field<ScalarSector, Phi>();
    const ScalarParameters params = config.template sector<ScalarSector>().parameters;
    const double a = config.clock.a;
    const double volume = detail::globalSiteCount(config);
    using Index = typename std::remove_cvref_t<decltype(phi)>::index;
    const auto& backend = ctx.backend();

    const double gradientSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::SITE>(
        backend, l, KOSMIC_LAMBDA(Index s) {
          return core::operators::ForwardGradientSquared::apply(l, g, phi, s);
        });
    const double potentialSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::SITE>(
        backend, l, KOSMIC_LAMBDA(Index s) { return potential(params, phi(s)); });

    core::law::EnergyMomentum e;
    e.gradient = 0.5 * gradientSum / (a * a * volume);
    e.potential = potentialSum / volume;
    e.pressure = -e.gradient / 3.0 - e.potential;
    return e;
  }
};

/// Drift: phi += h pi / a^3.
struct ScalarDrift {
  using reads = core::law::ReadSet<core::law::Reads<ScalarSector, Pi, core::law::Point>>;
  using writes = core::law::WriteSet<core::law::AccumulatesCoordinate<ScalarSector, Phi>>;

  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  void drift(Context& ctx, Config& config, double h) const {
    using L = typename Config::lattice_type;
    const L l = config.lattice();
    const auto phi = config.template field<ScalarSector, Phi>();
    const auto pi = config.template field<ScalarSector, Pi>();
    const double a = config.clock.a;
    const double scale = h / (a * a * a);
    using Index = typename std::remove_cvref_t<decltype(phi)>::index;

    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) { phi(s) += scale * pi(s); });
  }

  /// Kinetic part.
  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  core::law::EnergyMomentum energyMomentum(Context& ctx, const Config& config) const {
    using L = typename Config::lattice_type;
    const L l = config.lattice();
    const auto pi = config.template field<ScalarSector, Pi>();
    const double a = config.clock.a;
    const double a6 = a * a * a * a * a * a;
    const double volume = detail::globalSiteCount(config);
    using Index = typename std::remove_cvref_t<decltype(pi)>::index;

    const double kineticSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) { return pi(s) * pi(s); });

    core::law::EnergyMomentum e;
    e.kinetic = 0.5 * kineticSum / (a6 * volume);
    e.pressure = e.kinetic;
    return e;
  }
};

/// Complete scalar law: kick + drift.
using ScalarLaw = core::law::LawSum<ScalarKick, ScalarDrift>;

/// Reads needed to evaluate the total energy-momentum of ScalarLaw.
using ScalarEnergyReads = core::law::ReadSet<
    core::law::Reads<ScalarSector, Phi, core::operators::ForwardGradientSquared::footprint>,
    core::law::Reads<ScalarSector, Pi, core::law::Point>>;

} // namespace kosmic::plugins::scalar
