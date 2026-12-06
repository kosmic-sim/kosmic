#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/LawCapabilities.h>
#include <Kosmic/Law/RateLaw.h>
#include <Kosmic/Operators/FiniteDifference.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Plugins/Scalar/ScalarLaw.h>
#include <Kosmic/Plugins/Scalar/ScalarSector.h>
#include <Kosmic/Utils/Portability.h>

#include <type_traits>

/// First-order rate form of the reference scalar field for Runge-Kutta
/// evolvers (e.g. self-consistent FLRW expansion):
///
///   dphi/dt = pi / a^3
///   dpi/dt  = a lap(phi) - a^3 V'(phi)
///
/// Uses the same cosmic-time, comoving-coordinate, canonical-momentum
/// (pi = a^3 dphi/dt) convention as ScalarLaw.h. Energy-momentum delegates
/// to the same physical volume-averaged definitions.
namespace kosmic::plugins::scalar {

struct ScalarRateLaw {
  using reads = core::law::ReadSet<
      core::law::Reads<ScalarSector, Phi, core::operators::Laplacian2::footprint>,
      core::law::Reads<ScalarSector, Pi, core::law::Point>>;
  using writes = core::law::WriteSet<
      core::law::AccumulatesRate<ScalarSector, Phi>,
      core::law::AccumulatesRate<ScalarSector, Pi>>;

  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  void accumulate(Context& ctx, const Config& config, Config& rates, double scale) const {
    using L = typename Config::lattice_type;
    const L l = config.lattice();
    const auto g = core::operators::stencilGeometry(l);
    const auto phi = config.template field<ScalarSector, Phi>();
    const auto pi = config.template field<ScalarSector, Pi>();
    const auto dPhi = rates.template field<ScalarSector, Phi>();
    const auto dPi = rates.template field<ScalarSector, Pi>();
    const ScalarParameters params = config.template sector<ScalarSector>().parameters;
    const double a = config.clock.a;
    const double a3 = a * a * a;
    const double invA3 = 1.0 / a3;
    using Index = typename std::remove_cvref_t<decltype(phi)>::index;

    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const double x = phi(s);
          const double lap = core::operators::Laplacian2::apply(l, g, phi, s);
          dPhi(s) += scale * (pi(s) * invA3);
          dPi(s) += scale * (a * lap - a3 * potentialDerivative(params, x));
        });
  }

  /// Volume-averaged physical energy-momentum (identical to ScalarLaw).
  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  core::law::EnergyMomentum energyMomentum(Context& ctx, const Config& config) const {
    return ScalarKick{}.energyMomentum(ctx, config) + ScalarDrift{}.energyMomentum(ctx, config);
  }
};

} // namespace kosmic::plugins::scalar
