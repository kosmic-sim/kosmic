#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Plugins/Scalar/ScalarSector.h>
#include <Kosmic/Utils/CounterRNG.h>
#include <Kosmic/Utils/Gaussian.h>
#include <Kosmic/Utils/Portability.h>

#include <cstdint>
#include <type_traits>

/// Test initial state for the reference scalar: homogeneous values plus
/// uncorrelated Gaussian (white) noise per site.
///
/// NOT a vacuum-fluctuation spectrum: physical initial conditions are set in
/// Fourier space and require the spectral layer. This state exists to
/// exercise the pipeline.
///
/// Decomposition-independent: noise is keyed by (seed, global site index,
/// stream), with one stream per field.
namespace kosmic::plugins::scalar {

template <typename Config>
struct WhiteNoiseInitializer {
  using input = Config;
  using output = Config;

  double phi0 = 0.0;          // homogeneous field value
  double pi0 = 0.0;           // homogeneous momentum value
  double phiAmplitude = 0.0;  // standard deviation of phi noise
  double piAmplitude = 0.0;   // standard deviation of pi noise
  std::uint64_t seed = 0;

  template <typename Context>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  void apply(Context& ctx, Config& config) {
    using L = typename Config::lattice_type;
    const L l = config.lattice();
    const auto phi = config.template field<ScalarSector, Phi>();
    const auto pi = config.template field<ScalarSector, Pi>();
    const utils::CounterRNG rng(seed);
    constexpr std::uint32_t phiStream = utils::streamId("Scalar.phi");
    constexpr std::uint32_t piStream = utils::streamId("Scalar.pi");
    const double p0 = phi0, q0 = pi0, ap = phiAmplitude, aq = piAmplitude;
    using Index = typename std::remove_cvref_t<decltype(phi)>::index;

    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(Index s) {
          const auto global = l.toGlobal(s);  // owned sites are always present
          const std::uint64_t index = global.index.value;
          phi(s) = p0 + ap * utils::standardNormal(rng, index, phiStream, 0);
          pi(s) = q0 + aq * utils::standardNormal(rng, index, piStream, 0);
        });
  }
};

} // namespace kosmic::plugins::scalar
