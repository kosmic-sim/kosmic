#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Plugins/AbelianHiggs/AbelianHiggsSector.h>
#include <Kosmic/Utils/CounterRNG.h>
#include <Kosmic/Utils/Gaussian.h>
#include <Kosmic/Utils/Portability.h>

#include <complex>
#include <cstdint>
#include <type_traits>

/// Decomposition-independent initial conditions for the Abelian-Higgs sector
/// that satisfy the discrete U(1) Gauss law identically at t = 0:
///
///   phi(x)    = phi0 + (delta_re + i delta_im) / sqrt(2)
///   pi_phi(x) = piRatio * phi(x)   (parallel in phase => Im[phi* pi_phi] == 0)
///   A_i(x)    = delta_A_i          (optional magnetic seed; B != 0)
///   pi_A,i(x) = 0                  (div^- pi_A == 0 identically)
///
/// Setting gaugeAmplitude = 0 matches CosmoLattice's A_i(0) = 0 convention;
/// setting gaugeAmplitude > 0 seeds initial magnetic fields while keeping
/// Gauss law residual = 0 at t = 0.
namespace kosmic::plugins::abelian_higgs {

template <typename Config>
struct AbelianHiggsInitializer {
  using input = Config;
  using output = Config;

  std::complex<double> phi0{1.0, 0.0};  // homogeneous complex scalar amplitude
  double piRatio = 0.0;                 // pi(x) = piRatio * phi(x) (0 -> at rest)
  double phiAmplitude = 0.05;           // std dev of Re/Im scalar noise
  double gaugeAmplitude = 0.0;          // std dev of initial A_i (0 -> B(0) = 0)
  std::uint64_t seed = 0;

  template <typename Context>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  void apply(Context& ctx, Config& config) const {
    using L = typename Config::lattice_type;
    const L l = config.lattice();
    const auto phi = config.template field<AbelianHiggsSector, HiggsPhi>();
    const auto pi = config.template field<AbelianHiggsSector, HiggsPi>();
    const auto A = config.template field<AbelianHiggsSector, GaugeA>();
    const auto piA = config.template field<AbelianHiggsSector, GaugePi>();

    const utils::CounterRNG rng(seed);
    constexpr std::uint32_t reStream = utils::streamId("AbelianHiggs.phi.re");
    constexpr std::uint32_t imStream = utils::streamId("AbelianHiggs.phi.im");
    constexpr std::uint32_t aStream = utils::streamId("AbelianHiggs.A");

    const auto p0 = phi0;
    const double ratio = piRatio;
    const double ampPhi = phiAmplitude * 0.70710678118654752440;  // 1 / sqrt(2)
    const double ampA = gaugeAmplitude;
    using Site = typename std::remove_cvref_t<decltype(phi)>::index;
    using Link = typename std::remove_cvref_t<decltype(A)>::index;

    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(Site s) {
          const std::uint64_t idx = l.toGlobal(s).index.value;
          const double nr = utils::standardNormal(rng, idx, reStream, 0);
          const double ni = utils::standardNormal(rng, idx, imStream, 0);
          const std::complex<double> val = p0 + std::complex<double>(ampPhi * nr, ampPhi * ni);
          phi(s) = val;
          pi(s) = ratio * val;
        });

    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::LINK>(
        ctx.backend(), l, KOSMIC_LAMBDA(Link k) {
          const std::uint64_t idx = l.toGlobal(k).index.value;
          A(k) = (ampA == 0.0) ? 0.0 : ampA * utils::standardNormal(rng, idx, aStream, 0);
          piA(k) = 0.0;
        });
  }
};

} // namespace kosmic::plugins::abelian_higgs
