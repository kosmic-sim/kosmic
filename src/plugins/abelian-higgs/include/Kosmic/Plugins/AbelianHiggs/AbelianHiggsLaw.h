#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/LawCapabilities.h>
#include <Kosmic/Law/RateLaw.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Plugins/AbelianHiggs/AbelianHiggsSector.h>
#include <Kosmic/Utils/Math.h>
#include <Kosmic/Utils/Portability.h>

#include <complex>
#include <cstddef>
#include <type_traits>

/// Gauge-invariant non-compact U(1) Abelian-Higgs rate law in temporal gauge:
///
///   d(phi)/dt      = pi_phi / a^3
///   d(pi_phi)/dt   = a D^2(phi) - a^3 (dV/d(phi*))
///   d(A_i)/dt      = pi_{A,i} / a
///   d(pi_{A,i})/dt = a J_i + (1 / a) sum_{j != i} partial_j^- F_{ji}
///
/// with link transporter U_i(x) = exp(-i e dx_i A_i(x)) and spatial current
///   J_i(x) = (2 e / dx_i) Im[ phi*(x) U_i(x) phi(x + e_i) ].
///
/// By construction, the discrete Gauss law
///   sum_i partial_i^- pi_{A,i}(x) = 2 e Im[ phi*(x) pi_phi(x) ]
/// has identically zero time derivative at every site.
namespace kosmic::plugins::abelian_higgs {

namespace detail {

KOSMIC_FUNCTION inline std::complex<double> linkPhase(double angle) {
  return {utils::math::cos(angle), -utils::math::sin(angle)};
}

/// Non-compact plaquette field strength F_{ab}(s) = d_a^+ A_b(s) - d_b^+ A_a(s).
template <typename L, unsigned D, typename GaugeStorage>
KOSMIC_FUNCTION inline double fieldStrength(const L& l,
                                            const core::operators::StencilGeometry<D>& g,
                                            const GaugeStorage& A,
                                            core::lattice::LocalSite s,
                                            std::size_t a,
                                            std::size_t b) {
  using core::lattice::Side;
  const auto sPlusA = l.neighbour(s, a, Side::UPPER);
  const auto sPlusB = l.neighbour(s, b, Side::UPPER);
  const double dAb = g.inverseSpacing[a] * (A(l.link(sPlusA, b)) - A(l.link(s, b)));
  const double dBa = g.inverseSpacing[b] * (A(l.link(sPlusB, a)) - A(l.link(s, a)));
  return dAb - dBa;
}

template <typename Config>
double globalSiteCount(const Config& config) {
  return static_cast<double>(config.lattice().global().validSiteCount());
}

} // namespace detail

/// Energy breakdown matching CosmoLattice v2.0 average_energies.txt columns:
///   E_K(phi), E_G(phi), E_K(A) [electric], E_G(A) [magnetic], E_V, total, pressure.
struct AbelianHiggsEnergies {
  double scalarKinetic = 0.0;
  double scalarGradient = 0.0;
  double gaugeElectric = 0.0;
  double gaugeMagnetic = 0.0;
  double potential = 0.0;

  constexpr double total() const {
    return scalarKinetic + scalarGradient + gaugeElectric + gaugeMagnetic + potential;
  }

  constexpr double pressure() const {
    return scalarKinetic - (1.0 / 3.0) * scalarGradient +
           (1.0 / 3.0) * (gaugeElectric + gaugeMagnetic) - potential;
  }

  constexpr core::law::EnergyMomentum asEnergyMomentum() const {
    core::law::EnergyMomentum em;
    em.kinetic = scalarKinetic + gaugeElectric;
    em.gradient = scalarGradient + gaugeMagnetic;
    em.potential = potential;
    em.pressure = pressure();
    return em;
  }
};

/// Reads needed to evaluate all Abelian-Higgs energies and observables.
using AbelianHiggsEnergyReads = core::law::ReadSet<
    core::law::Reads<AbelianHiggsSector, HiggsPhi, core::law::Star<1>>,
    core::law::Reads<AbelianHiggsSector, HiggsPi, core::law::Point>,
    core::law::Reads<AbelianHiggsSector, GaugeA, core::law::Box<1>>,
    core::law::Reads<AbelianHiggsSector, GaugePi, core::law::Star<1>>>;

/// Computes the CosmoLattice-compatible component energy breakdown.
/// Requires AbelianHiggsEnergyReads to be synchronized.
template <typename Context, typename Config>
  requires core::lattice::OwnershipLattice<typename Config::lattice_type>
AbelianHiggsEnergies computeEnergies(Context& ctx, const Config& config) {
  using L = typename Config::lattice_type;
  constexpr unsigned D = L::dimension;
  const L l = config.lattice();
  const auto g = core::operators::stencilGeometry(l);
  const auto phi = config.template field<AbelianHiggsSector, HiggsPhi>();
  const auto pi = config.template field<AbelianHiggsSector, HiggsPi>();
  const auto A = config.template field<AbelianHiggsSector, GaugeA>();
  const auto piA = config.template field<AbelianHiggsSector, GaugePi>();
  const AbelianHiggsParameters params = config.template sector<AbelianHiggsSector>().parameters;
  const double a = config.clock.a;
  const double a2 = a * a;
  const double a4 = a2 * a2;
  const double a6 = a4 * a2;
  const double eCharge = params.charge;
  const double volume = detail::globalSiteCount(config);
  using Site = typename std::remove_cvref_t<decltype(phi)>::index;
  using Link = typename std::remove_cvref_t<decltype(A)>::index;
  const auto& backend = ctx.backend();

  const double kinSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::SITE>(
      backend, l, KOSMIC_LAMBDA(Site s) { return core::operators::normSquared(pi(s)); });

  const double potSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::SITE>(
      backend, l, KOSMIC_LAMBDA(Site s) {
        return potential(params, core::operators::normSquared(phi(s)));
      });

  const double gradSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::SITE>(
      backend, l, KOSMIC_LAMBDA(Site s) {
        const auto phiS = phi(s);
        double acc = 0.0;
        for (std::size_t axis = 0; axis < D; ++axis) {
          const double dx = 1.0 / g.inverseSpacing[axis];
          const auto U = detail::linkPhase(eCharge * dx * A(l.link(s, axis)));
          const auto phiUp = phi(l.neighbour(s, axis, core::lattice::Side::UPPER));
          const auto covD = g.inverseSpacing[axis] * (U * phiUp - phiS);
          acc += core::operators::normSquared(covD);
        }
        return acc;
      });

  const double elecSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::LINK>(
      backend, l, KOSMIC_LAMBDA(Link k) {
        const double v = piA(k);
        return v * v;
      });

  const double magSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::SITE>(
      backend, l, KOSMIC_LAMBDA(Site s) {
        double acc = 0.0;
        for (std::size_t i = 0; i < D; ++i) {
          for (std::size_t j = i + 1; j < D; ++j) {
            const double fij = detail::fieldStrength(l, g, A, s, i, j);
            acc += fij * fij;
          }
        }
        return acc;
      });

  AbelianHiggsEnergies out;
  out.scalarKinetic = kinSum / (a6 * volume);
  out.scalarGradient = gradSum / (a2 * volume);
  out.gaugeElectric = 0.5 * elecSum / (a4 * volume);
  out.gaugeMagnetic = 0.5 * magSum / (a4 * volume);
  out.potential = potSum / volume;
  return out;
}

/// Complete Abelian-Higgs first-order rate law (usable with RK4 / CK45 and
/// directly composable with FriedmannLaw via LawSum).
struct AbelianHiggsRateLaw {
  using reads = core::law::ReadSet<
      core::law::Reads<AbelianHiggsSector, HiggsPhi, core::law::Star<1>>,
      core::law::Reads<AbelianHiggsSector, HiggsPi, core::law::Point>,
      core::law::Reads<AbelianHiggsSector, GaugeA, core::law::Box<1>>,
      core::law::Reads<AbelianHiggsSector, GaugePi, core::law::Point>>;
  using writes = core::law::WriteSet<
      core::law::AccumulatesRate<AbelianHiggsSector, HiggsPhi>,
      core::law::AccumulatesRate<AbelianHiggsSector, HiggsPi>,
      core::law::AccumulatesRate<AbelianHiggsSector, GaugeA>,
      core::law::AccumulatesRate<AbelianHiggsSector, GaugePi>>;

  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  void accumulate(Context& ctx, const Config& config, Config& rates, double scale) const {
    using L = typename Config::lattice_type;
    constexpr unsigned D = L::dimension;
    const L l = config.lattice();
    const auto g = core::operators::stencilGeometry(l);
    const auto phi = config.template field<AbelianHiggsSector, HiggsPhi>();
    const auto pi = config.template field<AbelianHiggsSector, HiggsPi>();
    const auto A = config.template field<AbelianHiggsSector, GaugeA>();
    const auto piA = config.template field<AbelianHiggsSector, GaugePi>();

    const auto dPhi = rates.template field<AbelianHiggsSector, HiggsPhi>();
    const auto dPi = rates.template field<AbelianHiggsSector, HiggsPi>();
    const auto dA = rates.template field<AbelianHiggsSector, GaugeA>();
    const auto dPiA = rates.template field<AbelianHiggsSector, GaugePi>();

    const AbelianHiggsParameters params = config.template sector<AbelianHiggsSector>().parameters;
    const double eCharge = params.charge;
    const double a = config.clock.a;
    const double invA = 1.0 / a;
    const double a3 = a * a * a;
    const double invA3 = 1.0 / a3;
    using Site = typename std::remove_cvref_t<decltype(phi)>::index;
    using Link = typename std::remove_cvref_t<decltype(A)>::index;
    using core::lattice::Side;

    // Scalar equations at SITEs: dphi/dt and dpi/dt
    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(Site s) {
          const auto phiS = phi(s);
          std::complex<double> covLap(0.0, 0.0);
          for (std::size_t axis = 0; axis < D; ++axis) {
            const double dx = 1.0 / g.inverseSpacing[axis];
            const Site sUp = l.neighbour(s, axis, Side::UPPER);
            const Site sDn = l.neighbour(s, axis, Side::LOWER);
            const auto Uf = detail::linkPhase(eCharge * dx * A(l.link(s, axis)));
            const auto Ub = std::conj(detail::linkPhase(eCharge * dx * A(l.link(sDn, axis))));
            covLap += g.inverseSpacingSquared[axis] * (Uf * phi(sUp) + Ub * phi(sDn) - 2.0 * phiS);
          }
          const double normSq = core::operators::normSquared(phiS);
          const auto dVdPhiStar = potentialDerivNormSq(params, normSq) * phiS;
          dPhi(s) += scale * (pi(s) * invA3);
          dPi(s) += scale * (a * covLap - a3 * dVdPhiStar);
        });

    // Gauge equations at LINKs: dA_i/dt and dpi_{A,i}/dt
    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::LINK>(
        ctx.backend(), l, KOSMIC_LAMBDA(Link k) {
          const Site s = l.linkSite(k);
          const std::size_t i = l.linkAxis(k);
          const double dxI = 1.0 / g.inverseSpacing[i];
          const Site sUpI = l.neighbour(s, i, Side::UPPER);

          // Gauge-covariant spatial current J_i(s)
          const auto Uf = detail::linkPhase(eCharge * dxI * A(k));
          const auto prod = std::conj(phi(s)) * Uf * phi(sUpI);
          const double Ji = (2.0 * eCharge * g.inverseSpacing[i]) * prod.imag();

          // Backward divergence of field strength: sum_{j != i} partial_j^- F_{ji}
          double divF = 0.0;
          for (std::size_t j = 0; j < D; ++j) {
            if (j == i) continue;
            const Site sDnJ = l.neighbour(s, j, Side::LOWER);
            const double fHere = detail::fieldStrength(l, g, A, s, j, i);
            const double fBack = detail::fieldStrength(l, g, A, sDnJ, j, i);
            divF += g.inverseSpacing[j] * (fHere - fBack);
          }

          dA(k) += scale * (piA(k) * invA);
          dPiA(k) += scale * (a * Ji + invA * divF);
        });
  }

  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  core::law::EnergyMomentum energyMomentum(Context& ctx, const Config& config) const {
    return computeEnergies(ctx, config).asEnergyMomentum();
  }
};

} // namespace kosmic::plugins::abelian_higgs
