#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Plugins/AbelianHiggs/AbelianHiggsLaw.h>
#include <Kosmic/Plugins/AbelianHiggs/AbelianHiggsSector.h>
#include <Kosmic/Utils/Math.h>
#include <Kosmic/Utils/Portability.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <string_view>

/// Discrete U(1) Gauss law constraint matching CosmoLattice v2.0
/// average_gauss_U1_0.txt:
///
///   LHS(x) = sum_i (pi_{A,i}(x) - pi_{A,i}(x - e_i)) / dx_i
///   RHS(x) = 2 e Im[ phi*(x) pi_phi(x) ]
///
///   diffRms  = sqrt( <(LHS - RHS)^2> )
///   sumRms   = sqrt( <(LHS + RHS)^2> )
///   relative = diffRms / sumRms   (0 when both vanish)
namespace kosmic::plugins::abelian_higgs {

struct GaussLawDiagnostics {
  double relative = 0.0;
  double diffRms = 0.0;
  double sumRms = 0.0;
};

using GaussLawReads = core::law::ReadSet<
    core::law::Reads<AbelianHiggsSector, HiggsPhi, core::law::Point>,
    core::law::Reads<AbelianHiggsSector, HiggsPi, core::law::Point>,
    core::law::Reads<AbelianHiggsSector, GaugePi, core::law::Star<1>>>;

template <typename Context, typename Config>
  requires core::lattice::OwnershipLattice<typename Config::lattice_type>
GaussLawDiagnostics evaluateGaussLaw(Context& ctx, const Config& config) {
  using L = typename Config::lattice_type;
  constexpr unsigned D = L::dimension;
  const L l = config.lattice();
  const auto g = core::operators::stencilGeometry(l);
  const auto phi = config.template field<AbelianHiggsSector, HiggsPhi>();
  const auto pi = config.template field<AbelianHiggsSector, HiggsPi>();
  const auto piA = config.template field<AbelianHiggsSector, GaugePi>();
  const double eCharge = config.template sector<AbelianHiggsSector>().parameters.charge;
  const double volume = detail::globalSiteCount(config);
  using Site = typename std::remove_cvref_t<decltype(phi)>::index;
  using core::lattice::Side;

  const double diffSqSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::SITE>(
      ctx.backend(), l, KOSMIC_LAMBDA(Site s) {
        double lhs = 0.0;
        for (std::size_t i = 0; i < D; ++i) {
          const Site sDn = l.neighbour(s, i, Side::LOWER);
          lhs += g.inverseSpacing[i] * (piA(l.link(s, i)) - piA(l.link(sDn, i)));
        }
        const double rhs = 2.0 * eCharge * (std::conj(phi(s)) * pi(s)).imag();
        const double d = lhs - rhs;
        return d * d;
      });

  const double sumSqSum = core::configuration::sumOverOwnedElements<core::lattice::LatticePlacement::SITE>(
      ctx.backend(), l, KOSMIC_LAMBDA(Site s) {
        double lhs = 0.0;
        for (std::size_t i = 0; i < D; ++i) {
          const Site sDn = l.neighbour(s, i, Side::LOWER);
          lhs += g.inverseSpacing[i] * (piA(l.link(s, i)) - piA(l.link(sDn, i)));
        }
        const double rhs = 2.0 * eCharge * (std::conj(phi(s)) * pi(s)).imag();
        const double sm = lhs + rhs;
        return sm * sm;
      });

  GaussLawDiagnostics out;
  out.diffRms = std::sqrt(diffSqSum / volume);
  out.sumRms = std::sqrt(sumSqSum / volume);
  out.relative = (out.sumRms > 0.0) ? (out.diffRms / out.sumRms) : out.diffRms;
  return out;
}

/// Stage constraint monitoring the relative U(1) Gauss law violation.
struct GaussLawConstraint {
  using reads = GaussLawReads;
  static constexpr std::string_view name = "U1GaussLaw";

  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type>
  double evaluate(Context& ctx, const Config& config) const {
    return evaluateGaussLaw(ctx, config).relative;
  }
};

} // namespace kosmic::plugins::abelian_higgs
