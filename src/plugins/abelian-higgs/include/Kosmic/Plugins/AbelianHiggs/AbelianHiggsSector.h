#pragma once

#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>
#include <Kosmic/Utils/Portability.h>

#include <complex>

/// Abelian-Higgs U(1) gauge-Higgs sector in temporal gauge (A_0 = 0).
///
/// Conventions (matching CosmoLattice v2.0 with alpha = 0, f_* = omega_* = 1):
///   - Cosmic time t, comoving coordinates, periodic 3D lattice.
///   - Complex scalar phi = (phi_0 + i phi_1) / sqrt(2) at SITE, with
///     canonical momentum pi_phi = a^3 d(phi)/dt.
///   - Non-compact U(1) gauge potential A_i at LINK, with canonical momentum
///     pi_A,i = a F_{0i} = a d(A_i)/dt.
///   - Covariant derivative D_mu = partial_mu - i e A_mu, where e = q * g.
///   - Potential:
///       V(|phi|) = m^2 |phi|^2 + lambda (|phi|^2 - v^2)^2
///     Setting m^2 = 0, v = 0 recovers CosmoLattice's lphi4U1 (V = lambda |phi|^4);
///     setting m^2 = 0, v > 0 gives the Mexican-hat cosmic-string potential.
namespace kosmic::plugins::abelian_higgs {

struct AbelianHiggsParameters {
  double mass2 = 0.0;   // m^2
  double lambda = 0.1;  // quartic coupling
  double vev = 0.0;     // symmetry-breaking VEV v (0 for pure lambda |phi|^4)
  double charge = 0.5;  // effective U(1) gauge coupling e = q * g
};

using HiggsPhi =
    core::theory::Field<"phi", core::theory::LatticePlacement::SITE, std::complex<double>>;
using HiggsPi =
    core::theory::Field<"pi", core::theory::LatticePlacement::SITE, std::complex<double>>;
using GaugeA = core::theory::Field<"A", core::theory::LatticePlacement::LINK, double>;
using GaugePi = core::theory::Field<"piA", core::theory::LatticePlacement::LINK, double>;

using AbelianHiggsSector = core::theory::Sector<
    "AbelianHiggs",
    core::theory::FieldSet<HiggsPhi, HiggsPi, GaugeA, GaugePi>,
    core::theory::ConjugateSet<
        core::theory::Conjugate<HiggsPhi, HiggsPi>,
        core::theory::Conjugate<GaugeA, GaugePi>>,
    AbelianHiggsParameters>;

KOSMIC_FUNCTION inline double potential(const AbelianHiggsParameters& p, double normSq) {
  const double diff = normSq - p.vev * p.vev;
  return p.mass2 * normSq + p.lambda * diff * diff;
}

/// Returns dV / d(|phi|^2) so that dV / d(phi*) = potentialDerivNormSq(...) * phi.
KOSMIC_FUNCTION inline double potentialDerivNormSq(const AbelianHiggsParameters& p, double normSq) {
  return p.mass2 + 2.0 * p.lambda * (normSq - p.vev * p.vev);
}

} // namespace kosmic::plugins::abelian_higgs
