#pragma once

#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>
#include <Kosmic/Utils/Portability.h>

/// Reference plugin: single real scalar field with a lambda phi^4 potential.
///
/// Conventions: cosmic time t, comoving coordinates, canonical momentum
/// pi = a^3 dphi/dt. Program units are those of the parameters.
namespace kosmic::plugins::scalar {

/// V(phi) = m^2 phi^2 / 2 + lambda phi^4 / 4.
struct ScalarParameters {
  double mass2 = 1.0;   // m^2
  double lambda = 0.0;  // quartic coupling
};

using Phi = core::theory::Field<"phi", core::theory::LatticePlacement::SITE, double>;
using Pi = core::theory::Field<"pi", core::theory::LatticePlacement::SITE, double>;

using ScalarSector = core::theory::Sector<
    "Scalar",
    core::theory::FieldSet<Phi, Pi>,
    core::theory::ConjugateSet<core::theory::Conjugate<Phi, Pi>>,
    ScalarParameters>;

KOSMIC_FUNCTION inline double potential(const ScalarParameters& p, double x) {
  const double x2 = x * x;
  return 0.5 * p.mass2 * x2 + 0.25 * p.lambda * x2 * x2;
}

KOSMIC_FUNCTION inline double potentialDerivative(const ScalarParameters& p, double x) {
  return p.mass2 * x + p.lambda * x * x * x;
}

} // namespace kosmic::plugins::scalar
