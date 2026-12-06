#pragma once

#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

/// Homogeneous flat FLRW metric sector: scale factor a(t) and rate aDot = da/dt.
///
/// Conventions: cosmic time t, reduced Planck mass M_Pl in program units.
///   First Friedmann equation:   3 M_Pl^2 (aDot / a)^2 = rho
///   Second Friedmann equation:  d(aDot)/dt = -(a / (6 M_Pl^2)) (rho + 3 p)
namespace kosmic::plugins::friedmann {

struct FriedmannParameters {
  double mPl = 1.0;  // reduced Planck mass M_Pl in program units
};

using ScaleFactor = core::theory::Field<"a", core::theory::LatticePlacement::HOMOGENEOUS, double>;
using ScaleFactorDot =
    core::theory::Field<"aDot", core::theory::LatticePlacement::HOMOGENEOUS, double>;

using FriedmannSector = core::theory::Sector<
    "Friedmann",
    core::theory::FieldSet<ScaleFactor, ScaleFactorDot>,
    core::theory::ConjugateSet<core::theory::Conjugate<ScaleFactor, ScaleFactorDot>>,
    FriedmannParameters>;

/// Self-consistent background binding clock.(a, aDot) to (ScaleFactor, ScaleFactorDot).
using FriedmannBackground =
    core::law::SelfConsistentBackground<FriedmannSector, ScaleFactor, ScaleFactorDot>;

} // namespace kosmic::plugins::friedmann
