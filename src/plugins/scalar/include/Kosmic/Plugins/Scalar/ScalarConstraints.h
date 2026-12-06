#pragma once

#include <Kosmic/Law/LawCapabilities.h>
#include <Kosmic/Plugins/Scalar/ScalarLaw.h>

#include <cmath>
#include <string_view>

/// Validity guards for the reference scalar.
namespace kosmic::plugins::scalar {

/// Total energy density of the scalar law. Requires the reads in
/// ScalarEnergyReads to be synchronized.
template <typename Context, typename Config>
double totalEnergy(const ScalarLaw& dynamics, Context& ctx, const Config& config) {
  return core::law::totalEnergyMomentum(dynamics, ctx, config).total();
}

/// Relative energy drift |E - E0| / |E0|.
///
/// MINKOWSKI ONLY: in an expanding background the energy density is not
/// conserved and this residual is meaningless. E0 must be non-zero (a zero
/// reference yields an infinite residual, i.e. a violation); compute it on
/// the initial configuration after synchronizing ScalarEnergyReads.
struct EnergyConservation {
  using reads = ScalarEnergyReads;
  static constexpr std::string_view name = "ScalarEnergyConservation";

  ScalarLaw dynamics;
  double referenceEnergy = 0.0;

  template <typename Context, typename Config>
  double evaluate(Context& ctx, const Config& config) const {
    const double e = totalEnergy(dynamics, ctx, config);
    return std::abs(e - referenceEnergy) / std::abs(referenceEnergy);
  }
};

} // namespace kosmic::plugins::scalar
