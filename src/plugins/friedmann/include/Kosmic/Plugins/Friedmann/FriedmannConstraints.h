#pragma once

#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/LawCapabilities.h>
#include <Kosmic/Plugins/Friedmann/FriedmannLaw.h>
#include <Kosmic/Plugins/Friedmann/FriedmannSector.h>

#include <cmath>
#include <string_view>

/// First Friedmann (Hubble) constraint residual:
///
///   residual = | 3 M_Pl^2 (aDot / a)^2 - rho | / |rho|
///
/// Since FriedmannLaw integrates the second Friedmann equation
///   d(aDot)/dt = -(a / (6 M_Pl^2)) (rho + 3 p),
/// this constraint is an exact first integral of the continuous coupled system
/// and serves as a direct accuracy guard for expanding-universe runs.
namespace kosmic::plugins::friedmann {

template <typename MatterLaw, typename MatterEnergyReads>
struct FriedmannConstraint {
  using reads = typename detail::FriedmannReads<MatterEnergyReads>::type;
  static constexpr std::string_view name = "FirstFriedmannConstraint";

  MatterLaw matter{};

  template <typename Context, typename Config>
    requires core::law::EnergyMomentumProvider<MatterLaw, Config, Context>
  double evaluate(Context& ctx, const Config& config) const {
    const double mPl = config.template sector<FriedmannSector>().parameters.mPl;
    const double a = ctx.hostRead(config.template field<FriedmannSector, ScaleFactor>());
    const double aDot = ctx.hostRead(config.template field<FriedmannSector, ScaleFactorDot>());
    const double H = aDot / a;
    const double lhs = 3.0 * mPl * mPl * H * H;
    const double rho = core::law::totalEnergyMomentum(matter, ctx, config).total();
    return std::abs(lhs - rho) / std::abs(rho);
  }
};

} // namespace kosmic::plugins::friedmann
