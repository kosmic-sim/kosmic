#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Law/LawCapabilities.h>
#include <Kosmic/Plugins/Friedmann/FriedmannSector.h>
#include <Kosmic/Utils/Math.h>
#include <Kosmic/Utils/Portability.h>

#include <stdexcept>
#include <type_traits>

/// Initializes the homogeneous Friedmann sector on the First Friedmann
/// constraint surface:
///
///   a(0)    = a0
///   aDot(0) = a0 * sqrt(rho(0) / (3 M_Pl^2))
///
/// Must run AFTER the matter initializers in a strategy::Sequence so that the
/// initial matter fields are already populated. Synchronizes MatterReads on a
/// handle view before evaluating rho(0), and binds config.clock.(a, aDot).
namespace kosmic::plugins::friedmann {

template <typename Config, typename MatterLaw, typename MatterEnergyReads>
struct FriedmannInitializer {
  using input = Config;
  using output = Config;

  MatterLaw matter{};
  double a0 = 1.0;

  template <typename Context>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type> &&
             core::law::EnergyMomentumProvider<MatterLaw, Config, Context>
  void apply(Context& ctx, Config& config) const {
    if (!(a0 > 0.0)) throw std::invalid_argument("FriedmannInitializer: a0 must be positive");
    const double mPl = config.template sector<FriedmannSector>().parameters.mPl;
    if (!(mPl > 0.0)) throw std::invalid_argument("FriedmannInitializer: mPl must be positive");

    // Set clock.a = a0 first so matter.energyMomentum uses the initial scale factor.
    config.clock.a = a0;
    config.clock.aDot = 0.0;

    Config view = config;  // handle copy: shares field buffers, fills ghosts for rho(0)
    ctx.template synchronize<MatterEnergyReads>(view);
    const double rho0 = core::law::totalEnergyMomentum(matter, ctx, view).total();
    if (rho0 < 0.0) throw std::domain_error("FriedmannInitializer: initial energy density < 0");

    const double h0 = utils::math::sqrt(rho0 / (3.0 * mPl * mPl));
    const double aDot0 = a0 * h0;
    config.clock.aDot = aDot0;

    const auto aField = config.template field<FriedmannSector, ScaleFactor>();
    const auto aDotField = config.template field<FriedmannSector, ScaleFactorDot>();
    const double aInit = a0;
    using HomIndex = typename std::remove_cvref_t<decltype(aField)>::index;

    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::HOMOGENEOUS>(
        ctx.backend(), config.lattice(), KOSMIC_LAMBDA(HomIndex h) {
          aField(h) = aInit;
          aDotField(h) = aDot0;
        });
  }
};

} // namespace kosmic::plugins::friedmann
