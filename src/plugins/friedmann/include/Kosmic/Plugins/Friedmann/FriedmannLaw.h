#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/LawCapabilities.h>
#include <Kosmic/Law/RateLaw.h>
#include <Kosmic/Plugins/Friedmann/FriedmannSector.h>
#include <Kosmic/Utils/Portability.h>

#include <type_traits>

/// Self-consistent flat FLRW Friedmann rate law coupled to any
/// EnergyMomentumProvider matter law:
///
///   da/dt    = aDot
///   daDot/dt = -(a / (6 M_Pl^2)) (rho + 3 p)
///
/// Declares Global<...> footprints on the matter energy reads so the evolver
/// and context know that evaluating this law performs a collective reduction.
namespace kosmic::plugins::friedmann {

namespace detail {

template <typename St>
struct MakeCollective {
  using type = core::law::Global<St>;
};

template <typename St>
  requires St::collective
struct MakeCollective<St> {
  using type = St;
};

template <typename Read>
struct LiftReadToGlobal;

template <typename S, typename F, typename St>
struct LiftReadToGlobal<core::law::Reads<S, F, St>> {
  using type = core::law::Reads<S, F, typename MakeCollective<St>::type>;
};

template <typename MatterReads>
struct FriedmannReads;

template <typename... Rs>
struct FriedmannReads<core::law::ReadSet<Rs...>> {
  using type = core::law::ReadSet<
      core::law::Reads<FriedmannSector, ScaleFactor, core::law::Point>,
      core::law::Reads<FriedmannSector, ScaleFactorDot, core::law::Point>,
      typename LiftReadToGlobal<Rs>::type...>;
};

} // namespace detail

template <typename MatterLaw, typename MatterEnergyReads>
struct FriedmannLaw {
  using reads = typename detail::FriedmannReads<MatterEnergyReads>::type;
  using writes = core::law::WriteSet<
      core::law::AccumulatesRate<FriedmannSector, ScaleFactor>,
      core::law::AccumulatesRate<FriedmannSector, ScaleFactorDot>>;

  MatterLaw matter{};

  template <typename Context, typename Config>
    requires core::lattice::OwnershipLattice<typename Config::lattice_type> &&
             core::law::EnergyMomentumProvider<MatterLaw, Config, Context>
  void accumulate(Context& ctx, const Config& config, Config& rates, double scale) const {
    const core::law::EnergyMomentum em = core::law::totalEnergyMomentum(matter, ctx, config);
    const double rho = em.total();
    const double pressure = em.pressure;

    const double mPl = config.template sector<FriedmannSector>().parameters.mPl;
    const double a = config.clock.a;
    const double aDot = config.clock.aDot;
    const double aDDot = -(a / (6.0 * mPl * mPl)) * (rho + 3.0 * pressure);

    const auto dA = rates.template field<FriedmannSector, ScaleFactor>();
    const auto dADot = rates.template field<FriedmannSector, ScaleFactorDot>();
    using HomIndex = typename std::remove_cvref_t<decltype(dA)>::index;

    core::configuration::forEachOwnedElement<core::lattice::LatticePlacement::HOMOGENEOUS>(
        ctx.backend(), config.lattice(), KOSMIC_LAMBDA(HomIndex h) {
          dA(h) += scale * aDot;
          dADot(h) += scale * aDDot;
        });
  }
};

} // namespace kosmic::plugins::friedmann
