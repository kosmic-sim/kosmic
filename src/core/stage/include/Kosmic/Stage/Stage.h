#pragma once

#include <Kosmic/Constraint/Constraint.h>
#include <Kosmic/Stage/LatticeHistory.h>
#include <Kosmic/Stage/LatticeStrategy.h>

#include <concepts>
#include <tuple>

namespace kosmic::core::stage {

enum class StageOutcome { COMPLETED, ABORTED };

/// A unit of doable simulation.
///
/// Stage = (Dynamics, LatticeStrategy, Constraints..., StageLimit)
/// acting on an initial FieldConfiguration, producing a LatticeHistory.
///
/// Dynamics       : InPlace strategy on ConfigT; responsible for advancing
///                  clock.t, clock.a, clock.aDot along with the fields.
/// LatticeS       : LatticeStrategy, applied after each dynamics step.
/// Limit          : StageLimit; the stage completes when it fires.
/// Constraints... : guards evaluated on their own schedules.
template <typename ConfigT,
          typename Context,
          typename Dynamics,
          typename LatticeS,
          typename Limit,
          typename... Constraints>
  requires strategy::InPlace<Dynamics, Context> &&
           LatticeStrategy<LatticeS, Context> &&
           std::same_as<typename Dynamics::input, ConfigT> &&
           std::same_as<typename LatticeS::input, ConfigT>
struct Stage {
  Dynamics dynamics;
  LatticeS latticeStrategy;
  Limit limit;
  std::tuple<Constraints...> constraints;

  StageOutcome run(Context& ctx, ConfigT& config, LatticeHistory<ConfigT>& history) {
    history.record(config);  // initial state, subject to policy

    while (true) {
      dynamics.apply(ctx, config);
      latticeStrategy.apply(ctx, config);
      ++config.clock.step;

      if (checkConstraints(config) == StageOutcome::ABORTED) {
        history.recordFinal(config);
        return StageOutcome::ABORTED;
      }

      history.record(config);

      if (limit.apply(config).action == constraint::ConstraintAction::END_STAGE) {
        history.recordFinal(config);
        return StageOutcome::COMPLETED;
      }
    }
  }

private:
  StageOutcome checkConstraints(const ConfigT& config) const {
    bool abort = false;
    std::apply([&](const auto&... c) { (evaluate(c, config, abort), ...); }, constraints);
    return abort ? StageOutcome::ABORTED : StageOutcome::COMPLETED;
  }

  template <typename C>
  static void evaluate(const C& c, const ConfigT& config, bool& abort) {
    if (config.clock.step % c.every != 0) return;
    const auto result = c.apply(config);
    switch (result.action) {
      case constraint::ConstraintAction::ABORT: abort = true; break;
      case constraint::ConstraintAction::WARN:
      case constraint::ConstraintAction::CHECKPOINT_AND_WARN:
        // TODO: route to RunLog once it exists; checkpoint via history.
        break;
      default: break;
    }
  }
};

} // namespace kosmic::core::stage
