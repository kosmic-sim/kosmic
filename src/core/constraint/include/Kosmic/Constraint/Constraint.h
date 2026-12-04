#pragma once

#include <Kosmic/Strategy/Strategy.h>

#include <concepts>
#include <cstdint>
#include <string_view>

namespace kosmic::core::constraint {

/// Residual : Configuration -> R. Dimensionless, 0 means exactly satisfied.
template <typename R>
concept Residual =
    strategy::Strategy<R> && std::same_as<typename R::output, double> &&
    requires(const R r, const typename R::input &x) {
      { r.apply(x) } -> std::same_as<double>;
      { R::name } -> std::convertible_to<std::string_view>;
    };

/// Criterion : R -> Bool.
struct Tolerance {
  double maxResidual = 0.0;
  bool operator()(double residual) const { return residual <= maxResidual; }
};

/// What happens when the criterion fails.
enum class ConstraintAction {
  CONTINUE,
  WARN,
  CHECKPOINT_AND_WARN,
  ABORT,
  END_STAGE
};

struct ConstraintResult {
  double residual;
  bool satisfied;
  ConstraintAction action; // CONTINUE if satisfied, otherwise onViolation
};

/// Constraint = Criterion ∘ Residual, evaluated every `every` steps.
template <Residual R, typename Criterion = Tolerance> struct Constraint {
  using input = typename R::input;
  using output = ConstraintResult;

  R residual{};
  Criterion criterion{};
  ConstraintAction onViolation = ConstraintAction::WARN;
  std::uint64_t every = 1;

  output apply(const input &x) const {
    const double r = residual.apply(x);
    const bool ok = criterion(r);
    return {r, ok, ok ? ConstraintAction::CONTINUE : onViolation};
  }
};

/// StageLimit: a Constraint whose violation ends the stage.
/// Its Residual expresses "distance to the end", e.g. max(0, aEnd - a).
template <Residual R, typename Criterion = Tolerance>
struct StageLimit : Constraint<R, Criterion> {
  StageLimit() { this->onViolation = ConstraintAction::END_STAGE; }
};

} // namespace kosmic::core::constraint
