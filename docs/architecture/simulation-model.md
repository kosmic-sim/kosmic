# How Simulations Are Described in Kosmic

In Kosmic, a simulation is strictly separated into **compile-time description** (`Spec`) and **runtime execution** (`Executor` / `Simulator`). Every simulation follows a linear, type-checked pipeline:

```text
CoordinateDomain -> Geometry -> Discretizer -> GlobalLattice -> Decomposition -> LocalLattice(rank)
  -> FieldConfiguration (allocated, sector parameters applied)
  -> Initializers (or restoreInto for restart)
  -> Stage_0 --T_0--> Stage_1 --T_1--> ... --T_{n-1}--> Stage_n
```

## 1. Describing a Theory (`Sector`)

A `Sector` groups named `Field` descriptors, optional `Conjugate` pairs, and a default-constructible `Parameters` struct. It contains **no storage and no equations of motion**:

```cpp
struct ScalarParameters {
  double mass2 = 0.25;
  double lambda = 0.1;
  void toMetadata(core::serialization::MetadataTree& t) const {
    t.set("mass2", mass2); t.set("lambda", lambda);
  }
  void fromMetadata(const core::serialization::MetadataTree& t) {
    mass2 = t.require<double>("mass2"); lambda = t.require<double>("lambda");
  }
};

using Phi = core::theory::Field<"phi", core::lattice::LatticePlacement::SITE, double>;
using Pi  = core::theory::Field<"pi",  core::lattice::LatticePlacement::SITE, double>;
using ScalarSector = core::theory::Sector<
    "scalar",
    core::theory::FieldSet<Phi, Pi>,
    core::theory::ConjugateSet<core::theory::Conjugate<Phi, Pi>>,
    ScalarParameters>;
```

## 2. Describing a Stage (`StageSpec` & `StageExecutor`)

A **Stage** is a unit of doable simulation on a single fixed `FieldConfiguration` type (e.g., inflation, preheating, or scaling evolution). `StageSpec` owns its strategy instances and policies:
- `evolver`: an `evolution::Evolver` (`LeapfrogEvolver`, `Yoshida4Evolver`, `ClassicRK4Evolver`, `LowStorageRK4Evolver`, etc.).
- `latticeStrategy`: an in-place strategy (`Identity<Config>` or `FixedLattice<Config>`).
- `limit`: a `StageLimit` (`TimeLimit`, `ScaleFactorLimit`, `StepLimit`, `AnyOf<...>`).
- `timestep`: a `TimestepController` (`FixedTimestep` or adaptive controller).
- `constraints`: a tuple of `ScheduledConstraint<C>` with `ConstraintPolicy{tolerance, onViolation, every}`.

### Exact Per-Step Execution Order (`StageExecutor::run`)
1. Call `recorder.record(ctx, config)` on the initial state; if `limit.reached(config)` is already true (e.g. resuming at stage end), call `recorder.recordFinal` and return `COMPLETED` with zero steps.
2. Loop:
   1. `timestep.update(ctx, config)` — executor verifies `dt` is finite and non-zero (throws `std::logic_error` otherwise).
   2. `evolver.apply(ctx, config)` — advances fields and background clock.
   3. `latticeStrategy.apply(ctx, config)`.
   4. `++config.clock.step`.
   5. Evaluate scheduled constraints in declaration order: synchronize `C::reads` immediately before `C::evaluate`; NaN residuals count as violations (`!(r <= tol)`). On `CHECKPOINT_AND_WARN`, call `recorder.checkpoint(ctx, config)`. On `ABORT`, finish evaluating remaining constraints for the log, call `recorder.recordFinal`, and return `ABORTED`.
   6. `recorder.record(ctx, config)`.
   7. If `limit.reached(config)`, call `recorder.recordFinal` and return `COMPLETED`.

## 3. Chaining Stages (`SimulationSpec`, `Transition`, `Simulator`)

`SimulationSpec<std::tuple<Stage_0, ..., Stage_n>, std::tuple<T_0, ..., T_{n-1}>>` verifies at compile time that each transition $T_i$ is a `Mapping` from `Stage_i::config_type` to `Stage_{i+1}::config_type`. Transitions are the only place where the configuration type (active sectors or lattice representation) may change.

`Simulator` enforces:
- **Clock Continuity:** `after.t == before.t && after.step == before.step` across every transition (throws `std::logic_error` on violation).
- **Abort Short-Circuit:** If stage $i$ aborts, no subsequent transition or stage runs; `SimulationResult::finalConfiguration` holds the aborted state at `std::variant` index $i$.
- **Typed Resume:** `simulator.resumeFrom<K>(ctx, configK, recorders, logger)` starts cleanly at stage $K$.

## 4. Setup & Allocation (`SimulationSetup.h`)

`setup::allocate<Spec>(request)` performs all host-side validation before any kernel runs:
1. Discretizes the geometry into `GlobalLattice`.
2. Derives `requiredGhostWidth<Spec>` across all stages and rejects narrower user requests.
3. Builds `Decomposition` and verifies `rankCount == backend.dist.size()`.
4. Allocates rank-local `FieldConfiguration` and copies sector parameters from `request.parameters`.

Fresh runs call `setup::initialize` (`allocate` + `Initializer` sequence); restarts call `setup::allocate` followed by `serialization::restoreInto`.
