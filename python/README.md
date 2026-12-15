# Kosmic Python DSL (`kosmic_dsl` v0.2.0)

Standalone Python domain-specific language targeting the updated **`kosmic-core`** (14 modules) and **`kosmic-stdlib`** (13 modules) C++20 repositories.

## Features
- **Header-only C++20 plugin bundle** (`Theory.h`, `Laws.h`, `Strategies.h`, `Simulation.h`, `kosmic_plugin.json`) verified to compile under `-std=c++20 -O2 -Wall -Wextra -Wpedantic -Wconversion -Werror`.
- Full **`kosmic-core`** coverage:
  - `LatticePlacement`: `SITE`, `LINK`, `CELL`, and `HOMOGENEOUS`.
  - `ReadSet` footprints: `Point`, `Star<R>`, `Box<R>`, and `Global<St>`.
  - `Kosmic::Operators`: `ForwardDifference`, `BackwardDifference`, `CentralDifference`, `Laplacian2`, `Laplacian4`, `ForwardGradientSquared` via `stencilGeometry`.
  - `BackgroundLaw`: `MinkowskiBackground`, `AnalyticBackground<Model>`, and `SelfConsistentBackground<Sector, A, ADot>`.
  - `Kosmic::Context`: `BoundaryKind`, `BoundaryPolicy`, `BoundaryPolicies<D>`, `SingleProcessContext`.
  - `Kosmic/Utils/Gaussian.h`: `standardNormal` and `CounterRNG`.
  - `Evolution`: `Leapfrog`, `Yoshida4`, custom `SplittingScheme`, `ClassicRK4`, `SSPRK3`, `Heun2`, `CarpenterKennedyRK45`, custom Butcher/2N.
- Optional **`kosmic-stdlib`** integration (`kosmic_dsl.stdlib`):
  - `FixedFlrwBackground` (`radiation`, `matter`, `de_sitter` in `COSMIC` or `CONFORMAL` time) bridged to `AnalyticBackground`.
  - Value types: `U1`, `SU2`, `SymTensor3`, `MetricTensor3`.
- Pluggable **`DataGateway`** protocol + **`@measurement`** observable runner.
