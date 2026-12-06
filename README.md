# Kosmic

A Type-Driven framework for lattice field theory and early-Universe cosmology simulations. Theories are declared at compile time via C++20 concepts (sectors, fields, conjugate pairs, and explicit read/write footprints) and executed portably across serial CPU, MPI, and Kokkos backends.

## Architecture

- **`src/core/`** — Modular header-only C++20 substrate:
  - `utils/` — `FixedString`, checked arithmetic, portable math, and counter-based `CounterRNG` (`philox4x32_10`)
  - `execution/` — Execution, memory, and distribution policies (`SerialBackend`)
  - `spacetime/` — `Spacetime<D, MetricSignature>` and `EuclideanGeometry` (periodic, slab, bounded)
  - `lattice/` — `UniformLattice`, `UniformDiscretizer`, domain `Decomposition`, and `LocalLattice`
  - `theory/` — Compile-time `Field`, `FieldSet`, `Conjugate`, `ConjugateSet`, and `Sector`
  - `configuration/` — Handle-semantic `FieldStorage`, `FieldConfiguration`, `Clock`, and element/owned traversals
  - `law/` — `DynamicalLaw`, `ReadSet`/`WriteSet`, `Global` collective footprints, `SeparableHamiltonianLaw`, `RateLaw`, `BackgroundLaw` (`MinkowskiBackground`, `AnalyticBackground`, `SelfConsistentBackground`), and `EnergyMomentum`
  - `operators/` — Device-portable finite differences (`Laplacian2`, `Laplacian4`, `ForwardGradientSquared`) and `StencilGeometry`
  - `context/` — Halo synchronization (`SingleProcessContext`, `NoSynchronization`) and boundary policies (`ZERO_GRADIENT`, `REFLECT_EVEN`, `REFLECT_ODD`, `DIRICHLET`)
  - `evolution/` — Symplectic splitting (`LeapfrogEvolver`, `ForestRuth4Evolver`, `Yoshida4Evolver`) and Runge–Kutta (`ClassicRK4Evolver`, `SSPRK3Evolver`, `Heun2Evolver`, `LowStorageRK4Evolver`)
  - `stage/`, `constraint/`, `strategy/`, `simulation/`, `setup/` — Multi-stage execution (`StageExecutor`, `Simulator`), scheduled constraint monitors, and declarative `SetupRequest` initialization
- **`src/backends/`**
  - `mpi/` — `MpiDistribution` and `DistributedContext` (`MpiSerialContext`) for multi-rank halo exchange and collective reductions
  - `kokkos/` — Kokkos execution/memory backend and portability layer (CPU threads / GPU)
- **`src/plugins/` & `src/apps/`** — Physics modules (`scalar`, `friedmann`, `abelian-higgs`) and end-to-end runnable demos (`scalar-demo`, `flrw-scalar-demo`, `abelian-higgs-demo`)
- **`tests/`** — Unit and compile-fail test suites registered with CTest

## Requirements

- C++20 compiler (GCC 12+, Clang 15+, or equivalent)
- CMake $\ge 3.24$
- Optional: MPI (`KOSMIC_WITH_MPI=ON`), Kokkos (`KOSMIC_WITH_KOKKOS=ON`)

## Building & Running Tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

```

To enable the MPI or Kokkos backends:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKOSMIC_WITH_MPI=ON
cmake --build build -j
ctest --test-dir build --output-on-failure

```

A strict IEEE-754 + ASan/UBSan preset is also provided in `CMakePresets.json`:

```bash
cmake --preset tier1-strict-asan
cmake --build --preset tier1-strict-asan -j
ctest --test-dir build/tier1-strict-asan --output-on-failure

```

## License

Apache License 2.0 — see [LICENSE](https://www.google.com/search?q=LICENSE).

```

