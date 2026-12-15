# Execution Backends & Memory Semantics

## 1. Orthogonal Backend Product

A `Backend<E, M, D>` is the Cartesian product of three independent policies constrained by a compile-time accessibility trait `Accessible<E, M>::value`:

- **`ExecutionPolicy` (`E`):** `parallelFor(Range, f)`, `parallelSum(Range, f)`, `fence()`.
- **`MemoryPolicy` (`M`):** Provides `Buffer<T>` satisfying `StorageHandle<H, T>` and `allocate<T>(label, n)`.
- **`DistributionPolicy` (`D`):** `rank()`, `size()`, `allReduceSum(double)`, `allReduceMax(double)`, `barrier()`.

`kosmic-core` ships only the standard-C++ reference `SerialBackend = Backend<SerialExecution, HostMemory, SingleProcess>`. Kokkos, CUDA, HIP, OpenMP, and MPI implementations live in `kosmic-backends` without adding dependencies to `kosmic-core`.

## 2. Handle Semantics (`StorageHandle`)

Every `Buffer<T>` (and transitively `FieldStorage`, `SectorStorage`, and `FieldConfiguration`) obeys **reference-counted handle semantics** matching `Kokkos::View`:
- **Copy (`auto b = a;`):** $O(1)$, shares the underlying allocation.
- **Deep Copy (`auto c = a.clone();`):** Allocates an independent buffer and copies all elements synchronously.
- **`const` Handle $\neq$ `const` Data:** `operator[](i)` on a `const` handle returns `T&`, allowing kernel lambdas to capture handles by value (`KOSMIC_LAMBDA`) and write through them.

## 3. Device Portability Macros (`Portability.h`, `Math.h`)

To keep `kosmic-core` pure C++20 while remaining CUDA/HIP-compatible under Kokkos:
- `KOSMIC_FUNCTION` defaults to empty; device backends define it to `KOKKOS_FUNCTION`.
- `KOSMIC_LAMBDA` defaults to `[=]`; device backends define it to `KOKKOS_LAMBDA`.
- Device-callable math goes through `kosmic::utils::math` (`floor`, `round`, `sqrt`, `log`, `exp`, `sin`, `cos`), overridable build-wide via `KOSMIC_MATH_HEADER`.
- Kernel lambdas must name concrete parameter types (no `auto` parameters) and must never be nested inside another lambda (e.g., `ConfigurationAlgebra.h` isolates every kernel in a named `detail::*Storage` helper).
