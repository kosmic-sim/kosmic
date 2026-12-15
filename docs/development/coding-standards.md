# Coding & Verification Standards

## 1. Strict C++20 Compilation Flags

Every C++20 translation unit in `kosmic-core`, `kosmic-stdlib`, `kodat`, and generated plugins must compile with zero warnings under:

```text
-std=c++20 -O2 -Wall -Wextra -Wpedantic -Wconversion -Werror -fno-fast-math -ffp-contract=off
```

- **`-fno-fast-math -ffp-contract=off`** prevents non-associative floating-point reordering and fused multiply-add contractions from breaking bit-exact reproducibility and symplectic energy bounds.
- **PascalCase Filenames:** All C++ headers and sources use `PascalCase.h` / `PascalCase.cc` organized into `<module>/include/Kosmic/<Module>/PascalCase.h`.

## 2. Software Correctness vs. Scientific Correctness

Kosmic separates verification into two tiers:
1. **Unit & Compile-Fail Tests (per repository):** Verify algebraic invariants, concept rejections (`WILL_FAIL TRUE`), handle semantics, ghost filling, known-answer Philox vectors, and bit-exact restart.
2. **Scientific Validation (`kosmic-validation`):** Verifies continuum convergence order ($\mathcal{O}(\Delta t^2)$, $\mathcal{O}(\Delta t^4)$), conservation laws (Minkowski energy, FLRW Friedmann constraint, gauge Gauss law), and cross-framework agreement (e.g., against CosmoLattice, Figueroa et al. 2021).

## 3. Zero-Dependency Rule for Core and CLI

- `kosmic-core` must never include third-party headers (`hdf5.h`, `Kokkos_Core.hpp`, `mpi.h`, `nlohmann/json.hpp`).
- `kosmic-tools` must depend only on the Python standard library so it remains cleanly system-installable.
