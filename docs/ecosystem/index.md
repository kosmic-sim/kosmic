# Ecosystem Architecture

Kosmic is organized into **five conceptual layers** plus two cross-cutting foundations. Each repository is independently versioned and communicates across explicit public interfaces rather than shared internal state.

## Conceptual Layers

| Layer | Repositories | Primary Responsibility |
| :--- | :--- | :--- |
| **Layer 05 — Research & Applications** | `kosmic-notebooks`, `kosmic-sbi` | Executable demonstrations, simulation-based inference, PTA/LISA/ET observational pipelines |
| **Layer 04 — Research Infrastructure** | `kodat`, `kosmic-tools`, `kosmic-workflows`, `kosmic-validation` | Transactional HDF5 persistence & lineage, system CLI, Slurm/sweep orchestration, convergence benchmarks |
| **Layer 03 — Scientific Programming** | `kosmic-python` | Typed Python DSL, IR validation, C++20 header generation, `@measurement` analysis & visualization |
| **Layer 02 — Scientific & Compute Components** | `kosmic-stdlib`, `kosmic-backends` | Reusable field-theory models/operators/backgrounds; Kokkos, CUDA, OpenMP, and MPI backends |
| **Layer 01 — Foundational Architecture** | `kosmic-core` | Header-only C++20 computational abstractions, compile-time type checking, execution & serialization contracts |
| **Cross-Cutting Foundations** | `kosmic-theory`, `kosmic-docs` | Mathematical derivations, formal specifications, and unified collaboration documentation |

## Architectural Separation of Concerns

The central architectural invariant of Kosmic is the four-way separation between:

1. **Computational Structure (`kosmic-core`):** Defines *how* fields, sectors, lattices, dynamical laws, evolvers, stages, and transitions compose—without knowing any specific physical theory or GPU/MPI API.
2. **Physical Realizations (`kosmic-stdlib` & user plugins):** Implements concrete Lagrangians, potentials, gauge interactions, and analytic backgrounds on top of `kosmic-core` concepts.
3. **Hardware Execution (`kosmic-backends`):** Implements `ExecutionPolicy`, `MemoryPolicy`, and `DistributionPolicy` without leaking backend headers into physical laws.
4. **Researcher Interface & Persistence (`kosmic-python`, `kodat`, `kosmic-tools`):** Translates high-level mathematical specifications into validated C++20 code, compiles and executes runs, and persists resumable, inspectable HDF5 containers.

```{toctree}
:maxdepth: 2

dependency-policy
lifecycle
```
