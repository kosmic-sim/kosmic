# Kosmic Collaboration Documentation

**Open, type-driven computational infrastructure for theoretical and computational physics.**

Kosmic is a modular ecosystem of interoperable C++20 and Python repositories supporting the complete lifecycle of scientific computation: from mathematical formulation and compile-time-checked numerical models to high-performance execution, transactional HDF5 persistence, scientific validation, and simulation-based inference.

Rather than maintaining a monolithic simulation code, Kosmic separates the **foundational computational abstractions** (`kosmic-core`), **reusable physical building blocks** (`kosmic-stdlib`), **hardware execution backends** (`kosmic-backends`), **scientific programming interface** (`kosmic-python`), **persistent data infrastructure** (`kodat`), and **developer tooling** (`kosmic-tools`).

::::{grid} 2
:gutter: 3

:::{grid-item-card} Ecosystem Architecture
:link: ecosystem/index
:link-type: doc

Five-layer repository organization, narrow dependency contracts, and the end-to-end scientific workflow.
:::

:::{grid-item-card} Theoretical Foundations
:link: theory/index
:link-type: doc

Type-driven invariants, lattice geometry, read/write footprint calculus, symplectic/RK evolution, and deterministic persistence.
:::

:::{grid-item-card} Core Software Architecture
:link: architecture/index
:link-type: doc

In-depth reference for all 15 `kosmic-core` C++20 modules, simulation staging, memory handle semantics, and the `kodat` seam.
:::

:::{grid-item-card} Tutorials & Guides
:link: tutorials/index
:link-type: doc

Hands-on walkthroughs using the `kosmic` CLI, Python DSL, C++20 sector authoring, and post-hoc `KodatGateway` analysis.
:::
::::

```{toctree}
:maxdepth: 2
:caption: Contents

ecosystem/index
theory/index
architecture/index
tutorials/index
development/index
```
