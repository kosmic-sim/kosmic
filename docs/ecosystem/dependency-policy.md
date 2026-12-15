# Dependency & Independence Policy

Kosmic repositories are governed by a deliberately narrow, acyclic dependency graph. Circular dependencies are strictly prohibited.

## Dependency Graph

```{mermaid}
graph BT
    core[kosmic-core<br/>C++20 header-only]
    stdlib[kosmic-stdlib<br/>Reusable physics] --> core
    backends[kosmic-backends<br/>Kokkos / CUDA / MPI] --> core
    kodat[kodat<br/>HDF5 + Python + Adapter] -. optional adapter .-> core
    py[kosmic-python<br/>Python DSL & Codegen] -. emits C++20 for .-> core
    py -. optional .-> stdlib
    py -. DataGateway .-> kodat
    tools[kosmic-tools<br/>System CLI] --> py
    tools --> kodat
    tools --> core
    sbi[kosmic-sbi<br/>Inference] --> kodat
    val[kosmic-validation<br/>Benchmarks] --> tools
    val --> kodat
```

## Governing Principles

| Principle | Requirement |
| :--- | :--- |
| **Independent Development** | Each repository maintains its own CI, unit tests, and development cadence. |
| **Independent Versioning** | Every repository follows Semantic Versioning (`MAJOR.MINOR.PATCH`). |
| **Zero Core External Dependencies** | `kosmic-core` requires only a C++20 compiler and standard library. No HDF5, Kokkos, MPI, or JSON library may enter `kosmic-core`. |
| **Standalone Persistence** | `kodat` is usable independently of Kosmic; its Kosmic integration lives strictly inside `cpp/adapters/kosmic/` and `python/kodat/gateway.py`. |
| **Public Contracts** | Cross-repository boundaries use versioned schemas (`kosmic_plugin.json` v2.0, `KODAT-SPEC-001` v1.0, `kosmic.json` v1.0). |
| **No Silent Fallbacks** | Missing optional capabilities (e.g., HDF5 in `kosmic build`, `CheckpointRecorder` on `CHECKPOINT_AND_WARN`) fail explicitly at configure/setup time. |
