# Kosmic Scientific Computing Platform

Unified monorepo consolidating the Kosmic C++20 computational cosmology ecosystem and Python scientific research environment.

## Architecture
- `cpp/core/`: 15 header-only C++20 core simulation modules (`Kosmic::Core`).
- `cpp/stdlib/`: 13 header-only C++20 physics & numerical primitive modules (`Kosmic::Stdlib`).
- `cpp/theory/`: Mathematical foundations & formal specification workspace (placeholder).
- `kodat/`: `KODAT-SPEC-001` HDF5 container, transactional checkpoints, and lineage (`kodat::schema`, `kodat::hdf5`, `kodat`).
- `python/kosmic/`: Unified Python scientific platform:
  - `_native/`: Compiled C++20 native extension (zero-copy NumPy views, GIL-free stepping).
  - `runtime/`: Shared execution engine, validation, planning, structured events, and Kodat checkpointing.
  - `observables/`: `TheoreticalObservable` vs `InstrumentObservable` transformation pipelines.
  - `instruments/`: Modular GW detectors (`LISAInstrument`, `PTAInstrument`, `GroundInterferometerInstrument`).
  - `observatories/`: Offline-capable dataset registry (`REAL`, `SYNTHETIC`, `MOCK`) with provenance & citations.
  - `statistics/`: NumPy/SciPy statistical analysis, intervals, GoF, AIC/BIC, PPC, and sensitivity.
  - `inference/`: PyTorch-backed Simulation-Based Inference (`SNPE`, `SNLE`, `SNRE`) with caching & SBC.
  - `visualization/`: 3-level configuration, runtime, and scientific plotting.
- `python/kosmic_dsl/`: Typed Python DSL emitting type-checked C++20 header-only plugins.
- `tools/`: `kosmic` CLI (`kosmic_tools`).
- `docs/`: Sphinx + MyST documentation and `docs/architecture/IMPLEMENTATION_STATUS.md`.
- `examples/workflows/`: End-to-end research workflows (Abelian-Higgs GW, SBI, interactive monitoring).
