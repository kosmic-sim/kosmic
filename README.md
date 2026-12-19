# Kosmic

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25417127.svg)](https://doi.org/10.5281/zenodo.25417127)
[![PyPI](https://img.shields.io/pypi/v/kosmic.svg)](https://pypi.org/project/kosmic/)
[![CI](https://github.com/kosmic-sim/kosmic/actions/workflows/ci.yml/badge.svg)](https://github.com/kosmic-sim/kosmic/actions/workflows/ci.yml)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

**Kosmic** is a unified C++20 and Python simulation platform for computational cosmology and classical lattice field theory. It combines a modular, concept-checked C++20 core and physics standard library with a declarative Python DSL that generates zero-overhead C++20 plugins, multi-backend execution (Serial, OpenMP, MPI, CUDA, Kokkos), transactional HDF5 persistence (`KODAT`), and an end-to-end statistical and Simulation-Based Inference (SBI) research stack.

## Highlights

- **Single unified entry point**: `import kosmic` exposes the core runtime, native C++20 extension (`kosmic._native`), typed DSL (`kosmic.dsl`), HDF5 container (`kosmic.kodat`), and CLI tooling (`kosmic.tools`) from one package.
- **High-throughput C++20 engine**: Contiguous owned-row lattice traversals, division-free interior finite-difference stencils (`Laplacian2`, `Laplacian4`), fused Leapfrog half-drifts with recorder lookahead, small-integer power strength reduction in DSL codegen, and cached OpenMP-parallel 3D FFTs (with optional `FFTW3` fast-path).
- **Multi-backend execution**: Target `serial`, `openmp`, `mpi`, `cuda`, or `kokkos` from the same model definition via `kosmic run --backend <name>`.
- **Reproducible scientific data (`KODAT`)**: Structured HDF5 archives with metadata trees, provenance hashes, transactional checkpoints, and zero-copy NumPy access.
- **Full observation & inference stack**: Gravitational-wave detector models (LISA, PTA, ground interferometers), observatory dataset registries, frequentist/Bayesian statistics, and PyTorch-backed SBI (`SNPE`, `SNLE`, `SNRE`).

## Installation

### Python (Full-Stack Linux Wheel)

```bash
pip install kosmic
```

The Linux wheel bundles the compiled `kosmic._native` C++20 extension, the `kosmic` CLI, all C++20 headers (`Kosmic` + `Kodat`), `libkosmic`, `KosmicConfig.cmake`, and `kosmic.pc` inside `kosmic/_prefix/` (auto-detected by `kosmic doctor` and `kosmic run`).

Optional extras for plotting and Simulation-Based Inference:

```bash
pip install "kosmic[viz,sbi]"
```

### From Source (C++20 + CLI + Python)

Use `install.sh` (Bash) or `install.fish` (Fish) to build and stage the unified prefix into `build/install`:

```bash
# Default Release build (C++20 headers, libkosmic, bin/kosmic, Python runtime)
./install.sh --with-openmp

# With MPI, CUDA, Kokkos, HDF5, or C++20 test suites
./install.sh --with-openmp --with-mpi --with-hdf5 --with-tests

# Install to a system or user prefix
cmake --install build --prefix ~/.local
```

### Downstream CMake Projects

```cmake
find_package(Kosmic REQUIRED)
target_link_libraries(my_sim PRIVATE Kosmic::Core Kosmic::Stdlib Kosmic::Backends)
```

## Quickstart

### CLI Workflow

```bash
# Inspect toolchain, backends, and active Kosmic prefix
kosmic doctor

# Scaffold a new simulation project
kosmic init my_study --template scalar-3d
cd my_study

# Compile and run on OpenMP (or serial / mpi / cuda / kokkos)
kosmic run --backend openmp --threads 4

# Run the built-in 3D stencil (MLUPS) & 3D FFT benchmark
kosmic bench --grid 128 --steps 20

# Inspect a KODAT HDF5 archive
kosmic inspect run.kodat
```

### Unified Python API & DSL

```python
import kosmic
from kosmic import dsl as kd

sim = (
    kd.Simulation("quartic_kg")
    .spacetime(dim=3)
    .periodic_box(length=16.0, extents=(64, 64, 64))
    .add_sector(
        kd.Sector("s")
        .add_field("phi", "SITE")
        .add_field("pi", "SITE")
        .add_conjugate("phi", "pi")
        .add_param("lam", 0.25)
    )
    .add_stage(
        kd.Stage("evolve")
        .evolver(
            kd.LeapfrogEvolver(
                kd.HamiltonianLaw()
                .add_drift("s", "phi", lambda ctx: ctx.field("s", "pi").at(ctx.site))
                .add_kick(
                    "s",
                    "pi",
                    lambda ctx: ctx.field("s", "phi").laplacian(ctx.site)
                    - ctx.param("s", "lam") * (ctx.field("s", "phi").at(ctx.site) ** 3),
                )
            )
        )
        .timestep(kd.FixedTimestep(0.02))
        .limit(kd.StepLimit(100))
    )
)

headers = kd.generate_headers(sim)
```

## Execution Backends

| Backend | Flag | CMake Option | Notes |
| :--- | :--- | :--- | :--- |
| Serial CPU | `--backend serial` | built-in | Reference single-threaded C++20 backend |
| OpenMP CPU | `--backend openmp --threads N` | `-DKOSMIC_WITH_OPENMP=ON` | Shared-memory CPU parallelism; bit-exact with Serial |
| MPI Distributed | `--backend mpi --ranks N` | `-DKOSMIC_WITH_MPI=ON` | 3D Cartesian domain decomposition with halo exchange |
| CUDA GPU | `--backend cuda --device 0` | `-DKOSMIC_WITH_CUDA=ON` | NVIDIA GPU execution with configurable `--block-size` |
| Kokkos | `--backend kokkos` | `-DKOSMIC_WITH_KOKKOS=ON` | Performance-portable CPU/GPU execution |

## Architecture

- `cpp/core/`: 15 header-only C++20 core simulation modules (`Kosmic::Core`) + runtime library (`libkosmic`).
- `cpp/stdlib/`: 13 C++20 physics & numerical modules (`Kosmic::Stdlib`: operators, FLRW backgrounds, gauge primitives, passive GW, multigrid/IMEX, cached/OpenMP 3D FFTs, power spectra, topological winding).
- `cpp/backends/`: Execution backends (`openmp`, `mpi`, `cuda`, `kokkos`).
- `kodat/`: `KODAT-SPEC-001` HDF5 container, transactional checkpoints, and lineage (`kodat::schema`, `kodat::hdf5`, `kodat`).
- `python/kosmic/`: Unified Python scientific platform:
  - `_native/`: Compiled C++20 native extension (zero-copy NumPy views, GIL-free stepping).
  - `runtime/`: Shared execution engine, validation, planning, structured events, and KODAT checkpointing.
  - `observables/`: `TheoreticalObservable` vs. `InstrumentObservable` transformation pipelines.
  - `instruments/`: Modular GW detectors (`LISAInstrument`, `PTAInstrument`, `GroundInterferometerInstrument`).
  - `observatories/`: Offline-capable dataset registry (`REAL`, `SYNTHETIC`, `MOCK`) with provenance & citations.
  - `statistics/`: NumPy/SciPy statistical analysis, intervals, GoF, AIC/BIC, PPC, and sensitivity.
  - `inference/`: PyTorch-backed Simulation-Based Inference (`SNPE`, `SNLE`, `SNRE`) with caching & SBC.
  - `visualization/`: 3-level configuration, runtime, and scientific plotting.
  - `dsl/`, `kodat/`, `tools/`: Unified lazy submodules re-exporting `kosmic_dsl`, `kodat`, and `kosmic_tools`.
- `python/kosmic_dsl/`: Typed Python DSL emitting type-checked C++20 header-only plugins.
- `tools/`: `kosmic` CLI (`kosmic_tools`).
- `docs/`: Sphinx + MyST documentation and `docs/architecture/IMPLEMENTATION_STATUS.md`.
- `examples/workflows/`: End-to-end research workflows (Abelian-Higgs GW, SBI, interactive monitoring).

## Testing

```bash
# C++20 unit & integration tests
./install.sh --with-openmp --with-tests --no-python
ctest --test-dir build --output-on-failure

# Python DSL & CLI tests
PYTHONPATH=python:kodat/python:tools python3 -m unittest discover -s tools/tests -v
PYTHONPATH=python:kodat/python:tools python3 -m unittest discover -s python/tests -v
```

## Citation

If you use Kosmic in academic work, please cite the Zenodo release (see also [`CITATION.cff`](CITATION.cff)):

```bibtex
@software{Kosmic,
  title     = {Kosmic: Unified C++20/Python Lattice Field Theory Simulation Platform},
  author    = {{Kosmic Contributors}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25417127},
  url       = {[invalid URL]
}
```

## License
Released under the [Apache-v2.0 License](./LICENSE).


