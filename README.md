# Kosmic — Unified Early-Universe Cosmology Simulation Platform

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C.svg)]()
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)]()

**Kosmic** is a greenfield, Apache-2.0 ISO C++20 and Python 3.11+ computational laboratory for early-Universe cosmology. It unifies lattice field theory, topological defects, relativistic hydrodynamics & MHD, kinetic Boltzmann transport, 3+1 BSSN numerical relativity, gravitational-wave observables, and simulation-based inference (SBI) under one explicit coupled-system contract (`ADR-0006` / `ADR-0008`).

## Repository Layout

- `src/core/` — Frozen C++20 substrate: 3D uniform mesh, SoA `FieldView3D`, symplectic/spectral/IMEX integrators, Kokkos + MPI-3.1 backend, conservative Berger–Colella AMR, atomic SHA-256 `.kchk` checkpoints, and `ADR-0008` `CouplingGraph` + `UnifiedRunner`.
- `src/physics/` — Early-Universe physics modules: real/complex/multi-field/curved-space scalars, inflation & Mukhanov–Sasaki, preheating & oscillons, axions & $\phi F\tilde{F}$, stochastic/Dirac/2PI quantum modules, ultralight DM & Horndeski/$f(R)$, Abelian-Higgs & $SU(2)$-Higgs gauge theories, cosmic-string geometry/VOS/hybrid defects, helical magnetogenesis, 3D CT relativistic resistive MHD, finite-$T$ $V_{\text{eff}}$ & $O(3)/O(4)$ bounces, 3D HLLC relativistic hydrodynamics, and Boltzmann kinetics/baryogenesis/neutrinos.
- `src/relativity/` — 3+1 BSSN numerical relativity & apparent-horizon PBH collapse (`bssn/`), TT-projected GW spectra/UETCs/SIGW/chirality/detectors (`gravitational_waves/`), and primordial bispectrum + PTA/LISA/ET likelihoods (`observables/`).
- `src/apps/cli/` — `kosmic` CLI (`doctor`, `init`, `validate`, `run`, `run-unified`, `list-sectors`, `inspect`, `reproduce`).
- `python/` — `kosmic_py` package: fluent `Kosmic` / `Experiment` Python DSL, modular `Measurement` framework (lattice nodes, slices, strings, energy, constraints, custom `@measurement`), IBM-style vector `viz` module, `.kchk` reader, LHS/Sobol sweeps, active-learning SBI, Richardson UQ, and Jupyter notebooks.
- `examples/` & `tutorials/` — 16 runnable C++20 examples, plotting scripts, and domain/platform tutorials.
- `docs/` — Sphinx + ReadTheDocs documentation site (`.readthedocs.yaml`).
- `papers/` — Flagship & Domain LaTeX manuscripts with figure scripts.

## Quickstart

```bash
./scripts/setup.sh
./build/kosmic doctor
./build/kosmic list-sectors
```

## Python Fluent DSL, Modular Measurements & Visualization

```python
from kosmic_py import (
    Kosmic, Experiment, Prior,
    LatticeNodeProbe, StringNetworkMeasurement, EnergyBudgetMeasurement, viz,
)

app = Kosmic(binary="./build/kosmic", backend="openmp")
exp = (
    Experiment("abelian-higgs-lisa")
    .grid(64, 64, 64, Lx=32.0)
    .add_sector("strings", "abelian_higgs", lambda_h=2.0, e_gauge=1.0)
    .add_sector("plasma", "relativistic_mhd", sigma=25.0)
    .couple("strings", "plasma")
    .add_measurement(LatticeNodeProbe("nodes", "phi", nodes=[(4, 4, 4)]))
    .add_measurement(StringNetworkMeasurement("strings", extract_loops=True))
    .add_measurement(EnergyBudgetMeasurement("energy", check_conservation=True))
    .observe("gw", kind="gw", detectors=["LISA_4yr", "PTA_15yr"])
)
app.validate(exp)
```

## Documentation

Build the Sphinx documentation locally:
```bash
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```
