# Quickstart with the `kosmic` CLI

This tutorial walks through installing `kosmic-tools` globally, initializing a research repository, creating its Python environment, compiling and running a 3D scalar simulation, and inspecting the resulting `.kodat` HDF5 container.

## 1. Install `kosmic-tools` Globally

```bash
git clone https://github.com/kosmic-sim/kosmic-tools.git
cd kosmic-tools
pipx install .    # or: uv tool install .  /  pip install --user .
```

Configure the paths to your local Kosmic checkouts once in `~/.config/kosmic/config.json`:

```bash
kosmic config set repos.kosmic_core   ~/dev/kosmic-core
kosmic config set repos.kodat         ~/dev/kodat
kosmic config set repos.kosmic_python ~/dev/kosmic-python
kosmic doctor
```

## 2. Initialize a Research Repository

Run the interactive 4-step initializer:

```bash
kosmic init quartic-study
cd quartic-study
```

This scaffolds `kosmic.json`, `simulations/model.py`, `analysis/measurements.py`, `.gitignore`, `data/`, and `notebooks/`.

## 3. Initialize the Project Python Environment

```bash
kosmic env init --extras jupyter
kosmic env status
```

`kosmic env init` creates `.venv/` (using `uv` if available, else `python3 -m venv`), installs `numpy`, `scipy`, `matplotlib`, `h5py`, and editable installs of `kosmic-python` and `kodat`.

## 4. Build, Run, and Inspect

```bash
# Lower simulations/model.py -> C++20 headers and compile native binary
kosmic build

# Execute and persist snapshots into data/run01.kodat
kosmic run --out data/run01.kodat --snapshot-every 5

# Inspect hierarchy, fields, checksums, and committed checkpoints
kosmic inspect data/run01.kodat --metadata
```

If HDF5 C libraries are not yet installed on your machine, you can still verify compilation and execution in dry-run mode using `kosmic run --no-hdf5`.
