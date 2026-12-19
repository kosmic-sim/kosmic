# Kosmic Tools (`kosmic_tools`)

Unified command-line interface (`kosmic`) for the **Kosmic** monorepo. Uses only the Python standard library so `<prefix>/bin/kosmic` runs cleanly anywhere, while automatically resolving the installed Kosmic prefix (`include/`, `lib/`, `lib/cmake/kosmic/`) or the monorepo checkout root.

## Build & Install (Unified Monorepo)
```bash
# Bash / POSIX: builds into ./build and stages bin/, include/, lib/ into ./build/install
./install.sh

# Fish shell
./install.fish

# Or install directly to a specific prefix (e.g. ~/.local or /opt/kosmic)
./install.sh --prefix "$HOME/.local"
# Or re-install from an existing build directory:
cmake --install build --prefix /opt/kosmic
```

## Quickstart
```bash
# 1. Verify toolchain and unified installation (auto-detected)
kosmic doctor

# 2. Initialize a new research repository step-by-step
kosmic init my-study
cd my-study

# 3. Create the project's Python environment (kosmic, kosmic_dsl, kodat, numerical stack)
kosmic env init

# 4. Build, run, and inspect
kosmic build
kosmic run --out data/run01.kodat
kosmic inspect data/run01.kodat
```
