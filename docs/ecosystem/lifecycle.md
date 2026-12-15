# End-to-End Scientific Workflow

This page traces a concrete research investigation—such as simulating Abelian-Higgs cosmic strings or a 3D quartic scalar field—across the ecosystem.

1. **Formulation (`kosmic-theory`):** Establish the continuum action, metric signature (`MOSTLY_PLUS` $(-,+,+,+)$), unit conventions (natural Heaviside–Lorentz units, $\hbar = c = 1$), canonical momenta, and discrete lattice stencils.
2. **Project Scaffolding (`kosmic-tools`):** Run `kosmic init` to generate `kosmic.json`, starter model files, and `.venv` via `kosmic env init`.
3. **Model Specification (`kosmic-python` or C++20):** Define `Spacetime`, `Domain`, `Sector`s, `Conjugate` pairs, `HamiltonianLaw`/`RateLaw`, `Stage`s, and `Constraint`s in Python (`kosmic_dsl`) or directly in C++20.
4. **Validation & Lowering (`kosmic-python`):** The DSL frontend validates all `kosmic-core` invariants (uniqueness, placement matching, Hamiltonian kick/drift separation, stencil ghost widths) before emitting header-only C++20 (`Theory.h`, `Laws.h`, `Strategies.h`, `Simulation.h`, `kosmic_plugin.json`).
5. **Compilation & Execution (`kosmic-tools` + `kosmic-core` + `kosmic-backends`):** `kosmic build` synthesizes a runner `main.cc` wired to `KodatRecorder<D>`, compiles with strict IEEE-754 flags (`-fno-fast-math -ffp-contract=off`), and `kosmic run` executes the simulation.
6. **Persistence & Branching (`kodat`):** Snapshots and transactional checkpoints are committed to an HDF5 `.kodat` container with chunking, deflate compression, Fletcher32 checksums, open `MetadataTree` provenance, and lineage pointers for branched continuations.
7. **Post-Hoc Analysis & Inference (`kosmic-python` + `kosmic-sbi`):** Researchers inspect runs with `kosmic inspect`, compute power spectra and observables lazily via `KodatGateway` + `@measurement`, and feed summary statistics into `kosmic-sbi`.
