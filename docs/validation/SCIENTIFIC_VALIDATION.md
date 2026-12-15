# Kosmic Scientific Validation & Limitations Report

## 1. Software Correctness vs. Physical Validation
Passing unit tests verifies algebraic and software invariants (handle semantics, memory safety, zero-copy views, serialization round-trips). Physical accuracy additionally requires continuum convergence, conservation-law verification, and explicit validity-domain bounds.

## 2. Validated Physical & Statistical Properties
- **Symplectic & Gauge Conservation (`cpp/core` + `cpp/stdlib`):**
  - 2nd-order Leapfrog and 4th-order Yoshida4 phase convergence verified in `SplittingEvolver.cc`.
  - Vacuum Maxwell lattice Gauss law preserved to machine precision (`< 1e-14`) in `OperatorsGaugeBackgroundTests.cc`.
  - Exact U(1) plaquette topological winding count verified on vortex–antivortex pairs in `TopologicalAndEnergyTests.cc`.
  - Bit-exact restart and provenance-driven reproduction verified in `Serialization.cc` and `example_c_interactive_workflow.py`.
- **Detector Response & Cosmological Propagation (`kosmic.observables`, `kosmic.instruments`):**
  - LISA strain sensitivity curve follows Robson, Cornish & Liu (2019), CQG 36, 105011.
  - Radiation-era GW redshifting follows standard entropy-conserving transfer ($\Omega_{\mathrm{GW},0} h^2 \propto (g_*/g_{*,0})^{-1/3}$).
- **Simulation-Based Inference (`kosmic.inference`):**
  - Parameter recovery verified across `SNPE`, `SNLE`, and `SNRE` on synthetic Gaussian linear and LISA-band stochastic GW benchmarks (`test_kosmic_platform.py` and `example_b_gw_sbi.py`).
  - Simulation-Based Calibration (Talts et al. 2018) and Posterior Predictive Checks are integrated directly into `PosteriorResult`.

## 3. Known Limitations & Validity Domains
- **Small-box demonstration grids:** Examples A and C run on $8^3$ periodic lattices in Minkowski space with passive GW sourcing for rapid verification; production cosmic-string scaling studies require larger lattices ($\ge 256^3$), FLRW expansion, and fat-string/physical-width convergence checks.
- **CPU Serial native backend:** Only `Serial()` is compiled in the current native build; `OpenMP`, `CUDA`, and `Kokkos` report `available=False` and fail validation explicitly rather than falling back silently.
- **Analytical detector PSDs:** `PTAInstrument` and `GroundInterferometerInstrument` use analytical noise approximations suitable for forecasting and pipeline testing, not full time-domain pulsar timing or strain-interferometer calibration.
- **External observational datasets:** No real observatory data are bundled or fabricated; researchers register real datasets offline via `kosmic.observatories.DatasetRegistry` or `load_spectrum_csv` / `load_nanograv_free_spectrum_json`.
