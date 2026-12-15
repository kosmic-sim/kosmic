# Ecosystem Compatibility Matrix

| Repository | Current Version | Contract / Schema Version | Required Upstream |
| :--- | :---: | :--- | :--- |
| `kosmic-core` | `2.0.0` | 15 C++20 header modules (`Kosmic::Core`) | C++20 compiler (GCC $\ge 11$, Clang $\ge 12$) |
| `kodat` | `0.1.0` | `KODAT-SPEC-001` v1.0 | `h5py >= 3.10`, `numpy >= 1.24`, optional `libhdf5` + `kosmic-core 2.0.0` |
| `kosmic-python` | `0.2.0` | `kosmic_plugin.json` v2.0 | Python $\ge 3.10$, `numpy >= 1.24`, targets `kosmic-core 2.0.0` |
| `kosmic-tools` | `0.1.0` | `kosmic.json` v1.0 | Python $\ge 3.10$ (stdlib only), orchestrates `kosmic-core`, `kodat`, `kosmic-python` |
| `kosmic-stdlib` | `0.1.0` | Optional physics modules | `kosmic-core 2.0.0` |

## References

- Carpenter, M. H., & Kennedy, C. A. (1994). *Fourth-order 2N-storage Runge-Kutta schemes*. NASA Technical Memorandum 109112.
- Figueroa, D. G., Florio, A., Torrenti, F., & Valkenburg, W. (2021). *CosmoLattice: A modern code for lattice simulations of scalar and gauge field dynamics in an expanding universe*. arXiv:2102.01031.
- Forest, E., & Ruth, R. D. (1990). Fourth-order symplectic integration. *Physica D*, 43(1), 105–117.
- Salmon, J. K., Moraes, M. A., Dror, R. O., & Shaw, D. E. (2011). Parallel random numbers: as easy as 1, 2, 3. *Proceedings of SC'11*.
- Yoshida, H. (1990). Construction of higher order symplectic integrators. *Physics Letters A*, 150(5–7), 262–268.
