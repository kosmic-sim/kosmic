# Dynamical Laws & Footprint Calculus

**Result:** A dynamical law $\mathcal{L} : \mathcal{C} \to T\mathcal{C}$ is a pure, stateless evaluation of rates or forces that declares its exact `ReadSet` (field + stencil footprint) and `WriteSet` (accumulate-only targets) at compile time. This enables automatic ghost-width derivation, compile-time synchronization scheduling, and strict enforcement of Hamiltonian separability.

## 1. Stencil Footprint Vocabulary

Every read dependency `Reads<Sector, Field, Stencil>` specifies a spatial neighborhood relative to the evaluation site $x$:

| Stencil | Radius | Diagonal? | Collective? | Physical Example |
| :--- | :---: | :---: | :---: | :--- |
| `Point` | $0$ | No | No | Local potential $V'(\phi)$, canonical drift $\pi / a^3$ |
| `Star<R>` | $R \ge 1$ | No | No | Second-order Laplacian (`Star<1>`), fourth-order Laplacian (`Star<2>`) |
| `Box<R>` | $R \ge 1$ | Yes | No | Gauge plaquettes $U_{ij}$, field-strength clover terms (`Box<1>`) |
| `Global<St>` | `St::radius` | `St::diagonal` | Yes | Volume-averaged energy density $\langle \rho \rangle$ entering Friedmann equations |

Nesting `Global<Global<...>>` is rejected at compile time (`requires(!St::collective)`).

## 2. Accumulate-Only Writes & Additive Composition

Law terms never overwrite destination fields; they accumulate (`+= scale * ...`) into declared write targets:
- `AccumulatesMomentum<S, P>` (`WriteKind::MOMENTUM`) — requires $P$ to be a canonical momentum in `S::conjugates`.
- `AccumulatesCoordinate<S, Q>` (`WriteKind::COORDINATE`) — requires $Q$ to be a canonical coordinate in `S::conjugates`.
- `AccumulatesRate<S, F>` (`WriteKind::RATE`) — valid for any field $F \in S$.

Because writes are additive, multiple physical terms compose via `LawSum<L_1, \dots, L_n>` whose `reads` and `writes` are the compile-time concatenations of the constituent terms. Floating-point summation order is fixed by declaration order for reproducibility. Inter-sector couplings (e.g., Yukawa or gauge-scalar interactions) require no special coupling abstraction—they are simply law terms reading fields from multiple sectors.

## 3. `SeparableHamiltonianLaw` vs. `RateLaw`

Kosmic enforces two disjoint evaluation capabilities:

### Separable Hamiltonian Systems ($H = T(\pi) + V(q)$)
A `SeparableHamiltonianLaw` requires:
1. Every leaf term is either a **Kick** (reads only canonical coordinates, writes only `MOMENTUM`) or a **Drift** (reads only canonical momenta at `Point`, writes only `COORDINATE`).
2. At least one kick term and at least one drift term exist.
3. **Unique Drift Target Rule:** Each canonical coordinate $Q$ may be written by **at most one** drift term. This is required for non-Abelian gauge links $U_i \in \mathrm{SU}(N)$, where the drift is a non-additive group action $U_i \leftarrow \exp(i\,\Delta t\,E_i)\,U_i$ rather than vector addition. Multiple kick terms may still accumulate into the same Lie-algebra momentum $E_i$.

Because kick and drift read/write sets are disjoint, `applyKicks` and `applyDrifts` operate **in-place** with zero scratch buffers.

### General First-Order Systems ($\dot{X} = F(X, t)$)
A `RateLaw` requires all writes to have `WriteKind::RATE` and evaluates `accumulate(ctx, config, rates, scale)` into a rate container. Non-canonical, dissipative, hydrodynamic, or self-consistent Friedmann systems use `RateLaw` with explicit Runge–Kutta evolvers.

## 4. Optional Capabilities (`LawCapabilities.h`)

- **`EnergyMomentumProvider`:** A `LawSum` satisfies `EnergyMomentumProvider` if and only if **every** leaf term implements `energyMomentum(ctx, config) -> EnergyMomentum{kinetic, gradient, potential, pressure}`. A partial sum is rejected at compile time so total energy is never silently incomplete.
- **`ConstraintProvider`:** Any leaf may declare `using constraints = ConstraintList<...>;` (e.g., Gauss's law for a gauge sector), collected via `ImpliedConstraintsOf<L>`.
