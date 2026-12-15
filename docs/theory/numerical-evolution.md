# Numerical Evolution & Synchronization

**Result:** Evolvers turn a stateless `DynamicalLaw` into an `InPlace` time-stepping strategy $\mathcal{E}[\mathcal{L}, \Delta t] : \mathcal{C} \to \mathcal{C}$. Both ghost synchronization and required halo widths are derived automatically from the law's compile-time `ReadSet`.

## 1. Symplectic Splitting Evolvers (`SplittingEvolver.h`)

For a `SeparableHamiltonianLaw` with drift operator $D(h)$ and kick operator $K(h)$, a symmetric drift-kick-drift splitting scheme of $m$ kicks and $m+1$ drifts applies:

$$
\Phi_{\Delta t} = D(c_m \Delta t) \circ K(d_{m-1} \Delta t) \circ \cdots \circ K(d_0 \Delta t) \circ D(c_0 \Delta t),
\qquad \sum_{i=0}^{m} c_i = 1, \quad \sum_{i=0}^{m-1} d_i = 1.
$$

Built-in compile-time verified schemes (`SplittingScheme` concept):
- **`Leapfrog` (Order 2):** $c = (\frac{1}{2}, \frac{1}{2})$, $d = (1)$.
- **`Yoshida4` (Order 4; Forest & Ruth 1990; Yoshida 1990):** $w_1 = (2 - 2^{1/3})^{-1}$, $w_0 = -2^{1/3} w_1$, with $c = (\frac{w_1}{2}, \frac{w_0+w_1}{2}, \frac{w_0+w_1}{2}, \frac{w_1}{2})$ and $d = (w_1, w_0, w_1)$. Note that $w_0 < 0$ introduces a backward sub-step.

### Sub-Step Background Evaluation
To preserve formal order in expanding FLRW spacetimes (where $a(t)$ appears in kinetic and potential terms), each drift $i$ of length $c_i \Delta t$ evaluates the background at the sub-interval midpoint $t_0 + (s_{i-1} + \frac{1}{2} c_i)\Delta t$ before `applyDrifts`, and at the drift endpoint $t_0 + s_i \Delta t$ afterwards (with exact $t_0 + \Delta t$ on the final drift). Because `BackgroundLaw::evaluateAt(ctx, state, t)` is order-independent, Yoshida4's backward sub-step requires no time-integration reversibility.

## 2. Explicit Runge–Kutta Evolvers (`RungeKuttaEvolver.h`)

For `RateLaw` systems whose write targets satisfy `VectorSpaceValue<T>` (rejecting group-valued $\mathrm{SU}(N)$ links at compile time), Kosmic provides two RK families:

1. **Butcher Tableau (`ButcherEvolver`):** `ClassicRK4` (4th order, 4 stages), `SSPRK3` (3rd order Shu–Osher, non-monotonic $c = (0, 1, \frac{1}{2})$), and `Heun2` (2nd order).
2. **Williamson 2N Low-Storage (`LowStorageEvolver`):** Default `CarpenterKennedyRK45` (Carpenter & Kennedy 1994, NASA TM-109112 solution 3 — 5-stage, 4th-order scheme requiring only **one** scratch register $\Delta U$):

$$
\Delta U \leftarrow A_i \Delta U + \Delta t \, F(U, t_0 + C_i \Delta t), \qquad U \leftarrow U + B_i \Delta U.
$$

### Selective Workspace Allocation
At $N^3 = 1024^3$, cloning every field for RK registers is prohibitive. `FieldConfiguration::cloneFields<Writes>()` deep-clones **only** the distinct fields in `L::writes`; all non-evolved fields are shared via $O(1)$ handle views (`withFieldsFrom<Writes>`). Workspaces are allocated once on the first step, checked for layout compatibility via `sameStructure<Writes>`, and never checkpointed.

## 3. Prescribed vs. Self-Consistent Backgrounds (`BackgroundLaw.h`)

- **Prescribed (`MinkowskiBackground`, `AnalyticBackground<Model>`):** Sets `(clock.t, clock.a, clock.aDot)` directly from $t$.
- **Self-Consistent (`SelfConsistentBackground<S, A, ADot>`):** Scale factor $a$ and $\dot{a}$ are `HOMOGENEOUS` fields evolved by the dynamical law alongside the lattice fields (using `Global<...>` energy reductions). Before every RK stage evaluation, `evaluateAt` binds `stage.clock.a` and `stage.clock.aDot` to that stage's values via `ctx.hostRead(...)`, ensuring every field rate sees the consistent stage scale factor.

## 4. Compile-Time Ghost Synchronization & Halo Derivation

- **Ghost Width Derivation:** `setup::requiredGhostWidth<Spec>` computes $\max$ `reads::maxRadius` across every stage's evolver law and constraints at compile time. Setup rejects any user-requested ghost width narrower than this bound.
- **Minimal Synchronization:**
  - In `SplittingEvolver`, drifts read momenta at `Point` and never synchronize. Kicks synchronize `KickReads<L>` only when `kickReads::maxRadius > 0`.
  - In `RungeKuttaEvolver`, `L::reads` is synchronized before each stage evaluation only when `reads::maxRadius > 0`.
  - At step end, coordinate ghosts are left stale; `StageExecutor` synchronizes each `Constraint::reads` immediately before evaluating that constraint.
- **Axis-Sweep Ghost Fill (`GhostFill.h`):** Ghosts are filled sequentially along axes $a = 0, \dots, d-1$ with prior axes swept over full local extents, automatically populating edges and corners for `Box<R>` stencils.
