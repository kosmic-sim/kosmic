# Spacetime, Geometry, and Lattices

**Result:** Kosmic separates compile-time spacetime conventions (`Spacetime<D, Signature>`), runtime coordinate geometry (`CoordinateDomain<D>`, `EuclideanGeometry`), global discretization (`UniformLattice`), and rank-local storage (`Decomposition`, `LocalLattice`). Space is discretized on the lattice; time and homogeneous expansion live in `Clock`.

## 1. Coordinate Domain & Minimum-Image Convention

A $d$-dimensional spatial domain $\Omega = \prod_{a=0}^{d-1} [l_a, u_a]$ is defined by per-axis lower bounds $l_a$, upper bounds $u_a > l_a$ (finite), and per-axis periodicity flags $p_a \in \{\text{true}, \text{false}\}$, where $L_a = u_a - l_a$:

- **Periodic axis ($p_a = \text{true}$):** Half-open fundamental domain $[l_a, u_a)$ with identification $x_a \sim x_a + L_a$.
- **Bounded axis ($p_a = \text{false}$):** Closed interval $[l_a, u_a]$; both endpoints are physical nodes.

For two positions $x, y \in \Omega$, the coordinate displacement $\Delta = \text{separation}(x, y)$ is defined component-wise as $y_a - x_a$ on bounded axes, and by the **minimum-image convention** on periodic axes:

$$
\Delta_a(x, y) = (y_a - x_a) - L_a \, \operatorname{round}\!\left(\frac{y_a - x_a}{L_a}\right) \in \left[-\frac{L_a}{2}, \, \frac{L_a}{2}\right]
$$

where $\operatorname{round}$ rounds half away from zero (`std::round`). Under this convention, exact antisymmetry $\Delta(x, y) = -\Delta(y, x)$ holds everywhere, including at the measure-zero tie $|y_a - x_a| = L_a/2$.

## 2. Node Spacing & Placements

On a uniform rectilinear lattice with $N_a$ nodes along axis $a$, the lattice spacing $\Delta x_a$ is:

$$
\Delta x_a = \begin{cases}
L_a / N_a, & p_a = \text{true} \quad (N_a \ge 1), \\
L_a / (N_a - 1), & p_a = \text{false} \quad (N_a \ge 2).
\end{cases}
$$

Node coordinates are $x_{a, i} = l_a + i\,\Delta x_a$ for $i \in \{0, \dots, N_a - 1\}$. Axis $0$ is fastest-varying in linear memory ($\text{stride}_0 = 1$, $\text{stride}_a = \prod_{b < a} N_b$).

Kosmic supports four `LatticePlacement` kinds:

| Placement | Geometric Location | Index Formula | Physical Count (Periodic vs. Bounded) |
| :--- | :--- | :--- | :--- |
| `SITE` | Lattice node $x_{\mathbf{i}}$ | $s = \sum_a i_a\,\text{stride}_a$ | $\prod_a N_a$ |
| `LINK` | Edge midpoint $x_{\mathbf{i}} + \frac{1}{2}\Delta x_a \hat{e}_a$ | $k = s \cdot d + a$ | $\sum_a \left(\text{periodic}_a ? N_{\text{tot}} : \frac{N_{\text{tot}}}{N_a}(N_a - 1)\right)$ |
| `CELL` | $d$-cube center $x_{\mathbf{i}} + \frac{1}{2}\sum_a \Delta x_a \hat{e}_a$ | $c = s$ (lower-corner site) | $\prod_a (\text{periodic}_a ? N_a : N_a - 1)$ |
| `HOMOGENEOUS` | Domain-wide scalar (e.g. $a(t)$) | $0$ (single slot) | $1$ (replicated across all ranks) |

### Slots vs. Physical Elements

To preserve $O(1)$ stride arithmetic on bounded axes, `linkSlots()` and `cellSlots()` allocate padded ranges of size $d \cdot N_{\text{tot}}$ and $N_{\text{tot}}$ respectively. Links or cells whose base site sits on the upper boundary of a bounded axis are marked invalid (`isValid(idx) == false`). All framework traversals (`forEachElement`, `forEachOwnedElement`, `sumOverOwnedElements`) mask padded slots automatically so unphysical slots never enter dynamics or reductions.

## 3. Cartesian Decomposition & Ghost Faces

Given a process grid $P = (P_0, \dots, P_{d-1})$ with $1 \le P_a \le N_a$ and ghost widths $w_a \le \lfloor N_a / P_a \rfloor$, `Decomposition<L>` partitions global sites deterministically without MPI calls. Setting $q_a = \lfloor N_a / P_a \rfloor$ and $r_a = N_a \bmod P_a$, block $p \in \{0, \dots, P_a - 1\}$ owns the half-open interval:

$$
I_a(p) = \big[\, p q_a + \min(p, r_a), \; (p+1) q_a + \min(p+1, r_a) \,\big).
$$

Links and cells inherit the owner of their base / lower-corner site, guaranteeing that every physical element has exactly one owner. Each rank's `LocalLattice<L>` pads its owned block by $w_a$ ghost layers on both sides ($N^{\text{local}}_a = N^{\text{owned}}_a + 2 w_a$) and classifies every face $(a, \text{side})$ into one of three `FaceKind`s:
- `PERIODIC_SELF`: periodic axis with $P_a = 1$ (filled by local wrap, zero communication).
- `RANK_INTERFACE`: split axis (filled by halo exchange with `neighbourRank`).
- `PHYSICAL_BOUNDARY`: end block of a bounded axis (filled by `BoundaryPolicy`: `ZERO_GRADIENT`, `REFLECT_EVEN`, `REFLECT_ODD`, or `DIRICHLET`).

Serial execution uses the exact same `LocalLattice` path with $P = (1, \dots, 1)$, ensuring bit-identical kernel code between serial and distributed runs.
