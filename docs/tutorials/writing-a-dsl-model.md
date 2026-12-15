# Authoring Models in `kosmic-python`

`kosmic-python` (`kosmic_dsl`) lets you write type-checked physical models in Python that lower directly into header-only C++20 plugins (`Theory.h`, `Laws.h`, `Strategies.h`, `Simulation.h`, `kosmic_plugin.json`).

## Example 1: 3D Quartic Klein–Gordon Field (Symplectic Leapfrog)

Consider a real scalar field $\phi(t, \mathbf{x})$ in $(3+1)$-dimensional Minkowski spacetime with potential $V(\phi) = \frac{1}{2} m^2 \phi^2 + \frac{\lambda}{4}\phi^4$ and canonical momentum $\pi = \dot{\phi}$:

$$
\dot{\phi} = \pi, \qquad \dot{\pi} = \nabla^2 \phi - m^2 \phi - \lambda \phi^3.
$$

```python
import kosmic_dsl as kd


def build_simulation() -> kd.Simulation:
    return (
        kd.Simulation("quartic_klein_gordon_3d")
        .spacetime(dim=3, signature="mostly_plus")
        .periodic_box(length=16.0, extents=(16, 16, 16))
        .add_sector(
            kd.Sector("scalar")
            .add_field("phi", placement="SITE")
            .add_field("pi", placement="SITE")
            .add_conjugate("phi", "pi")
            .add_param("mass", 0.5)
            .add_param("lam", 0.25)
        )
        .add_background(kd.MinkowskiBackground())
        .add_initializer(kd.InitialClock(t=0.0, a=1.0, a_dot=0.0))
        .add_initializer(
            kd.FieldInitializer("gaussian_seed")
            .set("scalar", "phi", lambda ctx: 1.0 + 1e-4 * ctx.rng.normal(seed=42, stream="phi"))
            .set("scalar", "pi", 0.0)
        )
        .add_stage(
            kd.Stage("evolve")
            .evolver(
                kd.LeapfrogEvolver(
                    kd.HamiltonianLaw()
                    .add_drift("scalar", "phi", lambda ctx: ctx.field("scalar", "pi").at(ctx.site))
                    .add_kick(
                        "scalar",
                        "pi",
                        lambda ctx: (
                            ctx.field("scalar", "phi").laplacian(ctx.site)
                            - (ctx.param("scalar", "mass") ** 2) * ctx.field("scalar", "phi").at(ctx.site)
                            - ctx.param("scalar", "lam") * (ctx.field("scalar", "phi").at(ctx.site) ** 3)
                        ),
                    )
                )
            )
            .timestep(kd.FixedTimestep(0.01))
            .limit(kd.StepLimit(100))
        )
    )
```

During lowering, `kosmic_dsl` automatically infers:
- `ReadSet<Reads<ScalarSector, ScalarPhiField, Star<1>>>` from `.laplacian(ctx.site)` (or `Star<2>` for `.laplacian4(ctx.site)`),
- `kDerivedGhostWidth = 1`,
- compile-time `static_assert` checks on every generated sector and law.

## Example 2: 1D Self-Consistent Radiation FLRW (`HOMOGENEOUS` Fields)

For radiation domination with $H_0 = 1$ and $a(0) = 1$, $\ddot{a} = -H_0^2 / a^3$ has the exact solution $a(t) = \sqrt{1 + 2 H_0 t}$:

```python
import kosmic_dsl as kd


def build_simulation() -> kd.Simulation:
    return (
        kd.Simulation("self_consistent_radiation_1d")
        .spacetime(dim=1, signature="mostly_plus")
        .periodic_box(length=4.0, extents=(8,))
        .add_sector(
            kd.Sector("bg")
            .add_homogeneous("a")
            .add_homogeneous("aDot")
            .add_param("H0", 1.0)
        )
        .add_background(kd.SelfConsistentBackground("bg", "a", "aDot"))
        .add_initializer(kd.InitialClock(t=0.0, a=1.0, a_dot=1.0))
        .add_initializer(kd.FieldInitializer("bg_init").set("bg", "a", 1.0).set("bg", "aDot", 1.0))
        .add_stage(
            kd.Stage("radiation_expansion")
            .evolver(
                kd.RK4Evolver(
                    kd.RateLaw()
                    .add_rate("bg", "a", lambda ctx: ctx.field("bg", "aDot").value())
                    .add_rate(
                        "bg",
                        "aDot",
                        lambda ctx: -(ctx.param("bg", "H0") ** 2) / (ctx.field("bg", "a").value() ** 3),
                    )
                )
            )
            .timestep(kd.FixedTimestep(0.01))
            .limit(kd.StepLimit(100))
        )
    )
```
