# Authoring Native C++20 Sectors & Laws

Researchers building reusable physics modules for `kosmic-stdlib` or custom high-performance plugins write directly against `Kosmic::Core`.

## 1. Define a Kick Term Using `Laplacian2::footprint`

Always bind your read footprint directly to the operator's declared `footprint` so the stencil and declaration can never drift:

```cpp
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Operators/FiniteDifference.h>

namespace k = kosmic::core;

struct ScalarKick {
  using reads = k::law::ReadSet<
      k::law::Reads<ScalarSector, Phi, k::operators::Laplacian2::footprint>>;
  using writes = k::law::WriteSet<k::law::AccumulatesMomentum<ScalarSector, Pi>>;

  template <typename Context, typename Config>
  void kick(Context& ctx, Config& cfg, double h) const {
    const auto& l = cfg.lattice();
    const auto g = k::operators::stencilGeometry(l);
    const auto phi = cfg.template field<ScalarSector, Phi>();
    const auto pi  = cfg.template field<ScalarSector, Pi>();
    const double m2 = cfg.template sector<ScalarSector>().parameters.mass2;

    k::configuration::forEachOwnedElement<k::lattice::LatticePlacement::SITE>(
        ctx.backend(), l, KOSMIC_LAMBDA(k::lattice::LocalSite s) {
          pi(s) += h * (k::operators::Laplacian2::apply(l, g, phi, s) - m2 * phi(s));
        });
  }
};
```

## 2. Checkpointing & Bit-Exact Restart with `KodatRecorder`

Attach `kodat::adapters::kosmic_core::KodatRecorder<3>` as the stage recorder when calling `Simulator::run`, and use `restoreCheckpoint` + `Simulator::resumeFrom<K>` to resume:

```cpp
auto kf = kodat::hdf5::KodatFile::create("run.kodat");
const auto decompMeta = setupRes.decomposition.metadata(setupRes.rank);

auto recorders = std::tuple{
    kodat::adapters::kosmic_core::KodatRecorder<3>(
        kf, "experiments/exp01/simulations/run01/stages/00_evolve",
        0u, "evolve", decompMeta, /*snapshotEvery=*/10)
};
const auto res = sim.run(ctx, setupRes.configuration, recorders, logger);
```
