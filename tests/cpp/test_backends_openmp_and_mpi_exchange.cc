#include <Kosmic/Backends/Cuda.h>
#include <Kosmic/Backends/Kokkos.h>
#include <Kosmic/Backends/MpiContext.h>
#include <Kosmic/Backends/MpiDistribution.h>
#include <Kosmic/Backends/OpenMP.h>

#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Evolution/SplittingEvolver.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Operators/FiniteDifference.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>
#include <Kosmic/Utils/CounterRNG.h>
#include <Kosmic/Utils/Gaussian.h>

#include <cassert>
#include <cmath>
#include <iostream>
#include <map>
#include <vector>

using namespace kosmic::core;
using namespace kosmic::core::configuration;
using namespace kosmic::core::context;
using namespace kosmic::core::evolution;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::operators;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;
using namespace kosmic::backends::openmp;

// 1. Compile-time concept checks for OpenMP backend
static_assert(ExecutionPolicy<OpenMPExecution>);
static_assert(Accessible<OpenMPExecution, HostMemory>::value);
static_assert(BackendType<OpenMPBackend>);

using ST3 = Spacetime<3, MetricSignature::MOSTLY_PLUS>;
using Geom3 = EuclideanGeometry<ST3>;
using Lat3 = UniformLattice<Geom3>;
using Local3 = LocalLattice<Lat3>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Pi = Field<"pi", LatticePlacement::SITE, double>;
using ScalarSec = Sector<"scalar", FieldSet<Phi, Pi>, ConjugateSet<Conjugate<Phi, Pi>>>;

template <typename ConfigT>
struct DriftLaw {
  using reads = ReadSet<Reads<ScalarSec, Pi, Point>>;
  using writes = WriteSet<AccumulatesCoordinate<ScalarSec, Phi>>;
  template <typename Ctx>
  void drift(Ctx& ctx, ConfigT& cfg, double scale) const {
    const auto phi = cfg.template field<ScalarSec, Phi>();
    const auto pi = cfg.template field<ScalarSec, Pi>();
    forEachOwnedElement<LatticePlacement::SITE>(ctx.backend(), cfg.lattice(),
                                                KOSMIC_LAMBDA(LocalSite s) { phi(s) += scale * pi(s); });
  }
};

template <typename ConfigT>
struct KickLaw {
  using reads = ReadSet<Reads<ScalarSec, Phi, Laplacian2::footprint>>;
  using writes = WriteSet<AccumulatesMomentum<ScalarSec, Pi>>;
  template <typename Ctx>
  void kick(Ctx& ctx, ConfigT& cfg, double scale) const {
    const auto& l = cfg.lattice();
    const auto sg = stencilGeometry(l);
    const auto phi = cfg.template field<ScalarSec, Phi>();
    const auto pi = cfg.template field<ScalarSec, Pi>();
    forEachOwnedElement<LatticePlacement::SITE>(ctx.backend(), l, KOSMIC_LAMBDA(LocalSite s) {
      const double lap = Laplacian2::apply(l, sg, phi, s);
      pi(s) += scale * (lap - 0.25 * phi(s));
    });
  }
};

void testOpenMPMatchesSerialBitExact() {
  const Geom3 geom(periodicBox<3>(8.0));
  const Lat3 global(geom, {8, 8, 8});
  const Decomposition<Lat3> decomp(global, {1, 1, 1}, {1, 1, 1});
  const Local3 local = decomp.local(0);

  using SerialCfg = FieldConfiguration<Local3, SerialBackend, ScalarSec>;
  using OmpCfg = FieldConfiguration<Local3, OpenMPBackend, ScalarSec>;

  SerialContext<3> sCtx(SerialBackend{});
  OpenMPContext<3> oCtx(makeOpenMPBackend(4));

  SerialCfg sCfg(sCtx.backend(), local, Clock{.t = 0.0, .dt = 0.05});
  OmpCfg oCfg(oCtx.backend(), local, Clock{.t = 0.0, .dt = 0.05});

  const kosmic::utils::CounterRNG rng(42);
  const auto st = kosmic::utils::streamId("phi");
  forEachOwnedElement<LatticePlacement::SITE>(sCtx.backend(), local, [&](LocalSite s) {
    const auto g = local.toGlobal(s).index.value;
    const double v = kosmic::utils::standardNormal(rng, g, st, 0);
    sCfg.field<ScalarSec, Phi>()(s) = v;
    oCfg.field<ScalarSec, Phi>()(s) = v;
    sCfg.field<ScalarSec, Pi>()(s) = 0.0;
    oCfg.field<ScalarSec, Pi>()(s) = 0.0;
  });

  using SLaw = LawSum<DriftLaw<SerialCfg>, KickLaw<SerialCfg>>;
  using OLaw = LawSum<DriftLaw<OmpCfg>, KickLaw<OmpCfg>>;
  LeapfrogEvolver<SerialCfg, SLaw, MinkowskiBackground> sEv(SLaw{}, MinkowskiBackground{});
  LeapfrogEvolver<OmpCfg, OLaw, MinkowskiBackground> oEv(OLaw{}, MinkowskiBackground{});

  for (int i = 0; i < 15; ++i) {
    sEv.apply(sCtx, sCfg);
    oEv.apply(oCtx, oCfg);
  }

  forEachOwnedElement<LatticePlacement::SITE>(sCtx.backend(), local, [&](LocalSite s) {
    assert((sCfg.field<ScalarSec, Phi>()(s) == oCfg.field<ScalarSec, Phi>()(s)));
    assert((sCfg.field<ScalarSec, Pi>()(s) == oCfg.field<ScalarSec, Pi>()(s)));
  });

  // Also test OpenMP parallelSum reduction
  const double sSum = sumOverOwnedElements<LatticePlacement::SITE>(
      sCtx.backend(), local, [&](LocalSite s) { return sCfg.field<ScalarSec, Phi>()(s) * sCfg.field<ScalarSec, Phi>()(s); });
  const double oSum = sumOverOwnedElements<LatticePlacement::SITE>(
      oCtx.backend(), local, [&](LocalSite s) { return oCfg.field<ScalarSec, Phi>()(s) * oCfg.field<ScalarSec, Phi>()(s); });
  assert(std::abs(sSum - oSum) < 1e-12);

  std::cout << "[PASS] OpenMPBackend matches SerialBackend bit-for-bit (threads="
            << oCtx.backend().exec.numThreads() << ", max=" << OpenMPExecution::maxThreads() << ")\n";
}

double siteCode(std::size_t ix, std::size_t iy, std::size_t iz) {
  return 10000.0 * static_cast<double>(ix) + 100.0 * static_cast<double>(iy) + static_cast<double>(iz) + 1.0;
}

void testMultiRankHaloExchangeAxisSweep() {
  // Simulate 8 ranks (2 x 2 x 2 Cartesian decomposition) in-process using the exact
  // MpiContext.h packSlab/unpackSlab + axis-sweep logic.
  const Geom3 geom(periodicBox<3>(8.0));
  const Lat3 global(geom, {8, 8, 8});
  const Decomposition<Lat3> decomp(global, {2, 2, 2}, {1, 1, 1});
  assert(decomp.rankCount() == 8);

  const OpenMPBackend backend = makeOpenMPBackend(2);
  using Storage = FieldStorage<Phi, Local3, OpenMPBackend>;

  std::vector<Local3> locals;
  std::vector<Storage> fields;
  for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
    locals.push_back(decomp.local(r));
    fields.emplace_back(backend, locals.back());
    forEachOwnedElement<LatticePlacement::SITE>(backend, locals[r], [&](LocalSite s) {
      const auto gm = global.multi(locals[r].toGlobal(s).index);
      fields[r](s) = siteCode(gm[0], gm[1], gm[2]);
    });
  }

  // Axis-by-axis synchronized exchange across all 8 ranks (mirrors MPI_Isend/MPI_Irecv per axis)
  for (std::size_t axis = 0; axis < 3; ++axis) {
    std::vector<std::vector<double>> sentLo(8), sentHi(8);
    for (std::size_t r = 0; r < 8; ++r) {
      const auto sendRegLo = sendSlab(locals[r], axis, 0);
      const auto sendRegHi = sendSlab(locals[r], axis, 1);
      sentLo[r].resize(slabValues<Storage>(sendRegLo));
      sentHi[r].resize(slabValues<Storage>(sendRegHi));
      packSlab(locals[r], fields[r], sendRegLo, sentLo[r].data());
      packSlab(locals[r], fields[r], sendRegHi, sentHi[r].data());
    }
    for (std::size_t r = 0; r < 8; ++r) {
      const std::size_t loNbr = decomp.neighbourRank(r, axis, Side::LOWER);
      const std::size_t hiNbr = decomp.neighbourRank(r, axis, Side::UPPER);
      // Lower ghost receives upper owned slab of lower neighbour; upper ghost receives lower owned slab of upper neighbour
      unpackSlab(locals[r], fields[r], ghostSlab(locals[r], axis, 0), sentHi[loNbr].data());
      unpackSlab(locals[r], fields[r], ghostSlab(locals[r], axis, 1), sentLo[hiNbr].data());
    }
  }

  // Verify EVERY slot (owned + faces + edges + corners) on ALL 8 ranks matches the exact global wrapped value!
  for (std::size_t r = 0; r < 8; ++r) {
    for (std::size_t raw = 0; raw < locals[r].siteSlots().size(); ++raw) {
      const LocalSite ls{raw};
      const auto gs = locals[r].toGlobal(ls);
      assert(gs.present);
      const auto gm = global.multi(gs.index);
      const double expected = siteCode(gm[0], gm[1], gm[2]);
      assert(fields[r](ls) == expected);
    }
  }
  std::cout << "[PASS] 8-rank (2x2x2) 3D MPI-pattern halo exchange verified bit-exact (faces, edges, corners)\n";
}

int main() {
  testOpenMPMatchesSerialBitExact();
  testMultiRankHaloExchangeAxisSweep();
  return 0;
}
