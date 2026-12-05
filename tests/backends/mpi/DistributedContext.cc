#include <Kosmic/Backends/Mpi/DistributedContext.h>
#include <Kosmic/Backends/Mpi/MpiDistribution.h>
#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/BoundaryCondition.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Evolution/SplittingEvolver.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Law/BackgroundLaw.h>
#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Law/SeparableHamiltonianLaw.h>
#include <Kosmic/Operators/FiniteDifference.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>

#include <mpi.h>

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>

using namespace kosmic::backends::mpi;
using namespace kosmic::core::configuration;
using namespace kosmic::core::context;
using namespace kosmic::core::evolution;
using namespace kosmic::core::execution;
using namespace kosmic::core::lattice;
using namespace kosmic::core::law;
using namespace kosmic::core::operators;
using namespace kosmic::core::spacetime;
using namespace kosmic::core::theory;

namespace {

using LocalHomogeneous = Index<IndexSpace::LOCAL, LatticePlacement::HOMOGENEOUS>;

using ST2D = Spacetime<2, MetricSignature::MOSTLY_PLUS>;
using Geom2D = EuclideanGeometry<ST2D>;
using Lat2D = UniformLattice<Geom2D>;
using Local2D = LocalLattice<Lat2D>;

using ST3D = Spacetime<3, MetricSignature::MOSTLY_PLUS>;
using Geom3D = EuclideanGeometry<ST3D>;
using Lat3D = UniformLattice<Geom3D>;
using Local3D = LocalLattice<Lat3D>;

using Phi = Field<"phi", LatticePlacement::SITE, double>;
using Pi = Field<"pi", LatticePlacement::SITE, double>;
using LinkA = Field<"A", LatticePlacement::LINK, double>;
using HomH = Field<"H", LatticePlacement::HOMOGENEOUS, double>;

struct ScalarParams {
  double mass2 = 0.5;
};

using MpiSector = Sector<"mpi_test", FieldSet<Phi, Pi, LinkA, HomH>,
                         ConjugateSet<Conjugate<Phi, Pi>>, ScalarParams>;

double siteValue3D(std::size_t ix, std::size_t iy, std::size_t iz) {
  return 100.0 * static_cast<double>(ix + 1) + 10.0 * static_cast<double>(iy + 1) +
         static_cast<double>(iz + 1);
}

double linkValue3D(std::size_t ix, std::size_t iy, std::size_t iz, std::size_t axis) {
  return 1000.0 * static_cast<double>(axis + 1) + siteValue3D(ix, iy, iz);
}

template <typename Exc, typename Fn>
void expectThrow(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Exc&) {
    threw = true;
  }
  assert(threw);
}

// Free scalar drift/kick laws parameterized by Config so the same physics runs on
// both SerialBackend (1 rank) and MpiSerialBackend (N ranks), plus a homogeneous
// field updated identically on every rank.
template <typename ConfigT>
struct FreeScalarDrift {
  using reads = ReadSet<Reads<MpiSector, Pi, Point>>;
  using writes = WriteSet<AccumulatesCoordinate<MpiSector, Phi>>;

  template <typename Context>
  void drift(Context& ctx, ConfigT& cfg, double scale) const {
    const auto phi = cfg.template field<MpiSector, Phi>();
    const auto pi = cfg.template field<MpiSector, Pi>();
    const auto hom = cfg.template field<MpiSector, HomH>();
    forEachOwnedElement<LatticePlacement::SITE>(ctx.backend(), cfg.lattice(),
                                                [phi, pi, scale](LocalSite s) { phi(s) += scale * pi(s); });
    forEachOwnedElement<LatticePlacement::HOMOGENEOUS>(
        ctx.backend(), cfg.lattice(), [hom, scale](LocalHomogeneous h) { hom(h) += scale * 0.25; });
  }
};

template <typename ConfigT>
struct FreeScalarKick {
  using reads = ReadSet<Reads<MpiSector, Phi, Laplacian2::footprint>>;
  using writes = WriteSet<AccumulatesMomentum<MpiSector, Pi>>;

  template <typename Context>
  void kick(Context& ctx, ConfigT& cfg, double scale) const {
    const auto phi = cfg.template field<MpiSector, Phi>();
    const auto pi = cfg.template field<MpiSector, Pi>();
    const auto& l = cfg.lattice();
    const auto sg = stencilGeometry(l);
    const double m2 = cfg.template sector<MpiSector>().parameters.mass2;
    forEachOwnedElement<LatticePlacement::SITE>(ctx.backend(), l, [l, sg, phi, pi, m2, scale](LocalSite s) {
      const double lap = Laplacian2::apply(l, sg, phi, s);
      pi(s) += scale * (lap - m2 * phi(s));
    });
  }
};

std::array<std::size_t, 3> gridForSize(int size) {
  if (size == 1) return {1, 1, 1};
  if (size == 2) return {2, 1, 1};
  if (size == 4) return {2, 2, 1};
  if (size == 8) return {2, 2, 2};
  return {static_cast<std::size_t>(size), 1, 1};
}

} // namespace

int main(int argc, char** argv) {
  MpiEnvironment env(argc, argv);
  MpiDistribution dist(MPI_COMM_WORLD);
  MpiSerialBackend mpiBackend(SerialExecution{}, dist);

  const int rank = dist.rank();
  const int size = dist.size();

  // 1. Sweep corner rule (single-process slab with REFLECT_ODD on two bounded axes):
  //    corner ghost = +(mirrored value) (odd x odd); with Dirichlet on the later axis,
  //    the corner holds that constant.
  if (size == 1) {
    CoordinateDomain<2> dom;
    dom.lower = {0.0, 0.0};
    dom.upper = {4.0, 4.0};
    dom.periodic = {false, false};
    const Geom2D geom(dom);
    const Lat2D global(geom, {4, 4});
    const Decomposition<Lat2D> decomp(global, {1, 1}, {1, 1});
    const auto local = decomp.local(0);

    using Cfg2 = FieldConfiguration<Local2D, MpiSerialBackend, MpiSector>;
    using ReadPhi = ReadSet<Reads<MpiSector, Phi, Box<1>>>;

    // Odd x Odd -> Even (+mirrored)
    {
      BoundaryPolicies<2> pol = uniformBoundary<2>(BoundaryPolicy{BoundaryKind::REFLECT_ODD, 0.0});
      MpiSerialContext<2> ctx(mpiBackend, decomp, pol);
      Cfg2 cfg(ctx.backend(), local);
      const auto phi = cfg.field<MpiSector, Phi>();
      forEachOwnedElement<LatticePlacement::SITE>(ctx.backend(), local, [&](LocalSite s) {
        const auto gm = global.multi(local.toGlobal(s).index);
        phi(s) = 10.0 * static_cast<double>(gm[0] + 1) + static_cast<double>(gm[1] + 1);
      });
      ctx.synchronize<ReadPhi>(cfg);

      // Corner (0, 0): reflected across axis 0 (edge 1 -> 2, negated) then axis 1 (edge 1 -> 2, negated)
      // => +(2, 2).
      const double corner = phi(local.linear(LocalMultiIndex<2>{{0, 0}}));
      const double mirrored = phi(local.linear(LocalMultiIndex<2>{{2, 2}}));
      assert(corner == mirrored);
    }

    // REFLECT_ODD on axis 0, DIRICHLET on later axis 1 -> corner holds Dirichlet constant.
    {
      BoundaryPolicies<2> pol{};
      pol[0] = {BoundaryPolicy{BoundaryKind::REFLECT_ODD, 0.0},
                BoundaryPolicy{BoundaryKind::REFLECT_ODD, 0.0}};
      pol[1] = {BoundaryPolicy{BoundaryKind::DIRICHLET, 9.5},
                BoundaryPolicy{BoundaryKind::DIRICHLET, 9.5}};
      MpiSerialContext<2> ctx(mpiBackend, decomp, pol);
      Cfg2 cfg(ctx.backend(), local);
      const auto phi = cfg.field<MpiSector, Phi>();
      forEachOwnedElement<LatticePlacement::SITE>(ctx.backend(), local, [&](LocalSite s) {
        const auto gm = global.multi(local.toGlobal(s).index);
        phi(s) = 10.0 * static_cast<double>(gm[0] + 1) + static_cast<double>(gm[1] + 1);
      });
      ctx.synchronize<ReadPhi>(cfg);

      assert((phi(local.linear(LocalMultiIndex<2>{{0, 0}})) == 9.5));
      assert((phi(local.linear(LocalMultiIndex<2>{{5, 5}})) == 9.5));
    }
  }

  // 2, 3, 5. Single vs distributed equality (periodic box, SITE + LINK, edges & corners).
  //          For size == 2, P_0 = 2 periodic also tests both faces exchanging with the same
  //          neighbour and distinct tags keeping lower and upper slabs separate.
  {
    const Geom3D geom(periodicBox<3>(6.0));
    const Lat3D global(geom, {6, 6, 6});
    const auto grid = gridForSize(size);
    const Decomposition<Lat3D> decomp(global, grid, {1, 1, 1});
    const auto local = decomp.local(static_cast<std::size_t>(rank));

    // Serial 1^3 reference
    const Decomposition<Lat3D> decomp1(global, {1, 1, 1}, {1, 1, 1});
    const auto local1 = decomp1.local(0);
    SerialContext<3> serialCtx(SerialBackend{});
    FieldConfiguration<Local3D, SerialBackend, MpiSector> refCfg(serialCtx.backend(), local1);
    forEachOwnedElement<LatticePlacement::SITE>(serialCtx.backend(), local1, [&](LocalSite s) {
      const auto gm = global.multi(local1.toGlobal(s).index);
      refCfg.field<MpiSector, Phi>()(s) = siteValue3D(gm[0], gm[1], gm[2]);
    });
    forEachOwnedElement<LatticePlacement::LINK>(serialCtx.backend(), local1, [&](LocalLink k) {
      const auto gk = local1.toGlobal(k).index;
      const auto gm = global.multi(global.linkSite(gk));
      refCfg.field<MpiSector, LinkA>()(k) = linkValue3D(gm[0], gm[1], gm[2], global.linkAxis(gk));
    });
    using ReadBoxSiteLink = ReadSet<Reads<MpiSector, Phi, Box<1>>,
                                    Reads<MpiSector, LinkA, Box<1>>>;
    serialCtx.synchronize<ReadBoxSiteLink>(refCfg);

    // Distributed run
    MpiSerialContext<3> mpiCtx(mpiBackend, decomp);
    FieldConfiguration<Local3D, MpiSerialBackend, MpiSector> distCfg(mpiCtx.backend(), local);
    forEachOwnedElement<LatticePlacement::SITE>(mpiCtx.backend(), local, [&](LocalSite s) {
      const auto gm = global.multi(local.toGlobal(s).index);
      distCfg.field<MpiSector, Phi>()(s) = siteValue3D(gm[0], gm[1], gm[2]);
    });
    forEachOwnedElement<LatticePlacement::LINK>(mpiCtx.backend(), local, [&](LocalLink k) {
      const auto gk = local.toGlobal(k).index;
      const auto gm = global.multi(global.linkSite(gk));
      distCfg.field<MpiSector, LinkA>()(k) = linkValue3D(gm[0], gm[1], gm[2], global.linkAxis(gk));
    });
    mpiCtx.synchronize<ReadBoxSiteLink>(distCfg);

    // Every local site (including faces, edges, corners) matches global field at wrapped position.
    for (std::size_t raw = 0; raw < local.siteSlots().size(); ++raw) {
      const LocalSite ls{raw};
      const auto gs = local.toGlobal(ls);
      assert(gs.present);
      const auto gm = global.multi(gs.index);
      const double expected = siteValue3D(gm[0], gm[1], gm[2]);
      assert((distCfg.field<MpiSector, Phi>()(ls) == expected));
      const LocalSite refSite = local1.toLocal(gs.index).index;
      assert((distCfg.field<MpiSector, Phi>()(ls) == refCfg.field<MpiSector, Phi>()(refSite)));
    }

    // 5. LINK fields across rank interfaces: ghost links equal neighbour's owned links.
    for (std::size_t raw = 0; raw < local.linkSlots().size(); ++raw) {
      const LocalLink lk{raw};
      const auto gk = local.toGlobal(lk);
      assert(gk.present);
      const auto gm = global.multi(global.linkSite(gk.index));
      const double expected = linkValue3D(gm[0], gm[1], gm[2], global.linkAxis(gk.index));
      assert((distCfg.field<MpiSector, LinkA>()(lk) == expected));
    }
  }

  // 4. Mixed faces: periodic x split over ranks, bounded z with REFLECT_ODD:
  //    interface ghosts from neighbours, physical ghosts from policy, corners consistent.
  if (size >= 2) {
    CoordinateDomain<2> dom;
    dom.lower = {0.0, 0.0};
    const std::size_t nx = static_cast<std::size_t>(size) * 2;
    dom.upper = {static_cast<double>(nx), 6.0};
    dom.periodic = {true, false};
    const Geom2D geom(dom);
    const Lat2D global(geom, {nx, 6});
    const Decomposition<Lat2D> decomp(global, {static_cast<std::size_t>(size), 1}, {1, 1});
    const auto local = decomp.local(static_cast<std::size_t>(rank));

    BoundaryPolicies<2> pol{};
    pol[1][0] = BoundaryPolicy{BoundaryKind::REFLECT_ODD, 0.0};
    pol[1][1] = BoundaryPolicy{BoundaryKind::REFLECT_ODD, 0.0};

    MpiSerialContext<2> mpiCtx(mpiBackend, decomp, pol);
    FieldConfiguration<Local2D, MpiSerialBackend, MpiSector> cfg(mpiCtx.backend(), local);
    const auto phi = cfg.field<MpiSector, Phi>();

    forEachOwnedElement<LatticePlacement::SITE>(mpiCtx.backend(), local, [&](LocalSite s) {
      const auto gm = global.multi(local.toGlobal(s).index);
      phi(s) = 10.0 * static_cast<double>(gm[0] + 1) + static_cast<double>(gm[1] + 1);
    });

    using ReadBox = ReadSet<Reads<MpiSector, Phi, Box<1>>>;
    mpiCtx.synchronize<ReadBox>(cfg);

    // Check lower-x interface ghost at owned z=1 (ly=2): comes from neighbour rank.
    const LocalSite ifaceGhost = local.linear(LocalMultiIndex<2>{{0, 2}});
    const auto gsIface = local.toGlobal(ifaceGhost);
    assert(gsIface.present);
    const auto gmIface = global.multi(gsIface.index);
    assert(phi(ifaceGhost) == 10.0 * static_cast<double>(gmIface[0] + 1) + static_cast<double>(gmIface[1] + 1));

    // Check corner (lx=0, ly=0): x from neighbour rank, z reflected odd across ly=1 -> -(lx=0, ly=2).
    const double corner = phi(local.linear(LocalMultiIndex<2>{{0, 0}}));
    assert(corner == -phi(ifaceGhost));
  }

  // 6. Wrong rank: synchronizing a configuration whose LocalLattice belongs to another rank throws.
  if (size >= 2) {
    const Geom3D geom(periodicBox<3>(4.0));
    const Lat3D global(geom, {4, 4, 4});
    const auto grid = gridForSize(size);
    const Decomposition<Lat3D> decomp(global, grid, {1, 1, 1});
    MpiSerialContext<3> mpiCtx(mpiBackend, decomp);

    const std::size_t otherRank = static_cast<std::size_t>((rank + 1) % size);
    const auto wrongLocal = decomp.local(otherRank);
    FieldConfiguration<Local3D, MpiSerialBackend, MpiSector> wrongCfg(mpiCtx.backend(), wrongLocal);
    using ReadPhi = ReadSet<Reads<MpiSector, Phi, Star<1>>>;
    expectThrow<std::logic_error>([&] { mpiCtx.synchronize<ReadPhi>(wrongCfg); });
  }

  // 7. Communicator/decomposition mismatch: constructing with rankCount != size throws.
  {
    const Geom3D geom(periodicBox<3>(4.0));
    const Lat3D global(geom, {4, 4, 4});
    const std::size_t wrongP = (size == 1) ? 2u : 1u;
    const Decomposition<Lat3D> wrongDecomp(global, {wrongP, 1, 1}, {1, 1, 1});
    expectThrow<std::invalid_argument>([&] {
      (void)MpiSerialContext<3>(mpiBackend, wrongDecomp);
    });
  }

  // 8. End to end: leapfrog free scalar on N ranks matches the single-process run
  //    to round-off in owned values; homogeneous replicas identical across ranks.
  {
    const Geom3D geom(periodicBox<3>(6.0));
    const Lat3D global(geom, {6, 6, 6});
    const auto grid = gridForSize(size);
    const Decomposition<Lat3D> decomp(global, grid, {1, 1, 1});
    const auto local = decomp.local(static_cast<std::size_t>(rank));

    // Single-process reference
    const Decomposition<Lat3D> decomp1(global, {1, 1, 1}, {1, 1, 1});
    const auto local1 = decomp1.local(0);
    SerialContext<3> serialCtx(SerialBackend{});
    using SerialCfg = FieldConfiguration<Local3D, SerialBackend, MpiSector>;
    SerialCfg refCfg(serialCtx.backend(), local1, Clock{.t = 0.0, .dt = 0.05});
    refCfg.sector<MpiSector>().parameters.mass2 = 0.75;
    refCfg.field<MpiSector, HomH>()(LocalHomogeneous{0}) = 1.0;

    // Distributed run
    MpiSerialContext<3> mpiCtx(mpiBackend, decomp);
    using DistCfg = FieldConfiguration<Local3D, MpiSerialBackend, MpiSector>;
    DistCfg distCfg(mpiCtx.backend(), local, Clock{.t = 0.0, .dt = 0.05});
    distCfg.sector<MpiSector>().parameters.mass2 = 0.75;
    distCfg.field<MpiSector, HomH>()(LocalHomogeneous{0}) = 1.0;

    for (std::size_t raw = 0; raw < global.siteSlots().size(); ++raw) {
      const GlobalSite gs{raw};
      const auto pos = global.position(gs);
      const double phi0 = std::sin(pos[0]) * std::cos(pos[1]) + 0.3 * std::sin(pos[2]);
      const double pi0 = 0.2 * std::cos(pos[0] + pos[2]);

      const LocalSite ls1 = local1.toLocal(gs).index;
      refCfg.field<MpiSector, Phi>()(ls1) = phi0;
      refCfg.field<MpiSector, Pi>()(ls1) = pi0;

      const auto loc = local.toLocal(gs);
      if (loc.presence == LocalPresence::OWNED) {
        distCfg.field<MpiSector, Phi>()(loc.index) = phi0;
        distCfg.field<MpiSector, Pi>()(loc.index) = pi0;
      }
    }

    using SerialLaw = LawSum<FreeScalarDrift<SerialCfg>, FreeScalarKick<SerialCfg>>;
    using DistLaw = LawSum<FreeScalarDrift<DistCfg>, FreeScalarKick<DistCfg>>;

    LeapfrogEvolver<SerialCfg, SerialLaw, MinkowskiBackground> refEv(
        SerialLaw{{FreeScalarDrift<SerialCfg>{}, FreeScalarKick<SerialCfg>{}}}, MinkowskiBackground{});
    LeapfrogEvolver<DistCfg, DistLaw, MinkowskiBackground> distEv(
        DistLaw{{FreeScalarDrift<DistCfg>{}, FreeScalarKick<DistCfg>{}}}, MinkowskiBackground{});

    for (int step = 0; step < 20; ++step) {
      refEv.apply(serialCtx, refCfg);
      distEv.apply(mpiCtx, distCfg);
    }

    forEachOwnedElement<LatticePlacement::SITE>(mpiCtx.backend(), local, [&](LocalSite ls) {
      const GlobalSite gs = local.toGlobal(ls).index;
      const LocalSite ls1 = local1.toLocal(gs).index;
      assert(std::fabs(distCfg.field<MpiSector, Phi>()(ls) - refCfg.field<MpiSector, Phi>()(ls1)) < 1e-13);
      assert(std::fabs(distCfg.field<MpiSector, Pi>()(ls) - refCfg.field<MpiSector, Pi>()(ls1)) < 1e-13);
    });

    // Homogeneous replicas identical across all ranks.
    const double myHom = mpiCtx.hostRead(distCfg.field<MpiSector, HomH>());
    const double refHom = serialCtx.hostRead(refCfg.field<MpiSector, HomH>());
    assert(myHom == refHom);
    const double maxHom = dist.allReduceMax(myHom);
    const double minHom = -dist.allReduceMax(-myHom);
    assert(maxHom == minHom);
  }

  return 0;
}
