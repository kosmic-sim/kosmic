#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Lattice/UniformDiscretizer.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>

#include <cassert>
#include <cmath>
#include <stdexcept>

using namespace kosmic::core::lattice;
using namespace kosmic::core::spacetime;
using kosmic::core::strategy::NullContext;
using kosmic::core::theory::MetricSignature;
using kosmic::core::theory::Spacetime;

using ST2D = Spacetime<2, MetricSignature::MOSTLY_PLUS>;
using Geom2D = EuclideanGeometry<ST2D>;
using Lat2D = UniformLattice<Geom2D>;

static_assert(StructuredLattice<Lat2D>);
static_assert(StorageLattice<Lat2D>);
static_assert(StorageLattice<LocalLattice<Lat2D>>);
static_assert(OwnershipLattice<LocalLattice<Lat2D>>);
static_assert(DiscretizerStrategy<UniformDiscretizer<Geom2D>>);

static bool near(double a, double b, double tol = 1e-12) {
  return std::fabs(a - b) <= tol;
}

template <typename Exc, typename Fn>
static void expectThrow(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Exc&) {
    threw = true;
  }
  assert(threw);
}

int main() {
  // Slab domain: axis 0 periodic [0, 8), axis 1 bounded [0, 6]
  CoordinateDomain<2> dom;
  dom.lower = {0.0, 0.0};
  dom.upper = {8.0, 6.0};
  dom.periodic = {true, false};
  Geom2D geom(dom);

  // Build via UniformDiscretizer (verifying Discretizer abstraction)
  UniformDiscretizer<Geom2D> disc;
  NullContext ctx;
  const Lat2D global = disc.apply(ctx, Discretization<Geom2D, UniformParameters<2>>{
                                           geom, UniformParameters<2>{{8, 7}}});

  assert(global.validSiteCount() == 56);
  // axis 0 periodic: 56 links; axis 1 bounded: 8 * 6 = 48 links -> 104
  assert(global.validLinkCount() == 104);
  // cells: 8 * 6 = 48
  assert(global.validCellCount() == 48);

  Decomposition<Lat2D> decomp(global, {2, 2}, {1, 1});
  assert(decomp.rankCount() == 4);

  // 11. Round trips for valid links and cells, including ghost-based ones.
  for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
    const auto local = decomp.local(r);

    for (std::size_t raw = 0; raw < global.linkSlots().size(); ++raw) {
      const GlobalLink gk{raw};
      const auto loc = local.toLocal(gk);
      if (loc.presence == LocalPresence::OWNED || loc.presence == LocalPresence::GHOST) {
        const auto back = local.toGlobal(loc.index);
        assert(back.present);
        assert(back.index == gk);
      }
    }

    for (std::size_t raw = 0; raw < global.cellSlots().size(); ++raw) {
      const GlobalCell gc{raw};
      const auto loc = local.toLocal(gc);
      if (loc.presence == LocalPresence::OWNED || loc.presence == LocalPresence::GHOST) {
        const auto back = local.toGlobal(loc.index);
        assert(back.present);
        assert(back.index == gc);
      }
    }
  }

  // 12. toLocal(padded global link/cell) -> INVALID_ELEMENT; out-of-range -> INVALID_INDEX.
  {
    const auto local = decomp.local(0);
    // Upper bounded site (i0=0, i1=6): link along axis 1 and cell are padded.
    const GlobalSite upperSite = global.linear(GlobalMultiIndex<2>{{0, 6}});
    const GlobalLink paddedLink = global.link(upperSite, 1);
    const GlobalCell paddedCell = global.cell(upperSite);
    assert(!global.isValid(paddedLink));
    assert(!global.isValid(paddedCell));

    assert(local.toLocal(paddedLink).presence == LocalPresence::INVALID_ELEMENT);
    assert(local.toLocal(paddedCell).presence == LocalPresence::INVALID_ELEMENT);

    assert(local.toLocal(GlobalSite{global.siteSlots().end.value}).presence == LocalPresence::INVALID_INDEX);
    assert(local.toLocal(GlobalLink{global.linkSlots().end.value}).presence == LocalPresence::INVALID_INDEX);
    assert(local.toLocal(GlobalCell{global.cellSlots().end.value}).presence == LocalPresence::INVALID_INDEX);

    // Decomposition::ownerOf throws invalid_argument for padding, out_of_range for non-slots.
    expectThrow<std::invalid_argument>(
        [&] { (void)decomp.ownerOf(paddedLink); });
    expectThrow<std::invalid_argument>(
        [&] { (void)decomp.ownerOf(paddedCell); });
    expectThrow<std::out_of_range>(
        [&] { (void)decomp.ownerOf(GlobalSite{global.siteSlots().end.value}); });
  }

  // 13. isValid(LocalSite/Link/Cell) == global isValid of mapped element; false if not present.
  for (std::size_t r = 0; r < decomp.rankCount(); ++r) {
    const auto local = decomp.local(r);
    for (std::size_t raw = 0; raw < local.siteSlots().size(); ++raw) {
      const LocalSite ls{raw};
      const auto gs = local.toGlobal(ls);
      assert(local.isValid(ls) == (gs.present && global.isValid(gs.index)));
    }
    for (std::size_t raw = 0; raw < local.linkSlots().size(); ++raw) {
      const LocalLink lk{raw};
      const auto gk = local.toGlobal(lk);
      assert(local.isValid(lk) == (gk.present && global.isValid(gk.index)));
    }
    for (std::size_t raw = 0; raw < local.cellSlots().size(); ++raw) {
      const LocalCell lc{raw};
      const auto gc = local.toGlobal(lc);
      assert(local.isValid(lc) == (gc.present && global.isValid(gc.index)));
    }
  }

  // 14. position(LocalLink) midpoint and position(LocalCell) centre agree with global
  //     for owned elements; periodic ghosts are unwrapped outside [lower, upper).
  {
    const auto local0 = decomp.local(0); // owns x in [0,4), y in [0,4)
    for (std::size_t raw = 0; raw < local0.linkSlots().size(); ++raw) {
      const LocalLink lk{raw};
      if (local0.isOwned(lk) && local0.isValid(lk)) {
        const auto gk = local0.toGlobal(lk).index;
        const auto lp = local0.position(lk);
        const auto gp = global.position(gk);
        assert(near(lp[0], gp[0]) && near(lp[1], gp[1]));
      }
    }
    for (std::size_t raw = 0; raw < local0.cellSlots().size(); ++raw) {
      const LocalCell lc{raw};
      if (local0.isOwned(lc) && local0.isValid(lc)) {
        const auto gc = local0.toGlobal(lc).index;
        const auto lp = local0.position(lc);
        const auto gp = global.position(gc);
        assert(near(lp[0], gp[0]) && near(lp[1], gp[1]));
      }
    }

    // Lower periodic ghost on rank 0: local multi-index (0, 1) corresponds to global x = -1 (unwrapped)
    const LocalSite ghostSite = local0.linear(LocalMultiIndex<2>{{0, 1}});
    assert(local0.isGhost(ghostSite));
    const auto gsPos = local0.position(ghostSite);
    assert(gsPos[0] < dom.lower[0]); // unwrapped to -1.0
    assert(near(gsPos[0], -1.0));

    const auto glPos = local0.position(local0.link(ghostSite, 0));
    assert(glPos[0] < dom.lower[0]); // midpoint of [-1, 0] = -0.5
    assert(near(glPos[0], -0.5));

    const auto gcPos = local0.position(local0.cell(ghostSite));
    assert(gcPos[0] < dom.lower[0]); // centre x = -0.5, y = 0.5
    assert(near(gcPos[0], -0.5) && near(gcPos[1], 0.5));
  }

  // 15. Argument validation: rankOf/blockBegin/blockEnd/blockOf/faceKind throw std::out_of_range.
  expectThrow<std::out_of_range>(
      [&] { (void)decomp.rankOf({2, 0}); });
  expectThrow<std::out_of_range>(
      [&] { (void)decomp.blockBegin(2, 0); });
  expectThrow<std::out_of_range>(
      [&] { (void)decomp.blockBegin(0, 3); });
  expectThrow<std::out_of_range>(
      [&] { (void)decomp.blockEnd(0, 2); });
  expectThrow<std::out_of_range>(
      [&] { (void)decomp.blockOf(0, 8); });
  expectThrow<std::out_of_range>(
      [&] { (void)decomp.faceKind(0, 2, Side::LOWER); });
  expectThrow<std::out_of_range>(
      [&] { (void)decomp.neighbourRank(0, 2, Side::UPPER); });

  return 0;
}
