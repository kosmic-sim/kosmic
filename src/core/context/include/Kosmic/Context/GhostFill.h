#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/BoundaryCondition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Utils/Portability.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

/// Ghost filling on a LocalLattice for faces that need no communication:
/// PERIODIC_SELF (local periodic wrap) and PHYSICAL_BOUNDARY (boundary
/// policies). RANK_INTERFACE faces are not handled here.
///
/// Every ghost slot computes its source independently, composing per-axis
/// rules; corner and edge ghosts are therefore correct for both Star and Box
/// footprints. All sources are owned slots (w <= N is guaranteed by the
/// decomposition), so filling has no read/write races.
namespace kosmic::core::context {

/// Where a ghost value comes from.
struct GhostSource {
  lattice::LocalSite source{};
  double factor = 1.0;    // product of per-axis signs (REFLECT_ODD)
  bool constant = false;  // a DIRICHLET axis is involved
  double value = 0.0;     // constant value if `constant`
};

/// Per-slot source mapping for site ghosts; trivially copyable for kernels.
template <lattice::StructuredLattice G>
struct SiteGhostMap {
  static constexpr unsigned D = G::dimension;

  lattice::LocalLattice<G> local;
  std::array<std::array<lattice::FaceKind, 2>, D> faces;
  BoundaryPolicies<D> policies;

  KOSMIC_FUNCTION GhostSource operator()(lattice::LocalSite s) const {
    const auto m = local.multi(s);
    auto src = m;
    GhostSource g;

    for (std::size_t a = 0; a < D; ++a) {
      const std::size_t w = local.ghostWidth()[a];
      const std::size_t n = local.ownedExtents()[a];
      if (m[a] < w) {
        resolve(a, 0, w - m[a], w, n, m[a], src[a], g);
      } else if (m[a] >= w + n) {
        resolve(a, 1, m[a] - (w + n - 1), w, n, m[a], src[a], g);
      }
    }
    g.source = local.linear(src);
    return g;
  }

private:
  /// side: 0 = LOWER, 1 = UPPER; k = ghost depth (>= 1).
  KOSMIC_FUNCTION void resolve(std::size_t a, std::size_t side, std::size_t k, std::size_t w,
                               std::size_t n, std::size_t m, std::size_t& src, GhostSource& g) const {
    if (faces[a][side] == lattice::FaceKind::PERIODIC_SELF) {
      src = side == 0 ? m + n : m - n;
      return;
    }
    // PHYSICAL_BOUNDARY (RANK_INTERFACE is rejected before launch).
    const BoundaryPolicy& p = policies[a][side];
    const std::size_t edge = side == 0 ? w : w + n - 1;
    switch (p.kind) {
      case BoundaryKind::ZERO_GRADIENT:
        src = edge;
        break;
      case BoundaryKind::REFLECT_EVEN:
        src = side == 0 ? edge + k : edge - k;
        break;
      case BoundaryKind::REFLECT_ODD:
        src = side == 0 ? edge + k : edge - k;
        g.factor = -g.factor;
        break;
      case BoundaryKind::DIRICHLET:
        src = edge;
        if (!g.constant) {
          g.constant = true;
          g.value = p.value;
        }
        break;
      case BoundaryKind::UNSPECIFIED:
        src = edge;  // unreachable: validated before launch
        break;
    }
  }
};

namespace detail {

template <typename V>
inline constexpr bool scalable = requires(double a, V v) {
  { a * v } -> std::convertible_to<V>;
  V(0.0);
};

/// Host-side checks before filling one field.
template <lattice::LatticePlacement P, typename V, lattice::StructuredLattice G>
void validateFill(const lattice::LocalLattice<G>& local, const BoundaryPolicies<G::dimension>& policies) {
  for (std::size_t a = 0; a < G::dimension; ++a) {
    for (std::size_t side = 0; side < 2; ++side) {
      const auto kind = local.faceKind(a, side == 0 ? lattice::Side::LOWER : lattice::Side::UPPER);
      if (kind == lattice::FaceKind::RANK_INTERFACE)
        throw std::logic_error("ghost fill: rank interfaces require a distributed context");
      if (kind != lattice::FaceKind::PHYSICAL_BOUNDARY) continue;

      const BoundaryPolicy& p = policies[a][side];
      if (P != lattice::LatticePlacement::SITE)
        throw std::logic_error("ghost fill: physical boundaries support SITE fields only");
      if (p.kind == BoundaryKind::UNSPECIFIED)
        throw std::invalid_argument("ghost fill: physical face without a boundary policy");
      p.validate();
      if (p.needsArithmetic() && !scalable<V>)
        throw std::logic_error("ghost fill: boundary policy needs arithmetic the value type lacks");
      if (p.isReflection() && local.ghostWidth()[a] + 1 > local.ownedExtents()[a])
        throw std::invalid_argument("ghost fill: reflection needs owned extent > ghost width");
    }
  }
}

} // namespace detail

/// Fills every ghost slot of one field's storage on a LocalLattice.
template <typename Storage, execution::BackendType B, lattice::StructuredLattice G>
void fillGhosts(const B& backend, const lattice::LocalLattice<G>& local, const Storage& storage,
                const BoundaryPolicies<G::dimension>& policies) {
  using F = typename Storage::field;
  using V = typename F::valueType;
  constexpr auto P = F::placement;

  if constexpr (P == lattice::LatticePlacement::HOMOGENEOUS) {
    return;  // no ghosts
  } else {
    detail::validateFill<P, V>(local, policies);

    SiteGhostMap<G> map{local, {}, policies};
    for (std::size_t a = 0; a < G::dimension; ++a) {
      map.faces[a][0] = local.faceKind(a, lattice::Side::LOWER);
      map.faces[a][1] = local.faceKind(a, lattice::Side::UPPER);
    }

    const auto f = storage;  // handle copy for capture
    if constexpr (P == lattice::LatticePlacement::SITE) {
      configuration::forEachSlot<P>(backend, local, [=](lattice::LocalSite s) {
        if (map.local.isOwned(s)) return;
        const GhostSource g = map(s);
        if constexpr (detail::scalable<V>) {
          if (g.constant) { f(s) = V(g.value); return; }
          if (g.factor != 1.0) { f(s) = g.factor * f(g.source); return; }
        }
        f(s) = f(g.source);
      });
    } else if constexpr (P == lattice::LatticePlacement::LINK) {
      configuration::forEachSlot<P>(backend, local, [=](lattice::LocalLink k) {
        const auto base = map.local.linkSite(k);
        if (map.local.isOwned(base)) return;
        const GhostSource g = map(base);  // periodic only: factor 1, not constant
        f(k) = f(map.local.link(g.source, map.local.linkAxis(k)));
      });
    } else {
      configuration::forEachSlot<P>(backend, local, [=](lattice::LocalCell c) {
        const auto base = map.local.cellSite(c);
        if (map.local.isOwned(base)) return;
        const GhostSource g = map(base);  // periodic only: factor 1, not constant
        f(c) = f(map.local.cell(g.source));
      });
    }
  }
}

} // namespace kosmic::core::context
