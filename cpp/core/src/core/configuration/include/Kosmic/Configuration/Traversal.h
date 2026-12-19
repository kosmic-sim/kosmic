#pragma once

#include <Kosmic/Configuration/FieldStorage.h>
#include <Kosmic/Lattice/StorageLattice.h>
#include <Kosmic/Utils/Portability.h>

#include <cstddef>

namespace kosmic::core::configuration {

namespace detail {

template <typename L>
concept DenseOwnedSiteLocalLattice =
    L::indexSpace == lattice::IndexSpace::LOCAL &&
    requires(const L& l, std::size_t a) {
      { l.ownedExtents() };
      { l.ghostWidth() };
      { l.stride(a) } -> std::convertible_to<std::size_t>;
      { L::allSitesValid } -> std::convertible_to<bool>;
    } && L::allSitesValid;

} // namespace detail

/// Every valid element of placement P *represented on the lattice*. On a
/// LocalLattice this includes valid ghost copies, so a global element may be
/// visited on several ranks. Use forEachOwnedElement for globally unique
/// updates. Valid elements are not assumed contiguous: every slot is visited
/// and the validity predicate masks padding.
template <lattice::LatticePlacement P, lattice::StorageLattice L, execution::BackendType B, typename F>
void forEachElement(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  backend.exec.parallelFor(lattice::slotRange<P>(l).raw(), KOSMIC_LAMBDA(std::size_t raw) {
    const I i{raw};
    if (lattice::isValidElement(l, i)) f(i);
  });
}

/// Physical elements owned by this rank, for UPDATES.
/// Uses a contiguous unit-stride interior-row sweep on structured LocalLattices
/// where all owned SITEs are physically valid, eliminating per-slot div/mod
/// ownership and validity checks.
template <lattice::LatticePlacement P, lattice::OwnershipLattice L, execution::BackendType B, typename F>
void forEachOwnedElement(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  if constexpr (P == lattice::LatticePlacement::SITE && detail::DenseOwnedSiteLocalLattice<L>) {
    const auto owned = l.ownedExtents();
    const auto ghost = l.ghostWidth();
    if constexpr (L::dimension == 3) {
      const std::size_t ox = owned[0], oy = owned[1], oz = owned[2];
      const std::size_t gx = ghost[0], gy = ghost[1], gz = ghost[2];
      const std::size_t sy = l.stride(1);
      const std::size_t sz = l.stride(2);
      backend.exec.parallelFor(utils::Range{0, oy * oz}, KOSMIC_LAMBDA(std::size_t row) {
        const std::size_t z = gz + (row / oy);
        const std::size_t y = gy + (row % oy);
        const std::size_t base = z * sz + y * sy + gx;
        for (std::size_t x = 0; x < ox; ++x) {
          f(I{base + x});
        }
      });
      return;
    } else if constexpr (L::dimension == 2) {
      const std::size_t ox = owned[0], oy = owned[1];
      const std::size_t gx = ghost[0], gy = ghost[1];
      const std::size_t sy = l.stride(1);
      backend.exec.parallelFor(utils::Range{0, oy}, KOSMIC_LAMBDA(std::size_t yOff) {
        const std::size_t base = (gy + yOff) * sy + gx;
        for (std::size_t x = 0; x < ox; ++x) {
          f(I{base + x});
        }
      });
      return;
    } else if constexpr (L::dimension == 1) {
      const std::size_t ox = owned[0];
      const std::size_t gx = ghost[0];
      backend.exec.parallelFor(utils::Range{0, ox}, KOSMIC_LAMBDA(std::size_t x) {
        f(I{gx + x});
      });
      return;
    }
  }
  backend.exec.parallelFor(lattice::slotRange<P>(l).raw(), KOSMIC_LAMBDA(std::size_t raw) {
    const I i{raw};
    if (lattice::isValidElement(l, i) && lattice::isOwnedElement(l, i)) f(i);
  });
}

/// Splits a structured 3D SITE sweep into:
///   1. Contiguous interior rows invoking `interiorFn(Site)` with zero div/mod
///      boundary checks, and
///   2. Boundary faces invoking `boundaryFn(Site)`.
/// On a LocalLattice with ghostWidth >= Radius along every axis, all owned sites
/// are interior to the local padded buffer, so `interiorFn` runs over the entire
/// owned box. Falls back cleanly to `forEachElement` / `forEachOwnedElement`
/// with `boundaryFn` on other lattices or small grids.
template <std::size_t Radius, lattice::StorageLattice L, execution::BackendType B,
          typename InteriorFn, typename BoundaryFn>
void forEachSiteSplit(const B& backend, const L& l, const InteriorFn& interiorFn,
                      const BoundaryFn& boundaryFn) {
  if constexpr (detail::DenseOwnedSiteLocalLattice<L>) {
    const auto ghost = l.ghostWidth();
    bool hasHalo = true;
    for (std::size_t a = 0; a < L::dimension; ++a) {
      if (ghost[a] < Radius) { hasHalo = false; break; }
    }
    if (hasHalo) {
      forEachOwnedElement<lattice::LatticePlacement::SITE>(backend, l, interiorFn);
      return;
    }
    forEachOwnedElement<lattice::LatticePlacement::SITE>(backend, l, boundaryFn);
    return;
  } else if constexpr (requires { l.extents(); l.stride(0); } &&
                       L::dimension == 3 &&
                       L::indexSpace == lattice::IndexSpace::GLOBAL) {
    const auto ext = l.extents();
    const std::size_t nx = ext[0];
    const std::size_t ny = ext[1];
    const std::size_t nz = ext[2];
    if (nx > 2 * Radius && ny > 2 * Radius && nz > 2 * Radius) {
      const std::size_t sx = l.stride(0);  // 1
      const std::size_t sy = l.stride(1);  // nx
      const std::size_t sz = l.stride(2);  // nx * ny
      const std::size_t inY = ny - 2 * Radius;
      const std::size_t inZ = nz - 2 * Radius;
      const std::size_t totalInteriorRows = inY * inZ;

      backend.exec.parallelFor(utils::Range{0, totalInteriorRows}, KOSMIC_LAMBDA(std::size_t row) {
        const std::size_t z = Radius + (row / inY);
        const std::size_t y = Radius + (row % inY);
        const std::size_t base = z * sz + y * sy;
        for (std::size_t x = Radius; x < nx - Radius; ++x) {
          interiorFn(lattice::GlobalSite{base + x * sx});
        }
      });

      const std::size_t totalYZ = ny * nz;
      backend.exec.parallelFor(utils::Range{0, totalYZ}, KOSMIC_LAMBDA(std::size_t row) {
        const std::size_t z = row / ny;
        const std::size_t y = row % ny;
        const std::size_t base = z * sz + y * sy;
        const bool onBoundaryYZ =
            (z < Radius || z >= nz - Radius || y < Radius || y >= ny - Radius);
        if (onBoundaryYZ) {
          for (std::size_t x = 0; x < nx; ++x) {
            boundaryFn(lattice::GlobalSite{base + x * sx});
          }
        } else {
          for (std::size_t x = 0; x < Radius; ++x) {
            boundaryFn(lattice::GlobalSite{base + x * sx});
          }
          for (std::size_t x = nx - Radius; x < nx; ++x) {
            boundaryFn(lattice::GlobalSite{base + x * sx});
          }
        }
      });
      return;
    }
  }
  forEachElement<lattice::LatticePlacement::SITE>(backend, l, boundaryFn);
}

/// Raw slots, including padding and invalid ghosts.
template <lattice::LatticePlacement P, lattice::StorageLattice L, execution::BackendType B, typename F>
void forEachSlot(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  backend.exec.parallelFor(lattice::slotRange<P>(l).raw(), KOSMIC_LAMBDA(std::size_t raw) {
    f(I{raw});
  });
}

/// Scalar reduction over physical elements, each counted exactly once across ranks.
template <lattice::LatticePlacement P, lattice::OwnershipLattice L, execution::BackendType B, typename F>
double sumOverOwnedElements(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  double local = 0.0;
  if constexpr (P == lattice::LatticePlacement::HOMOGENEOUS) {
    local = l.rank() == 0 ? f(I{0}) : 0.0;
  } else if constexpr (P == lattice::LatticePlacement::SITE && detail::DenseOwnedSiteLocalLattice<L>) {
    const auto owned = l.ownedExtents();
    const auto ghost = l.ghostWidth();
    if constexpr (L::dimension == 3) {
      const std::size_t ox = owned[0], oy = owned[1], oz = owned[2];
      const std::size_t gx = ghost[0], gy = ghost[1], gz = ghost[2];
      const std::size_t sy = l.stride(1);
      const std::size_t sz = l.stride(2);
      local = backend.exec.parallelSum(utils::Range{0, oy * oz}, KOSMIC_LAMBDA(std::size_t row) -> double {
        const std::size_t z = gz + (row / oy);
        const std::size_t y = gy + (row % oy);
        const std::size_t base = z * sz + y * sy + gx;
        double acc = 0.0;
        for (std::size_t x = 0; x < ox; ++x) acc += f(I{base + x});
        return acc;
      });
    } else if constexpr (L::dimension == 2) {
      const std::size_t ox = owned[0], oy = owned[1];
      const std::size_t gx = ghost[0], gy = ghost[1];
      const std::size_t sy = l.stride(1);
      local = backend.exec.parallelSum(utils::Range{0, oy}, KOSMIC_LAMBDA(std::size_t yOff) -> double {
        const std::size_t base = (gy + yOff) * sy + gx;
        double acc = 0.0;
        for (std::size_t x = 0; x < ox; ++x) acc += f(I{base + x});
        return acc;
      });
    } else if constexpr (L::dimension == 1) {
      const std::size_t ox = owned[0];
      const std::size_t gx = ghost[0];
      local = backend.exec.parallelSum(utils::Range{0, ox}, KOSMIC_LAMBDA(std::size_t x) -> double {
        return f(I{gx + x});
      });
    } else {
      local = backend.exec.parallelSum(lattice::slotRange<P>(l).raw(), KOSMIC_LAMBDA(std::size_t raw) {
        const I i{raw};
        return (lattice::isValidElement(l, i) && lattice::isOwnedElement(l, i)) ? f(i) : 0.0;
      });
    }
  } else {
    local = backend.exec.parallelSum(lattice::slotRange<P>(l).raw(), KOSMIC_LAMBDA(std::size_t raw) {
      const I i{raw};
      return (lattice::isValidElement(l, i) && lattice::isOwnedElement(l, i)) ? f(i) : 0.0;
    });
  }
  return backend.dist.allReduceSum(local);
}

/// Convenience overload deriving lattice and placement from a storage.
template <typename S, execution::BackendType B, typename F>
  requires requires {
    typename S::field;
    typename S::lattice_type;
  }
void forEachElement(const B& backend, const S& storage, const F& f) {
  forEachElement<S::field::placement>(backend, storage.lattice(), f);
}

} // namespace kosmic::core::configuration
