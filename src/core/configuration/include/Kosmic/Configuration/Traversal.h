#pragma once

#include <Kosmic/Configuration/FieldStorage.h>

namespace kosmic::core::configuration {

/// Every valid element *represented on the lattice*. On a LocalLattice this
/// includes valid ghost copies, so a global element may be visited on several
/// ranks. Use forEachOwnedElement for globally unique traversal.
/// Valid elements are not assumed contiguous: every slot is visited and the
/// lattice's validity predicate masks padding.
template <lattice::LatticePlacement P, lattice::StorageLattice L, execution::BackendType B, typename F>
void forEachElement(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  backend.exec.parallelFor(lattice::slotRange<P>(l).raw(), [=](std::size_t raw) {
    const I i{raw};
    if (l.isValid(i)) f(i);
  });
}

/// Physical elements owned by this rank. Use for reductions and anything
/// that must count each element exactly once across ranks.
template <lattice::LatticePlacement P, lattice::OwnershipLattice L, execution::BackendType B, typename F>
void forEachOwnedElement(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  backend.exec.parallelFor(lattice::slotRange<P>(l).raw(), [=](std::size_t raw) {
    const I i{raw};
    if (l.isValid(i) && l.isOwned(i)) f(i);
  });
}

/// Raw slots, including padding and invalid ghosts. Explicit and exceptional:
/// halo packing, I/O, zero-initialization.
template <lattice::LatticePlacement P, lattice::StorageLattice L, execution::BackendType B, typename F>
void forEachSlot(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  backend.exec.parallelFor(lattice::slotRange<P>(l).raw(), [=](std::size_t raw) { f(I{raw}); });
}

/// Scalar reduction over owned physical elements, each counted exactly once
/// across ranks. Deliberately restricted to double (observables, residuals);
/// not a general reduction abstraction. Complex, integer or composite
/// accumulators require a separate API built on backend reduction capabilities.
template <lattice::LatticePlacement P, lattice::OwnershipLattice L, execution::BackendType B, typename F>
double sumOverOwnedElements(const B& backend, const L& l, const F& f) {
  using I = lattice::IndexOf<L, P>;
  const double local = backend.exec.parallelSum(lattice::slotRange<P>(l).raw(), [=](std::size_t raw) {
    const I i{raw};
    return (l.isValid(i) && l.isOwned(i)) ? f(i) : 0.0;
  });
  return backend.dist.allReduceSum(local);
}

/// Convenience overloads deriving lattice and placement from a storage.
template <typename S, execution::BackendType B, typename F>
void forEachElement(const B& backend, const S& storage, const F& f) {
  forEachElement<S::field::placement>(backend, storage.lattice(), f);
}

} // namespace kosmic::core::configuration
