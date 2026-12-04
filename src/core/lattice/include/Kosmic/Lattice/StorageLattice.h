#pragma once

#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Utils/Portability.h>

#include <concepts>
#include <cstddef>
#include <type_traits>

namespace kosmic::core::lattice {

/// Anything field storage can be allocated on: slot ranges, validity and an
/// index space for each placement.
///
/// Trivial copyability enables capture by value in kernels; it does not by
/// itself guarantee device accessibility. All members and the operations used
/// in kernels must also be device-compatible (KOSMIC_FUNCTION).
template <typename L>
concept StorageLattice =
  std::is_trivially_copyable_v<L> &&
  requires { { L::indexSpace } -> std::convertible_to<IndexSpace>; } &&
  requires(const L& l,
           Index<L::indexSpace, LatticePlacement::SITE> s,
           Index<L::indexSpace, LatticePlacement::LINK> k,
           Index<L::indexSpace, LatticePlacement::CELL> c) {
    { l.siteSlots() } -> std::same_as<IndexRange<L::indexSpace, LatticePlacement::SITE>>;
    { l.linkSlots() } -> std::same_as<IndexRange<L::indexSpace, LatticePlacement::LINK>>;
    { l.cellSlots() } -> std::same_as<IndexRange<L::indexSpace, LatticePlacement::CELL>>;
    { l.isValid(s) } -> std::same_as<bool>;
    { l.isValid(k) } -> std::same_as<bool>;
    { l.isValid(c) } -> std::same_as<bool>;
  };

/// Storage lattice with an ownership notion (rank-local lattices).
template <typename L>
concept OwnershipLattice = StorageLattice<L> &&
  requires(const L& l,
           Index<L::indexSpace, LatticePlacement::SITE> s,
           Index<L::indexSpace, LatticePlacement::LINK> k,
           Index<L::indexSpace, LatticePlacement::CELL> c) {
    { l.isOwned(s) } -> std::same_as<bool>;
    { l.isOwned(k) } -> std::same_as<bool>;
    { l.isOwned(c) } -> std::same_as<bool>;
  };

/// Index type of a placement on a given lattice.
template <StorageLattice L, LatticePlacement P>
using IndexOf = Index<L::indexSpace, P>;

/// Slot range of a placement on a given lattice.
template <LatticePlacement P, StorageLattice L>
KOSMIC_FUNCTION auto slotRange(const L& l) {
  if constexpr (P == LatticePlacement::SITE) return l.siteSlots();
  else if constexpr (P == LatticePlacement::LINK) return l.linkSlots();
  else return l.cellSlots();
}

} // namespace kosmic::core::lattice
