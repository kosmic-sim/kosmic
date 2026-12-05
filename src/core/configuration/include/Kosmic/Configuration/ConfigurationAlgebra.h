#pragma once

#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Configuration/WriteTargets.h>
#include <Kosmic/Law/DynamicalLaw.h>

#include <concepts>
#include <type_traits>

/// Linear algebra on configurations, restricted to the distinct targets of a
/// law's WriteSet and to owned physical elements (or all physical elements on
/// lattices without ownership). Ghosts are not touched; they are refreshed by
/// synchronization when a stencil needs them.
///
/// Every operation fully defines its result on every target element:
///   zero  : y = 0          (overwrites; never "adds zero")
///   copy  : y = x
///   scale : y = a y
///   axpy  : y = y + a x
namespace kosmic::core::configuration {

/// Value types valid for RK targets: a vector space over the reals.
/// Group-valued types (SU(N) matrices) do not qualify; they belong to
/// splitting schemes.
template <typename T>
concept VectorSpaceValue =
  std::default_initializable<T> &&
  requires(T x, T y, double a) {
    { x + y } -> std::convertible_to<T>;
    { a * x } -> std::convertible_to<T>;
    x += y;
  };

template <typename Writes>
struct VectorSpaceTargets : std::false_type {};

template <typename... W>
struct VectorSpaceTargets<law::WriteSet<W...>>
    : std::bool_constant<(VectorSpaceValue<typename W::field::valueType> && ...)> {};

namespace detail {

/// Owned elements where ownership exists; physical elements otherwise.
template <lattice::LatticePlacement P, typename L, execution::BackendType B, typename Fn>
void forEachTargetElement(const B& backend, const L& lattice, const Fn& fn) {
  if constexpr (lattice::OwnershipLattice<L>) {
    forEachOwnedElement<P>(backend, lattice, fn);
  } else {
    forEachElement<P>(backend, lattice, fn);
  }
}

} // namespace detail

/// y = 0 on every target.
template <typename Writes, typename Config, execution::BackendType B>
  requires VectorSpaceTargets<Writes>::value
void zero(const B& backend, Config& y) {
  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    using V = typename F::valueType;
    const auto ys = y.template field<S, F>();
    detail::forEachTargetElement<F::placement>(backend, ys.lattice(),
                                               [=](auto i) { ys(i) = V{}; });
  });
}

/// y = x on every target.
template <typename Writes, typename Config, execution::BackendType B>
  requires VectorSpaceTargets<Writes>::value
void copy(const B& backend, Config& y, const Config& x) {
  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    const auto ys = y.template field<S, F>();
    const auto xs = x.template field<S, F>();
    detail::forEachTargetElement<F::placement>(backend, ys.lattice(),
                                               [=](auto i) { ys(i) = xs(i); });
  });
}

/// y = a * y on every target.
template <typename Writes, typename Config, execution::BackendType B>
  requires VectorSpaceTargets<Writes>::value
void scale(const B& backend, Config& y, double a) {
  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    const auto ys = y.template field<S, F>();
    detail::forEachTargetElement<F::placement>(backend, ys.lattice(),
                                               [=](auto i) { ys(i) = a * ys(i); });
  });
}

/// y = y + a * x on every target.
template <typename Writes, typename Config, execution::BackendType B>
  requires VectorSpaceTargets<Writes>::value
void axpy(const B& backend, Config& y, double a, const Config& x) {
  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    const auto ys = y.template field<S, F>();
    const auto xs = x.template field<S, F>();
    detail::forEachTargetElement<F::placement>(backend, ys.lattice(),
                                               [=](auto i) { ys(i) += a * xs(i); });
  });
}

/// Host-side structural compatibility of two configurations for the Writes
/// targets: lattice layout (local extents, owned origin, ghost width, rank,
/// where the lattice exposes them) and slot counts of every target.
/// Backend allocation context is not comparable generically and is not checked.
template <typename Writes, typename Config>
bool sameStructure(const Config& a, const Config& b) {
  bool same = true;
  const auto& la = a.lattice();
  const auto& lb = b.lattice();

  if constexpr (requires { la.extents(); }) {
    same = same && la.extents() == lb.extents();
  }
  if constexpr (requires { la.ownedBegin(); la.ghostWidth(); la.rank(); }) {
    same = same && la.ownedBegin() == lb.ownedBegin() &&
           la.ghostWidth() == lb.ghostWidth() && la.rank() == lb.rank();
  }

  forEachWriteTarget(Writes{}, [&]<typename S, typename F>() {
    same = same && a.template field<S, F>().slots() == b.template field<S, F>().slots();
  });
  return same;
}

} // namespace kosmic::core::configuration
