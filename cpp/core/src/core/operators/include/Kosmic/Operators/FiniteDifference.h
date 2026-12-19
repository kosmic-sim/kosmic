#pragma once

#include <Kosmic/Law/DynamicalLaw.h>
#include <Kosmic/Lattice/Index.h>
#include <Kosmic/Lattice/Placement.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Utils/Portability.h>

#include <cstddef>

/// Finite-difference operators on SITE fields of structured lattices.
namespace kosmic::core::operators {

namespace detail {

/// k steps from s along axis a in direction side.
template <typename L, typename I>
KOSMIC_FUNCTION I step(const L& l, I s, std::size_t a, lattice::Side side, unsigned k) {
  for (unsigned i = 0; i < k; ++i) s = l.neighbour(s, a, side);
  return s;
}

template <typename Storage>
inline constexpr bool isSiteStorage = Storage::field::placement == lattice::LatticePlacement::SITE;

template <typename L>
concept HasUncheckedStride = requires(const L& l, std::size_t a) {
  { l.stride(a) } -> std::convertible_to<std::size_t>;
};

} // namespace detail

/// (f(x + e_a) - f(x)) / dx_a
struct ForwardDifference {
  using footprint = law::Star<1>;

  template <typename L, unsigned D, typename Storage>
  KOSMIC_FUNCTION static auto apply(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                    typename Storage::index s, std::size_t a) {
    static_assert(detail::isSiteStorage<Storage>, "ForwardDifference: SITE fields only");
    return g.inverseSpacing[a] * (f(l.neighbour(s, a, lattice::Side::UPPER)) - f(s));
  }
};

/// (f(x) - f(x - e_a)) / dx_a
struct BackwardDifference {
  using footprint = law::Star<1>;

  template <typename L, unsigned D, typename Storage>
  KOSMIC_FUNCTION static auto apply(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                    typename Storage::index s, std::size_t a) {
    static_assert(detail::isSiteStorage<Storage>, "BackwardDifference: SITE fields only");
    return g.inverseSpacing[a] * (f(s) - f(l.neighbour(s, a, lattice::Side::LOWER)));
  }
};

/// (f(x + e_a) - f(x - e_a)) / (2 dx_a)
struct CentralDifference {
  using footprint = law::Star<1>;

  template <typename L, unsigned D, typename Storage>
  KOSMIC_FUNCTION static auto apply(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                    typename Storage::index s, std::size_t a) {
    static_assert(detail::isSiteStorage<Storage>, "CentralDifference: SITE fields only");
    return (0.5 * g.inverseSpacing[a]) *
           (f(l.neighbour(s, a, lattice::Side::UPPER)) - f(l.neighbour(s, a, lattice::Side::LOWER)));
  }
};

/// Second-order Laplacian:
///   sum_a (f(x + e_a) + f(x - e_a) - 2 f(x)) / dx_a^2
struct Laplacian2 {
  using footprint = law::Star<1>;

  template <typename L, unsigned D, typename Storage>
  KOSMIC_FUNCTION static auto apply(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                    typename Storage::index s) {
    static_assert(detail::isSiteStorage<Storage>, "Laplacian2: SITE fields only");
    const auto center = f(s);
    auto sum = term(l, g, f, s, center, 0);
    for (std::size_t a = 1; a < D; ++a) sum = sum + term(l, g, f, s, center, a);
    return sum;
  }

  /// Division-free, branchless interior Laplacian for sites at least 1 cell
  /// away from every boundary. Bit-identical to apply() on interior sites.
  template <typename L, unsigned D, typename Storage>
  KOSMIC_FUNCTION static auto applyInterior(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                            typename Storage::index s) {
    static_assert(detail::isSiteStorage<Storage>, "Laplacian2: SITE fields only");
    if constexpr (detail::HasUncheckedStride<L>) {
      using I = typename Storage::index;
      const auto center = f(s);
      const std::size_t st0 = l.stride(0);
      auto sum = g.inverseSpacingSquared[0] *
                 (f(I{s.value + st0}) + f(I{s.value - st0}) - 2.0 * center);
      for (std::size_t a = 1; a < D; ++a) {
        const std::size_t st = l.stride(a);
        sum = sum + g.inverseSpacingSquared[a] *
                        (f(I{s.value + st}) + f(I{s.value - st}) - 2.0 * center);
      }
      return sum;
    } else {
      return apply(l, g, f, s);
    }
  }

private:
  template <typename L, unsigned D, typename Storage, typename V>
  KOSMIC_FUNCTION static auto term(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                   typename Storage::index s, const V& center, std::size_t a) {
    const auto up = f(l.neighbour(s, a, lattice::Side::UPPER));
    const auto dn = f(l.neighbour(s, a, lattice::Side::LOWER));
    return g.inverseSpacingSquared[a] * (up + dn - 2.0 * center);
  }
};

/// Fourth-order Laplacian:
///   sum_a (-f(x+2e_a) + 16 f(x+e_a) - 30 f(x) + 16 f(x-e_a) - f(x-2e_a)) / (12 dx_a^2)
struct Laplacian4 {
  using footprint = law::Star<2>;

  template <typename L, unsigned D, typename Storage>
  KOSMIC_FUNCTION static auto apply(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                    typename Storage::index s) {
    static_assert(detail::isSiteStorage<Storage>, "Laplacian4: SITE fields only");
    const auto center = f(s);
    auto sum = term(l, g, f, s, center, 0);
    for (std::size_t a = 1; a < D; ++a) sum = sum + term(l, g, f, s, center, a);
    return sum;
  }

  /// Division-free, branchless interior 4th-order Laplacian for sites at least
  /// 2 cells away from every boundary.
  template <typename L, unsigned D, typename Storage>
  KOSMIC_FUNCTION static auto applyInterior(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                            typename Storage::index s) {
    static_assert(detail::isSiteStorage<Storage>, "Laplacian4: SITE fields only");
    if constexpr (detail::HasUncheckedStride<L>) {
      using I = typename Storage::index;
      const auto center = f(s);
      auto termFast = [&](std::size_t a) {
        const std::size_t st = l.stride(a);
        const std::size_t st2 = 2 * st;
        const auto p1 = f(I{s.value + st});
        const auto p2 = f(I{s.value + st2});
        const auto m1 = f(I{s.value - st});
        const auto m2 = f(I{s.value - st2});
        return (g.inverseSpacingSquared[a] / 12.0) *
               (16.0 * (p1 + m1) - (p2 + m2) - 30.0 * center);
      };
      auto sum = termFast(0);
      for (std::size_t a = 1; a < D; ++a) sum = sum + termFast(a);
      return sum;
    } else {
      return apply(l, g, f, s);
    }
  }

private:
  template <typename L, unsigned D, typename Storage, typename V>
  KOSMIC_FUNCTION static auto term(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                   typename Storage::index s, const V& center, std::size_t a) {
    using lattice::Side;
    const auto p1 = f(detail::step(l, s, a, Side::UPPER, 1));
    const auto p2 = f(detail::step(l, s, a, Side::UPPER, 2));
    const auto m1 = f(detail::step(l, s, a, Side::LOWER, 1));
    const auto m2 = f(detail::step(l, s, a, Side::LOWER, 2));
    return (g.inverseSpacingSquared[a] / 12.0) *
           (16.0 * (p1 + m1) - (p2 + m2) - 30.0 * center);
  }
};

/// sum_a |forward difference along a|^2: the gradient-energy density
/// convention on forward links (real or complex values).
struct ForwardGradientSquared {
  using footprint = law::Star<1>;

  template <typename L, unsigned D, typename Storage>
  KOSMIC_FUNCTION static double apply(const L& l, const StencilGeometry<D>& g, const Storage& f,
                                      typename Storage::index s) {
    static_assert(detail::isSiteStorage<Storage>, "ForwardGradientSquared: SITE fields only");
    double sum = 0.0;
    for (std::size_t a = 0; a < D; ++a) sum += normSquared(ForwardDifference::apply(l, g, f, s, a));
    return sum;
  }
};

} // namespace kosmic::core::operators
