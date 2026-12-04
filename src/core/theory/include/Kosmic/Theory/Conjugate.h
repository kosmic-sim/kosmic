#pragma once

#include <Kosmic/Theory/Field.h>
namespace kosmic::core::theory {

/// Declares P as the canonical momentum conjugate to Q.
///
/// Requirement (checked at compile time):
///  - Q and P live at the same lattice placement (pi_phi on sites,
///    E_i on links alongside U_i / A_i), so drift and kick act pointwise.
///
/// Value types may differ: for group-valued links U_i in SU(N) the momentum
/// E_i lives in the Lie algebra su(N), and the drift is U <- exp(i dt E) U.
/// How Q is updated from P is defined by the sector's dynamics, not here.
template <FieldType Q, FieldType P>
  requires(Q::placement == P::placement)
struct Conjugate {
  using coordinate = Q;
  using momentum = P;
};
template <typename T>
struct IsConjugate : std::false_type {};

template <FieldType Q, FieldType P>
struct IsConjugate<Conjugate<Q, P>> : std::true_type {};

template <typename T>
concept ConjugateType = IsConjugate<T>::value;

/// Ordered set of canonical pairs belonging to one sector.
template <ConjugateType... Pairs>
struct ConjugateSet {
  static constexpr std::size_t size = sizeof...(Pairs);
};

template <typename T>
struct IsConjugateSet : std::false_type {};

template <ConjugateType... Pairs>
struct IsConjugateSet<ConjugateSet<Pairs...>> : std::true_type {};

template <typename T>
concept ConjugateSetType = IsConjugateSet<T>::value;



} // namespace kosmic::core::theory
