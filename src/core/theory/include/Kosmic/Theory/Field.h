#pragma once

#include <Kosmic/Utils/FixedString.h>
#include <string_view>
#include <type_traits>
#include <Kosmic/Lattice/Placement.h>
namespace kosmic::core::theory {

/// Compile-time descriptor of a physical field. Holds no data.
///
/// @tparam Name       Unique identifier; used for type-level lookup, JSON spec
///                    keys and checkpoint dataset names.
/// @tparam Placement  Lattice location of the degrees of freedom.
/// @tparam ValueType  Per-location value (double, Kokkos::complex<double>,
///                    an SU(2) matrix type, ...).
template <utils::FixedString Name, lattice::LatticePlacement Placement,
          typename ValueType>
struct Field {
  using valueType = ValueType;
  static constexpr lattice::LatticePlacement placement = Placement;
  static constexpr std::string_view name = Name.view();
};

// We define a trait here so that only things that are field would pass,
// First we declare anything would be false type by default.
// Then we define a field type to be true.
template <typename T>
struct IsField : std::false_type {};

template <utils::FixedString Name, lattice::LatticePlacement Placement, typename ValueType>
struct IsField<Field<Name, Placement,ValueType>> : std::true_type {};

// Concept form, usable in template parameter lists.
template <typename T>
concept FieldType = IsField<T>::value ;

namespace detail {

/// True if all field names in the pack are pairwise distinct.
template <typename... Fields> consteval bool uniqueNames() {
  constexpr std::string_view names[] = {Fields::name...};
  for (std::size_t i = 0; i < sizeof...(Fields); ++i)
    for (std::size_t j = i + 1; j < sizeof...(Fields); ++j)
      if (names[i] == names[j])
        return false;
  return true;
}

template <> consteval bool uniqueNames<>() { return true; }

} // namespace detail

/// Ordered, compile-time collection of Field descriptors.
///
/// Names must be unique so that a field can be addressed unambiguously
/// by name or by type within a Sector.
template <typename... Fields> struct FieldSet {
  static_assert(detail::uniqueNames<Fields...>(),
                "FieldSet: field names must be unique");

  static constexpr std::size_t size = sizeof...(Fields);

  static constexpr bool contains(std::string_view name) {
    return ((Fields::name == name) || ...);
  }
};

template <typename T>
struct IsFieldSet : std::false_type {};

template <typename... Fields>
struct IsFieldSet<FieldSet<Fields...>>
    : std::bool_constant<(FieldType<Fields> && ...)> {};

template <typename T>
concept FieldSetType = IsFieldSet<T>::value;

} // namespace kosmic::core::theory
