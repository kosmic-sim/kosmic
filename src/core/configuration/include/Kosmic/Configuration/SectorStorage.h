#pragma once

#include <Kosmic/Configuration/FieldStorage.h>
#include <Kosmic/Theory/Sector.h>

#include <tuple>
#include <utility>

namespace kosmic::core::configuration {

/// Storage for every field of one sector, plus the sector's runtime parameters.
///
/// Copy semantics: field storages are shared (handles); parameters are copied.
/// clone() deep-copies all fields.
template <theory::SectorType S, lattice::StorageLattice L, execution::BackendType B,
          typename FieldSetT = typename S::fields>
class SectorStorage;

template <theory::SectorType S, lattice::StorageLattice L, execution::BackendType B,
          theory::FieldType... Fields>
class SectorStorage<S, L, B, theory::FieldSet<Fields...>> {
public:
  using sector = S;
  using parameters_type = typename S::parameters;

  parameters_type parameters{};

  SectorStorage(const B& backend, const L& lattice, parameters_type params = {})
      : parameters(std::move(params)), fields_(FieldStorage<Fields, L, B>(backend, lattice)...) {}

  /// Storage of field F. Compile error if F is not a field of this sector.
  template <theory::FieldType F>
  const FieldStorage<F, L, B>& field() const {
    static_assert(S::fields::contains(F::name), "SectorStorage: field is not part of this sector");
    return std::get<FieldStorage<F, L, B>>(fields_);
  }

  SectorStorage clone() const {
    SectorStorage copy(*this);
    copy.fields_ = std::apply(
        [](const auto&... f) { return std::tuple<FieldStorage<Fields, L, B>...>(f.clone()...); },
        fields_);
    return copy;
  }

private:
  std::tuple<FieldStorage<Fields, L, B>...> fields_;
};

} // namespace kosmic::core::configuration
