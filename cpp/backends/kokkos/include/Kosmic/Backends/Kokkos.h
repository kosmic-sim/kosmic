#pragma once

#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Utils/Range.h>

#if __has_include(<Kokkos_Core.hpp>)
#include <Kokkos_Core.hpp>
#define KOSMIC_KOKKOS_HEADERS_AVAILABLE 1
#else
#define KOSMIC_KOKKOS_HEADERS_AVAILABLE 0
#endif

#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace kosmic::backends::kokkos {

#if KOSMIC_KOKKOS_HEADERS_AVAILABLE

/// Kokkos::View wrapper conforming to StorageHandle, HostCopyableBuffer, and HostReadableBuffer.
template <typename T, typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
class KokkosBuffer {
public:
  using view_type = Kokkos::View<T*, MemorySpace>;

  KokkosBuffer() = default;

  KokkosBuffer(std::string_view label, std::size_t n)
      : view_(std::string(label), n), label_(label) {}

  KOSMIC_FUNCTION std::size_t size() const noexcept { return view_.extent(0); }
  std::string_view label() const noexcept { return label_; }

  KOSMIC_FUNCTION T& operator[](std::size_t i) const noexcept { return view_(i); }

  KokkosBuffer clone() const {
    KokkosBuffer copy(label_, size());
    Kokkos::deep_copy(copy.view_, view_);
    return copy;
  }

  void copyToHost(std::size_t first, std::size_t count, T* dst) const {
    checkRange(first, count);
    if (count == 0) return;
    auto sub = Kokkos::subview(view_, Kokkos::pair<std::size_t, std::size_t>(first, first + count));
    Kokkos::View<T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hostView(dst, count);
    Kokkos::deep_copy(hostView, sub);
  }

  void copyFromHost(std::size_t first, std::size_t count, const T* src) const {
    checkRange(first, count);
    if (count == 0) return;
    auto sub = Kokkos::subview(view_, Kokkos::pair<std::size_t, std::size_t>(first, first + count));
    Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>> hostView(src, count);
    Kokkos::deep_copy(sub, hostView);
  }

  T readHost(std::size_t index) const {
    T out{};
    copyToHost(index, 1, &out);
    return out;
  }

  const view_type& view() const noexcept { return view_; }

private:
  void checkRange(std::size_t first, std::size_t count) const {
    if (first > size() || count > size() - first) {
      throw std::out_of_range("KokkosBuffer: range exceeds buffer size");
    }
  }

  view_type view_;
  std::string label_;
};

template <typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
struct KokkosMemory {
  using memory_space = MemorySpace;

  template <typename T>
  using Buffer = KokkosBuffer<T, MemorySpace>;

  template <typename T>
  static Buffer<T> allocate(std::string_view label, std::size_t n) {
    return Buffer<T>(label, n);
  }
};

template <typename ExecutionSpace = Kokkos::DefaultExecutionSpace>
class KokkosExecution {
public:
  using execution_space = ExecutionSpace;

  KokkosExecution() = default;
  explicit KokkosExecution(ExecutionSpace space) : space_(std::move(space)) {}

  template <typename F>
  void parallelFor(core::utils::Range r, const F& f) const {
    if (r.end <= r.begin) return;
    Kokkos::parallel_for(
        "kosmic::parallelFor",
        Kokkos::RangePolicy<ExecutionSpace>(space_, r.begin, r.end),
        f);
  }

  template <typename F>
  double parallelSum(core::utils::Range r, const F& f) const {
    if (r.end <= r.begin) return 0.0;
    double total = 0.0;
    Kokkos::parallel_reduce(
        "kosmic::parallelSum",
        Kokkos::RangePolicy<ExecutionSpace>(space_, r.begin, r.end),
        KOSMIC_LAMBDA(std::size_t i, double& acc) { acc += f(i); },
        total);
    return total;
  }

  void fence() const { space_.fence(); }
  const ExecutionSpace& space() const noexcept { return space_; }

private:
  ExecutionSpace space_{};
};

#endif  // KOSMIC_KOKKOS_HEADERS_AVAILABLE

}  // namespace kosmic::backends::kokkos

#if KOSMIC_KOKKOS_HEADERS_AVAILABLE
namespace kosmic::core::execution {

template <typename E, typename M>
struct Accessible<kosmic::backends::kokkos::KokkosExecution<E>,
                  kosmic::backends::kokkos::KokkosMemory<M>>
    : std::bool_constant<Kokkos::SpaceAccessibility<E, M>::accessible> {};

}  // namespace kosmic::core::execution

namespace kosmic::core::context {

template <typename M>
struct HostAccessible<kosmic::backends::kokkos::KokkosMemory<M>>
    : std::bool_constant<Kokkos::SpaceAccessibility<Kokkos::HostSpace, M>::accessible> {};

}  // namespace kosmic::core::context

namespace kosmic::backends::kokkos {

template <typename ExecutionSpace = Kokkos::DefaultExecutionSpace,
          typename MemorySpace = typename ExecutionSpace::memory_space,
          typename Distribution = core::execution::SingleProcess>
using KokkosBackend =
    core::execution::Backend<KokkosExecution<ExecutionSpace>, KokkosMemory<MemorySpace>, Distribution>;

}  // namespace kosmic::backends::kokkos
#endif
