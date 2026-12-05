#pragma once

#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Utils/Range.h>

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

/// Kokkos realization of the backend policies.
///
///   KokkosExecution<ExecSpace>   parallelFor / parallelSum / fence on ExecSpace
///   KokkosMemory<MemSpace>       Kokkos::View-backed buffers in MemSpace
///
/// Kokkos must be initialized (e.g. Kokkos::ScopeGuard) before any buffer is
/// allocated and finalized after all buffers are destroyed.
///
/// Value types used in device kernels must be device-compatible: use
/// Kokkos::complex rather than std::complex.
namespace kosmic::backends::kokkos {

/// Buffer with handle semantics over a rank-1 Kokkos::View.
///  - copies share the allocation (View reference counting);
///  - clone() allocates and deep-copies;
///  - element access through a const handle yields mutable data;
///  - the label lives in the shared allocation record.
template <typename T, typename MemorySpace>
class KokkosBuffer {
public:
  using view_type = Kokkos::View<T*, MemorySpace>;

  KokkosBuffer() = default;

  /// Allocates n zero-initialized values.
  KokkosBuffer(std::string_view label, std::size_t n)
      : view_(Kokkos::view_alloc(std::string(label)), n) {}

  explicit KokkosBuffer(view_type view) : view_(std::move(view)) {}

  KOKKOS_INLINE_FUNCTION std::size_t size() const { return view_.extent(0); }

  std::string label() const { return view_.label(); }

  KOKKOS_INLINE_FUNCTION T& operator[](std::size_t i) const { return view_(i); }

  KokkosBuffer clone() const {
    view_type copy(Kokkos::view_alloc(Kokkos::WithoutInitializing, view_.label()), view_.extent(0));
    Kokkos::deep_copy(copy, view_);
    return KokkosBuffer(copy);
  }

  /// One value copied to the host; valid for any memory space.
  T readHost(std::size_t i) const {
    T value{};
    Kokkos::deep_copy(value, Kokkos::subview(view_, i));
    return value;
  }

  const view_type& view() const { return view_; }

private:
  view_type view_;
};

template <typename MemorySpace>
struct KokkosMemory {
  using memory_space = MemorySpace;

  template <typename T>
  using Buffer = KokkosBuffer<T, MemorySpace>;

  template <typename T>
  static Buffer<T> allocate(std::string_view label, std::size_t n) {
    return Buffer<T>(label, n);
  }
};

template <typename ExecutionSpace>
struct KokkosExecution {
  using execution_space = ExecutionSpace;
  using policy_type = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>;

  /// `f` must be device-callable (KOSMIC_LAMBDA / KOSMIC_FUNCTION) and take a
  /// std::size_t index.
  template <typename F>
  void parallelFor(utils::Range r, const F& f) const {
    Kokkos::parallel_for("kosmic::parallelFor", policy_type(r.begin, r.end), f);
  }

  /// Sum of f(i) over the range. Summation order is not fixed, so results are
  /// not bitwise reproducible across runs on threaded or GPU spaces.
  template <typename F>
  double parallelSum(utils::Range r, const F& f) const {
    double result = 0.0;
    Kokkos::parallel_reduce(
        "kosmic::parallelSum", policy_type(r.begin, r.end),
        KOKKOS_LAMBDA(std::size_t i, double& accumulator) { accumulator += f(i); }, result);
    return result;
  }

  void fence() const { ExecutionSpace().fence(); }
};

/// Kokkos backend: execution space, its memory space, and a distribution
/// (SingleProcess by default; MPI with host-accessible memory only in v1).
template <typename ExecutionSpace = Kokkos::DefaultExecutionSpace,
          typename Distribution = core::execution::SingleProcess>
using KokkosBackend =
    core::execution::Backend<KokkosExecution<ExecutionSpace>,
                             KokkosMemory<typename ExecutionSpace::memory_space>, Distribution>;

/// Single-process context on the default Kokkos execution space.
template <std::size_t D>
using KokkosContext = core::context::SingleProcessContext<KokkosBackend<>, D>;

} // namespace kosmic::backends::kokkos

namespace kosmic::core::execution {

/// Kernels of ExecSpace can dereference MemSpace buffers iff Kokkos says so.
template <typename ExecutionSpace, typename MemorySpace>
struct Accessible<backends::kokkos::KokkosExecution<ExecutionSpace>,
                  backends::kokkos::KokkosMemory<MemorySpace>>
    : std::bool_constant<Kokkos::SpaceAccessibility<ExecutionSpace, MemorySpace>::accessible> {};

} // namespace kosmic::core::execution

namespace kosmic::core::context {

/// Host can dereference MemSpace buffers directly (HostSpace, UVM, ...).
template <typename MemorySpace>
struct HostAccessible<backends::kokkos::KokkosMemory<MemorySpace>>
    : std::bool_constant<Kokkos::SpaceAccessibility<Kokkos::HostSpace, MemorySpace>::accessible> {};

} // namespace kosmic::core::context
