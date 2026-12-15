#pragma once

#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Utils/Range.h>

#include <cstddef>
#include <stdexcept>
#include <type_traits>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace kosmic::backends::openmp {

/// Multi-threaded CPU execution policy using OpenMP.
/// Satisfies kosmic::core::execution::ExecutionPolicy.
class OpenMPExecution {
public:
  OpenMPExecution() noexcept = default;

  explicit OpenMPExecution(int numThreads) : numThreads_(numThreads) {
    if (numThreads < 0) {
      throw std::invalid_argument("OpenMPExecution: numThreads must be >= 0 (0 = runtime default)");
    }
  }

  int numThreads() const noexcept {
#if defined(_OPENMP)
    return numThreads_ > 0 ? numThreads_ : omp_get_max_threads();
#else
    return 1;
#endif
  }

  static int maxThreads() noexcept {
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
  }

  static constexpr bool enabled() noexcept {
#if defined(_OPENMP)
    return true;
#else
    return false;
#endif
  }

  template <typename F>
  void parallelFor(core::utils::Range r, const F& f) const {
    if (r.end <= r.begin) return;
#if defined(_OPENMP)
    const int threads = numThreads();
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (std::size_t i = r.begin; i < r.end; ++i) {
      f(i);
    }
#else
    for (std::size_t i = r.begin; i < r.end; ++i) {
      f(i);
    }
#endif
  }

  template <typename F>
  double parallelSum(core::utils::Range r, const F& f) const {
    if (r.end <= r.begin) return 0.0;
    double sum = 0.0;
#if defined(_OPENMP)
    const int threads = numThreads();
    #pragma omp parallel for schedule(static) reduction(+:sum) num_threads(threads)
    for (std::size_t i = r.begin; i < r.end; ++i) {
      sum += f(i);
    }
#else
    for (std::size_t i = r.begin; i < r.end; ++i) {
      sum += f(i);
    }
#endif
    return sum;
  }

  void fence() const noexcept {}

private:
  int numThreads_ = 0;  // 0 = OpenMP runtime default (omp_get_max_threads())
};

}  // namespace kosmic::backends::openmp

namespace kosmic::core::execution {

template <>
struct Accessible<kosmic::backends::openmp::OpenMPExecution, HostMemory> : std::true_type {};

}  // namespace kosmic::core::execution

namespace kosmic::backends::openmp {

using OpenMPBackend =
    core::execution::Backend<OpenMPExecution, core::execution::HostMemory, core::execution::SingleProcess>;

template <std::size_t D>
using OpenMPContext = core::context::SingleProcessContext<OpenMPBackend, D>;

inline OpenMPBackend makeOpenMPBackend(int numThreads = 0) {
  return OpenMPBackend(OpenMPExecution(numThreads), core::execution::SingleProcess{});
}

}  // namespace kosmic::backends::openmp
