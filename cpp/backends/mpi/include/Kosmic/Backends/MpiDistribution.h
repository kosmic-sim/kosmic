#pragma once

#include <Kosmic/Execution/Backend.h>

#if __has_include(<mpi.h>)
#include <mpi.h>
#define KOSMIC_MPI_HEADERS_AVAILABLE 1
#else
#define KOSMIC_MPI_HEADERS_AVAILABLE 0
#endif

#include <stdexcept>
#include <string>

namespace kosmic::backends::mpi {

#if KOSMIC_MPI_HEADERS_AVAILABLE

inline void checkMpi(int rc, const char* context) {
  if (rc != MPI_SUCCESS) {
    throw std::runtime_error(std::string("Kosmic MPI error in ") + context +
                             " (code=" + std::to_string(rc) + ")");
  }
}

/// MPI distribution policy conforming to kosmic::core::execution::DistributionPolicy.
/// Composes orthogonally with SerialExecution, OpenMPExecution, CudaExecution, or KokkosExecution.
class MpiDistribution {
public:
  explicit MpiDistribution(MPI_Comm comm = MPI_COMM_WORLD) : comm_(comm) {
    int initialized = 0;
    checkMpi(MPI_Initialized(&initialized), "MPI_Initialized");
    if (!initialized) {
      throw std::logic_error("MpiDistribution: MPI_Init must be called before constructing MpiDistribution");
    }
    checkMpi(MPI_Comm_rank(comm_, &rank_), "MPI_Comm_rank");
    checkMpi(MPI_Comm_size(comm_, &size_), "MPI_Comm_size");
  }

  int rank() const noexcept { return rank_; }
  int size() const noexcept { return size_; }
  MPI_Comm communicator() const noexcept { return comm_; }

  double allReduceSum(double local) const {
    double global = 0.0;
    checkMpi(MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, comm_), "MPI_Allreduce(SUM)");
    return global;
  }

  double allReduceMax(double local) const {
    double global = 0.0;
    checkMpi(MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, comm_), "MPI_Allreduce(MAX)");
    return global;
  }

  void barrier() const { checkMpi(MPI_Barrier(comm_), "MPI_Barrier"); }

private:
  MPI_Comm comm_ = MPI_COMM_WORLD;
  int rank_ = 0;
  int size_ = 1;
};

static_assert(core::execution::DistributionPolicy<MpiDistribution>);

#endif  // KOSMIC_MPI_HEADERS_AVAILABLE

}  // namespace kosmic::backends::mpi
