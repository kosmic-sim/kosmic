#pragma once

#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Execution/Serial.h>

#include <mpi.h>

#include <stdexcept>

/// MPI distribution policy and environment.
namespace kosmic::backends::mpi {

/// RAII initialization of MPI. Initializes only if MPI is not yet
/// initialized, and finalizes only what it initialized. Non-copyable.
class MpiEnvironment {
public:
  MpiEnvironment(int& argc, char**& argv) {
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) {
      MPI_Init(&argc, &argv);
      owns_ = true;
    }
  }

  ~MpiEnvironment() {
    int finalized = 0;
    MPI_Finalized(&finalized);
    if (owns_ && !finalized) MPI_Finalize();
  }

  MpiEnvironment(const MpiEnvironment&) = delete;
  MpiEnvironment& operator=(const MpiEnvironment&) = delete;

private:
  bool owns_ = false;
};

/// DistributionPolicy over an MPI communicator.
///
/// Non-owning: the communicator's lifetime is managed by the caller. MPI must
/// be initialized before construction (rank and size are cached).
class MpiDistribution {
public:
  explicit MpiDistribution(MPI_Comm communicator = MPI_COMM_WORLD) : comm_(communicator) {
    int initialized = 0;
    MPI_Initialized(&initialized);
    if (!initialized) throw std::logic_error("MpiDistribution: MPI is not initialized");
    MPI_Comm_rank(comm_, &rank_);
    MPI_Comm_size(comm_, &size_);
  }

  int rank() const { return rank_; }
  int size() const { return size_; }
  MPI_Comm communicator() const { return comm_; }

  double allReduceSum(double x) const {
    double result = 0.0;
    MPI_Allreduce(&x, &result, 1, MPI_DOUBLE, MPI_SUM, comm_);
    return result;
  }

  double allReduceMax(double x) const {
    double result = 0.0;
    MPI_Allreduce(&x, &result, 1, MPI_DOUBLE, MPI_MAX, comm_);
    return result;
  }

  void barrier() const { MPI_Barrier(comm_); }

private:
  MPI_Comm comm_;
  int rank_ = 0;
  int size_ = 1;
};

static_assert(core::execution::DistributionPolicy<MpiDistribution>);

/// Serial execution per rank, host memory, MPI distribution.
using MpiSerialBackend =
    core::execution::Backend<core::execution::SerialExecution, core::execution::HostMemory, MpiDistribution>;

} // namespace kosmic::backends::mpi
