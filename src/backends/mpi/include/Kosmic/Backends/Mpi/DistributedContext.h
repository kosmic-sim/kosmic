#pragma once

#include <Kosmic/Backends/Mpi/MpiDistribution.h>
#include <Kosmic/Context/BoundaryCondition.h>
#include <Kosmic/Context/GhostFill.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Lattice/StorageLattice.h>

#include <mpi.h>

#include <array>
#include <climits>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

/// Execution context for MPI-distributed runs.
///
/// Provides backend(), synchronize<ReadSet>(config) and hostRead(storage).
/// Synchronization runs the shared axis sweeps; RANK_INTERFACE faces are
/// filled by point-to-point exchange of ghost-width slabs, all other faces
/// locally (periodic wrap or boundary policy), exactly as in the
/// single-process context.
///
/// v1 limits: host-accessible memory (packing on the host), trivially
/// copyable value types, one exchange per field per axis.
namespace kosmic::backends::mpi {

template <core::execution::BackendType B, std::size_t D>
  requires std::same_as<typename B::distribution, MpiDistribution> &&
           core::context::HostAccessible<typename B::memory>::value
class DistributedContext {
public:
  using backend_type = B;
  static constexpr std::size_t dimension = D;

  /// @param decomposition  the run's decomposition; provides neighbour ranks
  template <core::lattice::StructuredLattice G>
  DistributedContext(B backend, const core::lattice::Decomposition<G>& decomposition,
                     core::context::BoundaryPolicies<D> policies = {})
      : backend_(std::move(backend)), policies_(policies) {
    static_assert(G::dimension == D, "DistributedContext: lattice dimension mismatch");
    const auto size = backend_.dist.size();
    const auto rank = backend_.dist.rank();
    if (size < 1 || static_cast<std::size_t>(size) != decomposition.rankCount())
      throw std::invalid_argument("DistributedContext: decomposition does not match the communicator size");
    rank_ = static_cast<std::size_t>(rank);

    for (std::size_t a = 0; a < D; ++a) {
      for (std::size_t side = 0; side < 2; ++side) {
        const auto s = side == 0 ? core::lattice::Side::LOWER : core::lattice::Side::UPPER;
        neighbours_[a][side] =
            decomposition.faceKind(rank_, a, s) == core::lattice::FaceKind::RANK_INTERFACE
                ? static_cast<int>(decomposition.neighbourRank(rank_, a, s))
                : MPI_PROC_NULL;
      }
    }
  }

  const B& backend() const { return backend_; }
  const core::context::BoundaryPolicies<D>& boundaryPolicies() const { return policies_; }

  /// Fills the ghosts of every distinct field read with a non-zero footprint.
  /// Collective: every rank must call it with the same read set.
  template <typename ReadSetT, typename Config>
  void synchronize(Config& config) {
    using L = typename Config::lattice_type;
    if constexpr (!core::lattice::OwnershipLattice<L>) {
      return;  // global lattice: no ghosts
    } else {
      static_assert(L::dimension == D, "DistributedContext: lattice dimension mismatch");
      const auto& local = config.lattice();
      if (local.rank() != rank_)
        throw std::logic_error("DistributedContext: configuration belongs to another rank");
      core::context::detail::forEachSyncTarget(ReadSetT{}, [&]<typename S, typename F>() {
        synchronizeField(local, config.template field<S, F>());
      });
    }
  }

  /// Host value of a HOMOGENEOUS field (replicated on every rank).
  template <typename Storage>
    requires(Storage::field::placement == core::lattice::LatticePlacement::HOMOGENEOUS)
  auto hostRead(const Storage& storage) const {
    return storage(typename Storage::index{0});
  }

private:
  static constexpr int tagBase = 7300;

  static int tag(std::size_t axis, std::size_t receiverSide) {
    return tagBase + static_cast<int>(2 * axis + receiverSide);
  }

  template <typename Local, typename Storage>
  void synchronizeField(const Local& local, const Storage& storage) {
    using F = typename Storage::field;
    if constexpr (F::placement == core::lattice::LatticePlacement::HOMOGENEOUS) {
      return;
    } else {
      core::context::detail::validateFill<F::placement, typename F::valueType>(local, policies_, true);
      core::context::sweepGhosts(backend_, local, storage, policies_,
                                 [&](std::size_t axis) { exchangeAxis(local, storage, axis); });
    }
  }

  /// Exchanges the ghost-width slabs across both RANK_INTERFACE faces of one
  /// axis. A rank's upper owned slab fills its upper neighbour's lower ghost
  /// slab (and conversely); messages are tagged by the receiving face.
  template <typename Local, typename Storage>
  void exchangeAxis(const Local& local, const Storage& storage, std::size_t axis) {
    using V = typename Storage::field::valueType;
    static_assert(std::is_trivially_copyable_v<V>,
                  "DistributedContext: field value type must be trivially copyable");

    std::array<std::vector<V>, 2> send;
    std::array<std::vector<V>, 2> recv;
    std::array<core::context::Region<Local::dimension>, 2> recvRegion{};
    std::array<MPI_Request, 4> requests{};
    int count = 0;

    for (std::size_t side = 0; side < 2; ++side) {
      if (neighbours_[axis][side] == MPI_PROC_NULL) continue;

      const auto sendRegion = core::context::sendSlab(local, axis, side);
      recvRegion[side] = core::context::ghostSlab(local, axis, side);
      const std::size_t n = core::context::slabValues<Storage>(sendRegion);

      send[side].resize(n);
      recv[side].resize(n);
      core::context::packSlab(local, storage, sendRegion, send[side].data());

      const int bytes = checkedBytes(n * sizeof(V));
      MPI_Comm comm = backend_.dist.communicator();
      MPI_Irecv(recv[side].data(), bytes, MPI_BYTE, neighbours_[axis][side], tag(axis, side), comm,
                &requests[count++]);
      MPI_Isend(send[side].data(), bytes, MPI_BYTE, neighbours_[axis][side], tag(axis, 1 - side), comm,
                &requests[count++]);
    }

    MPI_Waitall(count, requests.data(), MPI_STATUSES_IGNORE);

    for (std::size_t side = 0; side < 2; ++side) {
      if (neighbours_[axis][side] == MPI_PROC_NULL) continue;
      core::context::unpackSlab(local, storage, recvRegion[side], recv[side].data());
    }
  }

  static int checkedBytes(std::size_t bytes) {
    if (bytes > static_cast<std::size_t>(INT_MAX))
      throw std::overflow_error("DistributedContext: halo message exceeds MPI int count");
    return static_cast<int>(bytes);
  }

  B backend_;
  core::context::BoundaryPolicies<D> policies_;
  std::array<std::array<int, 2>, D> neighbours_{};
  std::size_t rank_ = 0;
};

/// MPI context with serial execution per rank and host memory.
template <std::size_t D>
using MpiSerialContext = DistributedContext<MpiSerialBackend, D>;

} // namespace kosmic::backends::mpi
