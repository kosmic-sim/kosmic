#pragma once

#include <Kosmic/Backends/MpiDistribution.h>
#include <Kosmic/Context/BoundaryCondition.h>
#include <Kosmic/Context/GhostFill.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Execution/Backend.h>
#include <Kosmic/Lattice/Decomposition.h>
#include <Kosmic/Lattice/LocalLattice.h>
#include <Kosmic/Law/DynamicalLaw.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace kosmic::backends::mpi {

/// Generic halo exchange driver parameterized by a point-to-point transport callback:
///   transport(axis, lowerNbrRank, upperNbrRank, sendLo, sendHi, recvLo, recvHi)
/// Separated from MPI_Isend/MPI_Irecv so the exact pack/unpack + axis-sweep logic can be
/// unit-tested deterministically in-process without launching mpirun.
template <typename Storage, core::execution::BackendType B, core::lattice::StructuredLattice G,
          typename Transport>
void exchangeAndSweepGhosts(const B& backend, const core::lattice::Decomposition<G>& decomp,
                            const core::lattice::LocalLattice<G>& local, const Storage& storage,
                            const core::context::BoundaryPolicies<G::dimension>& policies,
                            Transport&& transport) {
  using F = typename Storage::field;
  using V = typename F::valueType;
  if constexpr (F::placement == core::lattice::LatticePlacement::HOMOGENEOUS) {
    return;
  } else {
    static_assert(std::is_trivially_copyable_v<V>,
                  "Distributed halo exchange requires trivially copyable field value types");
    core::context::detail::validateFill<F::placement, V>(local, policies, /*allowRankInterface=*/true);

    const std::size_t myRank = local.rank();
    core::context::sweepGhosts(
        backend, local, storage, policies,
        [&](std::size_t axis) {
          const auto loKind = local.faceKind(axis, core::lattice::Side::LOWER);
          const auto hiKind = local.faceKind(axis, core::lattice::Side::UPPER);
          const bool exLo = (loKind == core::lattice::FaceKind::RANK_INTERFACE);
          const bool exHi = (hiKind == core::lattice::FaceKind::RANK_INTERFACE);

          const auto sendRegLo = core::context::sendSlab(local, axis, 0);
          const auto sendRegHi = core::context::sendSlab(local, axis, 1);
          const auto recvRegLo = core::context::ghostSlab(local, axis, 0);
          const auto recvRegHi = core::context::ghostSlab(local, axis, 1);

          std::vector<V> sendBufLo(exLo ? core::context::slabValues<Storage>(sendRegLo) : 0);
          std::vector<V> sendBufHi(exHi ? core::context::slabValues<Storage>(sendRegHi) : 0);
          std::vector<V> recvBufLo(exLo ? core::context::slabValues<Storage>(recvRegLo) : 0);
          std::vector<V> recvBufHi(exHi ? core::context::slabValues<Storage>(recvRegHi) : 0);

          if (exLo) core::context::packSlab(local, storage, sendRegLo, sendBufLo.data());
          if (exHi) core::context::packSlab(local, storage, sendRegHi, sendBufHi.data());

          const int loNbr = exLo ? static_cast<int>(decomp.neighbourRank(myRank, axis, core::lattice::Side::LOWER)) : -1;
          const int hiNbr = exHi ? static_cast<int>(decomp.neighbourRank(myRank, axis, core::lattice::Side::UPPER)) : -1;

          transport(axis, loNbr, hiNbr, sendBufLo, sendBufHi, recvBufLo, recvBufHi);

          if (exLo) core::context::unpackSlab(local, storage, recvRegLo, recvBufLo.data());
          if (exHi) core::context::unpackSlab(local, storage, recvRegHi, recvBufHi.data());
        });
  }
}

#if KOSMIC_MPI_HEADERS_AVAILABLE

/// Multi-rank MPI execution context supporting full D-dimensional Cartesian halo exchange
/// via non-blocking MPI_Isend / MPI_Irecv / MPI_Waitall over Kosmic::Context::sweepGhosts.
template <core::execution::BackendType B, core::lattice::StructuredLattice GlobalL>
class MpiContext {
public:
  using backend_type = B;
  static constexpr std::size_t dimension = GlobalL::dimension;

  MpiContext(B backend, core::lattice::Decomposition<GlobalL> decomp,
             core::context::BoundaryPolicies<dimension> policies = {})
      : backend_(std::move(backend)), decomp_(std::move(decomp)), policies_(policies) {
    if (static_cast<std::size_t>(backend_.dist.size()) != decomp_.rankCount()) {
      throw std::invalid_argument("MpiContext: MPI communicator size does not match decomposition rankCount");
    }
  }

  const B& backend() const noexcept { return backend_; }
  const core::lattice::Decomposition<GlobalL>& decomposition() const noexcept { return decomp_; }
  const core::context::BoundaryPolicies<dimension>& boundaryPolicies() const noexcept { return policies_; }

  template <typename ReadSetT, typename Config>
  void synchronize(Config& config) {
    const auto& local = config.lattice();
    MPI_Comm comm = backend_.dist.communicator();

    core::context::detail::forEachSyncTarget(ReadSetT{}, [&]<typename S, typename F>() {
      using V = typename F::valueType;
      exchangeAndSweepGhosts(
          backend_, decomp_, local, config.template field<S, F>(), policies_,
          [comm](std::size_t axis, int loNbr, int hiNbr,
                 const std::vector<V>& sendLo, const std::vector<V>& sendHi,
                 std::vector<V>& recvLo, std::vector<V>& recvHi) {
            std::vector<MPI_Request> reqs;
            reqs.reserve(4);
            const int tagLoToHi = static_cast<int>(axis * 2 + 0);
            const int tagHiToLo = static_cast<int>(axis * 2 + 1);

            if (loNbr >= 0) {
              MPI_Request r1, r2;
              checkMpi(MPI_Irecv(recvLo.data(), static_cast<int>(recvLo.size() * sizeof(V)),
                                 MPI_BYTE, loNbr, tagHiToLo, comm, &r1), "MPI_Irecv(lo)");
              checkMpi(MPI_Isend(sendLo.data(), static_cast<int>(sendLo.size() * sizeof(V)),
                                 MPI_BYTE, loNbr, tagLoToHi, comm, &r2), "MPI_Isend(lo)");
              reqs.push_back(r1);
              reqs.push_back(r2);
            }
            if (hiNbr >= 0) {
              MPI_Request r3, r4;
              checkMpi(MPI_Irecv(recvHi.data(), static_cast<int>(recvHi.size() * sizeof(V)),
                                 MPI_BYTE, hiNbr, tagLoToHi, comm, &r3), "MPI_Irecv(hi)");
              checkMpi(MPI_Isend(sendHi.data(), static_cast<int>(sendHi.size() * sizeof(V)),
                                 MPI_BYTE, hiNbr, tagHiToLo, comm, &r4), "MPI_Isend(hi)");
              reqs.push_back(r3);
              reqs.push_back(r4);
            }
            if (!reqs.empty()) {
              checkMpi(MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE),
                       "MPI_Waitall");
            }
          });
    });
  }

  template <typename Storage>
    requires(Storage::field::placement == core::lattice::LatticePlacement::HOMOGENEOUS &&
             (core::context::HostAccessible<typename B::memory>::value ||
              core::context::detail::HostReadableBuffer<Storage>))
  typename Storage::valueType hostRead(const Storage& storage) const {
    if constexpr (core::context::HostAccessible<typename B::memory>::value) {
      return storage(typename Storage::index{0});
    } else {
      return storage.buffer().readHost(0);
    }
  }

private:
  B backend_;
  core::lattice::Decomposition<GlobalL> decomp_;
  core::context::BoundaryPolicies<dimension> policies_;
};

#endif  // KOSMIC_MPI_HEADERS_AVAILABLE

}  // namespace kosmic::backends::mpi
