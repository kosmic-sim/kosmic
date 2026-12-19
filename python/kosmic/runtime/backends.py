from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .. import _native


class UnsupportedBackendOperation(RuntimeError):
    """Raised when a requested runtime control or backend is not supported."""


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    available: bool
    supports_pause_resume: bool
    supports_async: bool
    supports_zero_copy_numpy: bool
    supports_gpu: bool
    supports_distributed: bool = False
    max_threads: int = 1
    device_description: str = "CPU"


class Backend:
    name: str = "serial"
    num_threads: int = 1

    def capabilities(self) -> BackendCapabilities:
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        c = self.capabilities()
        return {
            "name": c.name,
            "available": c.available,
            "supports_pause_resume": c.supports_pause_resume,
            "supports_async": c.supports_async,
            "supports_zero_copy_numpy": c.supports_zero_copy_numpy,
            "supports_gpu": c.supports_gpu,
            "supports_distributed": c.supports_distributed,
            "max_threads": c.max_threads,
            "num_threads": self.num_threads,
            "device_description": c.device_description,
        }


class Serial(Backend):
    name = "serial"
    num_threads = 1

    def capabilities(self) -> BackendCapabilities:
        info = _native.build_info()
        return BackendCapabilities(
            name="serial",
            available=bool(info["backends"].get("serial", True)),
            supports_pause_resume=True,
            supports_async=True,
            supports_zero_copy_numpy=True,
            supports_gpu=False,
            supports_distributed=False,
            max_threads=1,
            device_description=f"Native C++20 Serial ({info['compiler']})",
        )


class OpenMP(Backend):
    name = "openmp"

    def __init__(self, num_threads: int | None = None, *, threads: int | None = None) -> None:
        info = _native.build_info()
        max_t = int(info.get("openmp_max_threads", 1))
        if num_threads is not None and threads is not None and num_threads != threads:
            raise ValueError("Pass either num_threads or threads, not conflicting values")
        req = threads if num_threads is None else num_threads
        if req is not None and req < 1:
            raise ValueError("OpenMP num_threads must be >= 1")
        self.num_threads = int(req) if req is not None else max_t

    def capabilities(self) -> BackendCapabilities:
        info = _native.build_info()
        avail = bool(info["backends"].get("openmp", False))
        max_t = int(info.get("openmp_max_threads", 1))
        return BackendCapabilities(
            name="openmp",
            available=avail,
            supports_pause_resume=True,
            supports_async=True,
            supports_zero_copy_numpy=True,
            supports_gpu=False,
            supports_distributed=False,
            max_threads=max_t,
            device_description=(
                f"Native C++20 OpenMP CPU ({self.num_threads}/{max_t} threads)"
                if avail
                else "OpenMP CPU (not enabled in current native build)"
            ),
        )


class CUDA(Backend):
    name = "cuda"

    def __init__(self, device_id: int = 0) -> None:
        self.device_id = int(device_id)

    def capabilities(self) -> BackendCapabilities:
        info = _native.build_info()
        avail = bool(info["backends"].get("cuda", False))
        return BackendCapabilities(
            name="cuda",
            available=avail,
            supports_pause_resume=True,
            supports_async=True,
            supports_zero_copy_numpy=False,
            supports_gpu=True,
            supports_distributed=False,
            max_threads=1,
            device_description=(
                f"CUDA device {self.device_id}"
                if avail
                else f"CUDA device {self.device_id} (C++ headers implemented in cpp/backends/cuda; nvcc not enabled in this build)"
            ),
        )


class Kokkos(Backend):
    name = "kokkos"

    def capabilities(self) -> BackendCapabilities:
        info = _native.build_info()
        avail = bool(info["backends"].get("kokkos", False))
        return BackendCapabilities(
            name="kokkos",
            available=avail,
            supports_pause_resume=True,
            supports_async=True,
            supports_zero_copy_numpy=False,
            supports_gpu=False,
            supports_distributed=False,
            max_threads=1,
            device_description=(
                "Kokkos portable execution backend"
                if avail
                else "Kokkos backend (C++ headers implemented in cpp/backends/kokkos; Kokkos not enabled in this build)"
            ),
        )


class MPI(Backend):
    name = "mpi"

    def __init__(self, process_grid: tuple[int, int, int] = (1, 1, 1), threads_per_rank: int = 1) -> None:
        self.process_grid = (int(process_grid[0]), int(process_grid[1]), int(process_grid[2]))
        self.num_threads = int(threads_per_rank)

    def capabilities(self) -> BackendCapabilities:
        info = _native.build_info()
        avail = bool(info["backends"].get("mpi", False))
        return BackendCapabilities(
            name="mpi",
            available=avail,
            supports_pause_resume=True,
            supports_async=False,
            supports_zero_copy_numpy=True,
            supports_gpu=False,
            supports_distributed=True,
            max_threads=self.num_threads,
            device_description=(
                f"MPI distributed backend (grid={self.process_grid})"
                if avail
                else f"MPI distributed backend (C++ headers implemented in cpp/backends/mpi; MPI not enabled in this build)"
            ),
        )


def available_backends() -> dict[str, BackendCapabilities]:
    return {
        "serial": Serial().capabilities(),
        "openmp": OpenMP().capabilities(),
        "cuda": CUDA().capabilities(),
        "kokkos": Kokkos().capabilities(),
        "mpi": MPI().capabilities(),
    }
