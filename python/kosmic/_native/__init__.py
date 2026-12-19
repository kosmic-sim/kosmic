from __future__ import annotations

import platform
from typing import Any

try:
    from ._native import *  # noqa: F401, F403
    NATIVE_AVAILABLE = True
except ImportError:
    NATIVE_AVAILABLE = False

    def build_info() -> dict[str, Any]:
        return {
            "native_available": False,
            "compiler": platform.python_compiler(),
            "openmp_max_threads": 1,
            "backends": {
                "serial": False,
                "openmp": False,
                "mpi": False,
                "cuda": False,
                "kokkos": False,
            },
        }

    def __getattr__(name: str) -> Any:
        raise RuntimeError(
            f"kosmic._native.{name} requires the compiled C++20 native extension. "
            "Build it with `./install.sh --with-python` (or `./install.fish --with-python`)."
        )
