"""Kosmic Unified Scientific Computing & Cosmology Platform.

Single entry point consolidating:
  - ``kosmic.dsl``          : Typed Python DSL emitting C++20 plugins & measurements
  - ``kosmic.kodat``        : KODAT-SPEC-001 HDF5 container & gateway
  - ``kosmic.tools``        : Build, run, env, doctor, and inspect CLI API
  - ``kosmic.backends``     : Serial, OpenMP, MPI, CUDA, and Kokkos backend descriptors
  - ``kosmic.runtime``      : Experiment orchestration, events, and checkpointing
  - ``kosmic.models``       : Built-in physics models
  - ``kosmic.observables``  : Theoretical & instrument observable pipelines
  - ``kosmic.instruments``  : LISA, PTA, and ground interferometer models
  - ``kosmic.observatories``: Observatory dataset registry
  - ``kosmic.statistics``   : Statistical analysis, intervals, GoF, and PPC
  - ``kosmic.inference``    : PyTorch Simulation-Based Inference (SNPE/SNLE/SNRE)
  - ``kosmic.visualization``: Configuration, runtime, and scientific plotting
"""

from __future__ import annotations

import importlib
from typing import Any

def _resolve_version() -> str:
    try:
        from importlib.metadata import version as _pkg_version
        return _pkg_version("kosmic")
    except Exception:
        from pathlib import Path
        vf = Path(__file__).resolve().parents[2] / "VERSION"
        return vf.read_text(encoding="utf-8").strip() if vf.is_file() else "0.0.0+unknown"

__version__ = _resolve_version()
_SUBMODULES = {
    "_native",
    "backends",
    "dsl",
    "inference",
    "instruments",
    "kodat",
    "models",
    "observables",
    "observatories",
    "runtime",
    "statistics",
    "tools",
    "visualization",
}

_TOP_LEVEL_EXPORTS: dict[str, tuple[str, str]] = {
    # Runtime
    "EventBus": ("runtime", "EventBus"),
    "EventType": ("runtime", "EventType"),
    "Experiment": ("runtime", "Experiment"),
    "RunHandle": ("runtime", "RunHandle"),
    "RunState": ("runtime", "RunState"),
    # Inference
    "ParameterSpace": ("inference", "ParameterSpace"),
    "Prior": ("inference", "Prior"),
    "SBI": ("inference", "SBI"),
    # DSL core primitives
    "Simulation": ("dsl", "Simulation"),
    "Sector": ("dsl", "Sector"),
    "Stage": ("dsl", "Stage"),
    "measurement": ("dsl", "measurement"),
    "open_data": ("dsl", "open_data"),
    "run_measurements": ("dsl", "run_measurements"),
    # Kodat persistence
    "KodatFile": ("kodat", "KodatFile"),
    "KodatGateway": ("kodat", "KodatGateway"),
    "MetadataTree": ("kodat", "MetadataTree"),
}

_KODAT_GATEWAY_REGISTERED = False


def _ensure_kodat_gateway() -> None:
    global _KODAT_GATEWAY_REGISTERED
    if _KODAT_GATEWAY_REGISTERED:
        return
    try:
        dsl_mod = importlib.import_module("kosmic.dsl")
        kodat_mod = importlib.import_module("kosmic.kodat")
        dsl_mod.register_gateway("kodat")(kodat_mod.KodatGateway)
        _KODAT_GATEWAY_REGISTERED = True
    except Exception:
        pass


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = importlib.import_module(f"kosmic.{name}")
        if name in ("dsl", "kodat"):
            _ensure_kodat_gateway()
        globals()[name] = mod
        return mod
    if name in _TOP_LEVEL_EXPORTS:
        sub_name, attr_name = _TOP_LEVEL_EXPORTS[name]
        sub = __getattr__(sub_name)
        val = getattr(sub, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module 'kosmic' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _SUBMODULES | set(_TOP_LEVEL_EXPORTS))


def environment_info() -> dict[str, Any]:
    """Return platform version, native C++20 build info, and backend capabilities."""
    native_mod = __getattr__("_native")
    backends_mod = __getattr__("backends")
    return {
        "kosmic_version": __version__,
        "native_build": native_mod.build_info(),
        "backends": {k: v.__dict__ for k, v in backends_mod.available_backends().items()},
    }
