"""Kosmic Unified Scientific Computing & Cosmology Platform."""

from __future__ import annotations

__version__ = "0.3.0"

from . import _native
from . import backends
from . import inference
from . import instruments
from . import models
from . import observables
from . import observatories
from . import runtime
from . import statistics
from . import visualization
from .inference import ParameterSpace, Prior, SBI
from .runtime import EventBus, EventType, Experiment, RunHandle, RunState


def environment_info() -> dict:
    """Return platform version, native C++20 build info, and backend capabilities."""
    return {
        "kosmic_version": __version__,
        "native_build": _native.build_info(),
        "backends": {k: v.__dict__ for k, v in backends.available_backends().items()},
    }
