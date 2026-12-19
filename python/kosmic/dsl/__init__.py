"""Unified DSL submodule (`kosmic.dsl`), re-exporting `kosmic_dsl`."""

from __future__ import annotations

import kosmic_dsl as _kosmic_dsl
from kosmic_dsl import *  # noqa: F401, F403
from kosmic_dsl import stdlib  # noqa: F401

__all__ = [name for name in dir(_kosmic_dsl) if not name.startswith("_")]
