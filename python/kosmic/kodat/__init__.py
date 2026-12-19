"""Unified Kodat persistence submodule (`kosmic.kodat`), re-exporting `kodat`."""

from __future__ import annotations

import kodat as _kodat
from kodat import *  # noqa: F401, F403

__all__ = [name for name in dir(_kodat) if not name.startswith("_")]
