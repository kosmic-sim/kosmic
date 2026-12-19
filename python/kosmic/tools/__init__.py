"""Unified CLI & build tooling submodule (`kosmic.tools`), re-exporting `kosmic_tools`."""

from __future__ import annotations

from kosmic_tools import __version__  # noqa: F401
from kosmic_tools.bench_cmd import run_bench  # noqa: F401
from kosmic_tools.build_run import BuildResult, build_target, run_target  # noqa: F401
from kosmic_tools.cli import main as cli_main  # noqa: F401
from kosmic_tools.config import (  # noqa: F401
    KosmicInstallation,
    find_project_root,
    load_global_config,
    load_project_config,
    resolve_kosmic,
    save_global_config,
    save_project_config,
)
from kosmic_tools.doctor import run_doctor  # noqa: F401
from kosmic_tools.env_cmd import env_status, init_env  # noqa: F401
from kosmic_tools.init_cmd import run_init  # noqa: F401
from kosmic_tools.inspect_cmd import inspect_kodat  # noqa: F401

__all__ = [
    "__version__",
    "BuildResult",
    "KosmicInstallation",
    "build_target",
    "cli_main",
    "env_status",
    "find_project_root",
    "init_env",
    "inspect_kodat",
    "load_global_config",
    "load_project_config",
    "resolve_kosmic",
    "run_bench",
    "run_doctor",
    "run_init",
    "run_target",
    "save_global_config",
    "save_project_config",
]
