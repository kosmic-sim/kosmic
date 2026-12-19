from __future__ import annotations

import copy
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_GLOBAL_CONFIG: dict[str, Any] = {
    "kosmic": {
        "prefix": "",
        "root": "",
    },
    "toolchain": {
        "cxx": "g++",
        "generator": "Ninja",
        "python_installer": "auto",
    },
}


@dataclass(frozen=True)
class KosmicInstallation:
    """Resolved unified Kosmic installation (installed prefix or monorepo root)."""

    mode: str  # "installed" | "monorepo" | "missing"
    prefix: Path | None = None
    monorepo_root: Path | None = None
    include_dir: Path | None = None
    cmake_prefix_dir: Path | None = None
    lib_dir: Path | None = None
    bin_path: Path | None = None
    core_dir: Path | None = None
    stdlib_dir: Path | None = None
    kodat_dir: Path | None = None
    python_dir: Path | None = None
    python_paths: tuple[Path, ...] = ()

    @property
    def is_valid(self) -> bool:
        return self.mode in ("installed", "monorepo")

    def has_hdf5_headers(self) -> bool:
        if self.include_dir and (self.include_dir / "Kodat" / "Hdf5").is_dir():
            return True
        if self.kodat_dir and (self.kodat_dir / "cpp" / "hdf5").is_dir():
            return True
        return False


def global_config_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return base / "kosmic" / "config.json"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_global_config() -> dict[str, Any]:
    path = global_config_path()
    if not path.is_file():
        return copy.deepcopy(DEFAULT_GLOBAL_CONFIG)
    data = json.loads(path.read_text(encoding="utf-8"))
    return _deep_merge(DEFAULT_GLOBAL_CONFIG, data)


def save_global_config(cfg: dict[str, Any]) -> Path:
    path = global_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path


def find_project_root(start: Path | None = None) -> Path | None:
    cur = (start or Path.cwd()).resolve()
    for candidate in (cur, *cur.parents):
        if (candidate / "kosmic.json").is_file():
            return candidate
    return None


def load_project_config(project_root: Path) -> dict[str, Any]:
    return json.loads((project_root / "kosmic.json").read_text(encoding="utf-8"))


def save_project_config(project_root: Path, cfg: dict[str, Any]) -> Path:
    path = project_root / "kosmic.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path


def set_dotted(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = [p for p in dotted_key.split(".") if p]
    if not parts:
        raise ValueError("Config key must not be empty")
    cur: dict[str, Any] = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def get_dotted(cfg: dict[str, Any], dotted_key: str) -> Any:
    cur: Any = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"Unknown config key: {dotted_key}")
        cur = cur[part]
    return cur


def _is_installed_prefix(candidate: Path) -> bool:
    if not candidate.is_dir():
        return False
    has_headers = (candidate / "include" / "Kosmic").is_dir()
    has_cmake = any(
        (candidate / lib_name / "cmake" / "kosmic" / "KosmicConfig.cmake").is_file()
        for lib_name in ("lib", "lib64")
    )
    return has_headers or has_cmake


def _is_monorepo_root(candidate: Path) -> bool:
    return (
        candidate.is_dir()
        and (candidate / "CMakeLists.txt").is_file()
        and (candidate / "cpp" / "core" / "src" / "core").is_dir()
    )


def _find_prefix_libdir(prefix: Path) -> Path | None:
    for lib_name in ("lib", "lib64"):
        d = prefix / lib_name
        if d.is_dir():
            return d
    return None


def _autodetect_prefix() -> Path | None:
    # Installed layout: <prefix>/<lib|lib64>/kosmic/python/kosmic_tools/config.py
    here = Path(__file__).resolve()
    for anc in here.parents:
        if _is_installed_prefix(anc):
            return anc
    # PyPI wheel layout (scikit-build-core): <site-packages>/kosmic/_prefix
    try:
        import kosmic  # type: ignore

        wheel_prefix = Path(kosmic.__file__).resolve().parent / "_prefix"
        if _is_installed_prefix(wheel_prefix):
            return wheel_prefix
    except Exception:
        pass
    return None


def _autodetect_monorepo_root() -> Path | None:
    # Source checkout layout: <root>/tools/kosmic_tools/config.py
    here = Path(__file__).resolve()
    for anc in here.parents:
        if _is_monorepo_root(anc):
            return anc
    cwd = Path.cwd().resolve()
    for anc in (cwd, *cwd.parents):
        if _is_monorepo_root(anc):
            return anc
    return None


def _build_from_prefix(prefix: Path, monorepo_root: Path | None = None) -> KosmicInstallation:
    lib_dir = _find_prefix_libdir(prefix)
    cmake_dir: Path | None = None
    py_paths: list[Path] = []
    if lib_dir:
        cand_cmake = lib_dir / "cmake" / "kosmic"
        if (cand_cmake / "KosmicConfig.cmake").is_file():
            cmake_dir = cand_cmake
        cand_py = lib_dir / "kosmic" / "python"
        if cand_py.is_dir():
            py_paths.append(cand_py)

    include_dir = prefix / "include" if (prefix / "include").is_dir() else None
    bin_cand = prefix / "bin" / "kosmic"
    bin_path = bin_cand if bin_cand.is_file() else None

    core_dir = (monorepo_root / "cpp" / "core") if monorepo_root else None
    stdlib_dir = (monorepo_root / "cpp" / "stdlib") if monorepo_root else None
    kodat_dir = (monorepo_root / "kodat") if monorepo_root else None
    python_dir = (monorepo_root / "python") if monorepo_root else None

    return KosmicInstallation(
        mode="installed",
        prefix=prefix,
        monorepo_root=monorepo_root,
        include_dir=include_dir,
        cmake_prefix_dir=cmake_dir,
        lib_dir=lib_dir,
        bin_path=bin_path,
        core_dir=core_dir if (core_dir and core_dir.is_dir()) else None,
        stdlib_dir=stdlib_dir if (stdlib_dir and stdlib_dir.is_dir()) else None,
        kodat_dir=kodat_dir if (kodat_dir and kodat_dir.is_dir()) else None,
        python_dir=python_dir if (python_dir and python_dir.is_dir()) else None,
        python_paths=tuple(py_paths),
    )


def _build_from_monorepo(root: Path, prefix: Path | None = None) -> KosmicInstallation:
    core_dir = root / "cpp" / "core"
    stdlib_dir = root / "cpp" / "stdlib"
    kodat_dir = root / "kodat"
    python_dir = root / "python"

    py_paths: list[Path] = []
    for p in (python_dir, kodat_dir / "python", root / "tools"):
        if p.is_dir():
            py_paths.append(p)

    # Check if a staged install already exists inside <root>/build/install
    staged = root / "build" / "install"
    effective_prefix = prefix if (prefix and _is_installed_prefix(prefix)) else (staged if _is_installed_prefix(staged) else None)
    lib_dir = _find_prefix_libdir(effective_prefix) if effective_prefix else None
    include_dir = (effective_prefix / "include") if (effective_prefix and (effective_prefix / "include").is_dir()) else None
    cmake_dir = (
        (lib_dir / "cmake" / "kosmic")
        if (lib_dir and (lib_dir / "cmake" / "kosmic" / "KosmicConfig.cmake").is_file())
        else None
    )
    bin_cand = (effective_prefix / "bin" / "kosmic") if effective_prefix else None
    bin_path = bin_cand if (bin_cand and bin_cand.is_file()) else None

    return KosmicInstallation(
        mode="monorepo",
        prefix=effective_prefix,
        monorepo_root=root,
        include_dir=include_dir,
        cmake_prefix_dir=cmake_dir,
        lib_dir=lib_dir,
        bin_path=bin_path,
        core_dir=core_dir if core_dir.is_dir() else None,
        stdlib_dir=stdlib_dir if stdlib_dir.is_dir() else None,
        kodat_dir=kodat_dir if kodat_dir.is_dir() else None,
        python_dir=python_dir if python_dir.is_dir() else None,
        python_paths=tuple(py_paths),
    )


def resolve_kosmic(
    cli_overrides: dict[str, str | None] | None = None,
    project_cfg: dict[str, Any] | None = None,
    global_cfg: dict[str, Any] | None = None,
) -> KosmicInstallation:
    """Resolve the unified Kosmic installation.

    Precedence:
      1. CLI flags (--prefix, --kosmic-root)
      2. Environment variables (KOSMIC_PREFIX, KOSMIC_ROOT)
      3. Project kosmic.json (kosmic.prefix, kosmic.root)
      4. Global ~/.config/kosmic/config.json (kosmic.prefix, kosmic.root)
      5. Auto-detection from installed prefix or monorepo checkout
    """
    gcfg = global_cfg if global_cfg is not None else load_global_config()
    pcfg = project_cfg or {}
    cli = cli_overrides or {}

    raw_prefix = (
        cli.get("prefix")
        or os.environ.get("KOSMIC_PREFIX")
        or (pcfg.get("kosmic") or {}).get("prefix")
        or (gcfg.get("kosmic") or {}).get("prefix")
        or ""
    )
    raw_root = (
        cli.get("kosmic_root")
        or os.environ.get("KOSMIC_ROOT")
        or (pcfg.get("kosmic") or {}).get("root")
        or (gcfg.get("kosmic") or {}).get("root")
        or ""
    )

    prefix_cand = Path(raw_prefix).expanduser().resolve() if raw_prefix else _autodetect_prefix()
    root_cand = Path(raw_root).expanduser().resolve() if raw_root else _autodetect_monorepo_root()

    if prefix_cand and _is_installed_prefix(prefix_cand):
        return _build_from_prefix(prefix_cand, monorepo_root=root_cand if (root_cand and _is_monorepo_root(root_cand)) else None)

    if root_cand and _is_monorepo_root(root_cand):
        return _build_from_monorepo(root_cand, prefix=prefix_cand)

    return KosmicInstallation(mode="missing", prefix=prefix_cand, monorepo_root=root_cand)


def resolve_repos(
    cli_overrides: dict[str, str | None] | None = None,
    project_cfg: dict[str, Any] | None = None,
    global_cfg: dict[str, Any] | None = None,
) -> dict[str, Path | None]:
    """Compatibility helper mapping unified Kosmic installation to component paths."""
    inst = resolve_kosmic(cli_overrides=cli_overrides, project_cfg=project_cfg, global_cfg=global_cfg)
    return {
        "kosmic_root": inst.monorepo_root,
        "kosmic_prefix": inst.prefix,
        "kosmic_core": inst.core_dir,
        "kosmic_stdlib": inst.stdlib_dir,
        "kodat": inst.kodat_dir,
        "kosmic_python": inst.python_dir,
    }


def resolve_project_python(
    project_root: Path | None = None,
    project_cfg: dict[str, Any] | None = None,
) -> Path:
    """Return the project's .venv Python if present, else the current interpreter."""
    if project_root is not None:
        env_rel = ((project_cfg or {}).get("env") or {}).get("path", ".venv")
        venv_dir = (project_root / env_rel).resolve()
        for rel in ("bin/python", "Scripts/python.exe"):
            cand = venv_dir / rel
            if cand.is_file():
                return cand
    return Path(sys.executable)
