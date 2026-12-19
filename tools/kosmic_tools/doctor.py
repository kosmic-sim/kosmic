from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import (
    find_project_root,
    global_config_path,
    load_global_config,
    load_project_config,
    resolve_kosmic,
)


def _check_hdf5_c() -> tuple[bool, str]:
    pc = shutil.which("pkg-config")
    if pc:
        for pkg in ("hdf5", "hdf5-serial"):
            r = subprocess.run([pc, "--modversion", pkg], capture_output=True, text=True)
            if r.returncode == 0:
                return True, f"{pkg} {r.stdout.strip()}"
    for hdr in ("/usr/include/hdf5.h", "/usr/include/hdf5/serial/hdf5.h", "/usr/local/include/hdf5.h"):
        if Path(hdr).is_file():
            return True, hdr
    return False, "not found (install libhdf5-dev / hdf5 for C++ .kodat persistence)"


def _check_openmp() -> tuple[bool, str]:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        return False, "no C++ compiler found"
    r = subprocess.run([cxx, "-fopenmp", "-dM", "-E", "-x", "c++", "-"], input="", capture_output=True, text=True)
    if r.returncode == 0 and "_OPENMP" in r.stdout:
        return True, f"{cxx} -fopenmp"
    return False, f"{cxx} does not support -fopenmp"


def _check_backends() -> dict[str, tuple[bool, str]]:
    omp_ok, omp_detail = _check_openmp()
    mpicxx = shutil.which("mpicxx") or shutil.which("mpic++")
    mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
    nvcc = shutil.which("nvcc")
    kokkos_hdr = next(
        (p for p in ("/usr/include/Kokkos_Core.hpp", "/usr/local/include/Kokkos_Core.hpp") if Path(p).is_file()),
        None,
    )
    return {
        "serial": (True, "built-in C++20"),
        "openmp": (omp_ok, omp_detail),
        "mpi": (bool(mpicxx and mpirun), f"{mpicxx} / {mpirun}" if (mpicxx and mpirun) else "mpicxx/mpirun not found"),
        "cuda": (bool(nvcc), nvcc or "nvcc not found"),
        "kokkos": (bool(kokkos_hdr), kokkos_hdr or "Kokkos_Core.hpp not found in standard include paths"),
    }


def run_doctor(cli_overrides: dict[str, str | None] | None = None) -> dict[str, Any]:
    project_root = find_project_root()
    pcfg = load_project_config(project_root) if project_root else {}
    gcfg = load_global_config()
    inst = resolve_kosmic(cli_overrides=cli_overrides, project_cfg=pcfg, global_cfg=gcfg)

    report: dict[str, Any] = {
        "global_config": str(global_config_path()),
        "project_root": str(project_root) if project_root else None,
        "mode": inst.mode,
        "prefix": str(inst.prefix) if inst.prefix else None,
        "monorepo_root": str(inst.monorepo_root) if inst.monorepo_root else None,
        "tools": {},
        "backends": {},
        "installation": {},
    }

    print("=== Kosmic Platform Doctor ===")
    print(f"Global config : {report['global_config']}")
    print(f"Project root  : {report['project_root'] or '(none in current directory)'}")
    print(f"Active mode   : {inst.mode}\n")

    print("Toolchain:")
    for tool in ("g++", "clang++", "cmake", "ninja", "make", "python3", "uv", "git"):
        path = shutil.which(tool)
        report["tools"][tool] = path
        status = "OK" if path else "MISSING"
        print(f"  [{status:7s}] {tool:10s} {path or ''}")

    h5_ok, h5_detail = _check_hdf5_c()
    report["tools"]["hdf5_c"] = h5_detail if h5_ok else None
    print(f"  [{'OK' if h5_ok else 'WARN':7s}] {'hdf5 (C)':10s} {h5_detail}")

    print("\nExecution Backends:")
    for name, (ok, detail) in _check_backends().items():
        report["backends"][name] = {"available": ok, "detail": detail}
        status = "OK" if ok else "INFO"
        print(f"  [{status:7s}] {name:10s} {detail}")

    print("\nUnified Kosmic Installation:")
    checks: list[tuple[str, Path | None, bool, str]] = [
        ("prefix", inst.prefix, bool(inst.prefix and inst.prefix.is_dir()), "set via KOSMIC_PREFIX or `kosmic config set kosmic.prefix <path>`"),
        ("headers", inst.include_dir, bool(inst.include_dir and (inst.include_dir / "Kosmic").is_dir()), "run `./install.sh` or `./install.fish`"),
        ("cmake_config", inst.cmake_prefix_dir, bool(inst.cmake_prefix_dir and (inst.cmake_prefix_dir / "KosmicConfig.cmake").is_file()), "run `./install.sh` or `./install.fish`"),
        ("cli_binary", inst.bin_path, bool(inst.bin_path and inst.bin_path.is_file()), "installed at <prefix>/bin/kosmic"),
        ("monorepo_root", inst.monorepo_root, bool(inst.monorepo_root and inst.monorepo_root.is_dir()), "set via KOSMIC_ROOT or `kosmic config set kosmic.root <path>`"),
    ]
    for key, path, ok, hint in checks:
        report["installation"][key] = str(path) if ok else None
        status = "OK" if ok else "INFO" if inst.is_valid else "MISSING"
        suffix = "" if ok else f"  ({hint})"
        print(f"  [{status:7s}] {key:14s} {path or ''}{suffix}")

    if inst.lib_dir and inst.lib_dir.is_dir():
        shared_libs = sorted(
            str(p.relative_to(inst.lib_dir))
            for p in inst.lib_dir.rglob("*")
            if p.is_file() and (".so" in p.name or p.suffix in (".dylib", ".dll"))
        )
        report["installation"]["shared_libs"] = shared_libs
        print(f"  [{'OK' if shared_libs else 'INFO':7s}] {'shared_libs':14s} {', '.join(shared_libs) if shared_libs else '(none built yet)'}")

    return report
