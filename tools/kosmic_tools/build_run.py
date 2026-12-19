from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    KosmicInstallation,
    find_project_root,
    load_global_config,
    load_project_config,
    resolve_kosmic,
    resolve_project_python,
)
from .runner_gen import generate_cmakelists, generate_runner_cpp, normalize_backend


@dataclass(frozen=True)
class BuildResult:
    plugin_name: str
    binary_path: Path
    manifest: dict[str, Any]
    cached: bool
    use_hdf5: bool
    backend: str = "serial"


def _sha256_tree(plugin_dir: Path, extra_salt: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(extra_salt, sort_keys=True).encode("utf-8"))
    for p in sorted(plugin_dir.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(plugin_dir)).encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()


def _git_commit_or_unknown(root: Path | None) -> str:
    git_bin = shutil.which("git")
    if not git_bin or root is None or not (root / ".git").exists():
        return "unknown"
    res = subprocess.run([git_bin, "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _lower_python_dsl(
    py_file: Path,
    gen_root: Path,
    py_bin: Path,
    python_paths: tuple[Path, ...],
) -> Path:
    gen_root.mkdir(parents=True, exist_ok=True)
    script = (
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        "src = Path(sys.argv[1]).resolve()\n"
        "out_root = Path(sys.argv[2]).resolve()\n"
        "spec = importlib.util.spec_from_file_location('kosmic_user_model', src)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "if not hasattr(mod, 'build_simulation'):\n"
        "    raise SystemExit(f'{src} must define a build_simulation() function')\n"
        "sim = mod.build_simulation()\n"
        "out_dir = out_root / sim.name\n"
        "sim.emit_headers(out_dir)\n"
        "print(str(out_dir))\n"
    )
    env = os.environ.copy()
    if python_paths:
        existing = env.get("PYTHONPATH", "")
        prefix_str = os.pathsep.join(str(p) for p in python_paths)
        env["PYTHONPATH"] = prefix_str + (os.pathsep + existing if existing else "")
    res = subprocess.run([str(py_bin), "-c", script, str(py_file), str(gen_root)], env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"DSL lowering failed for {py_file}:\n{res.stderr}\n{res.stdout}")
    return Path(res.stdout.strip().splitlines()[-1])


def _pkg_config_flags(pkg: str) -> tuple[list[str], list[str]] | None:
    pc = shutil.which("pkg-config")
    if not pc:
        return None
    c = subprocess.run([pc, "--cflags", pkg], capture_output=True, text=True)
    l = subprocess.run([pc, "--libs", pkg], capture_output=True, text=True)
    if c.returncode != 0 or l.returncode != 0:
        return None
    return (c.stdout.split(), l.stdout.split())


def _collect_include_dirs(
    plugin_dir: Path,
    inst: KosmicInstallation,
    use_hdf5: bool,
    backend: str,
) -> list[Path]:
    incs: list[Path] = [plugin_dir / "include"]
    if inst.include_dir and inst.include_dir.is_dir():
        incs.append(inst.include_dir)
    else:
        if inst.core_dir and (inst.core_dir / "src/core").is_dir():
            incs.extend(sorted((inst.core_dir / "src/core").glob("*/include")))
        if inst.stdlib_dir and inst.stdlib_dir.is_dir():
            incs.extend(sorted(inst.stdlib_dir.glob("*/include")))
        if backend != "serial" and inst.monorepo_root:
            b_inc = inst.monorepo_root / "cpp" / "backends" / backend / "include"
            if b_inc.is_dir():
                incs.append(b_inc)
        if use_hdf5 and inst.kodat_dir:
            incs.append(inst.kodat_dir / "cpp/schema/include")
            incs.append(inst.kodat_dir / "cpp/hdf5/include")
            incs.append(inst.kodat_dir / "cpp/adapters/kosmic/include")
    return [p for p in incs if p.is_dir()]


def build_target(
    target: str | None = None,
    *,
    force: bool = False,
    no_hdf5: bool = False,
    debug: bool = False,
    direct: bool = False,
    backend: str | None = None,
    cli_overrides: dict[str, str | None] | None = None,
) -> BuildResult:
    project_root = find_project_root()
    pcfg = load_project_config(project_root) if project_root else {}
    gcfg = load_global_config()
    inst = resolve_kosmic(cli_overrides=cli_overrides, project_cfg=pcfg, global_cfg=gcfg)

    resolved_backend = normalize_backend(backend or (pcfg.get("simulation") or {}).get("backend", "serial"))

    if not inst.is_valid:
        raise FileNotFoundError(
            "Kosmic installation or monorepo root not found. "
            "Run `./install.sh` (or `./install.fish`), set KOSMIC_PREFIX / KOSMIC_ROOT, "
            "or run `kosmic config set kosmic.prefix <path>` / `kosmic config set kosmic.root <path>`."
        )

    use_hdf5 = not no_hdf5
    if use_hdf5 and not inst.has_hdf5_headers():
        raise FileNotFoundError(
            "Kodat HDF5 headers not found in the active Kosmic installation (required unless --no-hdf5 is passed). "
            "Rebuild with HDF5 enabled or pass --no-hdf5."
        )

    work_root = project_root or Path.cwd().resolve()
    kosmic_cache = work_root / ".kosmic"

    if target is None:
        entry = (pcfg.get("simulation") or {}).get("entry")
        if not entry or project_root is None:
            raise ValueError("No target specified and no kosmic.json found in current directory.")
        target_path = (project_root / entry).resolve()
    else:
        target_path = Path(target).expanduser().resolve()

    if target_path.is_file() and target_path.suffix == ".py":
        py_bin = resolve_project_python(project_root, pcfg)
        plugin_dir = _lower_python_dsl(target_path, kosmic_cache / "generated", py_bin, inst.python_paths)
    elif target_path.is_dir() and (target_path / "kosmic_plugin.json").is_file():
        plugin_dir = target_path
    else:
        raise FileNotFoundError(f"Target must be a .py DSL file or a directory with kosmic_plugin.json: {target_path}")

    manifest = json.loads((plugin_dir / "kosmic_plugin.json").read_text(encoding="utf-8"))
    plugin_name = manifest["plugin_name"]

    cxx = (gcfg.get("toolchain") or {}).get("cxx", "g++")
    build_type = "Debug" if debug else "Release"
    cmake_bin = None if direct else shutil.which("cmake")

    fp = _sha256_tree(
        plugin_dir,
        {
            "use_hdf5": use_hdf5,
            "build_type": build_type,
            "cxx": cxx,
            "cmake": bool(cmake_bin),
            "backend": resolved_backend,
            "mode": inst.mode,
            "prefix": str(inst.prefix or ""),
            "root": str(inst.monorepo_root or ""),
        },
    )

    build_key = f"{plugin_name}_{resolved_backend}"
    build_dir = kosmic_cache / "build" / build_key
    bin_dir = kosmic_cache / "bin"
    bin_path = bin_dir / build_key
    fp_path = build_dir / "build.fingerprint.json"

    if not force and bin_path.is_file() and fp_path.is_file():
        prev = json.loads(fp_path.read_text(encoding="utf-8"))
        if prev.get("fingerprint") == fp:
            return BuildResult(plugin_name, bin_path, manifest, cached=True, use_hdf5=use_hdf5, backend=resolved_backend)

    build_dir.mkdir(parents=True, exist_ok=True)
    bin_dir.mkdir(parents=True, exist_ok=True)

    proj_info = pcfg.get("project") or {}
    runner_cpp = generate_runner_cpp(
        manifest,
        use_hdf5=use_hdf5,
        project_name=proj_info.get("name", plugin_name),
        author=proj_info.get("author", ""),
        git_commit=_git_commit_or_unknown(project_root),
        manifest_sha256=fp[:16],
        backend=resolved_backend,
    )
    source_name = "main.cu" if resolved_backend == "cuda" else "main.cc"
    main_cc = build_dir / source_name
    main_cc.write_text(runner_cpp, encoding="utf-8")

    use_installed_cmake = inst.cmake_prefix_dir is not None and inst.prefix is not None
    cmake_txt = generate_cmakelists(
        manifest,
        plugin_include_dir=plugin_dir / "include",
        install_prefix=inst.prefix if use_installed_cmake else None,
        monorepo_root=None if use_installed_cmake else inst.monorepo_root,
        use_hdf5=use_hdf5,
        backend=resolved_backend,
    )
    (build_dir / "CMakeLists.txt").write_text(cmake_txt, encoding="utf-8")

    if cmake_bin:
        gen = (gcfg.get("toolchain") or {}).get("generator", "Ninja")
        cmake_out = build_dir / "cmake-build"
        cfg_cmd = [cmake_bin, "-S", str(build_dir), "-B", str(cmake_out), f"-DCMAKE_BUILD_TYPE={build_type}"]
        if gen == "Ninja" and shutil.which("ninja"):
            cfg_cmd += ["-G", "Ninja"]
        subprocess.run(cfg_cmd, check=True)
        subprocess.run([cmake_bin, "--build", str(cmake_out), "-j"], check=True)
        shutil.copy2(cmake_out / plugin_name, bin_path)
    else:
        if resolved_backend in ("cuda", "kokkos"):
            raise RuntimeError(
                f"Backend '{resolved_backend}' requires CMake (install cmake or omit --direct)."
            )
        if resolved_backend == "mpi":
            cxx_bin = shutil.which("mpicxx") or shutil.which("mpic++")
            if not cxx_bin:
                raise FileNotFoundError("MPI C++ compiler wrapper (mpicxx / mpic++) not found on PATH.")
        else:
            cxx_bin = shutil.which(cxx) or shutil.which("g++") or shutil.which("clang++")
            if not cxx_bin:
                raise FileNotFoundError(f"C++20 compiler not found (looked for {cxx}, g++, clang++)")

        incs = _collect_include_dirs(plugin_dir, inst, use_hdf5, resolved_backend)
        opt_flags = ["-g", "-O0"] if debug else ["-O2"]
        backend_flags: list[str] = []
        if resolved_backend == "openmp":
            backend_flags = ["-fopenmp", "-DKOSMIC_WITH_OPENMP=1"]
        elif resolved_backend == "mpi":
            backend_flags = ["-DKOSMIC_WITH_MPI=1"]

        cmd = [
            cxx_bin,
            "-std=c++20",
            *opt_flags,
            *backend_flags,
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            *[f"-I{d}" for d in incs],
            str(main_cc),
            "-o",
            str(bin_path),
        ]
        if inst.lib_dir and (inst.lib_dir / "libkosmic.so").exists():
            cmd += [f"-L{inst.lib_dir}", f"-Wl,-rpath,{inst.lib_dir}", "-lkosmic"]
        if use_hdf5:
            h5 = _pkg_config_flags("hdf5") or _pkg_config_flags("hdf5-serial")
            if h5:
                cmd = cmd[:-2] + h5[0] + cmd[-2:] + h5[1]
            else:
                cmd.append("-lhdf5")
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C++20 compilation failed:\n{res.stderr}")

    fp_path.write_text(
        json.dumps({"fingerprint": fp, "plugin": plugin_name, "backend": resolved_backend}, indent=2) + "\n",
        encoding="utf-8",
    )
    return BuildResult(plugin_name, bin_path, manifest, cached=False, use_hdf5=use_hdf5, backend=resolved_backend)


def run_target(
    target: str | None = None,
    *,
    out: str | None = None,
    exp: str | None = None,
    sim: str | None = None,
    snapshot_every: int | None = None,
    no_build: bool = False,
    no_hdf5: bool = False,
    direct: bool = False,
    backend: str | None = None,
    threads: int | None = None,
    ranks: int | None = None,
    device: int | None = None,
    block_size: int | None = None,
    cli_overrides: dict[str, str | None] | None = None,
) -> subprocess.CompletedProcess[str]:
    project_root = find_project_root()
    pcfg = load_project_config(project_root) if project_root else {}
    resolved_backend = normalize_backend(backend or (pcfg.get("simulation") or {}).get("backend", "serial"))

    if no_build:
        if not target:
            raise ValueError("--no-build requires specifying the target or binary name")
        work_root = project_root or Path.cwd().resolve()
        bin_path = work_root / ".kosmic" / "bin" / f"{Path(target).stem}_{resolved_backend}"
        if not bin_path.is_file():
            raise FileNotFoundError(f"Pre-built binary not found: {bin_path}")
        plugin_name = Path(target).stem
    else:
        br = build_target(
            target,
            no_hdf5=no_hdf5,
            direct=direct,
            backend=resolved_backend,
            cli_overrides=cli_overrides,
        )
        bin_path = br.binary_path
        plugin_name = br.plugin_name
        resolved_backend = br.backend
        status = "cached" if br.cached else "compiled"
        print(f"[build] {plugin_name} [{resolved_backend}] ({status}) -> {bin_path}")

    out_dir = Path((pcfg.get("persistence") or {}).get("output_dir", "data"))
    if project_root and not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_path = Path(out) if out else (out_dir / f"{plugin_name}.kodat")
    if not no_hdf5:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    exp_id = exp or (pcfg.get("project") or {}).get("experiment_id", "exp01")
    sim_id = sim or plugin_name
    snap = snapshot_every if snapshot_every is not None else (pcfg.get("persistence") or {}).get("snapshot_every", 10)

    cmd = [
        str(bin_path),
        "--out", str(out_path),
        "--exp", str(exp_id),
        "--sim", str(sim_id),
        "--snapshot-every", str(snap),
    ]
    if threads is not None:
        cmd += ["--threads", str(threads)]
    if device is not None:
        cmd += ["--device", str(device)]
    if block_size is not None:
        cmd += ["--block-size", str(block_size)]

    if resolved_backend == "mpi" and (ranks is None or ranks > 1):
        mpi_launcher = shutil.which("mpirun") or shutil.which("mpiexec")
        if not mpi_launcher:
            raise FileNotFoundError("MPI launcher (mpirun / mpiexec) not found on PATH.")
        np_val = ranks if ranks is not None else 2
        cmd = [mpi_launcher, "-np", str(np_val), *cmd]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="")
    if res.returncode != 0:
        raise RuntimeError(f"Simulation exited with code {res.returncode}")
    if not no_hdf5 and out_path.is_file():
        print(f"[kodat] wrote {out_path} ({out_path.stat().st_size} bytes)")
    return res
