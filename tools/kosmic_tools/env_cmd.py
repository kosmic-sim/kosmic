from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import (
    find_project_root,
    load_global_config,
    load_project_config,
    resolve_kosmic,
    resolve_project_python,
)


def _venv_python(venv_dir: Path) -> Path:
    for rel in ("bin/python", "Scripts/python.exe"):
        cand = venv_dir / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find python executable inside {venv_dir}")


def _venv_site_packages(py_bin: Path) -> Path:
    res = subprocess.run(
        [str(py_bin), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(res.stdout.strip())


def init_env(
    project_root: Path | None = None,
    *,
    venv_path: str | None = None,
    extras: list[str] | None = None,
    editable: bool = True,
    skip_packages: bool = False,
    cli_overrides: dict[str, str | None] | None = None,
) -> Path:
    root = project_root or find_project_root() or Path.cwd().resolve()
    pcfg = load_project_config(root) if (root / "kosmic.json").is_file() else {}
    gcfg = load_global_config()
    inst = resolve_kosmic(cli_overrides=cli_overrides, project_cfg=pcfg, global_cfg=gcfg)

    rel_venv = venv_path or ((pcfg.get("env") or {}).get("path", ".venv"))
    venv_dir = (root / rel_venv).resolve()

    installer_pref = (gcfg.get("toolchain") or {}).get("python_installer", "auto")
    uv_bin = shutil.which("uv") if installer_pref in ("auto", "uv") else None

    print(f"Creating Python virtual environment at {venv_dir} ...")
    if uv_bin:
        subprocess.run([uv_bin, "venv", str(venv_dir)], check=True)
    else:
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

    py_bin = _venv_python(venv_dir)

    if not skip_packages:
        pkgs = list((pcfg.get("env") or {}).get("packages", ["numpy", "scipy", "matplotlib", "h5py"]))
        if extras and "jupyter" in extras:
            for j in ("jupyterlab", "ipykernel"):
                if j not in pkgs:
                    pkgs.append(j)

        def _pip_install(args: list[str]) -> None:
            if uv_bin:
                cmd = [uv_bin, "pip", "install", "--python", str(py_bin), *args]
            else:
                cmd = [str(py_bin), "-m", "pip", "install", *args]
            subprocess.run(cmd, check=True)

        if pkgs:
            print(f"Installing numerical stack: {', '.join(pkgs)}")
            _pip_install(pkgs)

        if inst.monorepo_root and (inst.monorepo_root / "pyproject.toml").is_file():
            flag = ["-e", str(inst.monorepo_root)] if editable else [str(inst.monorepo_root)]
            print(f"Installing unified kosmic-platform from {inst.monorepo_root} ...")
            _pip_install(["--no-deps", *flag])
        elif inst.python_paths:
            site_dir = _venv_site_packages(py_bin)
            pth_file = site_dir / "kosmic_platform.pth"
            pth_file.write_text("\n".join(str(p) for p in inst.python_paths) + "\n", encoding="utf-8")
            print(f"Linked installed Kosmic Python modules via {pth_file}")
        else:
            print(
                "[WARN] Kosmic installation/monorepo not found; "
                "set it via `kosmic config set kosmic.prefix <path>` or `kosmic config set kosmic.root <path>`."
            )

        check_code = (
            "import importlib, json\n"
            "mods = ['numpy', 'h5py', 'kodat', 'kosmic_dsl', 'kosmic']\n"
            "out = {}\n"
            "for m in mods:\n"
            "    try:\n"
            "        mod = importlib.import_module(m)\n"
            "        out[m] = getattr(mod, '__version__', 'ok')\n"
            "    except Exception as e:\n"
            "        out[m] = f'MISSING ({e})'\n"
            "print(json.dumps(out))\n"
        )
        res = subprocess.run([str(py_bin), "-c", check_code], capture_output=True, text=True)
        if res.returncode == 0:
            info = json.loads(res.stdout.strip())
            print("Environment verification:")
            for k, v in info.items():
                print(f"  - {k:12s}: {v}")

    print(f"Ready. Activate with: source {venv_dir}/bin/activate")
    return venv_dir


def env_status(project_root: Path | None = None) -> dict[str, Any]:
    root = project_root or find_project_root()
    pcfg = load_project_config(root) if (root and (root / "kosmic.json").is_file()) else {}
    py_bin = resolve_project_python(root, pcfg)

    probe = (
        "import importlib, json, sys\n"
        "mods = ['kosmic', 'kosmic_dsl', 'kodat', 'numpy', 'scipy', 'matplotlib', 'h5py']\n"
        "res = {'python': sys.executable, 'version': sys.version.split()[0], 'packages': {}}\n"
        "for m in mods:\n"
        "    try:\n"
        "        mod = importlib.import_module(m)\n"
        "        res['packages'][m] = {'version': getattr(mod, '__version__', 'installed'), 'file': getattr(mod, '__file__', '')}\n"
        "    except Exception:\n"
        "        res['packages'][m] = None\n"
        "print(json.dumps(res))\n"
    )
    out = subprocess.run([str(py_bin), "-c", probe], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip())
