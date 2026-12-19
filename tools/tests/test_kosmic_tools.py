import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kosmic_tools import cli
from kosmic_tools.config import (
    get_dotted,
    load_global_config,
    resolve_kosmic,
    save_global_config,
    set_dotted,
)
from kosmic_tools.init_cmd import run_init
from kosmic_tools.runner_gen import SUPPORTED_BACKENDS, generate_cmakelists, generate_runner_cpp


class TestKosmicTools(unittest.TestCase):
    def test_global_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp}):
                cfg = load_global_config()
                set_dotted(cfg, "kosmic.prefix", "/opt/kosmic")
                set_dotted(cfg, "kosmic.root", "/src/kosmic")
                save_global_config(cfg)
                reloaded = load_global_config()
                self.assertEqual(get_dotted(reloaded, "kosmic.prefix"), "/opt/kosmic")
                self.assertEqual(get_dotted(reloaded, "kosmic.root"), "/src/kosmic")

    def test_autodetect_monorepo_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(
                os.environ,
                {"XDG_CONFIG_HOME": tmp},
                clear=False,
            ):
                os.environ.pop("KOSMIC_PREFIX", None)
                os.environ.pop("KOSMIC_ROOT", None)
                inst = resolve_kosmic()
                self.assertEqual(inst.mode, "monorepo")
                self.assertIsNotNone(inst.monorepo_root)
                self.assertIsNotNone(inst.core_dir)
                self.assertIsNotNone(inst.stdlib_dir)
                self.assertIsNotNone(inst.kodat_dir)
                self.assertIsNotNone(inst.python_dir)

    def test_resolve_installed_prefix_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "stage"
            (prefix / "include" / "Kosmic").mkdir(parents=True)
            (prefix / "include" / "Kodat" / "Hdf5").mkdir(parents=True)
            (prefix / "lib" / "cmake" / "kosmic").mkdir(parents=True)
            (prefix / "lib" / "cmake" / "kosmic" / "KosmicConfig.cmake").write_text("# cfg\n", encoding="utf-8")
            (prefix / "lib" / "kosmic" / "python").mkdir(parents=True)
            (prefix / "bin").mkdir(parents=True)
            (prefix / "bin" / "kosmic").write_text("#!/usr/bin/env python3\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp, "KOSMIC_PREFIX": str(prefix)}):
                inst = resolve_kosmic()
                self.assertEqual(inst.mode, "installed")
                self.assertEqual(inst.prefix, prefix.resolve())
                self.assertTrue(inst.has_hdf5_headers())
                self.assertEqual(inst.cmake_prefix_dir, (prefix / "lib" / "cmake" / "kosmic").resolve())
                self.assertIn((prefix / "lib" / "kosmic" / "python").resolve(), inst.python_paths)

    def test_generate_cmakelists_installed_and_monorepo(self):
        manifest = {
            "plugin_name": "scalar_test",
            "spacetime": {"dim": 3},
            "required_modules": {"stdlib": ["Kosmic::Stdlib::Evolvers"]},
        }
        installed_cmake = generate_cmakelists(
            manifest,
            plugin_include_dir=Path("/tmp/plugin/include"),
            install_prefix=Path("/opt/kosmic"),
            use_hdf5=True,
            backend="openmp",
        )
        self.assertIn('list(PREPEND CMAKE_PREFIX_PATH "/opt/kosmic")', installed_cmake)
        self.assertIn("find_package(Kosmic REQUIRED)", installed_cmake)
        self.assertIn("target_link_libraries(scalar_test PRIVATE Kosmic::Backends::OpenMP)", installed_cmake)
        self.assertIn("target_link_libraries(scalar_test PRIVATE Kosmic::Stdlib::Evolvers)", installed_cmake)
        self.assertIn("target_link_libraries(scalar_test PRIVATE kodat::kosmic_adapter kodat::hdf5)", installed_cmake)

        mono_cmake = generate_cmakelists(
            manifest,
            plugin_include_dir=Path("/tmp/plugin/include"),
            monorepo_root=Path("/src/kosmic"),
            use_hdf5=False,
            backend="cuda",
        )
        self.assertIn("LANGUAGES CXX CUDA", mono_cmake)
        self.assertIn("add_executable(scalar_test main.cu)", mono_cmake)
        self.assertIn('set(KOSMIC_WITH_CUDA ON CACHE BOOL "" FORCE)', mono_cmake)
        self.assertIn("target_link_libraries(scalar_test PRIVATE Kosmic::Backends::CUDA)", mono_cmake)

    def test_generate_runner_cpp_all_backends(self):
        manifest = {"plugin_name": "demo_sim", "spacetime": {"dim": 3}, "stages": ["evolve"]}
        expected_tokens = {
            "serial": "SerialBackend",
            "openmp": "makeOpenMPBackend",
            "mpi": "MpiContext",
            "cuda": "makeCudaBackend",
            "kokkos": "Kokkos::ScopeGuard",
        }
        for backend in SUPPORTED_BACKENDS:
            src = generate_runner_cpp(
                manifest,
                use_hdf5=False,
                project_name="demo",
                author="Amir",
                git_commit="abc123",
                manifest_sha256="deadbeef",
                backend=backend,
            )
            self.assertIn(expected_tokens[backend], src, f"Missing token for backend {backend}")

    def test_init_scaffolds_research_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "abelian_study"
            run_init(
                str(proj),
                non_interactive=True,
                name="Abelian Study",
                author="Amir",
                template="scalar-3d",
                backend="openmp",
                init_git=False,
                with_env=False,
            )
            self.assertTrue((proj / "kosmic.json").is_file())
            self.assertTrue((proj / "simulations/model.py").is_file())
            self.assertTrue((proj / "analysis/measurements.py").is_file())
            self.assertTrue((proj / ".gitignore").is_file())
            cfg = json.loads((proj / "kosmic.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["project"]["name"], "Abelian Study")
            self.assertEqual(cfg["simulation"]["dimension"], 3)
            self.assertEqual(cfg["simulation"]["backend"], "openmp")
            self.assertIn("import kosmic", (proj / "simulations/model.py").read_text(encoding="utf-8"))

    def test_cli_doctor_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp}):
                self.assertEqual(cli.main(["config", "set", "toolchain.cxx", "g++"]), 0)
                self.assertEqual(cli.main(["config", "show"]), 0)
                self.assertEqual(cli.main(["doctor"]), 0)

    def test_unified_kosmic_python_import(self):
        import kosmic

        self.assertTrue(hasattr(kosmic, "dsl"))
        self.assertTrue(hasattr(kosmic, "kodat"))
        self.assertTrue(hasattr(kosmic, "tools"))
        self.assertIs(kosmic.Simulation, kosmic.dsl.Simulation)
        self.assertIs(kosmic.KodatFile, kosmic.kodat.KodatFile)
        self.assertIs(kosmic.KodatGateway, kosmic.kodat.KodatGateway)


if __name__ == "__main__":
    unittest.main()
