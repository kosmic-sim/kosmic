from __future__ import annotations

from pathlib import Path
from typing import Any

SUPPORTED_BACKENDS: tuple[str, ...] = ("serial", "openmp", "mpi", "cuda", "kokkos")


def normalize_backend(backend: str | None) -> str:
    val = (backend or "serial").strip().lower()
    if val not in SUPPORTED_BACKENDS:
        raise ValueError(f"Unsupported backend: {backend!r} (expected one of {', '.join(SUPPORTED_BACKENDS)})")
    return val


def generate_runner_cpp(
    manifest: dict[str, Any],
    *,
    use_hdf5: bool,
    project_name: str,
    author: str,
    git_commit: str,
    manifest_sha256: str,
    backend: str = "serial",
) -> str:
    b = normalize_backend(backend)
    plugin = manifest["plugin_name"]
    dim = int(manifest["spacetime"]["dim"])
    stages = list(manifest.get("stages", ["evolve"]))

    lines = [
        f'#include "{plugin}/Simulation.h"',
        "#include <Kosmic/Execution/Serial.h>",
        "#include <Kosmic/Stage/Logger.h>",
        "#include <Kosmic/Stage/Recorder.h>",
    ]
    if b == "openmp":
        lines.append("#include <Kosmic/Backends/OpenMP.h>")
    elif b == "mpi":
        lines.append("#include <Kosmic/Backends/MpiContext.h>")
        lines.append("#include <Kosmic/Lattice/Decomposition.h>")
    elif b == "cuda":
        lines.append("#include <Kosmic/Backends/Cuda.h>")
    elif b == "kokkos":
        lines.append("#include <Kosmic/Backends/Kokkos.h>")

    if use_hdf5:
        lines.append("#include <Kodat/Adapters/KosmicRecorder.h>")
        lines.append("#include <Kosmic/Serialization/CheckpointPayload.h>")

    lines += [
        "#include <cstdint>",
        "#include <cstdlib>",
        "#include <iostream>",
        "#include <string>",
        "#include <tuple>",
        "",
        "namespace {",
        "struct CliArgs {",
        '  std::string outPath = "run.kodat";',
        '  std::string expId = "exp01";',
        f'  std::string simId = "{plugin}";',
        "  std::uint64_t snapshotEvery = 10;",
        "  int compressionLevel = 4;",
        "  int threads = 0;",
        "  int device = 0;",
        "  unsigned int blockSize = 256;",
        "};",
        "",
        "CliArgs parseArgs(int argc, char** argv) {",
        "  CliArgs a;",
        "  for (int i = 1; i < argc; ++i) {",
        "    const std::string arg = argv[i];",
        '    if (arg == "--out" && i + 1 < argc) a.outPath = argv[++i];',
        '    else if (arg == "--exp" && i + 1 < argc) a.expId = argv[++i];',
        '    else if (arg == "--sim" && i + 1 < argc) a.simId = argv[++i];',
        '    else if (arg == "--snapshot-every" && i + 1 < argc) a.snapshotEvery = std::stoull(argv[++i]);',
        '    else if (arg == "--compression" && i + 1 < argc) a.compressionLevel = std::stoi(argv[++i]);',
        '    else if (arg == "--threads" && i + 1 < argc) a.threads = std::stoi(argv[++i]);',
        '    else if (arg == "--device" && i + 1 < argc) a.device = std::stoi(argv[++i]);',
        '    else if (arg == "--block-size" && i + 1 < argc) a.blockSize = static_cast<unsigned int>(std::stoul(argv[++i]));',
        "  }",
        "  return a;",
        "}",
    ]

    if b == "mpi":
        lines += [
            "",
            "struct MpiGuard {",
            "  MpiGuard(int& argc, char**& argv) { MPI_Init(&argc, &argv); }",
            "  ~MpiGuard() { MPI_Finalize(); }",
            "};",
        ]

    lines += [
        "} // namespace",
        "",
        "int main(int argc, char** argv) {",
        "  const CliArgs args = parseArgs(argc, argv);",
        "  (void)args;",
    ]

    indent = "  "
    if b == "mpi":
        lines.append("  MpiGuard mpiGuard(argc, argv);")
        lines.append("  {")
        indent = "    "
    elif b == "kokkos":
        lines.append("  Kokkos::ScopeGuard kokkosGuard(argc, argv);")
        lines.append("  {")
        indent = "    "

    lines.append(f"{indent}using namespace kosmic::plugins::{plugin};")

    if b == "serial":
        lines += [
            f"{indent}using Backend = kosmic::core::execution::SerialBackend;",
            f"{indent}Backend backend{{}};",
            f"{indent}auto spec = makeSimulationSpec<Backend>();",
            f"{indent}auto req = makeSetupRequest<Backend>(backend);",
            f"{indent}kosmic::core::context::SingleProcessContext<Backend, {dim}> ctx(backend, makeBoundaryPolicies());",
        ]
    elif b == "openmp":
        lines += [
            f"{indent}using Backend = kosmic::backends::openmp::OpenMPBackend;",
            f"{indent}auto backend = kosmic::backends::openmp::makeOpenMPBackend(args.threads);",
            f"{indent}auto spec = makeSimulationSpec<Backend>();",
            f"{indent}auto req = makeSetupRequest<Backend>(backend);",
            f"{indent}kosmic::backends::openmp::OpenMPContext<{dim}> ctx(backend, makeBoundaryPolicies());",
        ]
    elif b == "cuda":
        lines += [
            f"{indent}using Backend = kosmic::backends::cuda::CudaBackend;",
            f"{indent}auto backend = kosmic::backends::cuda::makeCudaBackend(args.device, args.blockSize);",
            f"{indent}auto spec = makeSimulationSpec<Backend>();",
            f"{indent}auto req = makeSetupRequest<Backend>(backend);",
            f"{indent}kosmic::backends::cuda::CudaContext<{dim}> ctx(backend, makeBoundaryPolicies());",
        ]
    elif b == "kokkos":
        lines += [
            f"{indent}using Backend = kosmic::backends::kokkos::KokkosBackend<>;",
            f"{indent}Backend backend{{}};",
            f"{indent}auto spec = makeSimulationSpec<Backend>();",
            f"{indent}auto req = makeSetupRequest<Backend>(backend);",
            f"{indent}kosmic::core::context::SingleProcessContext<Backend, {dim}> ctx(backend, makeBoundaryPolicies());",
        ]
    elif b == "mpi":
        lines += [
            f"{indent}using Backend = kosmic::core::execution::Backend<",
            f"{indent}    kosmic::core::execution::SerialExecution,",
            f"{indent}    kosmic::core::execution::HostMemory,",
            f"{indent}    kosmic::backends::mpi::MpiDistribution>;",
            f"{indent}Backend backend(kosmic::core::execution::SerialExecution{{}},",
            f"{indent}                kosmic::backends::mpi::MpiDistribution{{MPI_COMM_WORLD}});",
            f"{indent}auto spec = makeSimulationSpec<Backend>();",
            f"{indent}auto req = makeSetupRequest<Backend>(backend);",
            f"{indent}auto decomp = kosmic::core::lattice::Decomposition(req.globalLattice, static_cast<std::size_t>(backend.dist.size()));",
            f"{indent}kosmic::backends::mpi::MpiContext<Backend, decltype(req.globalLattice)> ctx(backend, decomp, makeBoundaryPolicies());",
        ]

    lines += [
        f"{indent}auto inits = makeInitializers<Stage0Config<Backend>>();",
        f"{indent}auto setupRes = kosmic::core::setup::initialize<Spec<Backend>>(req, inits, ctx);",
        f"{indent}kosmic::core::simulation::Simulator sim(spec);",
        f"{indent}kosmic::core::stage::NullLogger logger;",
    ]

    if use_hdf5:
        lines += [
            f"{indent}auto kf = kodat::hdf5::KodatFile::create(args.outPath);",
            f'{indent}const std::string simPath = "experiments/" + args.expId + "/simulations/" + args.simId;',
            f"{indent}kodat::schema::MetadataTree simMeta;",
            f'{indent}simMeta.set("kosmic.cli/project", "{project_name}");',
            f'{indent}simMeta.set("kosmic.cli/author", "{author}");',
            f'{indent}simMeta.set("kosmic.cli/backend", "{b}");',
            f'{indent}simMeta.set("kosmic.cli/git_commit", "{git_commit}");',
            f'{indent}simMeta.set("kosmic.cli/manifest_sha256", "{manifest_sha256}");',
            f"{indent}const auto decompMeta = setupRes.decomposition.metadata(setupRes.rank);",
            f"{indent}simMeta.merge(kodat::adapters::kosmic_core::toKodatMetadata(",
            f'{indent}    kosmic::core::serialization::decompositionMetadata(decompMeta)), "kosmic.core/decomposition");',
            f'{indent}kf.writeMetadata(simPath + "/metadata", simMeta);',
        ]
        rec_exprs = []
        for idx, st_name in enumerate(stages):
            rec_exprs.append(
                f'kodat::adapters::kosmic_core::KodatRecorder<{dim}>('
                f'kf, simPath + "/stages/{idx:02d}_{st_name}", {idx}u, "{st_name}", '
                f"decompMeta, args.snapshotEvery, args.compressionLevel)"
            )
        lines.append(f"{indent}auto recorders = std::tuple{{" + ", ".join(rec_exprs) + "};")
    else:
        nulls = ", ".join("kosmic::core::stage::NullRecorder{}" for _ in stages)
        lines.append(f"{indent}auto recorders = std::tuple{{{nulls}}};")

    lines += [
        f"{indent}const auto res = sim.run(ctx, setupRes.configuration, recorders, logger);",
        f'{indent}const char* outcome = (res.outcome == kosmic::core::simulation::SimulationOutcome::COMPLETED) ? "COMPLETED" : "ABORTED";',
        f"{indent}const auto& lastStage = std::get<" + str(len(stages) - 1) + ">(res.stages);",
    ]

    if b == "mpi":
        lines.append(f"{indent}if (backend.dist.rank() == 0) {{")
        lines.append(f'{indent}  std::cout << "outcome=" << outcome << " backend={b}"')
        lines.append(f'{indent}            << " steps=" << (lastStage ? lastStage->steps : 0)')
        lines.append(f'{indent}            << " t=" << (lastStage ? lastStage->finalClock.t : 0.0)')
        lines.append(f'{indent}            << " a=" << (lastStage ? lastStage->finalClock.a : 1.0)')
        lines.append(f'{indent}            << " H=" << (lastStage ? lastStage->finalClock.hubble() : 0.0) << "\\n";')
        lines.append(f"{indent}}}")
    else:
        lines += [
            f'{indent}std::cout << "outcome=" << outcome << " backend={b}"',
            f'{indent}          << " steps=" << (lastStage ? lastStage->steps : 0)',
            f'{indent}          << " t=" << (lastStage ? lastStage->finalClock.t : 0.0)',
            f'{indent}          << " a=" << (lastStage ? lastStage->finalClock.a : 1.0)',
            f'{indent}          << " H=" << (lastStage ? lastStage->finalClock.hubble() : 0.0) << "\\n";',
        ]

    if b in ("mpi", "kokkos"):
        lines.append(f"{indent}const int rc = (res.outcome == kosmic::core::simulation::SimulationOutcome::COMPLETED) ? 0 : 1;")
        lines.append("  }")
        lines.append("  return 0;")
    else:
        lines.append(f"{indent}return (res.outcome == kosmic::core::simulation::SimulationOutcome::COMPLETED) ? 0 : 1;")

    lines += ["}", ""]
    # Clean return code for scoped mpi/kokkos guards:
    out = "\n".join(lines)
    if b in ("mpi", "kokkos"):
        out = out.replace(
            "  const CliArgs args = parseArgs(argc, argv);\n  (void)args;\n",
            "  const CliArgs args = parseArgs(argc, argv);\n  (void)args;\n  int exitCode = 0;\n",
        )
        out = out.replace(
            f"{indent}const int rc = (res.outcome == kosmic::core::simulation::SimulationOutcome::COMPLETED) ? 0 : 1;\n  }}\n  return 0;",
            f"{indent}exitCode = (res.outcome == kosmic::core::simulation::SimulationOutcome::COMPLETED) ? 0 : 1;\n  }}\n  return exitCode;",
        )
    return out


def generate_cmakelists(
    manifest: dict[str, Any],
    *,
    plugin_include_dir: Path,
    install_prefix: Path | None = None,
    monorepo_root: Path | None = None,
    use_hdf5: bool = True,
    backend: str = "serial",
) -> str:
    b = normalize_backend(backend)
    plugin = manifest["plugin_name"]
    langs = "CXX CUDA" if b == "cuda" else "CXX"
    source_file = "main.cu" if b == "cuda" else "main.cc"

    lines = [
        "cmake_minimum_required(VERSION 3.24)",
        f"project(kosmic_runner_{plugin} LANGUAGES {langs})",
        "set(CMAKE_CXX_STANDARD 20)",
        "set(CMAKE_CXX_STANDARD_REQUIRED ON)",
        "set(CMAKE_CXX_EXTENSIONS OFF)",
        "",
    ]

    if install_prefix is not None:
        lines += [
            f'list(PREPEND CMAKE_PREFIX_PATH "{install_prefix.as_posix()}")',
            "find_package(Kosmic REQUIRED)",
        ]
    elif monorepo_root is not None:
        lines += [
            'set(KOSMIC_BUILD_TESTS OFF CACHE BOOL "" FORCE)',
            'set(KOSMIC_BUILD_PYTHON_BINDINGS OFF CACHE BOOL "" FORCE)',
            'set(KOSMIC_INSTALL_CLI OFF CACHE BOOL "" FORCE)',
            f'set(KOSMIC_WITH_HDF5 {"ON" if use_hdf5 else "OFF"} CACHE BOOL "" FORCE)',
            f'set(KOSMIC_WITH_OPENMP {"ON" if b == "openmp" else "OFF"} CACHE BOOL "" FORCE)',
            f'set(KOSMIC_WITH_MPI {"ON" if b == "mpi" else "OFF"} CACHE BOOL "" FORCE)',
            f'set(KOSMIC_WITH_CUDA {"ON" if b == "cuda" else "OFF"} CACHE BOOL "" FORCE)',
            f'set(KOSMIC_WITH_KOKKOS {"ON" if b == "kokkos" else "OFF"} CACHE BOOL "" FORCE)',
            f'add_subdirectory("{monorepo_root.as_posix()}" kosmic_monorepo_build EXCLUDE_FROM_ALL)',
        ]
    else:
        raise ValueError("Either install_prefix or monorepo_root must be provided to generate_cmakelists.")

    lines += [
        "",
        f"add_executable({plugin} {source_file})",
        f'target_include_directories({plugin} PRIVATE "{plugin_include_dir.as_posix()}")',
        f"target_link_libraries({plugin} PRIVATE Kosmic::Core)",
    ]

    backend_target_map = {
        "openmp": "Kosmic::Backends::OpenMP",
        "mpi": "Kosmic::Backends::MPI",
        "cuda": "Kosmic::Backends::CUDA",
        "kokkos": "Kosmic::Backends::Kokkos",
    }
    if b in backend_target_map:
        lines.append(f"target_link_libraries({plugin} PRIVATE {backend_target_map[b]})")

    if b != "cuda":
        lines.append(f"target_compile_options({plugin} PRIVATE -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra)")

    for mod in (manifest.get("required_modules") or {}).get("stdlib", []):
        lines.append(f"target_link_libraries({plugin} PRIVATE {mod})")
    if use_hdf5:
        lines += [
            "if(TARGET kodat::hdf5)",
            f"  target_link_libraries({plugin} PRIVATE kodat::kosmic_adapter kodat::hdf5)",
            "else()",
            "  find_package(HDF5 COMPONENTS C REQUIRED)",
            f"  target_include_directories({plugin} PRIVATE ${{HDF5_INCLUDE_DIRS}})",
            f"  target_link_libraries({plugin} PRIVATE kodat::kosmic_adapter ${{HDF5_LIBRARIES}})",
            "endif()",
        ]
    lines.append("")
    return "\n".join(lines)
