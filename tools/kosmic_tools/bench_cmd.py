from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from .config import (
    find_project_root,
    load_global_config,
    load_project_config,
    resolve_kosmic,
)

_BENCH_CPP = r"""
#include <Kosmic/Backends/OpenMP.h>
#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Operators/FiniteDifference.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Stdlib/Math/Fft.h>
#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>
#include <Kosmic/Utils/CounterRNG.h>
#include <Kosmic/Utils/Gaussian.h>

#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace kosmic::core;
using namespace kosmic::core::configuration;
using namespace kosmic::core::lattice;
using namespace kosmic::backends::openmp;

using ST3 = theory::Spacetime<3, theory::MetricSignature::MOSTLY_PLUS>;
using Geom3 = spacetime::EuclideanGeometry<ST3>;
using Lat3 = UniformLattice<Geom3>;
using PhiF = theory::Field<"phi", LatticePlacement::SITE, double>;
using PiF = theory::Field<"pi", LatticePlacement::SITE, double>;
using ScalarSec = theory::Sector<"scalar", theory::FieldSet<PhiF, PiF>,
                                 theory::ConjugateSet<theory::Conjugate<PhiF, PiF>>>;

static Lat3 makeBox(std::size_t n) {
  spacetime::CoordinateDomain<3> dom{};
  for (std::size_t a = 0; a < 3; ++a) {
    dom.lower[a] = 0.0;
    dom.upper[a] = static_cast<double>(n) * 0.5;
    dom.periodic[a] = true;
  }
  return Lat3(Geom3(dom), {n, n, n});
}

template <typename Backend>
static void initFields(const Backend& backend, FieldConfiguration<Lat3, Backend, ScalarSec>& cfg) {
  const auto& lat = cfg.lattice();
  const auto phi = cfg.template field<ScalarSec, PhiF>();
  const auto pi = cfg.template field<ScalarSec, PiF>();
  const kosmic::utils::CounterRNG rng(42);
  const auto st = kosmic::utils::streamId("phi");
  forEachElement<LatticePlacement::SITE>(backend, lat, [&](GlobalSite s) {
    phi(s) = 0.01 * kosmic::utils::standardNormal(rng, s.value, st, 0);
    pi(s) = 0.0;
  });
}

template <typename Backend>
static double runUnfusedGeneric(const Backend& backend,
                                FieldConfiguration<Lat3, Backend, ScalarSec>& cfg,
                                std::size_t steps) {
  const auto& lat = cfg.lattice();
  const auto sg = operators::stencilGeometry(lat);
  const auto phi = cfg.template field<ScalarSec, PhiF>();
  const auto pi = cfg.template field<ScalarSec, PiF>();
  const double dt = 0.01, m2 = 0.25, lam = 0.25;

  const auto t0 = std::chrono::steady_clock::now();
  for (std::size_t n = 0; n < steps; ++n) {
    forEachElement<LatticePlacement::SITE>(backend, lat, [&](GlobalSite s) {
      phi(s) += 0.5 * dt * pi(s);
    });
    forEachElement<LatticePlacement::SITE>(backend, lat, [&](GlobalSite s) {
      const double p = phi(s);
      const double lap = operators::Laplacian2::apply(lat, sg, phi, s);
      pi(s) += dt * (lap - m2 * p - lam * p * p * p);
    });
    forEachElement<LatticePlacement::SITE>(backend, lat, [&](GlobalSite s) {
      phi(s) += 0.5 * dt * pi(s);
    });
  }
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(t1 - t0).count();
}

template <typename Backend>
static double runFusedInterior(const Backend& backend,
                               FieldConfiguration<Lat3, Backend, ScalarSec>& cfg,
                               std::size_t steps) {
  const auto& lat = cfg.lattice();
  const auto sg = operators::stencilGeometry(lat);
  const auto phi = cfg.template field<ScalarSec, PhiF>();
  const auto pi = cfg.template field<ScalarSec, PiF>();
  const double dt = 0.01, m2 = 0.25, lam = 0.25;

  const auto t0 = std::chrono::steady_clock::now();
  if (steps > 0) {
    forEachElement<LatticePlacement::SITE>(backend, lat, [&](GlobalSite s) {
      phi(s) += 0.5 * dt * pi(s);
    });
    for (std::size_t n = 0; n < steps; ++n) {
      forEachSiteSplit<1>(
          backend, lat,
          [&](GlobalSite s) {
            const double p = phi(s);
            const double lap = operators::Laplacian2::applyInterior(lat, sg, phi, s);
            pi(s) += dt * (lap - m2 * p - lam * p * p * p);
          },
          [&](GlobalSite s) {
            const double p = phi(s);
            const double lap = operators::Laplacian2::apply(lat, sg, phi, s);
            pi(s) += dt * (lap - m2 * p - lam * p * p * p);
          });
      if (n + 1 < steps) {
        forEachElement<LatticePlacement::SITE>(backend, lat, [&](GlobalSite s) {
          phi(s) += dt * pi(s);
        });
      } else {
        forEachElement<LatticePlacement::SITE>(backend, lat, [&](GlobalSite s) {
          phi(s) += 0.5 * dt * pi(s);
        });
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(t1 - t0).count();
}

int main(int argc, char** argv) {
  std::size_t n = 64;
  std::size_t steps = 20;
  int threads = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--grid" && i + 1 < argc) n = std::stoull(argv[++i]);
    else if (a == "--steps" && i + 1 < argc) steps = std::stoull(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
  }

  const Lat3 lat = makeBox(n);
  const std::size_t sites = lat.validSiteCount();
  const double totalUpdates = static_cast<double>(sites) * static_cast<double>(steps);
  // Effective DRAM traffic per fused step: ~40 bytes/site (read phi+pi, write pi, read/write phi).
  const double bytesPerStep = 40.0 * static_cast<double>(sites);

  execution::SerialBackend serial{};
  FieldConfiguration<Lat3, execution::SerialBackend, ScalarSec> cfgRef(serial, lat, Clock{});
  FieldConfiguration<Lat3, execution::SerialBackend, ScalarSec> cfgOpt(serial, lat, Clock{});
  initFields(serial, cfgRef);
  initFields(serial, cfgOpt);

  const double tSerialGeneric = runUnfusedGeneric(serial, cfgRef, steps);
  const double tSerialOpt = runFusedInterior(serial, cfgOpt, steps);

  const auto phiRef = cfgRef.field<ScalarSec, PhiF>();
  const auto phiOpt = cfgOpt.field<ScalarSec, PhiF>();
  double maxDiffSerial = 0.0;
  for (std::size_t i = 0; i < sites; ++i) {
    maxDiffSerial = std::max(maxDiffSerial, std::abs(phiRef(GlobalSite{i}) - phiOpt(GlobalSite{i})));
  }

  auto omp = makeOpenMPBackend(threads);
  FieldConfiguration<Lat3, OpenMPBackend, ScalarSec> cfgOmp(omp, lat, Clock{});
  initFields(omp, cfgOmp);
  const double tOmpOpt = runFusedInterior(omp, cfgOmp, steps);

  const auto phiOmp = cfgOmp.field<ScalarSec, PhiF>();
  double maxDiffOmp = 0.0;
  for (std::size_t i = 0; i < sites; ++i) {
    maxDiffOmp = std::max(maxDiffOmp, std::abs(phiOpt(GlobalSite{i}) - phiOmp(GlobalSite{i})));
  }

  // 3D FFT microbenchmark (warm cache + timed run)
  std::vector<std::complex<double>> fftBuf(sites);
  for (std::size_t i = 0; i < sites; ++i) fftBuf[i] = {phiOpt(GlobalSite{i}), 0.0};
  kosmic::stdlib::math::fft::fft3dInPlace(fftBuf, {n, n, n}, false);  // warmup
  const auto ft0 = std::chrono::steady_clock::now();
  kosmic::stdlib::math::fft::fft3dInPlace(fftBuf, {n, n, n}, false);
  const auto ft1 = std::chrono::steady_clock::now();
  const double tFftMs = std::chrono::duration<double, std::milli>(ft1 - ft0).count();

  std::cout << std::fixed << std::setprecision(6)
            << "{"
            << "\"grid\":" << n << ","
            << "\"sites\":" << sites << ","
            << "\"steps\":" << steps << ","
            << "\"omp_threads\":" << omp.exec.numThreads() << ","
            << "\"serial_generic_mlups\":" << (totalUpdates / tSerialGeneric / 1e6) << ","
            << "\"serial_opt_mlups\":" << (totalUpdates / tSerialOpt / 1e6) << ","
            << "\"omp_opt_mlups\":" << (totalUpdates / tOmpOpt / 1e6) << ","
            << "\"omp_opt_gbps\":" << (bytesPerStep * static_cast<double>(steps) / tOmpOpt / 1e9) << ","
            << "\"opt_speedup_serial\":" << (tSerialGeneric / tSerialOpt) << ","
            << "\"total_speedup_omp\":" << (tSerialGeneric / tOmpOpt) << ","
            << "\"max_diff_opt_vs_generic\":" << std::scientific << maxDiffSerial << ","
            << "\"max_diff_omp_vs_serial\":" << maxDiffOmp << ","
            << "\"fft3d_ms\":" << std::fixed << tFftMs
            << "}\n";
  return 0;
}
"""


def run_bench(
    *,
    grid: int = 64,
    steps: int = 20,
    threads: int = 0,
    as_json: bool = False,
    cli_overrides: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    project_root = find_project_root()
    pcfg = load_project_config(project_root) if project_root else {}
    gcfg = load_global_config()
    inst = resolve_kosmic(cli_overrides=cli_overrides, project_cfg=pcfg, global_cfg=gcfg)

    if not inst.is_valid:
        raise FileNotFoundError(
            "Kosmic installation or monorepo root not found. "
            "Set KOSMIC_PREFIX / KOSMIC_ROOT or run from the Kosmic monorepo."
        )

    cxx = (gcfg.get("toolchain") or {}).get("cxx", "g++")
    cxx_bin = shutil.which(cxx) or shutil.which("g++") or shutil.which("clang++")
    if not cxx_bin:
        raise FileNotFoundError("C++20 compiler not found.")

    incs: list[Path] = []
    if inst.include_dir and inst.include_dir.is_dir():
        incs.append(inst.include_dir)
    else:
        if inst.core_dir:
            incs.extend(sorted((inst.core_dir / "src/core").glob("*/include")))
        if inst.stdlib_dir:
            incs.extend(sorted(inst.stdlib_dir.glob("*/include")))
        if inst.monorepo_root:
            omp_inc = inst.monorepo_root / "cpp/backends/openmp/include"
            if omp_inc.is_dir():
                incs.append(omp_inc)

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "kosmic_bench.cc"
        exe = Path(tmp) / "kosmic_bench"
        src.write_text(_BENCH_CPP, encoding="utf-8")

        cmd = [
            cxx_bin,
            "-std=c++20",
            "-O2",
            "-fopenmp",
            "-fno-fast-math",
            "-ffp-contract=off",
            *[f"-I{d}" for d in incs],
            str(src),
            "-o",
            str(exe),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            raise RuntimeError(f"Benchmark compilation failed:\n{comp.stderr}")

        run_cmd = [str(exe), "--grid", str(grid), "--steps", str(steps)]
        if threads > 0:
            run_cmd += ["--threads", str(threads)]
        res = subprocess.run(run_cmd, capture_output=True, text=True, check=True)
        data: dict[str, Any] = json.loads(res.stdout.strip())

    if as_json:
        print(json.dumps(data, indent=2))
        return data

    print(f"=== Kosmic 3D Stencil & FFT Benchmark ({data['grid']}^3, {data['steps']} steps) ===")
    print(f"  Serial (generic/unfused) : {data['serial_generic_mlups']:8.2f} MLUPS")
    print(f"  Serial (interior/fused)  : {data['serial_opt_mlups']:8.2f} MLUPS  ({data['opt_speedup_serial']:.2f}x vs generic)")
    print(f"  OpenMP ({data['omp_threads']} threads, opt) : {data['omp_opt_mlups']:8.2f} MLUPS  ({data['total_speedup_omp']:.2f}x total, ~{data['omp_opt_gbps']:.2f} GB/s)")
    print(f"  Parity (opt vs generic)  : max |dphi| = {data['max_diff_opt_vs_generic']:.3e}")
    print(f"  Parity (omp vs serial)   : max |dphi| = {data['max_diff_omp_vs_serial']:.3e}")
    print(f"  3D FFT ({data['grid']}^3 complex)   : {data['fft3d_ms']:8.2f} ms")
    return data
