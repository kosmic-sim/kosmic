#define PY_SSIZE_T_CLEAN
#include <Python.h>
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>

#ifdef KOSMIC_WITH_OPENMP
#include <Kosmic/Backends/OpenMP.h>
#endif
#include <Kosmic/Configuration/FieldConfiguration.h>
#include <Kosmic/Configuration/Traversal.h>
#include <Kosmic/Context/SingleProcessContext.h>
#include <Kosmic/Execution/Serial.h>
#include <Kosmic/Lattice/UniformLattice.h>
#include <Kosmic/Operators/FiniteDifference.h>
#include <Kosmic/Operators/StencilGeometry.h>
#include <Kosmic/Spacetime/Geometry.h>
#include <Kosmic/Spacetime/Spacetime.h>
#include <Kosmic/Theory/Conjugate.h>
#include <Kosmic/Theory/Field.h>
#include <Kosmic/Theory/Sector.h>
#include <Kosmic/Utils/CounterRNG.h>
#include <Kosmic/Utils/Gaussian.h>

#include <Kosmic/Stdlib/Diagnostics/EnergyBudgetMapping.h>
#include <Kosmic/Stdlib/Diagnostics/PowerSpectrumMapping.h>
#include <Kosmic/Stdlib/Diagnostics/TopologicalWindingMapping.h>
#include <Kosmic/Stdlib/Gauge/AbelianGaugePrimitives.h>
#include <Kosmic/Stdlib/Gw/PassiveGwStrategy.h>
#include <Kosmic/Stdlib/Operators/CovariantAndVectorOperators.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace kosmic::core;
using namespace kosmic::core::configuration;
using namespace kosmic::core::lattice;
using namespace kosmic::stdlib;
using ST3 = theory::Spacetime<3, theory::MetricSignature::MOSTLY_PLUS>;
using Geom3 = spacetime::EuclideanGeometry<ST3>;
using Lat3 = UniformLattice<Geom3>;
#ifdef KOSMIC_WITH_OPENMP
using namespace kosmic::backends::openmp;
using ActiveBackend3 = OpenMPBackend;
using ActiveContext3 = OpenMPContext<3>;
inline ActiveBackend3 makeActiveBackend(int numThreads) { return makeOpenMPBackend(numThreads); }
inline int activeMaxThreads() { return OpenMPExecution::maxThreads(); }
inline bool activeOpenMPEnabled() { return OpenMPExecution::enabled(); }
#else
using ActiveBackend3 = execution::SerialBackend;
using ActiveContext3 = context::SerialContext<3>;
inline ActiveBackend3 makeActiveBackend(int) { return execution::SerialBackend{}; }
inline int activeMaxThreads() { return 1; }
inline bool activeOpenMPEnabled() { return false; }
#endif

inline Lat3 makePeriodicBox3D(std::array<std::size_t, 3> extents, double boxLength) {
  spacetime::CoordinateDomain<3> dom{};
  for (std::size_t a = 0; a < 3; ++a) {
    dom.lower[a] = 0.0;
    dom.upper[a] = boxLength;
    dom.periodic[a] = true;
  }
  return Lat3(Geom3(dom), extents);
}

static void destroy_host_buffer_capsule(PyObject* cap) {
  auto* ptr = static_cast<execution::HostBuffer<double>*>(PyCapsule_GetPointer(cap, "kosmic.host_buffer_double"));
  delete ptr;
}

static PyObject* wrap_host_buffer_3d(const execution::HostBuffer<double>& buf,
                                     const std::array<std::size_t, 3>& ext) {
  auto* owned_handle = new execution::HostBuffer<double>(buf);
  PyObject* capsule = PyCapsule_New(owned_handle, "kosmic.host_buffer_double", destroy_host_buffer_capsule);
  if (!capsule) {
    delete owned_handle;
    return nullptr;
  }
  npy_intp dims[3] = {
      static_cast<npy_intp>(ext[0]),
      static_cast<npy_intp>(ext[1]),
      static_cast<npy_intp>(ext[2]),
  };
  double* raw_ptr = &((*owned_handle)[0]);
  PyObject* arr = PyArray_SimpleNewFromData(3, dims, NPY_DOUBLE, raw_ptr);
  if (!arr) {
    Py_DECREF(capsule);
    return nullptr;
  }
  if (PyArray_SetBaseObject(reinterpret_cast<PyArrayObject*>(arr), capsule) < 0) {
    Py_DECREF(arr);
    Py_DECREF(capsule);
    return nullptr;
  }
  return arr;
}

static PyObject* vec_to_numpy_1d(const std::vector<double>& v) {
  npy_intp dim = static_cast<npy_intp>(v.size());
  PyObject* arr = PyArray_SimpleNew(1, &dim, NPY_DOUBLE);
  if (!arr) return nullptr;
  if (!v.empty()) {
    std::copy(v.begin(), v.end(), static_cast<double*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(arr))));
  }
  return arr;
}

using PhiF = theory::Field<"phi", LatticePlacement::SITE, double>;
using PiF = theory::Field<"pi", LatticePlacement::SITE, double>;
using ScalarSec = theory::Sector<"scalar", theory::FieldSet<PhiF, PiF>,
                                 theory::ConjugateSet<theory::Conjugate<PhiF, PiF>>>;
using GwUF = theory::Field<"gw_u", LatticePlacement::SITE, gw::SymTensor3>;
using GwPiF = theory::Field<"gw_pi", LatticePlacement::SITE, gw::SymTensor3>;
using GwSec = theory::Sector<"gw", theory::FieldSet<GwUF, GwPiF>,
                             theory::ConjugateSet<theory::Conjugate<GwUF, GwPiF>>>;

using ScalarGwConfig = FieldConfiguration<Lat3, ActiveBackend3, ScalarSec, GwSec>;

struct ScalarRunnerState {
  ActiveContext3 ctx;
  ScalarGwConfig cfg;
  double mass = 0.5;
  double lam = 0.25;
  double gw_prefactor = 1.0;

  ScalarRunnerState(std::array<std::size_t, 3> ext, double boxLength, double m, double l,
                    double dt, std::uint64_t seed, double initAmp, int numThreads)
      : ctx(makeActiveBackend(numThreads)),
        cfg(makeActiveBackend(numThreads), makePeriodicBox3D(ext, boxLength),
            Clock{.t = 0.0, .dt = dt, .a = 1.0, .aDot = 0.0, .step = 0}),
        mass(m),
        lam(l) {
    const auto& lat = cfg.lattice();
    const auto phi = cfg.field<ScalarSec, PhiF>();
    const auto pi = cfg.field<ScalarSec, PiF>();
    const kosmic::utils::CounterRNG rng(seed);
    const auto st = kosmic::utils::streamId("phi");
    forEachElement<LatticePlacement::SITE>(ctx.backend(), lat, [&](GlobalSite s) {
      phi(s) = initAmp * kosmic::utils::standardNormal(rng, s.value, st, 0);
      pi(s) = 0.0;
    });
  }

  void step(std::size_t n_steps) {
    const auto& lat = cfg.lattice();
    const auto sg = kosmic::core::operators::stencilGeometry(lat);
    const auto phi = cfg.field<ScalarSec, PhiF>();
    const auto pi = cfg.field<ScalarSec, PiF>();
    const double dt = cfg.clock.dt;
    const double m2 = mass * mass;
    const double l = lam;
    gw::PassiveGwEvolutionStrategy<ScalarGwConfig, GwSec, GwUF, GwPiF, ScalarSec, PhiF> gw_ev(gw_prefactor, 0.0);

    if (n_steps == 0) return;
    // Fused Leapfrog (DKD): half-drift once at start, full drift (dt) between kicks,
    // half-drift once at end — saves one full 3D memory sweep + OpenMP barrier per step.
    forEachElement<LatticePlacement::SITE>(ctx.backend(), lat, [&](GlobalSite s) {
      phi(s) += 0.5 * dt * pi(s);
    });
    for (std::size_t n = 0; n < n_steps; ++n) {
      forEachSiteSplit<1>(
          ctx.backend(), lat,
          [&](GlobalSite s) {
            const double p = phi(s);
            const double lap = kosmic::core::operators::Laplacian2::applyInterior(lat, sg, phi, s);
            pi(s) += dt * (lap - m2 * p - l * p * p * p);
          },
          [&](GlobalSite s) {
            const double p = phi(s);
            const double lap = kosmic::core::operators::Laplacian2::apply(lat, sg, phi, s);
            pi(s) += dt * (lap - m2 * p - l * p * p * p);
          });
      if (n + 1 < n_steps) {
        forEachElement<LatticePlacement::SITE>(ctx.backend(), lat, [&](GlobalSite s) {
          phi(s) += dt * pi(s);
        });
      } else {
        forEachElement<LatticePlacement::SITE>(ctx.backend(), lat, [&](GlobalSite s) {
          phi(s) += 0.5 * dt * pi(s);
        });
      }
      gw_ev.step(ctx, cfg, dt);
      cfg.clock.t += dt;
      ++cfg.clock.step;
    }
  }
};

using PhiReF = theory::Field<"phi_re", LatticePlacement::SITE, double>;
using PhiImF = theory::Field<"phi_im", LatticePlacement::SITE, double>;
using PiReF = theory::Field<"pi_re", LatticePlacement::SITE, double>;
using PiImF = theory::Field<"pi_im", LatticePlacement::SITE, double>;
using PhiMagF = theory::Field<"phi_mag", LatticePlacement::SITE, double>;
using AxF = theory::Field<"ax", LatticePlacement::SITE, double>;
using AyF = theory::Field<"ay", LatticePlacement::SITE, double>;
using AzF = theory::Field<"az", LatticePlacement::SITE, double>;
using ExF = theory::Field<"ex", LatticePlacement::SITE, double>;
using EyF = theory::Field<"ey", LatticePlacement::SITE, double>;
using EzF = theory::Field<"ez", LatticePlacement::SITE, double>;

using AHMatterSec = theory::Sector<
    "higgs",
    theory::FieldSet<PhiReF, PhiImF, PiReF, PiImF, PhiMagF>,
    theory::ConjugateSet<theory::Conjugate<PhiReF, PiReF>, theory::Conjugate<PhiImF, PiImF>>>;
using AHGaugeSec = theory::Sector<
    "gauge",
    theory::FieldSet<AxF, AyF, AzF, ExF, EyF, EzF>,
    theory::ConjugateSet<theory::Conjugate<AxF, ExF>, theory::Conjugate<AyF, EyF>, theory::Conjugate<AzF, EzF>>>;

using AHConfig = FieldConfiguration<Lat3, ActiveBackend3, AHMatterSec, AHGaugeSec, GwSec>;

struct AbelianHiggsRunnerState {
  ActiveContext3 ctx;
  AHConfig cfg;
  double g_coupling = 1.0;
  double lam = 1.0;
  double vev = 1.0;
  double damping = 0.0;

  AbelianHiggsRunnerState(std::array<std::size_t, 3> ext, double boxLength,
                          double g, double l, double v, double dt, double damp,
                          std::uint64_t seed, int numThreads)
      : ctx(makeActiveBackend(numThreads)),
        cfg(makeActiveBackend(numThreads), makePeriodicBox3D(ext, boxLength),
            Clock{.t = 0.0, .dt = dt, .a = 1.0, .aDot = 0.0, .step = 0}),
        g_coupling(g),
        lam(l),
        vev(v),
        damping(damp) {
    const auto& lat = cfg.lattice();
    const auto pre = cfg.field<AHMatterSec, PhiReF>();
    const auto pim = cfg.field<AHMatterSec, PhiImF>();
    const auto pmag = cfg.field<AHMatterSec, PhiMagF>();
    const kosmic::utils::CounterRNG rng(seed);
    const auto s_re = kosmic::utils::streamId("phi_re");
    const auto s_im = kosmic::utils::streamId("phi_im");
    forEachElement<LatticePlacement::SITE>(ctx.backend(), lat, [&](GlobalSite s) {
      const double x = kosmic::utils::standardNormal(rng, s.value, s_re, 0);
      const double y = kosmic::utils::standardNormal(rng, s.value, s_im, 0);
      const double r = std::hypot(x, y);
      const double scale = (r > 1e-12) ? (vev / r) : vev;
      pre(s) = x * scale;
      pim(s) = y * scale;
      pmag(s) = std::hypot(pre(s), pim(s));
    });
  }

  void step(std::size_t n_steps) {
    const auto& lat = cfg.lattice();
    const auto pre = cfg.field<AHMatterSec, PhiReF>();
    const auto pim = cfg.field<AHMatterSec, PhiImF>();
    const auto pire = cfg.field<AHMatterSec, PiReF>();
    const auto piim = cfg.field<AHMatterSec, PiImF>();
    const auto pmag = cfg.field<AHMatterSec, PhiMagF>();
    const auto ax = cfg.field<AHGaugeSec, AxF>();
    const auto ay = cfg.field<AHGaugeSec, AyF>();
    const auto az = cfg.field<AHGaugeSec, AzF>();
    const auto ex = cfg.field<AHGaugeSec, ExF>();
    const auto ey = cfg.field<AHGaugeSec, EyF>();
    const auto ez = cfg.field<AHGaugeSec, EzF>();

    const double dt = cfg.clock.dt;
    const double g = g_coupling;
    const double l = lam;
    const double v2 = vev * vev;
    const double damp_fac = std::exp(-damping * dt);

    gauge::AbelianElectricDrift<AHConfig, AHGaugeSec, AxF, AyF, AzF, ExF, EyF, EzF> e_drift(1.0);
    gauge::AbelianPlaquetteKick<AHConfig, AHGaugeSec, AxF, AyF, AzF, ExF, EyF, EzF> b_kick(1.0);
    gw::PassiveGwEvolutionStrategy<AHConfig, GwSec, GwUF, GwPiF, AHMatterSec, PhiMagF> gw_ev(1.0, 0.0);

    for (std::size_t n = 0; n < n_steps; ++n) {
      forEachElement<LatticePlacement::SITE>(ctx.backend(), lat, [&](GlobalSite s) {
        pre(s) += 0.5 * dt * pire(s);
        pim(s) += 0.5 * dt * piim(s);
      });
      e_drift.step(ctx, cfg, 0.5 * dt);

      b_kick.step(ctx, cfg, dt);
      forEachElement<LatticePlacement::SITE>(ctx.backend(), lat, [&](GlobalSite s) {
        const auto phi_c = std::complex<double>(pre(s), pim(s));
        const auto axisTerm = [&](const auto& af, std::size_t axis) {
          const double h = lat.spacing(axis);
          const auto sp = lat.neighbour(s, axis, Side::UPPER);
          const auto sm = lat.neighbour(s, axis, Side::LOWER);
          const auto u_fwd = kosmic::stdlib::operators::U1CovariantOperators::linkPhase(g, h, af(s));
          const auto u_bwd = std::conj(kosmic::stdlib::operators::U1CovariantOperators::linkPhase(g, h, af(sm)));
          const auto p_sp = std::complex<double>(pre(sp), pim(sp));
          const auto p_sm = std::complex<double>(pre(sm), pim(sm));
          return (u_fwd * p_sp + u_bwd * p_sm - 2.0 * phi_c) / (h * h);
        };
        const auto cov_lap = axisTerm(ax, 0) + axisTerm(ay, 1) + axisTerm(az, 2);
        const double r2 = std::norm(phi_c);
        const auto dV = l * (r2 - v2) * phi_c;
        const auto force = cov_lap - dV;
        pire(s) = damp_fac * (pire(s) + dt * force.real());
        piim(s) = damp_fac * (piim(s) + dt * force.imag());

        auto linkCurr = [&](const auto& af, std::size_t axis) {
          const double h = lat.spacing(axis);
          const auto sp = lat.neighbour(s, axis, Side::UPPER);
          const auto u = kosmic::stdlib::operators::U1CovariantOperators::linkPhase(g, h, af(s));
          const auto p_sp = std::complex<double>(pre(sp), pim(sp));
          return (2.0 * g / h) * (std::conj(phi_c) * u * p_sp).imag();
        };
        ex(s) = damp_fac * (ex(s) - dt * linkCurr(ax, 0));
        ey(s) = damp_fac * (ey(s) - dt * linkCurr(ay, 1));
        ez(s) = damp_fac * (ez(s) - dt * linkCurr(az, 2));
      });

      forEachElement<LatticePlacement::SITE>(ctx.backend(), lat, [&](GlobalSite s) {
        pre(s) += 0.5 * dt * pire(s);
        pim(s) += 0.5 * dt * piim(s);
        pmag(s) = std::hypot(pre(s), pim(s));
      });
      e_drift.step(ctx, cfg, 0.5 * dt);

      gw_ev.step(ctx, cfg, dt);
      cfg.clock.t += dt;
      ++cfg.clock.step;
    }
  }
};

static void destroy_scalar_runner(PyObject* cap) {
  delete static_cast<ScalarRunnerState*>(PyCapsule_GetPointer(cap, "kosmic.scalar_runner"));
}

static void destroy_ah_runner(PyObject* cap) {
  delete static_cast<AbelianHiggsRunnerState*>(PyCapsule_GetPointer(cap, "kosmic.ah_runner"));
}

static PyObject* py_build_info(PyObject*, PyObject*) {
  PyObject* d = PyDict_New();
#ifdef KOSMIC_WITH_OPENMP
  PyDict_SetItemString(d, "compiler", PyUnicode_FromString("g++ (C++20 + OpenMP)"));
#else
  PyDict_SetItemString(d, "compiler", PyUnicode_FromString("C++20 (Serial)"));
#endif
  PyDict_SetItemString(d, "cpp_standard", PyLong_FromLong(__cplusplus));
  PyDict_SetItemString(d, "core_modules", PyLong_FromLong(15));
  PyDict_SetItemString(d, "stdlib_modules", PyLong_FromLong(13));
  PyDict_SetItemString(d, "openmp_max_threads", PyLong_FromLong(activeMaxThreads()));
  PyObject* backends = PyDict_New();
  PyDict_SetItemString(backends, "serial", Py_True);
  PyDict_SetItemString(backends, "openmp", activeOpenMPEnabled() ? Py_True : Py_False);
#if defined(KOSMIC_WITH_CUDA)
  PyDict_SetItemString(backends, "cuda", Py_True);
#else
  PyDict_SetItemString(backends, "cuda", Py_False);
#endif
#if defined(KOSMIC_WITH_KOKKOS)
  PyDict_SetItemString(backends, "kokkos", Py_True);
#else
  PyDict_SetItemString(backends, "kokkos", Py_False);
#endif
#if defined(KOSMIC_WITH_MPI)
  PyDict_SetItemString(backends, "mpi", Py_True);
#else
  PyDict_SetItemString(backends, "mpi", Py_False);
#endif
  PyDict_SetItemString(d, "backends", backends);
  Py_DECREF(backends);
  return d;
}

static PyObject* py_create_scalar(PyObject*, PyObject* args) {
  Py_ssize_t nx, ny, nz;
  double box_length, mass, lam, dt, init_amp;
  unsigned long long seed;
  int num_threads = 1;
  if (!PyArg_ParseTuple(args, "nnndddddK|i", &nx, &ny, &nz, &box_length, &mass, &lam, &dt, &init_amp, &seed, &num_threads))
    return nullptr;
  try {
    auto* st = new ScalarRunnerState({static_cast<std::size_t>(nx), static_cast<std::size_t>(ny), static_cast<std::size_t>(nz)},
                                     box_length, mass, lam, dt, static_cast<std::uint64_t>(seed), init_amp, num_threads);
    return PyCapsule_New(st, "kosmic.scalar_runner", destroy_scalar_runner);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

static PyObject* py_step_scalar(PyObject*, PyObject* args) {
  PyObject* cap;
  unsigned long long n_steps;
  if (!PyArg_ParseTuple(args, "OK", &cap, &n_steps)) return nullptr;
  auto* st = static_cast<ScalarRunnerState*>(PyCapsule_GetPointer(cap, "kosmic.scalar_runner"));
  if (!st) return nullptr;
  try {
    Py_BEGIN_ALLOW_THREADS
    st->step(static_cast<std::size_t>(n_steps));
    Py_END_ALLOW_THREADS
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
  return Py_BuildValue("{s:d,s:d,s:K}", "t", st->cfg.clock.t, "dt", st->cfg.clock.dt,
                       "step", static_cast<unsigned long long>(st->cfg.clock.step));
}

static PyObject* py_scalar_field_view(PyObject*, PyObject* args) {
  PyObject* cap;
  const char* name;
  if (!PyArg_ParseTuple(args, "Os", &cap, &name)) return nullptr;
  auto* st = static_cast<ScalarRunnerState*>(PyCapsule_GetPointer(cap, "kosmic.scalar_runner"));
  if (!st) return nullptr;
  const auto ext = st->cfg.lattice().extents();
  if (std::string(name) == "phi") {
    return wrap_host_buffer_3d(st->cfg.field<ScalarSec, PhiF>().buffer(), ext);
  } else if (std::string(name) == "pi") {
    return wrap_host_buffer_3d(st->cfg.field<ScalarSec, PiF>().buffer(), ext);
  }
  PyErr_SetString(PyExc_KeyError, "Unknown scalar field (expected 'phi' or 'pi')");
  return nullptr;
}

static PyObject* py_scalar_diagnostics(PyObject*, PyObject* args) {
  PyObject* cap;
  Py_ssize_t n_bins = 8;
  if (!PyArg_ParseTuple(args, "O|n", &cap, &n_bins)) return nullptr;
  auto* st = static_cast<ScalarRunnerState*>(PyCapsule_GetPointer(cap, "kosmic.scalar_runner"));
  if (!st) return nullptr;
  try {
    diagnostics::EnergyBudgetMapping<ScalarGwConfig, ScalarSec, PhiF, ScalarSec, PiF, diagnostics::QuadraticPotential>
        emap(diagnostics::QuadraticPotential{.mass = st->mass});
    diagnostics::PowerSpectrumMapping<ScalarGwConfig, ScalarSec, PhiF>
        pmap(diagnostics::PowerSpectrumConfig{.num_bins = static_cast<std::size_t>(n_bins)});
    gw::GwSpectrumMapping<ScalarGwConfig, GwSec, GwPiF> gmap(static_cast<std::size_t>(n_bins), 1.0, 1.0, 1.0);

    diagnostics::EnergyBudgetResult eb;
    diagnostics::PowerSpectrumResult ps;
    gw::GwSpectrumResult gwr;
    Py_BEGIN_ALLOW_THREADS
    eb = emap.apply(st->ctx, st->cfg);
    ps = pmap.apply(st->ctx, st->cfg);
    gwr = gmap.apply(st->ctx, st->cfg);
    Py_END_ALLOW_THREADS

    PyObject* res = PyDict_New();
    PyDict_SetItemString(res, "t", PyFloat_FromDouble(st->cfg.clock.t));
    PyDict_SetItemString(res, "step", PyLong_FromUnsignedLongLong(st->cfg.clock.step));
    PyDict_SetItemString(res, "kinetic_density", PyFloat_FromDouble(eb.kinetic_density));
    PyDict_SetItemString(res, "gradient_density", PyFloat_FromDouble(eb.gradient_density));
    PyDict_SetItemString(res, "potential_density", PyFloat_FromDouble(eb.potential_density));
    PyDict_SetItemString(res, "total_density", PyFloat_FromDouble(eb.total_density));
    PyDict_SetItemString(res, "equation_of_state", PyFloat_FromDouble(eb.equation_of_state));
    PyDict_SetItemString(res, "field_mean", PyFloat_FromDouble(ps.field_mean));
    PyDict_SetItemString(res, "field_variance", PyFloat_FromDouble(ps.field_variance));
    PyDict_SetItemString(res, "k_bin", vec_to_numpy_1d(ps.k_bin));
    PyDict_SetItemString(res, "power", vec_to_numpy_1d(ps.power));
    PyDict_SetItemString(res, "gw_k_bin", vec_to_numpy_1d(gwr.k_bin));
    PyDict_SetItemString(res, "omega_gw", vec_to_numpy_1d(gwr.omega_gw));
    PyDict_SetItemString(res, "total_gw_energy_density", PyFloat_FromDouble(gwr.total_gw_energy_density));
    return res;
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

static PyObject* py_create_abelian_higgs(PyObject*, PyObject* args) {
  Py_ssize_t nx, ny, nz;
  double box_length, g, lam, vev, dt, damping;
  unsigned long long seed;
  int num_threads = 1;
  if (!PyArg_ParseTuple(args, "nnnddddddK|i", &nx, &ny, &nz, &box_length, &g, &lam, &vev, &dt, &damping, &seed, &num_threads))
    return nullptr;
  try {
    auto* st = new AbelianHiggsRunnerState(
        {static_cast<std::size_t>(nx), static_cast<std::size_t>(ny), static_cast<std::size_t>(nz)},
        box_length, g, lam, vev, dt, damping, static_cast<std::uint64_t>(seed), num_threads);
    return PyCapsule_New(st, "kosmic.ah_runner", destroy_ah_runner);
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_ValueError, e.what());
    return nullptr;
  }
}

static PyObject* py_step_abelian_higgs(PyObject*, PyObject* args) {
  PyObject* cap;
  unsigned long long n_steps;
  if (!PyArg_ParseTuple(args, "OK", &cap, &n_steps)) return nullptr;
  auto* st = static_cast<AbelianHiggsRunnerState*>(PyCapsule_GetPointer(cap, "kosmic.ah_runner"));
  if (!st) return nullptr;
  try {
    Py_BEGIN_ALLOW_THREADS
    st->step(static_cast<std::size_t>(n_steps));
    Py_END_ALLOW_THREADS
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
  return Py_BuildValue("{s:d,s:d,s:K}", "t", st->cfg.clock.t, "dt", st->cfg.clock.dt,
                       "step", static_cast<unsigned long long>(st->cfg.clock.step));
}

static PyObject* py_ah_field_view(PyObject*, PyObject* args) {
  PyObject* cap;
  const char* name;
  if (!PyArg_ParseTuple(args, "Os", &cap, &name)) return nullptr;
  auto* st = static_cast<AbelianHiggsRunnerState*>(PyCapsule_GetPointer(cap, "kosmic.ah_runner"));
  if (!st) return nullptr;
  const auto ext = st->cfg.lattice().extents();
  const std::string key(name);
  if (key == "phi_re") return wrap_host_buffer_3d(st->cfg.field<AHMatterSec, PhiReF>().buffer(), ext);
  if (key == "phi_im") return wrap_host_buffer_3d(st->cfg.field<AHMatterSec, PhiImF>().buffer(), ext);
  if (key == "phi_mag") return wrap_host_buffer_3d(st->cfg.field<AHMatterSec, PhiMagF>().buffer(), ext);
  if (key == "ax") return wrap_host_buffer_3d(st->cfg.field<AHGaugeSec, AxF>().buffer(), ext);
  if (key == "ay") return wrap_host_buffer_3d(st->cfg.field<AHGaugeSec, AyF>().buffer(), ext);
  if (key == "az") return wrap_host_buffer_3d(st->cfg.field<AHGaugeSec, AzF>().buffer(), ext);
  PyErr_SetString(PyExc_KeyError, "Unknown Abelian-Higgs field");
  return nullptr;
}

static PyObject* py_ah_diagnostics(PyObject*, PyObject* args) {
  PyObject* cap;
  Py_ssize_t n_bins = 8;
  if (!PyArg_ParseTuple(args, "O|n", &cap, &n_bins)) return nullptr;
  auto* st = static_cast<AbelianHiggsRunnerState*>(PyCapsule_GetPointer(cap, "kosmic.ah_runner"));
  if (!st) return nullptr;
  try {
    diagnostics::TopologicalWindingMapping<AHConfig, AHMatterSec, PhiReF, AHMatterSec, PhiImF> wmap;
    diagnostics::EnergyBudgetMapping<AHConfig, AHMatterSec, PhiReF, AHMatterSec, PiReF, diagnostics::SymmetryBreakingPotential>
        emap(diagnostics::SymmetryBreakingPotential{.lambda = st->lam, .vev = st->vev});
    diagnostics::PowerSpectrumMapping<AHConfig, AHMatterSec, PhiMagF>
        pmap(diagnostics::PowerSpectrumConfig{.num_bins = static_cast<std::size_t>(n_bins)});
    gw::GwSpectrumMapping<AHConfig, GwSec, GwPiF> gmap(static_cast<std::size_t>(n_bins), 1.0, 1.0, 1.0);
    gauge::AbelianGaussLawConstraint<AHGaugeSec, ExF, EyF, EzF> vac_gauss;

    diagnostics::TopologicalWindingResult wres;
    diagnostics::EnergyBudgetResult eres;
    diagnostics::PowerSpectrumResult pres;
    gw::GwSpectrumResult gres;
    double div_e_rms = 0.0;

    Py_BEGIN_ALLOW_THREADS
    wres = wmap.apply(st->ctx, st->cfg);
    eres = emap.apply(st->ctx, st->cfg);
    pres = pmap.apply(st->ctx, st->cfg);
    gres = gmap.apply(st->ctx, st->cfg);
    div_e_rms = vac_gauss.evaluate(st->ctx, st->cfg);
    Py_END_ALLOW_THREADS

    PyObject* res = PyDict_New();
    PyDict_SetItemString(res, "t", PyFloat_FromDouble(st->cfg.clock.t));
    PyDict_SetItemString(res, "step", PyLong_FromUnsignedLongLong(st->cfg.clock.step));
    PyDict_SetItemString(res, "pierced_plaquettes", PyLong_FromUnsignedLongLong(wres.pierced_plaquettes));
    PyDict_SetItemString(res, "string_length", PyFloat_FromDouble(wres.string_length));
    PyDict_SetItemString(res, "string_length_density", PyFloat_FromDouble(wres.string_length_density));
    PyDict_SetItemString(res, "total_density", PyFloat_FromDouble(eres.total_density));
    PyDict_SetItemString(res, "div_e_rms", PyFloat_FromDouble(div_e_rms));
    PyDict_SetItemString(res, "k_bin", vec_to_numpy_1d(pres.k_bin));
    PyDict_SetItemString(res, "power", vec_to_numpy_1d(pres.power));
    PyDict_SetItemString(res, "gw_k_bin", vec_to_numpy_1d(gres.k_bin));
    PyDict_SetItemString(res, "omega_gw", vec_to_numpy_1d(gres.omega_gw));
    PyDict_SetItemString(res, "total_gw_energy_density", PyFloat_FromDouble(gres.total_gw_energy_density));
    return res;
  } catch (const std::exception& e) {
    PyErr_SetString(PyExc_RuntimeError, e.what());
    return nullptr;
  }
}

static PyMethodDef KosmicNativeMethods[] = {
    {"build_info", py_build_info, METH_NOARGS, "Return native C++20 build and backend capabilities."},
    {"create_scalar", py_create_scalar, METH_VARARGS, "Create native 3D quartic Klein-Gordon + GW runner."},
    {"step_scalar", py_step_scalar, METH_VARARGS, "Advance scalar runner N steps (GIL released)."},
    {"scalar_field_view", py_scalar_field_view, METH_VARARGS, "Zero-copy NumPy view of a scalar field buffer."},
    {"scalar_diagnostics", py_scalar_diagnostics, METH_VARARGS, "Compute native energy, P(k), and GW spectrum."},
    {"create_abelian_higgs", py_create_abelian_higgs, METH_VARARGS, "Create native 3D Abelian-Higgs + GW runner."},
    {"step_abelian_higgs", py_step_abelian_higgs, METH_VARARGS, "Advance Abelian-Higgs runner N steps (GIL released)."},
    {"ah_field_view", py_ah_field_view, METH_VARARGS, "Zero-copy NumPy view of an Abelian-Higgs field buffer."},
    {"ah_diagnostics", py_ah_diagnostics, METH_VARARGS, "Compute native winding, energy, P(k), and GW spectrum."},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef kosmic_native_module = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Native C++20 extension for Kosmic Core, Stdlib, and Backends (OpenMP, zero-copy NumPy, GIL-free stepping).",
    -1,
    KosmicNativeMethods
};

} // namespace

PyMODINIT_FUNC PyInit__native(void) {
  import_array();
  return PyModule_Create(&kosmic_native_module);
}
