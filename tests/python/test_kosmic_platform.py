from __future__ import annotations

import asyncio
import csv
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "kodat" / "python"))

import kosmic as ks


class TestNativeAndRuntime(unittest.TestCase):
    def test_environment_and_backends(self):
        env = ks.environment_info()
        self.assertEqual(env["native_build"]["core_modules"], 15)
        self.assertEqual(env["native_build"]["stdlib_modules"], 13)
        self.assertTrue(env["backends"]["serial"]["available"])
        self.assertFalse(env["backends"]["cuda"]["available"])


    def test_openmp_backend_matches_serial_bit_exact(self):
        env = ks.environment_info()
        self.assertTrue(env["backends"]["openmp"]["available"])
        self.assertIn("mpi", env["backends"])
        self.assertFalse(env["backends"]["mpi"]["available"])

        exp_s = ks.Experiment("s_run", ks.models.AbelianHiggsTheory(), backend=ks.backends.Serial()).configure(
            grid=(8, 8, 8), box_length=8.0, dt=0.05, steps=10, seed=42, diagnostic_every=10
        )
        exp_o = ks.Experiment("o_run", ks.models.AbelianHiggsTheory(), backend=ks.backends.OpenMP(num_threads=4)).configure(
            grid=(8, 8, 8), box_length=8.0, dt=0.05, steps=10, seed=42, diagnostic_every=10
        )
        rs = exp_s.run()
        ro = exp_o.run()
        np.testing.assert_array_equal(rs.field("phi_re"), ro.field("phi_re"))
        np.testing.assert_array_equal(rs.field("phi_im"), ro.field("phi_im"))
        np.testing.assert_array_equal(rs.field("ax"), ro.field("ax"))

    def test_zero_copy_numpy_and_lifetime(self):
        exp = ks.Experiment("zc_test", ks.models.ScalarFieldTheory()).configure(grid=(8, 8, 8), steps=4, diagnostic_every=4)
        run = exp.run()
        v1 = run.field("phi")
        v2 = run.field("phi")
        self.assertEqual(v1.__array_interface__["data"][0], v2.__array_interface__["data"][0])
        self.assertEqual(v1.shape, (8, 8, 8))
        # Mutating view updates underlying native buffer
        orig = float(v1[0, 0, 0])
        v1[0, 0, 0] = orig + 1.25
        self.assertAlmostEqual(float(v2[0, 0, 0]), orig + 1.25)
        # Lifetime safety: drop RunHandle and verify array remains readable
        arr_copy = v1.copy()
        del run, v2
        np.testing.assert_array_equal(v1, arr_copy)

    def test_validation_and_planning_without_execution(self):
        exp_bad = ks.Experiment("bad_cfl", ks.models.ScalarFieldTheory()).configure(grid=(8, 8, 8), box_length=8.0, dt=1.5)
        rep = exp_bad.validate()
        self.assertFalse(rep.valid)
        self.assertTrue(any(e.code == "CFL_VIOLATION" for e in rep.errors))

        exp_cuda = ks.Experiment("no_cuda", ks.models.ScalarFieldTheory(), backend=ks.backends.CUDA())
        rep_cuda = exp_cuda.validate()
        self.assertFalse(rep_cuda.valid)
        self.assertTrue(any(e.code == "BACKEND_UNAVAILABLE" for e in rep_cuda.errors))

        exp_ok = ks.Experiment("ok_plan", ks.models.AbelianHiggsTheory()).configure(grid=(8, 8, 8), box_length=8.0, dt=0.05)
        plan = exp_ok.plan()
        self.assertEqual(plan.total_lattice_sites, 512)
        self.assertGreater(plan.estimated_memory_bytes, 0)

    def test_async_submit_and_kodat_checkpointing(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                arch = Path(tmp) / "async_run.kodat"
                exp = ks.Experiment("async_ah", ks.models.AbelianHiggsTheory()).configure(
                    grid=(8, 8, 8), box_length=8.0, dt=0.05, steps=10, diagnostic_every=5, checkpoint_every=5
                )
                handle = exp.submit(archive_path=arch)
                await handle.wait()
                self.assertEqual(handle.status, ks.RunState.COMPLETED)
                self.assertEqual(handle.checkpoints, ["ckpt_000005", "ckpt_000010"])
                self.assertEqual(handle.store.list_checkpoints(), ["ckpt_000005", "ckpt_000010"])
        asyncio.run(_run())


class TestObservablesDetectorsObservatories(unittest.TestCase):
    def test_theoretical_vs_instrument_observable_and_detectors(self):
        exp = ks.Experiment("obs_ah", ks.models.AbelianHiggsTheory()).configure(grid=(8, 8, 8), box_length=8.0, dt=0.05, steps=10, diagnostic_every=5)
        run = exp.run()
        gw_emit = ks.observables.GravitationalWaveSpectrumTransform().apply(run)
        self.assertEqual(gw_emit.product_level, "theoretical")
        gw_today = ks.observables.CosmologicalPropagationTransform(f_pivot_hz=2e-3, amplitude_scale=1e-4).apply(gw_emit)
        self.assertEqual(gw_today.product_level, "theoretical")
        self.assertEqual(len(gw_today.provenance.transforms), 2)

        lisa = ks.instruments.LISAInstrument()
        pta = ks.instruments.PTAInstrument()
        et = ks.instruments.GroundInterferometerInstrument("ET-D")
        for det in (lisa, pta, et):
            sc = det.sensitivity_curve(50)
            self.assertTrue(np.all(np.isfinite(sc.omega_sensitivity_h2)))
            self.assertTrue(np.all(sc.omega_sensitivity_h2 > 0))

        lisa_obs = lisa.observe(gw_today, add_noise=True, seed=11)
        self.assertEqual(lisa_obs.product_level, "instrument")
        ll = lisa_obs.gaussian_log_likelihood(lisa_obs.signal)
        self.assertTrue(np.isfinite(ll))

    def test_observatory_registry_and_csv_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "mock_pta.csv"
            with p.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frequency_hz", "omega_gw_h2", "sigma"])
                w.writerow([1e-8, 1e-9, 2e-10])
                w.writerow([2e-8, 1.2e-9, 2e-10])
            ds = ks.observatories.load_spectrum_csv(
                p, dataset_id="mock_pta_v1", observatory="NANOGrav", domain="pulsar_timing",
                kind=ks.observatories.DatasetKind.MOCK, version="mock-1"
            )
            reg = ks.observatories.DatasetRegistry()
            reg.register(ds)
            self.assertEqual(reg.list(kind=ks.observatories.DatasetKind.MOCK), ["mock_pta_v1"])
            self.assertEqual(reg.list(kind=ks.observatories.DatasetKind.REAL), [])
            self.assertIsNotNone(ds.sha256)


class TestStatisticsAndSBI(unittest.TestCase):
    def test_statistics_suite(self):
        rng = np.random.default_rng(0)
        s = rng.normal(2.0, 0.5, size=2000)
        desc = ks.statistics.descriptive_stats(s)
        self.assertAlmostEqual(desc["mean"], 2.0, delta=0.05)
        lo_e, hi_e = ks.statistics.credible_interval(s, 0.68, "eti")
        lo_h, hi_h = ks.statistics.credible_interval(s, 0.68, "hdi")
        self.assertLess(lo_e, 2.0); self.assertGreater(hi_e, 2.0)
        self.assertLess(lo_h, 2.0); self.assertGreater(hi_h, 2.0)

        obs = np.array([1.0, 2.0, 3.0])
        pred = np.array([1.05, 1.95, 3.02])
        sig = np.array([0.1, 0.1, 0.1])
        gof = ks.statistics.goodness_of_fit(obs, pred, sig, n_params=1)
        self.assertLess(gof.metrics["reduced_chi2"], 2.0)

        mc = ks.statistics.model_comparison(-10.0, 2, -25.0, 4, n_data=20, name_a="good", name_b="bad")
        self.assertEqual(mc.metrics["preferred"], "good")

    def test_sbi_snpe_snle_snre_parameter_recovery(self):
        # Fast Gaussian linear simulator: x = [2*a + b, a - b] + noise
        rng_sim = np.random.default_rng(123)
        def sim(p: dict[str, float]) -> np.ndarray:
            return np.array([2.0 * p["a"] + p["b"], p["a"] - p["b"]]) + rng_sim.normal(0.0, 0.1, size=2)

        truth = {"a": 1.2, "b": -0.4}
        x_obs = np.array([2.0 * truth["a"] + truth["b"], truth["a"] - truth["b"]])
        priors = {"a": ks.Prior.uniform(-2.0, 3.0), "b": ks.Prior.uniform(-2.0, 2.0)}

        for method in ("SNPE", "SNLE", "SNRE"):
            with tempfile.TemporaryDirectory() as tmp:
                sbi = ks.inference.SBI(simulator=sim, parameters=priors, observations=x_obs, method=method, seed=42, cache_dir=tmp)
                res = sbi.run(n_simulations=240, n_posterior_samples=600, epochs=90)
                summ = res.summary()
                self.assertAlmostEqual(summ["a"].mean, truth["a"], delta=0.35, msg=f"{method} failed to recover a")
                self.assertAlmostEqual(summ["b"].mean, truth["b"], delta=0.35, msg=f"{method} failed to recover b")
                if method == "SNPE":
                    sbc = res.simulation_based_calibration(n_sbc_trials=15, n_posterior_draws=80)
                    self.assertIn("a", sbc.metrics["ks_pvalues"])


if __name__ == "__main__":
    unittest.main()
