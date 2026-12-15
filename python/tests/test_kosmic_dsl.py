import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import kosmic_dsl as kd


class TestKosmicDslV2(unittest.TestCase):
    def test_quartic_kg_and_laplacian4(self):
        sim = (
            kd.Simulation("kg_lap4")
            .spacetime(dim=3)
            .periodic_box(length=16.0, extents=(16, 16, 16))
            .add_sector(kd.Sector("s").add_field("phi", "SITE").add_field("pi", "SITE").add_conjugate("phi", "pi"))
            .add_stage(
                kd.Stage("evolve")
                .evolver(
                    kd.Yoshida4Evolver(
                        kd.HamiltonianLaw()
                        .add_drift("s", "phi", lambda ctx: ctx.field("s", "pi").at(ctx.site))
                        .add_kick("s", "pi", lambda ctx: ctx.field("s", "phi").laplacian4(ctx.site))
                    )
                )
                .timestep(kd.FixedTimestep(0.01))
                .limit(kd.StepLimit(5))
            )
        )
        vs = sim.validate()
        self.assertEqual(vs.required_ghost_width, 2)
        files = kd.generate_headers(sim)
        self.assertIn("Laplacian4::apply", files["include/kg_lap4/Laws.h"])
        self.assertIn("Star<2>", files["include/kg_lap4/Laws.h"])

    def test_self_consistent_flrw_and_global_footprint(self):
        sim = (
            kd.Simulation("sc_flrw")
            .spacetime(dim=1)
            .periodic_box(length=4.0, extents=(8,))
            .add_sector(kd.Sector("bg").add_homogeneous("a").add_homogeneous("aDot").add_param("H0", 1.0))
            .add_background(kd.SelfConsistentBackground("bg", "a", "aDot"))
            .add_stage(
                kd.Stage("evolve")
                .evolver(
                    kd.RK4Evolver(
                        kd.RateLaw()
                        .add_rate("bg", "a", lambda ctx: ctx.field("bg", "aDot").value())
                        .add_rate("bg", "aDot", lambda ctx: -(ctx.param("bg", "H0") ** 2) / (ctx.field("bg", "a").value() ** 3))
                    )
                )
                .timestep(kd.FixedTimestep(0.01))
                .limit(kd.StepLimit(10))
            )
        )
        files = kd.generate_headers(sim)
        self.assertIn("SelfConsistentBackground", files["include/sc_flrw/Simulation.h"])
        self.assertIn("LatticePlacement::HOMOGENEOUS", files["include/sc_flrw/Theory.h"])

    def test_stdlib_fixed_flrw_background(self):
        sim = (
            kd.Simulation("stdlib_flrw")
            .spacetime(dim=3)
            .periodic_box(length=8.0, extents=(8, 8, 8))
            .add_sector(kd.Sector("s").add_field("phi", "SITE").add_field("pi", "SITE").add_conjugate("phi", "pi"))
            .add_background(kd.stdlib.fixed_flrw_background(mode="radiation", a0=1.0, h0=0.5, time_coord="CONFORMAL"))
            .add_stage(
                kd.Stage("evolve")
                .evolver(
                    kd.LeapfrogEvolver(
                        kd.HamiltonianLaw()
                        .add_drift("s", "phi", lambda ctx: ctx.field("s", "pi").at(ctx.site))
                        .add_kick("s", "pi", lambda ctx: ctx.field("s", "phi").laplacian(ctx.site))
                    )
                )
                .timestep(kd.FixedTimestep(0.01))
                .limit(kd.StepLimit(5))
            )
        )
        files = kd.generate_headers(sim)
        manifest = json.loads(files["kosmic_plugin.json"])
        self.assertIn("Kosmic::Stdlib::Background", manifest["required_modules"]["stdlib"])
        self.assertIn("FixedFlrwBackground::radiation", files["include/stdlib_flrw/Laws.h"])

    def test_gateway_and_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            step_dir = root / "step_000000"
            step_dir.mkdir()
            np.save(step_dir / "scalar.phi.npy", np.random.default_rng(0).normal(size=(8, 8, 8)))
            (root / "manifest.json").write_text(
                json.dumps({"box": [8.0, 8.0, 8.0], "snapshots": [{"step": 0, "clock": {"t": 0.0, "a": 1.0}}]}),
                encoding="utf-8",
            )
            @kd.measurement(name="stats", stride=1, needs=["scalar.phi"])
            def stats(frame: kd.MeasurementFrame) -> dict:
                phi = frame["scalar.phi"]
                k, pk = kd.radial_power_spectrum(phi, frame.box)
                return {"t": frame.clock["t"], "mean": float(phi.mean()), "k_len": len(k), "pk_sum": float(pk.sum())}
            with kd.open_data(root) as ds:
                res = kd.run_measurements(ds, [stats])
            self.assertEqual(len(res["stats"]), 1)


if __name__ == "__main__":
    unittest.main()
