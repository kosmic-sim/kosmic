# Post-Hoc Analysis & Simulation Branching with `kodat`

Because observables are pure functions over stored state, analysis runs post-hoc on `.kodat` HDF5 containers without linking any C++ simulation binary.

## 1. Running `@measurement` Suites via `KodatGateway`

```python
import kodat
import kosmic_dsl as kd

kd.register_gateway("kodat")(kodat.KodatGateway)


@kd.measurement(name="power_spectrum", stride=1, needs=["scalar.phi"])
def power_spectrum(frame: kd.MeasurementFrame) -> dict:
    phi = frame["scalar.phi"]
    k, pk = kd.radial_power_spectrum(phi, frame.box)
    return {
        "step": frame.step,
        "t": frame.clock["t"],
        "mean": float(phi.mean()),
        "variance": float(phi.var()),
        "pk_total": float(pk.sum()),
    }


with kd.open_data("data/run01.kodat") as ds:
    results = kd.run_measurements(ds, [power_spectrum])
```

## 2. Branching a New Simulation from a Committed Checkpoint

`kodat` records explicit lineage metadata whenever a researcher branches an experiment (e.g., testing a different coupling $\lambda$ starting from step 500):

```python
with kodat.KodatFile.open("data/run01.kodat", mode="r+") as kf:
    exp = kf.experiment("exp01")
    branch = exp.branch_simulation(
        new_sim_id="run01_high_lambda",
        parent_sim_id="run01",
        parent_checkpoint_id="ckpt_000500",
        branch_step=500,
        metadata=kodat.MetadataTree().set("user/notes", "Doubled quartic coupling at step 500"),
    )
```

Running `kosmic inspect data/run01.kodat` will then display the full parent $\to$ child lineage alongside committed checkpoints.
