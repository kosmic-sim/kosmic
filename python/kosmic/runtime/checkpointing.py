from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Ensure monorepo kodat/python is importable
_KODAT_PY = Path(__file__).resolve().parents[4] / "kodat" / "python"
if _KODAT_PY.is_dir() and str(_KODAT_PY) not in sys.path:
    sys.path.insert(0, str(_KODAT_PY))

import kodat  # noqa: E402
from .. import _native  # noqa: E402


class KodatExperimentStore:
    """Reproducible experiment & checkpoint persistence backed by Kodat (KODAT-SPEC-001)."""

    def __init__(self, path: str | Path, experiment_id: str, simulation_id: str) -> None:
        self.path = Path(path)
        self.experiment_id = experiment_id
        self.simulation_id = simulation_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def initialize(self, config_dict: dict[str, Any], plan_dict: dict[str, Any]) -> None:
        binfo = _native.build_info()
        with kodat.KodatFile.create(self.path) as kf:
            exp = kf.create_experiment(
                self.experiment_id,
                metadata=kodat.MetadataTree().set("user/experiment_name", self.experiment_id),
            )
            sim_meta = (
                kodat.MetadataTree()
                .set("kosmic.runtime/config_json", json.dumps(config_dict, sort_keys=True))
                .set("kosmic.runtime/plan_json", json.dumps(plan_dict, sort_keys=True))
                .set("kosmic.build/compiler", str(binfo["compiler"]))
                .set("kosmic.build/cpp_standard", int(binfo["cpp_standard"]))
                .set("kosmic.core/decomposition/domainLower", [0.0, 0.0, 0.0])
                .set(
                    "kosmic.core/decomposition/domainUpper",
                    [float(config_dict["box_length"])] * 3,
                )
            )
            sim = exp.create_simulation(self.simulation_id, metadata=sim_meta)
            sim.create_stage(0, "evolve")

    def save_checkpoint(
        self,
        ckpt_id: str,
        step: int,
        clock: dict[str, float],
        fields: dict[tuple[str, str], np.ndarray],
        extra_meta: dict[str, Any] | None = None,
    ) -> str:
        with kodat.KodatFile.open(self.path, mode="r+") as kf:
            st = kf.experiment(self.experiment_id).simulation(self.simulation_id).stage("00_evolve")
            meta = kodat.MetadataTree()
            if extra_meta:
                for k, v in extra_meta.items():
                    meta.set(f"user/{k}", v)
            with st.begin_checkpoint(ckpt_id, step=step, clock=clock, metadata=meta) as ck:
                for (sec, fld), arr in fields.items():
                    ck.write_field(sec, fld, arr)
        return ckpt_id

    def save_snapshot(
        self,
        step: int,
        clock: dict[str, float],
        fields: dict[tuple[str, str], np.ndarray],
    ) -> None:
        with kodat.KodatFile.open(self.path, mode="r+") as kf:
            st = kf.experiment(self.experiment_id).simulation(self.simulation_id).stage("00_evolve")
            st.write_snapshot(step=step, fields=fields, clock=clock)

    def save_artifact_metadata(self, namespace: str, payload: dict[str, Any]) -> None:
        with kodat.KodatFile.open(self.path, mode="r+") as kf:
            sim_grp = kf._h5["experiments"][self.experiment_id]["simulations"][self.simulation_id]
            meta = kodat.MetadataTree().set(f"kosmic.artifacts/{namespace}", json.dumps(payload, sort_keys=True))
            meta.write_to_h5(sim_grp.require_group("metadata"))

    def list_checkpoints(self) -> list[str]:
        with kodat.KodatFile.open(self.path, mode="r") as kf:
            return kf.experiment(self.experiment_id).simulation(self.simulation_id).stage("00_evolve").list_checkpoints()

    def read_provenance(self) -> dict[str, Any]:
        with kodat.KodatFile.open(self.path, mode="r") as kf:
            sim = kf.experiment(self.experiment_id).simulation(self.simulation_id)
            return sim.metadata.to_dict()
