from __future__ import annotations

import asyncio
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from .. import _native
from .backends import Backend, UnsupportedBackendOperation
from .checkpointing import KodatExperimentStore
from .configuration import ExecutionPlan, ResolvedConfiguration
from .events import EventBus, EventType, StructuredEvent


class RunState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass
class RunHandle:
    run_id: str
    config: ResolvedConfiguration
    plan: ExecutionPlan
    backend: Backend
    event_bus: EventBus
    store: KodatExperimentStore | None = None
    _state: RunState = RunState.PENDING
    _step: int = 0
    _clock: dict[str, float] = field(default_factory=lambda: {"t": 0.0, "dt": 0.0, "step": 0})
    _metrics: list[dict[str, Any]] = field(default_factory=list)
    _checkpoints: list[str] = field(default_factory=list)
    _error: Exception | None = None
    _native_capsule: Any = None
    _pause_event: threading.Event = field(default_factory=threading.Event)
    _stop_flag: threading.Event = field(default_factory=threading.Event)
    _future: Future[Any] | None = None

    def __post_init__(self) -> None:
        self._pause_event.set()  # not paused initially

    @property
    def status(self) -> RunState:
        return self._state

    @property
    def progress(self) -> float:
        if self.config.steps <= 0:
            return 1.0
        return min(1.0, float(self._step) / float(self.config.steps))

    @property
    def clock(self) -> dict[str, float]:
        return dict(self._clock)

    @property
    def logs(self) -> list[StructuredEvent]:
        return self.event_bus.history

    @property
    def metrics(self) -> list[dict[str, Any]]:
        return list(self._metrics)

    @property
    def latest_diagnostics(self) -> dict[str, Any]:
        return dict(self._metrics[-1]) if self._metrics else {}

    @property
    def checkpoints(self) -> list[str]:
        return list(self._checkpoints)

    def field(self, name: str) -> np.ndarray:
        """Return a zero-copy NumPy view of the native C++20 field buffer."""
        if self._native_capsule is None:
            raise RuntimeError("Native simulation state is not initialized.")
        if self.config.theory.kind == "scalar_3d":
            return _native.scalar_field_view(self._native_capsule, name)
        if self.config.theory.kind == "abelian_higgs_3d":
            return _native.ah_field_view(self._native_capsule, name)
        raise ValueError(f"Unsupported theory kind: {self.config.theory.kind}")

    def pause(self) -> None:
        if not self.backend.capabilities().supports_pause_resume:
            raise UnsupportedBackendOperation(f"Backend {self.backend.name} does not support pause().")
        self._pause_event.clear()
        self._state = RunState.PAUSED

    def resume(self) -> None:
        if not self.backend.capabilities().supports_pause_resume:
            raise UnsupportedBackendOperation(f"Backend {self.backend.name} does not support resume().")
        self._pause_event.set()
        if self._state == RunState.PAUSED:
            self._state = RunState.RUNNING

    def stop(self) -> None:
        self._stop_flag.set()
        self._pause_event.set()

    def checkpoint(self, ckpt_id: str | None = None) -> str:
        if self.store is None:
            raise RuntimeError("No Kodat archive configured for this run (pass archive_path to run/submit).")
        cid = ckpt_id or f"ckpt_{self._step:06d}"
        fields = self._collect_snapshot_fields()
        self.store.save_checkpoint(cid, self._step, self._clock, fields)
        self._checkpoints.append(cid)
        self.event_bus.emit(
            StructuredEvent(
                EventType.CHECKPOINT_COMMITTED,
                self.run_id,
                step=self._step,
                stage="evolve",
                message=f"Committed transactional checkpoint {cid}",
                payload={"checkpoint_id": cid, "path": str(self.store.path)},
            )
        )
        return cid

    def _collect_snapshot_fields(self) -> dict[tuple[str, str], np.ndarray]:
        if self.config.theory.kind == "scalar_3d":
            return {
                ("scalar", "phi"): self.field("phi"),
                ("scalar", "pi"): self.field("pi"),
            }
        return {
            ("higgs", "phi_re"): self.field("phi_re"),
            ("higgs", "phi_im"): self.field("phi_im"),
            ("higgs", "phi_mag"): self.field("phi_mag"),
        }

    async def wait(self) -> RunHandle:
        if self._future is None:
            return self
        loop = asyncio.get_running_loop()
        await asyncio.wrap_future(self._future, loop=loop)
        return self

    def wait_sync(self) -> RunHandle:
        if self._future is not None:
            self._future.result()
        return self


_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="kosmic-runtime")


class InProcessEngine:
    """Shared in-process native execution engine (never invokes CLI subprocesses)."""

    @staticmethod
    def _execute(handle: RunHandle) -> RunHandle:
        cfg = handle.config
        bus = handle.event_bus
        handle._state = RunState.RUNNING
        t_start = time.perf_counter()

        bus.emit(StructuredEvent(
            EventType.SIMULATION_STARTED, handle.run_id, step=0, stage="initialize",
            message=f"Starting native simulation '{cfg.experiment_name}' ({cfg.theory.kind})",
            payload={"fingerprint": cfg.fingerprint, "grid": list(cfg.grid)},
        ))

        try:
            nx, ny, nz = cfg.grid
            p = cfg.theory.parameters
            if cfg.theory.kind == "scalar_3d":
                n_threads = int(getattr(handle.backend, "num_threads", 1))
                cap = _native.create_scalar(
                    nx, ny, nz, cfg.box_length, p["mass"], p["lam"], cfg.dt, p["init_amplitude"], cfg.seed, n_threads
                )
                step_fn = _native.step_scalar
                diag_fn = _native.scalar_diagnostics
            elif cfg.theory.kind == "abelian_higgs_3d":
                n_threads = int(getattr(handle.backend, "num_threads", 1))
                cap = _native.create_abelian_higgs(
                    nx, ny, nz, cfg.box_length, p["g"], p["lam"], p["vev"], cfg.dt, p["damping"], cfg.seed, n_threads
                )
                step_fn = _native.step_abelian_higgs
                diag_fn = _native.ah_diagnostics
            else:
                raise ValueError(f"Unsupported theory kind: {cfg.theory.kind}")

            handle._native_capsule = cap
            if handle.store is not None:
                handle.store.initialize(cfg.to_dict(), handle.plan.to_dict())

            bus.emit(StructuredEvent(EventType.STAGE_STARTED, handle.run_id, step=0, stage="evolve"))

            # Initial diagnostics
            d0 = diag_fn(cap, 8)
            d0["elapsed_s"] = 0.0
            handle._metrics.append(d0)
            if handle.store is not None:
                handle.store.save_snapshot(0, {"t": 0.0, "dt": cfg.dt, "a": 1.0}, handle._collect_snapshot_fields())

            chunk = max(1, min(cfg.diagnostic_every, cfg.steps if cfg.steps > 0 else 1))
            remaining = cfg.steps
            while remaining > 0:
                handle._pause_event.wait()
                if handle._stop_flag.is_set():
                    handle._state = RunState.STOPPED
                    bus.emit(StructuredEvent(EventType.SIMULATION_STOPPED, handle.run_id, step=handle._step, stage="evolve"))
                    return handle

                n_sub = min(chunk, remaining)
                t_sub = time.perf_counter()
                clk = step_fn(cap, n_sub)
                dt_wall = time.perf_counter() - t_sub
                handle._step = int(clk["step"])
                handle._clock = {"t": float(clk["t"]), "dt": float(clk["dt"]), "a": 1.0, "step": handle._step}
                remaining -= n_sub

                diag = diag_fn(cap, 8)
                elapsed = time.perf_counter() - t_start
                diag["elapsed_s"] = elapsed
                diag["sites_per_sec"] = (handle.plan.total_lattice_sites * n_sub) / max(dt_wall, 1e-9)
                handle._metrics.append(diag)

                bus.emit(StructuredEvent(
                    EventType.PROGRESS, handle.run_id, step=handle._step, stage="evolve",
                    payload={"progress": handle.progress, "t": handle._clock["t"], "sites_per_sec": diag["sites_per_sec"]},
                ))

                if handle.store is not None:
                    handle.store.save_snapshot(handle._step, handle._clock, handle._collect_snapshot_fields())
                    if cfg.checkpoint_every > 0 and handle._step % cfg.checkpoint_every == 0:
                        handle.checkpoint()

            bus.emit(StructuredEvent(EventType.STAGE_COMPLETED, handle.run_id, step=handle._step, stage="evolve"))
            handle._state = RunState.COMPLETED
            bus.emit(StructuredEvent(
                EventType.SIMULATION_COMPLETED, handle.run_id, step=handle._step, stage="evolve",
                message=f"Completed {handle._step} steps in {time.perf_counter() - t_start:.3f}s",
                payload={"elapsed_s": time.perf_counter() - t_start},
            ))
            return handle
        except Exception as exc:
            handle._error = exc
            handle._state = RunState.FAILED
            bus.emit(StructuredEvent(EventType.ERROR, handle.run_id, step=handle._step, message=str(exc)))
            raise

    @classmethod
    def run(cls, cfg: ResolvedConfiguration, plan: ExecutionPlan, backend: Backend,
            event_bus: EventBus | None = None, archive_path: str | Path | None = None) -> RunHandle:
        bus = event_bus or EventBus()
        run_id = uuid.uuid4().hex[:12]
        store = KodatExperimentStore(archive_path, cfg.experiment_name, run_id) if archive_path else None
        handle = RunHandle(run_id=run_id, config=cfg, plan=plan, backend=backend, event_bus=bus, store=store)
        return cls._execute(handle)

    @classmethod
    def submit(cls, cfg: ResolvedConfiguration, plan: ExecutionPlan, backend: Backend,
               event_bus: EventBus | None = None, archive_path: str | Path | None = None) -> RunHandle:
        bus = event_bus or EventBus()
        run_id = uuid.uuid4().hex[:12]
        store = KodatExperimentStore(archive_path, cfg.experiment_name, run_id) if archive_path else None
        handle = RunHandle(run_id=run_id, config=cfg, plan=plan, backend=backend, event_bus=bus, store=store)
        handle._future = _EXECUTOR.submit(cls._execute, handle)
        return handle
