from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class EventType(str, Enum):
    SIMULATION_STARTED = "simulation_started"
    SIMULATION_COMPLETED = "simulation_completed"
    SIMULATION_STOPPED = "simulation_stopped"
    SIMULATION_FAILED = "simulation_failed"
    STAGE_STARTED = "stage_started"
    STAGE_COMPLETED = "stage_completed"
    STEP_COMPLETED = "step_completed"
    PROGRESS = "progress"
    TELEMETRY = "telemetry"
    DIAGNOSTICS = "diagnostics"
    CHECKPOINT_COMMITTED = "checkpoint_committed"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class StructuredEvent:
    event_type: EventType
    run_id: str
    timestamp: float = field(default_factory=time.time)
    step: int = 0
    stage: str = ""
    message: str = ""
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "step": self.step,
            "stage": self.stage,
            "message": self.message,
            "payload": self.payload,
        }


EventCallback = Callable[[StructuredEvent], None]


class EventBus:
    """Thread-safe multi-consumer structured event bus shared across Python, CLI, notebooks, and viz."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: list[tuple[EventType | None, EventCallback]] = []
        self._history: list[StructuredEvent] = []

    def subscribe(self, callback: EventCallback, event_type: EventType | None = None) -> None:
        with self._lock:
            self._subscribers.append((event_type, callback))

    def unsubscribe(self, callback: EventCallback) -> None:
        with self._lock:
            self._subscribers = [(et, cb) for et, cb in self._subscribers if cb is not callback]

    def emit(self, event: StructuredEvent) -> None:
        with self._lock:
            self._history.append(event)
            subs = list(self._subscribers)
        for et, cb in subs:
            if et is None or et == event.event_type:
                cb(event)

    @property
    def history(self) -> list[StructuredEvent]:
        with self._lock:
            return list(self._history)
