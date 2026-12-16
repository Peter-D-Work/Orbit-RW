"""Single active GPU task lock for the local workstation."""

from __future__ import annotations

import threading
from dataclasses import dataclass


@dataclass(frozen=True)
class GpuHolder:
    run_id: str
    kind: str


class GpuLock:
    """Process-local mutex: at most one GPU training/eval job at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._holder: GpuHolder | None = None

    @property
    def holder(self) -> GpuHolder | None:
        with self._lock:
            return self._holder

    def try_acquire(self, run_id: str, *, kind: str) -> bool:
        with self._lock:
            if self._holder is not None and self._holder.run_id != run_id:
                return False
            self._holder = GpuHolder(run_id=run_id, kind=kind)
            return True

    def release(self, run_id: str) -> None:
        with self._lock:
            if self._holder is not None and self._holder.run_id == run_id:
                self._holder = None

    def force_clear(self) -> None:
        with self._lock:
            self._holder = None
