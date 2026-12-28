"""Single active GPU task lock for the local workstation.

The lock is a ``flock`` on one file in the workspace, so it covers every backend
process sharing that workspace. The engine inherits the descriptor: the GPU stays
locked while the engine lives, even if the backend that started it has died.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from orbit_backend.training.ownership import acquire, is_held


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GpuHolder:
    run_id: str
    kind: str


class GpuLock:
    """At most one GPU training/eval job at a time (process-local when ``path`` is None)."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._fd: int | None = None
        self._lock = threading.Lock()
        self._holder: GpuHolder | None = None
        # Called when another process holds the lock, to clear orphans before one retry.
        self.on_busy: Callable[[], None] | None = None

    @property
    def holder(self) -> GpuHolder | None:
        with self._lock:
            if self._holder is not None:
                return self._holder
            if self._path is None or not is_held(self._path):
                return None
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
                return GpuHolder(run_id=str(data["run_id"]), kind=str(data["kind"]))
            except (OSError, ValueError, KeyError, TypeError):
                return GpuHolder(run_id="unknown", kind="unknown")

    def pass_fds(self, run_id: str) -> tuple[int, ...]:
        """Descriptors the holder's engine process must inherit."""
        with self._lock:
            if self._fd is None or self._holder is None or self._holder.run_id != run_id:
                return ()
            return (self._fd,)

    def try_acquire(self, run_id: str, *, kind: str) -> bool:
        if self._try_acquire(run_id, kind=kind):
            return True
        if self.on_busy is None or self._holder is not None:
            return False
        try:
            self.on_busy()
        except Exception:
            logger.exception("could not clear orphaned GPU jobs")
        return self._try_acquire(run_id, kind=kind)

    def _try_acquire(self, run_id: str, *, kind: str) -> bool:
        with self._lock:
            if self._holder is not None:
                return self._holder.run_id == run_id
            if self._path is not None:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                fd = acquire(self._path)
                if fd is None:
                    return False
                try:
                    os.ftruncate(fd, 0)
                    os.pwrite(fd, json.dumps({"run_id": run_id, "kind": kind}).encode(), 0)
                except OSError:
                    os.close(fd)
                    raise
                self._fd = fd
            self._holder = GpuHolder(run_id=run_id, kind=kind)
            return True

    def release(self, run_id: str) -> None:
        with self._lock:
            if self._holder is None or self._holder.run_id != run_id:
                return
            self._holder = None
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
