"""Run ownership locks: which runs still have a live engine or supervising backend.

``flock`` locks vanish with the last process holding the descriptor, so they need
no PID bookkeeping and cannot be fooled by PID reuse or a reboot.

- ``engine.lock`` is inherited by the engine process tree.
- ``supervisor.lock`` is held by the backend watching the run and is not inherited.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path

ENGINE_LOCK = "engine.lock"
SUPERVISOR_LOCK = "supervisor.lock"


def acquire(path: Path) -> int | None:
    """Lock ``path`` and return its descriptor, or None when already locked."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def is_held(path: Path) -> bool:
    if not path.is_file():
        return False
    fd = acquire(path)
    if fd is None:
        return True
    os.close(fd)
    return False


def engine_alive_message(output_dir: Path) -> str | None:
    """Describe the live engine of a run, or None when no engine holds its lock."""
    path = output_dir / ENGINE_LOCK
    if not is_held(path):
        return None
    pid = path.read_text(encoding="utf-8", errors="replace").strip() or "unknown"
    return (
        f"its engine process is still running (process group {pid}). "
        "Wait for it to finish or stop that process group first."
    )
