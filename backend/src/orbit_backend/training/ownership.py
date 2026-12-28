"""Run ownership locks: which runs still have a live engine or supervising backend.

``flock`` locks vanish with the last process holding the descriptor, so they need
no PID bookkeeping and cannot be fooled by PID reuse or a reboot.

- ``engine.lock`` is inherited by the engine process tree.
- ``supervisor.lock`` is held by the backend watching the run and is not inherited.
"""

from __future__ import annotations

import fcntl
import logging
import os
import signal
import time
from pathlib import Path

ENGINE_LOCK = "engine.lock"
SUPERVISOR_LOCK = "supervisor.lock"

logger = logging.getLogger(__name__)


def acquire(path: Path) -> int | None:
    """Lock ``path`` and return its descriptor, or None when already locked.

    Raises OSError when the path cannot be used as a lock file (symlink, directory).
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    # A concurrent ``is_held`` probe holds the lock for an instant; retry briefly.
    for attempt in range(5):
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            if attempt < 4:
                time.sleep(0.005)
        except OSError:
            os.close(fd)
            raise
    os.close(fd)
    return None


def is_held(path: Path) -> bool:
    # A symlink or directory is not a lock file this backend or an engine created.
    if path.is_symlink() or not path.is_file():
        return False
    try:
        fd = acquire(path)
    except OSError:
        # Unreadable: assume the owner is alive rather than interrupt it.
        logger.warning("cannot probe lock file %s", path, exc_info=True)
        return True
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
        "Stop the run or wait for it to finish."
    )


def _group_holds(pgid: int, path: Path) -> bool:
    """True when a member of process group ``pgid`` has ``path`` open."""
    try:
        wanted = os.stat(path, follow_symlinks=False)
    except OSError:
        return False
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            # Fields after the parenthesised name: state, ppid, pgrp.
            if int((proc / "stat").read_text().rsplit(")", 1)[1].split()[2]) != pgid:
                continue
            for entry in (proc / "fd").iterdir():
                try:
                    found = entry.stat()
                except OSError:
                    continue
                if (found.st_dev, found.st_ino) == (wanted.st_dev, wanted.st_ino):
                    return True
        except (OSError, ValueError, IndexError):
            continue
    return False


def stop_engine(output_dir: Path, *, term_timeout_s: float, kill_timeout_s: float = 2.0) -> str | None:
    """Stop an engine this backend did not start. Returns why it could not, else None.

    The recorded process group is only signalled after verifying that one of its
    members holds the run's engine lock, so a reused PID is never touched.
    """
    path = output_dir / ENGINE_LOCK
    try:
        pgid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return "no process group is recorded for its engine"
    if pgid <= 1 or pgid == os.getpgrp() or not _group_holds(pgid, path):
        return f"process group {pgid} does not own this run's engine lock"
    for sig, timeout in ((signal.SIGTERM, term_timeout_s), (signal.SIGKILL, kill_timeout_s)):
        if not _group_holds(pgid, path):
            break
        try:
            os.killpg(pgid, sig)
            # A paused (SIGSTOP) group acts on SIGTERM only once continued.
            os.killpg(pgid, signal.SIGCONT)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + timeout
        while is_held(path) and time.monotonic() < deadline:
            time.sleep(0.05)
    return f"process group {pgid} did not exit" if is_held(path) else None
