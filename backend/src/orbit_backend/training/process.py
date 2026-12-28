"""Linux process-group lifecycle: SIGSTOP / SIGCONT / SIGTERM → SIGKILL."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any


@dataclass
class ManagedProcess:
    """Child process started in its own session (process group)."""

    argv: list[str]
    cwd: Path | None = None
    env: dict[str, str] | None = None
    stdout_path: Path | None = None
    stderr_path: Path | None = None
    pass_fds: tuple[int, ...] = ()
    _proc: subprocess.Popen[bytes] | None = field(default=None, init=False, repr=False)
    _stdout_handle: IO[bytes] | None = field(default=None, init=False, repr=False)
    _stderr_handle: IO[bytes] | None = field(default=None, init=False, repr=False)

    @property
    def pid(self) -> int | None:
        return None if self._proc is None else self._proc.pid

    @property
    def pgid(self) -> int | None:
        pid = self.pid
        if pid is None:
            return None
        try:
            return os.getpgid(pid)
        except ProcessLookupError:
            return None

    @property
    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.returncode

    def start(self) -> int:
        if self._proc is not None:
            raise RuntimeError("process already started")
        stdout: Any = subprocess.DEVNULL
        stderr: Any = subprocess.DEVNULL
        if self.stdout_path is not None:
            self.stdout_path.parent.mkdir(parents=True, exist_ok=True)
            self._stdout_handle = open(self.stdout_path, "ab")  # noqa: SIM115
            stdout = self._stdout_handle
        if self.stderr_path is not None:
            self.stderr_path.parent.mkdir(parents=True, exist_ok=True)
            self._stderr_handle = open(self.stderr_path, "ab")  # noqa: SIM115
            stderr = self._stderr_handle
        self._proc = subprocess.Popen(
            self.argv,
            cwd=str(self.cwd) if self.cwd is not None else None,
            env=self.env,
            stdout=stdout,
            stderr=stderr,
            shell=False,
            start_new_session=True,
            pass_fds=self.pass_fds,
        )
        return self._proc.pid

    def kill(self) -> None:
        """SIGKILL the whole group and reap the child (failed-start cleanup)."""
        if self._proc is None:
            return
        try:
            # ``start_new_session`` makes the child's PID its process group id.
            os.killpg(self._proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self._proc.wait(timeout=5.0)
        self._close_handles()

    def poll(self) -> int | None:
        if self._proc is None:
            return None
        code = self._proc.poll()
        if code is not None:
            self._close_handles()
        return code

    def pause(self) -> None:
        self._signal_group(signal.SIGSTOP)

    def resume(self) -> None:
        self._signal_group(signal.SIGCONT)

    def stop(self, *, term_timeout_s: float = 5.0, kill_timeout_s: float = 2.0) -> int | None:
        """SIGTERM the process group; escalate to SIGKILL if needed."""
        if self._proc is None:
            return None
        if self._proc.poll() is not None:
            self._close_handles()
            return self._proc.returncode
        try:
            self._signal_group(signal.SIGTERM)
        except ProcessLookupError:
            self._close_handles()
            return self._proc.poll()
        deadline = time.monotonic() + term_timeout_s
        while time.monotonic() < deadline:
            code = self._proc.poll()
            if code is not None:
                self._close_handles()
                return code
            time.sleep(0.05)
        try:
            self._signal_group(signal.SIGKILL)
        except ProcessLookupError:
            pass
        kill_deadline = time.monotonic() + kill_timeout_s
        while time.monotonic() < kill_deadline:
            code = self._proc.poll()
            if code is not None:
                self._close_handles()
                return code
            time.sleep(0.05)
        self._close_handles()
        return self._proc.poll()

    def _signal_group(self, sig: signal.Signals) -> None:
        pgid = self.pgid
        if pgid is None:
            raise ProcessLookupError("process group unavailable")
        os.killpg(pgid, sig)

    def _close_handles(self) -> None:
        for handle in (self._stdout_handle, self._stderr_handle):
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass
        self._stdout_handle = None
        self._stderr_handle = None
