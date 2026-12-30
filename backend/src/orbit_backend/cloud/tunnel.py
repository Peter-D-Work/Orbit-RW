"""Auto-reconnecting local ``ssh -L`` tunnel to the cloud workbench.

The tunnel binds ``127.0.0.1:<local_port>`` only and forwards to the cloud
backend's ``127.0.0.1:<remote_port>``. A detached supervisor reconnects ssh
with exponential backoff whenever the connection drops.
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orbit_backend.cloud.errors import CloudError
from orbit_backend.cloud.platform import COMPSHARE
from orbit_backend.cloud.ssh import _ssh_prefix
from orbit_backend.cloud.state import InstanceState, instance_file, load_instance
from orbit_backend.cloud.target import SshTarget


@dataclass(frozen=True)
class TunnelPaths:
    pid: Path
    log: Path
    stop: Path


def tunnel_paths(home: Path, instance_id: str) -> TunnelPaths:
    base = home / "tunnels"
    return TunnelPaths(
        pid=base / f"{instance_id}.pid",
        log=base / f"{instance_id}.log",
        stop=base / f"{instance_id}.stop",
    )


def build_tunnel_argv(
    target: SshTarget,
    key_path: Path,
    *,
    known_hosts: Path,
    local_port: int,
    remote_port: int,
    heartbeat: tuple[int, int] = (COMPSHARE.ssh_heartbeat_interval, COMPSHARE.ssh_heartbeat_count),
) -> list[str]:
    """Build the ssh tunnel argv. Local bind is restricted to 127.0.0.1."""
    argv = _ssh_prefix(
        target,
        key_path=key_path,
        known_hosts=known_hosts,
        batch_mode=True,
        heartbeat=heartbeat,
    )
    argv += [
        # Compress tunnel traffic: the link is slow and the API and UI are mostly text.
        "-C",
        "-N",
        "-o", "ExitOnForwardFailure=yes",
        "-L", f"127.0.0.1:{int(local_port)}:127.0.0.1:{int(remote_port)}",
        target.destination,
    ]
    return argv


def _read_pid(pid_file: Path) -> int | None:
    try:
        raw = pid_file.read_text(encoding="utf-8").strip()
        return int(raw) if raw else None
    except (OSError, ValueError):
        return None


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def pid_alive(pid_file: Path) -> int | None:
    pid = _read_pid(pid_file)
    if pid is None or pid <= 1:
        return None
    if not _pid_exists(pid):
        return None
    if not _is_supervisor_process(pid):
        return None
    return pid


TUNNEL_MARKER = "orbit_backend.cloud.tunnel"
TUNNEL_MARKER_BYTES = TUNNEL_MARKER.encode()


def _process_args_via_ps(pid: int) -> str | None:
    try:
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "args="],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _is_supervisor_process(
    pid: int,
    *,
    proc_root: Path | None = None,
    ps_reader: Any = None,
) -> bool:
    """Verify the pid belongs to our tunnel supervisor.

    Uses /proc when readable; otherwise falls back to ``ps``. If identity
    cannot be established, returns False: an unknown pid is never treated as
    ours.
    """
    root = proc_root if proc_root is not None else Path("/proc")
    cmdline_path = root / str(pid) / "cmdline"
    try:
        cmdline = cmdline_path.read_bytes()
    except OSError:
        cmdline = None
    if cmdline is not None:
        return TUNNEL_MARKER_BYTES in cmdline
    reader = ps_reader if ps_reader is not None else _process_args_via_ps
    args = reader(pid)
    if not args:
        return False
    return TUNNEL_MARKER in args


def _port_is_free(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _write_pid_file(path: Path, pid: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    path.write_text(f"{pid}\n", encoding="utf-8")


def _default_spawn(argv: list[str], log_path: Path, home: Path) -> Any:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "ab")
    try:
        return subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "ORBIT_CLOUD_HOME": str(home)},
        )
    finally:
        handle.close()


SpawnFn = Callable[[list[str], Path, Path], Any]


def start_tunnel(
    state: InstanceState,
    home: Path,
    *,
    spawn: SpawnFn | None = None,
    sleep: Callable[[float], None] = time.sleep,
    wait_s: float = 0.7,
) -> tuple[str, str]:
    """Start the detached tunnel supervisor. Returns (status, detail)."""
    paths = tunnel_paths(home, state.instance_id)
    existing = pid_alive(paths.pid)
    if existing is not None:
        return "skip", f"tunnel already running (pid {existing}) on http://localhost:{state.local_port}/"
    paths.pid.unlink(missing_ok=True)
    paths.stop.unlink(missing_ok=True)
    if not _port_is_free(state.local_port):
        raise CloudError(
            f"local port {state.local_port} is already in use; choose another with --local-port"
        )
    argv = [
        sys.executable,
        "-m",
        "orbit_backend.cloud.tunnel",
        "--state-home",
        str(home),
        "--instance-id",
        state.instance_id,
    ]
    spawn_fn = spawn if spawn is not None else _default_spawn
    proc = spawn_fn(argv, paths.log, home)
    _write_pid_file(paths.pid, int(proc.pid))
    sleep(wait_s)
    exit_code = proc.poll()
    if exit_code is not None:
        paths.pid.unlink(missing_ok=True)
        tail = ""
        try:
            tail = paths.log.read_text(encoding="utf-8", errors="replace")[-400:].strip()
        except OSError:
            pass
        raise CloudError(
            f"tunnel supervisor exited immediately (code {exit_code})"
            + (f": {tail}" if tail else "")
        )
    return "done", f"http://localhost:{state.local_port}/ (tunnel pid {proc.pid})"


def stop_tunnel(
    state: InstanceState,
    home: Path,
    *,
    sleep: Callable[[float], None] = time.sleep,
    timeout_s: float = 3.0,
) -> tuple[str, str]:
    """Ask the tunnel supervisor to stop (only processes we started)."""
    paths = tunnel_paths(home, state.instance_id)
    pid = pid_alive(paths.pid)
    if pid is None:
        paths.pid.unlink(missing_ok=True)
        paths.stop.unlink(missing_ok=True)
        return "skip", "tunnel not running"
    paths.stop.write_text("stop\n", encoding="utf-8")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and _pid_exists(pid):
        sleep(0.1)
    if _pid_exists(pid) and _is_supervisor_process(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and _pid_exists(pid):
            sleep(0.1)
        if _pid_exists(pid) and _is_supervisor_process(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    paths.pid.unlink(missing_ok=True)
    paths.stop.unlink(missing_ok=True)
    return "done", f"stopped tunnel (pid {pid})"


def run_supervisor(
    state: InstanceState,
    home: Path,
    *,
    stop_event: threading.Event | None = None,
    child_runner: Callable[[list[str]], int] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    min_backoff: float = 1.0,
    max_backoff: float = 15.0,
) -> int:
    """Run the reconnect loop until stopped. Returns a process exit code."""
    stop_event = stop_event if stop_event is not None else threading.Event()
    paths = tunnel_paths(home, state.instance_id)
    argv = build_tunnel_argv(
        state.target(),
        Path(state.key_path),
        known_hosts=state.known_hosts(home),
        local_port=state.local_port,
        remote_port=state.remote_port,
    )
    _write_pid_file(paths.pid, os.getpid())

    def _default_child(args: list[str]) -> int:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL)
        while proc.poll() is None:
            if stop_event.wait(0.5):
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                return 143
        return int(proc.returncode or 0)

    run_child = child_runner if child_runner is not None else _default_child
    backoff = min_backoff
    try:
        while not stop_event.is_set() and not paths.stop.exists():
            started = time.monotonic()
            code = run_child(argv)
            print(f"[orbit-cloud tunnel] ssh exited ({code})", file=sys.stderr, flush=True)
            if stop_event.is_set() or paths.stop.exists():
                break
            elapsed = time.monotonic() - started
            if elapsed >= 10.0:
                backoff = min_backoff
            sleep(backoff)
            backoff = min(max_backoff, backoff * 2)
    finally:
        if _read_pid(paths.pid) == os.getpid():
            paths.pid.unlink(missing_ok=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="orbit-cloud-tunnel", description=__doc__)
    parser.add_argument("--state-home", required=True)
    parser.add_argument("--instance-id", required=True)
    args = parser.parse_args(argv)
    home = Path(args.state_home).resolve()
    state = load_instance(args.instance_id, home)
    if not instance_file(home, args.instance_id).is_file():
        raise SystemExit(f"instance state not found: {args.instance_id}")
    stop_event = threading.Event()

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    return run_supervisor(state, home, stop_event=stop_event)


if __name__ == "__main__":
    raise SystemExit(main())
