"""Tests for the orbit-cloud tunnel supervisor and lifecycle helpers."""

from __future__ import annotations

import os
import socket
import threading
from pathlib import Path

import pytest

from orbit_backend.cloud import tunnel
from orbit_backend.cloud.errors import CloudError
from orbit_backend.cloud.state import InstanceState, save_instance
from orbit_backend.cloud.tunnel import (
    _is_supervisor_process,
    build_tunnel_argv,
    run_supervisor,
    start_tunnel,
    stop_tunnel,
    tunnel_paths,
)


def _state(tmp_path: Path, *, local_port: int = 18190) -> InstanceState:
    return InstanceState(
        instance_id="root_host_23",
        user="root",
        host="host",
        port=23,
        key_path=str(tmp_path / "key"),
        data_disk="/cloud",
        remote_root="/cloud/orbit-rw",
        code_dir="/cloud/orbit-rw/code",
        workspace_dir="/cloud/orbit-rw/workspace",
        run_dir="/cloud/orbit-rw/run",
        remote_port=8090,
        local_port=local_port,
        created_at="2026-12-29T00:00:00+00:00",
        updated_at="2026-12-29T00:00:00+00:00",
    )


class _FakeProc:
    def __init__(self, pid: int, exit_code: int | None = None) -> None:
        self.pid = pid
        self._exit_code = exit_code

    def poll(self) -> int | None:
        return self._exit_code


def test_tunnel_argv_uses_loopback_and_host_key_check(tmp_path: Path) -> None:
    state = _state(tmp_path)
    known_hosts = tmp_path / "known_hosts"
    argv = build_tunnel_argv(
        state.target(),
        Path(state.key_path),
        known_hosts=known_hosts,
        local_port=8190,
        remote_port=8090,
    )
    assert "-C" in argv
    assert argv[0] == "ssh"
    assert "-N" in argv
    assert argv[argv.index("-L") + 1] == "127.0.0.1:8190:127.0.0.1:8090"
    assert "ExitOnForwardFailure=yes" in argv
    assert "StrictHostKeyChecking=yes" in argv
    assert f"UserKnownHostsFile={known_hosts}" in argv
    assert "GlobalKnownHostsFile=/dev/null" in argv
    assert "StrictHostKeyChecking=no" not in argv


def test_start_tunnel_spawns_supervisor_and_writes_pid(tmp_path: Path) -> None:
    state = _state(tmp_path)
    home = tmp_path / "home"
    save_instance(state, home)
    captured: list[tuple[list[str], Path, Path]] = []

    def spawn(argv: list[str], log_path: Path, _home: Path) -> _FakeProc:
        captured.append((argv, log_path, _home))
        return _FakeProc(os.getpid())

    status, detail = start_tunnel(state, home, spawn=spawn, sleep=lambda _s: None)
    assert status == "done"
    assert "localhost:18190" in detail
    paths = tunnel_paths(home, state.instance_id)
    assert paths.pid.read_text(encoding="utf-8").strip() == str(os.getpid())
    argv, _log, spawn_home = captured[0]
    assert argv[:3] == [argv[0], "-m", "orbit_backend.cloud.tunnel"]
    assert "--state-home" in argv and str(home) in argv
    assert spawn_home == home


def test_start_tunnel_reports_immediate_exit(tmp_path: Path) -> None:
    state = _state(tmp_path)
    home = tmp_path / "home"
    save_instance(state, home)

    def spawn(_argv: list[str], log_path: Path, _home: Path) -> _FakeProc:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("boom", encoding="utf-8")
        return _FakeProc(4321, exit_code=2)

    with pytest.raises(CloudError, match="exited immediately"):
        start_tunnel(state, home, spawn=spawn, sleep=lambda _s: None)


def test_start_tunnel_refuses_busy_local_port(tmp_path: Path) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        state = _state(tmp_path, local_port=port)
        home = tmp_path / "home"
        save_instance(state, home)
        with pytest.raises(CloudError, match="already in use"):
            start_tunnel(state, home, spawn=lambda *_: _FakeProc(1), sleep=lambda _s: None)
    finally:
        sock.close()


def test_supervisor_reconnects_until_stopped(tmp_path: Path) -> None:
    state = _state(tmp_path)
    home = tmp_path / "home"
    save_instance(state, home)
    stop_event = threading.Event()
    seen: list[list[str]] = []

    def child_runner(argv: list[str]) -> int:
        seen.append(argv)
        if len(seen) >= 2:
            stop_event.set()
        return 255

    rc = run_supervisor(
        state,
        home,
        stop_event=stop_event,
        child_runner=child_runner,
        sleep=lambda _s: None,
    )
    assert rc == 0
    assert len(seen) == 2
    assert seen[0] == seen[1]
    assert "127.0.0.1:18190:127.0.0.1:8090" in seen[0]
    assert f"UserKnownHostsFile={home / 'known_hosts'}" in seen[0]
    assert "StrictHostKeyChecking=yes" in seen[0]
    assert not tunnel_paths(home, state.instance_id).pid.exists()


def test_stop_tunnel_when_not_running_is_noop(tmp_path: Path) -> None:
    state = _state(tmp_path)
    home = tmp_path / "home"
    save_instance(state, home)
    status, _detail = stop_tunnel(state, home, sleep=lambda _s: None)
    assert status == "skip"


def test_unknown_pid_is_never_treated_as_tunnel(tmp_path: Path) -> None:
    # Without /proc, ps failure or missing marker -> not ours.
    empty_proc = tmp_path / "no-proc"
    assert _is_supervisor_process(12345, proc_root=empty_proc, ps_reader=lambda _pid: None) is False
    assert _is_supervisor_process(12345, proc_root=empty_proc, ps_reader=lambda _pid: "bash") is False
    assert (
        _is_supervisor_process(
            12345,
            proc_root=empty_proc,
            ps_reader=lambda _pid: "python -m orbit_backend.cloud.tunnel --state-home x",
        )
        is True
    )
    # With /proc, an unrelated process (this test) is not ours.
    assert _is_supervisor_process(os.getpid()) is False


def test_stop_tunnel_does_not_signal_unrelated_pid(tmp_path: Path) -> None:
    state = _state(tmp_path)
    home = tmp_path / "home"
    save_instance(state, home)
    paths = tunnel_paths(home, state.instance_id)
    paths.pid.parent.mkdir(parents=True, exist_ok=True)
    paths.pid.write_text(f"{os.getpid()}\n", encoding="utf-8")
    status, _detail = stop_tunnel(state, home, sleep=lambda _s: None)
    assert status == "skip"
    assert paths.pid.exists() is False
    # Current test process survived: stop_tunnel refused to signal an unknown pid.
    assert os.getpid() > 0
