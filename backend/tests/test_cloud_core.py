"""Unit tests for orbit-cloud parsing, platform facts, quoting and ssh argv."""

from __future__ import annotations

import base64
import hashlib
import os
import shlex
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from orbit_backend.cloud.errors import CloudError
from orbit_backend.cloud.platform import COMPSHARE
from orbit_backend.cloud.ssh import (
    _askpass_env,
    _ensure_local_keypair,
    authorized_keys_command,
    build_rsync_argv,
    build_ssh_argv,
    ensure_host_key_trusted,
    forget_host_key,
    q,
)
from orbit_backend.cloud.target import SshTarget, parse_ssh_command
from orbit_backend.cloud.tunnel import build_tunnel_argv


def test_parse_ssh_command_variants() -> None:
    target = parse_ssh_command("ssh -p 23 root@1.2.3.4")
    assert target == SshTarget(user="root", host="1.2.3.4", port=23)
    assert target.destination == "root@1.2.3.4"

    order = parse_ssh_command("ssh root@box.compshare.cn -p 31234")
    assert order.user == "root" and order.host == "box.compshare.cn" and order.port == 31234

    with_key = parse_ssh_command("ssh -i ~/.ssh/custom -p 22 ubuntu@10.0.0.1")
    assert with_key.identity is not None and with_key.identity.name == "custom"
    assert with_key.user == "ubuntu"


@pytest.mark.parametrize(
    "command",
    [
        "ssh -o StrictHostKeyChecking=no root@1.2.3.4",
        "ssh -o ProxyCommand=evil root@host",
        "root@host",
        "ssh root@host extra",
        "ssh root@host;rm -rf /",
        "ssh -p 99999 root@host",
        "ssh host-only",
        "ssh root@",
        "ssh -p 23 -l -F 1.2.3.4",
        "ssh -p 23 -l -F root@1.2.3.4",
        "ssh -i -F root@1.2.3.4",
        "ssh -p 23 -F@host",
        "ssh -p 23 root@-host",
        "",
    ],
)
def test_parse_ssh_command_rejects_unsafe_or_invalid(command: str) -> None:
    with pytest.raises(CloudError):
        parse_ssh_command(command)


def test_ssh_target_rejects_dash_prefixed_values() -> None:
    with pytest.raises(CloudError):
        SshTarget(user="-F", host="1.2.3.4")
    with pytest.raises(CloudError):
        SshTarget(user="root", host="-1.2.3.4")
    with pytest.raises(CloudError):
        SshTarget(user="root", host="1.2.3.4", identity=Path("-F"))


def test_platform_facts_come_from_docs() -> None:
    assert COMPSHARE.data_disk_candidates == ("/cloud", "/data")
    assert "compshare.cn" in COMPSHARE.recycle_notes[0]
    assert "7" in COMPSHARE.recycle_notes[0]
    assert COMPSHARE.cuda_requirement == "12.8"
    assert COMPSHARE.mirror_env()["UV_DEFAULT_INDEX"].startswith("https://")
    assert "ORBIT_SHUTDOWN_MISSING" in COMPSHARE.shutdown_remote_command
    assert "ORBIT_SHUTDOWN_EXIT:$code" in COMPSHARE.shutdown_remote_command


def test_platform_gpu_parse_and_driver_gate() -> None:
    info = COMPSHARE.parse_gpu_probe("NVIDIA H100 80GB HBM3, 570.86.10, 81559 MiB\n")
    assert info.name == "NVIDIA H100 80GB HBM3"
    assert COMPSHARE.driver_supports_required_cuda(info)

    exact = COMPSHARE.parse_gpu_probe("NVIDIA RTX 4090, 570.26, 24564 MiB")
    assert COMPSHARE.driver_supports_required_cuda(exact)

    old = COMPSHARE.parse_gpu_probe("NVIDIA RTX 4090, 550.54.15, 24564 MiB")
    assert not COMPSHARE.driver_supports_required_cuda(old)

    with pytest.raises(ValueError):
        COMPSHARE.parse_gpu_probe("")


def test_ssh_argv_pins_host_key_checking(tmp_path: Path) -> None:
    target = SshTarget("root", "1.2.3.4", 23)
    known_hosts = tmp_path / "known_hosts"
    argv = build_ssh_argv(target, Path("/tmp/k"), "echo hi", known_hosts=known_hosts, heartbeat=(30, 3))
    assert argv[0] == "ssh"
    assert "StrictHostKeyChecking=yes" in argv
    assert not any("StrictHostKeyChecking=no" in arg for arg in argv)
    assert f"UserKnownHostsFile={known_hosts}" in argv
    assert "GlobalKnownHostsFile=/dev/null" in argv
    assert "BatchMode=yes" in argv
    assert argv[-2] == "root@1.2.3.4" and argv[-1] == "echo hi"
    assert "-p" in argv and argv[argv.index("-p") + 1] == "23"
    assert "IdentitiesOnly=yes" in argv

    password_argv = build_ssh_argv(target, None, "cmd", known_hosts=known_hosts, batch_mode=False)
    assert "BatchMode=no" in password_argv
    assert "StrictHostKeyChecking=yes" in password_argv
    assert f"UserKnownHostsFile={known_hosts}" in password_argv
    assert "PubkeyAuthentication=no" in password_argv


def test_rsync_argv_quotes_and_protects_args(tmp_path: Path) -> None:
    target = SshTarget("root", "1.2.3.4", 23)
    known_hosts = tmp_path / "known_hosts"
    argv = build_rsync_argv(
        target,
        Path("/tmp/my key"),
        known_hosts=known_hosts,
        source="/repo/",
        destination="root@1.2.3.4:/cloud/orbit-rw/code/",
        excludes=(".env", "*.db"),
        delete=True,
        files_from=tmp_path / "list",
    )
    assert argv[:3] == ["rsync", "-az", "-s"]
    assert "--delete" in argv
    assert "--from0" in argv and f"--files-from={tmp_path / 'list'}" in argv
    assert "--exclude=.env" in argv and "--exclude=*.db" in argv
    rsh = argv[argv.index("-e") + 1]
    assert "StrictHostKeyChecking=yes" in rsh
    assert "StrictHostKeyChecking=no" not in rsh
    assert f"UserKnownHostsFile={known_hosts}" in rsh
    assert "GlobalKnownHostsFile=/dev/null" in rsh
    assert shlex.split(rsh)[shlex.split(rsh).index("-i") + 1] == "/tmp/my key"


def test_remote_values_are_quoted() -> None:
    nasty = "a b; rm -rf / $(whoami) 'quote'"
    assert q(nasty) == shlex.quote(nasty)
    command = authorized_keys_command("ssh-ed25519 AAAA test'$(x)")
    assert "grep -qxF 'ssh-ed25519 AAAA test'\"'\"'$(x)'" in command
    assert ">> ~/.ssh/authorized_keys" in command


def test_public_key_must_be_exactly_one_line(tmp_path: Path) -> None:
    key = tmp_path / "id_test"
    key.write_text("dummy", encoding="utf-8")
    pub = tmp_path / "id_test.pub"
    pub.write_text("ssh-ed25519 AAAA one\nssh-ed25519 BBBB two\n", encoding="utf-8")
    target = SshTarget("root", "host", 22, identity=key)
    from orbit_backend.cloud.ssh import Runner

    with pytest.raises(CloudError, match="exactly one line"):
        _ensure_local_keypair(Runner(), target, tmp_path)
    with pytest.raises(CloudError, match="exactly one line"):
        authorized_keys_command("ssh-ed25519 AAAA one\nssh-ed25519 BBBB two")
    pub.write_text("", encoding="utf-8")
    with pytest.raises(CloudError):
        _ensure_local_keypair(Runner(), target, tmp_path)


class _RecordingRunner:
    def __init__(self, *, keyscan_stdout: str, rc: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.keyscan_stdout = keyscan_stdout
        self.rc = rc

    def run(self, argv: list[str], *, env=None, timeout: float = 120.0):  # type: ignore[no-untyped-def]
        from orbit_backend.cloud.ssh import CommandResult

        self.calls.append(list(argv))
        if argv and argv[0] == "ssh-keyscan":
            return CommandResult(tuple(argv), self.rc, self.keyscan_stdout, "" if self.rc == 0 else "fail")
        return CommandResult(tuple(argv), 0, "", "")


def test_host_key_first_contact_requires_confirmation(tmp_path: Path) -> None:
    blob = base64.b64encode(b"host-key-bytes").decode()
    expected = "SHA256:" + base64.b64encode(hashlib.sha256(b"host-key-bytes").digest()).decode().rstrip("=")
    runner = _RecordingRunner(keyscan_stdout=f"[1.2.3.4]:23 ssh-ed25519 {blob}\n")
    target = SshTarget("root", "1.2.3.4", 23)
    known_hosts = tmp_path / "known_hosts"
    seen: list[tuple[str, str]] = []

    def confirm(t: SshTarget, fps: list[tuple[str, str]]) -> bool:
        assert t == target
        seen.extend(fps)
        return True

    added = ensure_host_key_trusted(runner, target, known_hosts, confirm)  # type: ignore[arg-type]
    assert added is True
    assert seen == [("ssh-ed25519", expected)]
    assert runner.calls[0][:3] == ["ssh-keyscan", "-T", "5"]
    content = known_hosts.read_text(encoding="utf-8")
    assert f"[1.2.3.4]:23 ssh-ed25519 {blob}" in content
    assert stat.S_IMODE(known_hosts.stat().st_mode) == 0o600
    # Already pinned: no new keyscan and no second prompt.
    calls_before = len(runner.calls)
    assert ensure_host_key_trusted(runner, target, known_hosts, confirm) is False  # type: ignore[arg-type]
    assert len(runner.calls) == calls_before


def test_host_key_rejection_aborts_and_writes_nothing(tmp_path: Path) -> None:
    blob = base64.b64encode(b"host-key-bytes").decode()
    runner = _RecordingRunner(keyscan_stdout=f"[1.2.3.4]:23 ssh-ed25519 {blob}\n")
    target = SshTarget("root", "1.2.3.4", 23)
    known_hosts = tmp_path / "known_hosts"
    with pytest.raises(CloudError, match="not confirmed"):
        ensure_host_key_trusted(runner, target, known_hosts, lambda _t, _f: False)
    assert not known_hosts.exists()


def test_host_key_prefers_ed25519_and_pins_only_one(tmp_path: Path) -> None:
    rsa = base64.b64encode(b"rsa-key").decode()
    ecdsa = base64.b64encode(b"ecdsa-key").decode()
    ed = base64.b64encode(b"ed-key").decode()
    runner = _RecordingRunner(
        keyscan_stdout=(
            f"[1.2.3.4]:23 ssh-rsa {rsa}\n"
            f"[1.2.3.4]:23 ecdsa-sha2-nistp256 {ecdsa}\n"
            f"[1.2.3.4]:23 ssh-ed25519 {ed}\n"
        )
    )
    target = SshTarget("root", "1.2.3.4", 23)
    known_hosts = tmp_path / "known_hosts"
    seen: list[tuple[str, str]] = []

    def confirm(_target: SshTarget, fps: list[tuple[str, str]]) -> bool:
        seen.extend(fps)
        return True

    assert ensure_host_key_trusted(runner, target, known_hosts, confirm) is True  # type: ignore[arg-type]
    assert len(seen) == 1 and seen[0][0] == "ssh-ed25519"
    lines = [line for line in known_hosts.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines == [f"[1.2.3.4]:23 ssh-ed25519 {ed}"]
    assert forget_host_key(known_hosts, target) is True
    assert known_hosts.read_text(encoding="utf-8") == ""
    assert forget_host_key(known_hosts, target) is False


def test_askpass_hands_password_only_via_short_lived_file(tmp_path: Path) -> None:
    secret = "pw-with-'quotes'-$x"
    with _askpass_env(secret) as env:
        assert all(secret not in value for value in env.values())
        assert "ORBIT_CLOUD_SSH_PASSWORD" not in env
        script = Path(env["SSH_ASKPASS"])
        secret_file = script.parent / "secret"
        assert secret_file.is_file()
        assert stat.S_IMODE(secret_file.stat().st_mode) == 0o600
        assert secret not in script.read_text(encoding="utf-8")
        for _ in range(3):
            out = subprocess.run(
                [str(script)],
                env={**os.environ, **env},
                capture_output=True,
                text=True,
                check=True,
            )
            assert out.stdout == secret + "\n"
            assert secret_file.exists()
    assert not secret_file.exists()
    assert not script.parent.exists()


def test_askpass_secret_file_removed_on_sigterm(tmp_path: Path) -> None:
    import signal
    import time

    code = (
        "import sys, time\n"
        "from orbit_backend.cloud.ssh import _askpass_env\n"
        "with _askpass_env('signal-secret') as env:\n"
        "    print(env['SSH_ASKPASS'], flush=True)\n"
        "    time.sleep(60)\n"
    )
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None
        script_path = Path(proc.stdout.readline().strip())
        secret_file = script_path.parent / "secret"
        deadline = time.monotonic() + 5
        while not secret_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert secret_file.exists()
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert not secret_file.exists()
    assert not script_path.parent.exists()


def test_remote_driver_scripts_verify_identity_and_unstable_fingerprint(tmp_path: Path) -> None:
    import sqlite3
    import time

    from orbit_backend.cloud.ops import BACKEND_PID_SCRIPT, PULL_PREP_SCRIPT

    # Pid script: unrelated live process is not treated as backend.
    pid_file = tmp_path / "workbench.pid"
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    unrelated = subprocess.run(
        [sys.executable, "-c", BACKEND_PID_SCRIPT, str(pid_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert unrelated.stdout.strip() == ""

    # Process whose cmdline contains the backend marker is detected.
    tagged = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", "orbit_backend.main:app"]
    )
    try:
        pid_file.write_text(f"{tagged.pid}\n", encoding="utf-8")
        matched = subprocess.run(
            [sys.executable, "-c", BACKEND_PID_SCRIPT, str(pid_file)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert matched.stdout.strip() == "ORBIT_BACKEND_PID_ALIVE"
    finally:
        tagged.terminate()
        tagged.wait(timeout=5)

    # Pull prepare: unstable files count in the fingerprint.
    ws = tmp_path / "ws"
    (ws / "artifacts").mkdir(parents=True)
    con = sqlite3.connect(str(ws / "orbit.db"))
    con.execute("CREATE TABLE t (v INTEGER)")
    con.commit()
    con.close()
    artifact = ws / "artifacts" / "fresh.bin"
    artifact.write_bytes(b"one")

    def prep() -> dict:
        out = subprocess.run(
            [sys.executable, "-c", PULL_PREP_SCRIPT, str(ws), "-", "60"],
            capture_output=True,
            text=True,
            check=True,
        )
        return __import__("json").loads(out.stdout.strip().splitlines()[-1])

    first = prep()
    assert first["unstable"] == ["artifacts/fresh.bin"]
    artifact.write_bytes(b"one-two")
    second = prep()
    assert second["unstable"] == ["artifacts/fresh.bin"]
    assert second["fingerprint"] != first["fingerprint"]
    assert first["stable_files"] == 0 and first["stable_bytes"] == 0
    os.utime(artifact, (1700000000, 1700000000))
    stable = prep()
    assert stable["unstable"] == []
    assert stable["stable_files"] == 1 and stable["stable_bytes"] == 7

    # Volatile progress files never gate stability and stay out of the fingerprint.
    live = ws / "artifacts" / "live.json"
    live.write_text('{"step": 1}')
    (ws / "artifacts" / "export.log").write_text("exporting\n")
    (ws / "artifacts" / "engine.log").write_text("engine\n")
    with_live = prep()
    assert with_live["unstable"] == []
    assert with_live["volatile_files"] == 3
    assert with_live["fingerprint"] == stable["fingerprint"]
    live.write_text('{"step": 2, "changed": true}')
    still = prep()
    assert still["volatile_files"] == 3
    assert still["fingerprint"] == stable["fingerprint"]


def test_active_jobs_script_counts_active_exports(tmp_path: Path) -> None:
    import json
    import sqlite3

    from orbit_backend.cloud.ops import ACTIVE_JOBS_SCRIPT

    workspace = tmp_path / "workspace"
    (workspace / "artifacts").mkdir(parents=True)
    con = sqlite3.connect(str(workspace / "orbit.db"))
    con.execute("CREATE TABLE experiment_runs (id TEXT, status TEXT)")
    con.execute("CREATE TABLE evaluations (id TEXT, status TEXT)")
    con.commit()
    con.close()
    work = workspace / "artifacts" / "prj" / "exports" / "xprt_1" / "work"
    work.mkdir(parents=True)
    export_lock = work / "engine.lock"
    export_lock.write_text("", encoding="utf-8")

    def run_script() -> list[dict]:
        out = subprocess.run(
            [sys.executable, "-c", ACTIVE_JOBS_SCRIPT, str(workspace / "orbit.db")],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(out.stdout.strip().splitlines()[-1])["active"]

    assert run_script() == []
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, sys, time; f = open(sys.argv[1], 'r+'); "
            "fcntl.flock(f, fcntl.LOCK_EX); print('locked', flush=True); time.sleep(30)",
            str(export_lock),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        assert run_script() == [{"id": "xprt_1", "status": "running", "kind": "export"}]
    finally:
        holder.terminate()
        holder.wait(timeout=5)
    assert run_script() == []


def test_engine_lock_script_detects_held_locks(tmp_path: Path) -> None:
    import json

    from orbit_backend.cloud.ops import ENGINE_LOCK_SCRIPT

    workspace = tmp_path / "workspace"
    (workspace / "locks").mkdir(parents=True)
    (workspace / "locks" / "gpu.lock").write_text("", encoding="utf-8")
    work = workspace / "artifacts" / "prj" / "evaluations" / "evl_1" / "work"
    work.mkdir(parents=True)
    engine_lock = work / "engine.lock"
    engine_lock.write_text("", encoding="utf-8")

    def run_script() -> list[str]:
        out = subprocess.run(
            [sys.executable, "-c", ENGINE_LOCK_SCRIPT, str(workspace)],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(out.stdout.strip().splitlines()[-1])["held"]

    assert run_script() == []
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import fcntl, sys, time; f = open(sys.argv[1], 'r+'); "
            "fcntl.flock(f, fcntl.LOCK_EX); print('locked', flush=True); time.sleep(30)",
            str(engine_lock),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        assert run_script() == [str(engine_lock)]
    finally:
        holder.terminate()
        holder.wait(timeout=5)
    assert run_script() == []


def test_remote_python_command_falls_back_to_python3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    from orbit_backend.cloud.ops import _remote_python_command
    from orbit_backend.cloud.state import InstanceState

    state = InstanceState(
        instance_id="i",
        user="root",
        host="h",
        port=23,
        key_path=str(tmp_path / "key"),
        data_disk="/cloud",
        remote_root="/cloud/orbit-rw",
        code_dir=str(tmp_path / "missing-code"),
        workspace_dir="/cloud/orbit-rw/workspace",
        run_dir="/cloud/orbit-rw/run",
        remote_port=8090,
        local_port=8190,
        created_at="2026-12-29T00:00:00+00:00",
        updated_at="2026-12-29T00:00:00+00:00",
    )
    if subprocess.run(["sh", "-c", "command -v python3"], capture_output=True).returncode != 0:
        pytest.skip("python3 not available on PATH")
    command = _remote_python_command(state, "import sys; print('OK:' + sys.argv[1])", "value")
    assert "elif command -v python3" in command
    result = subprocess.run(["sh", "-c", command], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "OK:value" in result.stdout


def test_tunnel_argv_binds_loopback_only(tmp_path: Path) -> None:
    target = SshTarget("root", "1.2.3.4", 23)
    known_hosts = tmp_path / "known_hosts"
    argv = build_tunnel_argv(
        target, Path("/tmp/k"), known_hosts=known_hosts, local_port=8190, remote_port=8090
    )
    assert "-N" in argv
    forward = argv[argv.index("-L") + 1]
    assert forward == "127.0.0.1:8190:127.0.0.1:8090"
    assert "ExitOnForwardFailure=yes" in argv
    assert "StrictHostKeyChecking=yes" in argv
    assert f"UserKnownHostsFile={known_hosts}" in argv
    assert "GlobalKnownHostsFile=/dev/null" in argv
    assert "BatchMode=yes" in argv
    assert argv[-1] == "root@1.2.3.4"


def test_all_ssh_paths_use_small_packet_kex(tmp_path: Path) -> None:
    from orbit_backend.cloud.ssh import SMALL_PACKET_KEX_OPTION, build_ssh_argv, build_rsync_argv, setup_key_auth
    from orbit_backend.cloud.tunnel import build_tunnel_argv

    target = SshTarget("root", "1.2.3.4", 23)
    known_hosts = tmp_path / "known_hosts"
    key = tmp_path / "key"
    batch = build_ssh_argv(target, key, "true", known_hosts=known_hosts, batch_mode=True)
    password = build_ssh_argv(target, None, "true", known_hosts=known_hosts, batch_mode=False)
    tunnel = build_tunnel_argv(target, key, known_hosts=known_hosts, local_port=8190, remote_port=8090)
    rsync = build_rsync_argv(
        target,
        key,
        known_hosts=known_hosts,
        source="/repo/",
        destination="root@1.2.3.4:/cloud/orbit-rw/code/",
    )
    rsh = rsync[rsync.index("-e") + 1]
    import shlex

    for argv in (batch, password, tunnel, shlex.split(rsh)):
        assert SMALL_PACKET_KEX_OPTION in argv
        assert not any("StrictHostKeyChecking=no" in arg for arg in argv)
        assert "StrictHostKeyChecking=yes" in argv


class _FallbackHostKeyRunner:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def run(self, argv: list[str], *, env=None, timeout: float = 120.0):  # type: ignore[no-untyped-def]
        from orbit_backend.cloud.ssh import CommandResult

        self.calls.append(list(argv))
        if argv and argv[0] == "ssh-keyscan":
            return CommandResult(tuple(argv), 124, "", "command timed out after 10.0s")
        if argv and argv[0] == "ssh":
            known = next((arg.split("=", 1)[1] for arg in argv if arg.startswith("UserKnownHostsFile=")), "")
            Path(known).write_text(
                f"[1.2.3.4]:23 ssh-ed25519 {base64.b64encode(b'fallback-key').decode()}\n",
                encoding="utf-8",
            )
            return CommandResult(tuple(argv), 255, "", "Permission denied (publickey).")
        return CommandResult(tuple(argv), 0, "", "")


def test_host_key_fetch_falls_back_to_small_packet_ssh_after_keyscan_hang(tmp_path: Path) -> None:
    from orbit_backend.cloud.ssh import SMALL_PACKET_KEX_OPTION

    runner = _FallbackHostKeyRunner()
    target = SshTarget("root", "1.2.3.4", 23)
    known_hosts = tmp_path / "known_hosts"
    seen: list[tuple[str, str]] = []

    def confirm(_target: SshTarget, fps: list[tuple[str, str]]) -> bool:
        seen.extend(fps)
        return True

    assert ensure_host_key_trusted(runner, target, known_hosts, confirm) is True  # type: ignore[arg-type]
    expected = "SHA256:" + base64.b64encode(hashlib.sha256(b"fallback-key").digest()).decode().rstrip("=")
    assert seen == [("ssh-ed25519", expected)]
    fallback = runner.calls[1]
    assert fallback[0] == "ssh"
    assert SMALL_PACKET_KEX_OPTION in fallback
    assert "BatchMode=yes" in fallback
    assert "PasswordAuthentication=no" in fallback
    assert "IdentityFile=/dev/null" in fallback
    assert "StrictHostKeyChecking=yes" not in fallback
    assert "GlobalKnownHostsFile=/dev/null" in fallback
    assert f"[1.2.3.4]:23 ssh-ed25519 {base64.b64encode(b'fallback-key').decode()}" in known_hosts.read_text(
        encoding="utf-8"
    )


class _ScriptedSshRunner:
    def __init__(self, *, key_probe: tuple[int, str], password_result: tuple[int, str] | None = None) -> None:
        self.key_probe = key_probe
        self.password_result = password_result
        self.calls: list[list[str]] = []
        self.password_seen: list[str] = []

    def run(self, argv: list[str], *, env=None, timeout: float = 120.0):  # type: ignore[no-untyped-def]
        from orbit_backend.cloud.ssh import CommandResult

        self.calls.append(list(argv))
        if argv and argv[0] == "ssh-keyscan":
            return CommandResult(
                tuple(argv), 0, f"[1.2.3.4]:23 ssh-ed25519 {base64.b64encode(b'host-key').decode()}\n", ""
            )
        if env is not None and "SSH_ASKPASS" in env:
            secret = Path(env["SSH_ASKPASS"]).parent / "secret"
            self.password_seen.append(secret.read_text(encoding="utf-8").rstrip("\n"))
            assert self.password_result is not None
            rc, stderr = self.password_result
            return CommandResult(tuple(argv), rc, "", stderr)
        if "BatchMode=yes" in argv and argv[-1] == "true":
            rc, stderr = self.key_probe
            return CommandResult(tuple(argv), rc, "", stderr)
        return CommandResult(tuple(argv), 0, "", "")


def _key_fixture(tmp_path: Path) -> tuple[Path, SshTarget]:
    key = tmp_path / "id_test"
    key.write_text("dummy-private", encoding="utf-8")
    key.with_name("id_test.pub").write_text("ssh-ed25519 AAAAorbit-test\n", encoding="utf-8")
    return key, SshTarget("root", "1.2.3.4", 23, identity=key)


@pytest.mark.parametrize(
    ("rc", "stderr"),
    [
        (124, "command timed out after 20.0s"),
        (255, "ssh: connect to host 1.2.3.4 port 23: Connection timed out\n"),
        (255, "kex_exchange_identification: read: Connection reset by peer\n"),
        (255, "ssh_dispatch_run_fatal: Connection to 1.2.3.4 port 23: Broken pipe\n"),
    ],
)
def test_transport_failure_never_prompts_for_password(
    tmp_path: Path, rc: int, stderr: str
) -> None:
    from orbit_backend.cloud.ssh import setup_key_auth

    key, target = _key_fixture(tmp_path)
    runner = _ScriptedSshRunner(key_probe=(rc, stderr))
    calls: list[str] = []
    with pytest.raises(CloudError) as excinfo:
        setup_key_auth(
            runner,  # type: ignore[arg-type]
            target,
            ssh_dir=tmp_path,
            known_hosts=tmp_path / "known_hosts",
            password_provider=lambda: (calls.append("prompt"), "should-not-be-used")[1],
            confirm_host_key=lambda _t, _fps: True,
        )
    message = str(excinfo.value)
    assert "failed while checking key login" in message
    assert "no password was requested or saved" in message
    assert "password login" not in message.lower()
    assert calls == []
    assert runner.password_seen == []


def test_password_step_distinguishes_transport_hang_from_auth_rejection(tmp_path: Path) -> None:
    from orbit_backend.cloud.ssh import setup_key_auth

    key, target = _key_fixture(tmp_path)
    timeout_runner = _ScriptedSshRunner(
        key_probe=(255, "Permission denied (publickey).\n"),
        password_result=(124, "command timed out after 30.0s"),
    )
    with pytest.raises(CloudError) as hang:
        setup_key_auth(
            timeout_runner,  # type: ignore[arg-type]
            target,
            ssh_dir=tmp_path,
            known_hosts=tmp_path / "known_hosts",
            password_provider=lambda: "pw",
            confirm_host_key=lambda _t, _fps: True,
        )
    hang_message = str(hang.value)
    assert "failed while installing the public key" in hang_message
    assert "timed out" in hang_message
    assert "password is wrong" not in hang_message
    assert "no password was saved" in hang_message
    assert timeout_runner.password_seen == ["pw"]

    auth_runner = _ScriptedSshRunner(
        key_probe=(255, "Permission denied (publickey).\n"),
        password_result=(255, "Permission denied (password).\n"),
    )
    with pytest.raises(CloudError) as rejected:
        setup_key_auth(
            auth_runner,  # type: ignore[arg-type]
            target,
            ssh_dir=tmp_path,
            known_hosts=tmp_path / "other_known_hosts",
            password_provider=lambda: "wrong-password",
            confirm_host_key=lambda _t, _fps: True,
        )
    rejected_message = str(rejected.value)
    assert "SSH password login was rejected" in rejected_message
    assert "no password was saved" in rejected_message
    assert "host key may have changed" not in rejected_message


def test_cancelled_ssh_probe_never_prompts_or_reports_password_rejection(tmp_path: Path) -> None:
    from orbit_backend.cloud.ssh import setup_key_auth

    _key, target = _key_fixture(tmp_path)
    calls: list[str] = []
    cancelled = _ScriptedSshRunner(key_probe=(130, "operation cancelled"))
    with pytest.raises(CloudError) as excinfo:
        setup_key_auth(
            cancelled,  # type: ignore[arg-type]
            target,
            ssh_dir=tmp_path,
            known_hosts=tmp_path / "known_hosts",
            password_provider=lambda: (calls.append("password"), "pw")[1],
            confirm_host_key=lambda _t, _fps: True,
        )
    message = str(excinfo.value)
    assert "operation cancelled" in message
    assert "password login" not in message.lower() and "rejected" not in message.lower()
    assert calls == []
    assert cancelled.password_seen == []

    cancelled_install = _ScriptedSshRunner(
        key_probe=(255, "Permission denied (publickey).\n"),
        password_result=(130, "operation cancelled"),
    )
    with pytest.raises(CloudError) as install_exc:
        setup_key_auth(
            cancelled_install,  # type: ignore[arg-type]
            target,
            ssh_dir=tmp_path,
            known_hosts=tmp_path / "known_hosts_install",
            password_provider=lambda: "pw",
            confirm_host_key=lambda _t, _fps: True,
        )
    install_message = str(install_exc.value)
    assert "operation cancelled" in install_message
    assert "rejected" not in install_message.lower()
    assert "password is wrong" not in install_message.lower()
    assert "no password was saved" in install_message
