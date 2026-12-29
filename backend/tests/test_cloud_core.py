"""Unit tests for orbit-cloud parsing, platform facts, quoting and ssh argv."""

from __future__ import annotations

import base64
import hashlib
import os
import shlex
import stat
import subprocess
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
    assert "ORBIT_SHUTDOWN_REQUESTED" in COMPSHARE.shutdown_remote_command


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
        out = subprocess.run(
            [str(script)],
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout == secret + "\n"
        assert not secret_file.exists()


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
