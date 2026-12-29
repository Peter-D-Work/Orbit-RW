"""Unit tests for orbit-cloud parsing, platform facts, quoting and ssh argv."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from orbit_backend.cloud.errors import CloudError
from orbit_backend.cloud.platform import COMPSHARE
from orbit_backend.cloud.ssh import (
    _askpass_env,
    authorized_keys_command,
    build_rsync_argv,
    build_ssh_argv,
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
        "",
    ],
)
def test_parse_ssh_command_rejects_unsafe_or_invalid(command: str) -> None:
    with pytest.raises(CloudError):
        parse_ssh_command(command)


def test_platform_facts_come_from_docs() -> None:
    assert COMPSHARE.data_disk_candidates == ("/cloud", "/data")
    assert "compshare.cn" in COMPSHARE.recycle_notes[0]
    assert "7" in COMPSHARE.recycle_notes[0]
    assert COMPSHARE.cuda_requirement == "12.8"
    assert COMPSHARE.mirror_env()["UV_DEFAULT_INDEX"].startswith("https://")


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


def test_ssh_argv_verifies_host_keys_and_disables_tty() -> None:
    target = SshTarget("root", "1.2.3.4", 23)
    argv = build_ssh_argv(target, Path("/tmp/k"), "echo hi", heartbeat=(30, 3))
    assert argv[0] == "ssh"
    assert "StrictHostKeyChecking=accept-new" in argv
    assert "StrictHostKeyChecking=no" not in argv
    assert "BatchMode=yes" in argv
    assert "StrictHostKeyChecking=accept-new" in argv
    assert argv[-2] == "root@1.2.3.4" and argv[-1] == "echo hi"
    assert "-p" in argv and argv[argv.index("-p") + 1] == "23"
    assert "IdentitiesOnly=yes" in argv

    password_argv = build_ssh_argv(target, None, "cmd", batch_mode=False)
    assert "BatchMode=no" in password_argv
    assert "StrictHostKeyChecking=accept-new" in password_argv
    assert "PubkeyAuthentication=no" in password_argv


def test_rsync_argv_quotes_and_protects_args() -> None:
    target = SshTarget("root", "1.2.3.4", 23)
    argv = build_rsync_argv(
        target,
        Path("/tmp/my key"),
        source="/repo/",
        destination="root@1.2.3.4:/cloud/orbit-rw/code/",
        excludes=(".env", "*.db"),
        delete=True,
    )
    assert argv[:3] == ["rsync", "-az", "-s"]
    assert "--delete" in argv
    assert "--exclude=.env" in argv and "--exclude=*.db" in argv
    rsh = argv[argv.index("-e") + 1]
    assert "StrictHostKeyChecking=accept-new" in rsh
    assert "StrictHostKeyChecking=no" not in rsh
    assert "/tmp/my key" not in rsh.split("'")[0] or "'" in rsh


def test_remote_values_are_quoted() -> None:
    nasty = "a b; rm -rf / $(whoami) 'quote'"
    assert q(nasty) == shlex.quote(nasty)
    command = authorized_keys_command("ssh-ed25519 AAAA test'$(x)")
    assert "grep -qxF 'ssh-ed25519 AAAA test'\"'\"'$(x)'" in command
    assert ">> ~/.ssh/authorized_keys" in command


def test_askpass_env_provides_password_without_argv(tmp_path: Path) -> None:
    import os
    import subprocess

    secret = "pw-with-'quotes'-$x"
    with _askpass_env(secret) as env:
        assert secret not in " ".join(env["SSH_ASKPASS"])
        out = subprocess.run(
            [env["SSH_ASKPASS"]],
            env={**os.environ, **env},
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout == secret + "\n"


def test_tunnel_argv_binds_loopback_only() -> None:
    target = SshTarget("root", "1.2.3.4", 23)
    argv = build_tunnel_argv(target, Path("/tmp/k"), local_port=8190, remote_port=8090)
    assert "-N" in argv
    forward = argv[argv.index("-L") + 1]
    assert forward == "127.0.0.1:8190:127.0.0.1:8090"
    assert "ExitOnForwardFailure=yes" in argv
    assert "StrictHostKeyChecking=accept-new" in argv
    assert "StrictHostKeyChecking=no" not in argv
    assert "BatchMode=yes" in argv
    assert argv[-1] == "root@1.2.3.4"
