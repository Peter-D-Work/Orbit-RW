"""SSH, key setup, askpass and rsync helpers for orbit-cloud.

Security invariants:
- SSH host keys use ``StrictHostKeyChecking=accept-new`` (trust on first use,
  then reject changed keys). ``StrictHostKeyChecking=no`` is never emitted.
- Passwords only ever live in the environment of the single askpass ssh child;
  they are never stored in state, argv, or logs.
- Every remote shell value is quoted with ``shlex.quote``.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from orbit_backend.cloud.errors import CloudError
from orbit_backend.cloud.target import SshTarget

DEFAULT_KEY_NAME = "orbit_cloud_ed25519"


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str


class Runner:
    """Thin subprocess wrapper. argv is always a list; secrets never go in argv."""

    def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> CommandResult:
        merged_env = None
        if env is not None:
            merged_env = {**os.environ, **env}
        try:
            proc = subprocess.run(
                argv,
                env=merged_env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return CommandResult(tuple(argv), proc.returncode, proc.stdout, proc.stderr)
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return CommandResult(tuple(argv), 124, stdout, f"command timed out after {timeout}s")
        except OSError as exc:
            return CommandResult(tuple(argv), 127, "", str(exc))


def q(value: str) -> str:
    """Quote one remote shell value."""
    return shlex.quote(value)


def _ssh_prefix(
    target: SshTarget,
    *,
    key_path: Path | None,
    batch_mode: bool = True,
    heartbeat: tuple[int, int] = (30, 3),
) -> list[str]:
    argv = ["ssh", "-T"]
    if batch_mode:
        argv += ["-o", "BatchMode=yes"]
    else:
        argv += [
            "-o", "BatchMode=no",
            "-o", "NumberOfPasswordPrompts=1",
            "-o", "PreferredAuthentications=password,keyboard-interactive",
            "-o", "PubkeyAuthentication=no",
        ]
    argv += [
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"ServerAliveInterval={int(heartbeat[0])}",
        "-o", f"ServerAliveCountMax={int(heartbeat[1])}",
        "-o", "ConnectTimeout=15",
    ]
    if key_path is not None:
        argv += ["-o", "IdentitiesOnly=yes", "-i", str(key_path)]
    argv += ["-p", str(target.port)]
    return argv


def build_ssh_argv(
    target: SshTarget,
    key_path: Path | None,
    remote_command: str,
    *,
    batch_mode: bool = True,
    heartbeat: tuple[int, int] = (30, 3),
) -> list[str]:
    argv = _ssh_prefix(target, key_path=key_path, batch_mode=batch_mode, heartbeat=heartbeat)
    argv += [target.destination, remote_command]
    return argv


@contextmanager
def _askpass_env(password: str) -> Iterator[dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="orbit-cloud-askpass-") as tmp:
        script = Path(tmp) / "askpass.sh"
        script.write_text("#!/bin/sh\nprintf '%s\\n' \"$ORBIT_CLOUD_SSH_PASSWORD\"\n", encoding="utf-8")
        script.chmod(0o700)
        yield {
            "SSH_ASKPASS": str(script),
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": "orbit-cloud",
            "ORBIT_CLOUD_SSH_PASSWORD": password,
        }


def run_remote(
    runner: Runner,
    target: SshTarget,
    key_path: Path,
    remote_command: str,
    *,
    timeout: float = 120.0,
    heartbeat: tuple[int, int] = (30, 3),
) -> CommandResult:
    argv = build_ssh_argv(target, key_path, remote_command, batch_mode=True, heartbeat=heartbeat)
    return runner.run(argv, timeout=timeout)


def _ensure_local_keypair(runner: Runner, target: SshTarget, ssh_dir: Path) -> tuple[Path, str]:
    if target.identity is not None:
        key = target.identity
        if not key.is_file():
            raise CloudError(f"identity file does not exist: {key}")
    else:
        ssh_dir.mkdir(parents=True, exist_ok=True)
        try:
            ssh_dir.chmod(0o700)
        except OSError:
            pass
        key = ssh_dir / DEFAULT_KEY_NAME
    pub = key.with_name(key.name + ".pub")
    if not key.exists():
        result = runner.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "orbit-cloud", "-f", str(key)],
            timeout=30.0,
        )
        if result.returncode != 0:
            raise CloudError(f"ssh-keygen failed: {result.stderr.strip() or 'unknown error'}")
        try:
            key.chmod(0o600)
        except OSError:
            pass
    if pub.is_file():
        pubkey = pub.read_text(encoding="utf-8").strip()
    else:
        result = runner.run(["ssh-keygen", "-y", "-f", str(key)], timeout=30.0)
        if result.returncode != 0 or not result.stdout.strip():
            raise CloudError(
                f"no public key next to {key}; passphrase-protected identity files need a .pub file"
            )
        pubkey = result.stdout.strip()
    if not pubkey.startswith(("ssh-", "ecdsa-", "sk-")):
        raise CloudError("unexpected public key format")
    return key, pubkey


def key_auth_works(
    runner: Runner,
    target: SshTarget,
    key_path: Path,
    *,
    heartbeat: tuple[int, int] = (30, 3),
) -> bool:
    argv = build_ssh_argv(target, key_path, "true", batch_mode=True, heartbeat=heartbeat)
    return runner.run(argv, timeout=20.0).returncode == 0


def authorized_keys_command(pubkey: str) -> str:
    """Remote command that idempotently appends a public key (value quoted)."""
    return (
        "umask 077; mkdir -p ~/.ssh; touch ~/.ssh/authorized_keys; "
        "chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys; "
        f"grep -qxF {q(pubkey)} ~/.ssh/authorized_keys || "
        f"printf '%s\\n' {q(pubkey)} >> ~/.ssh/authorized_keys"
    )


def setup_key_auth(
    runner: Runner,
    target: SshTarget,
    *,
    ssh_dir: Path,
    password_provider: Callable[[], str],
    heartbeat: tuple[int, int] = (30, 3),
) -> tuple[Path, bool]:
    """Ensure key-based login works. Returns (key_path, already_configured).

    If the key is not accepted yet, request the one-time password through
    ``password_provider`` and install the public key over a password ssh call
    whose password is passed only via an askpass environment variable.
    """
    key, pubkey = _ensure_local_keypair(runner, target, ssh_dir)
    if key_auth_works(runner, target, key, heartbeat=heartbeat):
        return key, True

    password = password_provider()
    if not password:
        raise CloudError("SSH password is required the first time to install the local public key")
    argv = build_ssh_argv(
        target,
        None,
        authorized_keys_command(pubkey),
        batch_mode=False,
        heartbeat=heartbeat,
    )
    with _askpass_env(password) as env:
        result = runner.run(argv, env=env, timeout=30.0)
    del password
    if result.returncode != 0:
        raise CloudError(
            "password login failed (host key may have changed or the password is wrong); "
            "no password was saved"
        )
    if not key_auth_works(runner, target, key, heartbeat=heartbeat):
        raise CloudError("public key install completed but key login still fails")
    return key, False


def ssh_rsh_string(target: SshTarget, key_path: Path, *, heartbeat: tuple[int, int] = (30, 3)) -> str:
    prefix = _ssh_prefix(target, key_path=key_path, batch_mode=True, heartbeat=heartbeat)
    return " ".join(shlex.quote(arg) for arg in prefix)


def build_rsync_argv(
    target: SshTarget,
    key_path: Path,
    *,
    source: str,
    destination: str,
    excludes: tuple[str, ...] = (),
    delete: bool = False,
    heartbeat: tuple[int, int] = (30, 3),
) -> list[str]:
    """Build an rsync argv. ``-s`` (--protect-args) keeps remote paths unexpanded."""
    argv = ["rsync", "-az", "-s"]
    if delete:
        argv.append("--delete")
    for pattern in excludes:
        argv.append(f"--exclude={pattern}")
    argv += ["-e", ssh_rsh_string(target, key_path, heartbeat=heartbeat), source, destination]
    return argv
