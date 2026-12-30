"""SSH, host-key trust, key setup, askpass and rsync helpers for orbit-cloud.

Security invariants:
- Host keys are fetched once, their SHA256 fingerprints are shown to the user
  for explicit confirmation, and all later connections use
  ``StrictHostKeyChecking=yes`` against an orbit-cloud-owned known_hosts file
  with ``UserKnownHostsFile`` and ``GlobalKnownHostsFile`` pinned on the
  command line so user ssh config cannot disable verification.
- The password is handed only to the short-lived askpass helper through a
  0600 file that the helper deletes after reading; it is never placed in the
  environment of ssh itself (which ProxyCommand etc. would inherit), argv,
  state, or logs.
- Every remote shell value is quoted with ``shlex.quote``.
"""

from __future__ import annotations

import atexit
import base64
import binascii
import hashlib
import os
import shlex
import shutil
import signal
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from orbit_backend.cloud.errors import CloudError
from orbit_backend.cloud.target import SshTarget

DEFAULT_KEY_NAME = "orbit_cloud_ed25519"
ASKPASS_TEMP_PREFIX = "orbit-cloud-askpass-"
HOSTKEY_FETCH_TEMP_PREFIX = "orbit-cloud-hostkey-"
# Small-packet key exchange: avoids hangs at SSH2_MSG_KEX_ECDH_REPLY behind
# proxy TUN interfaces with large MTUs (observed on WSL2). Still a modern,
# strong ECDH exchange; host-key verification is unchanged.
SMALL_PACKET_KEX = "curve25519-sha256"
SMALL_PACKET_KEX_OPTION = f"KexAlgorithms={SMALL_PACKET_KEX}"
_TRANSPORT_FAILURE_PATTERNS = (
    "connection timed out",
    "operation timed out",
    "connection refused",
    "no route to host",
    "network is unreachable",
    "could not resolve hostname",
    "name or service not known",
    "temporary failure in name resolution",
    "connection reset",
    "connection closed",
    "closed by remote host",
    "broken pipe",
    "software caused connection abort",
    "kex_exchange_identification",
    "expecting ssh2_msg_kex",
    "banner exchange",
    "ssh: connect to host",
    "connection failed",
    "no response from server",
    "timeout, server",
)

HostKeyConfirmer = Callable[[SshTarget, list[tuple[str, str]]], bool]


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


def known_hosts_entry(target: SshTarget) -> str:
    if int(target.port) == 22:
        return target.host
    return f"[{target.host}]:{int(target.port)}"


def _known_hosts_has(known_hosts: Path, entry: str) -> bool:
    if not known_hosts.is_file():
        return False
    try:
        lines = known_hosts.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.split()[0] == entry:
            return True
    return False


def _fingerprint(key_b64: str) -> str:
    try:
        blob = base64.b64decode(key_b64.strip(), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise CloudError("ssh-keyscan returned an invalid host key") from exc
    digest = base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
    return f"SHA256:{digest}"


def _usable_host_keys(text: str) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        if len(fields) < 3:
            continue
        key_type, key_b64 = fields[1], fields[2]
        if key_type.startswith("ssh-") or key_type.startswith("ecdsa-") or key_type.startswith("sk-"):
            keys.append((key_type, key_b64))
    return keys


def _clip_text(text: str, limit: int = 240) -> str:
    collapsed = " ".join(text.strip().split())
    return collapsed[-limit:]


def _looks_like_cancellation(result: CommandResult) -> bool:
    return result.returncode == 130 or "operation cancelled" in result.stderr.lower()


def _looks_like_transport_failure(result: CommandResult) -> bool:
    if result.returncode == 124:
        return True
    lowered = result.stderr.lower()
    return any(pattern in lowered for pattern in _TRANSPORT_FAILURE_PATTERNS)


def _fetch_host_keys_via_ssh(runner: Runner, target: SshTarget) -> tuple[CommandResult, list[tuple[str, str]]]:
    """Fetch host keys with the small-packet KEX into a throwaway known_hosts file."""
    temp_dir = Path(tempfile.mkdtemp(prefix=HOSTKEY_FETCH_TEMP_PREFIX))
    try:
        try:
            temp_dir.chmod(0o700)
        except OSError:
            pass
        temp_known_hosts = temp_dir / "known_hosts"
        argv = [
            "ssh",
            "-T",
            "-o", "BatchMode=yes",
            "-o", "NumberOfPasswordPrompts=0",
            "-o", "PreferredAuthentications=publickey",
            "-o", "PubkeyAuthentication=yes",
            "-o", "PasswordAuthentication=no",
            "-o", "KbdInteractiveAuthentication=no",
            "-o", "IdentitiesOnly=yes",
            "-o", "IdentityFile=/dev/null",
            "-o", "IdentityAgent=none",
            "-o", "StrictHostKeyChecking=no",
            "-o", "HashKnownHosts=no",
            "-o", "UpdateHostKeys=no",
            "-o", f"UserKnownHostsFile={temp_known_hosts}",
            "-o", "GlobalKnownHostsFile=/dev/null",
            "-o", SMALL_PACKET_KEX_OPTION,
            "-o", "ConnectTimeout=15",
            "-p", str(target.port),
            target.destination,
            "true",
        ]
        result = runner.run(argv, timeout=20.0)
        try:
            text = temp_known_hosts.read_text(encoding="utf-8", errors="replace")
        except OSError:
            text = ""
        return result, _usable_host_keys(text)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def ensure_host_key_trusted(
    runner: Runner,
    target: SshTarget,
    known_hosts: Path,
    confirm_host_key: HostKeyConfirmer,
) -> bool:
    """Ensure the orbit-cloud known_hosts file pins this host key.

    Returns True when a new key was fetched and confirmed, False when the host
    was already pinned (subsequent ssh connections still verify with
    StrictHostKeyChecking=yes and will fail on key changes).
    """
    entry = known_hosts_entry(target)
    if _known_hosts_has(known_hosts, entry):
        return False

    scan = runner.run(
        ["ssh-keyscan", "-T", "5", "-p", str(target.port), target.host],
        timeout=10.0,
    )
    keys = _usable_host_keys(scan.stdout) if scan.returncode == 0 else []
    failure_detail = _clip_text(scan.stderr.strip() or scan.stdout.strip())
    transport_failure = _looks_like_transport_failure(scan)
    if not keys:
        # ssh-keyscan cannot set KexAlgorithms. Retry with an ssh-based fetch
        # that uses the small-packet KEX; StrictHostKeyChecking=no is only used
        # with a throwaway known_hosts file and no authentication, and the key
        # is shown to the user for explicit fingerprint confirmation below.
        fallback, fallback_keys = _fetch_host_keys_via_ssh(runner, target)
        if fallback_keys:
            keys = fallback_keys
        else:
            detail = _clip_text(
                fallback.stderr.strip() or fallback.stdout.strip() or failure_detail
            )
            if transport_failure or _looks_like_transport_failure(fallback):
                raise CloudError(
                    f"could not fetch SSH host key from {target.host}:{target.port}: "
                    f"SSH connection failed or timed out ({detail or 'no response'})"
                )
            raise CloudError(
                f"could not fetch SSH host key from {target.host}:{target.port}: "
                f"{detail or 'ssh-keyscan failed'}"
            )
    if not keys:
        raise CloudError(f"ssh-keyscan returned no usable host key for {target.host}:{target.port}")

    def _key_rank(item: tuple[str, str]) -> int:
        key_type = item[0]
        if key_type == "ssh-ed25519":
            return 0
        if key_type.startswith("ecdsa-sha2-"):
            return 1
        if key_type.startswith("ssh-rsa"):
            return 2
        return 3

    key_type, key_b64 = sorted(keys, key=_key_rank)[0]
    fingerprint = _fingerprint(key_b64)
    if not confirm_host_key(target, [(key_type, fingerprint)]):
        raise CloudError("host key was not confirmed; aborted before sending any password")
    known_hosts.parent.mkdir(parents=True, exist_ok=True)
    try:
        known_hosts.parent.chmod(0o700)
    except OSError:
        pass
    needs_newline = known_hosts.is_file() and known_hosts.stat().st_size > 0 and not known_hosts.read_bytes().endswith(b"\n")
    with open(known_hosts, "a", encoding="utf-8") as handle:
        if needs_newline:
            handle.write("\n")
        handle.write(f"{entry} {key_type} {key_b64}\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        known_hosts.chmod(0o600)
    except OSError:
        pass
    return True


def forget_host_key(known_hosts: Path, target: SshTarget) -> bool:
    """Remove the pinned host key entry so the next connect re-confirms it."""
    entry = known_hosts_entry(target)
    if not known_hosts.is_file():
        return False
    try:
        lines = known_hosts.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return False
    kept: list[str] = []
    removed = False
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and stripped.split()[0] == entry:
            removed = True
            continue
        if stripped:
            kept.append(line)
    if not removed:
        return False
    tmp = known_hosts.with_name(f".{known_hosts.name}.tmp-{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as handle:
        if kept:
            handle.write("\n".join(kept) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(tmp, 0o600)
    os.replace(tmp, known_hosts)
    return True


def _ssh_prefix(
    target: SshTarget,
    *,
    key_path: Path | None,
    known_hosts: Path,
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
        "-o", "StrictHostKeyChecking=yes",
        "-o", f"UserKnownHostsFile={known_hosts}",
        "-o", "GlobalKnownHostsFile=/dev/null",
        "-o", SMALL_PACKET_KEX_OPTION,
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
    known_hosts: Path,
    batch_mode: bool = True,
    heartbeat: tuple[int, int] = (30, 3),
) -> list[str]:
    argv = _ssh_prefix(
        target,
        key_path=key_path,
        known_hosts=known_hosts,
        batch_mode=batch_mode,
        heartbeat=heartbeat,
    )
    argv += [target.destination, remote_command]
    return argv


@contextmanager
def _askpass_env(password: str) -> Iterator[dict[str, str]]:
    """Provide ssh with an askpass helper that reads a short-lived 0600 file.

    The secret is not in the returned environment (only the helper script path
    is). The file stays readable for repeated askpass prompts during the
    context and is removed on exit or on termination signals.
    """
    tmp_path = Path(tempfile.mkdtemp(prefix=ASKPASS_TEMP_PREFIX))
    try:
        tmp_path.chmod(0o700)
    except OSError:
        pass
    secret_file = tmp_path / "secret"
    secret_file.write_text(password + ("\n" if not password.endswith("\n") else ""), encoding="utf-8")
    secret_file.chmod(0o600)
    script = tmp_path / "askpass.sh"
    quoted_secret = shlex.quote(str(secret_file))
    script.write_text(
        "#!/bin/sh\n"
        f"SECRET_FILE={quoted_secret}\n"
        'if [ -f "$SECRET_FILE" ]; then\n'
        '  cat "$SECRET_FILE"\n'
        "fi\n",
        encoding="utf-8",
    )
    script.chmod(0o700)

    def _cleanup() -> None:
        shutil.rmtree(tmp_path, ignore_errors=True)

    atexit.register(_cleanup)
    previous_handlers: dict[int, object] = {}
    if threading.current_thread() is threading.main_thread():
        def _handle_signal(signum: int, _frame: object) -> None:
            _cleanup()
            for sig, old in previous_handlers.items():
                try:
                    signal.signal(sig, old)  # type: ignore[arg-type]
                except (OSError, ValueError):
                    pass
            raise SystemExit(128 + signum)

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT):
            try:
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except (OSError, ValueError):
                previous_handlers.pop(sig, None)
    try:
        yield {
            "SSH_ASKPASS": str(script),
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": "orbit-cloud",
        }
    finally:
        atexit.unregister(_cleanup)
        for sig, old in previous_handlers.items():
            try:
                signal.signal(sig, old)  # type: ignore[arg-type]
            except (OSError, ValueError):
                pass
        _cleanup()


def run_remote(
    runner: Runner,
    target: SshTarget,
    key_path: Path,
    remote_command: str,
    *,
    known_hosts: Path,
    timeout: float = 120.0,
    heartbeat: tuple[int, int] = (30, 3),
) -> CommandResult:
    argv = build_ssh_argv(
        target,
        key_path,
        remote_command,
        known_hosts=known_hosts,
        batch_mode=True,
        heartbeat=heartbeat,
    )
    return runner.run(argv, timeout=timeout)


def _validate_pubkey(raw: str) -> str:
    if "\x00" in raw:
        raise CloudError("public key contains a NUL byte")
    stripped = raw.strip()
    lines = stripped.splitlines()
    if len(lines) != 1:
        raise CloudError("public key must be exactly one line")
    line = lines[0].strip()
    if not line or line.startswith("-"):
        raise CloudError("public key is empty or malformed")
    fields = line.split()
    if len(fields) < 2 or not fields[0].startswith(("ssh-", "ecdsa-", "sk-")):
        raise CloudError("public key is malformed")
    return line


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
        raw = pub.read_text(encoding="utf-8")
    else:
        result = runner.run(["ssh-keygen", "-y", "-f", str(key)], timeout=30.0)
        if result.returncode != 0 or not result.stdout.strip():
            raise CloudError(
                f"no public key next to {key}; passphrase-protected identity files need a .pub file"
            )
        raw = result.stdout
    return key, _validate_pubkey(raw)


def _looks_like_host_key_failure(stderr: str) -> bool:
    lowered = stderr.lower()
    return (
        "host key verification failed" in lowered
        or "remote host identification has changed" in lowered
        or "host key is known" in lowered
    )


def _key_auth_result(
    runner: Runner,
    target: SshTarget,
    key_path: Path,
    *,
    known_hosts: Path,
    heartbeat: tuple[int, int] = (30, 3),
) -> CommandResult:
    argv = build_ssh_argv(
        target,
        key_path,
        "true",
        known_hosts=known_hosts,
        batch_mode=True,
        heartbeat=heartbeat,
    )
    return runner.run(argv, timeout=20.0)


def key_auth_works(
    runner: Runner,
    target: SshTarget,
    key_path: Path,
    *,
    known_hosts: Path,
    heartbeat: tuple[int, int] = (30, 3),
) -> bool:
    return _key_auth_result(runner, target, key_path, known_hosts=known_hosts, heartbeat=heartbeat).returncode == 0


def authorized_keys_command(pubkey: str) -> str:
    """Remote command that idempotently appends a one-line public key."""
    line = _validate_pubkey(pubkey)
    return (
        "umask 077; mkdir -p ~/.ssh; touch ~/.ssh/authorized_keys; "
        "chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys; "
        f"grep -qxF {q(line)} ~/.ssh/authorized_keys || "
        f"printf '%s\\n' {q(line)} >> ~/.ssh/authorized_keys"
    )


def setup_key_auth(
    runner: Runner,
    target: SshTarget,
    *,
    ssh_dir: Path,
    known_hosts: Path,
    password_provider: Callable[[], str],
    confirm_host_key: HostKeyConfirmer,
    heartbeat: tuple[int, int] = (30, 3),
) -> tuple[Path, bool]:
    """Pin/verify the host key and ensure key-based login works.

    Returns (key_path, already_configured).
    """
    ensure_host_key_trusted(runner, target, known_hosts, confirm_host_key)
    key, pubkey = _ensure_local_keypair(runner, target, ssh_dir)
    first = _key_auth_result(runner, target, key, known_hosts=known_hosts, heartbeat=heartbeat)
    if first.returncode == 0:
        return key, True
    if _looks_like_host_key_failure(first.stderr):
        raise CloudError(
            "host key verification failed: the pinned key in "
            f"{known_hosts} does not match the server; refusing to send credentials. "
            'If the instance was rebuilt, run `orbit-cloud forget-host "ssh -p <port> <user>@<host>"` '
            "and reconnect to confirm the new key"
        )
    if _looks_like_cancellation(first):
        raise CloudError("operation cancelled while checking key login; no password was requested or saved")
    if _looks_like_transport_failure(first):
        detail = _clip_text(first.stderr) or "connection timed out"
        raise CloudError(
            f"SSH connection to {target.destination}:{target.port} failed while checking key login "
            f"({detail}); no password was requested or saved. Check the network/proxy and retry"
        )

    password = password_provider()
    if not password:
        raise CloudError("SSH password is required the first time to install the local public key")
    argv = build_ssh_argv(
        target,
        None,
        authorized_keys_command(pubkey),
        known_hosts=known_hosts,
        batch_mode=False,
        heartbeat=heartbeat,
    )
    with _askpass_env(password) as env:
        result = runner.run(argv, env=env, timeout=30.0)
    del password
    if result.returncode != 0:
        if _looks_like_host_key_failure(result.stderr):
            raise CloudError(
                "host key verification failed while installing the public key; no password was saved"
            )
        if _looks_like_cancellation(result):
            raise CloudError("operation cancelled while installing the public key; no password was saved")
        if _looks_like_transport_failure(result):
            detail = _clip_text(result.stderr) or "connection timed out"
            raise CloudError(
                f"SSH connection to {target.destination}:{target.port} failed while installing the public key "
                f"({detail}); no password was saved. Check the network/proxy and retry"
            )
        raise CloudError(
            "SSH password login was rejected (the password is wrong or password login is disabled); "
            "no password was saved"
        )
    second = _key_auth_result(runner, target, key, known_hosts=known_hosts, heartbeat=heartbeat)
    if second.returncode != 0:
        if _looks_like_host_key_failure(second.stderr):
            raise CloudError("host key verification failed after public key install")
        if _looks_like_cancellation(second):
            raise CloudError("operation cancelled after installing the public key")
        if _looks_like_transport_failure(second):
            detail = _clip_text(second.stderr) or "connection timed out"
            raise CloudError(
                f"SSH connection to {target.destination}:{target.port} failed after installing the public key "
                f"({detail}); the key may already be installed, check the network/proxy and retry"
            )
        raise CloudError("public key install completed but key login still fails")
    return key, False


def ssh_rsh_string(
    target: SshTarget,
    key_path: Path,
    *,
    known_hosts: Path,
    heartbeat: tuple[int, int] = (30, 3),
) -> str:
    prefix = _ssh_prefix(
        target,
        key_path=key_path,
        known_hosts=known_hosts,
        batch_mode=True,
        heartbeat=heartbeat,
    )
    return " ".join(shlex.quote(arg) for arg in prefix)


def build_rsync_argv(
    target: SshTarget,
    key_path: Path,
    *,
    known_hosts: Path,
    source: str,
    destination: str,
    excludes: tuple[str, ...] = (),
    delete: bool = False,
    files_from: Path | None = None,
    heartbeat: tuple[int, int] = (30, 3),
) -> list[str]:
    """Build an rsync argv. ``-s`` (--protect-args) keeps remote paths unexpanded."""
    argv = ["rsync", "-az", "-s"]
    if delete:
        argv.append("--delete")
    if files_from is not None:
        argv += ["--from0", f"--files-from={files_from}"]
    for pattern in excludes:
        argv.append(f"--exclude={pattern}")
    argv += [
        "-e",
        ssh_rsh_string(target, key_path, known_hosts=known_hosts, heartbeat=heartbeat),
        source,
        destination,
    ]
    return argv
