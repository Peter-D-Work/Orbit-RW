"""Parse the SSH login command copied from the Compshare console."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from orbit_backend.cloud.errors import CloudError

_HOST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?$")
_USER_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class SshTarget:
    user: str
    host: str
    port: int = 22
    identity: Path | None = None

    @property
    def destination(self) -> str:
        return f"{self.user}@{self.host}"

    @property
    def instance_id(self) -> str:
        raw = f"{self.user}_{self.host}_{self.port}"
        return re.sub(r"[^A-Za-z0-9_.-]", "_", raw)


def parse_ssh_command(text: str) -> SshTarget:
    """Parse ``ssh -p <port> <user>@<host>`` (also accepts ``<user>@<host> -p <port>``).

    Only ``-p``, ``-i`` and ``-l`` are accepted; other ssh options are rejected so
    a pasted string cannot smuggle a ProxyCommand or disable host-key checks.
    """
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        raise CloudError(f"cannot parse ssh command: {exc}") from exc
    if not tokens or tokens[0] != "ssh":
        raise CloudError('expected an ssh command like: ssh -p 23 root@<host>')

    port = 22
    user: str | None = None
    host: str | None = None
    identity: Path | None = None
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token in ("-p", "-i", "-l"):
            if index + 1 >= len(tokens):
                raise CloudError(f"option {token} needs a value")
            value = tokens[index + 1]
            if token == "-p":
                try:
                    port = int(value)
                except ValueError as exc:
                    raise CloudError(f"invalid port: {value!r}") from exc
                if not 1 <= port <= 65535:
                    raise CloudError(f"port out of range: {port}")
            elif token == "-i":
                identity = Path(value).expanduser()
            else:
                user = value
            index += 2
            continue
        if token.startswith("-"):
            raise CloudError(f"unsupported ssh option: {token}")
        if host is not None:
            raise CloudError(f"unexpected extra argument: {token}")
        if "@" in token:
            raw_user, _, raw_host = token.partition("@")
            if not raw_user or not raw_host:
                raise CloudError(f"invalid destination: {token}")
            if user is not None and raw_user != user:
                raise CloudError("conflicting ssh user")
            user = raw_user
            host = raw_host
        else:
            host = token
        index += 1

    if host is None:
        raise CloudError("missing host in ssh command")
    if user is None:
        raise CloudError("missing user in ssh command (expected user@host)")
    if not _USER_RE.match(user):
        raise CloudError(f"invalid ssh user: {user!r}")
    if not _HOST_RE.match(host):
        raise CloudError(f"invalid host: {host!r}")
    return SshTarget(user=user, host=host, port=port, identity=identity)
