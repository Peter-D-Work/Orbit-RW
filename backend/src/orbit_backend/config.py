"""Runtime settings for the ORBIT backend, loaded from environment variables.

Environment variables:
- ``ORBIT_WORKSPACE``: runtime data root (``orbit.db`` + ``artifacts/``).
  Defaults to ``~/orbit-workspace``.
- ``ORBIT_HOST``: bind address. Defaults to ``127.0.0.1``.
- ``ORW_ACCESS_TOKEN``: bearer token. Mandatory when binding to a non-loopback address.
- ``ORBIT_ENGINE_PYTHON``: optional absolute path to the engine-mjlab Python
  interpreter used for GPU stack diagnostics.
- ``ORBIT_ENGINE_ROOT``: optional path to the ``engine-mjlab`` package root
  (used with ``uv run`` when ``ORBIT_ENGINE_PYTHON`` is unset).
- ``ORBIT_ENGINE_CHECK_TIMEOUT_S``: subprocess timeout for engine env_check
  (default 90).
- ``ORBIT_FRONTEND_DIR``: optional path to a built frontend directory (Vite
  ``dist/``). When set, the backend serves its static files and SPA fallback
  from the same origin. When unset (default) no frontend files are served.
- ``ORBIT_CLOUD_WORKBENCH``: ``1`` when this backend runs on a rented cloud
  instance (set by ``orbit-cloud up``). The UI then labels itself as the cloud
  workbench and cloud instance management endpoints refuse to manage themselves.
"""

from __future__ import annotations

import ipaddress
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

MIN_TOKEN_LENGTH = 16
DEFAULT_BIND_HOST = "127.0.0.1"
LOOPBACK_NAMES = frozenset({"localhost"})
DEFAULT_ENGINE_CHECK_TIMEOUT_S = 90.0


class ConfigError(ValueError):
    """Raised when runtime configuration is invalid or unsafe."""


def is_loopback(host: str) -> bool:
    name = host.strip().strip("[]").lower()
    if name in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True)
class Settings:
    workspace: Path
    bind_host: str = DEFAULT_BIND_HOST
    access_token: str | None = None
    mcp_access_token: str | None = None
    engine_python: Path | None = None
    engine_root: Path | None = None
    engine_check_timeout_s: float = DEFAULT_ENGINE_CHECK_TIMEOUT_S
    frontend_dir: Path | None = None
    cloud_workbench: bool = False

    def __post_init__(self) -> None:
        if not is_loopback(self.bind_host):
            if not self.access_token:
                raise ConfigError("Binding to a non-loopback address requires ORW_ACCESS_TOKEN")
        token = self.access_token
        if token is not None and (len(token) < MIN_TOKEN_LENGTH or any(ch.isspace() for ch in token)):
            raise ConfigError(
                f"ORW_ACCESS_TOKEN must be at least {MIN_TOKEN_LENGTH} characters and contain no whitespace"
            )
        mcp = self.mcp_access_token
        if mcp is not None and (mcp == token or len(mcp) < MIN_TOKEN_LENGTH or any(c.isspace() for c in mcp)):
            raise ConfigError("ORW_MCP_TOKEN must be distinct, sufficiently long and without whitespace")
        if self.engine_check_timeout_s <= 0:
            raise ConfigError("ORBIT_ENGINE_CHECK_TIMEOUT_S must be positive")

    @property
    def db_path(self) -> Path:
        return self.workspace / "orbit.db"

    @property
    def artifacts_root(self) -> Path:
        return self.workspace / "artifacts"

    @property
    def plugins_root(self) -> Path:
        """Whitelist directory for controlled Task Studio Python plugins."""
        return self.workspace / "plugins"

    @property
    def db_url(self) -> str:
        return f"sqlite:///{self.db_path}"

    @property
    def allowed_hosts(self) -> frozenset[str]:
        """Host names accepted in the HTTP ``Host`` / ``Origin`` headers (DNS rebinding guard)."""
        hosts = {"localhost", "127.0.0.1", "::1"}
        if not is_loopback(self.bind_host):
            hosts.add(self.bind_host.strip().strip("[]").lower())
        return frozenset(hosts)

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        source = os.environ if env is None else env
        workspace = source.get("ORBIT_WORKSPACE") or str(Path.home() / "orbit-workspace")
        engine_python_raw = (source.get("ORBIT_ENGINE_PYTHON") or "").strip()
        engine_root_raw = (source.get("ORBIT_ENGINE_ROOT") or "").strip()
        timeout_raw = (source.get("ORBIT_ENGINE_CHECK_TIMEOUT_S") or "").strip()
        frontend_dir_raw = (source.get("ORBIT_FRONTEND_DIR") or "").strip()
        cloud_workbench = (source.get("ORBIT_CLOUD_WORKBENCH") or "").strip().lower() in {"1", "true", "yes", "on"}
        timeout = DEFAULT_ENGINE_CHECK_TIMEOUT_S
        if timeout_raw:
            try:
                timeout = float(timeout_raw)
            except ValueError as exc:
                raise ConfigError("ORBIT_ENGINE_CHECK_TIMEOUT_S must be a number") from exc
        return cls(
            workspace=Path(workspace).expanduser().resolve(),
            bind_host=source.get("ORBIT_HOST") or DEFAULT_BIND_HOST,
            mcp_access_token=(source.get("ORW_MCP_TOKEN") or "").strip() or None,
            access_token=(source.get("ORW_ACCESS_TOKEN") or "").strip() or None,
            # Keep symlinks intact so venv bin/python still discovers its pyvenv.cfg.
            engine_python=(
                Path(os.path.abspath(Path(engine_python_raw).expanduser()))
                if engine_python_raw
                else None
            ),
            engine_root=Path(engine_root_raw).expanduser().resolve() if engine_root_raw else None,
            engine_check_timeout_s=timeout,
            frontend_dir=Path(frontend_dir_raw).expanduser().resolve() if frontend_dir_raw else None,
            cloud_workbench=cloud_workbench,
        )
