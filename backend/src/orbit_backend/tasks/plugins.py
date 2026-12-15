"""Controlled Python Plugin loader for TaskComponentRef ``plugin://`` refs.

Security boundary (security-and-reliability.md §1.2):
- Load only from ``<workspace>/plugins/`` (whitelist root).
- Record SHA-256 of the resolved source file.
- Import / symbol checks run in an isolated subprocess, not the FastAPI process.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PLUGIN_URI_RE = re.compile(
    r"^plugin://(?P<module>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
    r":(?P<symbol>[A-Za-z_][A-Za-z0-9_]*)$"
)

_WORKER_TIMEOUT_SEC = 10


class PluginLoadError(ValueError):
    """Raised when a plugin URI is rejected or fails isolated validation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PluginRef:
    uri: str
    module: str
    symbol: str
    source_path: Path
    sha256: str


def parse_plugin_uri(uri: str) -> tuple[str, str]:
    match = PLUGIN_URI_RE.fullmatch(uri.strip())
    if match is None:
        raise PluginLoadError(
            "plugin_uri_invalid",
            f"invalid plugin URI (expected plugin://<module>:<symbol>): {uri!r}",
        )
    return match.group("module"), match.group("symbol")


def resolve_plugin_source(plugins_root: Path, module: str) -> Path:
    """Map a dotted module name to a file under the whitelist root."""
    root = plugins_root.resolve()
    parts = module.split(".")
    if any(part in ("", ".", "..") for part in parts):
        raise PluginLoadError("plugin_module_invalid", f"invalid plugin module path: {module!r}")

    candidate_file = root.joinpath(*parts).with_suffix(".py")
    candidate_pkg = root.joinpath(*parts, "__init__.py")
    if candidate_file.is_file():
        source = candidate_file
    elif candidate_pkg.is_file():
        source = candidate_pkg
    else:
        raise PluginLoadError(
            "plugin_not_found",
            f"plugin module {module!r} not found under whitelist {root}",
        )

    resolved = source.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PluginLoadError(
            "plugin_outside_whitelist",
            f"plugin path escapes whitelist root: {resolved}",
        ) from exc
    if resolved.is_symlink():
        raise PluginLoadError("plugin_symlink_rejected", f"plugin source must not be a symlink: {resolved}")
    return resolved


def load_plugin_ref(uri: str, *, plugins_root: Path) -> PluginRef:
    """Resolve, hash, and subprocess-validate a ``plugin://`` reference."""
    module, symbol = parse_plugin_uri(uri)
    root = plugins_root.resolve()
    if not root.is_dir():
        raise PluginLoadError("plugin_root_missing", f"plugins whitelist directory missing: {root}")

    source = resolve_plugin_source(root, module)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    _validate_in_subprocess(plugins_root=root, module=module, symbol=symbol)
    return PluginRef(uri=uri, module=module, symbol=symbol, source_path=source, sha256=digest)


def _validate_in_subprocess(*, plugins_root: Path, module: str, symbol: str) -> None:
    """Import the module and assert ``symbol`` exists inside a short-lived child process."""
    payload = {
        "plugins_root": str(plugins_root),
        "module": module,
        "symbol": symbol,
    }
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "orbit_backend.tasks.plugin_worker"],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=_WORKER_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PluginLoadError("plugin_subprocess_timeout", "plugin validation subprocess timed out") from exc

    try:
        result = json.loads(completed.stdout or "")
    except json.JSONDecodeError as exc:
        detail = (completed.stderr or completed.stdout or "").strip() or f"exit {completed.returncode}"
        raise PluginLoadError(
            "plugin_subprocess_failed",
            f"plugin validation failed: {detail}",
        ) from exc

    if not result.get("ok"):
        raise PluginLoadError(
            str(result.get("code") or "plugin_import_failed"),
            str(result.get("message") or "plugin import failed"),
        )
    if completed.returncode != 0:
        raise PluginLoadError(
            "plugin_subprocess_failed",
            f"plugin worker exited {completed.returncode} after reporting success",
        )
