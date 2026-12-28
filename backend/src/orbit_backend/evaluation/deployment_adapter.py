"""Pure configuration validation for deployment export adapters (ORW-62).

Control-plane only: mirrors the engine-mjlab adapter request contract without
importing torch / mjlab / warp or the engine package.

Requests (API / MCP / CLI / export spec) may only reference an adapter by safe
name plus an optional JSON ``config`` object. Request-supplied subprocess
commands are rejected. Named subprocess adapters are configured server-side in
``<workspace_root>/deployment_adapters.json`` (or the file named by the
``ORBIT_DEPLOYMENT_ADAPTER_ALLOWLIST`` environment variable); that file is the
trust boundary for external processes and must not be writable through the API.

The adapter context/manifest payload is additive (for example
``joint_pos_semantics``): adapters must ignore unknown keys rather than reject
the payload.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from orbit_backend.evaluation.errors import DeploymentAdapterConfigError

DEFAULT_SUBPROCESS_TIMEOUT_S = 60.0
MAX_SUBPROCESS_TIMEOUT_S = 600.0
MAX_COMMAND_ARGS = 64
MAX_COMMAND_ARG_LENGTH = 1024
MAX_ADAPTER_NAME_LENGTH = 64
MAX_CONFIG_DEPTH = 16
MAX_CONFIG_SERIALIZED_BYTES = 64 * 1024
MAX_ALLOWLIST_ENTRIES = 256
MAX_ENV_ALLOW_ENTRIES = 64
DEPLOYMENT_ADAPTER_ALLOWLIST_ENV = "ORBIT_DEPLOYMENT_ADAPTER_ALLOWLIST"
DEPLOYMENT_ADAPTER_ALLOWLIST_FILENAME = "deployment_adapters.json"
_ALLOWED_REQUEST_KEYS: frozenset[str] = frozenset({"name", "config"})
_ALLOWED_ALLOWLIST_ENTRY_KEYS: frozenset[str] = frozenset(
    {"command", "timeout_seconds", "env_allow"}
)
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SCRIPT_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".sh", ".bash", ".js", ".mjs", ".cjs", ".rb", ".pl", ".ps1"}
)
_REQUEST_COMMAND_MESSAGE = (
    "request-supplied subprocess commands are not allowed; reference a named "
    "adapter from the server-side allowlist (deployment_adapters.json)"
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DeploymentAdapterConfigError(
            "deployment_adapter.name must be a non-empty string"
        )
    if len(value) > MAX_ADAPTER_NAME_LENGTH:
        raise DeploymentAdapterConfigError(
            f"deployment_adapter.name must be at most {MAX_ADAPTER_NAME_LENGTH} characters"
        )
    if (
        "/" in value
        or "\\" in value
        or ".." in value
        or "\x00" in value
        or not _NAME_RE.fullmatch(value)
    ):
        raise DeploymentAdapterConfigError(
            "deployment_adapter.name must be a safe adapter name "
            "(letters, digits, '.', '_', '-'; no path separators or '..')"
        )
    return value


def _has_traversal_segment(value: str) -> bool:
    return any(part == ".." for part in value.replace("\\", "/").split("/"))


def _validate_timeout(raw: Any) -> float:
    if not _is_number(raw):
        raise DeploymentAdapterConfigError(
            "deployment_adapter.timeout_seconds must be a number"
        )
    timeout = float(raw)
    if not math.isfinite(timeout) or timeout <= 0 or timeout > MAX_SUBPROCESS_TIMEOUT_S:
        raise DeploymentAdapterConfigError(
            f"deployment_adapter.timeout_seconds must be in (0, {MAX_SUBPROCESS_TIMEOUT_S}]"
        )
    return timeout


def _validate_config_shape_and_size(raw: Mapping[str, Any]) -> None:
    """Iteratively validate depth/types before any recursive copy/dump."""
    stack: list[tuple[Any, int]] = [(raw, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, Mapping):
            if depth > MAX_CONFIG_DEPTH:
                raise DeploymentAdapterConfigError(
                    f"deployment_adapter.config nesting depth exceeds {MAX_CONFIG_DEPTH}"
                )
            for key, value in node.items():
                if not isinstance(key, str):
                    raise DeploymentAdapterConfigError(
                        "deployment_adapter.config keys must be strings"
                    )
                stack.append((value, depth + 1))
        elif isinstance(node, (list, tuple)):
            if depth > MAX_CONFIG_DEPTH:
                raise DeploymentAdapterConfigError(
                    f"deployment_adapter.config nesting depth exceeds {MAX_CONFIG_DEPTH}"
                )
            for item in node:
                stack.append((item, depth + 1))
        elif node is None or isinstance(node, (bool, str, int)):
            continue
        elif isinstance(node, float):
            if not math.isfinite(node):
                raise DeploymentAdapterConfigError(
                    "deployment_adapter.config must be JSON serializable"
                )
        else:
            raise DeploymentAdapterConfigError(
                "deployment_adapter.config must be JSON serializable"
            )
    try:
        serialized = json.dumps(
            raw, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise DeploymentAdapterConfigError(
            "deployment_adapter.config must be JSON serializable"
        ) from exc
    if len(serialized.encode("utf-8")) > MAX_CONFIG_SERIALIZED_BYTES:
        raise DeploymentAdapterConfigError(
            f"deployment_adapter.config exceeds {MAX_CONFIG_SERIALIZED_BYTES} bytes serialized"
        )


def _validate_config_value(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterConfigError("deployment_adapter.config must be a JSON object")
    _validate_config_shape_and_size(raw)
    return copy.deepcopy(dict(raw))


def _validate_env_allow(raw: Any, *, adapter_name: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise DeploymentAdapterConfigError(
            f"allowlist entry '{adapter_name}'.env_allow must be a list of env var names"
        )
    if len(raw) > MAX_ENV_ALLOW_ENTRIES:
        raise DeploymentAdapterConfigError(
            f"allowlist entry '{adapter_name}'.env_allow has too many entries"
        )
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or len(item) > 128 or not _ENV_NAME_RE.fullmatch(item):
            raise DeploymentAdapterConfigError(
                f"allowlist entry '{adapter_name}'.env_allow contains an invalid env var name"
            )
        if item in seen:
            raise DeploymentAdapterConfigError(
                f"allowlist entry '{adapter_name}'.env_allow contains duplicate '{item}'"
            )
        seen.add(item)
        out.append(item)
    return out


def _validate_command_element(idx: int, item: Any, *, adapter_name: str) -> str:
    field_name = f"allowlist entry '{adapter_name}'.command[{idx}]"
    if not isinstance(item, str) or not item.strip():
        raise DeploymentAdapterConfigError(f"{field_name} must be a non-empty string")
    if (
        len(item) > MAX_COMMAND_ARG_LENGTH
        or "\x00" in item
        or "\n" in item
        or "\r" in item
    ):
        raise DeploymentAdapterConfigError(f"{field_name} contains forbidden control characters")
    if _has_traversal_segment(item):
        raise DeploymentAdapterConfigError(f"{field_name} must not contain '..' path segments")
    return item


def _validate_subprocess_command(
    raw: Any, *, adapter_name: str, workspace_root: Path
) -> list[str]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise DeploymentAdapterConfigError(
            f"allowlist entry '{adapter_name}'.command must be a non-empty argv list"
        )
    if len(raw) > MAX_COMMAND_ARGS:
        raise DeploymentAdapterConfigError(
            f"allowlist entry '{adapter_name}'.command must have at most {MAX_COMMAND_ARGS} entries"
        )
    root = workspace_root.expanduser().resolve()
    out: list[str] = []
    for idx, item in enumerate(raw):
        value = _validate_command_element(idx, item, adapter_name=adapter_name)
        if idx == 0:
            if "/" in value or "\\" in value:
                exe = Path(value)
                if not exe.is_absolute():
                    raise DeploymentAdapterConfigError(
                        f"allowlist entry '{adapter_name}'.command[0] path must be absolute"
                    )
                if not exe.is_file():
                    raise DeploymentAdapterConfigError(
                        f"allowlist entry '{adapter_name}'.command[0] executable missing: {exe}"
                    )
                if not os.access(exe, os.X_OK):
                    raise DeploymentAdapterConfigError(
                        f"allowlist entry '{adapter_name}'.command[0] is not executable: {exe}"
                    )
            elif shutil.which(value) is None:
                raise DeploymentAdapterConfigError(
                    f"allowlist entry '{adapter_name}'.command[0] not found on PATH: {value}"
                )
            out.append(value)
            continue
        if value.startswith("-"):
            out.append(value)
            continue
        candidate = Path(value)
        if candidate.suffix.lower() in _SCRIPT_SUFFIXES:
            if not candidate.is_absolute():
                candidate = root / candidate
            resolved = candidate.resolve()
            try:
                resolved.relative_to(root)
            except ValueError as exc:
                raise DeploymentAdapterConfigError(
                    f"allowlist entry '{adapter_name}' script escapes workspace root: {value}"
                ) from exc
            if not resolved.is_file():
                raise DeploymentAdapterConfigError(
                    f"allowlist entry '{adapter_name}' script missing: {resolved}"
                )
            out.append(str(resolved))
            continue
        out.append(value)
    return out


def resolve_allowlist_path(workspace_root: Path) -> Path:
    raw = os.environ.get(DEPLOYMENT_ADAPTER_ALLOWLIST_ENV)
    if raw is not None and raw.strip():
        candidate = Path(raw.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = workspace_root / candidate
        return candidate.resolve()
    return (workspace_root / DEPLOYMENT_ADAPTER_ALLOWLIST_FILENAME).resolve()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DeploymentAdapterConfigError(
                f"deployment adapter allowlist contains duplicate key: {key}"
            )
        out[key] = value
    return out


def load_subprocess_allowlist(workspace_root: Path) -> dict[str, dict[str, Any]]:
    """Load and strictly validate the server-side named subprocess allowlist."""
    path = resolve_allowlist_path(workspace_root)
    if not path.exists():
        return {}
    if not path.is_file():
        raise DeploymentAdapterConfigError(
            f"deployment adapter allowlist is not a regular file: {path}"
        )
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DeploymentAdapterConfigError(
            f"unable to read deployment adapter allowlist: {path}: {exc}"
        ) from exc
    try:
        raw = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except DeploymentAdapterConfigError:
        raise
    except RecursionError as exc:
        raise DeploymentAdapterConfigError(
            f"deployment adapter allowlist JSON is too deeply nested: {path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise DeploymentAdapterConfigError(
            f"deployment adapter allowlist is not valid JSON: {path}: {exc}"
        ) from exc
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterConfigError(
            "deployment adapter allowlist root must be a JSON object mapping adapter names to entries"
        )
    if len(raw) > MAX_ALLOWLIST_ENTRIES:
        raise DeploymentAdapterConfigError(
            f"deployment adapter allowlist has more than {MAX_ALLOWLIST_ENTRIES} entries"
        )
    entries: dict[str, dict[str, Any]] = {}
    for name, entry in raw.items():
        safe_name = _validate_name(name)
        if not isinstance(entry, Mapping):
            raise DeploymentAdapterConfigError(
                f"allowlist entry '{safe_name}' must be an object"
            )
        unknown = sorted(set(entry.keys()) - _ALLOWED_ALLOWLIST_ENTRY_KEYS)
        if unknown:
            raise DeploymentAdapterConfigError(
                f"allowlist entry '{safe_name}' has unsupported keys: "
                + ", ".join(map(str, unknown))
            )
        if entry.get("command") is None:
            raise DeploymentAdapterConfigError(
                f"allowlist entry '{safe_name}'.command is required"
            )
        command = _validate_subprocess_command(
            entry.get("command"), adapter_name=safe_name, workspace_root=workspace_root
        )
        timeout_seconds = _validate_timeout(
            entry.get("timeout_seconds", DEFAULT_SUBPROCESS_TIMEOUT_S)
        )
        env_allow = _validate_env_allow(entry.get("env_allow"), adapter_name=safe_name)
        entries[safe_name] = {
            "command": command,
            "timeout_seconds": timeout_seconds,
            "env_allow": env_allow,
        }
    return entries


def validate_deployment_adapter_config(
    raw: Any,
    *,
    workspace_root: Path,
) -> dict[str, Any] | None:
    """Validate and normalize a request ``deployment_adapter`` payload.

    Only ``name`` and optional ``config`` are accepted. Returns ``None`` when
    unset so callers omit the field entirely from export specs and responses.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        name = _validate_name(raw)
        config: dict[str, Any] = {}
    elif isinstance(raw, Mapping):
        if "command" in raw:
            raise DeploymentAdapterConfigError(_REQUEST_COMMAND_MESSAGE)
        unknown_keys = sorted(set(raw.keys()) - _ALLOWED_REQUEST_KEYS)
        if unknown_keys:
            raise DeploymentAdapterConfigError(
                "deployment_adapter only accepts 'name' and 'config'; named subprocess "
                "adapters are configured server-side in deployment_adapters.json "
                "(unsupported keys: " + ", ".join(map(str, unknown_keys)) + ")"
            )
        name = _validate_name(raw.get("name"))
        config = _validate_config_value(raw.get("config"))
    else:
        raise DeploymentAdapterConfigError(
            "deployment_adapter must be an adapter name string or an object "
            "with 'name' and optional 'config'"
        )
    # Strictly validate any server-side allowlist file present in the workspace
    # so malformed allowlists fail before an export job is launched.
    load_subprocess_allowlist(workspace_root)
    normalized: dict[str, Any] = {"name": name}
    if config:
        normalized["config"] = config
    return normalized


__all__ = [
    "DEFAULT_SUBPROCESS_TIMEOUT_S",
    "DEPLOYMENT_ADAPTER_ALLOWLIST_ENV",
    "DEPLOYMENT_ADAPTER_ALLOWLIST_FILENAME",
    "MAX_ADAPTER_NAME_LENGTH",
    "MAX_CONFIG_DEPTH",
    "MAX_CONFIG_SERIALIZED_BYTES",
    "MAX_SUBPROCESS_TIMEOUT_S",
    "load_subprocess_allowlist",
    "resolve_allowlist_path",
    "validate_deployment_adapter_config",
]
