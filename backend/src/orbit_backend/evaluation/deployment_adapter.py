"""Pure configuration validation for deployment export adapters (ORW-62).

Control-plane only: mirrors the engine-mjlab adapter config contract without
importing torch / mjlab / warp or the engine package. Invalid configurations are
rejected at API time, before any export job is launched.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from orbit_backend.evaluation.errors import DeploymentAdapterConfigError

DEFAULT_SUBPROCESS_TIMEOUT_S = 60.0
MAX_SUBPROCESS_TIMEOUT_S = 600.0
MAX_COMMAND_ARGS = 64
MAX_COMMAND_ARG_LENGTH = 1024
_ALLOWED_SPEC_KEYS: frozenset[str] = frozenset(
    {"kind", "name", "entry_point", "command", "timeout_seconds", "config"}
)
_ADAPTER_KINDS: frozenset[str] = frozenset(
    {"auto", "registered", "entry_point", "subprocess"}
)
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SCRIPT_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".sh", ".bash", ".js", ".mjs", ".cjs", ".rb", ".pl", ".ps1"}
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_name(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DeploymentAdapterConfigError(
            "deployment_adapter.name must be a non-empty string"
        )
    if (
        "/" in value
        or "\\" in value
        or ".." in value
        or "\x00" in value
        or not _NAME_RE.match(value)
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


def _validate_config_value(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterConfigError("deployment_adapter.config must be a JSON object")
    config = copy.deepcopy(dict(raw))
    try:
        json.dumps(config, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DeploymentAdapterConfigError(
            "deployment_adapter.config must be JSON serializable"
        ) from exc
    return config


def _validate_command_element(idx: int, item: Any) -> str:
    field_name = f"deployment_adapter.command[{idx}]"
    if not isinstance(item, str) or not item.strip():
        raise DeploymentAdapterConfigError(f"{field_name} must be a non-empty string")
    if (
        len(item) > MAX_COMMAND_ARG_LENGTH
        or "\x00" in item
        or "\n" in item
        or "\r" in item
    ):
        raise DeploymentAdapterConfigError(
            f"{field_name} contains forbidden control characters"
        )
    if _has_traversal_segment(item):
        raise DeploymentAdapterConfigError(
            f"{field_name} must not contain '..' path segments"
        )
    return item


def _validate_subprocess_command(raw: Any, *, workspace_root: Path) -> list[str]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise DeploymentAdapterConfigError(
            "deployment_adapter.command must be a non-empty argv list"
        )
    if len(raw) > MAX_COMMAND_ARGS:
        raise DeploymentAdapterConfigError(
            f"deployment_adapter.command must have at most {MAX_COMMAND_ARGS} entries"
        )
    root = workspace_root.expanduser().resolve()
    out: list[str] = []
    for idx, item in enumerate(raw):
        value = _validate_command_element(idx, item)
        if idx == 0:
            if "/" in value or "\\" in value:
                exe = Path(value)
                if not exe.is_absolute():
                    raise DeploymentAdapterConfigError(
                        "deployment_adapter.command[0] path must be absolute"
                    )
                if not exe.is_file():
                    raise DeploymentAdapterConfigError(
                        f"deployment_adapter.command[0] executable missing: {exe}"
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
                    f"adapter script escapes workspace root: {value}"
                ) from exc
            if not resolved.is_file():
                raise DeploymentAdapterConfigError(f"adapter script missing: {resolved}")
            out.append(str(resolved))
            continue
        out.append(value)
    return out


def validate_deployment_adapter_config(
    raw: Any,
    *,
    workspace_root: Path,
) -> dict[str, Any] | None:
    """Validate and normalize a request ``deployment_adapter`` payload.

    Returns ``None`` when unset so callers omit the field entirely from export
    specs and responses (legacy export payloads stay byte-identical).
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        return {"kind": "auto", "name": _validate_name(raw)}
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterConfigError(
            "deployment_adapter must be an adapter name string or an object"
        )
    unknown_keys = sorted(set(raw.keys()) - _ALLOWED_SPEC_KEYS)
    if unknown_keys:
        raise DeploymentAdapterConfigError(
            "deployment_adapter has unsupported keys: " + ", ".join(map(str, unknown_keys))
        )

    config = _validate_config_value(raw.get("config"))
    timeout_seconds = _validate_timeout(
        raw.get("timeout_seconds", DEFAULT_SUBPROCESS_TIMEOUT_S)
    )
    raw_kind = raw.get("kind")
    if raw_kind is None:
        kind = "subprocess" if raw.get("command") is not None else "auto"
    elif isinstance(raw_kind, str) and raw_kind in _ADAPTER_KINDS:
        kind = raw_kind
    else:
        raise DeploymentAdapterConfigError(
            "deployment_adapter.kind must be one of: auto, registered, entry_point, subprocess"
        )

    name_value = raw.get("name")
    entry_point_value = raw.get("entry_point")
    if entry_point_value is not None:
        if name_value is not None and name_value != entry_point_value:
            raise DeploymentAdapterConfigError(
                "deployment_adapter.name and entry_point disagree"
            )
        name_value = entry_point_value
    command_raw = raw.get("command")

    if kind == "subprocess":
        if name_value is not None:
            raise DeploymentAdapterConfigError(
                "deployment_adapter.name is not allowed for subprocess adapters"
            )
        if command_raw is None:
            raise DeploymentAdapterConfigError(
                "deployment_adapter.command is required for subprocess adapters"
            )
        command = _validate_subprocess_command(command_raw, workspace_root=workspace_root)
        return {
            "kind": "subprocess",
            "command": command,
            "timeout_seconds": timeout_seconds,
            "config": config,
        }

    if command_raw is not None:
        raise DeploymentAdapterConfigError(
            "deployment_adapter.command is only allowed for subprocess adapters"
        )
    if name_value is None:
        raise DeploymentAdapterConfigError(
            "deployment_adapter.name is required for Python adapters"
        )
    return {
        "kind": kind,
        "name": _validate_name(name_value),
        "timeout_seconds": timeout_seconds,
        "config": config,
    }


__all__ = [
    "DEFAULT_SUBPROCESS_TIMEOUT_S",
    "MAX_SUBPROCESS_TIMEOUT_S",
    "validate_deployment_adapter_config",
]
