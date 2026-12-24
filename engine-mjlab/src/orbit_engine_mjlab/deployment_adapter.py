"""Pluggable external runtime deployment export adapter boundary (ORW-62).

Robot-agnostic by design: this module contains no robot-specific names and never
imports torch / mjlab / warp at import time.

An adapter receives a :class:`DeploymentExportContext` (``output_dir``,
``manifest``, ``onnx_path``, ``task_revision``, ``adapter_config``) and returns a
structured result::

    {
        "adapter_id": str,
        "adapter_version": str,
        "generated_files": [relative_path, ...],
        "preflight": {"passed": bool, "checks": [...], "errors": [...]},
        "metadata": {...},
    }

Requests (export spec / API / CLI / MCP) may only carry a safe adapter **name**
plus an optional JSON ``config`` object. Adapters resolve in this order:

1. Explicitly registered Python adapters (``register_deployment_adapter``).
2. Python entry points in the ``orbit.deployment_adapters`` group.
3. Named subprocess adapters defined only server-side in a strictly validated
   allowlist file: ``<workspace_root>/deployment_adapters.json`` (or the file
   pointed to by the ``ORBIT_DEPLOYMENT_ADAPTER_ALLOWLIST`` environment variable).
   The format is a JSON object mapping adapter name to
   ``{"command": [argv...], "timeout_seconds": <optional>, "env_allow": [names]}``.
   This file is the trust boundary for external processes: request payloads may
   never supply an argv. The allowlist file itself must not be writable through
   the API.

Subprocess adapters exchange JSON on stdin/stdout, run in their own process
group with a hard timeout, receive a minimal environment (``PATH``, ``LANG``,
plus only names explicitly listed in ``env_allow``) and have stdout/stderr
capped at 1 MiB each. Non-zero exit codes map to
``EXPORT_ADAPTER_PREFLIGHT_FAILED``.

Security boundary: every generated file must be a clean relative path inside
``output_dir`` (``ensure_within_root``) and must never target the core export
artifacts. Core artifacts (``policy.onnx`` / ``policy.pt`` / ``manifest.json``)
are hashed before the adapter runs and re-verified afterwards. If
``preflight.passed`` is false, core artifacts changed, or a subprocess exits
non-zero, the boundary raises :class:`DeploymentAdapterError` and blocks export.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from orbit_engine_mjlab.smoke_spec import SpecRejected, ensure_within_root

DEPLOYMENT_ADAPTER_ENTRY_POINT_GROUP = "orbit.deployment_adapters"
DEPLOYMENT_ADAPTER_ALLOWLIST_ENV = "ORBIT_DEPLOYMENT_ADAPTER_ALLOWLIST"
DEPLOYMENT_ADAPTER_ALLOWLIST_FILENAME = "deployment_adapters.json"
DEPLOYMENT_EXTENSIONS_KEY = "deployment_extensions"
DEFAULT_SUBPROCESS_TIMEOUT_S = 60.0
MAX_SUBPROCESS_TIMEOUT_S = 600.0
MAX_COMMAND_ARGS = 64
MAX_COMMAND_ARG_LENGTH = 1024
MAX_OUTPUT_BYTES = 1024 * 1024
MAX_PATH_LENGTH = 512
MAX_SEGMENT_BYTES = 255
MAX_ALLOWLIST_ENTRIES = 256
MAX_ENV_ALLOW_ENTRIES = 64
CORE_EXPORT_FILES: tuple[str, ...] = ("policy.onnx", "policy.pt", "manifest.json")
PROTECTED_EXPORT_FILES: frozenset[str] = frozenset(
    {
        "policy.onnx",
        "policy.pt",
        "manifest.json",
        "result.json",
        "bundle.zip",
        "export_spec.json",
    }
)

EXPORT_ADAPTER_INVALID_CONFIG = "EXPORT_ADAPTER_INVALID_CONFIG"
EXPORT_ADAPTER_NOT_FOUND = "EXPORT_ADAPTER_NOT_FOUND"
EXPORT_ADAPTER_FAILED = "EXPORT_ADAPTER_FAILED"
EXPORT_ADAPTER_PREFLIGHT_FAILED = "EXPORT_ADAPTER_PREFLIGHT_FAILED"
EXPORT_ADAPTER_PATH_ESCAPE = "EXPORT_ADAPTER_PATH_ESCAPE"
EXPORT_ADAPTER_PROTECTED_FILE = "EXPORT_ADAPTER_PROTECTED_FILE"
EXPORT_ADAPTER_INVALID_RESULT = "EXPORT_ADAPTER_INVALID_RESULT"

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_SCRIPT_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".sh", ".bash", ".js", ".mjs", ".cjs", ".rb", ".pl", ".ps1"}
)
_ALLOWED_REQUEST_KEYS: frozenset[str] = frozenset({"name", "config"})
_ALLOWED_ALLOWLIST_ENTRY_KEYS: frozenset[str] = frozenset(
    {"command", "timeout_seconds", "env_allow"}
)
_REQUEST_COMMAND_MESSAGE = (
    "request-supplied subprocess commands are not allowed; reference a named "
    "adapter from the server-side allowlist (deployment_adapters.json)"
)


class DeploymentAdapterError(Exception):
    """Structured deployment adapter failure with a stable error code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = dict(details or {})

    def as_error(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


@dataclass(frozen=True)
class DeploymentExportContext:
    """Input contract handed to a deployment export adapter."""

    output_dir: Path
    manifest: dict[str, Any]
    onnx_path: Path
    task_revision: dict[str, Any]
    adapter_config: dict[str, Any]

    def to_payload(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "manifest": self.manifest,
            "onnx_path": str(self.onnx_path),
            "task_revision": self.task_revision,
            "adapter_config": self.adapter_config,
        }


@runtime_checkable
class DeploymentExportAdapter(Protocol):
    """Interface implemented by Python deployment export adapters.

    ``export`` performs deployment-specific generation and returns the
    structured result. An adapter may also implement an optional
    ``preflight(context)`` hook returning ``{"passed": bool, "checks": [...],
    "errors": [...]}``; the boundary calls it after ``export`` completes and
    combines both reports (both must pass).
    """

    adapter_id: str
    adapter_version: str

    def export(self, context: DeploymentExportContext) -> Mapping[str, Any]:
        """Generate deployment files inside ``context.output_dir``."""


@dataclass(frozen=True)
class DeploymentAdapterSpec:
    """Validated request-side adapter selection (name + JSON config only)."""

    name: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SubprocessAdapterEntry:
    """Server-side allowlist entry for a named subprocess adapter."""

    command: tuple[str, ...]
    timeout_seconds: float = DEFAULT_SUBPROCESS_TIMEOUT_S
    env_allow: tuple[str, ...] = ()


_REGISTERED_ADAPTERS: dict[str, Any] = {}


def register_deployment_adapter(name: str, adapter: Any) -> None:
    """Register a Python adapter factory, class, or instance under ``name``."""
    safe_name = _validate_adapter_name(name, field_name="name")
    _REGISTERED_ADAPTERS[safe_name] = adapter


def unregister_deployment_adapter(name: str) -> None:
    _REGISTERED_ADAPTERS.pop(name, None)


def registered_deployment_adapters() -> tuple[str, ...]:
    return tuple(sorted(_REGISTERED_ADAPTERS))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_adapter_name(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment_adapter.{field_name} must be a non-empty string",
            details={"field": field_name},
        )
    if (
        "/" in value
        or "\\" in value
        or ".." in value
        or "\x00" in value
        or not _NAME_RE.match(value)
    ):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment_adapter.{field_name} must be a safe adapter name "
            "(letters, digits, '.', '_', '-'; no path separators or '..')",
            details={"field": field_name},
        )
    return value


def _has_traversal_segment(value: str) -> bool:
    return any(part == ".." for part in value.replace("\\", "/").split("/"))


def _validate_timeout(raw: Any) -> float:
    if not _is_number(raw):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter.timeout_seconds must be a number",
            details={"field": "timeout_seconds"},
        )
    timeout = float(raw)
    if not math.isfinite(timeout) or timeout <= 0 or timeout > MAX_SUBPROCESS_TIMEOUT_S:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment_adapter.timeout_seconds must be in (0, {MAX_SUBPROCESS_TIMEOUT_S}]",
            details={"field": "timeout_seconds"},
        )
    return timeout


def _validate_adapter_config_value(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter.config must be a JSON object",
            details={"field": "config"},
        )
    config = copy.deepcopy(dict(raw))
    try:
        json.dumps(config, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter.config must be JSON serializable",
            details={"field": "config"},
        ) from exc
    return config


def _validate_env_allow(raw: Any, *, adapter_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"allowlist entry '{adapter_name}'.env_allow must be a list of env var names",
            details={"adapter": adapter_name, "field": "env_allow"},
        )
    if len(raw) > MAX_ENV_ALLOW_ENTRIES:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"allowlist entry '{adapter_name}'.env_allow has too many entries",
            details={"adapter": adapter_name, "field": "env_allow"},
        )
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if (
            not isinstance(item, str)
            or len(item) > 128
            or not _ENV_NAME_RE.match(item)
        ):
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_INVALID_CONFIG,
                f"allowlist entry '{adapter_name}'.env_allow contains an invalid env var name",
                details={"adapter": adapter_name, "field": "env_allow"},
            )
        if item in seen:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_INVALID_CONFIG,
                f"allowlist entry '{adapter_name}'.env_allow contains duplicate '{item}'",
                details={"adapter": adapter_name, "field": "env_allow"},
            )
        seen.add(item)
        out.append(item)
    return tuple(out)


def resolve_allowlist_path(workspace_root: Path) -> Path:
    """Return the server-side allowlist path (env override or workspace default)."""
    raw = os.environ.get(DEPLOYMENT_ADAPTER_ALLOWLIST_ENV)
    if raw is not None and raw.strip():
        candidate = Path(raw.strip()).expanduser()
        if not candidate.is_absolute():
            candidate = workspace_root / candidate
        return candidate.resolve()
    return (workspace_root / DEPLOYMENT_ADAPTER_ALLOWLIST_FILENAME).resolve()


def _validate_command_element(idx: int, item: Any, *, adapter_name: str) -> str:
    field_name = f"command[{idx}]"
    if not isinstance(item, str) or not item.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"allowlist entry '{adapter_name}'.{field_name} must be a non-empty string",
            details={"adapter": adapter_name, "field": field_name},
        )
    if (
        len(item) > MAX_COMMAND_ARG_LENGTH
        or "\x00" in item
        or "\n" in item
        or "\r" in item
    ):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"allowlist entry '{adapter_name}'.{field_name} contains forbidden control characters",
            details={"adapter": adapter_name, "field": field_name},
        )
    if _has_traversal_segment(item):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_PATH_ESCAPE,
            f"allowlist entry '{adapter_name}'.{field_name} must not contain '..' path segments",
            details={"adapter": adapter_name, "field": field_name},
        )
    return item


def _validate_subprocess_command(
    raw: Any,
    *,
    adapter_name: str,
    workspace_root: Path,
) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"allowlist entry '{adapter_name}'.command must be a non-empty argv list",
            details={"adapter": adapter_name, "field": "command"},
        )
    if len(raw) > MAX_COMMAND_ARGS:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"allowlist entry '{adapter_name}'.command must have at most {MAX_COMMAND_ARGS} entries",
            details={"adapter": adapter_name, "field": "command"},
        )
    out: list[str] = []
    for idx, item in enumerate(raw):
        value = _validate_command_element(idx, item, adapter_name=adapter_name)
        if idx == 0:
            if "/" in value or "\\" in value:
                exe = Path(value)
                if not exe.is_absolute():
                    raise DeploymentAdapterError(
                        EXPORT_ADAPTER_INVALID_CONFIG,
                        f"allowlist entry '{adapter_name}'.command[0] path must be absolute",
                        details={"adapter": adapter_name, "field": "command[0]"},
                    )
                if not exe.is_file():
                    raise DeploymentAdapterError(
                        EXPORT_ADAPTER_INVALID_CONFIG,
                        f"allowlist entry '{adapter_name}'.command[0] executable missing: {exe}",
                        details={"adapter": adapter_name, "field": "command[0]"},
                    )
                if not os.access(exe, os.X_OK):
                    raise DeploymentAdapterError(
                        EXPORT_ADAPTER_INVALID_CONFIG,
                        f"allowlist entry '{adapter_name}'.command[0] is not executable: {exe}",
                        details={"adapter": adapter_name, "field": "command[0]"},
                    )
            else:
                if shutil.which(value) is None:
                    raise DeploymentAdapterError(
                        EXPORT_ADAPTER_INVALID_CONFIG,
                        f"allowlist entry '{adapter_name}'.command[0] not found on PATH: {value}",
                        details={"adapter": adapter_name, "field": "command[0]"},
                    )
            out.append(value)
            continue
        if value.startswith("-"):
            out.append(value)
            continue
        candidate = Path(value)
        if candidate.suffix.lower() in _SCRIPT_SUFFIXES:
            if not candidate.is_absolute():
                candidate = workspace_root / candidate
            try:
                resolved = ensure_within_root(
                    candidate, workspace_root, field_name=f"command[{idx}]"
                )
            except SpecRejected as exc:
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_PATH_ESCAPE,
                    f"allowlist entry '{adapter_name}' script escapes workspace root: {value}",
                    details={"adapter": adapter_name, "field": f"command[{idx}]"},
                ) from exc
            if not resolved.is_file():
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_INVALID_CONFIG,
                    f"allowlist entry '{adapter_name}' script missing: {resolved}",
                    details={"adapter": adapter_name, "field": f"command[{idx}]"},
                )
            out.append(str(resolved))
            continue
        out.append(value)
    return tuple(out)


def parse_deployment_adapter_spec(
    raw: Any,
    *,
    workspace_root: Path | None = None,
) -> DeploymentAdapterSpec | None:
    """Validate the request-side ``deployment_adapter`` field.

    Only a safe adapter name and optional JSON ``config`` object are accepted.
    ``None`` means no adapter is configured (legacy export behaviour).
    """
    del workspace_root  # kept for call-site compatibility; resolution uses it later
    if raw is None:
        return None
    if isinstance(raw, str):
        return DeploymentAdapterSpec(name=_validate_adapter_name(raw, field_name="name"))
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter must be an adapter name string or an object "
            "with 'name' and optional 'config'",
            details={"field": "deployment_adapter"},
        )
    if "command" in raw:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            _REQUEST_COMMAND_MESSAGE,
            details={"field": "command"},
        )
    unknown_keys = sorted(set(raw.keys()) - _ALLOWED_REQUEST_KEYS)
    if unknown_keys:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter only accepts 'name' and 'config'; named subprocess "
            "adapters are configured server-side in deployment_adapters.json "
            f"(unsupported keys: {', '.join(map(str, unknown_keys))})",
            details={"field": "deployment_adapter", "unknown_keys": unknown_keys},
        )
    name = _validate_adapter_name(raw.get("name"), field_name="name")
    config = _validate_adapter_config_value(raw.get("config"))
    return DeploymentAdapterSpec(name=name, config=config)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_INVALID_CONFIG,
                f"deployment adapter allowlist contains duplicate key: {key}",
                details={"key": key},
            )
        out[key] = value
    return out


def _parse_allowlist_entry(
    name: str,
    raw: Any,
    *,
    workspace_root: Path,
) -> SubprocessAdapterEntry:
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"allowlist entry '{name}' must be an object",
            details={"adapter": name},
        )
    unknown_keys = sorted(set(raw.keys()) - _ALLOWED_ALLOWLIST_ENTRY_KEYS)
    if unknown_keys:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"allowlist entry '{name}' has unsupported keys: {', '.join(map(str, unknown_keys))}",
            details={"adapter": name, "unknown_keys": unknown_keys},
        )
    if raw.get("command") is None:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"allowlist entry '{name}'.command is required",
            details={"adapter": name, "field": "command"},
        )
    command = _validate_subprocess_command(
        raw.get("command"), adapter_name=name, workspace_root=workspace_root
    )
    timeout_seconds = _validate_timeout(
        raw.get("timeout_seconds", DEFAULT_SUBPROCESS_TIMEOUT_S)
    )
    env_allow = _validate_env_allow(raw.get("env_allow"), adapter_name=name)
    return SubprocessAdapterEntry(
        command=command,
        timeout_seconds=timeout_seconds,
        env_allow=env_allow,
    )


def load_subprocess_allowlist(workspace_root: Path) -> dict[str, SubprocessAdapterEntry]:
    """Load and strictly validate the server-side named subprocess allowlist."""
    path = resolve_allowlist_path(workspace_root)
    if not path.exists():
        return {}
    if not path.is_file():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment adapter allowlist is not a regular file: {path}",
            details={"path": str(path)},
        )
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"unable to read deployment adapter allowlist: {path}: {exc}",
            details={"path": str(path)},
        ) from exc
    try:
        raw = json.loads(text, object_pairs_hook=_reject_duplicate_keys)
    except DeploymentAdapterError:
        raise
    except json.JSONDecodeError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment adapter allowlist is not valid JSON: {path}: {exc}",
            details={"path": str(path)},
        ) from exc
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment adapter allowlist root must be a JSON object "
            "mapping adapter names to entries",
            details={"path": str(path)},
        )
    if len(raw) > MAX_ALLOWLIST_ENTRIES:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment adapter allowlist has more than {MAX_ALLOWLIST_ENTRIES} entries",
            details={"path": str(path)},
        )
    entries: dict[str, SubprocessAdapterEntry] = {}
    for name, entry in raw.items():
        safe_name = _validate_adapter_name(name, field_name="allowlist name")
        entries[safe_name] = _parse_allowlist_entry(
            safe_name, entry, workspace_root=workspace_root
        )
    return entries


def _instantiate_adapter(obj: Any) -> Any:
    if isinstance(obj, type):
        return obj()
    if callable(obj) and not hasattr(obj, "export"):
        return obj()
    return obj


def _discover_entry_point(name: str) -> Any | None:
    try:
        entry_points = importlib.metadata.entry_points()
    except Exception as exc:  # pragma: no cover - metadata backend failure
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"failed to enumerate deployment adapter entry points: {exc}",
        ) from exc
    if hasattr(entry_points, "select"):
        matches = list(
            entry_points.select(
                group=DEPLOYMENT_ADAPTER_ENTRY_POINT_GROUP, name=name
            )
        )
    else:  # pragma: no cover - Python < 3.10 compatibility shim
        matches = [
            ep
            for ep in entry_points.get(DEPLOYMENT_ADAPTER_ENTRY_POINT_GROUP, [])
            if getattr(ep, "name", None) == name
        ]
    if not matches:
        return None
    if len(matches) > 1:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"multiple deployment adapter entry points registered for '{name}'",
            details={"name": name},
        )
    try:
        return matches[0].load()
    except Exception as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"failed to load deployment adapter entry point '{name}': "
            f"{type(exc).__name__}: {exc}",
            details={"name": name},
        ) from exc


def _validate_python_adapter(adapter: Any, name: str) -> Any:
    if not callable(getattr(adapter, "export", None)):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"deployment adapter '{name}' does not implement export(context)",
            details={"name": name},
        )
    adapter_id = getattr(adapter, "adapter_id", None)
    adapter_version = getattr(adapter, "adapter_version", None)
    if not isinstance(adapter_id, str) or not adapter_id.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"deployment adapter '{name}' must define a non-empty adapter_id",
            details={"name": name},
        )
    if not isinstance(adapter_version, str) or not adapter_version.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"deployment adapter '{name}' must define a non-empty adapter_version",
            details={"name": name},
        )
    return adapter


def resolve_deployment_adapter(spec: DeploymentAdapterSpec, *, workspace_root: Path) -> Any:
    """Resolve a registered name or entry point to a Python adapter instance."""
    del workspace_root  # Python adapter resolution does not use the allowlist
    if spec.name in _REGISTERED_ADAPTERS:
        adapter = _instantiate_adapter(_REGISTERED_ADAPTERS[spec.name])
        return _validate_python_adapter(adapter, spec.name)
    loaded = _discover_entry_point(spec.name)
    if loaded is None:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_NOT_FOUND,
            f"deployment adapter not found: {spec.name}",
            details={"name": spec.name},
        )
    adapter = _instantiate_adapter(loaded)
    return _validate_python_adapter(adapter, spec.name)


def _resolve_adapter_target(
    spec: DeploymentAdapterSpec, *, workspace_root: Path
) -> tuple[str, Any]:
    if spec.name in _REGISTERED_ADAPTERS:
        adapter = _instantiate_adapter(_REGISTERED_ADAPTERS[spec.name])
        return "python", _validate_python_adapter(adapter, spec.name)
    loaded = _discover_entry_point(spec.name)
    if loaded is not None:
        adapter = _instantiate_adapter(loaded)
        return "python", _validate_python_adapter(adapter, spec.name)
    allowlist = load_subprocess_allowlist(workspace_root)
    entry = allowlist.get(spec.name)
    if entry is None:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_NOT_FOUND,
            f"deployment adapter not found: {spec.name}",
            details={"name": spec.name},
        )
    return "subprocess", entry


def _validate_generated_rel(raw_rel: Any) -> str:
    if not isinstance(raw_rel, str) or not raw_rel.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            "adapter generated_files entries must be non-empty relative path strings",
        )
    if len(raw_rel) > MAX_PATH_LENGTH:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            f"adapter generated file path exceeds {MAX_PATH_LENGTH} characters: {raw_rel!r}",
            details={"file": raw_rel},
        )
    if (
        "\x00" in raw_rel
        or "\\" in raw_rel
        or raw_rel.startswith("/")
        or _DRIVE_PREFIX_RE.match(raw_rel)
    ):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_PATH_ESCAPE,
            f"adapter generated file must be a clean relative path: {raw_rel!r}",
            details={"file": raw_rel},
        )
    segments = raw_rel.split("/")
    if any(segment == ".." for segment in segments):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_PATH_ESCAPE,
            f"adapter generated file escapes output_dir: {raw_rel}",
            details={"file": raw_rel},
        )
    if any(segment in ("", ".") for segment in segments):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            f"adapter generated file path is not normalized: {raw_rel!r}",
            details={"file": raw_rel},
        )
    if any(len(segment.encode("utf-8")) > MAX_SEGMENT_BYTES for segment in segments):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            f"adapter generated file path segment exceeds {MAX_SEGMENT_BYTES} bytes: {raw_rel!r}",
            details={"file": raw_rel},
        )
    normalized = "/".join(segments)
    if normalized in PROTECTED_EXPORT_FILES:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_PROTECTED_FILE,
            f"adapter must not overwrite protected export file: {normalized}",
            details={"file": normalized},
        )
    return normalized


def _normalize_preflight(raw: Any, *, field_name: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            f"adapter result.{field_name} must be an object",
        )
    passed = raw.get("passed")
    if not isinstance(passed, bool):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            f"adapter result.{field_name}.passed must be a boolean",
        )
    checks = raw.get("checks", [])
    errors = raw.get("errors", [])
    if not isinstance(checks, list):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            f"adapter result.{field_name}.checks must be a list",
        )
    if not isinstance(errors, list):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            f"adapter result.{field_name}.errors must be a list",
        )
    return {
        "passed": passed,
        "checks": copy.deepcopy(checks),
        "errors": copy.deepcopy(errors),
    }


def _normalize_adapter_result(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            "adapter result must be a JSON object",
        )
    adapter_id = raw.get("adapter_id")
    adapter_version = raw.get("adapter_version")
    if not isinstance(adapter_id, str) or not adapter_id.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            "adapter result.adapter_id must be a non-empty string",
        )
    if not isinstance(adapter_version, str) or not adapter_version.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            "adapter result.adapter_version must be a non-empty string",
        )
    raw_files = raw.get("generated_files", [])
    if not isinstance(raw_files, list):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            "adapter result.generated_files must be a list",
        )
    generated_files: list[str] = []
    seen: set[str] = set()
    for item in raw_files:
        rel = _validate_generated_rel(item)
        if rel in seen:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_INVALID_RESULT,
                f"adapter generated_files contains duplicate path: {rel}",
                details={"file": rel},
            )
        seen.add(rel)
        generated_files.append(rel)
    preflight = _normalize_preflight(raw.get("preflight"), field_name="preflight")
    metadata_raw = raw.get("metadata", {})
    if metadata_raw is None:
        metadata_raw = {}
    if not isinstance(metadata_raw, Mapping):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            "adapter result.metadata must be an object",
        )
    metadata = copy.deepcopy(dict(metadata_raw))
    result = {
        "adapter_id": adapter_id,
        "adapter_version": adapter_version,
        "generated_files": generated_files,
        "preflight": preflight,
        "metadata": metadata,
    }
    try:
        json.dumps(result, ensure_ascii=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            "adapter result must be JSON serializable",
        ) from exc
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_generated_file(output_dir: Path, rel: str) -> dict[str, Any]:
    candidate = output_dir / rel
    try:
        resolved = ensure_within_root(
            candidate, output_dir, field_name=f"generated_files[{rel}]"
        )
    except SpecRejected as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_PATH_ESCAPE,
            f"adapter generated file escapes output_dir: {rel}",
            details={"file": rel},
        ) from exc
    try:
        resolved_rel = resolved.relative_to(output_dir.resolve()).as_posix()
    except ValueError as exc:  # pragma: no cover - ensure_within_root already guards
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_PATH_ESCAPE,
            f"adapter generated file escapes output_dir: {rel}",
            details={"file": rel},
        ) from exc
    if resolved_rel in PROTECTED_EXPORT_FILES:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_PROTECTED_FILE,
            f"adapter must not overwrite protected export file: {resolved_rel}",
            details={"file": rel},
        )
    try:
        fd = os.open(resolved, os.O_RDONLY)
    except OSError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"adapter generated file is missing: {rel}",
            details={"file": rel},
        ) from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"adapter generated path is not a regular file: {rel}",
                details={"file": rel},
            )
        digest = hashlib.sha256()
        size_bytes = 0
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
                size_bytes += len(chunk)
    finally:
        if fd >= 0:
            os.close(fd)
    return {
        "name": rel,
        "sha256": digest.hexdigest(),
        "size_bytes": size_bytes,
    }


def _snapshot_core_files(output_dir: Path) -> dict[str, str | None]:
    snapshot: dict[str, str | None] = {}
    for name in CORE_EXPORT_FILES:
        target = output_dir / name
        try:
            if target.is_symlink() or not target.is_file():
                snapshot[name] = None
            else:
                snapshot[name] = _sha256_file(target)
        except OSError:
            snapshot[name] = None
    return snapshot


def _core_file_changes(
    output_dir: Path, before: Mapping[str, str | None]
) -> dict[str, dict[str, str | None]]:
    after = _snapshot_core_files(output_dir)
    return {
        name: {"before_sha256": before.get(name), "after_sha256": after.get(name)}
        for name in CORE_EXPORT_FILES
        if before.get(name) != after.get(name)
    }


class _CappedReader(threading.Thread):
    """Drain a pipe while retaining at most ``limit`` bytes."""

    def __init__(self, stream: Any, *, limit: int = MAX_OUTPUT_BYTES) -> None:
        super().__init__(daemon=True)
        self._stream = stream
        self._limit = limit
        self._data = bytearray()
        self.truncated = False

    def run(self) -> None:
        try:
            while True:
                chunk = self._stream.read(65536)
                if not chunk:
                    break
                remaining = self._limit - len(self._data)
                if remaining > 0:
                    self._data.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    self.truncated = True
        except (OSError, ValueError):
            pass
        finally:
            try:
                self._stream.close()
            except OSError:
                pass

    def data(self) -> bytes:
        return bytes(self._data)

    def text(self) -> str:
        return bytes(self._data).decode("utf-8", errors="replace")


def _write_stdin(stream: Any, payload: bytes) -> None:
    try:
        stream.write(payload)
        stream.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _kill_process_group(proc: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


@dataclass(frozen=True)
class _SubprocessOutcome:
    returncode: int
    stdout: str
    stderr: str
    stdout_truncated: bool
    stderr_truncated: bool
    timed_out: bool


def _minimal_env(entry: SubprocessAdapterEntry) -> dict[str, str]:
    env: dict[str, str] = {"PATH": os.environ.get("PATH", os.defpath)}
    if "LANG" in os.environ:
        env["LANG"] = os.environ["LANG"]
    for name in entry.env_allow:
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _run_subprocess(
    entry: SubprocessAdapterEntry,
    *,
    payload: bytes,
    cwd: Path,
) -> _SubprocessOutcome:
    try:
        proc = subprocess.Popen(
            list(entry.command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            env=_minimal_env(entry),
            shell=False,
            start_new_session=True,
        )
    except OSError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"failed to start deployment adapter: {exc}",
        ) from exc
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    out_reader = _CappedReader(proc.stdout)
    err_reader = _CappedReader(proc.stderr)
    writer = threading.Thread(
        target=_write_stdin, args=(proc.stdin, payload), daemon=True
    )
    out_reader.start()
    err_reader.start()
    writer.start()
    timed_out = False
    try:
        try:
            returncode = proc.wait(timeout=entry.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_group(proc)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            returncode = proc.returncode if proc.returncode is not None else -1
        else:
            # Reap any lingering children in the adapter's process group.
            _kill_process_group(proc)
    finally:
        out_reader.join(timeout=2.0)
        err_reader.join(timeout=2.0)
        writer.join(timeout=1.0)
        if out_reader.is_alive() or err_reader.is_alive():
            _kill_process_group(proc)
            out_reader.join(timeout=1.0)
            err_reader.join(timeout=1.0)
        for stream in (proc.stdout, proc.stderr, proc.stdin):
            try:
                stream.close()
            except Exception:  # noqa: BLE001 - best effort cleanup
                pass
    return _SubprocessOutcome(
        returncode=returncode,
        stdout=out_reader.text(),
        stderr=err_reader.text(),
        stdout_truncated=out_reader.truncated,
        stderr_truncated=err_reader.truncated,
        timed_out=timed_out,
    )


def _parse_subprocess_output(outcome: _SubprocessOutcome) -> Any:
    stripped = outcome.stdout.strip()
    if not stripped:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            "deployment adapter produced no JSON output on stdout",
            details={
                "stdout": outcome.stdout,
                "stderr": outcome.stderr,
                "stdout_truncated": outcome.stdout_truncated,
                "stderr_truncated": outcome.stderr_truncated,
            },
        )
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        lines = [line for line in stripped.splitlines() if line.strip()]
        if len(lines) > 1:
            try:
                return json.loads(lines[-1])
            except json.JSONDecodeError:
                pass
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            "deployment adapter stdout is not valid JSON",
            details={
                "stdout": outcome.stdout,
                "stderr": outcome.stderr,
                "stdout_truncated": outcome.stdout_truncated,
                "stderr_truncated": outcome.stderr_truncated,
            },
        ) from None


class _SubprocessAdapter:
    def __init__(self, entry: SubprocessAdapterEntry) -> None:
        self._entry = entry

    def invoke(self, context: DeploymentExportContext) -> dict[str, Any]:
        request = {"version": 1, "context": context.to_payload()}
        try:
            payload = json.dumps(
                request, ensure_ascii=True, allow_nan=False
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                "adapter context is not JSON serializable",
            ) from exc
        outcome = _run_subprocess(
            self._entry, payload=payload, cwd=context.output_dir
        )
        if outcome.timed_out:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"deployment adapter timed out after {self._entry.timeout_seconds}s",
                details={
                    "reason": "timeout",
                    "timeout_seconds": self._entry.timeout_seconds,
                    "stdout": outcome.stdout,
                    "stderr": outcome.stderr,
                    "stdout_truncated": outcome.stdout_truncated,
                    "stderr_truncated": outcome.stderr_truncated,
                },
            )
        if outcome.returncode != 0:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_PREFLIGHT_FAILED,
                f"deployment adapter exited with code {outcome.returncode}",
                details={
                    "reason": "nonzero_exit",
                    "returncode": outcome.returncode,
                    "stdout": outcome.stdout,
                    "stderr": outcome.stderr,
                    "stdout_truncated": outcome.stdout_truncated,
                    "stderr_truncated": outcome.stderr_truncated,
                },
            )
        raw = _parse_subprocess_output(outcome)
        try:
            return _normalize_adapter_result(raw)
        except DeploymentAdapterError as exc:
            if exc.details:
                exc.details.setdefault("stdout", outcome.stdout)
                exc.details.setdefault("stderr", outcome.stderr)
                exc.details.setdefault("stdout_truncated", outcome.stdout_truncated)
                exc.details.setdefault("stderr_truncated", outcome.stderr_truncated)
            else:
                exc.details = {
                    "stdout": outcome.stdout,
                    "stderr": outcome.stderr,
                    "stdout_truncated": outcome.stdout_truncated,
                    "stderr_truncated": outcome.stderr_truncated,
                }
            raise


def _invoke_python_adapter(
    adapter: Any,
    context: DeploymentExportContext,
) -> dict[str, Any]:
    try:
        raw = adapter.export(context)
    except DeploymentAdapterError:
        raise
    except Exception as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"deployment adapter '{getattr(adapter, 'adapter_id', 'unknown')}' failed: "
            f"{type(exc).__name__}: {exc}",
        ) from exc
    result = _normalize_adapter_result(raw)
    hook = getattr(adapter, "preflight", None)
    if callable(hook):
        try:
            hook_raw = hook(context)
        except DeploymentAdapterError:
            raise
        except Exception as exc:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"deployment adapter preflight hook failed: {type(exc).__name__}: {exc}",
            ) from exc
        if hook_raw is not None:
            hook_preflight = _normalize_preflight(hook_raw, field_name="preflight")
            result["preflight"] = {
                "passed": bool(result["preflight"]["passed"])
                and hook_preflight["passed"],
                "checks": [
                    *result["preflight"]["checks"],
                    *hook_preflight["checks"],
                ],
                "errors": [
                    *result["preflight"]["errors"],
                    *hook_preflight["errors"],
                ],
            }
    return result


def _preflight_error_message(result: Mapping[str, Any]) -> str:
    preflight = result["preflight"]
    errors = preflight.get("errors") or []
    if errors:
        summary = "; ".join(str(item) for item in errors[:5])
        return f"deployment adapter preflight failed: {summary}"
    return f"deployment adapter '{result['adapter_id']}' preflight failed"


def run_deployment_adapter(
    spec: DeploymentAdapterSpec,
    context: DeploymentExportContext,
    *,
    workspace_root: Path,
) -> dict[str, Any]:
    """Invoke an adapter and validate its result against the safety boundary.

    Returns ``{"result": normalized_result, "files": [entry, ...]}`` where each
    file entry is ``{"name", "sha256", "size_bytes"}``. Raises
    :class:`DeploymentAdapterError` when the adapter fails, escapes
    ``output_dir``, targets a protected core file, modifies a core export
    artifact, or reports a failed preflight.
    """
    output_dir = context.output_dir.expanduser().resolve()
    safe_context = DeploymentExportContext(
        output_dir=output_dir,
        manifest=copy.deepcopy(context.manifest),
        onnx_path=context.onnx_path,
        task_revision=copy.deepcopy(context.task_revision),
        adapter_config=copy.deepcopy(context.adapter_config),
    )
    kind, target = _resolve_adapter_target(spec, workspace_root=workspace_root)
    if kind == "subprocess":
        if not output_dir.is_dir():
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"export output_dir does not exist: {output_dir}",
            )
        result = _SubprocessAdapter(target).invoke(safe_context)
    else:
        result = _invoke_python_adapter(target, safe_context)

    for rel in result["generated_files"]:
        _validate_generated_rel(rel)
    if not result["preflight"]["passed"]:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_PREFLIGHT_FAILED,
            _preflight_error_message(result),
            details={
                "adapter_id": result["adapter_id"],
                "adapter_version": result["adapter_version"],
                "preflight": result["preflight"],
                "generated_files": list(result["generated_files"]),
            },
        )
    file_entries = [
        _resolve_generated_file(output_dir, rel)
        for rel in result["generated_files"]
    ]
    return {"result": result, "files": file_entries}


def build_deployment_extension(outcome: Mapping[str, Any]) -> dict[str, Any]:
    """Build the ``manifest.json`` ``deployment_extensions`` payload."""
    result = outcome["result"]
    return {
        "adapter_id": result["adapter_id"],
        "adapter_version": result["adapter_version"],
        "generated_files": [dict(entry) for entry in outcome["files"]],
        "preflight": {
            "passed": bool(result["preflight"]["passed"]),
            "checks": copy.deepcopy(result["preflight"]["checks"]),
            "errors": copy.deepcopy(result["preflight"]["errors"]),
        },
        "metadata": copy.deepcopy(result["metadata"]),
    }


def run_configured_deployment_adapter(
    *,
    spec_raw: Any,
    workspace_root: Path,
    output_dir: Path,
    manifest: Mapping[str, Any],
    onnx_path: Path,
    task_revision: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Parse ``spec_raw``, run the adapter, and return ``deployment_extensions``.

    Returns ``None`` when ``spec_raw`` is ``None`` (no adapter configured).
    Core export artifacts are hashed before the adapter runs and verified
    against the same baseline afterwards; any modification fails the export.
    """
    spec = parse_deployment_adapter_spec(spec_raw, workspace_root=workspace_root)
    if spec is None:
        return None
    resolved_output = output_dir.expanduser().resolve()
    before = _snapshot_core_files(resolved_output)
    context = DeploymentExportContext(
        output_dir=resolved_output,
        manifest=copy.deepcopy(dict(manifest)),
        onnx_path=onnx_path,
        task_revision=copy.deepcopy(dict(task_revision)),
        adapter_config=spec.config,
    )
    try:
        outcome = run_deployment_adapter(
            spec, context, workspace_root=workspace_root
        )
    except DeploymentAdapterError as exc:
        changed = _core_file_changes(resolved_output, before)
        if changed:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                "deployment adapter modified core export artifact(s): "
                + ", ".join(sorted(changed)),
                details={
                    "modified_files": changed,
                    "adapter_error": exc.as_error(),
                },
            ) from exc
        raise
    changed = _core_file_changes(resolved_output, before)
    if changed:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            "deployment adapter modified core export artifact(s): "
            + ", ".join(sorted(changed)),
            details={"modified_files": changed},
        )
    return build_deployment_extension(outcome)


__all__ = [
    "CORE_EXPORT_FILES",
    "DEFAULT_SUBPROCESS_TIMEOUT_S",
    "DEPLOYMENT_ADAPTER_ALLOWLIST_ENV",
    "DEPLOYMENT_ADAPTER_ALLOWLIST_FILENAME",
    "DEPLOYMENT_ADAPTER_ENTRY_POINT_GROUP",
    "DEPLOYMENT_EXTENSIONS_KEY",
    "DeploymentAdapterError",
    "DeploymentAdapterSpec",
    "DeploymentExportAdapter",
    "DeploymentExportContext",
    "EXPORT_ADAPTER_FAILED",
    "EXPORT_ADAPTER_INVALID_CONFIG",
    "EXPORT_ADAPTER_INVALID_RESULT",
    "EXPORT_ADAPTER_NOT_FOUND",
    "EXPORT_ADAPTER_PATH_ESCAPE",
    "EXPORT_ADAPTER_PREFLIGHT_FAILED",
    "EXPORT_ADAPTER_PROTECTED_FILE",
    "MAX_OUTPUT_BYTES",
    "MAX_PATH_LENGTH",
    "MAX_SEGMENT_BYTES",
    "MAX_SUBPROCESS_TIMEOUT_S",
    "PROTECTED_EXPORT_FILES",
    "SubprocessAdapterEntry",
    "build_deployment_extension",
    "load_subprocess_allowlist",
    "parse_deployment_adapter_spec",
    "register_deployment_adapter",
    "registered_deployment_adapters",
    "resolve_allowlist_path",
    "resolve_deployment_adapter",
    "run_configured_deployment_adapter",
    "run_deployment_adapter",
    "unregister_deployment_adapter",
]
