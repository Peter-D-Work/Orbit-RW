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
artifacts or reserved harness paths. Core artifacts (``policy.onnx`` /
``policy.pt`` / ``manifest.json``) are hashed before the adapter runs and
re-verified afterwards; symlinks escaping ``output_dir`` are rejected on the
success path. Generated files listed in ``generated_files`` must be regular
files; symlinks (even those pointing inside ``output_dir``) are rejected. If
``preflight.passed`` is false, core artifacts changed, or a subprocess exits
non-zero, the boundary raises :class:`DeploymentAdapterError` and blocks export.

Accepted residual risk: a server-allowlisted adapter is trusted code running
as the server user. A detached grandchild process (e.g. ``os.setsid``) spawned
by an allowlisted adapter can survive the best-effort process-group kill and
rewrite ``policy.onnx`` / ``manifest.json`` after post-adapter re-verification.
Adapters must not spawn detached background processes, and the allowlist must
only list trusted adapters; the allowlist file is the trust boundary.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import re
import selectors
import shutil
import signal
import stat
import subprocess
import time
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
MAX_ADAPTER_NAME_LENGTH = 64
MAX_CONFIG_DEPTH = 16
MAX_CONFIG_SERIALIZED_BYTES = 64 * 1024
MAX_ALLOWLIST_ENTRIES = 256
MAX_ENV_ALLOW_ENTRIES = 64
_PIPE_GRACE_SECONDS = 2.0
_POLL_INTERVAL_SECONDS = 0.05
CORE_EXPORT_FILES: tuple[str, ...] = ("policy.onnx", "policy.pt", "manifest.json")
HARNESS_OUTPUT_PATHS: tuple[str, ...] = (
    "manifest.json",
    "manifest.json.tmp",
    "result.json",
    "result.json.tmp",
    "bundle.zip",
    "export_spec.json",
)
PROTECTED_EXPORT_FILES: frozenset[str] = frozenset(
    {
        "policy.onnx",
        "policy.pt",
        "manifest.json",
        "manifest.json.tmp",
        "result.json",
        "result.json.tmp",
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
    """Input contract handed to a deployment export adapter.

    ``joint_pos_semantics`` mirrors ``manifest["observation_contract"]["joint_pos_semantics"]``
    (per joint_pos observation field: absolute, or relative + the resolved HOME vector)
    so preflight checks can compare it against the target runtime contract.

    Context payloads are versioned and additive: adapters must ignore unknown
    keys in the context and manifest rather than rejecting them.
    """

    output_dir: Path
    manifest: dict[str, Any]
    onnx_path: Path
    task_revision: dict[str, Any]
    adapter_config: dict[str, Any]
    joint_pos_semantics: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "output_dir": str(self.output_dir),
            "manifest": self.manifest,
            "onnx_path": str(self.onnx_path),
            "task_revision": self.task_revision,
            "adapter_config": self.adapter_config,
        }
        if self.joint_pos_semantics:
            payload["joint_pos_semantics"] = self.joint_pos_semantics
        return payload


def _manifest_joint_pos_semantics(manifest: Mapping[str, Any]) -> dict[str, Any]:
    contract = manifest.get("observation_contract")
    if isinstance(contract, Mapping):
        semantics = contract.get("joint_pos_semantics")
        if isinstance(semantics, Mapping):
            return copy.deepcopy(dict(semantics))
    top = manifest.get("joint_pos_semantics")
    if isinstance(top, Mapping):
        return copy.deepcopy(dict(top))
    return {}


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
    if len(value) > MAX_ADAPTER_NAME_LENGTH:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment_adapter.{field_name} must be at most {MAX_ADAPTER_NAME_LENGTH} characters",
            details={"field": field_name},
        )
    if (
        "/" in value
        or "\\" in value
        or ".." in value
        or "\x00" in value
        or not _NAME_RE.fullmatch(value)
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


def _validate_config_shape_and_size(raw: Mapping[str, Any]) -> None:
    """Iteratively validate depth/types before any recursive copy/dump."""
    stack: list[tuple[Any, int]] = [(raw, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, Mapping):
            if depth > MAX_CONFIG_DEPTH:
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_INVALID_CONFIG,
                    f"deployment_adapter.config nesting depth exceeds {MAX_CONFIG_DEPTH}",
                    details={"field": "config", "max_depth": MAX_CONFIG_DEPTH},
                )
            for key, value in node.items():
                if not isinstance(key, str):
                    raise DeploymentAdapterError(
                        EXPORT_ADAPTER_INVALID_CONFIG,
                        "deployment_adapter.config keys must be strings",
                        details={"field": "config"},
                    )
                stack.append((value, depth + 1))
        elif isinstance(node, (list, tuple)):
            if depth > MAX_CONFIG_DEPTH:
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_INVALID_CONFIG,
                    f"deployment_adapter.config nesting depth exceeds {MAX_CONFIG_DEPTH}",
                    details={"field": "config", "max_depth": MAX_CONFIG_DEPTH},
                )
            for item in node:
                stack.append((item, depth + 1))
        elif node is None or isinstance(node, (bool, str, int)):
            continue
        elif isinstance(node, float):
            if not math.isfinite(node):
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_INVALID_CONFIG,
                    "deployment_adapter.config must be JSON serializable",
                    details={"field": "config"},
                )
        else:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_INVALID_CONFIG,
                "deployment_adapter.config must be JSON serializable",
                details={"field": "config"},
            )
    try:
        serialized = json.dumps(
            raw, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        )
    except (TypeError, ValueError, RecursionError) as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter.config must be JSON serializable",
            details={"field": "config"},
        ) from exc
    if len(serialized.encode("utf-8")) > MAX_CONFIG_SERIALIZED_BYTES:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment_adapter.config exceeds {MAX_CONFIG_SERIALIZED_BYTES} bytes serialized",
            details={"field": "config", "max_bytes": MAX_CONFIG_SERIALIZED_BYTES},
        )


def _validate_adapter_config_value(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter.config must be a JSON object",
            details={"field": "config"},
        )
    _validate_config_shape_and_size(raw)
    return copy.deepcopy(dict(raw))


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
            or not _ENV_NAME_RE.fullmatch(item)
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
    try:
        if raw is not None and raw.strip():
            candidate = Path(raw.strip()).expanduser()
            if not candidate.is_absolute():
                candidate = workspace_root / candidate
            return candidate.resolve()
        return (workspace_root / DEPLOYMENT_ADAPTER_ALLOWLIST_FILENAME).resolve()
    except (ValueError, RuntimeError, OSError) as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"unable to resolve deployment adapter allowlist path: {exc}",
        ) from exc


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
            except (ValueError, RuntimeError, OSError) as exc:
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_FAILED,
                    f"unable to resolve allowlist entry '{adapter_name}' script safely: {value}",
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
    except RecursionError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment adapter allowlist JSON is too deeply nested: {path}",
            details={"path": str(path)},
        ) from exc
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
    try:
        return _normalize_adapter_result_inner(raw)
    except RecursionError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            "adapter result is too deeply nested",
        ) from exc


def _normalize_adapter_result_inner(raw: Any) -> dict[str, Any]:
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
    except (TypeError, ValueError, RecursionError) as exc:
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


def _safe_resolve(path: Path, *, field_name: str, details: Mapping[str, Any] | None = None) -> Path:
    try:
        return path.resolve()
    except (ValueError, RuntimeError, OSError) as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"unable to resolve {field_name} safely: {path}",
            details={**(dict(details) if details else {}), "path": str(path)},
        ) from exc


def open_output_dir_guard(output_dir: Path) -> tuple[Path, int, tuple[int, int]]:
    """Open ``output_dir`` with O_DIRECTORY|O_NOFOLLOW and record its identity."""
    abs_path = Path(os.path.abspath(os.fspath(output_dir.expanduser())))
    try:
        dir_fd = os.open(abs_path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"export output_dir must be a real directory: {output_dir}",
            details={"path": str(abs_path)},
        ) from exc
    info: os.stat_result
    try:
        info = os.fstat(dir_fd)
        if not stat.S_ISDIR(info.st_mode):
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"export output_dir must be a real directory: {output_dir}",
                details={"path": str(abs_path)},
            )
        path_info = os.lstat(abs_path)
        if (
            stat.S_ISLNK(path_info.st_mode)
            or not stat.S_ISDIR(path_info.st_mode)
            or (path_info.st_dev, path_info.st_ino) != (info.st_dev, info.st_ino)
        ):
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"export output_dir must be a real directory: {output_dir}",
                details={"path": str(abs_path)},
            )
    except DeploymentAdapterError:
        os.close(dir_fd)
        raise
    except OSError as exc:
        os.close(dir_fd)
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"unable to inspect export output_dir: {output_dir}",
            details={"path": str(abs_path)},
        ) from exc
    return abs_path, dir_fd, (info.st_dev, info.st_ino)


def verify_output_dir_guard(path: Path, dir_fd: int) -> None:
    """Re-verify that ``path`` is still the same real directory as ``dir_fd``."""
    try:
        info = os.fstat(dir_fd)
        path_info = os.lstat(path)
    except OSError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"unable to verify export output_dir: {path}",
            details={"path": str(path)},
        ) from exc
    if (
        stat.S_ISLNK(path_info.st_mode)
        or not stat.S_ISDIR(path_info.st_mode)
        or (path_info.st_dev, path_info.st_ino) != (info.st_dev, info.st_ino)
    ):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            "export output_dir was replaced during adapter execution",
            details={"path": str(path)},
        )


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
    except (ValueError, RuntimeError, OSError) as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"adapter generated file cannot be resolved safely: {rel}",
            details={"file": rel},
        ) from exc
    root_resolved = _safe_resolve(
        output_dir, field_name="output_dir", details={"file": rel}
    )
    try:
        resolved_rel = resolved.relative_to(root_resolved).as_posix()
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
        pre_stat = os.lstat(candidate)
    except OSError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"adapter generated file is missing: {rel}",
            details={"file": rel},
        ) from exc
    if stat.S_ISLNK(pre_stat.st_mode) or not stat.S_ISREG(pre_stat.st_mode):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"adapter generated path is not a regular file: {rel}",
            details={"file": rel},
        )
    try:
        fd = os.open(
            candidate,
            os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW,
        )
    except OSError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"unable to open adapter generated file safely: {rel}",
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
        if (info.st_dev, info.st_ino) != (pre_stat.st_dev, pre_stat.st_ino):
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"adapter generated file changed during validation: {rel}",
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


def validate_harness_output_paths(
    output_dir: Path, *, dir_fd: int | None = None
) -> None:
    """Reject symlinks / non-regular files at paths the harness itself writes."""
    root = (
        None
        if dir_fd is not None
        else _safe_resolve(output_dir.expanduser(), field_name="output_dir")
    )
    for name in HARNESS_OUTPUT_PATHS:
        try:
            if dir_fd is not None:
                try:
                    info = os.lstat(name, dir_fd=dir_fd)
                except FileNotFoundError:
                    continue
            else:
                assert root is not None
                candidate = root / name
                if not os.path.lexists(candidate):
                    continue
                info = os.lstat(candidate)
        except OSError as exc:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"unable to inspect reserved export path: {name}",
                details={"path": name},
            ) from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"reserved export path is not a regular file: {name}",
                details={"path": name},
            )


def validate_output_tree_symlinks(output_dir: Path) -> None:
    """Reject any symlink under ``output_dir`` that escapes or loops."""
    root = _safe_resolve(output_dir.expanduser(), field_name="output_dir")
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        for name in [*dirnames, *filenames]:
            candidate = base / name
            if not candidate.is_symlink():
                continue
            rel = candidate.relative_to(root).as_posix()
            try:
                target = candidate.resolve(strict=False)
            except (ValueError, RuntimeError, OSError) as exc:
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_FAILED,
                    f"unresolvable symlink under output_dir: {rel}",
                    details={"path": rel},
                ) from exc
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_FAILED,
                    f"symlink escapes output_dir: {rel}",
                    details={"path": rel, "target": str(target)},
                ) from exc


def _snapshot_core_files(
    output_dir: Path, *, dir_fd: int | None = None
) -> dict[str, str | None]:
    snapshot: dict[str, str | None] = {}
    for name in CORE_EXPORT_FILES:
        if dir_fd is not None:
            try:
                pre_stat = os.lstat(name, dir_fd=dir_fd)
            except OSError:
                snapshot[name] = None
                continue
            if stat.S_ISLNK(pre_stat.st_mode) or not stat.S_ISREG(pre_stat.st_mode):
                snapshot[name] = None
                continue
            try:
                fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
            except OSError:
                snapshot[name] = None
                continue
            try:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or (
                    info.st_dev,
                    info.st_ino,
                ) != (pre_stat.st_dev, pre_stat.st_ino):
                    snapshot[name] = None
                    continue
                digest = hashlib.sha256()
                with os.fdopen(fd, "rb") as handle:
                    fd = -1
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                snapshot[name] = digest.hexdigest()
            finally:
                if fd >= 0:
                    os.close(fd)
            continue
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
    output_dir: Path,
    before: Mapping[str, str | None],
    *,
    dir_fd: int | None = None,
) -> dict[str, dict[str, str | None]]:
    after = _snapshot_core_files(output_dir, dir_fd=dir_fd)
    return {
        name: {"before_sha256": before.get(name), "after_sha256": after.get(name)}
        for name in CORE_EXPORT_FILES
        if before.get(name) != after.get(name)
    }


def _close_quietly(stream: Any) -> None:
    if stream is None:
        return
    try:
        stream.close()
    except (OSError, ValueError):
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
            bufsize=0,
        )
    except OSError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"failed to start deployment adapter: {exc}",
        ) from exc
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    stdin_fd = proc.stdin.fileno()
    out_fd = proc.stdout.fileno()
    err_fd = proc.stderr.fileno()
    try:
        for fd in (stdin_fd, out_fd, err_fd):
            os.set_blocking(fd, False)
    except OSError as exc:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            _close_quietly(stream)
        _kill_process_group(proc)
        try:
            proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"failed to configure deployment adapter pipes: {exc}",
        ) from exc

    selector = selectors.DefaultSelector()
    selector.register(out_fd, selectors.EVENT_READ, "stdout")
    selector.register(err_fd, selectors.EVENT_READ, "stderr")
    stdin_open = True
    stdin_offset = 0

    def _close_stdin() -> None:
        nonlocal stdin_open
        if not stdin_open:
            return
        stdin_open = False
        try:
            selector.unregister(stdin_fd)
        except (KeyError, ValueError, OSError):
            pass
        _close_quietly(proc.stdin)

    if payload:
        selector.register(stdin_fd, selectors.EVENT_WRITE, "stdin")
    else:
        _close_stdin()

    buffers: dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}
    truncated: dict[str, bool] = {"stdout": False, "stderr": False}
    open_read: set[str] = {"stdout", "stderr"}
    fds_by_name = {"stdout": out_fd, "stderr": err_fd}
    streams_by_name = {"stdout": proc.stdout, "stderr": proc.stderr}

    def _consume(kind: str) -> None:
        fd = fds_by_name[kind]
        for _ in range(64):
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                return
            except (OSError, ValueError):
                chunk = b""
            if not chunk:
                open_read.discard(kind)
                try:
                    selector.unregister(fd)
                except (KeyError, ValueError, OSError):
                    pass
                _close_quietly(streams_by_name[kind])
                return
            remaining = MAX_OUTPUT_BYTES - len(buffers[kind])
            if remaining > 0:
                buffers[kind].extend(chunk[:remaining])
            if len(chunk) > remaining:
                truncated[kind] = True

    started = time.monotonic()
    deadline = started + entry.timeout_seconds
    child_exited = False
    returncode: int | None = None
    exit_deadline: float | None = None
    timed_out = False
    try:
        while True:
            now = time.monotonic()
            if not child_exited:
                rc = proc.poll()
                if rc is not None:
                    child_exited = True
                    returncode = rc
                    exit_deadline = now + _PIPE_GRACE_SECONDS
                    _close_stdin()
                    _kill_process_group(proc)
            if child_exited and not open_read:
                break
            if not child_exited and now >= deadline:
                timed_out = True
                _kill_process_group(proc)
                try:
                    returncode = proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    returncode = proc.returncode
                child_exited = True
                exit_deadline = time.monotonic() + _PIPE_GRACE_SECONDS
                _close_stdin()
            if child_exited and exit_deadline is not None and now >= exit_deadline:
                break
            effective_deadline = (
                exit_deadline
                if child_exited and exit_deadline is not None
                else deadline
            )
            remaining = max(0.0, effective_deadline - now)
            wait_timeout = min(remaining, _POLL_INTERVAL_SECONDS)
            events = selector.select(timeout=wait_timeout)
            for key, _mask in events:
                kind = key.data
                if kind == "stdin":
                    try:
                        written = os.write(
                            stdin_fd,
                            payload[stdin_offset : stdin_offset + 65536],
                        )
                    except BlockingIOError:
                        continue
                    except (BrokenPipeError, OSError, ValueError):
                        _close_stdin()
                        continue
                    stdin_offset += written
                    if stdin_offset >= len(payload):
                        _close_stdin()
                elif kind in open_read:
                    _consume(kind)
        if not child_exited:
            _kill_process_group(proc)
            try:
                returncode = proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                returncode = proc.wait()
            child_exited = True
    finally:
        try:
            selector.close()
        except Exception:  # noqa: BLE001
            pass
        _close_stdin()
        _close_quietly(proc.stdout)
        _close_quietly(proc.stderr)
        if proc.returncode is None:
            try:
                proc.wait(timeout=2.0)
            except Exception:  # noqa: BLE001
                pass
    return _SubprocessOutcome(
        returncode=returncode if returncode is not None else -1,
        stdout=bytes(buffers["stdout"]).decode("utf-8", errors="replace"),
        stderr=bytes(buffers["stderr"]).decode("utf-8", errors="replace"),
        stdout_truncated=truncated["stdout"],
        stderr_truncated=truncated["stderr"],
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
    details = {
        "stdout": outcome.stdout,
        "stderr": outcome.stderr,
        "stdout_truncated": outcome.stdout_truncated,
        "stderr_truncated": outcome.stderr_truncated,
    }
    try:
        return json.loads(stripped)
    except RecursionError as exc:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            "deployment adapter stdout JSON is too deeply nested",
            details=details,
        ) from exc
    except json.JSONDecodeError:
        lines = [line for line in stripped.splitlines() if line.strip()]
        if len(lines) > 1:
            try:
                return json.loads(lines[-1])
            except RecursionError as exc:
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_FAILED,
                    "deployment adapter stdout JSON is too deeply nested",
                    details=details,
                ) from exc
            except json.JSONDecodeError:
                pass
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            "deployment adapter stdout is not valid JSON",
            details=details,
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
    verified_output, dir_fd, _identity = open_output_dir_guard(context.output_dir)
    try:
        safe_context = DeploymentExportContext(
            output_dir=verified_output,
            manifest=copy.deepcopy(context.manifest),
            onnx_path=context.onnx_path,
            task_revision=copy.deepcopy(context.task_revision),
            adapter_config=copy.deepcopy(context.adapter_config),
            joint_pos_semantics=copy.deepcopy(context.joint_pos_semantics)
            or _manifest_joint_pos_semantics(context.manifest),
        )
        kind, target = _resolve_adapter_target(spec, workspace_root=workspace_root)
        if kind == "subprocess":
            result = _SubprocessAdapter(target).invoke(safe_context)
        else:
            result = _invoke_python_adapter(target, safe_context)
        verify_output_dir_guard(verified_output, dir_fd)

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
            _resolve_generated_file(verified_output, rel)
            for rel in result["generated_files"]
        ]
        validate_harness_output_paths(verified_output, dir_fd=dir_fd)
        validate_output_tree_symlinks(verified_output)
        return {"result": result, "files": file_entries}
    finally:
        os.close(dir_fd)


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
    The ``output_dir`` identity (real directory, not a symlink, same
    ``(st_dev, st_ino)``) and core export artifacts are captured before the
    adapter runs and re-verified afterwards; any change fails the export.
    """
    spec = parse_deployment_adapter_spec(spec_raw, workspace_root=workspace_root)
    if spec is None:
        return None
    verified_output, dir_fd, _identity = open_output_dir_guard(output_dir)
    try:
        before = _snapshot_core_files(verified_output, dir_fd=dir_fd)
        context = DeploymentExportContext(
            output_dir=verified_output,
            manifest=copy.deepcopy(dict(manifest)),
            onnx_path=onnx_path,
            task_revision=copy.deepcopy(dict(task_revision)),
            adapter_config=spec.config,
            joint_pos_semantics=_manifest_joint_pos_semantics(manifest),
        )
        try:
            outcome = run_deployment_adapter(
                spec, context, workspace_root=workspace_root
            )
        except DeploymentAdapterError as exc:
            try:
                verify_output_dir_guard(verified_output, dir_fd)
            except DeploymentAdapterError as root_exc:
                raise DeploymentAdapterError(
                    root_exc.code,
                    root_exc.message,
                    details={**root_exc.details, "adapter_error": exc.as_error()},
                ) from exc
            changed = _core_file_changes(
                verified_output, before, dir_fd=dir_fd
            )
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
        verify_output_dir_guard(verified_output, dir_fd)
        changed = _core_file_changes(verified_output, before, dir_fd=dir_fd)
        if changed:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                "deployment adapter modified core export artifact(s): "
                + ", ".join(sorted(changed)),
                details={"modified_files": changed},
            )
        return build_deployment_extension(outcome)
    finally:
        os.close(dir_fd)


__all__ = [
    "CORE_EXPORT_FILES",
    "DEFAULT_SUBPROCESS_TIMEOUT_S",
    "HARNESS_OUTPUT_PATHS",
    "MAX_ADAPTER_NAME_LENGTH",
    "MAX_CONFIG_DEPTH",
    "MAX_CONFIG_SERIALIZED_BYTES",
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
    "open_output_dir_guard",
    "run_deployment_adapter",
    "unregister_deployment_adapter",
    "verify_output_dir_guard",
    "validate_harness_output_paths",
    "validate_output_tree_symlinks",
]
