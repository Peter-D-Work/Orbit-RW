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

Adapters are discovered through two controlled mechanisms:

1. Python adapters: explicitly registered names (``register_deployment_adapter``)
   or entry points in the ``orbit.deployment_adapters`` group.
2. Explicitly configured subprocess commands (argv list, never ``shell=True``)
   exchanging JSON on stdin/stdout with a hard timeout.

Security boundary: every generated file must be a clean relative path inside
``output_dir`` (``ensure_within_root``) and must never target the core export
artifacts (``policy.onnx`` / ``policy.pt`` / ``manifest.json`` / ``result.json``).
If ``preflight.passed`` is false or a subprocess exits non-zero, the boundary
raises :class:`DeploymentAdapterError` and blocks the export.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from orbit_engine_mjlab.smoke_spec import SpecRejected, ensure_within_root

DEPLOYMENT_ADAPTER_ENTRY_POINT_GROUP = "orbit.deployment_adapters"
DEPLOYMENT_EXTENSIONS_KEY = "deployment_extensions"
DEFAULT_SUBPROCESS_TIMEOUT_S = 60.0
MAX_SUBPROCESS_TIMEOUT_S = 600.0
MAX_COMMAND_ARGS = 64
MAX_COMMAND_ARG_LENGTH = 1024
PROTECTED_EXPORT_FILES: frozenset[str] = frozenset(
    {"policy.onnx", "policy.pt", "manifest.json", "result.json"}
)

EXPORT_ADAPTER_INVALID_CONFIG = "EXPORT_ADAPTER_INVALID_CONFIG"
EXPORT_ADAPTER_NOT_FOUND = "EXPORT_ADAPTER_NOT_FOUND"
EXPORT_ADAPTER_FAILED = "EXPORT_ADAPTER_FAILED"
EXPORT_ADAPTER_PREFLIGHT_FAILED = "EXPORT_ADAPTER_PREFLIGHT_FAILED"
EXPORT_ADAPTER_PATH_ESCAPE = "EXPORT_ADAPTER_PATH_ESCAPE"
EXPORT_ADAPTER_PROTECTED_FILE = "EXPORT_ADAPTER_PROTECTED_FILE"
EXPORT_ADAPTER_INVALID_RESULT = "EXPORT_ADAPTER_INVALID_RESULT"

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_SCRIPT_SUFFIXES: frozenset[str] = frozenset(
    {".py", ".sh", ".bash", ".js", ".mjs", ".cjs", ".rb", ".pl", ".ps1"}
)
_ALLOWED_SPEC_KEYS: frozenset[str] = frozenset(
    {"kind", "name", "entry_point", "command", "timeout_seconds", "config"}
)
_ADAPTER_KINDS: frozenset[str] = frozenset(
    {"auto", "registered", "entry_point", "subprocess"}
)
AdapterKind = Literal["auto", "registered", "entry_point", "subprocess"]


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

    ``export`` performs the deployment-specific generation and returns the
    structured result. An adapter may also implement an optional
    ``preflight(context)`` hook returning ``{"passed": bool, "checks": [...],
    "errors": [...]}``; the boundary calls it after ``export`` completes and
    combines both preflight reports (both must pass).
    """

    adapter_id: str
    adapter_version: str

    def export(self, context: DeploymentExportContext) -> Mapping[str, Any]:
        """Generate deployment files inside ``context.output_dir``."""


@dataclass(frozen=True)
class DeploymentAdapterSpec:
    """Validated, normalized adapter configuration."""

    kind: AdapterKind = "auto"
    name: str | None = None
    command: tuple[str, ...] = ()
    timeout_seconds: float = DEFAULT_SUBPROCESS_TIMEOUT_S
    config: dict[str, Any] = field(default_factory=dict)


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
    parts = value.replace("\\", "/").split("/")
    return any(part == ".." for part in parts)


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


def _validate_command_element(idx: int, item: Any) -> str:
    field_name = f"command[{idx}]"
    if not isinstance(item, str) or not item.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment_adapter.{field_name} must be a non-empty string",
            details={"field": field_name},
        )
    if (
        len(item) > MAX_COMMAND_ARG_LENGTH
        or "\x00" in item
        or "\n" in item
        or "\r" in item
    ):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment_adapter.{field_name} contains forbidden control characters",
            details={"field": field_name},
        )
    if _has_traversal_segment(item):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_PATH_ESCAPE,
            f"deployment_adapter.{field_name} must not contain '..' path segments",
            details={"field": field_name},
        )
    return item


def _validate_subprocess_command(
    raw: Any,
    *,
    workspace_root: Path | None,
) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter.command must be a non-empty argv list",
            details={"field": "command"},
        )
    if len(raw) > MAX_COMMAND_ARGS:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment_adapter.command must have at most {MAX_COMMAND_ARGS} entries",
            details={"field": "command"},
        )
    out: list[str] = []
    for idx, item in enumerate(raw):
        value = _validate_command_element(idx, item)
        if idx == 0:
            if "/" in value or "\\" in value:
                exe = Path(value)
                if not exe.is_absolute():
                    raise DeploymentAdapterError(
                        EXPORT_ADAPTER_INVALID_CONFIG,
                        "deployment_adapter.command[0] path must be absolute",
                        details={"field": "command[0]"},
                    )
                if not exe.is_file():
                    raise DeploymentAdapterError(
                        EXPORT_ADAPTER_INVALID_CONFIG,
                        f"deployment_adapter.command[0] executable missing: {exe}",
                        details={"field": "command[0]"},
                    )
            out.append(value)
            continue
        if value.startswith("-"):
            out.append(value)
            continue
        candidate = Path(value)
        if candidate.suffix.lower() in _SCRIPT_SUFFIXES:
            if workspace_root is None:
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_INVALID_CONFIG,
                    "workspace_root is required to validate adapter script paths",
                    details={"field": f"command[{idx}]"},
                )
            if not candidate.is_absolute():
                candidate = workspace_root / candidate
            try:
                resolved = ensure_within_root(
                    candidate, workspace_root, field_name=f"command[{idx}]"
                )
            except SpecRejected as exc:
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_PATH_ESCAPE,
                    f"adapter script escapes workspace root: {value}",
                    details={"field": f"command[{idx}]"},
                ) from exc
            if not resolved.is_file():
                raise DeploymentAdapterError(
                    EXPORT_ADAPTER_INVALID_CONFIG,
                    f"adapter script missing: {resolved}",
                    details={"field": f"command[{idx}]"},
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
    """Validate and normalize the ``deployment_adapter`` export spec field.

    ``None`` means no adapter is configured (legacy export behaviour).
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        name = _validate_adapter_name(raw, field_name="name")
        return DeploymentAdapterSpec(kind="auto", name=name)
    if not isinstance(raw, Mapping):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter must be an adapter name string or an object",
            details={"field": "deployment_adapter"},
        )
    unknown_keys = sorted(set(raw.keys()) - _ALLOWED_SPEC_KEYS)
    if unknown_keys:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            f"deployment_adapter has unsupported keys: {', '.join(map(str, unknown_keys))}",
            details={"field": "deployment_adapter", "unknown_keys": unknown_keys},
        )

    config = _validate_adapter_config_value(raw.get("config"))
    timeout_seconds = _validate_timeout(
        raw.get("timeout_seconds", DEFAULT_SUBPROCESS_TIMEOUT_S)
    )

    raw_kind = raw.get("kind")
    kind: AdapterKind
    if raw_kind is None:
        kind = "subprocess" if raw.get("command") is not None else "auto"
    elif isinstance(raw_kind, str) and raw_kind in _ADAPTER_KINDS:
        kind = raw_kind  # type: ignore[assignment]
    else:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter.kind must be one of: auto, registered, entry_point, subprocess",
            details={"field": "kind"},
        )

    name_value = raw.get("name")
    entry_point_value = raw.get("entry_point")
    if entry_point_value is not None:
        if name_value is not None and name_value != entry_point_value:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_INVALID_CONFIG,
                "deployment_adapter.name and entry_point disagree",
                details={"field": "entry_point"},
            )
        name_value = entry_point_value
    command_raw = raw.get("command")

    if kind == "subprocess":
        if name_value is not None:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_INVALID_CONFIG,
                "deployment_adapter.name is not allowed for subprocess adapters",
                details={"field": "name"},
            )
        if command_raw is None:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_INVALID_CONFIG,
                "deployment_adapter.command is required for subprocess adapters",
                details={"field": "command"},
            )
        command = _validate_subprocess_command(command_raw, workspace_root=workspace_root)
        return DeploymentAdapterSpec(
            kind="subprocess",
            command=command,
            timeout_seconds=timeout_seconds,
            config=config,
        )

    if command_raw is not None:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter.command is only allowed for subprocess adapters",
            details={"field": "command"},
        )
    if name_value is None:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "deployment_adapter.name is required for Python adapters",
            details={"field": "name"},
        )
    name = _validate_adapter_name(name_value, field_name="name")
    return DeploymentAdapterSpec(
        kind=kind,
        name=name,
        timeout_seconds=timeout_seconds,
        config=config,
    )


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


def resolve_deployment_adapter(spec: DeploymentAdapterSpec) -> Any:
    """Resolve a registered name or entry point to an adapter instance."""
    if spec.kind == "subprocess":
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_CONFIG,
            "subprocess adapters are not resolved as Python objects",
        )
    assert spec.name is not None
    if spec.kind in ("auto", "registered") and spec.name in _REGISTERED_ADAPTERS:
        adapter = _instantiate_adapter(_REGISTERED_ADAPTERS[spec.name])
    elif spec.kind in ("auto", "entry_point"):
        loaded = _discover_entry_point(spec.name)
        if loaded is None:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_NOT_FOUND,
                f"deployment adapter not found: {spec.name}",
                details={"name": spec.name},
            )
        adapter = _instantiate_adapter(loaded)
    else:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_NOT_FOUND,
            f"deployment adapter not registered: {spec.name}",
            details={"name": spec.name},
        )
    if not callable(getattr(adapter, "export", None)):
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"deployment adapter '{spec.name}' does not implement export(context)",
            details={"name": spec.name},
        )
    adapter_id = getattr(adapter, "adapter_id", None)
    adapter_version = getattr(adapter, "adapter_version", None)
    if not isinstance(adapter_id, str) or not adapter_id.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"deployment adapter '{spec.name}' must define a non-empty adapter_id",
            details={"name": spec.name},
        )
    if not isinstance(adapter_version, str) or not adapter_version.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"deployment adapter '{spec.name}' must define a non-empty adapter_version",
            details={"name": spec.name},
        )
    return adapter


def _validate_generated_rel(raw_rel: Any) -> str:
    if not isinstance(raw_rel, str) or not raw_rel.strip():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_INVALID_RESULT,
            "adapter generated_files entries must be non-empty relative path strings",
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
    if not resolved.is_file():
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            f"adapter generated file is missing: {rel}",
            details={"file": rel},
        )
    return {
        "name": rel,
        "sha256": _sha256_file(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def _truncate(text: str | bytes | None, limit: int = 4000) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text if len(text) <= limit else text[-limit:]


def _parse_subprocess_output(stdout: str) -> Any:
    stripped = stdout.strip()
    if not stripped:
        raise DeploymentAdapterError(
            EXPORT_ADAPTER_FAILED,
            "deployment adapter produced no JSON output on stdout",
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
            details={"stdout": _truncate(stdout)},
        ) from None


class _SubprocessAdapter:
    def __init__(self, spec: DeploymentAdapterSpec) -> None:
        self._spec = spec

    def invoke(self, context: DeploymentExportContext) -> dict[str, Any]:
        request = {"version": 1, "context": context.to_payload()}
        try:
            payload = json.dumps(request, ensure_ascii=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                "adapter context is not JSON serializable",
            ) from exc
        try:
            proc = subprocess.run(
                list(self._spec.command),
                input=payload,
                capture_output=True,
                text=True,
                timeout=self._spec.timeout_seconds,
                cwd=str(context.output_dir),
                env=_subprocess_env(),
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"deployment adapter timed out after {self._spec.timeout_seconds}s",
                details={
                    "reason": "timeout",
                    "timeout_seconds": self._spec.timeout_seconds,
                },
            ) from exc
        except OSError as exc:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"failed to start deployment adapter: {exc}",
            ) from exc
        if proc.returncode != 0:
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_PREFLIGHT_FAILED,
                f"deployment adapter exited with code {proc.returncode}",
                details={
                    "reason": "nonzero_exit",
                    "returncode": proc.returncode,
                    "stdout": _truncate(proc.stdout),
                    "stderr": _truncate(proc.stderr),
                },
            )
        raw = _parse_subprocess_output(proc.stdout)
        try:
            return _normalize_adapter_result(raw)
        except DeploymentAdapterError as exc:
            if exc.details:
                exc.details["stdout"] = _truncate(proc.stdout)
            else:
                exc.details = {"stdout": _truncate(proc.stdout)}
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
    return (
        f"deployment adapter '{result['adapter_id']}' preflight failed"
    )


def run_deployment_adapter(
    spec: DeploymentAdapterSpec,
    context: DeploymentExportContext,
) -> dict[str, Any]:
    """Invoke an adapter and validate its result against the safety boundary.

    Returns ``{"result": normalized_result, "files": [entry, ...]}`` where each
    file entry is ``{"name", "sha256", "size_bytes"}``. Raises
    :class:`DeploymentAdapterError` when the adapter fails, escapes
    ``output_dir``, targets a protected core file, or reports a failed preflight.
    """
    output_dir = context.output_dir.expanduser().resolve()
    safe_context = DeploymentExportContext(
        output_dir=output_dir,
        manifest=copy.deepcopy(context.manifest),
        onnx_path=context.onnx_path,
        task_revision=copy.deepcopy(context.task_revision),
        adapter_config=copy.deepcopy(context.adapter_config),
    )
    if spec.kind == "subprocess":
        adapter = _SubprocessAdapter(spec)
        if not output_dir.is_dir():
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_FAILED,
                f"export output_dir does not exist: {output_dir}",
            )
        result = adapter.invoke(safe_context)
    else:
        adapter_obj = resolve_deployment_adapter(spec)
        result = _invoke_python_adapter(adapter_obj, safe_context)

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
    workspace_root: Path | None,
    output_dir: Path,
    manifest: Mapping[str, Any],
    onnx_path: Path,
    task_revision: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Parse ``spec_raw``, run the adapter, and return ``deployment_extensions``.

    Returns ``None`` when ``spec_raw`` is ``None`` (no adapter configured).
    """
    spec = parse_deployment_adapter_spec(spec_raw, workspace_root=workspace_root)
    if spec is None:
        return None
    context = DeploymentExportContext(
        output_dir=output_dir,
        manifest=copy.deepcopy(dict(manifest)),
        onnx_path=onnx_path,
        task_revision=copy.deepcopy(dict(task_revision)),
        adapter_config=spec.config,
    )
    outcome = run_deployment_adapter(spec, context)
    return build_deployment_extension(outcome)


__all__ = [
    "DEFAULT_SUBPROCESS_TIMEOUT_S",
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
    "MAX_SUBPROCESS_TIMEOUT_S",
    "PROTECTED_EXPORT_FILES",
    "build_deployment_extension",
    "parse_deployment_adapter_spec",
    "register_deployment_adapter",
    "registered_deployment_adapters",
    "resolve_deployment_adapter",
    "run_configured_deployment_adapter",
    "run_deployment_adapter",
    "unregister_deployment_adapter",
]
