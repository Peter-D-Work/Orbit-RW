"""Build standardized policy export manifests from TaskRevision contracts.

No HD1910 / balance_config branches — every field comes from the TaskRevision
snapshot and checkpoint metadata.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from orbit_backend.tasks.action_clip import ActionClipError, parse_action_clip


MANIFEST_SCHEMA_VERSION = 1
ONNX_MAX_ABS_ERROR_THRESHOLD = 1e-5


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_entry(path: Path) -> dict[str, Any]:
    return {
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "name": path.name,
    }


def task_revision_contract(task_revision: dict[str, Any]) -> dict[str, Any]:
    """Project TaskRevision fields that define the observation/action contract."""
    sections = (
        "commands",
        "observations",
        "observation_contracts",
        "observation_mappings",
        "action_contracts",
        "actions",
        "rewards",
        "terminations",
        "events",
        "randomization",
        "curriculum",
    )
    contract: dict[str, Any] = {
        "id": task_revision.get("id"),
        "task_id": task_revision.get("task_id"),
        "revision_number": task_revision.get("revision_number"),
        "control_dt": task_revision.get("control_dt"),
        "decimation": task_revision.get("decimation"),
        "content_sha256": task_revision.get("content_sha256"),
        "scene": task_revision.get("scene") or {},
        "role_binding": task_revision.get("role_binding") or {},
    }
    for section in sections:
        contract[section] = task_revision.get(section) or []
    from orbit_backend.tasks.observation_params import PRIVILEGED_ROLES, export_contract, export_field
    from orbit_backend.tasks.observations import policy_input_contract

    # Same rule as the engine export: no privileged contracts, no training-only params.
    contracts = [item for item in contract["observation_contracts"] if isinstance(item, dict)]
    privileged = {str(c.get("contract_id") or "") for c in contracts if c.get("role") in PRIVILEGED_ROLES}
    contract["observations"] = [export_field(item) for item in contract["observations"]]
    contract["observation_contracts"] = [
        export_contract(item) for item in contracts if item.get("role") not in PRIVILEGED_ROLES
    ]
    contract["observation_mappings"] = [
        item
        for item in contract["observation_mappings"]
        if not (
            isinstance(item, dict)
            and {item.get("source_contract_id"), item.get("target_contract_id")} & privileged
        )
    ]
    student = export_contract(policy_input_contract(task_revision, policy_id="student"))
    contract["observation_input"] = student
    contract["observations"] = list(student.get("fields") or contract["observations"])
    return contract


def action_transform_contract(task_revision: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Effective evaluation action transform: runtime scale range and hardware target limits.

    Evaluation/export pin ``runtime_scale_range`` to ``[1.0, 1.0]`` unless the scene opts
    into ``domain_randomization``; ``joint_target_limits`` stay active. Only actions that
    declare these params appear in the contract.
    """
    actions = task_revision.get("actions") or []
    scene = task_revision.get("scene") or {}
    randomization = scene.get("randomization") if isinstance(scene, dict) else None
    keep_dr = isinstance(randomization, dict) and randomization.get("domain_randomization") is True
    runtime_scale_range: dict[str, list[float]] = {}
    target_limits: dict[str, dict[str, list[float]]] = {}
    for item in actions if isinstance(actions, list) else []:
        if not isinstance(item, dict) or item.get("component_type") != "joint_position":
            continue
        name = str(item.get("name") or "joint_position")
        params = item.get("params") if isinstance(item.get("params"), dict) else {}
        raw_range = params.get("runtime_scale_range")
        if (
            isinstance(raw_range, (list, tuple))
            and len(raw_range) == 2
            and all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                for value in raw_range
            )
        ):
            runtime_scale_range[name] = (
                [float(raw_range[0]), float(raw_range[1])] if keep_dr else [1.0, 1.0]
            )
        raw_limits = params.get("joint_target_limits")
        if raw_limits is not None:
            try:
                target_limits[name] = parse_action_clip(raw_limits)
            except ActionClipError:
                pass  # invalid limits are rejected by task validation
    return runtime_scale_range, target_limits


def build_manifest(
    *,
    checkpoint_id: str,
    checkpoint_sha256: str,
    model_revision_id: str,
    task_revision: dict[str, Any],
    observation_dim: int,
    action_dim: int,
    files: dict[str, dict[str, Any]],
    consistency: dict[str, Any],
    export_id: str,
    deployment_extensions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a Manifest dict suitable for ``manifest.json``."""
    if "balance_config" in task_revision or "BALANCE_TASK_ID" in task_revision:
        raise ValueError("HD1910 / balance_config fields are not allowed in TaskRevision manifests")
    threshold = float(consistency.get("threshold", ONNX_MAX_ABS_ERROR_THRESHOLD))
    max_err = float(consistency["max_abs_error"])
    passed = bool(consistency.get("passed", max_err < threshold))
    task_contract = task_revision_contract(task_revision)
    observation_contract = task_contract.get("observation_input")
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "export_id": export_id,
        "checkpoint_id": checkpoint_id,
        "checkpoint_sha256": checkpoint_sha256,
        "model_revision_id": model_revision_id,
        "task_revision_id": task_revision.get("id"),
        "task_revision": task_contract,
        "observation_dim": int(observation_dim),
        "observation_contract": observation_contract,
        "action_dim": int(action_dim),
        "files": files,
        "consistency": {
            "max_abs_error": max_err,
            "threshold": threshold,
            "passed": passed,
            "num_samples": int(consistency.get("num_samples", 0)),
            "backend": consistency.get("backend", "onnxruntime"),
        },
    }
    if isinstance(observation_contract, dict) and observation_contract.get("joint_pos_semantics"):
        manifest["joint_pos_semantics"] = dict(observation_contract["joint_pos_semantics"])
    runtime_scale_range, target_limits = action_transform_contract(task_revision)
    if runtime_scale_range:
        manifest["action_runtime_scale_range"] = runtime_scale_range
    if target_limits:
        manifest["action_target_limits"] = target_limits
    if deployment_extensions is not None:
        manifest["deployment_extensions"] = deployment_extensions
    return manifest


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate_manifest(manifest: dict[str, Any]) -> list[str]:
    """Return a list of validation problems (empty means OK)."""
    problems: list[str] = []
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        problems.append("schema_version mismatch")
    for key in (
        "export_id",
        "checkpoint_id",
        "checkpoint_sha256",
        "model_revision_id",
        "task_revision_id",
        "task_revision",
        "observation_dim",
        "action_dim",
        "files",
        "consistency",
    ):
        if key not in manifest:
            problems.append(f"missing field: {key}")
    task = manifest.get("task_revision")
    if isinstance(task, dict):
        if "balance_config" in task or "BALANCE_TASK_ID" in task:
            problems.append("HD1910 / balance_config must not appear in task_revision")
    else:
        problems.append("task_revision must be an object")
    files = manifest.get("files")
    if isinstance(files, dict):
        for name in ("policy.onnx", "policy.pt"):
            entry = files.get(name)
            if not isinstance(entry, dict) or "sha256" not in entry:
                problems.append(f"files.{name} incomplete")
    else:
        problems.append("files must be an object")
    consistency = manifest.get("consistency")
    if isinstance(consistency, dict):
        try:
            max_err = float(consistency["max_abs_error"])
            threshold = float(consistency.get("threshold", ONNX_MAX_ABS_ERROR_THRESHOLD))
        except (KeyError, TypeError, ValueError):
            problems.append("consistency.max_abs_error invalid")
        else:
            if max_err >= threshold or not consistency.get("passed", False):
                problems.append(
                    f"PT/ONNX max_abs_error {max_err} does not pass threshold {threshold}"
                )
    else:
        problems.append("consistency must be an object")
    _validate_deployment_extensions(manifest, problems)
    _validate_joint_pos_semantics(manifest, problems)
    return problems


def _validate_joint_pos_semantics(manifest: dict[str, Any], problems: list[str]) -> None:
    """Every copy of ``joint_pos_semantics`` must equal the derivation from the task."""
    from orbit_backend.tasks.joint_pos import (
        JointPosParamError,
        joint_pos_semantics,
        semantics_has_relative,
    )

    def _dict(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    contract = _dict(manifest.get("observation_contract"))
    task = _dict(manifest.get("task_revision"))
    task_contract = _dict(task.get("observation_input"))
    fields = task_contract.get("fields") or task.get("observations")
    try:
        expected = joint_pos_semantics(
            [item for item in fields if isinstance(item, dict)] if isinstance(fields, list) else [],
            scene=task.get("scene"),
        )
    except JointPosParamError as exc:
        problems.append(f"joint_pos_semantics cannot be derived: {exc.message}")
        return
    relative = semantics_has_relative(expected)
    copies = {
        "joint_pos_semantics": manifest.get("joint_pos_semantics"),
        "observation_contract.joint_pos_semantics": contract.get("joint_pos_semantics"),
        "task_revision.observation_input.joint_pos_semantics": task_contract.get(
            "joint_pos_semantics"
        ),
    }
    for label, value in copies.items():
        if value is None:
            if relative:
                problems.append(f"{label} is missing")
        elif value != expected:
            problems.append(f"{label} mismatch with task_revision fields and HOME")

_PROTECTED_DEPLOYMENT_FILES = frozenset(
    {
        "policy.onnx",
        "policy.pt",
        "manifest.json",
        "result.json",
        "bundle.zip",
        "export_spec.json",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _validate_deployment_extensions(manifest: dict[str, Any], problems: list[str]) -> None:
    if "deployment_extensions" not in manifest:
        return
    extension = manifest.get("deployment_extensions")
    if not isinstance(extension, dict):
        problems.append("deployment_extensions must be an object")
        return
    for key in ("adapter_id", "adapter_version"):
        value = extension.get(key)
        if not isinstance(value, str) or not value.strip():
            problems.append(f"deployment_extensions.{key} incomplete")
    preflight = extension.get("preflight")
    if not isinstance(preflight, dict):
        problems.append("deployment_extensions.preflight must be an object")
    else:
        if preflight.get("passed") is not True:
            problems.append("deployment_extensions.preflight did not pass")
        if not isinstance(preflight.get("checks", []), list):
            problems.append("deployment_extensions.preflight.checks must be a list")
        if not isinstance(preflight.get("errors", []), list):
            problems.append("deployment_extensions.preflight.errors must be a list")
    generated = extension.get("generated_files")
    if not isinstance(generated, list):
        problems.append("deployment_extensions.generated_files must be a list")
    else:
        from orbit_backend.storage.errors import InvalidArtifactPath
        from orbit_backend.storage.paths import validate_relative_path

        seen: set[str] = set()
        for item in generated:
            if not isinstance(item, dict):
                problems.append("deployment_extensions.generated_files entries must be objects")
                continue
            name = item.get("name")
            if not isinstance(name, str):
                problems.append("deployment_extensions generated file name invalid")
                continue
            try:
                rel = validate_relative_path(name)
            except InvalidArtifactPath:
                problems.append(
                    f"deployment_extensions generated file path unsafe: {name!r}"
                )
                continue
            normalized = rel.as_posix()
            if normalized in _PROTECTED_DEPLOYMENT_FILES:
                problems.append(
                    f"deployment_extensions must not overwrite protected file: {normalized}"
                )
            if normalized in seen:
                problems.append(
                    f"deployment_extensions generated file duplicated: {normalized}"
                )
            seen.add(normalized)
            sha = item.get("sha256")
            if not isinstance(sha, str) or not _SHA256_RE.match(sha):
                problems.append(
                    f"deployment_extensions generated file sha256 invalid: {normalized}"
                )
            size = item.get("size_bytes")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                problems.append(
                    f"deployment_extensions generated file size_bytes invalid: {normalized}"
                )
    if "metadata" in extension and not isinstance(extension.get("metadata"), dict):
        problems.append("deployment_extensions.metadata must be an object")
