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
    from orbit_backend.tasks.observations import policy_input_contract

    student = policy_input_contract(task_revision, policy_id="student")
    contract["observation_input"] = student
    contract["observations"] = list(student.get("fields") or contract["observations"])
    return contract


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


def _validate_joint_pos_semantics_entry(
    entry: Any,
    *,
    label: str,
    problems: list[str],
) -> None:
    if not isinstance(entry, dict):
        problems.append(f"{label} must be an object")
        return
    mode = entry.get("mode")
    if mode not in {"absolute", "relative"}:
        problems.append(f"{label}.mode must be 'absolute' or 'relative'")
        return
    if mode == "absolute":
        if set(entry) != {"mode"}:
            problems.append(f"{label} absolute entry must contain only 'mode'")
        return
    expected_keys = {"mode", "relative_to", "joint_names", "home"}
    if set(entry) != expected_keys:
        problems.append(
            f"{label} relative entry must contain exactly "
            f"{sorted(expected_keys)} (got {sorted(entry)})"
        )
    if entry.get("relative_to") != "default":
        problems.append(f"{label}.relative_to must be 'default' for relative joint positions")
    names = entry.get("joint_names")
    home = entry.get("home")
    if not isinstance(names, list) or not names or not all(
        isinstance(item, str) and item for item in names
    ):
        problems.append(f"{label}.joint_names must be a non-empty list of strings")
    if not isinstance(home, list):
        problems.append(f"{label}.home must be a list")
        return
    if isinstance(names, list) and len(home) != len(names):
        problems.append(f"{label}.home length must match joint_names length")
    for index, value in enumerate(home):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{label}.home[{index}] must be a finite number")
        elif not math.isfinite(float(value)):
            problems.append(f"{label}.home[{index}] must be a finite number")


def _validate_joint_pos_semantics_mapping(
    mapping: Any,
    *,
    label: str,
    expected_keys: set[str] | None,
    problems: list[str],
) -> None:
    if not isinstance(mapping, dict):
        problems.append(f"{label} must be an object")
        return
    if expected_keys is not None and set(mapping) != expected_keys:
        problems.append(
            f"{label} keys must match joint_pos field names "
            f"{sorted(expected_keys)} (got {sorted(str(key) for key in mapping)})"
        )
    for field_name, entry in mapping.items():
        if not isinstance(field_name, str) or not field_name:
            problems.append(f"{label} keys must be non-empty field names")
            continue
        _validate_joint_pos_semantics_entry(
            entry,
            label=f"{label}.{field_name}",
            problems=problems,
        )


def _joint_pos_field_names(fields: Any) -> set[str]:
    names: set[str] = set()
    if not isinstance(fields, list):
        return names
    for field in fields:
        if isinstance(field, dict) and field.get("component_type") == "joint_pos":
            name = str(field.get("name") or "")
            if name:
                names.add(name)
    return names


def _validate_joint_pos_semantics(manifest: dict[str, Any], problems: list[str]) -> None:
    from orbit_backend.tasks.joint_pos import (
        default_joint_names_from_task,
        joint_pos_semantics,
        semantics_has_relative,
    )

    top = manifest.get("joint_pos_semantics")
    contract = manifest.get("observation_contract")
    contract_semantics = (
        contract.get("joint_pos_semantics")
        if isinstance(contract, dict) and "joint_pos_semantics" in contract
        else None
    )
    contract_joint_fields = (
        _joint_pos_field_names(contract.get("fields"))
        if isinstance(contract, dict)
        else None
    )
    task = manifest.get("task_revision")
    task_dict = task if isinstance(task, dict) else {}
    task_contract = (
        task_dict.get("observation_input")
        if isinstance(task_dict.get("observation_input"), dict)
        else {}
    )
    task_fields = task_contract.get("fields") or task_dict.get("observations") or []
    expected: dict[str, Any] = {}
    task_recorded = task_contract.get("joint_pos_semantics")
    task_recorded_map = task_recorded if isinstance(task_recorded, dict) else {}
    if isinstance(task_fields, list) and task_fields:
        from orbit_backend.tasks.joint_pos import (
            JointPosParamError,
            resolve_joint_pos_home,
            scene_robot_init_joint_positions,
            validate_relative_home,
        )

        default_names = default_joint_names_from_task(task_dict)
        home_map: dict[str, float] | None = None
        for field in task_fields:
            if not isinstance(field, dict) or field.get("component_type") != "joint_pos":
                continue
            field_name = str(field.get("name") or "")
            if not field_name:
                continue
            params = dict(field.get("params") or {})
            raw_relative = params.get("relative_to")
            if raw_relative is None:
                expected[field_name] = {"mode": "absolute"}
                continue
            if raw_relative != "default":
                problems.append(
                    f"task_revision joint_pos field {field_name!r} has unsupported relative_to {raw_relative!r}"
                )
                continue
            try:
                derived = joint_pos_semantics(
                    [field],
                    scene=task_dict.get("scene"),
                    default_joint_names=default_names,
                )
                expected[field_name] = derived[field_name]
                continue
            except JointPosParamError as exc:
                if exc.code != "joint_pos_explicit_names_required":
                    problems.append(
                        f"joint_pos_semantics cannot be derived for field {field_name!r}: {exc.message}"
                    )
                    continue
            recorded_entry = task_recorded_map.get(field_name)
            names = (
                recorded_entry.get("joint_names")
                if isinstance(recorded_entry, dict)
                else None
            )
            if not (
                isinstance(names, list)
                and names
                and all(isinstance(item, str) and item for item in names)
            ):
                problems.append(
                    f"joint_pos_semantics for field {field_name!r} cannot be derived from "
                    "field params and has no recorded resolved joint_names"
                )
                continue
            try:
                if home_map is None:
                    home_map = validate_relative_home(
                        scene_robot_init_joint_positions(task_dict.get("scene")),
                    )
                expected[field_name] = {
                    "mode": "relative",
                    "relative_to": "default",
                    "joint_names": list(names),
                    "home": resolve_joint_pos_home(list(names), home_map),
                }
            except JointPosParamError as exc:
                problems.append(
                    f"joint_pos_semantics cannot be derived for field {field_name!r}: {exc.message}"
                )
    has_relative = semantics_has_relative(expected)
    expected_keys = set(expected) if expected else (
        _joint_pos_field_names(task_fields) if isinstance(task_fields, list) else set()
    )

    if has_relative:
        if top is None:
            problems.append("joint_pos_semantics is missing from manifest")
        if contract_semantics is None:
            problems.append("observation_contract.joint_pos_semantics is missing")
        if task_recorded is None:
            problems.append(
                "task_revision.observation_input.joint_pos_semantics is missing"
            )
    elif top is None and contract_semantics is None and task_recorded is None:
        return

    if top is not None:
        _validate_joint_pos_semantics_mapping(
            top,
            label="joint_pos_semantics",
            expected_keys=expected_keys,
            problems=problems,
        )
    if contract_semantics is not None:
        _validate_joint_pos_semantics_mapping(
            contract_semantics,
            label="observation_contract.joint_pos_semantics",
            expected_keys=contract_joint_fields if contract_joint_fields is not None else expected_keys,
            problems=problems,
        )
    if task_recorded is not None:
        _validate_joint_pos_semantics_mapping(
            task_recorded,
            label="task_revision.observation_input.joint_pos_semantics",
            expected_keys=expected_keys,
            problems=problems,
        )
    if top is not None and contract_semantics is not None and top != contract_semantics:
        problems.append(
            "joint_pos_semantics mismatch between manifest and observation_contract"
        )
    if task_recorded is not None and task_recorded != expected:
        problems.append(
            "joint_pos_semantics mismatch between task_revision and task fields"
        )
    if has_relative:
        if top is not None and top != expected:
            problems.append(
                "joint_pos_semantics mismatch between manifest and task_revision"
            )
        if contract_semantics is not None and contract_semantics != expected:
            problems.append(
                "joint_pos_semantics mismatch between observation_contract and task_revision"
            )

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
