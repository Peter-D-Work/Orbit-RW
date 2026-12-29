"""CPU-only Evaluation Protocol validation, hashing, metrics and regression.

Must never import torch, mjlab, or warp.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from pydantic import ValidationError

from orbit_backend.domain import (
    EvaluationProtocol,
    EvaluationProtocolMetric,
    EvaluationProtocolPassCriterion,
    EvaluationProtocolScene,
    TaskRevision,
)
from orbit_backend.evaluation.errors import EvaluationConfigError
from orbit_backend.evaluation.twist import validate_twist_override
from orbit_backend.tasks.dr_params import nominal_evaluation_task
from orbit_backend.tasks.joint_pos import (
    JointPosParamError,
    joint_pos_semantics,
    model_structure_movable_joint_names,
    scene_robot_init_joint_positions,
    validate_relative_home,
)
from orbit_backend.tasks.observations import resolve_observation_contracts
from orbit_backend.tasks.scene import (
    OPTIONAL_SCENE_SECTIONS,
    TaskScene,
    default_task_scene,
    scene_to_hash_dict,
)
from orbit_backend.training.capabilities import check_task_capabilities
from orbit_backend.training.service import task_revision_snapshot

METRIC_KINDS = frozenset(
    {
        "mean_reward",
        "episode_return",
        "survival_rate",
        "terminated_episode_rate",
        "field_threshold_rate",
    }
)
SCENE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
UNSUPPORTED_SCENE_KEYS = frozenset(
    {
        "heightfield",
        "height_field",
        "hfield",
        "backlash",
        "gear_backlash",
    }
)


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def protocol_content_sha256(payload: dict[str, Any]) -> str:
    body = {
        "name": payload["name"],
        "model_revision_id": payload["model_revision_id"],
        "task_revision_id": payload["task_revision_id"],
        "seeds": list(payload["seeds"]),
        "scenes": payload["scenes"],
        "num_episodes": payload["num_episodes"],
        "max_steps": payload["max_steps"],
        "metrics": payload["metrics"],
        "regression_thresholds": payload["regression_thresholds"],
        "pass_criteria": payload.get("pass_criteria"),
    }
    if payload.get("twist_override") is not None:
        body["twist_override"] = payload["twist_override"]
    return hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()


def _as_int(value: Any, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvaluationConfigError(f"{field} must be an integer")
    return value


def _contract_field_names(task: TaskRevision, contract_id: str) -> set[str]:
    for contract in resolve_observation_contracts(task):
        if contract.contract_id == contract_id:
            return {field.name for field in contract.fields}
    raise EvaluationConfigError(
        f"observation contract {contract_id!r} is not declared on the task revision"
    )


OPTIONAL_TASK_SCENE_SECTIONS = OPTIONAL_SCENE_SECTIONS


def _deep_merge_scene(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_scene(merged[key], value)
        else:
            merged[key] = value
    return merged


def _dropped_task_sections(
    task_value: Any,
    default_value: Any,
    raw_value: Any,
    *,
    path: str = "",
) -> list[str]:
    """Return task scene paths that a replacement scene would silently discard."""
    if not isinstance(task_value, dict) or not isinstance(raw_value, dict):
        return []
    dropped: list[str] = []
    default_dict = default_value if isinstance(default_value, dict) else {}
    for key, task_item in task_value.items():
        child_path = f"{path}.{key}" if path else key
        if key not in raw_value:
            if (not path and key in OPTIONAL_TASK_SCENE_SECTIONS) or task_item != default_dict.get(key):
                dropped.append(child_path)
            continue
        raw_item = raw_value[key]
        if isinstance(task_item, dict) and isinstance(raw_item, dict):
            dropped.extend(
                _dropped_task_sections(
                    task_item,
                    default_dict.get(key),
                    raw_item,
                    path=child_path,
                )
            )
    return dropped


def _validate_scene(scene_id: str, raw_scene: Any) -> dict[str, Any]:
    if not isinstance(raw_scene, dict):
        raise EvaluationConfigError(f"scene {scene_id!r} must be an object")
    unknown = sorted(set(raw_scene) - set(TaskScene.model_fields))
    unsupported = sorted(set(raw_scene) & UNSUPPORTED_SCENE_KEYS)
    if unknown or unsupported:
        names = ", ".join(unknown + unsupported)
        raise EvaluationConfigError(
            f"scene {scene_id!r} contains unsupported fields: {names}"
        )
    try:
        parsed = TaskScene.model_validate(raw_scene)
    except ValidationError as exc:
        raise EvaluationConfigError(f"scene {scene_id!r} is invalid: {exc}") from exc
    return scene_to_hash_dict(parsed)


def _validate_protocol_scene(
    scene_id: str,
    raw_scene: Any,
    *,
    task_scene: dict[str, Any],
    inherit_task_scene: bool,
) -> dict[str, Any]:
    if not isinstance(raw_scene, dict):
        raise EvaluationConfigError(f"scene {scene_id!r} must be an object")
    unknown = sorted(set(raw_scene) - set(TaskScene.model_fields))
    unsupported = sorted(set(raw_scene) & UNSUPPORTED_SCENE_KEYS)
    if unknown or unsupported:
        names = ", ".join(unknown + unsupported)
        raise EvaluationConfigError(
            f"scene {scene_id!r} contains unsupported fields: {names}"
        )
    if inherit_task_scene:
        merged = _deep_merge_scene(task_scene, raw_scene)
        try:
            parsed = TaskScene.model_validate(merged)
        except ValidationError as exc:
            raise EvaluationConfigError(f"scene {scene_id!r} is invalid: {exc}") from exc
        return scene_to_hash_dict(parsed)
    default_scene = scene_to_hash_dict(default_task_scene())
    dropped = _dropped_task_sections(task_scene, default_scene, raw_scene)
    if dropped:
        raise EvaluationConfigError(
            f"scene {scene_id!r} does not inherit the task scene and omits task scene "
            f"section(s) {', '.join(sorted(dropped))}; set inherit_task_scene=true to "
            "inherit them, provide them explicitly, or use null to clear an optional section"
        )
    return _validate_scene(scene_id, raw_scene)


def _reject_unexecutable_scene(
    task: TaskRevision,
    scene_id: str,
    scene: dict[str, Any],
    *,
    model_structure: dict[str, Any] | None = None,
) -> None:
    snapshot = task_revision_snapshot(task)
    snapshot["scene"] = scene
    snapshot = nominal_evaluation_task(snapshot)  # check what the engine will evaluate
    rejection = check_task_capabilities(
        snapshot,
        model_structure=model_structure,
        # If the model structure cannot be loaded, defer XML backlash command-field
        # checks to the engine (same treatment for static and DR backlash).
        defer_unresolved_backlash=model_structure is None,
    )
    if rejection is not None:
        raise EvaluationConfigError(
            f"scene {scene_id!r} is not executable by the current engine: {rejection.message}"
        )


def _reject_relative_home_change(
    task: TaskRevision,
    scene_id: str,
    scene: dict[str, Any],
    *,
    model_structure: dict[str, Any] | None = None,
) -> None:
    """Reject protocol scenes that change the HOME vector of a relative joint_pos field."""
    fields = list(task.observations)
    for contract in task.observation_contracts:
        fields.extend(contract.fields)
    relative = [
        field
        for field in fields
        if field.component_type == "joint_pos" and field.params.get("relative_to") is not None
    ]
    if not relative:
        return
    task_scene = scene_to_hash_dict(TaskScene.model_validate(task.scene))
    try:
        validate_relative_home(
            scene_robot_init_joint_positions(scene),
            available_joint_names=model_structure_movable_joint_names(model_structure),
        )
        # One field at a time: contracts may reuse a field name with other joints.
        changed = sorted(
            {
                field.name
                for field in relative
                if joint_pos_semantics([field], scene=scene)
                != joint_pos_semantics([field], scene=task_scene)
            }
        )
    except JointPosParamError as exc:
        raise EvaluationConfigError(
            f"scene {scene_id!r} cannot be validated against relative joint_pos "
            f"observations: {exc.message}"
        ) from exc
    if changed:
        raise EvaluationConfigError(
            f"scene {scene_id!r} changes the HOME pose used by relative joint_pos "
            f"observation field(s) {', '.join(changed)}; protocol scenes must preserve "
            "scene.robot_init.joint_positions HOME for relative observations"
        )


def validate_protocol_payload(
    payload: dict[str, Any],
    *,
    task: TaskRevision,
    model_structure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate create payload and return a normalized protocol body.

    ``model_structure`` should be supplied by callers that can load the model revision
    (EvaluationService); when omitted, XML backlash command-field checks that need the
    model are deferred to the engine translator.
    """
    name = str(payload.get("name") or "").strip()
    if not name:
        raise EvaluationConfigError("name is required")
    model_revision_id = str(payload.get("model_revision_id") or "")
    task_revision_id = str(payload.get("task_revision_id") or "")
    if not model_revision_id or not task_revision_id:
        raise EvaluationConfigError("model_revision_id and task_revision_id are required")

    seeds_raw = payload.get("seeds")
    if not isinstance(seeds_raw, list) or not seeds_raw:
        raise EvaluationConfigError("seeds must contain at least one integer")
    seeds = [_as_int(item, field="seeds[]") for item in seeds_raw]

    task_scene = scene_to_hash_dict(TaskScene.model_validate(task.scene))
    protocol_inherit = payload.get("inherit_task_scene", False)
    if protocol_inherit is None:
        protocol_inherit = False
    if not isinstance(protocol_inherit, bool):
        raise EvaluationConfigError("inherit_task_scene must be a boolean")
    scenes_raw = payload.get("scenes")
    if not isinstance(scenes_raw, list) or not scenes_raw:
        raise EvaluationConfigError("scenes must contain at least one scene")
    scenes: list[dict[str, Any]] = []
    seen_scene_ids: set[str] = set()
    for item in scenes_raw:
        if not isinstance(item, dict):
            raise EvaluationConfigError("each scene must contain scene_id and scene")
        scene_id = str(item.get("scene_id") or "").strip()
        if not scene_id:
            raise EvaluationConfigError("scene_id is required")
        if ".." in scene_id or not SCENE_ID_PATTERN.fullmatch(scene_id):
            raise EvaluationConfigError(
                "scene_id must match ^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$ and must not contain '..'"
            )
        if scene_id in seen_scene_ids:
            raise EvaluationConfigError(f"duplicate scene_id: {scene_id}")
        seen_scene_ids.add(scene_id)
        inherit_raw = item.get("inherit_task_scene", protocol_inherit)
        if not isinstance(inherit_raw, bool):
            raise EvaluationConfigError("inherit_task_scene must be a boolean")
        parsed_scene = _validate_protocol_scene(
            scene_id,
            item.get("scene"),
            task_scene=task_scene,
            inherit_task_scene=inherit_raw,
        )
        _reject_unexecutable_scene(
            task, scene_id, parsed_scene, model_structure=model_structure
        )
        _reject_relative_home_change(
            task, scene_id, parsed_scene, model_structure=model_structure
        )
        entry: dict[str, Any] = {"scene_id": scene_id, "scene": parsed_scene}
        if inherit_raw:
            entry["inherit_task_scene"] = True
        scenes.append(entry)

    num_episodes = _as_int(payload.get("num_episodes"), field="num_episodes")
    if num_episodes < 1 or num_episodes > 16:
        raise EvaluationConfigError("num_episodes must be in 1..16")
    max_steps = _as_int(payload.get("max_steps"), field="max_steps")
    if max_steps < 1 or max_steps > 10_000:
        raise EvaluationConfigError("max_steps must be in 1..10000")

    metrics_raw = payload.get("metrics")
    if not isinstance(metrics_raw, list) or not metrics_raw:
        raise EvaluationConfigError("metrics must not be empty")
    metrics: list[dict[str, Any]] = []
    seen_metric_ids: set[str] = set()
    groups: set[str] = set()
    declared_rewards = {item.name for item in task.rewards}
    for item in metrics_raw:
        try:
            metric = EvaluationProtocolMetric.model_validate(item)
        except ValidationError as exc:
            raise EvaluationConfigError(f"metric is invalid: {exc}") from exc
        if metric.metric_id in seen_metric_ids:
            raise EvaluationConfigError(f"duplicate metric_id: {metric.metric_id}")
        seen_metric_ids.add(metric.metric_id)
        groups.add(metric.group)
        if metric.kind not in METRIC_KINDS:
            raise EvaluationConfigError(f"unsupported metric kind: {metric.kind}")
        if metric.reward_term and metric.reward_term not in declared_rewards:
            raise EvaluationConfigError(
                f"reward_term {metric.reward_term!r} is not declared on the task revision"
            )
        if metric.kind == "field_threshold_rate":
            if not metric.observation_contract_id or not metric.field_name:
                raise EvaluationConfigError(
                    "field_threshold_rate requires observation_contract_id and field_name"
                )
            if metric.threshold is None or metric.comparison is None:
                raise EvaluationConfigError(
                    "field_threshold_rate requires threshold and comparison"
                )
            names = _contract_field_names(task, metric.observation_contract_id)
            if metric.field_name not in names:
                raise EvaluationConfigError(
                    f"field_name {metric.field_name!r} is not in observation contract "
                    f"{metric.observation_contract_id!r} fields[].name"
                )
        metrics.append(metric.model_dump(mode="json"))
    if "locomotion" not in groups or "recovery" not in groups:
        raise EvaluationConfigError(
            "metrics must include at least one locomotion metric and one recovery metric"
        )

    thresholds_raw = payload.get("regression_thresholds")
    if not isinstance(thresholds_raw, dict) or not thresholds_raw:
        raise EvaluationConfigError("regression_thresholds must cover every metric_id")
    thresholds: dict[str, float] = {}
    for metric_id in seen_metric_ids:
        if metric_id not in thresholds_raw:
            raise EvaluationConfigError(
                f"regression_thresholds missing metric_id {metric_id}"
            )
        try:
            thresholds[metric_id] = float(thresholds_raw[metric_id])
        except (TypeError, ValueError) as exc:
            raise EvaluationConfigError(
                f"regression_thresholds[{metric_id}] must be a number"
            ) from exc
    extra = sorted(set(thresholds_raw) - seen_metric_ids)
    if extra:
        raise EvaluationConfigError(
            "regression_thresholds contains unknown metric_id: " + ", ".join(extra)
        )

    pass_criteria = None
    raw_pass = payload.get("pass_criteria")
    if raw_pass is not None:
        if not isinstance(raw_pass, list):
            raise EvaluationConfigError("pass_criteria must be a list")
        pass_criteria = []
        for item in raw_pass:
            try:
                criterion = EvaluationProtocolPassCriterion.model_validate(item)
            except ValidationError as exc:
                raise EvaluationConfigError(f"pass_criteria is invalid: {exc}") from exc
            if criterion.metric_id not in seen_metric_ids:
                raise EvaluationConfigError(
                    f"pass_criteria metric_id {criterion.metric_id!r} is not declared"
                )
            pass_criteria.append(criterion.model_dump(mode="json"))

    try:
        twist_override = validate_twist_override(payload.get("twist_override"), task=task)
    except ValueError as exc:
        raise EvaluationConfigError(str(exc)) from exc

    body = {
        "name": name,
        "model_revision_id": model_revision_id,
        "task_revision_id": task_revision_id,
        "seeds": seeds,
        "scenes": scenes,
        "num_episodes": num_episodes,
        "max_steps": max_steps,
        "metrics": metrics,
        "regression_thresholds": thresholds,
        "pass_criteria": pass_criteria,
    }
    if twist_override is not None:
        body["twist_override"] = twist_override
    body["content_sha256"] = protocol_content_sha256(body)
    return body


def overlay_scene(task_revision: dict[str, Any], scene: dict[str, Any]) -> dict[str, Any]:
    """Return an evaluation-only task snapshot with the protocol scene applied."""
    copied = json.loads(json.dumps(task_revision))
    copied["scene"] = scene_to_hash_dict(TaskScene.model_validate(scene))
    return copied


def aggregate_cells(cells: list[dict[str, Any]], metric_ids: list[str]) -> dict[str, float]:
    aggregates: dict[str, float] = {}
    if not cells:
        return {metric_id: 0.0 for metric_id in metric_ids}
    for metric_id in metric_ids:
        values = [float(cell["metrics"][metric_id]) for cell in cells]
        aggregates[metric_id] = sum(values) / len(values)
    return aggregates


def evaluate_pass_criteria(
    aggregates: dict[str, float],
    pass_criteria: list[dict[str, Any]] | None,
) -> dict[str, bool] | None:
    if not pass_criteria:
        return None
    result: dict[str, bool] = {}
    for item in pass_criteria:
        metric_id = str(item["metric_id"])
        value = float(aggregates[metric_id])
        threshold = float(item["threshold"])
        if item["op"] == "gte":
            result[metric_id] = value >= threshold
        else:
            result[metric_id] = value <= threshold
    return result


def compare_protocol_results(
    *,
    protocol: EvaluationProtocol,
    left: Any,
    right: Any,
) -> dict[str, Any]:
    payload = {
        "protocol_id": protocol.id,
        "left_evaluation_id": left.id,
        "right_evaluation_id": right.id,
        "comparable": True,
        "reason": None,
        "items": [],
    }
    if left.protocol_id != protocol.id or right.protocol_id != protocol.id:
        payload["comparable"] = False
        payload["reason"] = "evaluations must share the same protocol_id"
        return payload
    if left.status != "completed" or right.status != "completed":
        payload["comparable"] = False
        payload["reason"] = "both evaluations must be completed"
        return payload
    left_result = left.protocol_result or {}
    right_result = right.protocol_result or {}
    left_aggs = left_result.get("aggregates")
    right_aggs = right_result.get("aggregates")
    if not isinstance(left_aggs, dict) or not isinstance(right_aggs, dict):
        payload["comparable"] = False
        payload["reason"] = "both evaluations must include protocol aggregates"
        return payload
    items = []
    for metric in protocol.metrics:
        metric_id = metric.metric_id
        if metric_id not in left_aggs or metric_id not in right_aggs:
            payload["comparable"] = False
            payload["reason"] = f"missing aggregate for metric_id {metric_id}"
            payload["items"] = []
            return payload
        left_value = float(left_aggs[metric_id])
        right_value = float(right_aggs[metric_id])
        delta = right_value - left_value
        threshold = float(protocol.regression_thresholds[metric_id])
        items.append(
            {
                "metric_id": metric_id,
                "left": left_value,
                "right": right_value,
                "delta": delta,
                "threshold": threshold,
                "exceeded": abs(delta) > threshold,
            }
        )
    payload["items"] = items
    return payload


def protocol_scenes(protocol: EvaluationProtocol) -> list[EvaluationProtocolScene]:
    return list(protocol.scenes)
