"""CPU-safe Expert Selection and Expert Mask execution.

Must never import torch, mjlab, or warp. Rules read observation field names
from Observation Contracts. This module does not train a student, and it does
not implement a learnable Gating Network or Action Mask.
"""

from __future__ import annotations

import math
from typing import Any

from orbit_engine_mjlab.observation_contracts import (
    contract_field_names,
    observation_contract_field_index,
    resolve_observation_contracts,
)
from orbit_engine_mjlab.smoke_spec import SpecRejected

THRESHOLD_OPS = frozenset({"gt", "gte", "lt", "lte", "eq"})
CONDITION_TYPES = frozenset({"threshold", "range", "boolean", "and", "or"})
NO_MATCH_STRATEGIES = frozenset({"none", "reject", "fallback"})
FORBIDDEN_INDEX_KEYS = frozenset({"index", "vector_index", "obs_index", "slice"})
VECTOR_REDUCTIONS = frozenset({"x", "y", "z", "norm", "l2_xy", "mean", "min", "max"})
TEACHER_INPUT_TRANSFORMS_KEY = "teacher_input_transforms"
TRANSFORM_OPS = frozenset({"zero", "constant"})
TRANSFORM_STAGES = frozenset({"pre_norm", "post_norm"})
_TRANSFORM_KEYS = frozenset({"expert_id", "when", "fields", "op", "value", "stage"})
PRIORITY_MIN = -(2**63)
PRIORITY_MAX = 2**63 - 1


def _reject_padded_id(value: Any, *, target: str) -> None:
    """Expert ids are compared verbatim at run time, so surrounding whitespace is an error."""
    if isinstance(value, str) and value != value.strip():
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            f"expert id {value!r} must not have leading or trailing whitespace",
            target,
        )
_REDUCTION_MIN_LENGTH: dict[str, int] = {
    "x": 1,
    "y": 2,
    "z": 3,
    "norm": 1,
    "l2_xy": 2,
    "mean": 1,
    "min": 1,
    "max": 1,
}


def validate_expert_rule_config(
    config: dict[str, Any] | None,
    task_revision: dict[str, Any],
) -> dict[str, Any]:
    """Refuse startup when the rule config is missing, incomplete, or names unknown fields."""
    if not isinstance(config, dict):
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            "expert rule config must be an object",
            "expert_rules",
        )
    field_index = observation_contract_field_index(task_revision)
    _validate_no_match_policy(config.get("no_match_policy"))
    experts = config.get("experts")
    if not isinstance(experts, list) or not experts:
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            "experts must be a non-empty list",
            "expert_rules.experts",
        )
    seen_ids: set[str] = set()
    expert_contracts: dict[str, str] = {}
    for index, expert in enumerate(experts):
        target = f"expert_rules.experts[{index}]"
        if not isinstance(expert, dict):
            raise SpecRejected("EXPERT_RULE_INVALID_CONFIG", "expert entry must be an object", target)
        _reject_padded_id(expert.get("expert_id"), target=f"{target}.expert_id")
        expert_id = str(expert.get("expert_id") or "").strip()
        if not expert_id:
            raise SpecRejected("EXPERT_RULE_INVALID_CONFIG", "expert_id is required", f"{target}.expert_id")
        if expert_id in seen_ids:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                f"duplicate expert_id {expert_id!r}",
                f"{target}.expert_id",
            )
        seen_ids.add(expert_id)
        expert_contracts[expert_id] = str(expert.get("observation_contract_id") or "").strip()
        priority = expert.get("priority")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "priority must be an integer; higher values win",
                f"{target}.priority",
            )
        if not PRIORITY_MIN <= priority <= PRIORITY_MAX:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "priority must fit in a signed 64-bit integer",
                f"{target}.priority",
            )
        contract_id = str(expert.get("observation_contract_id") or "").strip()
        if not contract_id:
            raise SpecRejected(
                "EXPERT_RULE_MISSING_CONTRACT",
                "observation_contract_id is required so the rule names a contract",
                f"{target}.observation_contract_id",
            )
        if contract_id not in field_index:
            raise SpecRejected(
                "EXPERT_RULE_UNKNOWN_CONTRACT",
                f"observation contract {contract_id!r} is not declared",
                f"{target}.observation_contract_id",
            )
        if "selection" not in expert:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "selection condition is required",
                f"{target}.selection",
            )
        _validate_condition(
            expert.get("selection"),
            default_contract_id=contract_id,
            field_index=field_index,
            target=f"{target}.selection",
        )
        if "mask" in expert:
            _validate_condition(
                expert.get("mask"),
                default_contract_id=contract_id,
                field_index=field_index,
                target=f"{target}.mask",
            )
    policy = config.get("no_match_policy")
    if isinstance(policy, dict) and str(policy.get("strategy") or "") == "fallback":
        fallback_id = str(policy.get("fallback_expert_id") or "").strip()
        if fallback_id not in seen_ids:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                f"fallback expert {fallback_id!r} is not declared",
                "expert_rules.no_match_policy.fallback_expert_id",
            )
    if TEACHER_INPUT_TRANSFORMS_KEY in config:
        _validate_teacher_input_transforms(
            config[TEACHER_INPUT_TRANSFORMS_KEY],
            expert_contracts=expert_contracts,
            task_revision=task_revision,
            field_index=field_index,
        )
    return dict(config)


def reject_post_norm_for_internal_normalization(
    config: dict[str, Any],
    internal_normalization: dict[str, bool],
) -> None:
    """Refuse ``post_norm`` transforms for teachers that normalize inside their model.

    A teacher whose artifact normalization is ``none`` but whose checkpoint carries
    ``obs_normalizer.*`` state normalizes in ``forward``, after both transform
    stages. ``post_norm`` would then act on physical values, exactly like
    ``pre_norm``, which contradicts its meaning. ``pre_norm`` stays allowed.
    """
    for index, item in enumerate(config.get(TEACHER_INPUT_TRANSFORMS_KEY) or []):
        if not isinstance(item, dict) or item.get("stage") != "post_norm":
            continue
        expert_id = str(item.get("expert_id") or "")
        if internal_normalization.get(expert_id):
            raise SpecRejected(
                "EXPERT_RULE_POST_NORM_INTERNAL_NORMALIZATION",
                (
                    f"teacher {expert_id!r} normalizes observations inside the model, "
                    "so stage post_norm cannot be honored; use pre_norm"
                ),
                f"expert_rules.{TEACHER_INPUT_TRANSFORMS_KEY}[{index}].stage",
            )


def find_teacher_contract(contracts: list[dict[str, Any]], expert_id: str) -> dict[str, Any] | None:
    """Return the teacher observation contract whose policy_id is ``expert_id``."""
    for contract in contracts:
        if str(contract.get("role") or "") == "teacher" and str(contract.get("policy_id") or "") == expert_id:
            return contract
    return None


def _validate_teacher_input_transforms(
    transforms: Any,
    *,
    expert_contracts: dict[str, str],
    task_revision: dict[str, Any],
    field_index: dict[str, frozenset[str]],
) -> None:
    """Refuse startup for unknown experts/fields, illegal op/stage, or bad conditions."""
    target = f"expert_rules.{TEACHER_INPUT_TRANSFORMS_KEY}"
    if not isinstance(transforms, list):
        raise SpecRejected("EXPERT_RULE_INVALID_CONFIG", "teacher_input_transforms must be a list", target)
    contracts = resolve_observation_contracts(task_revision)
    for index, item in enumerate(transforms):
        item_target = f"{target}[{index}]"
        if not isinstance(item, dict):
            raise SpecRejected("EXPERT_RULE_INVALID_CONFIG", "transform entry must be an object", item_target)
        for key in item:
            if key not in _TRANSFORM_KEYS:
                raise SpecRejected(
                    "EXPERT_RULE_INVALID_CONFIG",
                    f"unknown teacher input transform key {key!r}",
                    f"{item_target}.{key}",
                )
        _reject_padded_id(item.get("expert_id"), target=f"{item_target}.expert_id")
        expert_id = str(item.get("expert_id") or "").strip()
        if expert_id not in expert_contracts:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                f"transform expert_id {expert_id!r} is not declared in experts",
                f"{item_target}.expert_id",
            )
        teacher_contract = find_teacher_contract(contracts, expert_id)
        if teacher_contract is None:
            raise SpecRejected(
                "EXPERT_RULE_MISSING_CONTRACT",
                f"task declares no teacher observation contract for expert {expert_id!r}",
                f"{item_target}.expert_id",
            )
        stage = item.get("stage")
        if not isinstance(stage, str) or stage not in TRANSFORM_STAGES:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "transform stage must be explicitly pre_norm or post_norm",
                f"{item_target}.stage",
            )
        op = item.get("op")
        if not isinstance(op, str) or op not in TRANSFORM_OPS:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "transform op must be zero or constant",
                f"{item_target}.op",
            )
        if op == "constant":
            _require_finite_number(item.get("value"), target=f"{item_target}.value")
        elif "value" in item:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "zero transform does not accept value",
                f"{item_target}.value",
            )
        fields = item.get("fields")
        if not isinstance(fields, list) or not fields or len(set(map(str, fields))) != len(fields):
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "transform fields must be a non-empty list of distinct field names",
                f"{item_target}.fields",
            )
        known = contract_field_names(teacher_contract)
        for position, name in enumerate(fields):
            if not isinstance(name, str) or name not in known:
                raise SpecRejected(
                    "EXPERT_RULE_UNKNOWN_FIELD",
                    f"observation field {name!r} is not declared on the teacher contract of {expert_id!r}",
                    f"{item_target}.fields[{position}]",
                )
        if "when" in item:
            default_contract = expert_contracts[expert_id]
            _validate_condition(
                item["when"],
                default_contract_id=default_contract,
                field_index=field_index,
                target=f"{item_target}.when",
            )


def execute_expert_rules(
    config: dict[str, Any],
    samples: list[dict[str, Any]],
    task_revision: dict[str, Any],
) -> dict[str, Any]:
    """Select experts, evaluate per-teacher masks, and report Mask Coverage."""
    validated = validate_expert_rule_config(config, task_revision)
    experts = list(validated["experts"])
    policy = dict(validated["no_match_policy"])
    selections: list[str | None] = []
    masks: dict[str, list[bool]] = {str(expert["expert_id"]): [] for expert in experts}

    for sample_index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise SpecRejected(
                "EXPERT_RULE_INVALID_SAMPLE",
                "each sample must be an object keyed by observation contract id",
                f"samples[{sample_index}]",
            )
        matched: list[dict[str, Any]] = []
        for expert in experts:
            expert_id = str(expert["expert_id"])
            default_contract_id = str(expert["observation_contract_id"])
            selected = _evaluate_condition(
                expert["selection"],
                sample=sample,
                default_contract_id=default_contract_id,
                target=f"samples[{sample_index}].{expert_id}.selection",
            )
            mask_condition = expert["mask"] if "mask" in expert else expert["selection"]
            masked = _evaluate_condition(
                mask_condition,
                sample=sample,
                default_contract_id=default_contract_id,
                target=f"samples[{sample_index}].{expert_id}.mask",
            )
            masks[expert_id].append(masked)
            if selected:
                matched.append(expert)
        selections.append(_select_expert(matched, policy=policy, sample_index=sample_index))

    sample_count = len(samples)
    coverage = {
        expert_id: (sum(1 for flag in flags if flag) / sample_count if sample_count else 0.0)
        for expert_id, flags in masks.items()
    }
    return {
        "selections": selections,
        "masks": masks,
        "coverage": coverage,
        "sample_count": sample_count,
    }


def _select_expert(
    matched: list[dict[str, Any]],
    *,
    policy: dict[str, Any],
    sample_index: int,
) -> str | None:
    if not matched:
        strategy = str(policy.get("strategy") or "")
        if strategy == "none":
            return None
        if strategy == "fallback":
            return str(policy.get("fallback_expert_id"))
        raise SpecRejected(
            "EXPERT_RULE_NO_MATCH_REJECTED",
            "no expert matched and no_match_policy is reject",
            f"samples[{sample_index}]",
        )
    highest = max(int(expert["priority"]) for expert in matched)
    winners = [expert for expert in matched if int(expert["priority"]) == highest]
    if len(winners) > 1:
        names = ", ".join(sorted(str(expert["expert_id"]) for expert in winners))
        raise SpecRejected(
            "EXPERT_RULE_PRIORITY_TIE",
            f"experts tied at priority {highest}: {names}",
            f"samples[{sample_index}]",
        )
    return str(winners[0]["expert_id"])


def _validate_no_match_policy(policy: Any) -> None:
    target = "expert_rules.no_match_policy"
    if policy is None:
        raise SpecRejected(
            "EXPERT_RULE_MISSING_NO_MATCH_POLICY",
            "no_match_policy is required; missing policy refuses startup",
            target,
        )
    if not isinstance(policy, dict):
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            "no_match_policy must be an object with a strategy",
            target,
        )
    strategy = str(policy.get("strategy") or "").strip()
    if not strategy:
        raise SpecRejected(
            "EXPERT_RULE_MISSING_NO_MATCH_POLICY",
            "no_match_policy is required; missing policy refuses startup",
            f"{target}.strategy",
        )
    if strategy not in NO_MATCH_STRATEGIES:
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            "no_match_policy.strategy must be none, reject, or fallback",
            f"{target}.strategy",
        )
    if strategy == "fallback":
        _reject_padded_id(policy.get("fallback_expert_id"), target=f"{target}.fallback_expert_id")
    if strategy == "fallback" and not str(policy.get("fallback_expert_id") or "").strip():
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            "fallback strategy requires fallback_expert_id",
            f"{target}.fallback_expert_id",
        )


def _validate_condition(
    condition: Any,
    *,
    default_contract_id: str,
    field_index: dict[str, frozenset[str]],
    target: str,
) -> None:
    if not isinstance(condition, dict):
        raise SpecRejected("EXPERT_RULE_INVALID_CONFIG", "condition must be an object", target)
    for key in FORBIDDEN_INDEX_KEYS:
        if key in condition:
            raise SpecRejected(
                "EXPERT_RULE_VECTOR_INDEX",
                "rules must reference ObservationContract.fields[].name, not a vector index",
                f"{target}.{key}",
            )
    condition_type = str(condition.get("type") or "").strip()
    if condition_type not in CONDITION_TYPES:
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            "condition type must be threshold, range, boolean, and, or",
            f"{target}.type",
        )
    if condition_type in {"and", "or"}:
        if "reduce" in condition:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                f"{condition_type} condition does not accept reduce",
                f"{target}.reduce",
            )
        nested = condition.get("conditions")
        if not isinstance(nested, list) or not nested:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                f"{condition_type} requires a non-empty conditions list",
                f"{target}.conditions",
            )
        for index, child in enumerate(nested):
            _validate_condition(
                child,
                default_contract_id=default_contract_id,
                field_index=field_index,
                target=f"{target}.conditions[{index}]",
            )
        return

    contract_id = str(condition.get("observation_contract_id") or default_contract_id).strip()
    if not contract_id:
        raise SpecRejected(
            "EXPERT_RULE_MISSING_CONTRACT",
            "condition must name the observation contract it reads",
            f"{target}.observation_contract_id",
        )
    if contract_id not in field_index:
        raise SpecRejected(
            "EXPERT_RULE_UNKNOWN_CONTRACT",
            f"observation contract {contract_id!r} is not declared",
            f"{target}.observation_contract_id",
        )
    field_name = str(condition.get("field") or "").strip()
    if not field_name:
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            "condition field must be an ObservationContract.fields[].name",
            f"{target}.field",
        )
    if field_name not in field_index[contract_id]:
        raise SpecRejected(
            "EXPERT_RULE_UNKNOWN_FIELD",
            f"observation field {field_name!r} is not declared on contract {contract_id!r}",
            f"{target}.field",
        )
    if condition_type == "threshold":
        if "reduce" in condition:
            _validate_reduce(condition.get("reduce"), target=f"{target}.reduce")
        op = str(condition.get("op") or "").strip()
        if op not in THRESHOLD_OPS:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "threshold op must be gt, gte, lt, lte, or eq",
                f"{target}.op",
            )
        _require_finite_number(condition.get("value"), target=f"{target}.value")
    elif condition_type == "range":
        if "reduce" in condition:
            _validate_reduce(condition.get("reduce"), target=f"{target}.reduce")
        minimum = _require_finite_number(condition.get("min"), target=f"{target}.min")
        maximum = _require_finite_number(condition.get("max"), target=f"{target}.max")
        if minimum > maximum:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "range min must be less than or equal to max",
                target,
            )
    elif condition_type == "boolean":
        if "reduce" in condition:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "boolean condition does not accept reduce",
                f"{target}.reduce",
            )
        if "equals" in condition and not isinstance(condition.get("equals"), bool):
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "boolean equals must be true or false",
                f"{target}.equals",
            )


def _validate_reduce(reduction: Any, *, target: str) -> None:
    if not isinstance(reduction, str) or reduction not in VECTOR_REDUCTIONS:
        allowed = ", ".join(sorted(VECTOR_REDUCTIONS))
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            f"reduce must be one of: {allowed}",
            target,
        )


def _require_finite_number(value: Any, *, target: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            "numeric rule parameters must be finite numbers from configuration",
            target,
        )
    return float(value)


def _evaluate_condition(
    condition: dict[str, Any],
    *,
    sample: dict[str, Any],
    default_contract_id: str,
    target: str,
) -> bool:
    condition_type = str(condition.get("type") or "")
    if condition_type == "and":
        return all(
            _evaluate_condition(
                child,
                sample=sample,
                default_contract_id=default_contract_id,
                target=f"{target}.conditions[{index}]",
            )
            for index, child in enumerate(condition.get("conditions") or [])
        )
    if condition_type == "or":
        return any(
            _evaluate_condition(
                child,
                sample=sample,
                default_contract_id=default_contract_id,
                target=f"{target}.conditions[{index}]",
            )
            for index, child in enumerate(condition.get("conditions") or [])
        )
    contract_id = str(condition.get("observation_contract_id") or default_contract_id)
    field_name = str(condition.get("field") or "")
    value = _read_named_field(sample, contract_id=contract_id, field_name=field_name, target=target)
    if condition_type == "boolean":
        expected = condition.get("equals", True)
        return bool(value) is bool(expected)
    if "reduce" in condition:
        number = _reduce_vector(
            value,
            reduction=condition["reduce"],
            target=f"{target}.{field_name}",
        )
    else:
        number = _as_scalar(value, target=f"{target}.{field_name}")
    if condition_type == "range":
        return float(condition["min"]) <= number <= float(condition["max"])
    op = str(condition.get("op") or "")
    threshold = float(condition["value"])
    if op == "gt":
        return number > threshold
    if op == "gte":
        return number >= threshold
    if op == "lt":
        return number < threshold
    if op == "lte":
        return number <= threshold
    return number == threshold


def _read_named_field(
    sample: dict[str, Any],
    *,
    contract_id: str,
    field_name: str,
    target: str,
) -> Any:
    contract_values = sample.get(contract_id)
    if not isinstance(contract_values, dict):
        raise SpecRejected(
            "EXPERT_RULE_MISSING_FIELD",
            f"sample is missing observation contract {contract_id!r}",
            target,
        )
    if field_name not in contract_values:
        raise SpecRejected(
            "EXPERT_RULE_MISSING_FIELD",
            f"sample is missing observation field {field_name!r} on contract {contract_id!r}",
            f"{target}.{field_name}",
        )
    return contract_values[field_name]


def _as_scalar(value: Any, *, target: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecRejected(
            "EXPERT_RULE_NON_SCALAR",
            "threshold and range rules read a named scalar field, not a vector index",
            target,
        )
    number = float(value)
    if not math.isfinite(number):
        raise SpecRejected(
            "EXPERT_RULE_INVALID_VALUE",
            "observation value must be a finite number",
            target,
        )
    return number


def _reduce_vector(value: Any, *, reduction: Any, target: str) -> float:
    if not isinstance(reduction, str) or reduction not in VECTOR_REDUCTIONS:
        allowed = ", ".join(sorted(VECTOR_REDUCTIONS))
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            f"reduce must be one of: {allowed}",
            f"{target}.reduce",
        )
    if not isinstance(value, (list, tuple)):
        raise SpecRejected(
            "EXPERT_RULE_NON_SCALAR",
            f"reduce {reduction!r} requires a named vector observation field",
            target,
        )
    min_length = _REDUCTION_MIN_LENGTH[reduction]
    if len(value) < min_length:
        raise SpecRejected(
            "EXPERT_RULE_NON_SCALAR",
            f"reduce {reduction!r} requires vector length >= {min_length}, got {len(value)}",
            target,
        )
    numbers: list[float] = []
    for element in value:
        if isinstance(element, bool) or not isinstance(element, (int, float)):
            raise SpecRejected(
                "EXPERT_RULE_INVALID_VALUE",
                "vector observation elements must be finite numbers",
                target,
            )
        number = float(element)
        if not math.isfinite(number):
            raise SpecRejected(
                "EXPERT_RULE_INVALID_VALUE",
                "vector observation elements must be finite numbers",
                target,
            )
        numbers.append(number)
    try:
        if reduction == "x":
            result = numbers[0]
        elif reduction == "y":
            result = numbers[1]
        elif reduction == "z":
            result = numbers[2]
        elif reduction == "norm":
            result = math.sqrt(sum(v * v for v in numbers))
        elif reduction == "l2_xy":
            result = math.hypot(numbers[0], numbers[1])
        elif reduction == "mean":
            result = sum(numbers) / len(numbers)
        elif reduction == "min":
            result = min(numbers)
        else:
            result = max(numbers)
    except OverflowError as exc:
        raise SpecRejected(
            "EXPERT_RULE_INVALID_VALUE",
            "vector reduction produced a non-finite number",
            target,
        ) from exc
    if not math.isfinite(result):
        raise SpecRejected(
            "EXPERT_RULE_INVALID_VALUE",
            "vector reduction produced a non-finite number",
            target,
        )
    return result
