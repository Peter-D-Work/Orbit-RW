"""Rule-based Expert Selection and Expert Mask configuration validation.

CPU-only control plane. Rules read ObservationContract.fields[].name, never
concatenated vector indices. Thresholds live in configuration, not robot code.
"""

from __future__ import annotations

import math
from typing import Any

from orbit_backend.domain import TaskRevision
from orbit_backend.tasks.observations import observation_contract_field_index, resolve_observation_contracts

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


def _padded_id_item(value: Any, *, target: str) -> Any | None:
    """Expert ids are compared verbatim at run time, so surrounding whitespace is an error."""
    if isinstance(value, str) and value != value.strip():
        return _item(
            "EXPERT_RULE_INVALID_CONFIG",
            f"expert id {value!r} must not have leading or trailing whitespace",
            target,
        )
    return None


def _item(code: str, message: str, target: str) -> Any:
    from orbit_backend.tasks.validate import ValidationItem

    return ValidationItem(level="ERROR", code=code, message=message, target=target)


def validate_expert_rules(
    config: dict[str, Any] | None,
    task: TaskRevision,
) -> list[Any]:
    """Validate a rule config against the task's observation contract field names."""
    diagnostics: list[Any] = []
    if not isinstance(config, dict):
        diagnostics.append(
            _item(
                "EXPERT_RULE_INVALID_CONFIG",
                "expert rule config must be an object",
                "expert_rules",
            )
        )
        return diagnostics

    field_index = observation_contract_field_index(task)
    _validate_no_match_policy(config.get("no_match_policy"), diagnostics=diagnostics)

    experts = config.get("experts")
    if not isinstance(experts, list) or not experts:
        diagnostics.append(
            _item(
                "EXPERT_RULE_INVALID_CONFIG",
                "experts must be a non-empty list",
                "expert_rules.experts",
            )
        )
        return diagnostics

    seen_ids: set[str] = set()
    expert_contracts: dict[str, str] = {}
    for index, expert in enumerate(experts):
        target = f"expert_rules.experts[{index}]"
        if not isinstance(expert, dict):
            diagnostics.append(
                _item("EXPERT_RULE_INVALID_CONFIG", "expert entry must be an object", target)
            )
            continue
        padded = _padded_id_item(expert.get("expert_id"), target=f"{target}.expert_id")
        if padded is not None:
            diagnostics.append(padded)
        expert_id = str(expert.get("expert_id") or "").strip()
        if not expert_id:
            diagnostics.append(
                _item("EXPERT_RULE_INVALID_CONFIG", "expert_id is required", f"{target}.expert_id")
            )
        elif expert_id in seen_ids:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    f"duplicate expert_id {expert_id!r}",
                    f"{target}.expert_id",
                )
            )
        else:
            seen_ids.add(expert_id)
            expert_contracts[expert_id] = str(expert.get("observation_contract_id") or "").strip()

        priority = expert.get("priority")
        if isinstance(priority, bool) or not isinstance(priority, int):
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "priority must be an integer; higher values win",
                    f"{target}.priority",
                )
            )
        elif not PRIORITY_MIN <= priority <= PRIORITY_MAX:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "priority must fit in a signed 64-bit integer",
                    f"{target}.priority",
                )
            )

        contract_id = str(expert.get("observation_contract_id") or "").strip()
        if not contract_id:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_MISSING_CONTRACT",
                    "observation_contract_id is required so the rule names a contract",
                    f"{target}.observation_contract_id",
                )
            )
        elif contract_id not in field_index:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_UNKNOWN_CONTRACT",
                    f"observation contract {contract_id!r} is not declared",
                    f"{target}.observation_contract_id",
                )
            )

        if "selection" not in expert:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "selection condition is required",
                    f"{target}.selection",
                )
            )
        else:
            _validate_condition(
                expert.get("selection"),
                default_contract_id=contract_id,
                field_index=field_index,
                target=f"{target}.selection",
                diagnostics=diagnostics,
            )
        if "mask" in expert:
            _validate_condition(
                expert.get("mask"),
                default_contract_id=contract_id,
                field_index=field_index,
                target=f"{target}.mask",
                diagnostics=diagnostics,
            )

    policy = config.get("no_match_policy")
    if isinstance(policy, dict) and str(policy.get("strategy") or "") == "fallback":
        padded = _padded_id_item(
            policy.get("fallback_expert_id"),
            target="expert_rules.no_match_policy.fallback_expert_id",
        )
        if padded is not None:
            diagnostics.append(padded)
        fallback_id = str(policy.get("fallback_expert_id") or "").strip()
        if fallback_id and fallback_id not in seen_ids:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    f"fallback expert {fallback_id!r} is not declared",
                    "expert_rules.no_match_policy.fallback_expert_id",
                )
            )
    if TEACHER_INPUT_TRANSFORMS_KEY in config:
        _validate_teacher_input_transforms(
            config[TEACHER_INPUT_TRANSFORMS_KEY],
            expert_contracts=expert_contracts,
            task=task,
            field_index=field_index,
            diagnostics=diagnostics,
        )
    return diagnostics


def _validate_teacher_input_transforms(
    transforms: Any,
    *,
    expert_contracts: dict[str, str],
    task: TaskRevision,
    field_index: dict[str, frozenset[str]],
    diagnostics: list[Any],
) -> None:
    """Reject unknown experts/fields, illegal op/stage, and bad ``when`` conditions."""
    target = f"expert_rules.{TEACHER_INPUT_TRANSFORMS_KEY}"
    if not isinstance(transforms, list):
        diagnostics.append(
            _item("EXPERT_RULE_INVALID_CONFIG", "teacher_input_transforms must be a list", target)
        )
        return
    contracts = resolve_observation_contracts(task)
    for index, item in enumerate(transforms):
        item_target = f"{target}[{index}]"
        if not isinstance(item, dict):
            diagnostics.append(
                _item("EXPERT_RULE_INVALID_CONFIG", "transform entry must be an object", item_target)
            )
            continue
        for key in item:
            if key not in _TRANSFORM_KEYS:
                diagnostics.append(
                    _item(
                        "EXPERT_RULE_INVALID_CONFIG",
                        f"unknown teacher input transform key {key!r}",
                        f"{item_target}.{key}",
                    )
                )
        padded = _padded_id_item(item.get("expert_id"), target=f"{item_target}.expert_id")
        if padded is not None:
            diagnostics.append(padded)
        expert_id = str(item.get("expert_id") or "").strip()
        if expert_id not in expert_contracts:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    f"transform expert_id {expert_id!r} is not declared in experts",
                    f"{item_target}.expert_id",
                )
            )
            teacher_contract = None
        else:
            teacher_contract = next(
                (
                    contract
                    for contract in contracts
                    if contract.role == "teacher" and contract.policy_id == expert_id
                ),
                None,
            )
            if teacher_contract is None:
                diagnostics.append(
                    _item(
                        "EXPERT_RULE_MISSING_CONTRACT",
                        f"task declares no teacher observation contract for expert {expert_id!r}",
                        f"{item_target}.expert_id",
                    )
                )
        stage = item.get("stage")
        if not isinstance(stage, str) or stage not in TRANSFORM_STAGES:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "transform stage must be explicitly pre_norm or post_norm",
                    f"{item_target}.stage",
                )
            )
        op = item.get("op")
        if not isinstance(op, str) or op not in TRANSFORM_OPS:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "transform op must be zero or constant",
                    f"{item_target}.op",
                )
            )
        elif op == "constant":
            _require_finite_number(
                item.get("value"), target=f"{item_target}.value", diagnostics=diagnostics
            )
        elif "value" in item:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "zero transform does not accept value",
                    f"{item_target}.value",
                )
            )
        fields = item.get("fields")
        if (
            not isinstance(fields, list)
            or not fields
            or len({str(name) for name in fields}) != len(fields)
        ):
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "transform fields must be a non-empty list of distinct field names",
                    f"{item_target}.fields",
                )
            )
        elif teacher_contract is not None:
            known = {str(field.name) for field in teacher_contract.fields}
            for position, name in enumerate(fields):
                if not isinstance(name, str) or name not in known:
                    diagnostics.append(
                        _item(
                            "EXPERT_RULE_UNKNOWN_FIELD",
                            (
                                f"observation field {name!r} is not declared on the teacher "
                                f"contract of {expert_id!r}"
                            ),
                            f"{item_target}.fields[{position}]",
                        )
                    )
        if "when" in item and expert_id in expert_contracts:
            _validate_condition(
                item["when"],
                default_contract_id=expert_contracts[expert_id],
                field_index=field_index,
                target=f"{item_target}.when",
                diagnostics=diagnostics,
            )


def _validate_no_match_policy(policy: Any, *, diagnostics: list[Any]) -> None:
    target = "expert_rules.no_match_policy"
    if policy is None:
        diagnostics.append(
            _item(
                "EXPERT_RULE_MISSING_NO_MATCH_POLICY",
                "no_match_policy is required; missing policy refuses startup",
                target,
            )
        )
        return
    if not isinstance(policy, dict):
        diagnostics.append(
            _item(
                "EXPERT_RULE_INVALID_CONFIG",
                "no_match_policy must be an object with a strategy",
                target,
            )
        )
        return
    strategy = str(policy.get("strategy") or "").strip()
    if strategy not in NO_MATCH_STRATEGIES:
        diagnostics.append(
            _item(
                "EXPERT_RULE_MISSING_NO_MATCH_POLICY"
                if not strategy
                else "EXPERT_RULE_INVALID_CONFIG",
                "no_match_policy.strategy must be none, reject, or fallback",
                f"{target}.strategy",
            )
        )
        return
    if strategy == "fallback" and not str(policy.get("fallback_expert_id") or "").strip():
        diagnostics.append(
            _item(
                "EXPERT_RULE_INVALID_CONFIG",
                "fallback strategy requires fallback_expert_id",
                f"{target}.fallback_expert_id",
            )
        )


def _validate_condition(
    condition: Any,
    *,
    default_contract_id: str,
    field_index: dict[str, frozenset[str]],
    target: str,
    diagnostics: list[Any],
) -> None:
    if not isinstance(condition, dict):
        diagnostics.append(
            _item("EXPERT_RULE_INVALID_CONFIG", "condition must be an object", target)
        )
        return
    for key in FORBIDDEN_INDEX_KEYS:
        if key in condition:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_VECTOR_INDEX",
                    "rules must reference ObservationContract.fields[].name, not a vector index",
                    f"{target}.{key}",
                )
            )
    condition_type = str(condition.get("type") or "").strip()
    if condition_type not in CONDITION_TYPES:
        diagnostics.append(
            _item(
                "EXPERT_RULE_INVALID_CONFIG",
                "condition type must be threshold, range, boolean, and, or",
                f"{target}.type",
            )
        )
        return
    if condition_type in {"and", "or"}:
        if "reduce" in condition:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    f"{condition_type} condition does not accept reduce",
                    f"{target}.reduce",
                )
            )
        nested = condition.get("conditions")
        if not isinstance(nested, list) or not nested:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    f"{condition_type} requires a non-empty conditions list",
                    f"{target}.conditions",
                )
            )
            return
        for index, child in enumerate(nested):
            _validate_condition(
                child,
                default_contract_id=default_contract_id,
                field_index=field_index,
                target=f"{target}.conditions[{index}]",
                diagnostics=diagnostics,
            )
        return

    contract_id = str(condition.get("observation_contract_id") or default_contract_id).strip()
    if not contract_id:
        diagnostics.append(
            _item(
                "EXPERT_RULE_MISSING_CONTRACT",
                "condition must name the observation contract it reads",
                f"{target}.observation_contract_id",
            )
        )
        return
    if contract_id not in field_index:
        diagnostics.append(
            _item(
                "EXPERT_RULE_UNKNOWN_CONTRACT",
                f"observation contract {contract_id!r} is not declared",
                f"{target}.observation_contract_id",
            )
        )
        return

    field_name = str(condition.get("field") or "").strip()
    if not field_name:
        diagnostics.append(
            _item(
                "EXPERT_RULE_INVALID_CONFIG",
                "condition field must be an ObservationContract.fields[].name",
                f"{target}.field",
            )
        )
        return
    if field_name not in field_index[contract_id]:
        diagnostics.append(
            _item(
                "EXPERT_RULE_UNKNOWN_FIELD",
                (
                    f"observation field {field_name!r} is not declared on contract "
                    f"{contract_id!r}"
                ),
                f"{target}.field",
            )
        )

    if condition_type == "threshold":
        if "reduce" in condition:
            _validate_reduce(
                condition.get("reduce"),
                target=f"{target}.reduce",
                diagnostics=diagnostics,
            )
        op = str(condition.get("op") or "").strip()
        if op not in THRESHOLD_OPS:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "threshold op must be gt, gte, lt, lte, or eq",
                    f"{target}.op",
                )
            )
        _require_finite_number(condition.get("value"), target=f"{target}.value", diagnostics=diagnostics)
    elif condition_type == "range":
        if "reduce" in condition:
            _validate_reduce(
                condition.get("reduce"),
                target=f"{target}.reduce",
                diagnostics=diagnostics,
            )
        _require_finite_number(condition.get("min"), target=f"{target}.min", diagnostics=diagnostics)
        _require_finite_number(condition.get("max"), target=f"{target}.max", diagnostics=diagnostics)
        minimum = condition.get("min")
        maximum = condition.get("max")
        if (
            isinstance(minimum, (int, float))
            and not isinstance(minimum, bool)
            and isinstance(maximum, (int, float))
            and not isinstance(maximum, bool)
            and float(minimum) > float(maximum)
        ):
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "range min must be less than or equal to max",
                    target,
                )
            )
    elif condition_type == "boolean":
        if "reduce" in condition:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "boolean condition does not accept reduce",
                    f"{target}.reduce",
                )
            )
        if "equals" in condition and not isinstance(condition.get("equals"), bool):
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "boolean equals must be true or false",
                    f"{target}.equals",
                )
            )


def _validate_reduce(reduction: Any, *, target: str, diagnostics: list[Any]) -> None:
    if not isinstance(reduction, str) or reduction not in VECTOR_REDUCTIONS:
        allowed = ", ".join(sorted(VECTOR_REDUCTIONS))
        diagnostics.append(
            _item(
                "EXPERT_RULE_INVALID_CONFIG",
                f"reduce must be one of: {allowed}",
                target,
            )
        )


def _require_finite_number(value: Any, *, target: str, diagnostics: list[Any]) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        diagnostics.append(
            _item(
                "EXPERT_RULE_INVALID_CONFIG",
                "numeric rule parameters must be finite numbers from configuration",
                target,
            )
        )
