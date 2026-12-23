"""Rule-based Expert Selection and Expert Mask configuration validation.

CPU-only control plane. Rules read ObservationContract.fields[].name, never
concatenated vector indices. Thresholds live in configuration, not robot code.
"""

from __future__ import annotations

import math
from typing import Any

from orbit_backend.domain import TaskRevision
from orbit_backend.tasks.observations import observation_contract_field_index

THRESHOLD_OPS = frozenset({"gt", "gte", "lt", "lte", "eq"})
CONDITION_TYPES = frozenset({"threshold", "range", "boolean", "and", "or"})
NO_MATCH_STRATEGIES = frozenset({"none", "reject", "fallback"})
FORBIDDEN_INDEX_KEYS = frozenset({"index", "vector_index", "obs_index", "slice"})
VECTOR_REDUCTIONS = frozenset({"x", "y", "z", "norm", "l2_xy", "mean", "min", "max"})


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
    for index, expert in enumerate(experts):
        target = f"expert_rules.experts[{index}]"
        if not isinstance(expert, dict):
            diagnostics.append(
                _item("EXPERT_RULE_INVALID_CONFIG", "expert entry must be an object", target)
            )
            continue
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

        priority = expert.get("priority")
        if isinstance(priority, bool) or not isinstance(priority, int):
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    "priority must be an integer; higher values win",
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
        fallback_id = str(policy.get("fallback_expert_id") or "").strip()
        if fallback_id and fallback_id not in seen_ids:
            diagnostics.append(
                _item(
                    "EXPERT_RULE_INVALID_CONFIG",
                    f"fallback expert {fallback_id!r} is not declared",
                    "expert_rules.no_match_policy.fallback_expert_id",
                )
            )
    return diagnostics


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
