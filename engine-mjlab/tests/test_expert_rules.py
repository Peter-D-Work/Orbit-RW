"""CPU tests for rule-based expert selection, masks, and coverage."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from orbit_engine_mjlab.expert_rules import (
    FORBIDDEN_INDEX_KEYS,
    VECTOR_REDUCTIONS,
    execute_expert_rules,
    validate_expert_rule_config,
)
from orbit_engine_mjlab.observation_contracts import observation_contract_field_index
from orbit_engine_mjlab.smoke_spec import SpecRejected

ENGINE_ROOT = Path(__file__).resolve().parents[1]
RULE_MODULE = ENGINE_ROOT / "src" / "orbit_engine_mjlab" / "expert_rules.py"


def _task() -> dict:
    def contract(contract_id: str, role: str, policy_id: str, fields: list[str]) -> dict:
        return {
            "contract_id": contract_id,
            "role": role,
            "policy_id": policy_id,
            "fields": [
                {"name": name, "component_type": "base_ang_vel", "params": {}} for name in fields
            ],
            "source": "robot_state",
            "timestep": "control_step",
            "units": {name: "1" for name in fields},
            "frames": {name: "body" for name in fields},
            "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
        }

    student_fields = ["joint_pos"]
    return {
        "observations": [
            {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}
        ],
        "observation_contracts": [
            contract("student", "student", "student", student_fields),
            contract("critic", "critic", "critic", student_fields),
            contract("walk_teacher", "teacher", "walk_teacher", ["metric_alpha", "flag_ready"]),
            contract(
                "recovery_teacher",
                "teacher",
                "recovery_teacher",
                ["metric_alpha", "metric_beta", "flag_ready"],
            ),
        ],
    }


def _config(*, alpha_threshold: float = 0.4) -> dict:
    return {
        "experts": [
            {
                "expert_id": "expert_a",
                "priority": 20,
                "observation_contract_id": "walk_teacher",
                "selection": {
                    "type": "and",
                    "conditions": [
                        {
                            "type": "threshold",
                            "field": "metric_alpha",
                            "op": "lt",
                            "value": alpha_threshold,
                        },
                        {"type": "boolean", "field": "flag_ready", "equals": True},
                    ],
                },
                "mask": {"type": "range", "field": "metric_alpha", "min": 0.0, "max": 0.5},
            },
            {
                "expert_id": "expert_b",
                "priority": 10,
                "observation_contract_id": "recovery_teacher",
                "selection": {
                    "type": "or",
                    "conditions": [
                        {
                            "type": "threshold",
                            "field": "metric_alpha",
                            "op": "gte",
                            "value": alpha_threshold,
                        },
                        {"type": "boolean", "field": "flag_ready", "equals": False},
                    ],
                },
                "mask": {"type": "threshold", "field": "metric_beta", "op": "gt", "value": 0.2},
            },
        ],
        "no_match_policy": {"strategy": "none"},
    }


def _sample(
    *,
    alpha_walk: float,
    alpha_recovery: float,
    beta: float,
    ready_walk: bool,
    ready_recovery: bool,
) -> dict:
    return {
        "walk_teacher": {"metric_alpha": alpha_walk, "flag_ready": ready_walk},
        "recovery_teacher": {
            "metric_alpha": alpha_recovery,
            "metric_beta": beta,
            "flag_ready": ready_recovery,
        },
    }


def test_rule_module_does_not_import_gpu_stacks() -> None:
    tree = ast.parse(RULE_MODULE.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported.isdisjoint({"torch", "mjlab", "warp"})
    source = RULE_MODULE.read_text(encoding="utf-8")
    assert "gating_network" not in source
    assert "action_mask" not in source


def test_field_index_uses_contract_field_names() -> None:
    index = observation_contract_field_index(_task())
    assert index["walk_teacher"] == frozenset({"metric_alpha", "flag_ready"})
    assert "metric_beta" not in index["walk_teacher"]


def test_two_teachers_can_have_different_mask_ranges_on_the_same_batch() -> None:
    samples = [
        _sample(
            alpha_walk=0.2,
            alpha_recovery=0.2,
            beta=0.1,
            ready_walk=True,
            ready_recovery=True,
        ),
        _sample(
            alpha_walk=0.6,
            alpha_recovery=0.6,
            beta=0.8,
            ready_walk=True,
            ready_recovery=True,
        ),
        _sample(
            alpha_walk=0.3,
            alpha_recovery=0.3,
            beta=0.9,
            ready_walk=False,
            ready_recovery=False,
        ),
    ]
    result = execute_expert_rules(_config(), samples, _task())
    assert result["masks"]["expert_a"] == [True, False, True]
    assert result["masks"]["expert_b"] == [False, True, True]
    assert result["masks"]["expert_a"] != result["masks"]["expert_b"]
    assert result["coverage"]["expert_a"] == pytest.approx(2 / 3)
    assert result["coverage"]["expert_b"] == pytest.approx(2 / 3)


def test_and_or_and_priority_follow_configuration() -> None:
    samples = [
        _sample(
            alpha_walk=0.2,
            alpha_recovery=0.2,
            beta=0.0,
            ready_walk=True,
            ready_recovery=True,
        ),
        _sample(
            alpha_walk=0.7,
            alpha_recovery=0.7,
            beta=0.0,
            ready_walk=True,
            ready_recovery=True,
        ),
        _sample(
            alpha_walk=0.2,
            alpha_recovery=0.8,
            beta=0.0,
            ready_walk=True,
            ready_recovery=True,
        ),
    ]
    result = execute_expert_rules(_config(), samples, _task())
    # AND: low metric_alpha AND ready -> expert_a
    assert result["selections"][0] == "expert_a"
    # OR: high metric_alpha -> expert_b
    assert result["selections"][1] == "expert_b"
    # both match: expert_a priority 20 beats expert_b priority 10
    assert result["selections"][2] == "expert_a"


def test_no_match_uses_configured_strategy_and_missing_policy_refuses() -> None:
    unmatched = [
        _sample(
            alpha_walk=0.9,
            alpha_recovery=0.1,
            beta=0.0,
            ready_walk=False,
            ready_recovery=True,
        )
    ]
    none_result = execute_expert_rules(_config(), unmatched, _task())
    assert none_result["selections"] == [None]

    reject_config = _config()
    reject_config["no_match_policy"] = {"strategy": "reject"}
    with pytest.raises(SpecRejected) as rejected:
        execute_expert_rules(reject_config, unmatched, _task())
    assert rejected.value.code == "EXPERT_RULE_NO_MATCH_REJECTED"

    fallback_config = _config()
    fallback_config["no_match_policy"] = {
        "strategy": "fallback",
        "fallback_expert_id": "expert_a",
    }
    fallback_result = execute_expert_rules(fallback_config, unmatched, _task())
    assert fallback_result["selections"] == ["expert_a"]

    missing = _config()
    del missing["no_match_policy"]
    with pytest.raises(SpecRejected) as missing_policy:
        validate_expert_rule_config(missing, _task())
    assert missing_policy.value.code == "EXPERT_RULE_MISSING_NO_MATCH_POLICY"


def test_unknown_field_fails_and_names_the_field() -> None:
    config = _config()
    config["experts"][0]["selection"]["conditions"][0]["field"] = "missing_metric"
    with pytest.raises(SpecRejected) as excinfo:
        validate_expert_rule_config(config, _task())
    assert excinfo.value.code == "EXPERT_RULE_UNKNOWN_FIELD"
    assert "missing_metric" in excinfo.value.message
    assert "walk_teacher" in excinfo.value.message


def test_changing_threshold_only_changes_configuration() -> None:
    samples = [
        _sample(
            alpha_walk=0.45,
            alpha_recovery=0.45,
            beta=0.0,
            ready_walk=True,
            ready_recovery=True,
        )
    ]
    low = execute_expert_rules(_config(alpha_threshold=0.4), samples, _task())
    high = execute_expert_rules(_config(alpha_threshold=0.5), samples, _task())
    assert low["selections"] == ["expert_b"]
    assert high["selections"] == ["expert_a"]


def _single_expert_config(condition: dict) -> dict:
    return {
        "experts": [
            {
                "expert_id": "expert_a",
                "priority": 10,
                "observation_contract_id": "walk_teacher",
                "selection": condition,
            }
        ],
        "no_match_policy": {"strategy": "none"},
    }


@pytest.mark.parametrize("reduction", sorted(VECTOR_REDUCTIONS))
def test_valid_reduce_passes_validation_on_threshold_and_range(reduction: str) -> None:
    for condition in (
        {"type": "threshold", "field": "metric_alpha", "reduce": reduction, "op": "lt", "value": 1.0},
        {"type": "range", "field": "metric_alpha", "reduce": reduction, "min": -1.0, "max": 1.0},
    ):
        validated = validate_expert_rule_config(_single_expert_config(condition), _task())
        assert validated["experts"][0]["selection"]["reduce"] == reduction


@pytest.mark.parametrize("bad_reduce", ["unknown", "", None, 0, True, " x "])
def test_invalid_reduce_fails_validation(bad_reduce: object) -> None:
    for condition in (
        {"type": "threshold", "field": "metric_alpha", "reduce": bad_reduce, "op": "lt", "value": 1.0},
        {"type": "range", "field": "metric_alpha", "reduce": bad_reduce, "min": -1.0, "max": 1.0},
    ):
        with pytest.raises(SpecRejected) as excinfo:
            validate_expert_rule_config(_single_expert_config(condition), _task())
        assert excinfo.value.code == "EXPERT_RULE_INVALID_CONFIG"
        assert excinfo.value.target.endswith(".reduce")


@pytest.mark.parametrize(
    "condition",
    [
        {"type": "boolean", "field": "flag_ready", "equals": True, "reduce": "x"},
        {
            "type": "and",
            "reduce": "norm",
            "conditions": [{"type": "boolean", "field": "flag_ready", "equals": True}],
        },
        {
            "type": "or",
            "reduce": "max",
            "conditions": [{"type": "boolean", "field": "flag_ready", "equals": False}],
        },
    ],
)
def test_reduce_on_boolean_and_or_fails_validation(condition: dict) -> None:
    with pytest.raises(SpecRejected) as excinfo:
        validate_expert_rule_config(_single_expert_config(condition), _task())
    assert excinfo.value.code == "EXPERT_RULE_INVALID_CONFIG"
    assert excinfo.value.target.endswith(".reduce")


@pytest.mark.parametrize("forbidden_key", sorted(FORBIDDEN_INDEX_KEYS))
def test_forbidden_index_keys_still_rejected_with_reduce(forbidden_key: str) -> None:
    condition = {
        "type": "threshold",
        "field": "metric_alpha",
        "reduce": "z",
        "op": "lt",
        "value": -0.5,
        forbidden_key: 2,
    }
    with pytest.raises(SpecRejected) as excinfo:
        validate_expert_rule_config(_single_expert_config(condition), _task())
    assert excinfo.value.code == "EXPERT_RULE_VECTOR_INDEX"


@pytest.mark.parametrize(
    ("reduction", "vector", "expected"),
    [
        ("x", [3.0, -4.0, 12.0], 3.0),
        ("y", [3.0, -4.0, 12.0], -4.0),
        ("z", [3.0, -4.0, 12.0], 12.0),
        ("norm", [3.0, -4.0, 12.0], 13.0),
        ("l2_xy", [3.0, -4.0, 12.0], 5.0),
        ("mean", [3.0, -4.0, 13.0], 4.0),
        ("min", [3.0, -4.0, 12.0], -4.0),
        ("max", [3.0, -4.0, 12.0], 12.0),
    ],
)
def test_vector_reductions_compute_deterministic_scalars(
    reduction: str,
    vector: list[float],
    expected: float,
) -> None:
    sample = [{"walk_teacher": {"metric_alpha": vector, "flag_ready": True}}]
    exact = execute_expert_rules(
        _single_expert_config(
            {"type": "threshold", "field": "metric_alpha", "reduce": reduction, "op": "eq", "value": expected}
        ),
        sample,
        _task(),
    )
    assert exact["selections"] == ["expert_a"]
    assert exact["masks"]["expert_a"] == [True]

    above = execute_expert_rules(
        _single_expert_config(
            {
                "type": "threshold",
                "field": "metric_alpha",
                "reduce": reduction,
                "op": "gt",
                "value": expected + 0.001,
            }
        ),
        sample,
        _task(),
    )
    assert above["selections"] == [None]

    in_range = execute_expert_rules(
        _single_expert_config(
            {
                "type": "range",
                "field": "metric_alpha",
                "reduce": reduction,
                "min": expected - 0.001,
                "max": expected + 0.001,
            }
        ),
        sample,
        _task(),
    )
    assert in_range["selections"] == ["expert_a"]


def test_vector_reduction_gates_two_teachers_on_3d_field() -> None:
    config = {
        "experts": [
            {
                "expert_id": "expert_a",
                "priority": 20,
                "observation_contract_id": "walk_teacher",
                "selection": {
                    "type": "threshold",
                    "field": "metric_alpha",
                    "reduce": "z",
                    "op": "lt",
                    "value": -0.5,
                },
            },
            {
                "expert_id": "expert_b",
                "priority": 10,
                "observation_contract_id": "recovery_teacher",
                "selection": {
                    "type": "range",
                    "field": "metric_alpha",
                    "reduce": "z",
                    "min": -0.5,
                    "max": 1.0,
                },
            },
        ],
        "no_match_policy": {"strategy": "none"},
    }
    samples = [
        {
            "walk_teacher": {"metric_alpha": [0.0, 0.0, -1.0], "flag_ready": True},
            "recovery_teacher": {"metric_alpha": [0.0, 0.0, -1.0], "metric_beta": [0.0], "flag_ready": True},
        },
        {
            "walk_teacher": {"metric_alpha": [0.8, 0.6, 0.0], "flag_ready": True},
            "recovery_teacher": {"metric_alpha": [0.8, 0.6, 0.0], "metric_beta": [0.0], "flag_ready": True},
        },
    ]
    result = execute_expert_rules(config, samples, _task())
    assert result["selections"] == ["expert_a", "expert_b"]
    assert result["masks"]["expert_a"] == [True, False]
    assert result["masks"]["expert_b"] == [False, True]
    assert result["coverage"] == {"expert_a": 0.5, "expert_b": 0.5}


def test_omitting_reduce_still_rejects_vector_field_as_non_scalar() -> None:
    sample = [{"walk_teacher": {"metric_alpha": [0.0, 0.0, -1.0], "flag_ready": True}}]
    config = _single_expert_config(
        {"type": "threshold", "field": "metric_alpha", "op": "lt", "value": 0.0}
    )
    with pytest.raises(SpecRejected) as excinfo:
        execute_expert_rules(config, sample, _task())
    assert excinfo.value.code == "EXPERT_RULE_NON_SCALAR"


@pytest.mark.parametrize(
    ("reduction", "value"),
    [
        ("x", 0.5),
        ("z", True),
        ("norm", "not_a_vector"),
        ("x", []),
        ("norm", []),
        ("mean", []),
        ("min", []),
        ("max", []),
        ("y", [1.0]),
        ("l2_xy", [1.0]),
        ("z", [1.0, 2.0]),
    ],
)
def test_reduce_rejects_non_vector_or_insufficient_length(reduction: str, value: object) -> None:
    sample = [{"walk_teacher": {"metric_alpha": value, "flag_ready": True}}]
    config = _single_expert_config(
        {"type": "threshold", "field": "metric_alpha", "reduce": reduction, "op": "lt", "value": 1.0}
    )
    with pytest.raises(SpecRejected) as excinfo:
        execute_expert_rules(config, sample, _task())
    assert excinfo.value.code == "EXPERT_RULE_NON_SCALAR"


@pytest.mark.parametrize(
    ("reduction", "vector"),
    [
        ("x", [1.0, float("nan"), 0.0]),
        ("z", [0.0, 0.0, float("inf")]),
        ("norm", [0.0, float("-inf"), 0.0]),
        ("l2_xy", [1.0, 2.0, "bad"]),
        ("mean", [1.0, True, 3.0]),
        ("norm", [1e308, 1e308]),
    ],
)
def test_reduce_rejects_non_finite_or_non_numeric_elements(reduction: str, vector: list) -> None:
    sample = [{"walk_teacher": {"metric_alpha": vector, "flag_ready": True}}]
    config = _single_expert_config(
        {"type": "threshold", "field": "metric_alpha", "reduce": reduction, "op": "lt", "value": 1.0}
    )
    with pytest.raises(SpecRejected) as excinfo:
        execute_expert_rules(config, sample, _task())
    assert excinfo.value.code == "EXPERT_RULE_INVALID_VALUE"
