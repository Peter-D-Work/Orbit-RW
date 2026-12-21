"""CPU tests for rule-based expert selection, masks, and coverage."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from orbit_engine_mjlab.expert_rules import execute_expert_rules, validate_expert_rule_config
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
