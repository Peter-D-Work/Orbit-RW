"""CPU contract validation for teacher_input_transforms (no torch)."""

from __future__ import annotations

from copy import deepcopy

import pytest

from orbit_engine_mjlab.expert_rules import execute_expert_rules, validate_expert_rule_config
from orbit_engine_mjlab.smoke_spec import SpecRejected


def _contract(contract_id: str, role: str, policy_id: str, fields: list[str]) -> dict:
    return {
        "contract_id": contract_id,
        "role": role,
        "policy_id": policy_id,
        "fields": [{"name": n, "component_type": "base_ang_vel", "params": {}} for n in fields],
        "source": "robot_state",
        "timestep": "control_step",
        "units": {n: "1" for n in fields},
        "frames": {n: "body" for n in fields},
        "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
    }


def task() -> dict:
    return {
        "observations": [{"name": "tilt", "component_type": "joint_pos", "params": {}}],
        "observation_contracts": [
            _contract("student", "student", "student", ["tilt"]),
            _contract("critic", "critic", "critic", ["tilt"]),
            _contract("expert_a_obs", "teacher", "expert_a", ["tilt", "slot_cmd", "slot_hist"]),
            _contract("expert_b_obs", "teacher", "expert_b", ["tilt", "slot_cmd"]),
        ],
    }


def rules(transforms: list | None = None) -> dict:
    config = {
        "experts": [
            {
                "expert_id": "expert_a",
                "priority": 2,
                "observation_contract_id": "expert_a_obs",
                "selection": {"type": "threshold", "field": "tilt", "op": "lt", "value": 1.0},
            },
            {
                "expert_id": "expert_b",
                "priority": 1,
                "observation_contract_id": "expert_b_obs",
                "selection": {"type": "threshold", "field": "tilt", "op": "gte", "value": 1.0},
            },
        ],
        "no_match_policy": {"strategy": "none"},
    }
    if transforms is not None:
        config["teacher_input_transforms"] = transforms
    return config


def good() -> dict:
    return {
        "expert_id": "expert_a",
        "when": {"type": "threshold", "field": "tilt", "op": "gt", "value": 1.3},
        "fields": ["slot_cmd", "slot_hist"],
        "op": "zero",
        "stage": "pre_norm",
    }


def test_valid_transforms_accepted_and_scalar_engine_ignores_them() -> None:
    config = rules([good(), {**good(), "op": "constant", "value": 0.5, "stage": "post_norm"}])
    assert validate_expert_rule_config(config, task()) == config
    sample = {"expert_a_obs": {"tilt": 0.5}, "expert_b_obs": {"tilt": 0.5}}
    assert execute_expert_rules(config, [sample], task())["selections"] == ["expert_a"]


def test_transform_without_when_is_valid() -> None:
    item = good()
    del item["when"]
    validate_expert_rule_config(rules([item]), task())


@pytest.mark.parametrize(
    "mutate, code",
    [
        (lambda t: t.update(expert_id="ghost"), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(fields=["nope"]), "EXPERT_RULE_UNKNOWN_FIELD"),
        (lambda t: t.update(fields=["slot_hist"], expert_id="expert_b"), "EXPERT_RULE_UNKNOWN_FIELD"),
        (lambda t: t.update(fields=[]), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(fields=["slot_cmd", "slot_cmd"]), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(op="scale"), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(stage="mid"), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.pop("stage"), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(value=1.0), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(op="constant"), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(op="constant", value=float("nan")), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(extra=1), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(when={"type": "bogus"}), "EXPERT_RULE_INVALID_CONFIG"),
        (lambda t: t.update(when={"type": "threshold", "field": "nope", "op": "gt", "value": 1}), "EXPERT_RULE_UNKNOWN_FIELD"),
        (lambda t: t.update(when={"type": "threshold", "field": "tilt", "index": 3, "op": "gt", "value": 1}), "EXPERT_RULE_VECTOR_INDEX"),
    ],
)
def test_invalid_transform_rejected_before_start(mutate, code) -> None:
    item = deepcopy(good())
    mutate(item)
    with pytest.raises(SpecRejected) as info:
        validate_expert_rule_config(rules([item]), task())
    assert info.value.code == code


def test_transforms_must_be_a_list_of_objects() -> None:
    for bad in ({}, "x", [1]):
        with pytest.raises(SpecRejected):
            validate_expert_rule_config(rules(bad), task())  # type: ignore[arg-type]


def test_missing_teacher_contract_rejected() -> None:
    t = task()
    t["observation_contracts"] = [c for c in t["observation_contracts"] if c["contract_id"] != "expert_a_obs"]
    config = rules([good()])
    config["experts"][0]["observation_contract_id"] = "expert_b_obs"
    with pytest.raises(SpecRejected) as info:
        validate_expert_rule_config(config, t)
    assert info.value.code == "EXPERT_RULE_MISSING_CONTRACT"


def test_padded_ids_and_priority_range_rejected_without_torch() -> None:
    from orbit_engine_mjlab.expert_rules import reject_post_norm_for_internal_normalization

    padded = rules([{**good(), "expert_id": " expert_a "}])
    with pytest.raises(SpecRejected) as info:
        validate_expert_rule_config(padded, task())
    assert info.value.code == "EXPERT_RULE_INVALID_CONFIG"
    for mutate in (
        lambda c: c["experts"][0].update(expert_id=" expert_a "),
        lambda c: c.update(no_match_policy={"strategy": "fallback", "fallback_expert_id": " expert_b "}),
        lambda c: c["experts"][0].update(priority=2**63),
        lambda c: c["experts"][0].update(priority=-(2**63) - 1),
    ):
        config = rules()
        mutate(config)
        with pytest.raises(SpecRejected):
            validate_expert_rule_config(config, task())
    ok = rules()
    ok["experts"][0]["priority"] = 2**63 - 1
    validate_expert_rule_config(ok, task())

    config = rules([{**good(), "stage": "post_norm"}])
    reject_post_norm_for_internal_normalization(config, {"expert_a": False})
    with pytest.raises(SpecRejected) as post:
        reject_post_norm_for_internal_normalization(config, {"expert_a": True})
    assert post.value.code == "EXPERT_RULE_POST_NORM_INTERNAL_NORMALIZATION"
    reject_post_norm_for_internal_normalization(rules([good()]), {"expert_a": True})
