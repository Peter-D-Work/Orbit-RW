"""PET-204: actuator DR curriculum, hardware-aligned joint action and action_over_limit (CPU only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mujoco
import pytest

from orbit_backend.domain import (
    ActionContract,
    ActionJointActuatorMap,
    TaskComponentRef,
    TaskRevision,
)
from orbit_backend.evaluation.manifest import build_manifest
from orbit_backend.ids import new_id
from orbit_backend.mjcf.structure import extract_structure
from orbit_backend.tasks.dr_params import nominal_evaluation_task
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.observations import (
    action_contract_transform_mismatches,
    derive_action_contract,
    validate_action_contracts,
)
from orbit_backend.tasks.registry import get_component
from orbit_backend.tasks.validate import validate_task_against_model
from orbit_backend.training.service import task_revision_snapshot
from orbit_backend.teachers.validate import action_contracts_match
from orbit_backend.training.capabilities import check_task_capabilities

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
PLACEHOLDER_SHA = "0" * 64
ENGINE_ROOT = Path(__file__).resolve().parents[2] / "engine-mjlab"


def _structure() -> dict[str, Any]:
    spec = mujoco.MjSpec.from_file(str(FIXTURES / "quadruped" / "robot.xml"))
    return extract_structure(spec, model=spec.compile())


def _task(
    action_params: dict[str, Any] | None = None,
    *,
    rewards: list[TaskComponentRef] | None = None,
    curriculum: list[TaskComponentRef] | None = None,
    randomization: list[TaskComponentRef] | None = None,
    events: list[TaskComponentRef] | None = None,
    domain_randomization: bool | None = None,
) -> TaskRevision:
    params: dict[str, Any] = {"actuator_names": ["*"]}
    params.update(action_params or {})
    scene = {"randomization": {"domain_randomization": domain_randomization}} if domain_randomization is not None else None
    return TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        commands=[TaskComponentRef(name="vel", component_type="uniform_velocity", params={})],
        observations=[TaskComponentRef(name="q", component_type="joint_pos", params={"joint_names": ["*"]})],
        actions=[TaskComponentRef(name="act", component_type="joint_position", params=params)],
        rewards=rewards
        or [
            TaskComponentRef(
                name="track",
                component_type="track_lin_vel_xy",
                params={"body_name": "trunk", "std": 0.5},
                weight=1.0,
            )
        ],
        terminations=[TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 100})],
        events=events or [],
        randomization=randomization or [],
        curriculum=curriculum or [],
        scene=scene,
        content_sha256=PLACEHOLDER_SHA,
    )


def _codes(task: TaskRevision) -> set[str]:
    return {item.code for item in validate_task_against_model(task, _structure()).diagnostics}


def _gate_rejection(task: TaskRevision):
    return check_task_capabilities(task_revision_snapshot(task), engine_root=ENGINE_ROOT, model_structure=_structure())


HARDWARE_PARAMS = {
    "scale": 1.0,
    "runtime_scale_range": [0.88, 1.02],
    "joint_target_limits": {"fl_hip_.*": [-0.5, 0.5], "fl_knee_joint": [-1.2, 1.2]},
}


def test_hardware_aligned_joint_position_params_validate_both_gates() -> None:
    valid = _task(HARDWARE_PARAMS)
    assert validate_task_against_model(valid, _structure()).status == "valid"
    assert _gate_rejection(valid) is None
    # Either new param alone is valid too.
    for only in ({"runtime_scale_range": [0.9, 1.0]}, {"joint_target_limits": {"fl_.*": [-0.5, 0.5]}}):
        task = _task(only)
        assert validate_task_against_model(task, _structure()).status == "valid"
        assert _gate_rejection(task) is None


@pytest.mark.parametrize(
    "params",
    [
        {"runtime_scale_range": [0.0, 1.0]},
        {"runtime_scale_range": [-0.1, 1.0]},
        {"runtime_scale_range": [1.2, 0.8]},
        {"runtime_scale_range": [float("nan"), 1.0]},
        {"runtime_scale_range": [0.8]},
        {"runtime_scale_range": "wide"},
        {"joint_target_limits": {"no_such_joint": [-1.0, 1.0]}},
        {"joint_target_limits": {"fl_hip_joint": [0.2, 0.1]}},
        {"joint_target_limits": {"fl_hip_joint": [-1.0, 1.0], "fl_.*": [-0.5, 0.5]}},
        {"joint_target_limits": float("nan")},
    ],
)
def test_invalid_hardware_aligned_action_params_rejected(params: dict[str, Any]) -> None:
    task = _task(params)
    result = validate_task_against_model(task, _structure())
    assert result.status == "invalid", params
    assert any(item.target.startswith("actions[0].act.params.") for item in result.diagnostics)
    assert _gate_rejection(task) is not None


def _over_reward(params: dict[str, Any]) -> TaskComponentRef:
    return TaskComponentRef(name="over", component_type="action_over_limit", params=params, weight=-0.5)


def test_action_over_limit_component_validates_both_gates() -> None:
    component = get_component("action_over_limit")
    assert component is not None and component.section == "rewards"
    assert component.params_schema["overshoot"].default == 0.3
    assert component.params_schema["use_hardware_limits"].default is False
    valid = _task(
        HARDWARE_PARAMS,
        rewards=[_over_reward({"action_name": "act", "overshoot": 0.15, "use_hardware_limits": True})],
    )
    assert validate_task_against_model(valid, _structure()).status == "valid"
    assert _gate_rejection(valid) is None
    # MJCF-only with defaults works on a plain action.
    plain = _task(rewards=[_over_reward({})])
    assert validate_task_against_model(plain, _structure()).status == "valid"
    assert _gate_rejection(plain) is None


@pytest.mark.parametrize(
    "params",
    [
        {"overshoot": -0.1},
        {"overshoot": float("inf")},
        {"use_hardware_limits": "yes"},
        {"action_name": "missing"},
    ],
)
def test_invalid_action_over_limit_rejected(params: dict[str, Any]) -> None:
    task = _task(HARDWARE_PARAMS, rewards=[_over_reward(params)])
    result = validate_task_against_model(task, _structure())
    assert result.status == "invalid", params
    assert _gate_rejection(task) is not None


def test_action_over_limit_hardware_limits_require_declared_limits() -> None:
    task = _task(rewards=[_over_reward({"use_hardware_limits": True})])
    result = validate_task_against_model(task, _structure())
    assert result.status == "invalid"
    assert any(item.target == "rewards[0].over.params.use_hardware_limits" for item in result.diagnostics)
    rejection = _gate_rejection(task)
    assert rejection is not None and rejection.target == "action_over_limit.use_hardware_limits"


def test_action_scale_randomize_conflicts_with_runtime_scale_range() -> None:
    events = [
        TaskComponentRef(
            name="asr",
            component_type="action_scale_randomize",
            params={"action_name": "act", "scale_range": [0.9, 1.0]},
        )
    ]
    task = _task({"runtime_scale_range": [0.88, 1.02]}, events=events)
    result = validate_task_against_model(task, _structure())
    assert result.status == "invalid"
    assert any(item.code == "invalid_randomization" for item in result.diagnostics)
    rejection = _gate_rejection(task)
    assert rejection is not None and rejection.target == "action_scale_randomize.action_name"


def _action_contract(**extra: Any) -> ActionContract:
    return ActionContract(
        policy_id="p",
        dimension=2,
        semantic="joint_position",
        joint_actuator_mapping=[
            ActionJointActuatorMap(joint="a", actuator="a"),
            ActionJointActuatorMap(joint="b", actuator="b"),
        ],
        **extra,
    )


def test_action_contract_records_hardware_action_transform() -> None:
    task = _task(HARDWARE_PARAMS)
    contract = derive_action_contract(policy_id="p", actions=list(task.actions), dimension=12)
    assert contract.runtime_scale_range == [0.88, 1.02]
    assert contract.joint_target_limits == {"fl_hip_.*": [-0.5, 0.5], "fl_knee_joint": [-1.2, 1.2]}
    legacy = derive_action_contract(policy_id="p", actions=list(_task().actions), dimension=12)
    assert legacy.runtime_scale_range is None
    assert legacy.joint_target_limits is None
    assert legacy.action_clip is None


def test_action_contract_and_warm_start_compare_transform_fields() -> None:
    base = _action_contract()
    for field, update in (
        ("action_clip", {"action_clip": {".*": [-0.5, 0.5]}}),
        ("runtime_scale_range", {"runtime_scale_range": [0.88, 1.02]}),
        ("joint_target_limits", {"joint_target_limits": {"a": [-1.0, 1.0]}}),
    ):
        other = _action_contract(**update)
        assert action_contract_transform_mismatches(base, other) == [field]
        assert not action_contracts_match(base, other)
        diagnostics: list[Any] = []
        validate_action_contracts([base, other], diagnostics=diagnostics)
        assert any(
            item.code == "ACTION_CONTRACT_MISMATCH" and item.target == f"action_contracts[1].{field}"
            for item in diagnostics
        )
    # Equal transforms compare equal even with int/float list differences.
    scaled = _action_contract(runtime_scale_range=[1, 2], joint_target_limits={"a": [-1, 1]})
    same = _action_contract(runtime_scale_range=[1.0, 2.0], joint_target_limits={"a": [-1.0, 1.0]})
    assert action_contract_transform_mismatches(scaled, same) == []
    assert action_contracts_match(scaled, same)


def test_content_hash_unchanged_without_new_fields_and_changes_when_used() -> None:
    actions = [TaskComponentRef(name="act", component_type="joint_position", params={"actuator_names": ["a", "b"]})]
    kwargs: dict[str, Any] = dict(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=actions,
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
    )
    legacy_contract = ActionContract(
        policy_id="p",
        dimension=2,
        semantic="joint_position",
        joint_actuator_mapping=[ActionJointActuatorMap(joint="a", actuator="a")],
    )
    assert (
        task_content_sha256(**kwargs, action_contracts=[legacy_contract])
        == "2ec4f398b924a8d47efb803c2746f2b255852f46dae5a3218db4d6ed441f5a39"
    )
    transform_contract = _action_contract(runtime_scale_range=[0.88, 1.02])
    assert task_content_sha256(**kwargs, action_contracts=[transform_contract]) != task_content_sha256(
        **kwargs, action_contracts=[legacy_contract]
    )


def test_nominal_evaluation_pins_runtime_scale_and_drops_dr_curricula() -> None:
    curriculum = [
        TaskComponentRef(
            name="kp",
            component_type="event_param_curriculum",
            params={
                "target_event": "motor_dr",
                "parameter": "kp_scale_range",
                "interpolation": "step",
                "stages": [{"iteration": 0, "value": [0.9, 1.05]}, {"iteration": 10, "value": [0.58, 1.1]}],
            },
        ),
        TaskComponentRef(
            name="friction",
            component_type="event_param_curriculum",
            params={
                "target_event": "motor_dr",
                "parameter": "friction_scale_range",
                "interpolation": "step",
                "stages": [{"iteration": 0, "value": [0.9, 1.2]}],
            },
        ),
        TaskComponentRef(
            name="keep",
            component_type="event_param_curriculum",
            params={"target_event": "poses", "parameter": "mode_weights", "stages": [{"iteration": 0, "value": {"a": 1.0}}]},
        ),
    ]
    task = _task(HARDWARE_PARAMS, curriculum=curriculum).model_dump(mode="json")
    nominal = nominal_evaluation_task(task)
    assert nominal["actions"][0]["params"]["runtime_scale_range"] == [1.0, 1.0]
    assert nominal["actions"][0]["params"]["joint_target_limits"] == HARDWARE_PARAMS["joint_target_limits"]
    assert [c["name"] for c in nominal["curriculum"]] == ["keep"]
    assert task["actions"][0]["params"]["runtime_scale_range"] == [0.88, 1.02]
    opted = {**task, "scene": {"randomization": {"domain_randomization": True}}}
    nominal_opted = nominal_evaluation_task(opted)
    assert nominal_opted["actions"][0]["params"]["runtime_scale_range"] == [0.88, 1.02]
    assert [c["name"] for c in nominal_opted["curriculum"]] == ["keep"]


def test_manifest_records_effective_action_transform() -> None:
    task = _task(HARDWARE_PARAMS).model_dump(mode="json")
    manifest = build_manifest(
        checkpoint_id="ckpt_x",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_x",
        task_revision=task,
        observation_dim=4,
        action_dim=2,
        files={"policy.onnx": {"sha256": "c" * 64, "size_bytes": 1}, "policy.pt": {"sha256": "d" * 64, "size_bytes": 1}},
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 4},
        export_id="xprt_x",
    )
    assert manifest["action_runtime_scale_range"] == {"act": [1.0, 1.0]}
    assert manifest["action_target_limits"] == {
        "act": {"fl_hip_.*": [-0.5, 0.5], "fl_knee_joint": [-1.2, 1.2]}
    }
    opted = {**task, "scene": {"randomization": {"domain_randomization": True}}}
    manifest_dr = build_manifest(
        checkpoint_id="ckpt_x",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_x",
        task_revision=opted,
        observation_dim=4,
        action_dim=2,
        files={"policy.onnx": {"sha256": "c" * 64, "size_bytes": 1}, "policy.pt": {"sha256": "d" * 64, "size_bytes": 1}},
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 4},
        export_id="xprt_x",
    )
    assert manifest_dr["action_runtime_scale_range"] == {"act": [0.88, 1.02]}
    legacy = build_manifest(
        checkpoint_id="ckpt_x",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_x",
        task_revision=_task().model_dump(mode="json"),
        observation_dim=4,
        action_dim=2,
        files={"policy.onnx": {"sha256": "c" * 64, "size_bytes": 1}, "policy.pt": {"sha256": "d" * 64, "size_bytes": 1}},
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 4},
        export_id="xprt_x",
    )
    assert "action_runtime_scale_range" not in legacy
    assert "action_target_limits" not in legacy


def test_curriculum_scale_range_fixture_cases_loaded() -> None:
    cases = json.loads(
        (Path(__file__).parent / "fixtures" / "recovery_component_cases.json").read_text(encoding="utf-8")
    )
    ids = {case["id"] for case in cases}
    assert "cur_kp_scale_range" in ids and "cur_friction_scale_range" in ids
