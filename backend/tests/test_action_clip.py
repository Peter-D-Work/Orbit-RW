"""Per-joint action ``clip`` and ``action_scale_randomize`` contract tests (CPU-only)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import mujoco
import pytest

from orbit_backend.domain import ActionContract, ActionJointActuatorMap, TaskComponentRef, TaskRevision
from orbit_backend.ids import new_id
from orbit_backend.mjcf.structure import extract_structure
from orbit_backend.tasks.action_clip import (
    ActionClipError,
    parse_action_clip,
    resolve_action_clip,
)
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.observations import derive_action_contract
from orbit_backend.tasks.validate import validate_task_against_model
from orbit_backend.training.capabilities import check_task_capabilities

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
PLACEHOLDER_SHA = "0" * 64
ENGINE_ROOT = Path(__file__).resolve().parents[2] / "engine-mjlab"


def _structure() -> dict[str, Any]:
    spec = mujoco.MjSpec.from_file(str(FIXTURES / "quadruped" / "robot.xml"))
    return extract_structure(spec, model=spec.compile())


def _task(action_params: dict[str, Any] | None = None, events: list[TaskComponentRef] | None = None) -> TaskRevision:
    params: dict[str, Any] = {"actuator_names": ["*"]}
    params.update(action_params or {})
    return TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        commands=[TaskComponentRef(name="vel", component_type="uniform_velocity", params={})],
        observations=[TaskComponentRef(name="q", component_type="joint_pos", params={"joint_names": ["*"]})],
        actions=[TaskComponentRef(name="act", component_type="joint_position", params=params)],
        rewards=[
            TaskComponentRef(
                name="track",
                component_type="track_lin_vel_xy",
                params={"body_name": "trunk", "std": 0.5},
                weight=1.0,
            )
        ],
        terminations=[
            TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 100})
        ],
        events=events or [],
        content_sha256=PLACEHOLDER_SHA,
    )


def _asr(**params: Any) -> list[TaskComponentRef]:
    return [TaskComponentRef(name="asr", component_type="action_scale_randomize", params=params)]


def _codes(task: TaskRevision) -> set[str]:
    return {item.code for item in validate_task_against_model(task, _structure()).diagnostics}


@pytest.mark.parametrize(
    "clip",
    [0.5, [-0.4, 0.6], {"fl_hip_joint": [-0.5, 0.5], "fl_knee_joint": [-1.2, 1.2]}, {"f[lr]_hip_joint": [-0.3, 0.3]}],
)
def test_valid_clip_forms_pass_validation(clip: Any) -> None:
    result = validate_task_against_model(_task({"clip": clip}), _structure())
    assert result.status == "valid", result.diagnostics


@pytest.mark.parametrize(
    "clip",
    [
        float("nan"),
        float("inf"),
        0.0,
        -1.0,
        [0.5, -0.5],
        [0.5, 0.5],
        [float("nan"), 1.0],
        [-1.0],
        True,
        {},
        {"fl_hip_joint": [0.2, 0.1]},
        {"no_such_joint": [-1.0, 1.0]},
        {"fl_hip_joint": [-1.0, 1.0], "fl_.*": [-0.5, 0.5]},
        {"([": [-1.0, 1.0]},
    ],
)
def test_invalid_clip_rejected(clip: Any) -> None:
    result = validate_task_against_model(_task({"clip": clip}), _structure())
    assert result.status == "invalid"
    assert any(item.target == "actions[0].act.params.clip" for item in result.diagnostics), result.diagnostics


def test_valid_action_scale_randomize_passes_both_gates() -> None:
    task = _task(events=_asr(scale_range=[0.88, 1.0], per_joint=True))
    assert validate_task_against_model(task, _structure()).status == "valid"
    snapshot = task.model_dump(mode="json")
    snapshot["actions"][0]["params"]["clip"] = {"fl_.*": [-0.5, 0.5]}
    assert check_task_capabilities(snapshot, engine_root=ENGINE_ROOT) is None


@pytest.mark.parametrize(
    "params",
    [
        {"scale_range": [0.0, 1.0]},
        {"scale_range": [-0.1, 1.0]},
        {"scale_range": [1.0, 0.8]},
        {"scale_range": [float("nan"), 1.0]},
        {"scale_range": [0.5]},
        {"scale_range": [0.8, 1.0], "action_name": "missing"},
        {},
    ],
)
def test_invalid_action_scale_randomize_rejected(params: dict[str, Any]) -> None:
    assert validate_task_against_model(_task(events=_asr(**params)), _structure()).status == "invalid"


@pytest.mark.parametrize(
    ("component", "params"),
    [
        ("action_scale_randomize", {"scale_range": [0.0, 1.0]}),
        ("action_scale_randomize", {"scale_range": [0.9, 0.8]}),
        ("action_scale_randomize", {"scale_range": [float("inf"), 1.0]}),
        ("action_scale_randomize", {}),
        ("joint_position", {"actuator_names": ["fl_hip_motor"], "clip": [1.0, -1.0]}),
        ("joint_position", {"actuator_names": ["fl_hip_motor"], "clip": float("nan")}),
        ("joint_position", {"actuator_names": ["fl_hip_motor"], "clip": {"zzz": [-1, 1]}}),
    ],
)
def test_capability_gate_rejects_bad_clip_and_scale_range(component: str, params: dict[str, Any]) -> None:
    section = "actions" if component == "joint_position" else "events"
    snapshot: dict[str, Any] = {
        section: [{"name": "x", "component_type": component, "params": params}],
        "role_binding": {"controlled_joints": ["fl_hip_joint"], "actuators": ["fl_hip_motor"]},
    }
    rejection = check_task_capabilities(snapshot, engine_root=ENGINE_ROOT)
    assert rejection is not None and rejection.code == "UNSUPPORTED_BY_ENGINE"


def test_legacy_content_sha256_pinned_and_clip_changes_it() -> None:
    # Digests captured at the pre-change baseline (e4f16f7); tasks without the new fields must not drift.
    actions = [TaskComponentRef(name="act", component_type="joint_position", params={"actuator_names": ["a", "b"]})]
    contract = ActionContract(
        policy_id="p",
        dimension=2,
        semantic="joint_position",
        joint_actuator_mapping=[ActionJointActuatorMap(joint="a", actuator="a")],
    )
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
    assert task_content_sha256(**kwargs) == "52151be9f59c29e69361a155665187bc6e56e51151a0d655ea81eb9e5d1ee54c"
    assert (
        task_content_sha256(**kwargs, action_contracts=[contract])
        == "2ec4f398b924a8d47efb803c2746f2b255852f46dae5a3218db4d6ed441f5a39"
    )
    clipped = [
        TaskComponentRef(
            name="act", component_type="joint_position", params={"actuator_names": ["a", "b"], "clip": 0.5}
        )
    ]
    assert task_content_sha256(**{**kwargs, "actions": clipped}) != task_content_sha256(**kwargs)
    with_clip = contract.model_copy(update={"action_clip": {".*": [-0.5, 0.5]}})
    assert task_content_sha256(**kwargs, action_contracts=[with_clip]) != task_content_sha256(
        **kwargs, action_contracts=[contract]
    )


def test_action_contract_records_resolved_clip_rules() -> None:
    task = _task({"clip": {"fl_.*": [-0.5, 0.5]}})
    contract = derive_action_contract(policy_id="p", actions=list(task.actions), dimension=12)
    assert contract.action_clip == {"fl_.*": [-0.5, 0.5]}
    assert derive_action_contract(policy_id="p", actions=list(_task().actions), dimension=12).action_clip is None


def test_parse_and_resolve_helpers() -> None:
    assert parse_action_clip(0.5) == {".*": [-0.5, 0.5]}
    resolved = resolve_action_clip(parse_action_clip({"a_.*": [-1, 1], "b": [-2, 2]}), ["a_1", "a_2", "b"])
    assert resolved == {"a_1": [-1.0, 1.0], "a_2": [-1.0, 1.0], "b": [-2.0, 2.0]}
    with pytest.raises(ActionClipError):
        resolve_action_clip({"x": [-1.0, 1.0]}, ["a"])
    assert math.isfinite(resolved["b"][1])
