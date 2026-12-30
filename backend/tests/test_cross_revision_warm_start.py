"""PET-205: fail-closed cross-task-revision warm start (two-stage training)."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ActionContract,
    ActionJointActuatorMap,
    TaskComponentRef,
    TaskRevision,
)
from orbit_backend.ids import new_id
from orbit_backend.training.service import task_revision_snapshot
from orbit_backend.training.warm_start_compat import (
    WarmStartIncompatible,
    check_warm_start_task_compatibility,
)
from test_training_api import _install_fake_worker, _seed_model_and_task

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")

SHA_A = "a" * 64
SHA_B = "b" * 64
_TASK_ID = new_id("tsk")


def _field(name: str, component_type: str, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "component_type": component_type,
        "params": params,
        "weight": None,
    }


def _contract(contract_id: str, role: str, fields: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "contract_id": contract_id,
        "role": role,
        "policy_id": contract_id,
        "fields": fields,
        "source": "robot_state",
        "timestep": "control_step",
        "units": {item["name"]: "1" for item in fields},
        "frames": {item["name"]: "joint" for item in fields},
        "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
        "declared_dimension": None,
    }


def _action_contract(
    *,
    action_clip: dict[str, list[float]] | None = None,
    runtime_scale_range: list[float] | None = None,
    joint_target_limits: dict[str, list[float]] | None = None,
    mapping: list[tuple[str, str]] | None = None,
    semantic: str = "joint_position",
) -> ActionContract:
    pairs = mapping or [("shoulder_motor", "shoulder_motor"), ("elbow_motor", "elbow_motor")]
    return ActionContract(
        policy_id="student",
        dimension=len(pairs),
        semantic=semantic,
        joint_actuator_mapping=[
            ActionJointActuatorMap(joint=joint, actuator=actuator) for joint, actuator in pairs
        ],
        action_clip=action_clip,
        runtime_scale_range=runtime_scale_range,
        joint_target_limits=joint_target_limits,
    )


def _arm_task(
    *,
    revision: int = 1,
    student_fields: list[dict[str, Any]] | None = None,
    critic_fields: list[dict[str, Any]] | None = None,
    commands: list[TaskComponentRef] | None = None,
    actions: list[TaskComponentRef] | None = None,
    action_contracts: list[ActionContract] | None = None,
    rewards: list[TaskComponentRef] | None = None,
    events: list[TaskComponentRef] | None = None,
    randomization: list[TaskComponentRef] | None = None,
    curriculum: list[TaskComponentRef] | None = None,
    role_binding: dict[str, Any] | None = None,
    scene: dict[str, Any] | None = None,
    content_sha256: str = SHA_A,
) -> TaskRevision:
    fields = student_fields or [
        _field("q", "joint_pos", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
        _field("qd", "joint_vel", {"joint_names": ["shoulder", "elbow"], "scale": 1.0}),
    ]
    critic = critic_fields or copy.deepcopy(fields)
    if action_contracts is None:
        action_contracts = [_action_contract()]
    if actions is None:
        actions = [
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={
                    "actuator_names": ["shoulder_motor", "elbow_motor"],
                    "scale": 0.5,
                    "use_default_offset": True,
                },
            )
        ]
    return TaskRevision(
        task_id=_TASK_ID,
        revision_number=revision,
        control_dt=0.02,
        decimation=4,
        commands=list(commands or []),
        observations=[TaskComponentRef.model_validate(item) for item in fields],
        observation_contracts=[_contract("student", "student", fields), _contract("critic", "critic", critic)],
        observation_mappings=[],
        action_contracts=list(action_contracts),
        actions=list(actions),
        rewards=list(
            rewards
            or [
                TaskComponentRef(
                    name="alive",
                    component_type="constant_reward",
                    params={"value": 1.0},
                    weight=1.0,
                )
            ]
        ),
        terminations=[
            TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 100})
        ],
        events=list(events or []),
        randomization=list(randomization or []),
        curriculum=list(curriculum or []),
        scene=scene,
        role_binding=role_binding
        or {
            "base_body": "base",
            "controlled_joints": ["shoulder", "elbow"],
            "actuators": ["shoulder_motor", "elbow_motor"],
            "contact_bodies": [],
            "pose_sensors": [],
            "target_sites": [],
        },
        content_sha256=content_sha256,
    )


def _snapshot(task: TaskRevision) -> dict[str, Any]:
    return json.loads(json.dumps(task_revision_snapshot(task)))


def _compat(
    prior_snapshot: dict[str, Any],
    target_snapshot: dict[str, Any],
    *,
    prior_task: TaskRevision | None = None,
    target_task: TaskRevision | None = None,
) -> dict[str, Any]:
    task = prior_task or _arm_task()
    return check_warm_start_task_compatibility(
        prior_snapshot=prior_snapshot,
        target_snapshot=target_snapshot,
        prior_task=task,
        target_task=target_task or task,
        prior_action_dim=2,
        target_action_dim=2,
    )


def _mutated(snapshot: dict[str, Any], mutate) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    target = copy.deepcopy(snapshot)
    mutate(target)
    return target


def test_cross_revision_warm_start_accepts_allowlisted_differences_only() -> None:
    prior_task = _arm_task()
    prior_snapshot = _snapshot(prior_task)
    prior_snapshot["scene"]["actuator_models"] = [
        {
            "name": "actuator",
            "kind": "parametric_servo",
            "stiffness": 1.0,
            "supply_voltage_range": [7.4, 8.0],
            "voltage_sag_gain_range": [0.0, 0.2],
            "voltage_floor": 7.0,
        }
    ]
    target_task = _arm_task(
        revision=2,
        content_sha256=SHA_B,
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={
                    "actuator_names": ["shoulder_motor", "elbow_motor"],
                    "scale": 0.5,
                    "use_default_offset": True,
                    "clip": [-0.6, 0.6],
                    "runtime_scale_range": [0.88, 1.02],
                    "joint_target_limits": {"shoulder": [-1.2, 1.2]},
                },
            )
        ],
        action_contracts=[
            _action_contract(
                action_clip={".*": [-0.6, 0.6]},
                runtime_scale_range=[0.88, 1.02],
                joint_target_limits={"shoulder": [-1.2, 1.2]},
            )
        ],
        rewards=[
            TaskComponentRef(
                name="alive", component_type="constant_reward", params={"value": 1.0}, weight=2.0
            ),
            TaskComponentRef(
                name="over", component_type="constant_reward", params={"value": 0.0}, weight=-0.5
            ),
        ],
        events=[
            TaskComponentRef(
                name="mass", component_type="body_mass_inertia_randomize", params={"body_names": ["link1"]}
            )
        ],
        randomization=[
            TaskComponentRef(
                name="friction",
                component_type="joint_friction_randomize",
                params={"joint_names": ["shoulder"], "friction_scale": [0.8, 1.2]},
            )
        ],
        curriculum=[
            TaskComponentRef(
                name="alive_weight",
                component_type="reward_weight_curriculum",
                params={
                    "target_name": "alive",
                    "start_weight": 1.0,
                    "end_weight": 2.0,
                    "start_iteration": 0,
                    "end_iteration": 10,
                },
            )
        ],
    )
    target_snapshot = _snapshot(target_task)
    target_snapshot["terminations"] = [
        {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 200}, "weight": 1.0}
    ]
    target_snapshot["scene"]["actuator_models"] = [
        {
            "name": "actuator",
            "kind": "parametric_servo",
            "stiffness": 1.0,
            "supply_voltage_range": [6.8, 8.0],
            "voltage_sag_gain_range": [0.0, 0.25],
            "voltage_floor": 6.6,
        }
    ]
    record = _compat(
        prior_snapshot,
        target_snapshot,
        prior_task=prior_task,
        target_task=target_task,
    )
    assert record["task_revision_changed"] is True
    assert record["source_task_revision_id"] == prior_snapshot["id"]
    assert record["target_task_revision_id"] == target_snapshot["id"]
    differences = {(item["action"], item["field"]): item for item in record["action_transform_differences"]}
    assert set(differences) == {
        ("act", "clip"),
        ("act", "runtime_scale_range"),
        ("act", "joint_target_limits"),
    }
    assert differences[("act", "clip")]["source"] is None
    assert differences[("act", "clip")]["target"] == [-0.6, 0.6]
    assert differences[("act", "runtime_scale_range")]["target"] == [0.88, 1.02]
    assert differences[("act", "joint_target_limits")]["target"] == {"shoulder": [-1.2, 1.2]}


def test_scene_actuator_models_allow_exactly_supply_voltage_dr_fields() -> None:
    prior_task = _arm_task()
    prior_snapshot = _snapshot(prior_task)
    prior_snapshot["scene"]["actuator_models"] = [
        {
            "name": "actuator",
            "kind": "parametric_servo",
            "stiffness": 1.0,
            "supply_voltage_range": [7.4, 8.0],
            "voltage_sag_gain_range": [0.0, 0.2],
            "voltage_floor": 7.0,
        }
    ]
    for field, value in (
        ("supply_voltage_range", [6.8, 8.0]),
        ("voltage_sag_gain_range", [0.0, 0.25]),
        ("voltage_floor", 6.6),
    ):
        target = _mutated(prior_snapshot, lambda snap: snap["scene"]["actuator_models"][0].__setitem__(field, value))
        assert _compat(prior_snapshot, target)["task_revision_changed"] is True
    other = _mutated(
        prior_snapshot,
        lambda snap: snap["scene"]["actuator_models"][0].__setitem__("stiffness", 1.1),
    )
    with pytest.raises(WarmStartIncompatible, match=r"scene\.actuator_models\[0\]\.stiffness"):
        _compat(prior_snapshot, other)
    reordered = _mutated(
        prior_snapshot,
        lambda snap: snap["scene"]["actuator_models"][0].__setitem__("name", "other"),
    )
    with pytest.raises(WarmStartIncompatible, match=r"scene\.actuator_models\[0\]\.name"):
        _compat(prior_snapshot, reordered)


def test_fail_closed_rejects_observation_changes_and_defaults() -> None:
    base = _snapshot(_arm_task())
    cases = [
        (
            "biased",
            lambda snap: (
                snap["observations"][0]["params"].__setitem__("biased", True),
                snap["observation_contracts"][0]["fields"][0]["params"].__setitem__("biased", True),
            ),
            r"observation_contracts\[0\]\.fields\[0\]\.params\.biased",
        ),
        (
            "delay",
            lambda snap: (
                snap["observations"][1]["params"].__setitem__("delay", {"min_lag": 1, "max_lag": 1}),
                snap["observation_contracts"][0]["fields"][1]["params"].__setitem__(
                    "delay", {"min_lag": 1, "max_lag": 1}
                ),
            ),
            r"observation_contracts\[0\]\.fields\[1\]\.params\.delay",
        ),
        (
            "imu_ang_vel",
            lambda snap: (
                snap["observations"][0].__setitem__("component_type", "imu_ang_vel"),
                snap["observation_contracts"][0]["fields"][0].__setitem__(
                    "component_type", "imu_ang_vel"
                ),
            ),
            r"observation_contracts\[0\]\.fields\[0\]\.component_type",
        ),
        (
            "scale",
            lambda snap: snap["observations"][0]["params"].__setitem__("scale", 2.0),
            r"observations\[0\]\.params\.scale",
        ),
    ]
    for _name, mutate, pattern in cases:
        with pytest.raises(WarmStartIncompatible, match=pattern):
            _compat(base, _mutated(base, mutate))


def test_fail_closed_rejects_observation_contract_duplicate_role_and_foot_sensor_order() -> None:
    base = _snapshot(_arm_task())
    duplicate = _mutated(base, lambda snap: snap["observation_contracts"].append(copy.deepcopy(snap["observation_contracts"][0])))
    with pytest.raises(WarmStartIncompatible, match=r"observation_contracts: length 2 vs 3"):
        _compat(base, duplicate)
    duplicate_changed = _mutated(
        base,
        lambda snap: snap["observation_contracts"].append(
            {**copy.deepcopy(snap["observation_contracts"][0]), "contract_id": "student_2"}
        ),
    )
    with pytest.raises(WarmStartIncompatible, match=r"observation_contracts: length 2 vs 3"):
        _compat(base, duplicate_changed)
    # A duplicate-role contract list is compared strictly even when both sides have two.
    two = _mutated(
        base,
        lambda snap: snap["observation_contracts"].append(
            {**copy.deepcopy(snap["observation_contracts"][0]), "contract_id": "student_2"}
        ),
    )
    two_changed = _mutated(
        two,
        lambda snap: snap["observation_contracts"][2]["fields"][0]["params"].__setitem__("scale", 3.0),
    )
    with pytest.raises(WarmStartIncompatible, match=r"observation_contracts\[2\]\.fields\[0\]\.params\.scale"):
        _compat(two, two_changed)

    foot_base = _mutated(
        base,
        lambda snap: snap["scene"].__setitem__(
            "sensors", {"feet_contact": {"geom_names": ["link1_col", "link2_col"]}}
        ),
    )
    foot_reordered = _mutated(
        foot_base,
        lambda snap: snap["scene"]["sensors"]["feet_contact"].__setitem__(
            "geom_names", ["link2_col", "link1_col"]
        ),
    )
    with pytest.raises(WarmStartIncompatible, match=r"scene\.sensors\.feet_contact\.geom_names\[0\]"):
        _compat(foot_base, foot_reordered)


def test_fail_closed_rejects_command_order_role_binding_order_and_timing() -> None:
    commands = [
        TaskComponentRef(
            name="head_cmd",
            component_type="uniform_vector",
            params={
                "dimension": 1,
                "low": [0.0],
                "high": [1.0],
                "resampling_time_range": [2.0, 5.0],
                "zero_command_prob": 0.0,
            },
        ),
        TaskComponentRef(
            name="body_cmd",
            component_type="uniform_vector",
            params={
                "dimension": 1,
                "low": [0.0],
                "high": [1.0],
                "resampling_time_range": [2.0, 5.0],
                "zero_command_prob": 0.0,
            },
        ),
    ]
    with_commands = _snapshot(_arm_task(commands=commands))
    swapped = _mutated(with_commands, lambda snap: snap.__setitem__("commands", list(reversed(snap["commands"]))))
    with pytest.raises(WarmStartIncompatible, match=r"commands\[0\]\.name"):
        _compat(with_commands, swapped)

    base = _snapshot(_arm_task())
    role = _mutated(
        base,
        lambda snap: snap["role_binding"].__setitem__("controlled_joints", ["elbow", "shoulder"]),
    )
    with pytest.raises(WarmStartIncompatible, match=r"role_binding\.controlled_joints\[0\]"):
        _compat(base, role)
    control_dt = _mutated(base, lambda snap: snap.__setitem__("control_dt", 0.01))
    with pytest.raises(WarmStartIncompatible, match=r"control_dt"):
        _compat(base, control_dt)
    decimation = _mutated(base, lambda snap: snap.__setitem__("decimation", 8))
    with pytest.raises(WarmStartIncompatible, match=r"decimation"):
        _compat(base, decimation)
    task_id = _mutated(base, lambda snap: snap.__setitem__("task_id", new_id("tsk")))
    with pytest.raises(WarmStartIncompatible, match=r"task_id"):
        _compat(base, task_id)


def test_fail_closed_rejects_action_semantic_order_and_non_joint_position_transforms() -> None:
    base = _snapshot(_arm_task())
    rescaled = _mutated(base, lambda snap: snap["actions"][0]["params"].__setitem__("scale", 0.25))
    with pytest.raises(WarmStartIncompatible, match=r"actions\[0\]\.params\.scale"):
        _compat(base, rescaled)

    target_task = _arm_task(
        revision=2,
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={"actuator_names": ["elbow_motor", "shoulder_motor"], "scale": 0.5, "use_default_offset": True},
            )
        ],
        action_contracts=[
            _action_contract(mapping=[("elbow_motor", "elbow_motor"), ("shoulder_motor", "shoulder_motor")])
        ],
    )
    with pytest.raises(WarmStartIncompatible, match=r"action_contracts\[0\]\.joint_actuator_mapping"):
        _compat(base, _snapshot(target_task), target_task=target_task)

    effort_task = _arm_task(
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_effort",
                params={"actuator_names": ["shoulder_motor", "elbow_motor"], "scale": 1.0},
            )
        ],
        action_contracts=[],
    )
    effort_base = _snapshot(effort_task)
    effort_clip = _mutated(effort_base, lambda snap: snap["actions"][0]["params"].__setitem__("clip", [-1.0, 1.0]))
    with pytest.raises(WarmStartIncompatible, match=r"actions\[0\]\.params\.clip"):
        _compat(effort_base, effort_clip, prior_task=effort_task, target_task=effort_task)


def test_action_clip_with_inherited_contract_is_rejected_when_stale() -> None:
    prior_task = _arm_task()
    prior_snapshot = _snapshot(prior_task)
    # Child revision updates actions.clip but inherits the parent's action contract.
    stale_task = _arm_task(
        revision=2,
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={
                    "actuator_names": ["shoulder_motor", "elbow_motor"],
                    "scale": 0.5,
                    "use_default_offset": True,
                    "clip": [-0.5, 0.5],
                },
            )
        ],
        action_contracts=[_action_contract()],
    )
    with pytest.raises(
        WarmStartIncompatible,
        match=r"stale/mismatched explicit action_contracts\[0\].*transform\(s\) disagree with actions: action_clip",
    ):
        _compat(prior_snapshot, _snapshot(stale_task), target_task=stale_task)

    # Contract declaring a transform that actions do not have is stale in the other direction.
    stale_contract_task = _arm_task(
        revision=2,
        action_contracts=[_action_contract(action_clip={".*": [-0.5, 0.5]})],
    )
    with pytest.raises(
        WarmStartIncompatible,
        match=r"stale/mismatched explicit action_contracts\[0\].*action_clip",
    ):
        _compat(prior_snapshot, _snapshot(stale_contract_task), target_task=stale_contract_task)


def test_fail_closed_rejects_semantic_changing_events_and_randomization() -> None:
    base = _snapshot(_arm_task())
    for component_type, params in (
        ("encoder_bias_randomize", {"joint_names": ["shoulder"], "range": [-0.05, 0.05]}),
        ("action_scale_randomize", {"action_name": "act", "scale_range": [0.5, 1.5]}),
    ):
        added = _mutated(
            base,
            lambda snap, t=component_type, p=params: snap.__setitem__(
                "events", [{"name": "semantic", "component_type": t, "params": p, "weight": None}]
            ),
        )
        with pytest.raises(WarmStartIncompatible, match=r"events"):
            _compat(base, added)

        prior_task = _arm_task(
            events=[TaskComponentRef(name="semantic", component_type=component_type, params=params)]
        )
        prior = _snapshot(prior_task)
        changed_params = dict(params)
        key = "range" if "range" in params else "scale_range"
        changed_params[key] = [-0.1, 0.1] if key == "range" else [0.8, 1.2]
        changed_task = _arm_task(
            revision=2,
            content_sha256=SHA_B,
            events=[
                TaskComponentRef(name="semantic", component_type=component_type, params=changed_params)
            ],
        )
        with pytest.raises(WarmStartIncompatible, match=r"events\[0\]\.params"):
            _compat(prior, _snapshot(changed_task), prior_task=prior_task, target_task=changed_task)

    # Identical protected events are fine; only semantic-neutral events may differ.
    same_task = _arm_task(
        events=[
            TaskComponentRef(
                name="bias",
                component_type="encoder_bias_randomize",
                params={"joint_names": ["shoulder"], "range": [-0.01, 0.01]},
            )
        ],
        rewards=[
            TaskComponentRef(name="alive", component_type="constant_reward", params={"value": 1.0}, weight=1.0)
        ],
    )
    other_safe = _arm_task(
        revision=2,
        content_sha256=SHA_B,
        events=[
            TaskComponentRef(
                name="bias",
                component_type="encoder_bias_randomize",
                params={"joint_names": ["shoulder"], "range": [-0.01, 0.01]},
            ),
            TaskComponentRef(
                name="push", component_type="push_root_velocity", params={"interval_s": [3.0, 6.0]}
            ),
        ],
        rewards=[
            TaskComponentRef(name="alive", component_type="constant_reward", params={"value": 1.0}, weight=2.0)
        ],
    )
    record = _compat(_snapshot(same_task), _snapshot(other_safe), prior_task=same_task, target_task=other_safe)
    assert record["task_revision_changed"] is True


def test_fail_closed_curricula_allow_distribution_only_and_reject_protected_targets() -> None:
    commands = [
        TaskComponentRef(
            name="head_pose",
            component_type="uniform_vector",
            params={
                "dimension": 1,
                "low": [0.0],
                "high": [1.0],
                "resampling_time_range": [2.0, 5.0],
                "zero_command_prob": 0.0,
            },
        )
    ]
    base_task = _arm_task(commands=commands)
    base = _snapshot(base_task)
    curated_task = _arm_task(
        revision=2,
        content_sha256=SHA_B,
        commands=commands,
        curriculum=[
            TaskComponentRef(
                name="head_range",
                component_type="command_param_curriculum",
                params={
                    "command_name": "head_pose",
                    "parameter": "ranges",
                    "boundary": "at",
                    "stages": [{"iteration": 0, "value": {"low": [-0.5], "high": [0.5]}}],
                },
            )
        ],
    )
    record = _compat(base, _snapshot(curated_task), prior_task=base_task, target_task=curated_task)
    assert record["task_revision_changed"] is True

    # A command curriculum must target an existing command and only distribution parameters.
    for params in (
        {"command_name": "missing", "parameter": "ranges", "stages": []},
        {
            "command_name": "head_pose",
            "parameter": "resampling_time_range",
            "stages": [],
        },
    ):
        bad = _mutated(
            base,
            lambda snap, p=params: snap.__setitem__(
                "curriculum",
                [{"name": "bad", "component_type": "command_param_curriculum", "params": p, "weight": None}],
            ),
        )
        with pytest.raises(WarmStartIncompatible, match=r"unsupported checkpoint curriculum"):
            _compat(base, bad)

    # Curricula that target protected semantic events are rejected even when the event itself is unchanged.
    protected_event = {
        "name": "action_scale",
        "component_type": "action_scale_randomize",
        "params": {"action_name": "act", "scale_range": [0.9, 1.1]},
        "weight": None,
    }
    event_task = _arm_task(events=[TaskComponentRef.model_validate(action_scale) for action_scale in [protected_event]])
    event_base = _snapshot(event_task)
    mutated = _mutated(
        event_base,
        lambda snap: snap.__setitem__(
            "curriculum",
            [
                {
                    "name": "scale_curriculum",
                    "component_type": "event_param_curriculum",
                    "params": {"target_event": "action_scale", "parameter": "range", "stages": []},
                    "weight": None,
                }
            ],
        ),
    )
    with pytest.raises(WarmStartIncompatible, match=r"targets protected event"):
        _compat(event_base, mutated, prior_task=event_task, target_task=event_task)


def _wait_status(client, run_id: str, wanted: str, attempts: int = 120) -> dict:  # type: ignore[no-untyped-def]
    body: dict = {}
    for _ in range(attempts):
        body = client.get(f"/api/v1/runs/{run_id}").json()
        if body["status"] == wanted:
            return body
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} stayed {body.get('status')} instead of {wanted}")


def _create_experiment(client, ids: dict[str, Any], *, name: str, task_revision_id: str | None = None) -> dict:  # type: ignore[no-untyped-def]
    response = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": name,
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": task_revision_id or ids["task_revision_id"],
            "num_envs": 8,
            "max_iterations": 10,
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def _complete_smoke(client, experiment_id: str, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    _install_fake_worker(tmp_path, hold=False)
    smoke = client.post(f"/api/v1/experiments/{experiment_id}/runs", json={"kind": "smoke"})
    assert smoke.status_code == 201, smoke.text
    _wait_status(client, smoke.json()["id"], "completed")


def _seed_train_checkpoint(client, ids: dict[str, Any], tmp_path: Path):  # type: ignore[no-untyped-def]
    exp1 = _create_experiment(client, ids, name="warm-start-stage1")
    _complete_smoke(client, exp1["id"], tmp_path)
    _install_fake_worker(tmp_path, hold=True)
    train = client.post(f"/api/v1/experiments/{exp1['id']}/runs", json={"kind": "train"})
    assert train.status_code == 201, train.text
    train_body = train.json()
    for _ in range(120):
        metrics = client.get(f"/api/v1/runs/{train_body['id']}/metrics").json()
        if metrics["checkpoints"]:
            break
        time.sleep(0.05)
    client.post(f"/api/v1/runs/{train_body['id']}/stop")
    _wait_status(client, train_body["id"], "stopped")
    checkpoint = client.get(f"/api/v1/runs/{train_body['id']}/checkpoints").json()[0]
    return exp1, train_body, checkpoint


def _add_stage2_revision(
    client,  # type: ignore[no-untyped-def]
    ids: dict[str, Any],
    *,
    observations: list[TaskComponentRef] | None = None,
    actions: list[TaskComponentRef] | None = None,
    action_contracts: list[ActionContract] | None = None,
    reward_weight: float = 3.0,
    revision_number: int = 2,
) -> str:
    with session_scope(client.app.state.session_factory) as session:
        revision = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=ids["task_id"],
                revision_number=revision_number,
                parent_revision_id=ids["task_revision_id"],
                control_dt=0.02,
                decimation=4,
                observations=observations
                or [
                    TaskComponentRef(
                        name="q",
                        component_type="joint_pos",
                        params={"joint_names": ["hip"]},
                    )
                ],
                actions=actions
                or [
                    TaskComponentRef(
                        name="a",
                        component_type="joint_position",
                        params={
                            "actuator_names": ["hip_motor"],
                            "runtime_scale_range": [0.88, 1.02],
                            "joint_target_limits": {"hip": [-0.5, 0.5]},
                        },
                    )
                ],
                action_contracts=action_contracts or [],
                rewards=[
                    TaskComponentRef(
                        name="alive",
                        component_type="constant_reward",
                        params={"value": 2.0},
                        weight=reward_weight,
                    )
                ],
                terminations=[
                    TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 120})
                ],
                content_sha256=("d" if revision_number % 2 == 0 else "e") * 64,
                role_binding={
                    "base_body": "base",
                    "controlled_joints": ["hip"],
                    "actuators": ["hip_motor"],
                    "contact_bodies": [],
                    "pose_sensors": [],
                    "target_sites": [],
                },
            )
        )
        return revision.id


def test_api_cross_revision_warm_start_records_transform_differences(client, settings, tmp_path):  # type: ignore[no-untyped-def]
    from orbit_backend.training import service as training_service

    ids = _seed_model_and_task(client, settings.workspace)
    original = training_service.ExperimentService._build_engine_argv
    try:
        exp1, train1, checkpoint = _seed_train_checkpoint(client, ids, tmp_path)
        stage2_revision_id = _add_stage2_revision(client, ids)
        exp2 = _create_experiment(
            client, ids, name="warm-start-stage2", task_revision_id=stage2_revision_id
        )
        _complete_smoke(client, exp2["id"], tmp_path)
        _install_fake_worker(tmp_path, hold=False)
        warm = client.post(
            f"/api/v1/experiments/{exp2['id']}/runs",
            json={
                "kind": "train",
                "warm_start_checkpoint_id": checkpoint["id"],
                "parent_run_id": train1["id"],
            },
        )
        assert warm.status_code == 201, warm.text
        body = warm.json()
        assert body["spec_snapshot"]["load_mode"] == "warm_start"
        assert body["spec_snapshot"]["warm_start_checkpoint_id"] == checkpoint["id"]
        transfer = body["spec_snapshot"]["warm_start_transfer"]
        assert transfer["source_run_id"] == train1["id"]
        assert transfer["checkpoint_id"] == checkpoint["id"]
        assert transfer["source_task_revision_id"] == ids["task_revision_id"]
        assert transfer["target_task_revision_id"] == stage2_revision_id
        assert transfer["task_revision_changed"] is True
        differences = {
            (item["action"], item["field"]): item
            for item in transfer["action_transform_differences"]
        }
        assert set(differences) == {
            ("a", "runtime_scale_range"),
            ("a", "joint_target_limits"),
        }
        assert differences[("a", "runtime_scale_range")]["target"] == [0.88, 1.02]
        _wait_status(client, body["id"], "completed")
        smoke_spec = Path(body["spec_snapshot"]["output_dir"]) / "smoke_spec.json"
        payload = json.loads(smoke_spec.read_text(encoding="utf-8"))
        assert payload["load_mode"] == "warm_start"
        assert payload["warm_start_checkpoint"]
        assert payload["task_revision"]["id"] == stage2_revision_id
        assert payload["task_revision"]["revision_number"] == 2
        # Resume keeps the strict same-revision requirement.
        resumed = client.post(
            f"/api/v1/experiments/{exp2['id']}/runs",
            json={
                "kind": "train",
                "resume_checkpoint_id": checkpoint["id"],
                "parent_run_id": train1["id"],
            },
        )
        assert resumed.status_code == 409
        assert "task_revision_id" in resumed.json()["error"]["message"]
        _ = exp1
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]


def test_api_cross_revision_warm_start_rejects_non_allowlisted_differences(client, settings, tmp_path):  # type: ignore[no-untyped-def]
    from orbit_backend.training import service as training_service

    ids = _seed_model_and_task(client, settings.workspace)
    original = training_service.ExperimentService._build_engine_argv
    try:
        _exp1, train1, checkpoint = _seed_train_checkpoint(client, ids, tmp_path)
        cases = [
            (
                "rescaled-observation",
                {
                    "observations": [
                        TaskComponentRef(
                            name="q",
                            component_type="joint_pos",
                            params={"joint_names": ["hip"], "scale": 2.0},
                        )
                    ]
                },
                "observations[0].params.scale",
                2,
            ),
            (
                "renamed-observation",
                {
                    "observations": [
                        TaskComponentRef(
                            name="q_renamed",
                            component_type="joint_pos",
                            params={"joint_names": ["hip"]},
                        )
                    ]
                },
                "observations[0].name",
                3,
            ),
            (
                "stale-action-contract",
                {
                    "actions": [
                        TaskComponentRef(
                            name="a",
                            component_type="joint_position",
                            params={
                                "actuator_names": ["hip_motor"],
                                "clip": [-0.5, 0.5],
                            },
                        )
                    ],
                    "action_contracts": [
                        ActionContract(
                            policy_id="student",
                            dimension=1,
                            semantic="joint_position",
                            joint_actuator_mapping=[
                                ActionJointActuatorMap(joint="hip_motor", actuator="hip_motor")
                            ],
                        )
                    ],
                },
                "stale/mismatched explicit action_contracts",
                4,
            ),
        ]
        for name, overrides, needle, number in cases:
            revision_id = _add_stage2_revision(client, ids, revision_number=number, **overrides)
            experiment = _create_experiment(
                client, ids, name=name, task_revision_id=revision_id
            )
            rejected = client.post(
                f"/api/v1/experiments/{experiment['id']}/runs",
                json={
                    "kind": "smoke",
                    "warm_start_checkpoint_id": checkpoint["id"],
                    "parent_run_id": train1["id"],
                },
            )
            assert rejected.status_code == 409, rejected.text
            message = rejected.json()["error"]["message"]
            assert needle in message, message
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]
