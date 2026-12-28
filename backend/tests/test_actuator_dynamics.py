"""Control-plane tests for configurable actuator dynamics schema, validation, capabilities, and protocol (PET-149)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orbit_backend.domain import TaskComponentRef, TaskRevision
from orbit_backend.evaluation.errors import EvaluationConfigError
from orbit_backend.evaluation.protocol import overlay_scene, validate_protocol_payload
from orbit_backend.tasks.binding import TaskRoleBinding
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.scene import (
    MAX_ACTUATOR_DELAY_STEPS,
    SceneActuatorModel,
    TaskScene,
    default_task_scene,
    scene_to_hash_dict,
)
from orbit_backend.tasks.validate import validate_task_against_model
from orbit_backend.training.capabilities import check_task_capabilities
from orbit_backend.training.service import task_revision_snapshot

SHA = "a" * 64

MODEL_STRUCTURE: dict[str, Any] = {
    "bodies": [{"name": "world"}, {"name": "base"}, {"name": "upper"}, {"name": "lower"}],
    "joints": [
        {"name": "root", "type": "free"},
        {"name": "hip", "type": "hinge"},
        {"name": "knee", "type": "hinge"},
    ],
    "actuators": [{"name": "a_hip"}, {"name": "a_knee"}],
    "sensors": [],
    "geoms": [],
    "sites": [],
}


def _parametric_servo_model(
    *,
    name: str = "leg_servos",
    target_names_expr: list[str] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": name,
        "target_names_expr": target_names_expr or ["hip", "knee"],
        "kind": "parametric_servo",
        "stiffness": 25.0,
        "damping": 1.2,
        "effort_limit": 8.0,
        "velocity_limit": 10.0,
        "nominal_voltage": 12.0,
        "voltage_sag_resistance": 0.25,
        "back_emf_gain": 0.4,
        "friction_viscous": 0.05,
        "friction_coulomb": 0.1,
        "delay_steps": 3,
    }
    base.update(overrides)
    return base


def _make_task(
    *,
    scene: TaskScene | None = None,
    randomization: list[TaskComponentRef] | None = None,
) -> TaskRevision:
    effective_scene = scene if scene is not None else default_task_scene()
    return TaskRevision(
        task_id="tsk_" + "0" * 26,
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[
            TaskComponentRef(name="q", component_type="joint_pos", params={"joint_names": ["hip", "knee"]}),
            TaskComponentRef(name="dq", component_type="joint_vel", params={"joint_names": ["hip", "knee"]}),
        ],
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={"actuator_names": ["a_hip", "a_knee"], "scale": 0.5},
            )
        ],
        rewards=[
            TaskComponentRef(name="alive", component_type="constant_reward", params={"value": 1.0}, weight=1.0)
        ],
        terminations=[
            TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 100})
        ],
        events=[],
        randomization=randomization or [],
        curriculum=[],
        scene=effective_scene,
        role_binding=TaskRoleBinding(
            base_body="base",
            controlled_joints=["hip", "knee"],
            actuators=["a_hip", "a_knee"],
        ),
        content_sha256=SHA,
    )


def test_legacy_scene_hash_unchanged_when_actuator_models_is_none() -> None:
    scene = default_task_scene()
    assert scene.actuator_models is None
    hash_dict = scene_to_hash_dict(scene)
    assert "actuator_models" not in hash_dict

    h_default = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
        scene=scene,
    )
    h_explicit_none = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
        scene=TaskScene(actuator_models=None),
    )
    assert h_default == h_explicit_none

    scene_with_models = TaskScene(actuator_models=[SceneActuatorModel.model_validate(_parametric_servo_model())])
    h_with_models = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
        scene=scene_with_models,
    )
    assert h_with_models != h_default
    # Exact legacy hash for an actuator_models task without backlash must stay stable.
    assert h_with_models == "1e3c7eb2ca8b38a158b2d60fc5199f328d20edd4f1ec023611499bc704620422"
    dumped = scene_to_hash_dict(scene_with_models)
    assert "backlash" not in dumped["actuator_models"][0]


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"voltage_sag_resistance": -0.1},
        {"effort_limit": 0.0},
        {"effort_limit": -5.0},
        {"effort_limit": float("nan")},
        {"stiffness": float("inf")},
        {"nominal_voltage": -12.0},
        {"friction_viscous": -0.01},
        {"friction_coulomb": -0.01},
        {"delay_steps": -1},
        {"delay_steps": MAX_ACTUATOR_DELAY_STEPS + 1},
        {"delay_steps_range": [5, 2]},
        {"delay_steps_range": [0, MAX_ACTUATOR_DELAY_STEPS + 1]},
        {"torque_speed_curve": [[0.0, 5.0]]},
        {"torque_speed_curve": [[5.0, 5.0], [5.0, 2.0]]},
        {"backlash": 0.02},
        {"backlash": {"half_gap_rad": -0.01}},
        {"backlash": {"half_gap_rad": 0.51}},
        {"backlash": {"half_gap_rad": float("nan")}},
        {"backlash": {"half_gap_rad": float("inf")}},
        {"backlash": {"half_gap_rad": True}},
        {"backlash": {"half_gap_range": [0.05, 0.01]}},
        {"backlash": {"half_gap_range": [-0.01, 0.05]}},
        {"backlash": {"half_gap_range": [0.0, 0.51]}},
        {"backlash": {"half_gap_range": [0.01]}},
        {"backlash": {"mode": "elastic_spring"}},
        {"backlash": {"unknown_field": 0.01}},
        {"backlash": {"half_gap_rad": 0.2, "half_gap_range": [0.0, 0.1]}},
        {"backlash": {"half_gap_rad": False}},
        {"backlash": {"half_gap_rad": "0.1"}},
        {"backlash": {"half_gap_range": [False, 0.1]}},
        {"backlash": {"half_gap_range": ["0", 0.1]}},
        {"backlash": {"half_gap_range": [0.0, "0.1"]}},
        {"backlash": {"half_gap_by_joint": {"hip": False}}},
        {"backlash": {"half_gap_by_joint": {"hip": "0.1"}}},
        {"backlash": {"half_gap_by_joint": {"hip": 0.01}, "half_gap_range": [0.0, 0.05]}},
        {"backlash": {"half_gap_by_joint": {}}},
        {"backlash": {"half_gap_by_joint": {"hip": -0.01}}},
        {"backlash": {"half_gap_by_joint": {"hip": 0.6}}},
        {"backlash": {"half_gap_by_joint": {"hip": float("inf")}}},
        {"calibration": {"backlash": 0.02}},
        {"calibration": {"effort_limit": float("nan")}},
    ],
)
def test_actuator_model_schema_rejects_invalid_and_unsupported_fields(bad_kwargs: dict[str, Any]) -> None:
    payload = _parametric_servo_model(**bad_kwargs)
    with pytest.raises(ValidationError):
        SceneActuatorModel.model_validate(payload)


def test_actuator_model_accepts_calibration_table_and_torque_speed_curve() -> None:
    model = SceneActuatorModel.model_validate(
        {
            "name": "calibrated_servo",
            "target_names_expr": [".*"],
            "kind": "parametric_servo",
            "calibration": {
                "stiffness": 20.0,
                "damping": 0.8,
                "effort_limit": 6.0,
                "nominal_voltage": 7.4,
                "voltage_sag_resistance": 0.15,
                "torque_speed_curve": [[0.0, 6.0], [4.0, 4.0], [8.0, 0.0]],
            },
            "delay_steps": 2,
        }
    )
    assert model.calibration is not None
    assert model.delay_steps == 2


def test_validate_task_rejects_duplicate_unmatched_and_uncovered_actuator_targets() -> None:
    # Duplicate joint coverage
    dup_scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(_parametric_servo_model(name="m1", target_names_expr=["hip", "knee"])),
            SceneActuatorModel.model_validate(_parametric_servo_model(name="m2", target_names_expr=["knee"])),
        ]
    )
    res_dup = validate_task_against_model(_make_task(scene=dup_scene), MODEL_STRUCTURE)
    assert res_dup.status == "invalid"
    assert any(d.code == "actuator_model_duplicate_target" for d in res_dup.diagnostics)

    # Unmatched regex
    unmatched_scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(_parametric_servo_model(name="m1", target_names_expr=["nonexistent"])),
        ]
    )
    res_unmatched = validate_task_against_model(_make_task(scene=unmatched_scene), MODEL_STRUCTURE)
    assert res_unmatched.status == "invalid"
    assert any(d.code == "actuator_model_unmatched_target" for d in res_unmatched.diagnostics)

    # Uncovered controlled joint
    partial_scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(_parametric_servo_model(name="m1", target_names_expr=["hip"])),
        ]
    )
    res_partial = validate_task_against_model(_make_task(scene=partial_scene), MODEL_STRUCTURE)
    assert res_partial.status == "invalid"
    assert any(d.code == "actuator_model_uncovered_joint" for d in res_partial.diagnostics)


def test_validate_and_capabilities_accept_valid_actuator_models_and_dr() -> None:
    scene = TaskScene(actuator_models=[SceneActuatorModel.model_validate(_parametric_servo_model())])
    dr_ref = TaskComponentRef(
        name="servo_dr",
        component_type="actuator_dynamics_randomize",
        params={
            "actuator_model_name": "leg_servos",
            "kp_scale_range": [0.8, 1.2],
            "kd_scale_range": [0.7, 1.3],
            "voltage_range": [9.5, 12.6],
            "friction_scale_range": [0.5, 1.5],
            "delay_steps_range": [1, 4],
        },
    )
    task = _make_task(scene=scene, randomization=[dr_ref])
    res = validate_task_against_model(task, MODEL_STRUCTURE)
    assert res.status == "valid", res.diagnostics
    assert check_task_capabilities(task_revision_snapshot(task)) is None


def test_validate_and_capabilities_reject_invalid_actuator_dr() -> None:
    # Missing scene.actuator_models
    dr_ref = TaskComponentRef(
        name="servo_dr",
        component_type="actuator_dynamics_randomize",
        params={"kp_scale_range": [0.8, 1.2]},
    )
    task_no_models = _make_task(scene=default_task_scene(), randomization=[dr_ref])
    assert validate_task_against_model(task_no_models, MODEL_STRUCTURE).status == "invalid"
    assert check_task_capabilities(task_revision_snapshot(task_no_models)) is not None

    # Delay out of bounds
    scene = TaskScene(actuator_models=[SceneActuatorModel.model_validate(_parametric_servo_model())])
    bad_delay = TaskComponentRef(
        name="servo_dr",
        component_type="actuator_dynamics_randomize",
        params={"delay_steps_range": [0, MAX_ACTUATOR_DELAY_STEPS + 1]},
    )
    task_bad_delay = _make_task(scene=scene, randomization=[bad_delay])
    assert validate_task_against_model(task_bad_delay, MODEL_STRUCTURE).status == "invalid"
    assert check_task_capabilities(task_revision_snapshot(task_bad_delay)) is not None


def test_evaluation_protocol_allows_actuator_models_and_backlash_overrides() -> None:
    task = _make_task(scene=TaskScene(actuator_models=[SceneActuatorModel.model_validate(_parametric_servo_model())]))
    low_voltage_scene = {
        "actuator_models": [
            _parametric_servo_model(operating_voltage=7.5, kp_scale=0.6, delay_steps=4),
        ]
    }
    payload = {
        "name": "actuator-stress-protocol",
        "model_revision_id": "mrev_" + "0" * 26,
        "task_revision_id": task.id,
        "seeds": [0],
        "scenes": [
            {"scene_id": "nominal", "scene": {"actuator_models": [_parametric_servo_model()]}},
            {"scene_id": "low_voltage", "scene": low_voltage_scene},
        ],
        "num_episodes": 2,
        "max_steps": 32,
        "metrics": [
            {"metric_id": "m_loco", "group": "locomotion", "kind": "mean_reward"},
            {"metric_id": "m_rec", "group": "recovery", "kind": "survival_rate"},
        ],
        "regression_thresholds": {"m_loco": 0.2, "m_rec": 0.1},
    }
    backlash_payload = dict(payload)
    backlash_payload["scenes"] = [
        {"scene_id": "no_backlash", "scene": {"actuator_models": [_parametric_servo_model()]}},
        {
            "scene_id": "nominal_backlash",
            "scene": {
                "actuator_models": [
                    _parametric_servo_model(backlash={"half_gap_rad": 0.02})
                ]
            },
        },
        {
            "scene_id": "harsh_backlash_delay_low_v",
            "scene": {
                "actuator_models": [
                    _parametric_servo_model(
                        operating_voltage=6.5,
                        kp_scale=0.6,
                        delay_steps=4,
                        backlash={
                            "half_gap_rad": 0.05,
                            "half_gap_range": [0.02, 0.06],
                        },
                    )
                ]
            },
        },
    ]
    normalized = validate_protocol_payload(backlash_payload, task=task)
    assert len(normalized["scenes"]) == 3
    assert "backlash" not in normalized["scenes"][0]["scene"]["actuator_models"][0]
    nominal_overlaid = overlay_scene(task_revision_snapshot(task), normalized["scenes"][1]["scene"])
    assert nominal_overlaid["scene"]["actuator_models"][0]["backlash"]["half_gap_rad"] == 0.02
    harsh_overlaid = overlay_scene(task_revision_snapshot(task), normalized["scenes"][2]["scene"])
    harsh_model = harsh_overlaid["scene"]["actuator_models"][0]
    assert harsh_model["backlash"]["half_gap_rad"] == 0.05
    assert harsh_model["delay_steps"] == 4
    assert harsh_model["operating_voltage"] == 6.5
    assert harsh_model["kp_scale"] == 0.6

    # Top-level scene.backlash is still rejected; backlash must live in actuator_models[*].
    bad_payload = dict(payload)
    bad_payload["scenes"] = [{"scene_id": "bad", "scene": {"backlash": 0.05}}]
    with pytest.raises(EvaluationConfigError):
        validate_protocol_payload(bad_payload, task=task)


def _xml_model(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "leg_xml",
        "target_names_expr": ["hip", "knee"],
        "kind": "xml",
    }
    base.update(overrides)
    return base


def test_backlash_schema_accepts_valid_config_and_defaults() -> None:
    per_joint = SceneActuatorModel.model_validate(
        _parametric_servo_model(
            backlash={
                "mode": "deadband_hysteresis",
                "half_gap_rad": 0.02,
                "half_gap_by_joint": {"hip": 0.01, "knee": 0.03},
            }
        )
    )
    assert per_joint.backlash is not None
    assert per_joint.backlash.mode == "deadband_hysteresis"
    assert per_joint.backlash.half_gap_rad == 0.02
    assert per_joint.backlash.half_gap_range is None
    assert per_joint.backlash.half_gap_by_joint == {"hip": 0.01, "knee": 0.03}

    ranged = SceneActuatorModel.model_validate(
        _parametric_servo_model(backlash={"half_gap_rad": 0.02, "half_gap_range": [0.0, 0.05]})
    )
    assert ranged.backlash is not None
    assert ranged.backlash.half_gap_range == [0.0, 0.05]
    assert ranged.backlash.half_gap_by_joint is None

    defaulted = SceneActuatorModel.model_validate(
        _parametric_servo_model(backlash={"half_gap_rad": 0.0})
    )
    assert defaulted.backlash is not None
    assert defaulted.backlash.mode == "deadband_hysteresis"


def test_validate_and_capabilities_accept_valid_backlash_xml_and_servo_delay() -> None:
    for models, dr in (
        ([_xml_model(backlash={"half_gap_rad": 0.03})], []),
        (
            [
                _parametric_servo_model(
                    delay_steps=4,
                    backlash={
                        "half_gap_rad": 0.02,
                        "half_gap_range": [0.0, 0.05],
                    },
                )
            ],
            [
                TaskComponentRef(
                    name="servo_dr",
                    component_type="actuator_dynamics_randomize",
                    params={"actuator_model_name": "leg_servos", "half_gap_range": [0.0, 0.04]},
                )
            ],
        ),
        (
            [
                _xml_model(name="xml_backlash", backlash={"half_gap_rad": 0.02}),
            ],
            [],
        ),
    ):
        scene = TaskScene(actuator_models=[SceneActuatorModel.model_validate(m) for m in models])
        task = _make_task(scene=scene, randomization=dr)
        res = validate_task_against_model(task, MODEL_STRUCTURE)
        assert res.status == "valid", res.diagnostics
        assert check_task_capabilities(task_revision_snapshot(task)) is None


def test_validate_and_capabilities_reject_unknown_backlash_joint_and_bad_dr() -> None:
    bad_joint_scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(
                _parametric_servo_model(backlash={"half_gap_by_joint": {"missing_joint": 0.02}})
            )
        ]
    )
    bad_joint_task = _make_task(scene=bad_joint_scene)
    res = validate_task_against_model(bad_joint_task, MODEL_STRUCTURE)
    assert res.status == "invalid"
    assert any(d.code == "actuator_model_unknown_backlash_joint" for d in res.diagnostics)
    cap = check_task_capabilities(task_revision_snapshot(bad_joint_task))
    assert cap is not None

    scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(_parametric_servo_model(backlash={"half_gap_rad": 0.02}))
        ]
    )
    for bad_params in (
        {"half_gap_range": [0.05, 0.01]},
        {"half_gap_range": [-0.01, 0.05]},
        {"half_gap_range": [0.0, 0.6]},
        {"half_gap_range": [0.0, float("nan")]},
        {"half_gap_range": [0.01]},
    ):
        task = _make_task(
            scene=scene,
            randomization=[
                TaskComponentRef(
                    name="servo_dr",
                    component_type="actuator_dynamics_randomize",
                    params={"actuator_model_name": "leg_servos", **bad_params},
                )
            ],
        )
        assert validate_task_against_model(task, MODEL_STRUCTURE).status == "invalid", bad_params
        assert check_task_capabilities(task_revision_snapshot(task)) is not None, bad_params


def test_control_plane_modules_never_import_gpu_stack() -> None:
    banned = {"torch", "mjlab", "warp", "orbit_engine_mjlab"}
    root = Path(__file__).resolve().parents[1] / "src" / "orbit_backend"
    for rel in (
        "tasks/scene.py",
        "tasks/validate.py",
        "training/capabilities.py",
        "evaluation/protocol.py",
    ):
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned, f"{rel} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in banned, f"{rel} imports {node.module}"


def test_backlash_rejects_per_joint_overrides_combined_with_range() -> None:
    with pytest.raises(ValidationError):
        SceneActuatorModel.model_validate(
            _parametric_servo_model(
                backlash={
                    "half_gap_rad": 0.01,
                    "half_gap_range": [0.01, 0.05],
                    "half_gap_by_joint": {"hip": 0.04},
                }
            )
        )


def test_validate_rejects_backlash_on_non_position_xml_command_field() -> None:
    velocity_structure = {
        **MODEL_STRUCTURE,
        "actuators": [
            {"name": "a_hip", "target": "hip", "command_field": "velocity"},
            {"name": "a_knee", "target": "knee", "command_field": "position"},
        ],
    }
    scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(
                _xml_model(name="hip_xml", target_names_expr=["hip"], backlash={"half_gap_rad": 0.02})
            ),
            SceneActuatorModel.model_validate(
                _xml_model(name="knee_xml", target_names_expr=["knee"], backlash={"half_gap_rad": 0.02})
            ),
        ]
    )
    task = _make_task(scene=scene)
    res = validate_task_against_model(task, velocity_structure)
    assert res.status == "invalid"
    cmd_diags = [d for d in res.diagnostics if d.code == "backlash_requires_position_command"]
    assert len(cmd_diags) == 1
    assert "hip" in cmd_diags[0].message and "velocity" in cmd_diags[0].message

    position_structure = {
        **MODEL_STRUCTURE,
        "actuators": [
            {"name": "a_hip", "target": "hip", "command_field": "position"},
            {"name": "a_knee", "target": "knee", "command_field": "position"},
        ],
    }
    assert validate_task_against_model(task, position_structure).status == "valid"


def test_validate_and_capabilities_reject_range_dr_with_per_joint_overrides() -> None:
    scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(
                _parametric_servo_model(backlash={"half_gap_rad": 0.0, "half_gap_by_joint": {"hip": 0.02}})
            )
        ]
    )
    dr_ref = TaskComponentRef(
        name="backlash_dr",
        component_type="actuator_dynamics_randomize",
        params={"actuator_model_name": "leg_servos", "half_gap_range": [0.0, 0.05]},
    )
    task = _make_task(scene=scene, randomization=[dr_ref])
    res = validate_task_against_model(task, MODEL_STRUCTURE)
    assert res.status == "invalid"
    assert any("cannot be combined with half_gap_by_joint" in d.message for d in res.diagnostics)
    assert check_task_capabilities(task_revision_snapshot(task)) is not None


@pytest.mark.parametrize(
    "bad_backlash",
    [
        {"half_gap_rad": False},
        {"half_gap_rad": "0.02"},
        {"half_gap_range": [False, 0.05]},
        {"half_gap_range": ["0.0", 0.05]},
        {"half_gap_by_joint": {"hip": False}},
        {"half_gap_by_joint": {"hip": "0.02"}},
    ],
)
def test_capabilities_reject_bool_and_string_backlash_values(bad_backlash: dict[str, Any]) -> None:
    snapshot = task_revision_snapshot(_make_task(scene=default_task_scene()))
    snapshot["scene"] = {"actuator_models": [_parametric_servo_model(backlash=bad_backlash)]}
    assert check_task_capabilities(snapshot) is not None


def test_capabilities_reject_unknown_backlash_joint_without_controlled_joints() -> None:
    scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(
                _parametric_servo_model(backlash={"half_gap_by_joint": {"missing_joint": 0.02}})
            )
        ]
    )
    snapshot = task_revision_snapshot(_make_task(scene=scene))
    snapshot["role_binding"]["controlled_joints"] = []
    rej = check_task_capabilities(snapshot)
    assert rej is not None
    assert "missing_joint" in rej.message


def test_unset_actuator_models_is_omitted_from_scene_payload() -> None:
    from orbit_backend.tasks.scene import TaskScene

    assert "actuator_models" not in TaskScene().model_dump(mode="json")
    assert "actuator_models" not in TaskScene().model_dump()


def test_validate_and_capabilities_reject_dr_backlash_on_non_position_xml() -> None:
    velocity_structure = {
        **MODEL_STRUCTURE,
        "actuators": [
            {"name": "a_hip", "target": "hip", "command_field": "velocity"},
            {"name": "a_knee", "target": "knee", "command_field": "position"},
        ],
    }
    position_structure = {
        **MODEL_STRUCTURE,
        "actuators": [
            {"name": "a_hip", "target": "hip", "command_field": "position"},
            {"name": "a_knee", "target": "knee", "command_field": "position"},
        ],
    }
    scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(
                _xml_model(name="leg_xml", target_names_expr=["hip", "knee"])
            )
        ]
    )
    for params in (
        {"actuator_model_name": "leg_xml", "half_gap_range": [0.0, 0.05]},
        {"half_gap_range": [0.0, 0.05]},  # global DR applies to all models
    ):
        task = _make_task(
            scene=scene,
            randomization=[
                TaskComponentRef(
                    name="backlash_dr",
                    component_type="actuator_dynamics_randomize",
                    params=params,
                )
            ],
        )
        res = validate_task_against_model(task, velocity_structure)
        assert res.status == "invalid", params
        assert any(d.code == "backlash_requires_position_command" for d in res.diagnostics)
        snapshot = task_revision_snapshot(task)
        cap_with = check_task_capabilities(snapshot, model_structure=velocity_structure)
        assert cap_with is not None, params
        assert "requires a position command" in cap_with.message
        # Without model structure the command field cannot be verified: reject conservatively.
        assert check_task_capabilities(snapshot) is not None, params

        assert validate_task_against_model(task, position_structure).status == "valid"
        assert check_task_capabilities(snapshot, model_structure=position_structure) is None


@pytest.mark.parametrize(
    ("exprs", "joint_key", "expect_reject"),
    [
        (["h.*"], "hello", True),
        ([".*"], "missing_joint", True),
        (["hip", "knee"], "hip", False),
    ],
)
def test_capabilities_wildcard_backlash_joint_without_controlled_joints(
    exprs: list[str], joint_key: str, expect_reject: bool
) -> None:
    scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(
                _parametric_servo_model(
                    target_names_expr=exprs,
                    backlash={"half_gap_by_joint": {joint_key: 0.02}},
                )
            )
        ]
    )
    snapshot = task_revision_snapshot(_make_task(scene=scene))
    snapshot["role_binding"]["controlled_joints"] = []
    rej = check_task_capabilities(snapshot)
    assert (rej is not None) is expect_reject


def _xml_protocol_payload(task: TaskRevision, scenes: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "name": "xml-backlash-protocol",
        "model_revision_id": "mrev_" + "0" * 26,
        "task_revision_id": task.id,
        "seeds": [0],
        "scenes": scenes,
        "num_episodes": 1,
        "max_steps": 16,
        "metrics": [
            {"metric_id": "m_loco", "group": "locomotion", "kind": "mean_reward"},
            {"metric_id": "m_rec", "group": "recovery", "kind": "survival_rate"},
        ],
        "regression_thresholds": {"m_loco": 0.2, "m_rec": 0.1},
    }


def test_protocol_accepts_position_xml_backlash_dr_with_model_structure() -> None:
    position_structure = {
        **MODEL_STRUCTURE,
        "actuators": [
            {"name": "a_hip", "target": "hip", "command_field": "position"},
            {"name": "a_knee", "target": "knee", "command_field": "position"},
        ],
    }
    xml_model = _xml_model(name="leg_xml", target_names_expr=["hip", "knee"])
    task = _make_task(
        scene=TaskScene(actuator_models=[SceneActuatorModel.model_validate(xml_model)]),
        randomization=[
            TaskComponentRef(
                name="bl_dr",
                component_type="actuator_dynamics_randomize",
                params={"actuator_model_name": "leg_xml", "half_gap_range": [0.0, 0.05]},
            )
        ],
    )
    payload = _xml_protocol_payload(
        task, [{"scene_id": "s0", "scene": {"actuator_models": [xml_model]}}]
    )
    normalized = validate_protocol_payload(payload, task=task, model_structure=position_structure)
    assert len(normalized["scenes"]) == 1
    # Without model structure the protocol path defers command-field checks to the engine.
    assert len(validate_protocol_payload(payload, task=task)["scenes"]) == 1


@pytest.mark.parametrize("bad_field", ["velocity", "effort"])
def test_protocol_rejects_non_position_xml_backlash_static_and_dr(bad_field: str) -> None:
    bad_structure = {
        **MODEL_STRUCTURE,
        "actuators": [
            {"name": "a_hip", "target": "hip", "command_field": bad_field},
            {"name": "a_knee", "target": "knee", "command_field": "position"},
        ],
    }
    position_structure = {
        **MODEL_STRUCTURE,
        "actuators": [
            {"name": "a_hip", "target": "hip", "command_field": "position"},
            {"name": "a_knee", "target": "knee", "command_field": "position"},
        ],
    }
    xml_model = _xml_model(name="leg_xml", target_names_expr=["hip", "knee"])

    # Static backlash in scene override.
    task_static = _make_task(
        scene=TaskScene(actuator_models=[SceneActuatorModel.model_validate(xml_model)])
    )
    static_payload = _xml_protocol_payload(
        task_static,
        [
            {
                "scene_id": "static_bl",
                "scene": {
                    "actuator_models": [
                        _xml_model(
                            name="leg_xml",
                            target_names_expr=["hip", "knee"],
                            backlash={"half_gap_rad": 0.02},
                        )
                    ]
                },
            }
        ],
    )
    with pytest.raises(EvaluationConfigError, match="requires a position command"):
        validate_protocol_payload(static_payload, task=task_static, model_structure=bad_structure)
    assert validate_protocol_payload(
        static_payload, task=task_static, model_structure=position_structure
    )["scenes"]
    # Deferred when structure cannot be loaded (same for static and DR).
    assert validate_protocol_payload(static_payload, task=task_static)["scenes"]

    # DR half_gap_range on the task.
    task_dr = _make_task(
        scene=TaskScene(actuator_models=[SceneActuatorModel.model_validate(xml_model)]),
        randomization=[
            TaskComponentRef(
                name="bl_dr",
                component_type="actuator_dynamics_randomize",
                params={"actuator_model_name": "leg_xml", "half_gap_range": [0.0, 0.05]},
            )
        ],
    )
    dr_payload = _xml_protocol_payload(
        task_dr, [{"scene_id": "dr", "scene": {"actuator_models": [xml_model]}}]
    )
    with pytest.raises(EvaluationConfigError, match="requires a position command"):
        validate_protocol_payload(dr_payload, task=task_dr, model_structure=bad_structure)
    assert validate_protocol_payload(
        dr_payload, task=task_dr, model_structure=position_structure
    )["scenes"]
    assert validate_protocol_payload(dr_payload, task=task_dr)["scenes"]


def test_create_protocol_loads_model_structure_only_when_actuator_models_present(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from test_evaluation_api import _seed_checkpoint

    from orbit_backend.db.engine import session_scope
    from orbit_backend.db.repository import Repository
    from orbit_backend.domain import ModelRevision, TaskRevision
    from orbit_backend.evaluation.service import EvaluationService
    from orbit_backend.mjcf.service import ModelImportService

    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    calls: list[tuple[str, str]] = []

    def fake_validate_revision(self, *, model_id: str, revision_id: str, backend_id: str = "mujoco_cpu"):  # type: ignore[no-untyped-def]
        del self, backend_id
        calls.append((model_id, revision_id))
        return {
            "validation_status": "valid",
            "structure": {
                "joints": [{"name": "m1", "type": "hinge"}],
                "actuators": [{"name": "m1", "target": "m1", "command_field": "position"}],
            },
        }

    monkeypatch.setattr(ModelImportService, "validate_revision", fake_validate_revision)
    scene = default_task_scene().model_dump(mode="json")

    def payload(name: str, *, inherit: bool = False) -> dict[str, Any]:
        scene_entry: dict[str, Any] = {"scene_id": "flat", "scene": scene}
        if inherit:
            scene_entry["inherit_task_scene"] = True
        return {
            "name": name,
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "seeds": [0],
            "scenes": [scene_entry],
            "num_episodes": 1,
            "max_steps": 8,
            "metrics": [
                {"metric_id": "m_loco", "group": "locomotion", "kind": "mean_reward"},
                {"metric_id": "m_rec", "group": "recovery", "kind": "survival_rate"},
            ],
            "regression_thresholds": {"m_loco": 0.2, "m_rec": 0.1},
        }

    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        Repository(session, ModelRevision).update(ids["model_revision_id"], validation_status="valid")
        service = EvaluationService(
            session,
            settings=client.app.state.settings,
            artifact_store=client.app.state.artifact_store,
            orchestrator=None,  # type: ignore[arg-type]
        )
        service.create_protocol(ids["project_id"], payload("no-actuator-models"))
        assert calls == []

        Repository(session, TaskRevision).update(
            ids["task_revision_id"],
            scene={
                **scene,
                "actuator_models": [
                    {
                        "name": "leg_xml",
                        "target_names_expr": ["m1"],
                        "kind": "xml",
                        "backlash": {"half_gap_rad": 0.02},
                    }
                ],
            },
        )
        # Task scenes with actuator_models require explicit inheritance (ORW-68).
        service.create_protocol(ids["project_id"], payload("with-backlash", inherit=True))
        assert len(calls) == 1


# --------------------------------------------------------------------------- ORW-66 actuator fidelity

_ACTUATOR_CASES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "actuator_model_cases.json").read_text(
        encoding="utf-8"
    )
)
_NEW_OPTIONAL_ACTUATOR_FIELDS = (
    "friction_shape",
    "joint_damping",
    "joint_frictionloss",
    "friction_stribeck",
    "friction_stribeck_velocity",
    "friction_stribeck_alpha",
    "load_friction_motor",
    "load_friction_external",
    "load_friction_motor_stribeck",
    "load_friction_external_stribeck",
    "load_friction_motor_quad",
    "load_friction_external_quad",
    "delay_physics_steps",
    "delay_physics_steps_range",
)


def test_actuator_model_schema_and_capability_gate_match_shared_fixture() -> None:
    assert len({case["id"] for case in _ACTUATOR_CASES}) == len(_ACTUATOR_CASES)
    assert any(case["valid"] for case in _ACTUATOR_CASES)
    assert any(not case["valid"] for case in _ACTUATOR_CASES)
    for case in _ACTUATOR_CASES:
        model_payload = case["model"]
        if case["valid"]:
            model = SceneActuatorModel.model_validate(model_payload)
            assert model.name
            scene = TaskScene(actuator_models=[model])
            task = _make_task(scene=scene)
            res = validate_task_against_model(task, MODEL_STRUCTURE)
            assert res.status == "valid", (case["id"], res.diagnostics)
            assert check_task_capabilities(task_revision_snapshot(task)) is None, case["id"]
        else:
            with pytest.raises(ValidationError):
                SceneActuatorModel.model_validate(model_payload)
            snapshot = task_revision_snapshot(_make_task(scene=default_task_scene()))
            snapshot["scene"] = {"actuator_models": [model_payload]}
            rejection = check_task_capabilities(snapshot, model_structure=MODEL_STRUCTURE)
            assert rejection is not None, case["id"]
            assert rejection.code == "UNSUPPORTED_BY_ENGINE", case["id"]


def test_new_optional_actuator_fields_are_omitted_when_unset_and_pinned_hash_is_stable() -> None:
    legacy = SceneActuatorModel.model_validate(_parametric_servo_model())
    dumped = legacy.model_dump(mode="json")
    for key in _NEW_OPTIONAL_ACTUATOR_FIELDS:
        assert key not in dumped, key

    # Pinned content hash for a legacy actuator_models task must not move when new optional
    # fields are added to the schema.
    scene = TaskScene(actuator_models=[legacy])
    legacy_hash = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
        scene=scene,
    )
    assert legacy_hash == "1e3c7eb2ca8b38a158b2d60fc5199f328d20edd4f1ec023611499bc704620422"

    # Explicit legacy "tanh" normalizes to None, is omitted, and hashes identically to unset.
    tanh_model = SceneActuatorModel.model_validate(
        _parametric_servo_model(friction_shape="tanh")
    )
    assert tanh_model.friction_shape is None
    assert "friction_shape" not in tanh_model.model_dump(mode="json")
    tanh_scene = TaskScene(actuator_models=[tanh_model])
    assert scene_to_hash_dict(tanh_scene) == scene_to_hash_dict(scene)
    tanh_hash = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
        scene=tanh_scene,
    )
    assert tanh_hash == legacy_hash

    extended = SceneActuatorModel.model_validate(
        _parametric_servo_model(
            delay_steps=0,
            friction_shape="bam_m6",
            joint_damping=0.0,
            joint_frictionloss=0.0,
            friction_stribeck=0.00959,
            friction_stribeck_velocity=0.9465,
            friction_stribeck_alpha=1.522,
            load_friction_motor=0.06851,
            load_friction_external=0.15822,
            load_friction_motor_stribeck=0.12203,
            load_friction_external_stribeck=0.07863,
            load_friction_motor_quad=0.001968,
            load_friction_external_quad=0.000885,
            delay_physics_steps=4,
        )
    )
    extended_dump = extended.model_dump(mode="json")
    for key in _NEW_OPTIONAL_ACTUATOR_FIELDS:
        if key == "delay_physics_steps_range":
            assert key not in extended_dump
        else:
            assert key in extended_dump, key
            assert extended_dump[key] is not None, key
    assert extended_dump["delay_physics_steps"] == 4
    assert extended_dump["friction_shape"] == "bam_m6"
    assert extended_dump["joint_damping"] == 0.0
    assert extended_dump["joint_frictionloss"] == 0.0


def test_parse_scene_actuator_models_accepts_physics_delay_and_friction_shape() -> None:
    model = SceneActuatorModel.model_validate(
        _parametric_servo_model(
            delay_steps=0,
            delay_physics_steps_range=[3, 6],
            friction_shape="bam_m6",
            joint_damping=0.0,
            joint_frictionloss=0.0,
            friction_stribeck=0.00959,
            friction_stribeck_velocity=0.9465,
            friction_stribeck_alpha=1.522,
            load_friction_motor=0.06851,
            load_friction_external=0.15822,
            load_friction_motor_stribeck=0.12203,
            load_friction_external_stribeck=0.07863,
            load_friction_motor_quad=0.001968,
            load_friction_external_quad=0.000885,
        )
    )
    assert model.delay_physics_steps_range == [3, 6]
    assert model.friction_shape == "bam_m6"
    assert model.friction_stribeck == 0.00959
    assert model.joint_frictionloss == 0.0


def test_dr_delay_steps_range_rejected_on_physics_step_delay_model() -> None:
    scene = TaskScene(
        actuator_models=[
            SceneActuatorModel.model_validate(_parametric_servo_model(delay_steps=0, delay_physics_steps=3))
        ]
    )
    conflicting = _make_task(
        scene=scene,
        randomization=[
            TaskComponentRef(
                name="delay_dr",
                component_type="actuator_dynamics_randomize",
                params={"actuator_model_name": "leg_servos", "delay_steps_range": [1, 3]},
            )
        ],
    )
    res = validate_task_against_model(conflicting, MODEL_STRUCTURE)
    assert res.status == "invalid"
    assert any("physics-step delay" in d.message for d in res.diagnostics)
    assert check_task_capabilities(task_revision_snapshot(conflicting)) is not None

    compatible = _make_task(
        scene=scene,
        randomization=[
            TaskComponentRef(
                name="kp_dr",
                component_type="actuator_dynamics_randomize",
                params={"actuator_model_name": "leg_servos", "kp_scale_range": [0.9, 1.1]},
            )
        ],
    )
    assert validate_task_against_model(compatible, MODEL_STRUCTURE).status == "valid"
    assert check_task_capabilities(task_revision_snapshot(compatible)) is None


def test_dr_delay_steps_range_accepts_list_and_tuple_equally() -> None:
    scene = TaskScene(actuator_models=[SceneActuatorModel.model_validate(_parametric_servo_model())])
    for rng in ([1, 3], (1, 3)):
        task = _make_task(
            scene=scene,
            randomization=[
                TaskComponentRef(
                    name="servo_dr",
                    component_type="actuator_dynamics_randomize",
                    params={"actuator_model_name": "leg_servos", "delay_steps_range": rng},
                )
            ],
        )
        res = validate_task_against_model(task, MODEL_STRUCTURE)
        assert res.status == "valid", (rng, res.diagnostics)
        assert check_task_capabilities(task_revision_snapshot(task)) is None


def test_friction_shape_bam_m6_requires_zero_joint_overrides_in_backend_schema() -> None:
    # Unset overrides (MJCF values kept) are rejected.
    with pytest.raises(ValidationError):
        SceneActuatorModel.model_validate(_parametric_servo_model(friction_shape="bam_m6"))
    # Non-zero joint damping override is rejected.
    with pytest.raises(ValidationError):
        SceneActuatorModel.model_validate(
            _parametric_servo_model(
                friction_shape="bam_m6", joint_damping=0.1, joint_frictionloss=0.0,
                friction_stribeck=0.01, friction_stribeck_velocity=0.5, friction_stribeck_alpha=1.5,
            )
        )
    # Tiny stribeck velocity (float32 underflow) is rejected.
    with pytest.raises(ValidationError):
        SceneActuatorModel.model_validate(
            _parametric_servo_model(
                friction_shape="bam_m6", joint_damping=0.0, joint_frictionloss=0.0,
                friction_stribeck_velocity=1e-50, friction_stribeck_alpha=1.5,
            )
        )


def test_second_legacy_actuator_shape_hash_is_pinned() -> None:
    shape = {
        "name": "leg_servos_v2",
        "target_names_expr": ["hip", "knee"],
        "kind": "parametric_servo",
        "calibration": {
            "stiffness": 25.0,
            "damping": 1.2,
            "effort_limit": 8.0,
            "torque_speed_curve": [[0.0, 8.0], [6.0, 4.0], [10.0, 0.0]],
        },
        "delay_steps_range": [1, 3],
        "backlash": {"half_gap_rad": 0.02},
    }
    scene = TaskScene(actuator_models=[SceneActuatorModel.model_validate(shape)])
    dumped = scene_to_hash_dict(scene)["actuator_models"][0]
    for key in _NEW_OPTIONAL_ACTUATOR_FIELDS:
        assert key not in dumped, key
    assert "friction_shape" not in dumped
    h = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
        scene=scene,
    )
    assert h == "6923ba34131d6ca6195a53755dd0639d1e679914e92f4912942065689b874e75"
