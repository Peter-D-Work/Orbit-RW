"""CPU-only tests for pure actuator dynamics parsing in translate_checks (PET-149)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import (
    MAX_ACTUATOR_BACKLASH_RAD,
    MAX_ACTUATOR_DELAY_PHYSICS_STEPS,
    MAX_ACTUATOR_DELAY_STEPS,
    parse_actuator_dynamics_randomize,
    parse_scene_actuator_models,
)

ACTUATOR_MODEL_CASES: list[dict[str, Any]] = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "backend"
        / "tests"
        / "fixtures"
        / "actuator_model_cases.json"
    ).read_text(encoding="utf-8")
)


def _servo_entry(**overrides):
    base = {
        "name": "servo_group",
        "target_names_expr": ["hip", "knee"],
        "kind": "parametric_servo",
        "stiffness": 20.0,
        "damping": 1.0,
        "effort_limit": 6.0,
        "velocity_limit": 8.0,
        "nominal_voltage": 12.0,
        "voltage_sag_resistance": 0.2,
        "delay_steps": 3,
    }
    base.update(overrides)
    return base


def test_parse_scene_actuator_models_none_preserves_legacy_path() -> None:
    assert parse_scene_actuator_models({}, controlled_joints=["hip", "knee"]) is None
    assert parse_scene_actuator_models({"actuator_models": None}, controlled_joints=["hip", "knee"]) is None


def test_parse_scene_actuator_models_valid_parametric_and_calibration() -> None:
    scene = {
        "actuator_models": [
            {
                "name": "hip_servo",
                "target_names_expr": ["hip"],
                "kind": "parametric_servo",
                "calibration": {
                    "stiffness": 25.0,
                    "damping": 1.2,
                    "effort_limit": 5.0,
                    "torque_speed_curve": [[0.0, 5.0], [5.0, 2.5], [10.0, 0.0]],
                },
                "delay_steps": 2,
            },
            {
                "name": "knee_dc",
                "target_names_expr": ["knee"],
                "kind": "dc_motor",
                "stiffness": 18.0,
                "damping": 0.9,
                "effort_limit": 4.0,
                "saturation_effort": 6.0,
                "velocity_limit": 12.0,
                "delay_steps_range": [1, 4],
            },
        ]
    }
    parsed = parse_scene_actuator_models(scene, controlled_joints=["hip", "knee"])
    assert parsed is not None
    assert len(parsed) == 2
    assert parsed[0].matched_joints == ("hip",)
    assert parsed[0].torque_speed_curve == ((0.0, 5.0), (5.0, 2.5), (10.0, 0.0))
    assert parsed[1].delay_steps_range == (1, 4)


@pytest.mark.parametrize(
    "bad_entry",
    [
        _servo_entry(voltage_sag_resistance=-0.5),
        _servo_entry(effort_limit=0.0),
        _servo_entry(stiffness=float("nan")),
        _servo_entry(delay_steps=MAX_ACTUATOR_DELAY_STEPS + 1),
        _servo_entry(delay_steps=-1),
        _servo_entry(target_names_expr=["missing_joint"]),
        _servo_entry(backlash=0.01),
        _servo_entry(backlash={"half_gap_rad": -0.01}),
        _servo_entry(backlash={"half_gap_rad": MAX_ACTUATOR_BACKLASH_RAD + 0.01}),
        _servo_entry(backlash={"half_gap_rad": float("nan")}),
        _servo_entry(backlash={"half_gap_rad": float("inf")}),
        _servo_entry(backlash={"half_gap_rad": True}),
        _servo_entry(backlash={"mode": "unknown"}),
        _servo_entry(backlash={"unknown_field": 0.01}),
        _servo_entry(backlash={"half_gap_range": [0.05, 0.01]}),
        _servo_entry(backlash={"half_gap_range": [-0.01, 0.05]}),
        _servo_entry(backlash={"half_gap_range": [0.0, MAX_ACTUATOR_BACKLASH_RAD + 0.01]}),
        _servo_entry(backlash={"half_gap_range": [0.01]}),
        _servo_entry(backlash={"half_gap_rad": 0.2, "half_gap_range": [0.0, 0.1]}),
        _servo_entry(backlash={"half_gap_by_joint": {}}),
        _servo_entry(backlash={"half_gap_by_joint": {"missing_joint": 0.01}}),
        _servo_entry(backlash={"half_gap_by_joint": {"hip": -0.01}}),
        _servo_entry(backlash={"half_gap_by_joint": {"hip": MAX_ACTUATOR_BACKLASH_RAD + 0.01}}),
        _servo_entry(backlash={"half_gap_rad": False}),
        _servo_entry(backlash={"half_gap_rad": "0.02"}),
        _servo_entry(backlash={"half_gap_range": [False, 0.05]}),
        _servo_entry(backlash={"half_gap_range": ["0.0", 0.05]}),
        _servo_entry(backlash={"half_gap_by_joint": {"hip": False}}),
        _servo_entry(backlash={"half_gap_by_joint": {"hip": "0.02"}}),
        _servo_entry(backlash={"half_gap_by_joint": {"hip": 0.01}, "half_gap_range": [0.0, 0.05]}),
        _servo_entry(torque_speed_curve=[[2.0, 5.0], [1.0, 2.0]]),
    ],
)
def test_parse_scene_actuator_models_rejects_invalid(bad_entry: dict) -> None:
    with pytest.raises(SpecRejected):
        parse_scene_actuator_models({"actuator_models": [bad_entry]}, controlled_joints=["hip", "knee"])


def test_parse_scene_actuator_models_accepts_backlash_alone_and_with_delay() -> None:
    scene = {
        "actuator_models": [
            {
                "name": "hip_xml",
                "target_names_expr": ["hip"],
                "kind": "xml",
                "backlash": {"half_gap_rad": 0.03},
            },
            _servo_entry(
                name="knee_servo",
                target_names_expr=["knee"],
                delay_steps=3,
                backlash={
                    "mode": "deadband_hysteresis",
                    "half_gap_rad": 0.02,
                    "half_gap_by_joint": {"knee": 0.04},
                },
            ),
        ]
    }
    parsed = parse_scene_actuator_models(scene, controlled_joints=["hip", "knee"])
    assert parsed is not None
    assert parsed[0].backlash is not None
    assert parsed[0].backlash.half_gap_rad == 0.03
    assert parsed[0].backlash.half_gap_range is None
    assert parsed[1].delay_steps == 3
    assert parsed[1].backlash is not None
    assert parsed[1].backlash.half_gap_range is None
    assert parsed[1].backlash.half_gap_by_joint == (("knee", 0.04),)


def test_parse_scene_actuator_models_rejects_overlap_and_uncovered() -> None:
    with pytest.raises(SpecRejected):
        parse_scene_actuator_models(
            {
                "actuator_models": [
                    _servo_entry(name="a", target_names_expr=["hip", "knee"]),
                    _servo_entry(name="b", target_names_expr=["knee"]),
                ]
            },
            controlled_joints=["hip", "knee"],
        )
    with pytest.raises(SpecRejected):
        parse_scene_actuator_models(
            {"actuator_models": [_servo_entry(name="a", target_names_expr=["hip"])]},
            controlled_joints=["hip", "knee"],
        )


def test_parse_actuator_dynamics_randomize_valid_and_invalid() -> None:
    spec = parse_actuator_dynamics_randomize(
        {
            "actuator_model_name": "servo_group",
            "kp_scale_range": [0.8, 1.2],
            "kd_scale_range": [0.5, 1.5],
            "voltage_range": [9.0, 12.6],
            "friction_scale_range": [0.5, 2.0],
            "delay_steps_range": [0, 5],
            "half_gap_range": [0.0, 0.04],
        },
        model_names=frozenset({"servo_group"}),
        field_name="randomization.dr",
    )
    assert spec.delay_steps_range == (0, 5)
    assert spec.half_gap_range == (0.0, 0.04)

    for bad_params in (
        {},
        {"actuator_model_name": "missing", "kp_scale_range": [0.8, 1.2]},
        {"kp_scale_range": [0.0, 1.2]},
        {"voltage_range": [-1.0, 12.0]},
        {"delay_steps_range": [3, 1]},
        {"delay_steps_range": [0, MAX_ACTUATOR_DELAY_STEPS + 1]},
        {"half_gap_range": [0.05, 0.01]},
        {"half_gap_range": [-0.01, 0.05]},
        {"half_gap_range": [0.0, MAX_ACTUATOR_BACKLASH_RAD + 0.01]},
        {"half_gap_range": [0.0, float("inf")]},
        {"half_gap_range": [0.01]},
        {"unknown_range_key": [0.0, 0.1]},
    ):
        with pytest.raises(SpecRejected):
            parse_actuator_dynamics_randomize(
                bad_params,
                model_names=frozenset({"servo_group"}),
                field_name="randomization.dr",
            )


@pytest.mark.parametrize("case", ACTUATOR_MODEL_CASES, ids=[c["id"] for c in ACTUATOR_MODEL_CASES])
def test_translator_actuator_model_validator_matches_shared_fixture(case: dict[str, Any]) -> None:
    scene = {"actuator_models": [case["model"]]}
    if case["valid"]:
        parsed = parse_scene_actuator_models(scene, controlled_joints=["hip", "knee"])
        assert parsed is not None and len(parsed) == 1
        return
    with pytest.raises(SpecRejected) as excinfo:
        parse_scene_actuator_models(scene, controlled_joints=["hip", "knee"])
    assert excinfo.value.target and excinfo.value.code == "UNSUPPORTED_BY_ENGINE"


def test_parse_physics_step_delay_and_extended_friction_fields() -> None:
    parsed = parse_scene_actuator_models(
        {
            "actuator_models": [
                _servo_entry(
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
            ]
        },
        controlled_joints=["hip", "knee"],
    )
    assert parsed is not None
    model = parsed[0]
    assert model.delay_steps == 0
    assert model.delay_physics_steps is None
    assert model.delay_physics_steps_range == (3, 6)
    assert model.friction_shape == "bam_m6"
    assert model.joint_damping == 0.0
    assert model.joint_frictionloss == 0.0
    assert model.friction_stribeck == 0.00959
    assert model.friction_stribeck_velocity == 0.9465
    assert model.friction_stribeck_alpha == 1.522
    assert model.load_friction_motor == 0.06851
    assert model.load_friction_external == 0.15822
    assert model.load_friction_motor_stribeck == 0.12203
    assert model.load_friction_external_stribeck == 0.07863
    assert model.load_friction_motor_quad == 0.001968
    assert model.load_friction_external_quad == 0.000885


def test_parse_physics_delay_boundaries_and_conflicts() -> None:
    parsed = parse_scene_actuator_models(
        {"actuator_models": [_servo_entry(delay_steps=0, delay_physics_steps=MAX_ACTUATOR_DELAY_PHYSICS_STEPS)]},
        controlled_joints=["hip", "knee"],
    )
    assert parsed is not None and parsed[0].delay_physics_steps == MAX_ACTUATOR_DELAY_PHYSICS_STEPS
    with pytest.raises(SpecRejected):
        parse_scene_actuator_models(
            {
                "actuator_models": [
                    _servo_entry(delay_steps=1, delay_physics_steps=2),
                ]
            },
            controlled_joints=["hip", "knee"],
        )


def test_parse_friction_shape_gating_and_min_stribeck_velocity() -> None:
    parsed = parse_scene_actuator_models(
        {
            "actuator_models": [
                _servo_entry(friction_shape="tanh"),
            ]
        },
        controlled_joints=["hip", "knee"],
    )
    assert parsed is not None and parsed[0].friction_shape == "tanh"
    for bad in (
        {"friction_shape": "unknown"},
        {"friction_shape": True},
        {"friction_stribeck": 0.01, "friction_stribeck_velocity": 0.5, "friction_stribeck_alpha": 1.5},
        {
            "friction_shape": "tanh",
            "friction_stribeck": 0.01,
            "friction_stribeck_velocity": 0.5,
            "friction_stribeck_alpha": 1.5,
        },
        {"friction_shape": "bam_m6"},
        {
            "friction_shape": "bam_m6",
            "joint_damping": 0.0,
            "joint_frictionloss": 0.0,
            "friction_stribeck_velocity": 0.0009,
            "friction_stribeck_alpha": 1.5,
        },
        {
            "friction_shape": "bam_m6",
            "joint_damping": 0.0,
            "joint_frictionloss": 0.0,
            "friction_stribeck_velocity": 0.5,
        },
        {
            "friction_shape": "bam_m6",
            "joint_damping": 0.1,
            "joint_frictionloss": 0.0,
            "friction_stribeck_velocity": 0.5,
            "friction_stribeck_alpha": 1.5,
        },
    ):
        with pytest.raises(SpecRejected):
            parse_scene_actuator_models(
                {"actuator_models": [_servo_entry(**bad)]},
                controlled_joints=["hip", "knee"],
            )
