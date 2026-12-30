"""ORW-83 parameter rules: shared boundary table and the pinned teacher-run defaults (CPU only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from orbit_engine_mjlab import dr_params
from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import (
    parse_actuator_dynamics_randomize,
    parse_scene_actuator_models,
    parse_scene_randomization,
)

_REPO = Path(__file__).resolve().parents[2]
_CASES = json.loads((_REPO / "backend/tests/fixtures/dr_component_cases.json").read_text())


@pytest.mark.parametrize("case", _CASES["events"], ids=lambda c: c["id"])
def test_event_cases(case) -> None:
    assert (dr_params.check_dr_component(case["type"], case["params"]) is None) == case["ok"]


@pytest.mark.parametrize("case", _CASES["pose_range"], ids=lambda c: c["id"])
def test_pose_range_cases(case) -> None:
    assert (dr_params.check_pose_range(case["value"]) is None) == case["ok"]


@pytest.mark.parametrize("case", _CASES["friction_flags"], ids=lambda c: c["id"])
def test_friction_flag_cases(case) -> None:
    assert (dr_params.check_friction_flags(case["params"]) is None) == case["ok"]


@pytest.mark.parametrize("case", _CASES["supply"], ids=lambda c: c["id"])
def test_supply_cases(case) -> None:
    entry = {"kind": "parametric_servo", **case["fields"]}
    assert (dr_params.check_supply_fields(entry, model_count=case["count"]) is None) == case["ok"]


def test_defaults_equal_the_effective_teacher_runs() -> None:
    # params/env.yaml events of microduck_hd1910_velocity and _standup_v2 (identical in both).
    assert dr_params.DR_DEFAULTS == {
        "geom_friction_randomize": {"range": [0.7, 1.3], "operation": "abs", "shared": True, "mode": "startup"},
        "encoder_bias_randomize": {"range": [-0.015, 0.015], "mode": "startup"},
        "body_com_randomize": {"range": [-0.003, 0.003], "mode": "reset"},
        "joint_armature_randomize": {"scale_range": [0.9, 1.1], "mode": "reset"},
        "body_mass_inertia_randomize": {"scale_range": [0.95, 1.05], "mode": "startup"},
    }
    low, high = dr_params.DR_DEFAULTS["body_mass_inertia_randomize"]["scale_range"]
    assert 0.5 * math.log(low) == pytest.approx(-0.02564664719377529, abs=1e-15)
    assert 0.5 * math.log(high) == pytest.approx(0.024395082084716024, abs=1e-15)


def test_backend_copy_is_identical() -> None:
    backend = _REPO / "backend/src/orbit_backend/tasks/dr_params.py"
    assert backend.read_text() == Path(dr_params.__file__).read_text()


def _teacher_task(randomization: dict | None = None) -> dict:
    events = [
        {"name": "reset_base", "component_type": "reset_root_state",
         "params": {"pose_range": {"x": [-0.5, 0.5], "z": [0.12, 0.13], "yaw": [-3.14, 3.14]}}},
        {"name": "push", "component_type": "push_root_velocity", "params": {"velocity_range": {"x": [-0.3, 0.3]}}},
        {"name": "joints", "component_type": "reset_joints", "params": {"position_range": [-0.1, 0.1]}},
    ]
    events += [{"name": ctype, "component_type": ctype, "params": {}} for ctype in dr_params.DR_EVENT_PARAMS]
    return {
        "events": events,
        "randomization": [{"name": "friction", "component_type": "actuator_dynamics_randomize", "params": {}}],
        "scene": {
            "randomization": randomization,
            "actuator_models": [{"supply_voltage_range": [7.4, 8.0], "voltage_sag_gain_range": [0.0, 0.2]}],
        },
    }


@pytest.mark.parametrize("randomization", [None, {}, {"domain_randomization": False}])
def test_evaluation_task_drops_domain_randomization(randomization) -> None:
    task = _teacher_task(randomization)
    original = json.dumps(task)
    nominal = dr_params.nominal_evaluation_task(task)
    assert json.dumps(task) == original  # the training task is not modified
    assert [item["name"] for item in nominal["events"]] == ["reset_base", "push", "joints"]
    assert nominal["events"][1:] == task["events"][1:3]
    assert nominal["randomization"] == task["randomization"]
    pose = nominal["events"][0]["params"]["pose_range"]
    assert pose["x"] == [0.0, 0.0] and pose["yaw"] == [0.0, 0.0]
    assert pose["z"] == pytest.approx([0.125, 0.125])
    model = nominal["scene"]["actuator_models"][0]
    assert model["supply_voltage_range"] == pytest.approx([7.7, 7.7])
    assert model["voltage_sag_gain_range"] == pytest.approx([0.1, 0.1])


def test_evaluation_task_opt_in_and_legacy() -> None:
    opted_in = _teacher_task({"domain_randomization": True})
    assert dr_params.nominal_evaluation_task(opted_in) == opted_in
    legacy = {"events": [{"name": "r", "component_type": "reset_root_state", "params": {}}], "scene": {}}
    assert dr_params.nominal_evaluation_task(legacy) == legacy


@pytest.mark.parametrize(
    "fields",
    [
        {"supply_voltage_range": "high"},
        {"supply_voltage_range": [7.4]},
        {"voltage_sag_gain_range": [0.0, "x"]},
        {"voltage_floor": "low", "voltage_sag_gain_range": [0.0, 0.2]},
    ],
)
def test_malformed_supply_fields_are_spec_rejections(fields) -> None:
    entry = {"name": "servo", "target_names_expr": [".*"], "kind": "parametric_servo",
             "stiffness": 1.0, "damping": 0.1, "effort_limit": 1.0, **fields}
    with pytest.raises(SpecRejected):
        parse_scene_actuator_models({"actuator_models": [entry]}, controlled_joints=["hip"])


@pytest.mark.parametrize(
    "events",
    [
        [("a", "body_com_randomize"), ("a", "body_com_randomize")],
        [("a", "reset_joints"), ("a", "encoder_bias_randomize")],
        [("a", "encoder_bias_randomize"), ("a", "reset_joints")],
    ],
)
def test_duplicate_dr_event_names_are_rejected(events) -> None:
    items = [{"name": name, "component_type": ctype} for name, ctype in events]
    assert dr_params.check_dr_conflicts(items, [], {}) is not None


def test_scene_flag_is_parsed() -> None:
    assert parse_scene_randomization({"randomization": {"domain_randomization": True}}).friction_range is None
    with pytest.raises(SpecRejected):
        parse_scene_randomization({"randomization": {"domain_randomization": 1}})


def test_actuator_dr_friction_flags_parse() -> None:
    spec = parse_actuator_dynamics_randomize(
        {"friction_scale_range": [0.9, 1.1], "friction_shared": True, "scale_viscous": False},
        model_names={"servo"},
        field_name="randomization.x",
    )
    assert (spec.friction_shared, spec.scale_viscous) == (True, False)
    legacy = parse_actuator_dynamics_randomize(
        {"friction_scale_range": [0.9, 1.1]}, model_names={"servo"}, field_name="randomization.x"
    )
    assert (legacy.friction_shared, legacy.scale_viscous) == (False, True)
    with pytest.raises(SpecRejected):
        parse_actuator_dynamics_randomize(
            {"kp_scale_range": [0.9, 1.1], "friction_shared": True},
            model_names={"servo"},
            field_name="randomization.x",
        )


@pytest.mark.parametrize("path", ["evaluate", "export"])
def test_eval_and_export_build_the_env_without_dr(tmp_path: Path, monkeypatch, path: str) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab import evaluate, export_policy, translate
    from test_translate_env_cfg_gpu import _full_floating_task_revision, _smoke_spec

    class Built(Exception):
        pass

    seen = []

    def capture(spec):
        seen.append(spec.task_revision)
        raise Built

    monkeypatch.setattr(translate, "build_env_cfg", capture)
    task = _full_floating_task_revision()
    task["events"] = _teacher_task()["events"]
    smoke = _smoke_spec(tmp_path, task)
    raw = {"checkpoint_path": str(smoke.output_dir / "model_0.pt"), "device": "cpu", "record_video": False}
    with pytest.raises(Built):
        if path == "evaluate":
            evaluate._run_single_evaluation(smoke=smoke, raw=raw, output_dir=smoke.output_dir)
        else:
            export_policy.run_export(smoke=smoke, raw=raw, output_dir=smoke.output_dir)
    assert [item["name"] for item in seen[0]["events"]] == ["reset_base", "push", "joints"]


@pytest.mark.parametrize("disable_dr", [True, False])
def test_fidelity_rollout_task_preparation(monkeypatch, disable_dr: bool) -> None:
    monkeypatch.syspath_prepend(str(_REPO / "scripts/fidelity"))
    rollout = pytest.importorskip("orbit_teacher_rollout")
    prepared = rollout._prepare_task(
        _teacher_task(),
        twist=(0.0, 0.0, 0.0),
        z0=0.125,
        actuator_mode="xml",
        delay_steps=0,
        backlash_half_gap_rad=0.0,
        disable_dr=disable_dr,
        pin_initial_state=True,
    )
    names = [item["name"] for item in prepared["events"]]
    reset = prepared["events"][0]["params"]
    if disable_dr:
        assert names == ["reset_base", "push", "joints"] and "pose_range" not in reset
        assert prepared["randomization"] == []
    else:
        assert set(dr_params.DR_EVENT_PARAMS) <= set(names) and "pose_range" in reset


def test_evaluation_pins_joint_position_runtime_scale_and_keeps_limits() -> None:
    task = {
        "actions": [
            {
                "name": "act",
                "component_type": "joint_position",
                "params": {
                    "scale": 1.0,
                    "runtime_scale_range": [0.88, 1.02],
                    "joint_target_limits": {"ankle": [-1.22, 1.22]},
                },
            }
        ],
        "scene": {"randomization": {"domain_randomization": False}},
    }
    nominal = dr_params.nominal_evaluation_task(task)
    params = nominal["actions"][0]["params"]
    assert params["runtime_scale_range"] == [1.0, 1.0]
    assert params["joint_target_limits"] == {"ankle": [-1.22, 1.22]}
    assert task["actions"][0]["params"]["runtime_scale_range"] == [0.88, 1.02]
    opted = {**task, "scene": {"randomization": {"domain_randomization": True}}}
    assert dr_params.nominal_evaluation_task(opted) == opted
    legacy = {"actions": [{"name": "act", "component_type": "joint_position", "params": {"scale": 1.0}}]}
    assert dr_params.nominal_evaluation_task(legacy) == legacy
