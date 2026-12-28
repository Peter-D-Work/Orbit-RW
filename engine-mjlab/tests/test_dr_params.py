"""ORW-83 parameter rules: shared boundary table and the pinned teacher-run defaults (CPU only)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from orbit_engine_mjlab import dr_params
from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import parse_actuator_dynamics_randomize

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
