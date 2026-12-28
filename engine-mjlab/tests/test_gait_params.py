"""ORW-81 shared parameter rules (CPU, no torch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_engine_mjlab.gait_params import GAIT_DEFAULTS, check_gait_component

# backend/tests/test_gait_components.py asserts the same cases.
TABLE = json.loads(
    (Path(__file__).resolve().parents[2] / "backend" / "tests" / "fixtures" / "gait_component_cases.json")
    .read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", TABLE["cases"], ids=[c["id"] for c in TABLE["cases"]])
def test_shared_cases(case) -> None:
    problem = check_gait_component(
        case["component_type"],
        case["params"],
        sensors=case.get("sensors", TABLE["scene"]["sensors"]),
        commands=case.get("commands", TABLE["commands"]),
    )
    assert (problem is None) == case["valid"], problem


# Effective values in the Replica runs' params/env.yaml (velocity 2d2a09bd7675; the gate_*
# values from standup_v2 7ec863d77797, the only run that gates).
REPLICA_DEFAULTS = {
    "posture_by_speed": {"walking_threshold": 0.01, "running_threshold": 1.5},
    "feet_air_time": {"threshold_min": 0.125, "threshold_max": 0.3, "command_threshold": 0.01},
    "feet_clearance": {"command_threshold": 0.01},
    "feet_swing_height": {"command_threshold": 0.01},
    "feet_slip": {"command_threshold": 0.01},
    "command_joint_bias": {
        "tau_s": 1.0,
        "gate_height_high": 0.11,
        "gate_tilt_full_deg": 20.0,
        "gate_tilt_zero_deg": 45.0,
    },
    # arrival_damping in standup_v2.
    "body_ang_vel_xy_l2": {"gate_height_high": 0.11, "gate_tilt_full_deg": 20.0, "gate_tilt_zero_deg": 45.0},
}


def test_defaults_match_the_replica_runs() -> None:
    assert GAIT_DEFAULTS == REPLICA_DEFAULTS
