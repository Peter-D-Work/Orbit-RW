"""ORW-82 shared parameter rules (CPU, no torch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_engine_mjlab.pose_params import POSE_DEFAULTS, check_pose_component

# backend/tests/test_pose_components.py asserts the same cases.
TABLE = json.loads(
    (Path(__file__).resolve().parents[2] / "backend" / "tests" / "fixtures" / "pose_component_cases.json")
    .read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", TABLE["cases"], ids=[c["id"] for c in TABLE["cases"]])
def test_shared_cases(case) -> None:
    problem = check_pose_component(
        case["component_type"], case["params"], sensors=None, commands=TABLE["commands"]
    )
    assert (problem is None) == case["valid"], problem


# Effective values in params/env.yaml of the Replica run standup_v2 7ec863d77797
# (pose_stand_legs, upright_sharp, standing_composite, body_pose_tracking). The run's axis_weights
# are (0, 0, 1, 1, 1, 0) over (x, y, z, roll, pitch, yaw).
REPLICA_DEFAULTS = {
    "joint_target_gaussian": {"std": 0.5},
    "upright_cos_gaussian": {"std": 0.3},
    "standing_composite": {"upright_std": 0.4, "pose_std": 0.4},
    "body_pose_command_tracking": {"angle_std": 0.08726646259971647, "axis_weights": [1.0, 1.0, 1.0]},
}


def test_defaults_match_the_replica_run() -> None:
    assert POSE_DEFAULTS == REPLICA_DEFAULTS
