"""Pure parameter rules for the recovery and pose rewards (ORW-82).

This file is kept identical in ``backend/src/orbit_backend/tasks/pose_params.py`` and
``engine-mjlab/src/orbit_engine_mjlab/pose_params.py``;
``backend/tests/fixtures/pose_component_cases.json`` is the shared boundary table.
Entity existence on the model is checked separately by each caller.

Must stay free of ``torch`` / ``mjlab`` / ``warp`` / ``mujoco`` imports.
"""

from __future__ import annotations

import math
from typing import Any

from .gait_params import _MAX, _MIN_POSITIVE, _number

# component_type -> allowed params
POSE_REWARD_PARAMS: dict[str, frozenset[str]] = {
    "joint_target_gaussian": frozenset({"joint_names", "std", "target_overrides"}),
    "joint_target_l1": frozenset({"joint_names", "target_overrides"}),
    "base_height_gaussian": frozenset({"body_name", "target_height", "std"}),
    "base_height_l1": frozenset({"body_name", "target_height"}),
    "base_vertical_accel_l1": frozenset({"body_name"}),
    "upright_cos": frozenset({"body_name"}),
    "upright_cos_gaussian": frozenset({"body_name", "std", "gate_height_low", "gate_height_high"}),
    "standing_composite": frozenset(
        {
            "body_name",
            "target_height",
            "height_std",
            "upright_std",
            "pose_std",
            "joint_names",
            "target_overrides",
        }
    ),
    "body_pose_command_tracking": frozenset(
        {"body_name", "command_name", "nominal_height", "z_std", "angle_std", "axis_weights"}
    ),
    "joint_torque_rate_l2": frozenset(),
}
# Param defaults: the effective values of the Replica HD1910 standup_v2 run. Heights and height
# widths depend on the robot's size, so they have no default. ``axis_weights`` is (z, roll, pitch);
# the run's x, y and yaw weights are 0.
POSE_DEFAULTS: dict[str, dict[str, Any]] = {
    "joint_target_gaussian": {"std": 0.5},
    "upright_cos_gaussian": {"std": 0.3},
    "standing_composite": {"upright_std": 0.4, "pose_std": 0.4},
    "body_pose_command_tracking": {"angle_std": math.radians(5.0), "axis_weights": [1.0, 1.0, 1.0]},
}
# Command layout of body_pose_command_tracking: (dx, dy, dz, roll, pitch, yaw).
BODY_POSE_DIMENSION = 6

_REQUIRED: dict[str, tuple[str, ...]] = {
    "joint_target_gaussian": ("joint_names",),
    "joint_target_l1": ("joint_names",),
    "base_height_gaussian": ("target_height", "std"),
    "base_height_l1": ("target_height",),
    "standing_composite": ("target_height", "height_std", "joint_names"),
    "body_pose_command_tracking": ("command_name", "nominal_height", "z_std"),
}
_POSITIVE = frozenset({"std", "height_std", "upright_std", "pose_std", "z_std", "angle_std"})
_NON_NEGATIVE = frozenset({"target_height", "nominal_height", "gate_height_low", "gate_height_high"})
_STRINGS = frozenset({"body_name", "command_name"})


def _check_value(key: str, value: Any) -> str | None:
    if key in _POSITIVE and not _number(value, _MIN_POSITIVE):
        return f"{key} must be a number in [{_MIN_POSITIVE}, {_MAX}]"
    if key in _NON_NEGATIVE and not _number(value, 0.0):
        return f"{key} must be a number in [0, {_MAX}]"
    if key in _STRINGS and (not isinstance(value, str) or not value):
        return f"{key} must be a non-empty string"
    if key == "joint_names" and (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item and item != "*" for item in value)
        or len(set(value)) != len(value)
    ):
        return f"{key} must be a non-empty list of unique, explicit names"
    if key == "target_overrides" and (
        not isinstance(value, dict) or not all(_number(angle, -_MAX) for angle in value.values())
    ):
        return f"{key} must be an object of joint name to angle (rad)"
    if key == "axis_weights" and (
        not isinstance(value, list)
        or len(value) != 3
        or not all(_number(weight, 0.0) for weight in value)
        or sum(value) < _MIN_POSITIVE
    ):
        return f"{key} must be three non-negative weights (z, roll, pitch) with a positive sum"
    return None


def check_pose_component(
    ctype: str,
    params: Any,
    *,
    sensors: Any,
    commands: list[dict[str, Any]],
) -> tuple[str, str] | None:
    """First problem as ``(target, message)``, or None; same signature as ``check_gait_component``."""
    del sensors  # no term here reads a scene sensor
    if not isinstance(params, dict):
        return "", "params must be an object"
    for key in params:
        if key not in POSE_REWARD_PARAMS[ctype]:
            return str(key), f"unknown parameter {key!r}"
    values = {key: value for key, value in params.items() if value is not None}
    for key in _REQUIRED.get(ctype, ()):
        if key not in values:
            return key, f"{key} is required"
    for key, value in values.items():
        problem = _check_value(key, value)
        if problem is not None:
            return key, problem

    unknown = sorted(set(values.get("target_overrides", {})) - set(values.get("joint_names", ())))
    if unknown:
        return "target_overrides", f"joints not in joint_names: {unknown}"
    if ctype == "upright_cos_gaussian":
        low, high = values.get("gate_height_low"), values.get("gate_height_high")
        if (low is None) != (high is None):
            return "gate_height_low", "set both gate_height_low and gate_height_high, or neither"
        if low is not None and low > high:
            return "gate_height_high", "gate_height_high must be >= gate_height_low"
    if ctype == "body_pose_command_tracking":
        name = values["command_name"]
        command = next(
            (c for c in commands if str(c.get("name") or c.get("component_type")) == name), None
        )
        if command is None or command.get("component_type") != "uniform_vector":
            return "command_name", f"{name!r} is not a declared uniform_vector command"
        if (command.get("params") or {}).get("dimension") != BODY_POSE_DIMENSION:
            return "command_name", f"command {name!r} must have dimension {BODY_POSE_DIMENSION}"
    return None


__all__ = [
    "BODY_POSE_DIMENSION",
    "POSE_DEFAULTS",
    "POSE_REWARD_PARAMS",
    "check_pose_component",
]
