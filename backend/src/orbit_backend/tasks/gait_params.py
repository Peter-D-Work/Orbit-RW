"""Pure parameter rules for the velocity gait rewards and terminations (ORW-81).

This file is kept identical in ``backend/src/orbit_backend/tasks/gait_params.py`` and
``engine-mjlab/src/orbit_engine_mjlab/gait_params.py``;
``backend/tests/fixtures/gait_component_cases.json`` is the shared boundary table.
Entity existence on the model is checked separately by each caller.

Must stay free of ``torch`` / ``mjlab`` / ``warp`` / ``mujoco`` imports.
"""

from __future__ import annotations

import math
import re
from typing import Any

# component_type -> allowed params
GAIT_REWARD_PARAMS: dict[str, frozenset[str]] = {
    "upright_gaussian": frozenset({"body_name", "std"}),
    "posture_by_speed": frozenset(
        {
            "joint_names",
            "command_name",
            "std_standing",
            "std_walking",
            "std_running",
            "walking_threshold",
            "running_threshold",
        }
    ),
    "body_ang_vel_xy_l2": frozenset(
        {"body_name", "gate_height_low", "gate_height_high", "gate_tilt_full_deg", "gate_tilt_zero_deg"}
    ),
    "angular_momentum_l2": frozenset(),
    "joint_pos_limits": frozenset({"joint_names"}),
    "feet_air_time": frozenset({"threshold_min", "threshold_max", "command_name", "command_threshold"}),
    "feet_clearance": frozenset({"target_height", "command_name", "command_threshold"}),
    "feet_swing_height": frozenset({"target_height", "command_name", "command_threshold"}),
    "feet_slip": frozenset({"foot_site_names", "command_name", "command_threshold"}),
    "self_collision": frozenset(),
    "command_joint_pos_tracking": frozenset({"joint_names", "command_name", "std"}),
    "command_joint_bias": frozenset(
        {
            "joint_names",
            "command_name",
            "tau_s",
            "gate_height_low",
            "gate_height_high",
            "gate_tilt_full_deg",
            "gate_tilt_zero_deg",
        }
    ),
}
GAIT_TERMINATION_PARAMS: dict[str, frozenset[str]] = {"nan_state": frozenset()}
GAIT_PARAMS: dict[str, frozenset[str]] = {**GAIT_REWARD_PARAMS, **GAIT_TERMINATION_PARAMS}

REQUIRED_SENSORS: dict[str, tuple[str, ...]] = {
    "angular_momentum_l2": ("angular_momentum",),
    "feet_air_time": ("feet_contact",),
    "feet_clearance": ("foot_height",),
    "feet_swing_height": ("feet_contact", "foot_height"),
    "feet_slip": ("feet_contact",),
    "self_collision": ("self_collision",),
}
_TWIST_COMPONENTS = frozenset(
    {"posture_by_speed", "feet_air_time", "feet_clearance", "feet_swing_height", "feet_slip"}
)
_VECTOR_COMPONENTS = frozenset({"command_joint_pos_tracking", "command_joint_bias"})
_REQUIRED: dict[str, tuple[str, ...]] = {
    "upright_gaussian": ("std",),
    "posture_by_speed": ("joint_names", "std_standing", "std_walking", "std_running"),
    "feet_clearance": ("target_height",),
    "feet_swing_height": ("target_height",),
    "feet_slip": ("foot_site_names",),
    "command_joint_pos_tracking": ("joint_names", "command_name", "std"),
    "command_joint_bias": ("joint_names", "command_name"),
}
# Param defaults: the effective values of the Replica HD1910 runs (velocity; the gate_* values
# come from standup_v2, the only run that gates). Used by the registry and the translator.
GAIT_DEFAULTS: dict[str, dict[str, float]] = {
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
    # Ungated unless gate_height_low is set.
    "body_ang_vel_xy_l2": {
        "gate_height_high": 0.11,
        "gate_tilt_full_deg": 20.0,
        "gate_tilt_zero_deg": 45.0,
    },
}
_MAX = 1.0e6
_MIN_POSITIVE = 1.0e-6
_POSITIVE = frozenset({"std", "tau_s", "target_height"})
_NON_NEGATIVE = frozenset(
    {
        "walking_threshold",
        "running_threshold",
        "threshold_min",
        "threshold_max",
        "command_threshold",
        "gate_height_low",
        "gate_height_high",
        "gate_tilt_full_deg",
        "gate_tilt_zero_deg",
    }
)
_NAME_LISTS = frozenset({"joint_names", "foot_site_names"})
_STRINGS = frozenset({"body_name", "command_name"})
_STD_TABLES = ("std_standing", "std_walking", "std_running")
# Pairs that must satisfy low <= high.
_ORDERED: dict[str, tuple[str, str]] = {
    "posture_by_speed": ("walking_threshold", "running_threshold"),
    "feet_air_time": ("threshold_min", "threshold_max"),
    "command_joint_bias": ("gate_tilt_full_deg", "gate_tilt_zero_deg"),
    "body_ang_vel_xy_l2": ("gate_tilt_full_deg", "gate_tilt_zero_deg"),
}


def _number(value: Any, low: float) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return low <= value <= _MAX  # NaN fails both comparisons; huge ints compare exactly


def _check_value(ctype: str, key: str, value: Any) -> str | None:
    if key in _POSITIVE and not _number(value, _MIN_POSITIVE):
        return f"{key} must be a number in [{_MIN_POSITIVE}, {_MAX}]"
    if key in _NON_NEGATIVE and not _number(value, 0.0):
        return f"{key} must be a number in [0, {_MAX}]"
    if key in _STRINGS and (not isinstance(value, str) or not value):
        return f"{key} must be a non-empty string"
    if key in _NAME_LISTS:
        if ctype == "joint_pos_limits" and value == ["*"]:
            return None
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(item, str) and item and item != "*" for item in value)
            or len(set(value)) != len(value)
        ):
            return f"{key} must be a non-empty list of unique, explicit names"
    if key in _STD_TABLES:
        if not isinstance(value, dict) or not value:
            return f"{key} must be a non-empty object of name pattern to std"
        for pattern, std in value.items():
            try:
                re.compile(pattern)
            except (re.error, TypeError):
                return f"{key} has an invalid regex {pattern!r}"
            if not _number(std, _MIN_POSITIVE):
                return f"{key}[{pattern!r}] must be a number in [{_MIN_POSITIVE}, {_MAX}]"
    return None


def _std_table_problem(table: dict[str, float], joints: list[str]) -> str | None:
    """mjlab needs every joint to match exactly one pattern and every pattern to be used."""
    for joint in joints:
        hits = [pattern for pattern in table if re.fullmatch(pattern, joint)]
        if len(hits) != 1:
            return f"joint {joint!r} must match exactly one pattern (matched {len(hits)})"
    for pattern in table:
        if not any(re.fullmatch(pattern, joint) for joint in joints):
            return f"pattern {pattern!r} matches no joint in joint_names"
    return None


def check_gait_component(
    ctype: str,
    params: Any,
    *,
    sensors: Any,
    commands: list[dict[str, Any]],
) -> tuple[str, str] | None:
    """First problem as ``(target, message)``, or None.

    ``sensors`` is ``scene.sensors``; ``commands`` are the task's command items. A target starting
    with ``scene.`` names a scene field, any other target is relative to the component params.
    """
    if not isinstance(params, dict):
        return "", "params must be an object"
    for key in params:
        if key not in GAIT_PARAMS[ctype]:
            return str(key), f"unknown parameter {key!r}"
    values = {key: value for key, value in params.items() if value is not None}
    for key in _REQUIRED.get(ctype, ()):
        if key not in values:
            return key, f"{key} is required"
    for key, value in values.items():
        problem = _check_value(ctype, key, value)
        if problem is not None:
            return key, problem

    effective = {**GAIT_DEFAULTS.get(ctype, {}), **values}
    if ctype in _ORDERED:
        low_key, high_key = _ORDERED[ctype]
        if effective[low_key] > effective[high_key]:
            return high_key, f"{high_key} must be >= {low_key}"
    if "gate_height_low" in values:
        if values["gate_height_low"] > effective["gate_height_high"]:
            return "gate_height_high", "gate_height_high must be >= gate_height_low"

    sensors = sensors if isinstance(sensors, dict) else {}
    for sensor in REQUIRED_SENSORS.get(ctype, ()):
        if not sensors.get(sensor):
            return f"scene.sensors.{sensor}", f"{ctype} requires scene.sensors.{sensor}"
    if ctype in {"feet_swing_height", "feet_slip"}:
        geoms = sensors["feet_contact"].get("geom_names") or []
        if ctype == "feet_slip":
            sites, field = values["foot_site_names"], "foot_site_names"
        else:
            sites, field = sensors["foot_height"].get("site_names") or [], "scene.sensors.foot_height.site_names"
        if len(sites) != len(geoms):
            return field, "needs one site per feet_contact geom, in the same order"

    by_name = {str(item.get("name") or item.get("component_type")): item for item in commands}
    command_name = values.get("command_name")
    if ctype in _TWIST_COMPONENTS:
        twists = [n for n, item in by_name.items() if item.get("component_type") == "uniform_velocity"]
        if not twists or (command_name is not None and command_name not in twists):
            return "command_name", f"{ctype} requires a uniform_velocity command"
    if ctype in _VECTOR_COMPONENTS:
        command = by_name.get(command_name)
        if command is None or command.get("component_type") != "uniform_vector":
            return "command_name", f"{command_name!r} is not a declared uniform_vector command"
        dimension = (command.get("params") or {}).get("dimension")
        if dimension != len(values["joint_names"]):
            return "joint_names", f"needs {dimension} joints to match command {command_name!r}"
    if ctype == "posture_by_speed":
        for key in _STD_TABLES:
            problem = _std_table_problem(values[key], values["joint_names"])
            if problem is not None:
                return key, problem
    return None


__all__ = [
    "GAIT_DEFAULTS",
    "GAIT_PARAMS",
    "GAIT_REWARD_PARAMS",
    "GAIT_TERMINATION_PARAMS",
    "REQUIRED_SENSORS",
    "check_gait_component",
]
