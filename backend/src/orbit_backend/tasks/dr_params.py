"""Pure parameter rules for domain randomization (ORW-83).

This file is kept identical in ``backend/src/orbit_backend/tasks/dr_params.py`` and
``engine-mjlab/src/orbit_engine_mjlab/dr_params.py``;
``backend/tests/fixtures/dr_component_cases.json`` is the shared boundary table.
Entity existence on the model is checked separately by each caller.

Must stay free of ``torch`` / ``mjlab`` / ``warp`` / ``mujoco`` imports.
"""

from __future__ import annotations

import copy
from typing import Any

from .curriculum_params import nominal_commands_and_curricula
from .gait_params import _MAX, _MIN_POSITIVE, _number
from .observation_params import nominal_observations

# component_type -> allowed params (events)
DR_EVENT_PARAMS: dict[str, frozenset[str]] = {
    "geom_friction_randomize": frozenset({"geom_names", "range", "operation", "shared", "mode"}),
    "encoder_bias_randomize": frozenset({"joint_names", "range", "mode"}),
    "body_com_randomize": frozenset({"body_names", "range", "mode"}),
    "joint_armature_randomize": frozenset({"joint_names", "scale_range", "mode"}),
    "body_mass_inertia_randomize": frozenset({"body_names", "scale_range", "mode"}),
}
# Param defaults: the effective values of the Replica HD1910 velocity and standup_v2 runs (both
# runs agree). Entity names are task configuration and have no default, except that the two joint
# events act on every joint when ``joint_names`` is unset.
DR_DEFAULTS: dict[str, dict[str, Any]] = {
    "geom_friction_randomize": {"range": [0.7, 1.3], "operation": "abs", "shared": True, "mode": "startup"},
    "encoder_bias_randomize": {"range": [-0.015, 0.015], "mode": "startup"},
    "body_com_randomize": {"range": [-0.003, 0.003], "mode": "reset"},
    "joint_armature_randomize": {"scale_range": [0.9, 1.1], "mode": "reset"},
    "body_mass_inertia_randomize": {"scale_range": [0.95, 1.05], "mode": "startup"},
}
DR_MODES = ("startup", "reset")
FRICTION_OPERATIONS = ("abs", "scale", "add")

_REQUIRED: dict[str, str] = {
    "geom_friction_randomize": "geom_names",
    "body_com_randomize": "body_names",
    "body_mass_inertia_randomize": "body_names",
}
_NAME_KEYS = frozenset({"geom_names", "joint_names", "body_names"})
# Largest accepted magnitudes: an encoder offset in rad and a CoM offset in m.
_MAX_OFFSET = 1.0

POSE_RANGE_AXES = ("x", "y", "z", "roll", "pitch", "yaw")
_MAX_POSE_OFFSET = 100.0

# Fields of a ``parametric_servo`` actuator model that are sampled once per env at startup.
SUPPLY_FIELDS = ("supply_voltage_range", "voltage_sag_gain_range", "voltage_floor")


def _range_problem(value: Any, key: str, low: float, high: float) -> str | None:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not all(_number(item, low) and item <= high for item in value)
        or value[0] > value[1]
    ):
        return f"{key} must be [low, high] with {low} <= low <= high <= {high}"
    return None


def _value_problem(ctype: str, key: str, value: Any, operation: Any) -> str | None:
    if key in _NAME_KEYS:
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(item, str) and item and item != "*" for item in value)
            or len(set(value)) != len(value)
        ):
            return f"{key} must be a non-empty list of unique, explicit names"
        return None
    if key == "mode":
        return None if value in DR_MODES else f"mode must be one of {list(DR_MODES)}"
    if key == "operation":
        return None if value in FRICTION_OPERATIONS else f"operation must be one of {list(FRICTION_OPERATIONS)}"
    if key == "shared":
        return None if isinstance(value, bool) else "shared must be a boolean"
    if key == "scale_range":
        low = _MIN_POSITIVE if ctype == "body_mass_inertia_randomize" else 0.0
        return _range_problem(value, key, low, _MAX)
    if ctype == "geom_friction_randomize":
        return _range_problem(value, key, -_MAX if operation == "add" else 0.0, _MAX)
    return _range_problem(value, key, -_MAX_OFFSET, _MAX_OFFSET)


def check_dr_component(ctype: str, params: Any) -> tuple[str, str] | None:
    """First problem of a domain randomization event as ``(param, message)``, or None."""
    if not isinstance(params, dict):
        return "", "params must be an object"
    for key in params:
        if key not in DR_EVENT_PARAMS[ctype]:
            return str(key), f"unknown parameter {key!r}"
    values = {key: value for key, value in params.items() if value is not None}
    required = _REQUIRED.get(ctype)
    if required is not None and required not in values:
        return required, f"{required} is required"
    operation = values.get("operation", "abs")
    for key, value in values.items():
        problem = _value_problem(ctype, key, value, operation)
        if problem is not None:
            return key, problem
    # The default range is an absolute friction coefficient.
    if operation != "abs" and "range" not in values and ctype == "geom_friction_randomize":
        return "range", f"range is required with operation {operation!r}"
    return None


def check_pose_range(value: Any) -> tuple[str, str] | None:
    """``reset_root_state.pose_range``: offsets added to the default root pose."""
    if value is None:
        return None
    if not isinstance(value, dict):
        return "pose_range", "pose_range must be an object of axis to [low, high]"
    for axis, pair in value.items():
        if axis not in POSE_RANGE_AXES:
            return "pose_range", f"unknown pose_range axis {axis!r}"
        problem = _range_problem(pair, f"pose_range.{axis}", -_MAX_POSE_OFFSET, _MAX_POSE_OFFSET)
        if problem is not None:
            return "pose_range", problem
    return None


def check_friction_flags(params: dict[str, Any]) -> tuple[str, str] | None:
    """``friction_shared`` / ``scale_viscous`` of ``actuator_dynamics_randomize``."""
    for key in ("friction_shared", "scale_viscous"):
        value = params.get(key)
        if value is None:
            continue
        if not isinstance(value, bool):
            return key, f"{key} must be a boolean"
        if params.get("friction_scale_range") is None:
            return key, f"{key} requires friction_scale_range"
    return None


def check_supply_fields(entry: dict[str, Any], *, model_count: int) -> tuple[str, str] | None:
    """Startup-sampled supply voltage and whole-robot sag of one actuator model."""
    values = {key: entry.get(key) for key in SUPPLY_FIELDS if entry.get(key) is not None}
    if not values:
        return None
    first = next(iter(values))
    if entry.get("kind") != "parametric_servo":
        return first, f"{first} is only supported for actuator kind 'parametric_servo'"
    if "supply_voltage_range" in values:
        problem = _range_problem(values["supply_voltage_range"], "supply_voltage_range", _MIN_POSITIVE, _MAX)
        if problem is not None:
            return "supply_voltage_range", problem
    if "voltage_sag_gain_range" in values:
        problem = _range_problem(values["voltage_sag_gain_range"], "voltage_sag_gain_range", 0.0, _MAX)
        if problem is not None:
            return "voltage_sag_gain_range", problem
        calibration = entry.get("calibration")
        resistance = entry.get("voltage_sag_resistance")
        if resistance is None and isinstance(calibration, dict):
            resistance = calibration.get("voltage_sag_resistance")
        if resistance:
            return (
                "voltage_sag_gain_range",
                "voltage_sag_gain_range (whole-robot sag) cannot be combined with voltage_sag_resistance",
            )
        if model_count > 1:
            return (
                "voltage_sag_gain_range",
                "voltage_sag_gain_range sums the torque of one actuator model, "
                "so it must be the scene's only actuator model",
            )
    if "voltage_floor" in values:
        if "voltage_sag_gain_range" not in values:
            return "voltage_floor", "voltage_floor requires voltage_sag_gain_range"
        if not _number(values["voltage_floor"], _MIN_POSITIVE):
            return "voltage_floor", f"voltage_floor must be a number in [{_MIN_POSITIVE}, {_MAX}]"
    return None


def check_dr_conflicts(events: Any, randomization: Any, scene: Any) -> tuple[str, str] | None:
    """Combinations where one setting would silently overwrite another, as ``(target, message)``.

    ``events`` / ``randomization`` are the task's component items and ``scene`` its scene, all as
    plain dicts.
    """
    scene = scene if isinstance(scene, dict) else {}
    scene_rand = scene.get("randomization") or {}
    models = [item for item in scene.get("actuator_models") or [] if isinstance(item, dict)]
    seen: dict[str, bool] = {}  # event name -> some event of that name is a DR event
    for item in events or []:
        ctype = item.get("component_type")
        name = str(item.get("name") or ctype)
        is_dr = ctype in DR_EVENT_PARAMS
        if name in seen and (is_dr or seen[name]):
            return (
                f"events.{name}",
                f"duplicate event name {name!r}: one domain randomization event would overwrite the other",
            )
        seen[name] = seen.get(name, False) or is_dr
        if ctype == "geom_friction_randomize" and scene_rand.get("friction_range") is not None:
            return (
                "scene.randomization.friction_range",
                "friction_range rewrites every geom on each reset and cannot be combined "
                "with geom_friction_randomize",
            )
        pose_range = (item.get("params") or {}).get("pose_range")
        if (
            ctype == "reset_root_state"
            and scene_rand.get("robot_xy_range") is not None
            and isinstance(pose_range, dict)
            and {"x", "y"} & set(pose_range)
        ):
            return (
                "scene.randomization.robot_xy_range",
                "robot_xy_range cannot be combined with reset_root_state.pose_range x/y",
            )
    for item in randomization or []:
        params = item.get("params") or {}
        if item.get("component_type") != "actuator_dynamics_randomize" or params.get("voltage_range") is None:
            continue
        target = params.get("actuator_model_name")
        if any(
            model.get("supply_voltage_range") is not None and target in (None, model.get("name"))
            for model in models
        ):
            return (
                "actuator_dynamics_randomize.voltage_range",
                "voltage_range (sampled each reset) cannot be combined with the startup "
                "supply_voltage_range of the targeted actuator model",
            )
    return None


def _midpoint(pair: Any) -> list[float]:
    value = (pair[0] + pair[1]) / 2.0
    return [value, value]


def nominal_evaluation_task(task: dict[str, Any]) -> dict[str, Any]:
    """The task as evaluation and export run it: ORW-83 domain randomization switched off.

    Observations are cleaned too, under their own flag (``observation_params.nominal_observations``),
    and ORW-84 command mix and curricula are always off (``curriculum_params``).

    The DR events are removed (model values, no encoder bias), and ``reset_root_state.pose_range``,
    ``supply_voltage_range`` and ``voltage_sag_gain_range`` collapse to their midpoints, which
    keeps the nominal spawn height and supply model. ``joint_position.runtime_scale_range`` is
    pinned to ``[1.0, 1.0]`` so evaluation/export apply the action scale exactly once; the
    hardware ``joint_target_limits`` stay active. ``scene.randomization.domain_randomization:
    true`` keeps the task unchanged. Everything else (pushes, reset jitter,
    ``task.randomization``) is untouched, and malformed values are left for the validators to
    reject.
    """
    task = nominal_commands_and_curricula(nominal_observations(task))
    scene = task.get("scene")
    randomization = scene.get("randomization") if isinstance(scene, dict) else None
    if isinstance(randomization, dict) and randomization.get("domain_randomization") is True:
        return task
    nominal = copy.deepcopy(task)
    actions = nominal.get("actions")
    for item in actions if isinstance(actions, list) else []:
        params = item.get("params") if isinstance(item, dict) else None
        if (
            isinstance(item, dict)
            and item.get("component_type") == "joint_position"
            and isinstance(params, dict)
            and params.get("runtime_scale_range") is not None
        ):
            params["runtime_scale_range"] = [1.0, 1.0]
    events = nominal.get("events")
    if isinstance(events, list):
        kept = []
        for item in events:
            ctype = item.get("component_type") if isinstance(item, dict) else None
            if ctype in DR_EVENT_PARAMS:
                continue
            params = item.get("params") if ctype == "reset_root_state" else None
            if isinstance(params, dict) and params.get("pose_range") is not None:
                if check_pose_range(params["pose_range"]) is None:
                    params["pose_range"] = {axis: _midpoint(pair) for axis, pair in params["pose_range"].items()}
            kept.append(item)
        nominal["events"] = kept
    scene = nominal.get("scene")
    models = scene.get("actuator_models") if isinstance(scene, dict) else None
    for entry in models if isinstance(models, list) else []:
        for key, low in (("supply_voltage_range", _MIN_POSITIVE), ("voltage_sag_gain_range", 0.0)):
            value = entry.get(key) if isinstance(entry, dict) else None
            if value is not None and _range_problem(value, key, low, _MAX) is None:
                entry[key] = _midpoint(value)
    return nominal


__all__ = [
    "DR_DEFAULTS",
    "DR_EVENT_PARAMS",
    "DR_MODES",
    "FRICTION_OPERATIONS",
    "POSE_RANGE_AXES",
    "SUPPLY_FIELDS",
    "check_dr_component",
    "check_dr_conflicts",
    "check_friction_flags",
    "check_pose_range",
    "check_supply_fields",
    "nominal_evaluation_task",
]
