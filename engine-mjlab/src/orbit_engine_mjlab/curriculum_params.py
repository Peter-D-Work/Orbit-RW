"""ORW-84 rules: command mix params and stepwise curricula.

``backend/src/orbit_backend/tasks/curriculum_params.py`` and
``engine-mjlab/src/orbit_engine_mjlab/curriculum_params.py`` are identical (a backend test
enforces this), so the control-plane validators and the translator accept and reject the same
configurations. Must stay free of ``torch`` / ``mjlab`` / ``warp`` / ``mujoco`` imports.

Stage ``iteration`` values are PPO iterations; the threshold in env steps
(``common_step_counter``) is ``iteration * num_steps_per_env``. A stage applies from its threshold
on (``boundary: "at"``, ``>=``) or only after it (``boundary: "after"``, ``>``). Before any stage
applies, the first stage's value is used.
"""

from __future__ import annotations

import copy
import math
from typing import Any

# Optional uniform_velocity params beyond the ranges and heading flag. Unset ones are not passed
# to the engine, so the engine defaults stay.
VELOCITY_FRACTION_PARAMS: tuple[str, ...] = (
    "rel_standing_envs",
    "rel_forward_envs",
    "rel_heading_envs",
    "rel_turn_in_place_envs",
    "turn_in_place_min_fraction",
)
VELOCITY_MIX_PARAMS: tuple[str, ...] = (
    "resampling_time_range",
    *VELOCITY_FRACTION_PARAMS,
    "heading_control_stiffness",
)
CURRICULUM_TYPES: tuple[str, ...] = ("reward_weight_stage_curriculum", "command_param_curriculum")
BOUNDARIES: tuple[str, ...] = ("at", "after")
# command_param_curriculum parameter -> command component type it applies to
COMMAND_PARAMETERS: dict[str, str] = {"rel_standing_envs": "uniform_velocity", "ranges": "uniform_vector"}
# event_param_curriculum parameters of domain-randomization events; removed by evaluation/export.
DR_EVENT_CURRICULUM_PARAMETERS: tuple[str, ...] = ("range", "kp_scale_range", "friction_scale_range")

_MAX_STAGES = 64
_MAX_ITERATION = 10**9
_MAX = 1e6


def _num(value: Any, low: float, high: float) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and low <= value <= high
        and math.isfinite(value)
    )


def check_command_params(component_type: str, params: Any) -> tuple[str, str] | None:
    """``(param, message)`` for the first problem of the ORW-84 command params, else ``None``."""
    if not isinstance(params, dict):
        return "", "params must be an object"
    if component_type == "uniform_vector":
        prob = params.get("zero_command_prob")
        if prob is not None and not _num(prob, 0.0, 1.0):
            return "zero_command_prob", "zero_command_prob must be a number in [0, 1]"
        return None
    for name in VELOCITY_FRACTION_PARAMS:
        value = params.get(name)
        if value is not None and not _num(value, 0.0, 1.0):
            return name, f"{name} must be a number in [0, 1]"
    stiffness = params.get("heading_control_stiffness")
    if stiffness is not None and not _num(stiffness, 0.0, _MAX):
        return "heading_control_stiffness", "heading_control_stiffness must be a non-negative number"
    times = params.get("resampling_time_range")
    if times is not None and not (
        isinstance(times, (list, tuple))
        and len(times) == 2
        and all(_num(t, 0.0, _MAX) for t in times)
        and 0.0 < times[0] <= times[1]
    ):
        return "resampling_time_range", "resampling_time_range must be [low, high] with 0 < low <= high"
    if params.get("turn_in_place_min_fraction") is not None and not params.get("rel_turn_in_place_envs"):
        return "turn_in_place_min_fraction", "turn_in_place_min_fraction requires rel_turn_in_place_envs > 0"
    return None


def _check_ranges(value: Any, dimension: Any) -> str | None:
    if not isinstance(value, dict) or set(value) != {"low", "high"}:
        return "ranges stage value must be {low: [...], high: [...]}"
    low, high = value["low"], value["high"]
    for bound in (low, high):
        if not isinstance(bound, list) or len(bound) != dimension or not all(_num(v, -_MAX, _MAX) for v in bound):
            return f"low and high must each be a list of {dimension} finite numbers"
    if any(lo > hi for lo, hi in zip(low, high)):
        return "low must be <= high in every component"
    return None


def check_curriculum_component(
    component_type: str,
    params: Any,
    *,
    commands: list[dict[str, Any]] | None = None,
    reward_names: set[str] | frozenset[str] | None = None,
) -> tuple[str, str] | None:
    """``(param path, message)`` for the first problem, else ``None``.

    ``commands`` are the task's command items; ``None`` for either argument skips that
    reference check.
    """
    if not isinstance(params, dict):
        return "", "params must be an object"
    is_reward = component_type == "reward_weight_stage_curriculum"
    allowed = {"target_name", "stages", "boundary"} if is_reward else {"command_name", "parameter", "stages", "boundary"}
    for key in params:
        if key not in allowed:
            return str(key), f"unknown parameter {key!r}"
    if params.get("boundary") is not None and params["boundary"] not in BOUNDARIES:
        return "boundary", f"boundary must be one of {list(BOUNDARIES)}"

    dimension: Any = None
    parameter: Any = None
    if is_reward:
        target = params.get("target_name")
        if not isinstance(target, str) or not target.strip():
            return "target_name", "target_name must be a non-empty string"
        if reward_names is not None and target not in reward_names:
            return "target_name", f"{target!r} does not match any reward in task.rewards"
    else:
        name = params.get("command_name")
        if not isinstance(name, str) or not name.strip():
            return "command_name", "command_name must be a non-empty string"
        parameter = params.get("parameter")
        if not isinstance(parameter, str) or parameter not in COMMAND_PARAMETERS:
            return "parameter", f"parameter must be one of {sorted(COMMAND_PARAMETERS)}"
        if commands is not None:
            expected = COMMAND_PARAMETERS[parameter]
            command = next(
                (c for c in commands if str(c.get("name") or c.get("component_type")) == name), None
            )
            if command is None or command.get("component_type") != expected:
                return "command_name", f"{name!r} is not a declared {expected} command"
            command_params = command.get("params")
            if command_params is not None and not isinstance(command_params, dict):
                return "command_name", f"command {name!r} params must be an object"
            dimension = (command_params or {}).get("dimension")

    stages = params.get("stages")
    if not isinstance(stages, list) or not 1 <= len(stages) <= _MAX_STAGES:
        return "stages", f"stages must be a list of 1..{_MAX_STAGES} items"
    previous = -1
    for index, stage in enumerate(stages):
        path = f"stages[{index}]"
        if not isinstance(stage, dict) or set(stage) != {"iteration", "value"}:
            return path, "each stage must be {iteration, value}"
        iteration, value = stage["iteration"], stage["value"]
        if isinstance(iteration, bool) or not isinstance(iteration, int) or not 0 <= iteration <= _MAX_ITERATION:
            return f"{path}.iteration", f"iteration must be an integer in [0, {_MAX_ITERATION}]"
        if (index == 0 and iteration != 0) or iteration <= previous:
            return f"{path}.iteration", "iterations must start at 0 and strictly increase"
        previous = iteration
        if is_reward:
            if not _num(value, -_MAX, _MAX):
                return f"{path}.value", "weight must be a finite number"
        elif parameter == "rel_standing_envs":
            if not _num(value, 0.0, 1.0):
                return f"{path}.value", "rel_standing_envs must be in [0, 1]"
        else:
            if dimension is None and isinstance(value, dict) and isinstance(value.get("low"), list):
                dimension = len(value["low"])
            problem = _check_ranges(value, dimension)
            if problem is not None:
                return f"{path}.value", problem
    return None


def check_curriculum_set(items: list[Any]) -> tuple[int, str] | None:
    """``(item index, message)`` for a repeated curriculum name or a second curriculum on one target.

    Either would silently override the other: the engine keys curricula by name, and the last one
    computed wins a shared reward weight, command parameter or event parameter.
    """
    names: set[str] = set()
    targets: dict[tuple[str, ...], str] = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        ctype = item.get("component_type")
        name = str(item.get("name") or ctype)
        if name in names:
            return index, f"duplicate curriculum name {name!r}"
        names.add(name)
        params = item.get("params")
        if not isinstance(params, dict):
            continue
        if ctype in ("reward_weight_curriculum", "reward_weight_stage_curriculum"):
            target = ("reward weight", params.get("target_name"))
        elif ctype == "command_param_curriculum":
            target = ("command", params.get("command_name"), params.get("parameter"))
        elif ctype == "event_param_curriculum":
            target = ("event", params.get("target_event"), params.get("parameter"))
        else:
            continue
        if not all(isinstance(part, str) for part in target):
            continue  # malformed params are rejected by the component checks
        if target in targets:
            return index, f"{name!r} and {targets[target]!r} both set {' '.join(target)}"
        targets[target] = name
    return None


def staged_value(stages: list[dict[str, Any]], step: int, *, steps_per_iteration: int, boundary: str) -> Any:
    """Value of a stage list at env step ``step`` (``common_step_counter``)."""
    effective = step - 1 if boundary == "after" else step
    value = stages[0]["value"]
    for stage in stages:
        if effective >= stage["iteration"] * steps_per_iteration:
            value = stage["value"]
    return value


def nominal_commands_and_curricula(task: dict[str, Any]) -> dict[str, Any]:
    """The task as evaluation and export run it: ORW-84 command mix and curricula switched off.

    Removes the stage curricula, ``event_param_curriculum`` with a domain-randomization parameter
    (``range``, ``kp_scale_range``, ``friction_scale_range``), the optional velocity command params
    and ``zero_command_prob``, so evaluation samples commands and dynamics as declared on the
    target events. Older curricula are untouched.
    """
    nominal = copy.deepcopy(task)
    curriculum = nominal.get("curriculum")
    if isinstance(curriculum, list):
        nominal["curriculum"] = [
            item
            for item in curriculum
            if not (
                isinstance(item, dict)
                and (
                    item.get("component_type") in CURRICULUM_TYPES
                    or (
                        item.get("component_type") == "event_param_curriculum"
                        and isinstance(item.get("params"), dict)
                        and item["params"].get("parameter") in DR_EVENT_CURRICULUM_PARAMETERS
                    )
                )
            )
        ]
    commands = nominal.get("commands")
    for item in commands if isinstance(commands, list) else []:
        params = item.get("params") if isinstance(item, dict) else None
        if not isinstance(params, dict):
            continue
        dropped: tuple[str, ...] = ()
        if item.get("component_type") == "uniform_velocity":
            dropped = VELOCITY_MIX_PARAMS
        elif item.get("component_type") == "uniform_vector":
            dropped = ("zero_command_prob",)
        for name in dropped:
            params.pop(name, None)
    return nominal
