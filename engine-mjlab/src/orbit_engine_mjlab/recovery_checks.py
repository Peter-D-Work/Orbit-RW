"""Pure recovery / disturbance component checks and normalization for the mjlab translator (ORW-59).

The block between ``BEGIN SHARED RULES`` and ``END SHARED RULES`` is textually identical to
``backend/src/orbit_backend/tasks/recovery_params.py`` (a backend test enforces this), so the
control-plane validators and the translator accept and reject exactly the same configurations.
The normalization helpers below the block are engine-only.

Must never import torch, mjlab, or warp.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from orbit_engine_mjlab.smoke_spec import SpecRejected

# BEGIN SHARED RULES (kept textually identical to engine-mjlab/src/orbit_engine_mjlab/recovery_checks.py)
RECOVERY_EVENT_TYPES: frozenset[str] = frozenset({"reset_pose_mixture", "push_root_velocity"})
RECOVERY_REWARD_TYPES: frozenset[str] = frozenset(
    {
        "orientation_progress",
        "height_progress",
        "upward_velocity",
        "state_condition_penalty",
        "recovery_success_bonus",
    }
)
RECOVERY_COMPONENT_TYPES: frozenset[str] = (
    RECOVERY_EVENT_TYPES | RECOVERY_REWARD_TYPES | frozenset({"event_param_curriculum"})
)

MAX_MIXTURE_MODES = 16
MAX_MODE_WEIGHT = 1.0e6
MAX_ABS_POSITION_M = 100.0
MAX_ABS_RPY_RAD = 2.0 * math.pi
MAX_ORIENTATION_NOISE_RAD = math.pi
# Velocity caps come from simulation probes on a generic light multibody MJCF (0.005 s timestep,
# decimation 4, 400 control steps, 64 envs): reset velocities of +-20 m/s and +-20 rad/s stayed
# finite, +-30 blew up; additive push velocities blow up when pulses are large or frequent
# (+-5 every 0.2 s and +-3 every 0.05 s diverge, +-3 every 0.15 s and +-1 every 0.05 s stay finite).
# The caps below keep a safety margin; heavier robots are more stable than the probe model.
MAX_RESET_VELOCITY = 10.0  # m/s and rad/s, per axis, root_lin_vel_range / root_ang_vel_range
MAX_PUSH_VELOCITY = 3.0  # m/s and rad/s, per axis and pulse
MAX_PUSH_RATE = 20.0  # (largest per-axis |velocity|) / (shortest interval): added velocity per second
MAX_ABS_JOINT_OFFSET = 10.0
MAX_PUSH_INTERVAL_S = 3600.0
MAX_VELOCITY_SCALE = 1.0  # the curriculum ramps the declared (capped) push range between 0 and 1x
MAX_CURRICULUM_STAGES = 64
MAX_HOLD_STEPS = 100_000
# Every free numeric threshold is capped so that no float32 computation (clamps, differences,
# sums, squares) can overflow on the GPU: accepted configs must never crash env construction
# or the first training step.
MAX_PARAM_MAGNITUDE = 1.0e6
MAX_CURRICULUM_ITERATION = 10**9
QUAT_NORM_SQ_MIN = 1e-12

MODE_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.\-]{0,63}$")

POSITION_AXES: tuple[str, ...] = ("x", "y", "z")
RPY_AXES: tuple[str, ...] = ("roll", "pitch", "yaw")
QUAT_KEYS: tuple[str, ...] = ("w", "x", "y", "z")
PUSH_VELOCITY_AXES: tuple[str, ...] = ("x", "y", "z", "roll", "pitch", "yaw")
MODE_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "weight",
        "root_position",
        "root_orientation_rpy",
        "root_orientation_quat",
        "root_position_noise",
        "root_orientation_noise",
        "root_lin_vel_range",
        "root_ang_vel_range",
        "joint_position_offset",
        "joint_position_noise",
        "joint_position_noise_std",
    }
)
CURRICULUM_PARAMETERS: dict[str, str] = {
    "mode_weights": "reset_pose_mixture",
    "velocity_scale": "push_root_velocity",
    "range": "body_com_randomize",
    "kp_scale_range": "actuator_dynamics_randomize",
    "friction_scale_range": "actuator_dynamics_randomize",
}
CURRICULUM_INTERPOLATIONS: tuple[str, ...] = ("linear", "step")
RECOVERY_MODES: tuple[str, ...] = ("once", "continuous")

COMMON_BODY_PARAM = "body_name"


@dataclass(frozen=True)
class ParamIssue:
    """One rejected parameter. ``path`` is relative to the component ``params`` object."""

    code: str
    message: str
    path: str


def _finite(value: Any) -> bool:
    """True for a real (non-bool) finite number; huge ints that overflow float are rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _num_in(value: Any, low: float, high: float) -> bool:
    return _finite(value) and low <= float(value) <= high


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _issue(code: str, message: str, path: str) -> ParamIssue:
    return ParamIssue(code=code, message=message, path=path)


def _unknown_keys(obj: dict[str, Any], allowed: frozenset[str] | tuple[str, ...], path: str) -> list[ParamIssue]:
    allowed_set = set(allowed)
    out: list[ParamIssue] = []
    for key in obj:
        if not isinstance(key, str) or key not in allowed_set:
            out.append(_issue("unknown_param", f"unknown key {key!r}", f"{path}.{key}" if path else str(key)))
    return out


def _check_axis_numbers(
    value: Any,
    *,
    axes: tuple[str, ...],
    path: str,
    low: float,
    high: float,
    label: str,
) -> list[ParamIssue]:
    if not isinstance(value, dict):
        return [_issue("param_type_mismatch", f"{label} must be an object", path)]
    out = _unknown_keys(value, axes, path)
    for axis in axes:
        if axis not in value or value[axis] is None:
            continue
        if not _num_in(value[axis], low, high):
            out.append(
                _issue(
                    "param_out_of_range",
                    f"{label}.{axis} must be a finite number in [{low}, {high}] (got {value[axis]!r})",
                    f"{path}.{axis}",
                )
            )
    return out


def _check_axis_ranges(
    value: Any,
    *,
    axes: tuple[str, ...],
    path: str,
    bound: float,
    label: str,
    require_non_empty: bool = False,
) -> list[ParamIssue]:
    if not isinstance(value, dict):
        return [_issue("param_type_mismatch", f"{label} must be an object", path)]
    out = _unknown_keys(value, axes, path)
    if require_non_empty and not any(axis in value for axis in axes):
        out.append(_issue("missing_param", f"{label} must declare at least one axis", path))
    for axis in axes:
        if axis not in value:
            continue
        pair = value[axis]
        axis_path = f"{path}.{axis}"
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            out.append(_issue("invalid_range", f"{label}.{axis} must be a [low, high] pair", axis_path))
            continue
        if not (_finite(pair[0]) and _finite(pair[1])):
            out.append(_issue("non_finite_param", f"{label}.{axis} bounds must be finite numbers", axis_path))
            continue
        low, high = float(pair[0]), float(pair[1])
        if low > high:
            out.append(_issue("invalid_range", f"{label}.{axis} low ({low}) must be <= high ({high})", axis_path))
        elif abs(low) > bound or abs(high) > bound:
            out.append(
                _issue("param_out_of_range", f"{label}.{axis} bounds must lie within [-{bound}, {bound}]", axis_path)
            )
    return out


def _check_body_name(params: dict[str, Any]) -> list[ParamIssue]:
    raw = params.get(COMMON_BODY_PARAM)
    if raw is None:
        return []
    if not isinstance(raw, str) or not raw.strip() or raw != raw.strip():
        return [
            _issue(
                "param_type_mismatch",
                "body_name must be a non-empty string without surrounding whitespace",
                COMMON_BODY_PARAM,
            )
        ]
    return []


def _check_unknown_params(params: dict[str, Any], allowed: tuple[str, ...]) -> list[ParamIssue]:
    return _unknown_keys(params, allowed, "")


def _mode_weight_issue(value: Any, path: str) -> ParamIssue | None:
    if not _num_in(value, 0.0, MAX_MODE_WEIGHT):
        return _issue(
            "invalid_mode_weight",
            f"weight must be a finite number in [0, {MAX_MODE_WEIGHT:g}] (got {value!r})",
            path,
        )
    return None


# --------------------------------------------------------------------------- reset_pose_mixture


def _check_mode(mode: Any, index: int) -> list[ParamIssue]:
    base = f"modes[{index}]"
    if not isinstance(mode, dict):
        return [_issue("invalid_mode", "each mode must be an object", base)]
    out = _unknown_keys(mode, MODE_KEYS, base)
    name = mode.get("name")
    if not isinstance(name, str) or not MODE_NAME_RE.match(name):
        out.append(
            _issue(
                "invalid_mode",
                "mode name must match [A-Za-z0-9_][A-Za-z0-9_.-]* (max 64 chars, no whitespace)",
                f"{base}.name",
            )
        )
    if "weight" not in mode or mode["weight"] is None:
        out.append(_issue("missing_param", "mode weight is required", f"{base}.weight"))
    else:
        issue = _mode_weight_issue(mode["weight"], f"{base}.weight")
        if issue is not None:
            out.append(issue)

    if mode.get("root_orientation_rpy") is not None and mode.get("root_orientation_quat") is not None:
        out.append(
            _issue(
                "invalid_mode",
                "root_orientation_rpy and root_orientation_quat are mutually exclusive",
                f"{base}.root_orientation_quat",
            )
        )
    if mode.get("root_position") is not None:
        out += _check_axis_numbers(
            mode["root_position"],
            axes=POSITION_AXES,
            path=f"{base}.root_position",
            low=-MAX_ABS_POSITION_M,
            high=MAX_ABS_POSITION_M,
            label="root_position",
        )
    if mode.get("root_orientation_rpy") is not None:
        out += _check_axis_numbers(
            mode["root_orientation_rpy"],
            axes=RPY_AXES,
            path=f"{base}.root_orientation_rpy",
            low=-MAX_ABS_RPY_RAD,
            high=MAX_ABS_RPY_RAD,
            label="root_orientation_rpy",
        )
    if mode.get("root_orientation_quat") is not None:
        quat = mode["root_orientation_quat"]
        qpath = f"{base}.root_orientation_quat"
        if not isinstance(quat, dict):
            out.append(_issue("param_type_mismatch", "root_orientation_quat must be an object", qpath))
        else:
            out += _unknown_keys(quat, QUAT_KEYS, qpath)
            coords: list[float] = []
            ok = True
            for axis, default in (("w", 1.0), ("x", 0.0), ("y", 0.0), ("z", 0.0)):
                raw = quat.get(axis)
                if raw is None:
                    coords.append(default)
                elif _finite(raw):
                    coords.append(float(raw))
                else:
                    ok = False
                    out.append(
                        _issue(
                            "non_finite_param",
                            f"root_orientation_quat.{axis} must be a finite number",
                            f"{qpath}.{axis}",
                        )
                    )
            if ok:
                try:
                    norm_sq = sum(c * c for c in coords)
                except OverflowError:  # pragma: no cover - float multiply yields inf, not an error
                    norm_sq = math.inf
                if not math.isfinite(norm_sq) or norm_sq <= QUAT_NORM_SQ_MIN:
                    out.append(
                        _issue(
                            "param_out_of_range",
                            f"root_orientation_quat must be a finite non-zero quaternion (norm^2 > {QUAT_NORM_SQ_MIN})",
                            qpath,
                        )
                    )
    if mode.get("root_position_noise") is not None:
        out += _check_axis_numbers(
            mode["root_position_noise"],
            axes=POSITION_AXES,
            path=f"{base}.root_position_noise",
            low=0.0,
            high=MAX_ABS_POSITION_M,
            label="root_position_noise",
        )
    if mode.get("root_orientation_noise") is not None:
        out += _check_axis_numbers(
            mode["root_orientation_noise"],
            axes=RPY_AXES,
            path=f"{base}.root_orientation_noise",
            low=0.0,
            high=MAX_ORIENTATION_NOISE_RAD,
            label="root_orientation_noise",
        )
    if mode.get("root_lin_vel_range") is not None:
        out += _check_axis_ranges(
            mode["root_lin_vel_range"],
            axes=POSITION_AXES,
            path=f"{base}.root_lin_vel_range",
            bound=MAX_RESET_VELOCITY,
            label="root_lin_vel_range",
        )
    if mode.get("root_ang_vel_range") is not None:
        out += _check_axis_ranges(
            mode["root_ang_vel_range"],
            axes=RPY_AXES,
            path=f"{base}.root_ang_vel_range",
            bound=MAX_RESET_VELOCITY,
            label="root_ang_vel_range",
        )
    offsets = mode.get("joint_position_offset")
    if offsets is not None:
        opath = f"{base}.joint_position_offset"
        if not isinstance(offsets, dict):
            out.append(_issue("param_type_mismatch", "joint_position_offset must be an object", opath))
        else:
            for joint, offset in offsets.items():
                if not isinstance(joint, str) or not joint or joint != joint.strip():
                    out.append(
                        _issue(
                            "invalid_mode",
                            "joint_position_offset keys must be non-empty joint names without surrounding whitespace",
                            f"{opath}.{joint}",
                        )
                    )
                if not _num_in(offset, -MAX_ABS_JOINT_OFFSET, MAX_ABS_JOINT_OFFSET):
                    out.append(
                        _issue(
                            "param_out_of_range",
                            f"joint_position_offset.{joint} must be a finite number within "
                            f"[-{MAX_ABS_JOINT_OFFSET}, {MAX_ABS_JOINT_OFFSET}]",
                            f"{opath}.{joint}",
                        )
                    )
    if mode.get("joint_position_noise") is not None and not _num_in(
        mode["joint_position_noise"], 0.0, MAX_ABS_JOINT_OFFSET
    ):
        out.append(
            _issue(
                "param_out_of_range",
                f"joint_position_noise must be a finite number within [0, {MAX_ABS_JOINT_OFFSET}]",
                f"{base}.joint_position_noise",
            )
        )
    if mode.get("joint_position_noise_std") is not None and not _num_in(
        mode["joint_position_noise_std"], 0.0, MAX_ABS_JOINT_OFFSET
    ):
        out.append(
            _issue(
                "param_out_of_range",
                f"joint_position_noise_std must be a finite number within [0, {MAX_ABS_JOINT_OFFSET}]",
                f"{base}.joint_position_noise_std",
            )
        )
    return out


def check_reset_pose_mixture(params: dict[str, Any]) -> list[ParamIssue]:
    out = _check_unknown_params(params, ("body_name", "modes", "clamp_joint_positions"))
    out += _check_body_name(params)
    clamp = params.get("clamp_joint_positions")
    if clamp is not None and not isinstance(clamp, bool):
        out.append(
            _issue("param_type_mismatch", "clamp_joint_positions must be a boolean", "clamp_joint_positions")
        )
    modes = params.get("modes")
    if modes is None:
        out.append(_issue("missing_param", "reset_pose_mixture requires modes", "modes"))
        return out
    if not isinstance(modes, list) or not (1 <= len(modes) <= MAX_MIXTURE_MODES):
        out.append(
            _issue(
                "invalid_mode",
                f"modes must be a list of 1..{MAX_MIXTURE_MODES} mode objects",
                "modes",
            )
        )
        return out
    names: set[str] = set()
    weights_ok = True
    total = 0.0
    for index, mode in enumerate(modes):
        out += _check_mode(mode, index)
        if not isinstance(mode, dict):
            weights_ok = False
            continue
        name = mode.get("name")
        if isinstance(name, str):
            if name in names:
                out.append(_issue("invalid_mode", f"duplicate mode name {name!r}", f"modes[{index}].name"))
            names.add(name)
        weight = mode.get("weight")
        if _num_in(weight, 0.0, MAX_MODE_WEIGHT):
            total += float(weight)
        else:
            weights_ok = False
    if weights_ok and not total > 0.0:
        out.append(_issue("invalid_mode_weights", "mode weights must sum to a value > 0", "modes"))
    return out


def mixture_mode_names(params: dict[str, Any]) -> list[str] | None:
    """Mode names of a structurally valid mixture, in declared order (``None`` when unusable)."""
    modes = params.get("modes")
    if not isinstance(modes, list):
        return None
    names: list[str] = []
    for mode in modes:
        if not isinstance(mode, dict) or not isinstance(mode.get("name"), str):
            return None
        names.append(mode["name"])
    return names


def mixture_joint_offset_names(params: dict[str, Any]) -> list[str]:
    """Distinct joint names referenced by ``joint_position_offset`` across modes."""
    seen: list[str] = []
    modes = params.get("modes")
    if not isinstance(modes, list):
        return seen
    for mode in modes:
        offsets = mode.get("joint_position_offset") if isinstance(mode, dict) else None
        if isinstance(offsets, dict):
            for key in offsets:
                if isinstance(key, str) and key not in seen:
                    seen.append(key)
    return seen


# ------------------------------------------------------------------------- push_root_velocity


def check_push_root_velocity(params: dict[str, Any]) -> list[ParamIssue]:
    out = _check_unknown_params(params, ("body_name", "interval_range_s", "velocity_range"))
    out += _check_body_name(params)
    interval = params.get("interval_range_s")
    if interval is None:
        out.append(_issue("missing_param", "push_root_velocity requires interval_range_s", "interval_range_s"))
    elif not isinstance(interval, (list, tuple)) or len(interval) != 2:
        out.append(_issue("invalid_range", "interval_range_s must be a [min_s, max_s] pair", "interval_range_s"))
    elif not (_finite(interval[0]) and _finite(interval[1])):
        out.append(_issue("non_finite_param", "interval_range_s bounds must be finite", "interval_range_s"))
    else:
        low, high = float(interval[0]), float(interval[1])
        if not (0.0 < low <= high):
            out.append(
                _issue("invalid_range", f"interval_range_s must satisfy 0 < min ({low}) <= max ({high})", "interval_range_s")
            )
        elif high > MAX_PUSH_INTERVAL_S:
            out.append(
                _issue(
                    "param_out_of_range",
                    f"interval_range_s max must be <= {MAX_PUSH_INTERVAL_S:g} s",
                    "interval_range_s",
                )
            )
    velocity = params.get("velocity_range")
    if velocity is None:
        out.append(_issue("missing_param", "push_root_velocity requires velocity_range", "velocity_range"))
    else:
        out += _check_axis_ranges(
            velocity,
            axes=PUSH_VELOCITY_AXES,
            path="velocity_range",
            bound=MAX_PUSH_VELOCITY,
            label="velocity_range",
            require_non_empty=True,
        )
        out += _check_push_rate(params)
    return out


def _check_push_rate(params: dict[str, Any]) -> list[ParamIssue]:
    """Rapid large pulses accumulate into an unstable velocity random walk (see MAX_PUSH_RATE)."""
    interval, velocity = params.get("interval_range_s"), params.get("velocity_range")
    if not (
        isinstance(interval, (list, tuple))
        and len(interval) == 2
        and _finite(interval[0])
        and float(interval[0]) > 0.0
        and isinstance(velocity, dict)
    ):
        return []
    largest = 0.0
    for pair in velocity.values():
        if isinstance(pair, (list, tuple)) and len(pair) == 2 and _finite(pair[0]) and _finite(pair[1]):
            largest = max(largest, abs(float(pair[0])), abs(float(pair[1])))
    if largest / float(interval[0]) > MAX_PUSH_RATE:
        return [
            _issue(
                "param_out_of_range",
                f"velocity_range magnitude {largest:g} per {float(interval[0]):g} s exceeds the "
                f"maximum push rate {MAX_PUSH_RATE:g} (velocity / min interval)",
                "velocity_range",
            )
        ]
    return []


# ------------------------------------------------------------------------ event_param_curriculum


def _check_stage_value(
    parameter: str,
    value: Any,
    *,
    path: str,
    mode_names: list[str] | None,
) -> list[ParamIssue]:
    if parameter == "range":
        if not _num_in(value, 0.0, MAX_PARAM_MAGNITUDE):
            return [_issue("param_out_of_range", "range stage value must be a finite number >= 0", path)]
        return []
    if parameter == "velocity_scale":
        if not _num_in(value, 0.0, MAX_VELOCITY_SCALE):
            return [
                _issue(
                    "param_out_of_range",
                    f"velocity_scale stage value must be a finite number in [0, {MAX_VELOCITY_SCALE:g}]",
                    path,
                )
            ]
        return []
    if parameter in ("kp_scale_range", "friction_scale_range"):
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            return [_issue("invalid_range", f"{parameter} stage value must be a [low, high] pair", path)]
        if not (_finite(value[0]) and _finite(value[1])):
            return [_issue("non_finite_param", f"{parameter} stage bounds must be finite numbers", path)]
        low, high = float(value[0]), float(value[1])
        if low > high:
            return [_issue("invalid_range", f"{parameter} stage requires low ({low}) <= high ({high})", path)]
        if abs(low) > MAX_PARAM_MAGNITUDE or abs(high) > MAX_PARAM_MAGNITUDE:
            return [
                _issue(
                    "param_out_of_range",
                    f"{parameter} stage bounds must lie within [-{MAX_PARAM_MAGNITUDE:g}, {MAX_PARAM_MAGNITUDE:g}]",
                    path,
                )
            ]
        if parameter == "kp_scale_range" and low <= 0.0:
            return [_issue("param_out_of_range", f"kp_scale_range stage low ({low}) must be > 0", path)]
        if parameter == "friction_scale_range" and low < 0.0:
            return [_issue("param_out_of_range", f"friction_scale_range stage low ({low}) must be >= 0", path)]
        return []
    # mode_weights
    if not isinstance(value, dict):
        return [_issue("invalid_mode_weights", "mode_weights stage value must be an object {mode_name: weight}", path)]
    out: list[ParamIssue] = []
    total = 0.0
    ok = True
    for key, weight in value.items():
        issue = _mode_weight_issue(weight, f"{path}.{key}")
        if issue is not None:
            out.append(issue)
            ok = False
        else:
            total += float(weight)
    if mode_names is not None:
        missing = [name for name in mode_names if name not in value]
        extra = [key for key in value if key not in mode_names]
        if missing or extra:
            out.append(
                _issue(
                    "invalid_mode_weights",
                    f"mode_weights keys must equal the target modes {mode_names} (missing {missing}, unknown {extra})",
                    path,
                )
            )
            ok = False
    if ok and not total > 0.0:
        out.append(_issue("invalid_mode_weights", "mode_weights stage weights must sum to a value > 0", path))
    return out


def check_event_param_curriculum(
    params: dict[str, Any],
    *,
    events: list[dict[str, Any]] | None = None,
) -> list[ParamIssue]:
    """Validate an ``event_param_curriculum``; ``events`` are the task's ``events`` items.

    ``events=None`` skips target resolution (component-only check).
    """
    out = _check_unknown_params(params, ("target_event", "parameter", "stages", "interpolation", "boundary"))
    target = params.get("target_event")
    if not isinstance(target, str) or not target or target != target.strip():
        out.append(
            _issue(
                "param_type_mismatch",
                "target_event must be a non-empty string without surrounding whitespace",
                "target_event",
            )
        )
        target = None
    parameter = params.get("parameter")
    if not isinstance(parameter, str) or parameter not in CURRICULUM_PARAMETERS:
        out.append(
            _issue(
                "param_out_of_range",
                f"parameter must be one of {sorted(CURRICULUM_PARAMETERS)}",
                "parameter",
            )
        )
        parameter = None
    interpolation = params.get("interpolation")
    if interpolation is not None and interpolation not in CURRICULUM_INTERPOLATIONS:
        out.append(
            _issue(
                "param_out_of_range",
                f"interpolation must be one of {list(CURRICULUM_INTERPOLATIONS)}",
                "interpolation",
            )
        )

    boundary = params.get("boundary")
    if boundary is not None and (boundary not in ("at", "after") or interpolation != "step"):
        out.append(
            _issue("param_out_of_range", "boundary must be 'at' or 'after' and needs interpolation 'step'", "boundary")
        )

    mode_names: list[str] | None = None
    if target is not None and parameter is not None and events is not None:
        matches = [item for item in events if isinstance(item, dict) and item.get("name") == target]
        if not matches:
            out.append(
                _issue("unknown_event_target", f"target_event {target!r} does not match any event in task.events", "target_event")
            )
        elif len(matches) > 1:
            out.append(
                _issue("unknown_event_target", f"target_event {target!r} is ambiguous (duplicate event names)", "target_event")
            )
        else:
            item = matches[0]
            expected = CURRICULUM_PARAMETERS[parameter]
            if item.get("component_type") != expected:
                out.append(
                    _issue(
                        "unknown_event_target",
                        f"parameter {parameter!r} requires target event of type {expected!r} "
                        f"(got {item.get('component_type')!r})",
                        "parameter",
                    )
                )
            elif parameter == "range":
                target_params = item.get("params")
                if isinstance(target_params, dict) and target_params.get("mode") == "startup":
                    out.append(
                        _issue(
                            "unknown_event_target",
                            f"parameter 'range' needs a reset-mode event; {target!r} samples only at startup",
                            "target_event",
                        )
                    )
            elif parameter == "mode_weights":
                target_params = item.get("params")
                mode_names = mixture_mode_names(target_params) if isinstance(target_params, dict) else None

    stages = params.get("stages")
    if stages is None:
        out.append(_issue("missing_param", "event_param_curriculum requires stages", "stages"))
    elif not isinstance(stages, list) or not (1 <= len(stages) <= MAX_CURRICULUM_STAGES):
        out.append(
            _issue("invalid_curriculum_stage", f"stages must be a list of 1..{MAX_CURRICULUM_STAGES} items", "stages")
        )
    else:
        previous: int | None = None
        for index, stage in enumerate(stages):
            spath = f"stages[{index}]"
            if not isinstance(stage, dict):
                out.append(_issue("invalid_curriculum_stage", "each stage must be an object", spath))
                continue
            out += _unknown_keys(stage, ("iteration", "value"), spath)
            iteration = stage.get("iteration")
            if not _is_int(iteration) or not (0 <= iteration <= MAX_CURRICULUM_ITERATION):
                out.append(
                    _issue(
                        "invalid_curriculum_stage",
                        f"stage iteration must be an integer in [0, {MAX_CURRICULUM_ITERATION}] (got {iteration!r})",
                        f"{spath}.iteration",
                    )
                )
            else:
                if previous is not None and iteration <= previous:
                    out.append(
                        _issue(
                            "invalid_curriculum_stage",
                            f"stage iterations must be strictly increasing ({iteration} after {previous})",
                            f"{spath}.iteration",
                        )
                    )
                previous = iteration
            if "value" not in stage:
                out.append(_issue("missing_param", "stage value is required", f"{spath}.value"))
            elif parameter is not None:
                out += _check_stage_value(parameter, stage["value"], path=f"{spath}.value", mode_names=mode_names)
    return out


# ------------------------------------------------------------------------------------- rewards


def _check_optional_positive(params: dict[str, Any], key: str) -> list[ParamIssue]:
    raw = params.get(key)
    if raw is None:
        return []
    if not _num_in(raw, 0.0, MAX_PARAM_MAGNITUDE) or float(raw) <= 0.0:
        return [
            _issue(
                "param_out_of_range",
                f"{key} must be a finite number in (0, {MAX_PARAM_MAGNITUDE:g}] (got {raw!r})",
                key,
            )
        ]
    return []


def _check_optional_finite(params: dict[str, Any], key: str) -> list[ParamIssue]:
    raw = params.get(key)
    if raw is None:
        return []
    if not _finite(raw):
        return [_issue("non_finite_param", f"{key} must be a finite number (got {raw!r})", key)]
    if abs(float(raw)) > MAX_PARAM_MAGNITUDE:
        return [
            _issue(
                "param_out_of_range",
                f"{key} must be within [-{MAX_PARAM_MAGNITUDE:g}, {MAX_PARAM_MAGNITUDE:g}] (got {raw!r})",
                key,
            )
        ]
    return []


def _check_optional_cos(params: dict[str, Any], key: str) -> list[ParamIssue]:
    raw = params.get(key)
    if raw is None:
        return []
    if not _num_in(raw, -1.0, 1.0):
        return [_issue("param_out_of_range", f"{key} must be a finite number in [-1, 1] (got {raw!r})", key)]
    return []


def check_orientation_progress(params: dict[str, Any]) -> list[ParamIssue]:
    out = _check_unknown_params(params, ("body_name", "active_below_upright", "max_delta"))
    out += _check_body_name(params)
    out += _check_optional_cos(params, "active_below_upright")
    out += _check_optional_positive(params, "max_delta")
    return out


def check_height_progress(params: dict[str, Any]) -> list[ParamIssue]:
    out = _check_unknown_params(params, ("body_name", "target_height", "min_height", "max_delta"))
    out += _check_body_name(params)
    target = params.get("target_height")
    if target is None:
        out.append(_issue("missing_param", "height_progress requires target_height", "target_height"))
    elif not _finite(target):
        out.append(_issue("non_finite_param", f"target_height must be a finite number (got {target!r})", "target_height"))
    elif abs(float(target)) > MAX_PARAM_MAGNITUDE:
        out.append(
            _issue(
                "param_out_of_range",
                f"target_height must be within [-{MAX_PARAM_MAGNITUDE:g}, {MAX_PARAM_MAGNITUDE:g}] (got {target!r})",
                "target_height",
            )
        )
    out += _check_optional_finite(params, "min_height")
    if _finite(target) and _finite(params.get("min_height")) and not float(params["min_height"]) < float(target):
        out.append(
            _issue(
                "invalid_range",
                f"min_height ({params['min_height']}) must be < target_height ({target})",
                "min_height",
            )
        )
    out += _check_optional_positive(params, "max_delta")
    return out


def check_upward_velocity(params: dict[str, Any]) -> list[ParamIssue]:
    out = _check_unknown_params(params, ("body_name", "max_height", "min_tilt_rad", "max_velocity"))
    out += _check_body_name(params)
    out += _check_optional_finite(params, "max_height")
    tilt = params.get("min_tilt_rad")
    if tilt is not None and not _num_in(tilt, 0.0, math.pi):
        out.append(_issue("param_out_of_range", f"min_tilt_rad must be a finite number in [0, pi] (got {tilt!r})", "min_tilt_rad"))
    out += _check_optional_positive(params, "max_velocity")
    return out


_CONDITION_KEYS: tuple[str, ...] = ("upright_below", "upright_above", "height_below", "height_above")


def _check_condition_params(ctype: str, params: dict[str, Any], extra: tuple[str, ...]) -> list[ParamIssue]:
    out = _check_unknown_params(params, ("body_name", *_CONDITION_KEYS, "hold_steps", *extra))
    out += _check_body_name(params)
    out += _check_optional_cos(params, "upright_below")
    out += _check_optional_cos(params, "upright_above")
    out += _check_optional_finite(params, "height_below")
    out += _check_optional_finite(params, "height_above")
    if not any(params.get(key) is not None for key in _CONDITION_KEYS):
        out.append(
            _issue(
                "missing_param",
                f"{ctype} requires at least one of upright_below, upright_above, height_below, height_above",
                "upright_below",
            )
        )
    for above_key, below_key in (("upright_above", "upright_below"), ("height_above", "height_below")):
        above, below = params.get(above_key), params.get(below_key)
        if _finite(above) and _finite(below) and not float(above) < float(below):
            out.append(
                _issue(
                    "invalid_range",
                    f"{above_key} ({above}) must be < {below_key} ({below}); the condition would never hold",
                    above_key,
                )
            )
    hold = params.get("hold_steps")
    if hold is not None and (not _is_int(hold) or not (1 <= hold <= MAX_HOLD_STEPS)):
        out.append(
            _issue("param_out_of_range", f"hold_steps must be an integer in [1, {MAX_HOLD_STEPS}] (got {hold!r})", "hold_steps")
        )
    return out


def check_state_condition_penalty(params: dict[str, Any]) -> list[ParamIssue]:
    return _check_condition_params("state_condition_penalty", params, ())


def check_recovery_success_bonus(params: dict[str, Any]) -> list[ParamIssue]:
    out = _check_condition_params("recovery_success_bonus", params, ("mode",))
    mode = params.get("mode")
    if mode is not None and mode not in RECOVERY_MODES:
        out.append(_issue("param_out_of_range", f"mode must be one of {list(RECOVERY_MODES)}", "mode"))
    return out


_COMPONENT_CHECKS = {
    "reset_pose_mixture": check_reset_pose_mixture,
    "push_root_velocity": check_push_root_velocity,
    "orientation_progress": check_orientation_progress,
    "height_progress": check_height_progress,
    "upward_velocity": check_upward_velocity,
    "state_condition_penalty": check_state_condition_penalty,
    "recovery_success_bonus": check_recovery_success_bonus,
}


def check_recovery_component(
    component_type: str,
    params: Any,
    *,
    events: list[dict[str, Any]] | None = None,
) -> list[ParamIssue]:
    """Validate one recovery component's params (empty list means acceptable)."""
    if not isinstance(params, dict):
        return [_issue("param_type_mismatch", f"{component_type}.params must be an object", "")]
    if component_type == "event_param_curriculum":
        return check_event_param_curriculum(params, events=events)
    checker = _COMPONENT_CHECKS.get(component_type)
    if checker is None:
        return []
    return checker(params)


# --------------------------------------------------------------------------- task-level rules


ROOT_ONLY_EVENT_TYPES: frozenset[str] = frozenset({"reset_pose_mixture", "push_root_velocity"})


def check_free_joint_count(component_type: str, free_joint_count: int) -> ParamIssue | None:
    """Root-only events need a model with EXACTLY ONE free joint (a floating-base robot).

    Zero free joints is a fixed-base robot. Several free joints (a robot plus free props, or a
    multi-root model) are not supported either: the root pose writers address a single free joint
    and fail with a shape mismatch at the first reset. ``free_joint_count`` counts every free joint
    in the model, so a free prop next to a fixed-base robot is not mistaken for the robot root.
    """
    if component_type not in ROOT_ONLY_EVENT_TYPES:
        return None
    if free_joint_count == 0:
        return _issue(
            "fixed_base_unsupported",
            f"{component_type} requires a floating-base robot (the model declares no free joint)",
            "body_name",
        )
    if free_joint_count > 1:
        return _issue(
            "multi_free_joint_unsupported",
            f"{component_type} requires exactly one free joint (the model declares {free_joint_count})",
            "body_name",
        )
    return None


def check_recovery_event_graph(
    events: list[dict[str, Any]],
    *,
    robot_xy_range_set: bool,
) -> list[tuple[int, ParamIssue]]:
    """Cross-event rules for the ``events`` section. Returns ``(event_index, issue)`` pairs.

    * ``reset_pose_mixture`` owns the whole reset pose, so at most one may be declared and it
      cannot be combined with ``reset_root_state``, ``reset_joints`` or
      ``scene.randomization.robot_xy_range`` (rejected instead of silently overriding).
    * Recovery event names must be unique within ``events`` (curriculum targets resolve by name).
    """
    out: list[tuple[int, ParamIssue]] = []
    names: dict[str, int] = {}
    for item in events:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            names[item["name"]] = names.get(item["name"], 0) + 1
    mixture_indices = [
        index
        for index, item in enumerate(events)
        if isinstance(item, dict) and item.get("component_type") == "reset_pose_mixture"
    ]
    conflicting = [
        (index, item.get("component_type"))
        for index, item in enumerate(events)
        if isinstance(item, dict) and item.get("component_type") in {"reset_root_state", "reset_joints"}
    ]
    for index, item in enumerate(events):
        if not isinstance(item, dict) or item.get("component_type") not in RECOVERY_EVENT_TYPES:
            continue
        name = item.get("name")
        if isinstance(name, str) and names.get(name, 0) > 1:
            out.append((index, _issue("duplicate_event_name", f"event name {name!r} is declared more than once", "")))
    if len(mixture_indices) > 1:
        for index in mixture_indices[1:]:
            out.append(
                (
                    index,
                    _issue("reset_conflict", "at most one reset_pose_mixture may be declared", ""),
                )
            )
    if mixture_indices:
        for index, ctype in conflicting:
            out.append(
                (
                    index,
                    _issue(
                        "reset_conflict",
                        f"{ctype} cannot be combined with reset_pose_mixture (the mixture owns the reset pose)",
                        "",
                    ),
                )
            )
        if robot_xy_range_set:
            out.append(
                (
                    mixture_indices[0],
                    _issue(
                        "reset_conflict",
                        "scene.randomization.robot_xy_range cannot be combined with reset_pose_mixture "
                        "(use root_position_noise)",
                        "",
                    ),
                )
            )
    return out
# END SHARED RULES


# ---- engine-only normalization -------------------------------------------------------------

MAX_CURRICULUM_STEP = 2**62

_CODE_BY_ISSUE = {
    "unknown_event_target": "NAME_MISSING",
    "missing_param": "BINDING_INCOMPLETE",
}


def reject_issues(component_type: str, issues: list[ParamIssue], *, field_name: str) -> None:
    """Raise ``SpecRejected`` for the first issue (no-op when ``issues`` is empty)."""
    if not issues:
        return
    issue = issues[0]
    target = f"{field_name}.params.{issue.path}" if issue.path else f"{field_name}.params"
    raise SpecRejected(
        _CODE_BY_ISSUE.get(issue.code, "UNSUPPORTED_BY_ENGINE"),
        f"{component_type} {field_name}: {issue.message}",
        target,
    )


def rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """``q = qz(yaw) * qy(pitch) * qx(roll)`` as ``(w, x, y, z)`` (same as mjlab ``quat_from_euler_xyz``)."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _normalized_quat(coords: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    scale = max(abs(c) for c in coords)
    scaled = [c / scale for c in coords]
    norm = math.sqrt(sum(c * c for c in scaled))
    return (scaled[0] / norm, scaled[1] / norm, scaled[2] / norm, scaled[3] / norm)


@dataclass(frozen=True)
class PoseModeSpec:
    name: str
    weight: float
    position: tuple[float | None, float | None, float | None]
    quat: tuple[float, float, float, float] | None
    position_noise: tuple[float, float, float]
    orientation_noise: tuple[float, float, float]
    lin_vel_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    ang_vel_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    joint_offsets: tuple[tuple[str, float], ...]
    joint_noise: float
    joint_noise_std: float = 0.0


@dataclass(frozen=True)
class ResetPoseMixtureSpec:
    body_name: str | None
    modes: tuple[PoseModeSpec, ...]
    clamp_joint_positions: bool = True


@dataclass(frozen=True)
class PushRootVelocitySpec:
    body_name: str | None
    interval_range_s: tuple[float, float]
    velocity_range: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class CurriculumStage:
    iteration: int
    step: int
    value: float | tuple[float, ...]


@dataclass(frozen=True)
class EventParamCurriculumSpec:
    target_event: str
    parameter: str
    interpolation: str
    stages: tuple[CurriculumStage, ...]
    mode_names: tuple[str, ...]
    boundary: str = "at"


@dataclass(frozen=True)
class ProgressRewardSpec:
    body_name: str | None
    active_below_upright: float | None = None
    target_height: float | None = None
    min_height: float | None = None
    max_delta: float | None = None


@dataclass(frozen=True)
class UpwardVelocitySpec:
    body_name: str | None
    max_height: float | None
    min_tilt_rad: float | None
    max_velocity: float | None


@dataclass(frozen=True)
class StateConditionSpec:
    body_name: str | None
    upright_below: float | None
    upright_above: float | None
    height_below: float | None
    height_above: float | None
    hold_steps: int
    mode: str


def _opt_float(params: dict[str, Any], key: str) -> float | None:
    raw = params.get(key)
    return None if raw is None else float(raw)


def _axes_or(obj: Any, axes: tuple[str, ...], default: float) -> tuple[float, float, float]:
    obj = obj or {}
    return tuple(  # type: ignore[return-value]
        default if obj.get(axis) is None else float(obj[axis]) for axis in axes
    )


def _ranges_or(obj: Any, axes: tuple[str, ...]) -> tuple[tuple[float, float], ...]:
    obj = obj or {}
    return tuple(  # type: ignore[return-value]
        (float(obj[axis][0]), float(obj[axis][1])) if axis in obj else (0.0, 0.0) for axis in axes
    )


def parse_reset_pose_mixture(params: dict[str, Any], *, field_name: str) -> ResetPoseMixtureSpec:
    reject_issues("reset_pose_mixture", check_recovery_component("reset_pose_mixture", params), field_name=field_name)
    modes: list[PoseModeSpec] = []
    for mode in params["modes"]:
        position_raw = mode.get("root_position") or {}
        position = tuple(
            None if position_raw.get(axis) is None else float(position_raw[axis]) for axis in POSITION_AXES
        )
        quat: tuple[float, float, float, float] | None = None
        if mode.get("root_orientation_rpy") is not None:
            rpy = _axes_or(mode["root_orientation_rpy"], RPY_AXES, 0.0)
            quat = rpy_to_quat_wxyz(*rpy)
        elif mode.get("root_orientation_quat") is not None:
            raw = mode["root_orientation_quat"]
            coords = tuple(
                float(raw[axis]) if raw.get(axis) is not None else default
                for axis, default in (("w", 1.0), ("x", 0.0), ("y", 0.0), ("z", 0.0))
            )
            quat = _normalized_quat(coords)  # type: ignore[arg-type]
        modes.append(
            PoseModeSpec(
                name=mode["name"],
                weight=float(mode["weight"]),
                position=position,  # type: ignore[arg-type]
                quat=quat,
                position_noise=_axes_or(mode.get("root_position_noise"), POSITION_AXES, 0.0),
                orientation_noise=_axes_or(mode.get("root_orientation_noise"), RPY_AXES, 0.0),
                lin_vel_range=_ranges_or(mode.get("root_lin_vel_range"), POSITION_AXES),  # type: ignore[arg-type]
                ang_vel_range=_ranges_or(mode.get("root_ang_vel_range"), RPY_AXES),  # type: ignore[arg-type]
                joint_offsets=tuple(
                    (name, float(value)) for name, value in (mode.get("joint_position_offset") or {}).items()
                ),
                joint_noise=float(mode.get("joint_position_noise") or 0.0),
                joint_noise_std=float(mode.get("joint_position_noise_std") or 0.0),
            )
        )
    return ResetPoseMixtureSpec(
        body_name=params.get("body_name"),
        modes=tuple(modes),
        clamp_joint_positions=params.get("clamp_joint_positions") is not False,
    )


def parse_push_root_velocity(params: dict[str, Any], *, field_name: str) -> PushRootVelocitySpec:
    reject_issues("push_root_velocity", check_recovery_component("push_root_velocity", params), field_name=field_name)
    low, high = params["interval_range_s"]
    return PushRootVelocitySpec(
        body_name=params.get("body_name"),
        interval_range_s=(float(low), float(high)),
        velocity_range={
            axis: (float(pair[0]), float(pair[1])) for axis, pair in params["velocity_range"].items()
        },
    )


def parse_event_param_curriculum(
    params: dict[str, Any],
    *,
    events: list[dict[str, Any]],
    steps_per_iteration: int,
    field_name: str,
) -> EventParamCurriculumSpec:
    reject_issues(
        "event_param_curriculum",
        check_recovery_component("event_param_curriculum", params, events=events),
        field_name=field_name,
    )
    if isinstance(steps_per_iteration, bool) or not isinstance(steps_per_iteration, int) or steps_per_iteration < 1:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"steps_per_iteration must be a positive integer (got {steps_per_iteration!r})",
            "num_steps_per_env",
        )
    parameter = params["parameter"]
    target = next(item for item in events if item.get("name") == params["target_event"])
    mode_names: tuple[str, ...] = ()
    if parameter == "mode_weights":
        mode_names = tuple(mixture_mode_names(target["params"]) or ())
    stages: list[CurriculumStage] = []
    for index, stage in enumerate(params["stages"]):
        if int(stage["iteration"]) * steps_per_iteration > MAX_CURRICULUM_STEP:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"stage iteration {stage['iteration']} * num_steps_per_env {steps_per_iteration} exceeds "
                f"{MAX_CURRICULUM_STEP} env steps",
                f"{field_name}.params.stages[{index}].iteration",
            )
        value: float | tuple[float, ...]
        if parameter == "mode_weights":
            value = tuple(float(stage["value"][name]) for name in mode_names)
        elif parameter in ("kp_scale_range", "friction_scale_range"):
            value = (float(stage["value"][0]), float(stage["value"][1]))
        else:
            value = float(stage["value"])
        stages.append(
            CurriculumStage(
                iteration=int(stage["iteration"]),
                step=int(stage["iteration"]) * steps_per_iteration,
                value=value,
            )
        )
    return EventParamCurriculumSpec(
        target_event=params["target_event"],
        parameter=parameter,
        interpolation=params.get("interpolation") or "linear",
        stages=tuple(stages),
        mode_names=mode_names,
        boundary=params.get("boundary") or "at",
    )


def evaluate_event_curriculum(
    stages: tuple[CurriculumStage, ...],
    interpolation: str,
    step: int,
    boundary: str = "at",
) -> float | tuple[float, ...]:
    """Value of the schedule at env step ``step`` (clamped before the first / after the last stage)."""
    if boundary == "after":
        step -= 1  # a stage applies only once the counter exceeds its step
    if step <= stages[0].step:
        return stages[0].value
    if step >= stages[-1].step:
        return stages[-1].value
    upper = next(index for index, stage in enumerate(stages) if stage.step > step)
    lo, hi = stages[upper - 1], stages[upper]
    if interpolation == "step":
        return lo.value
    alpha = (step - lo.step) / (hi.step - lo.step)  # exact int true division, no float() overflow
    if isinstance(lo.value, tuple):
        assert isinstance(hi.value, tuple)
        return tuple(a + alpha * (b - a) for a, b in zip(lo.value, hi.value, strict=True))
    assert not isinstance(hi.value, tuple)
    return lo.value + alpha * (hi.value - lo.value)


def parse_orientation_progress(params: dict[str, Any], *, field_name: str) -> ProgressRewardSpec:
    reject_issues("orientation_progress", check_recovery_component("orientation_progress", params), field_name=field_name)
    return ProgressRewardSpec(
        body_name=params.get("body_name"),
        active_below_upright=_opt_float(params, "active_below_upright"),
        max_delta=_opt_float(params, "max_delta"),
    )


def parse_height_progress(params: dict[str, Any], *, field_name: str) -> ProgressRewardSpec:
    reject_issues("height_progress", check_recovery_component("height_progress", params), field_name=field_name)
    return ProgressRewardSpec(
        body_name=params.get("body_name"),
        target_height=float(params["target_height"]),
        min_height=_opt_float(params, "min_height"),
        max_delta=_opt_float(params, "max_delta"),
    )


def parse_upward_velocity(params: dict[str, Any], *, field_name: str) -> UpwardVelocitySpec:
    reject_issues("upward_velocity", check_recovery_component("upward_velocity", params), field_name=field_name)
    return UpwardVelocitySpec(
        body_name=params.get("body_name"),
        max_height=_opt_float(params, "max_height"),
        min_tilt_rad=_opt_float(params, "min_tilt_rad"),
        max_velocity=_opt_float(params, "max_velocity"),
    )


def _parse_condition(
    component_type: str, params: dict[str, Any], *, field_name: str
) -> StateConditionSpec:
    reject_issues(component_type, check_recovery_component(component_type, params), field_name=field_name)
    return StateConditionSpec(
        body_name=params.get("body_name"),
        upright_below=_opt_float(params, "upright_below"),
        upright_above=_opt_float(params, "upright_above"),
        height_below=_opt_float(params, "height_below"),
        height_above=_opt_float(params, "height_above"),
        hold_steps=int(params.get("hold_steps") or 1),
        mode=str(params.get("mode") or "once"),
    )


def parse_state_condition_penalty(params: dict[str, Any], *, field_name: str) -> StateConditionSpec:
    return _parse_condition("state_condition_penalty", params, field_name=field_name)


def parse_recovery_success_bonus(params: dict[str, Any], *, field_name: str) -> StateConditionSpec:
    return _parse_condition("recovery_success_bonus", params, field_name=field_name)


def check_recovery_task_graph(
    events: list[dict[str, Any]],
    *,
    robot_xy_range_set: bool,
) -> None:
    """Raise ``SpecRejected`` for cross-event conflicts (see ``check_recovery_event_graph``)."""
    problems = check_recovery_event_graph(events, robot_xy_range_set=robot_xy_range_set)
    if problems:
        index, issue = problems[0]
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", issue.message, f"events.{events[index].get('name')}")
