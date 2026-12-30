"""Pure TaskRevision checks used by the mjlab translator (no torch / mjlab / warp)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import struct
from pathlib import Path
from typing import Any

from orbit_engine_mjlab.dr_params import check_friction_flags, check_supply_fields
from orbit_engine_mjlab.observation_params import CORRUPTION_FLAGS
from orbit_engine_mjlab.smoke_spec import SpecRejected, ensure_within_root

_MUJOCO_PLANE_FRICTION = 1.0
_FRICTION_TOL = 1e-6
_DT_TOL = 1e-6
_QUAT_NORM_SQ_MIN = 1e-12
DEFAULT_MAX_EPISODE_STEPS = 1000
MAX_UNIFORM_VECTOR_DIM = 64

SUPPORTED_SCENE_RANDOMIZATION_FIELDS: tuple[str, ...] = (
    "friction_range",
    "gravity_z_range",
    "robot_xy_range",
)
# Not a range: keeps ORW-83 domain randomization on during evaluation and export.
SCENE_EVALUATION_DR_FLAG = "domain_randomization"
# Booleans (not ranges): the ORW-83 flag and the two ORW-80 observation flags.
SCENE_BOOL_FLAGS = (SCENE_EVALUATION_DR_FLAG, *CORRUPTION_FLAGS)


@dataclass(frozen=True)
class SceneRandomizationRanges:
    friction_range: tuple[float, float] | None = None
    robot_xy_range: tuple[float, float] | None = None
    gravity_z_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class RewardWeightSchedule:
    target_name: str
    start_weight: float
    end_weight: float
    start_iteration: int
    end_iteration: int
    start_step: int
    end_step: int


@dataclass(frozen=True)
class UniformVectorCommandParams:
    dimension: int
    low: tuple[float, ...]
    high: tuple[float, ...]
    resampling_time_range: tuple[float, float]


def _is_non_empty_range(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, dict, set, str)):
        return len(value) > 0
    return True


def _finite_float(value: Any, *, field_name: str, target: str, code: str = "UNSUPPORTED_BY_ENGINE") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecRejected(code, f"{field_name} must be a finite number (got {value!r})", target)
    try:
        numeric = float(value)
    except OverflowError:
        numeric = math.inf
    if not math.isfinite(numeric):
        raise SpecRejected(code, f"{field_name} must be a finite number (got {value!r})", target)
    return numeric


def validate_range_pair(
    value: Any,
    *,
    field_name: str,
    target: str | None = None,
    non_negative: bool = False,
    code: str = "UNSUPPORTED_BY_ENGINE",
) -> tuple[float, float]:
    """Validate a finite ``[low, high]`` numeric range with ``low <= high``."""
    err_target = field_name if target is None else target
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SpecRejected(code, f"{field_name} must be a [low, high] pair", err_target)
    low = _finite_float(value[0], field_name=f"{field_name}[0]", target=err_target, code=code)
    high = _finite_float(value[1], field_name=f"{field_name}[1]", target=err_target, code=code)
    if low > high:
        raise SpecRejected(code, f"{field_name} low ({low}) must be <= high ({high})", err_target)
    if non_negative and low < 0.0:
        raise SpecRejected(code, f"{field_name} low ({low}) must be >= 0.0", err_target)
    return (low, high)


def parse_scale_range(
    value: Any,
    *,
    default: tuple[float, float],
    field_name: str,
) -> tuple[float, float]:
    """Validate a non-negative randomization scale range, falling back to ``default``."""
    if value is None:
        return default
    return validate_range_pair(value, field_name=field_name, target=field_name, non_negative=True)


def parse_scene_randomization(scene: dict[str, Any]) -> SceneRandomizationRanges:
    """Validate ``scene.randomization`` fields and reject unknown keys."""
    randomization = scene.get("randomization")
    if randomization is None:
        return SceneRandomizationRanges()
    if not isinstance(randomization, dict):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "scene.randomization must be an object",
            "scene.randomization",
        )

    for name in SCENE_BOOL_FLAGS:
        flag = randomization.get(name)
        if flag is not None and not isinstance(flag, bool):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"scene.randomization.{name} must be a boolean",
                f"scene.randomization.{name}",
            )
    unknown_keys = sorted(
        key
        for key in randomization
        if key not in SUPPORTED_SCENE_RANDOMIZATION_FIELDS and key not in SCENE_BOOL_FLAGS
    )
    for key in unknown_keys:
        if _is_non_empty_range(randomization[key]):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"mjlab translator does not execute scene.randomization.{key}",
                f"scene.randomization.{key}",
            )

    friction_raw = randomization.get("friction_range")
    friction_range = (
        None
        if friction_raw is None
        else validate_range_pair(
            friction_raw,
            field_name="scene.randomization.friction_range",
            target="scene.randomization.friction_range",
            non_negative=True,
        )
    )

    robot_xy_raw = randomization.get("robot_xy_range")
    robot_xy_range = (
        None
        if robot_xy_raw is None
        else validate_range_pair(
            robot_xy_raw,
            field_name="scene.randomization.robot_xy_range",
            target="scene.randomization.robot_xy_range",
            non_negative=False,
        )
    )

    gravity_z_raw = randomization.get("gravity_z_range")
    gravity_z_range = (
        None
        if gravity_z_raw is None
        else validate_range_pair(
            gravity_z_raw,
            field_name="scene.randomization.gravity_z_range",
            target="scene.randomization.gravity_z_range",
            non_negative=False,
        )
    )

    return SceneRandomizationRanges(
        friction_range=friction_range,
        robot_xy_range=robot_xy_range,
        gravity_z_range=gravity_z_range,
    )


def parse_reward_weight_curriculum(
    params: dict[str, Any],
    *,
    reward_names: set[str] | frozenset[str],
    steps_per_iteration: int,
) -> RewardWeightSchedule:
    """Validate ``reward_weight_curriculum`` params and convert iterations to env steps."""
    target_name = params.get("target_name")
    if not isinstance(target_name, str) or not target_name.strip():
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            "reward_weight_curriculum requires a non-empty target_name",
            "target_name",
        )
    if target_name not in reward_names:
        raise SpecRejected(
            "NAME_MISSING",
            f"reward_weight_curriculum target_name not found in rewards: {target_name}",
            target_name,
        )

    if "start_weight" not in params or params["start_weight"] is None:
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            "reward_weight_curriculum requires start_weight",
            "start_weight",
        )
    if "end_weight" not in params or params["end_weight"] is None:
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            "reward_weight_curriculum requires end_weight",
            "end_weight",
        )
    start_weight = _finite_float(
        params["start_weight"],
        field_name="start_weight",
        target="start_weight",
    )
    end_weight = _finite_float(
        params["end_weight"],
        field_name="end_weight",
        target="end_weight",
    )

    raw_start_iter = params.get("start_iteration", 0)
    if isinstance(raw_start_iter, bool) or not isinstance(raw_start_iter, int) or raw_start_iter < 0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"start_iteration must be a non-negative integer (got {raw_start_iter!r})",
            "start_iteration",
        )
    raw_end_iter = params.get("end_iteration")
    if isinstance(raw_end_iter, bool) or not isinstance(raw_end_iter, int) or raw_end_iter < raw_start_iter:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            (
                f"end_iteration must be an integer >= start_iteration ({raw_start_iter}) "
                f"(got {raw_end_iter!r})"
            ),
            "end_iteration",
        )

    if isinstance(steps_per_iteration, bool) or not isinstance(steps_per_iteration, int) or steps_per_iteration < 1:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"steps_per_iteration must be a positive integer (got {steps_per_iteration!r})",
            "num_steps_per_env",
        )

    return RewardWeightSchedule(
        target_name=target_name,
        start_weight=start_weight,
        end_weight=end_weight,
        start_iteration=raw_start_iter,
        end_iteration=raw_end_iter,
        start_step=raw_start_iter * steps_per_iteration,
        end_step=raw_end_iter * steps_per_iteration,
    )


def compute_curriculum_weight(
    step: int,
    *,
    start_weight: float,
    end_weight: float,
    start_step: int,
    end_step: int,
) -> float:
    """Linearly interpolate a reward weight from ``start_weight`` to ``end_weight``."""
    if step >= end_step:
        return float(end_weight)
    if step <= start_step or end_step <= start_step:
        return float(start_weight)
    alpha = float(step - start_step) / float(end_step - start_step)
    return float(start_weight + alpha * (end_weight - start_weight))


def float_pair(value: Any, *, default: tuple[float, float], field_name: str) -> tuple[float, float]:
    if value is None:
        return default
    return validate_range_pair(value, field_name=field_name, target=field_name, non_negative=False)


def parse_finite_float(
    value: Any,
    *,
    default: float,
    field_name: str,
    target: str | None = None,
) -> float:
    """Validate an optional finite float, falling back to ``default``."""
    if value is None:
        return float(default)
    return _finite_float(value, field_name=field_name, target=field_name if target is None else target)


def parse_limit_angle(
    value: Any,
    *,
    default: float = 1.0,
    field_name: str = "bad_orientation.limit_angle",
) -> float:
    """Validate an optional tilt angle in ``(0, pi]``, falling back to ``default``."""
    if value is None:
        return float(default)
    angle = _finite_float(value, field_name=field_name, target=field_name)
    if not (0.0 < angle <= math.pi):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be in (0, pi] (got {angle})",
            field_name,
        )
    return angle


def parse_vec3(
    value: Any,
    *,
    default: tuple[float, float, float],
    field_name: str,
    positive: bool = False,
) -> tuple[float, float, float]:
    """Validate a ``{x, y, z}`` dict of finite (optionally positive) floats."""
    if value is None:
        return default
    if not isinstance(value, dict):
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name} must be an object", field_name)
    axes = ("x", "y", "z")
    parsed: list[float] = []
    for axis, fallback in zip(axes, default, strict=True):
        raw = value.get(axis)
        axis_target = f"{field_name}.{axis}"
        if raw is None:
            num = float(fallback)
        elif positive:
            num = parse_positive_float(raw, default=fallback, field_name=axis_target)
        else:
            num = _finite_float(raw, field_name=axis_target, target=axis_target)
        parsed.append(num)
    return (parsed[0], parsed[1], parsed[2])


def parse_quat(
    value: Any,
    *,
    field_name: str,
) -> tuple[float, float, float, float]:
    """Validate a ``{w, x, y, z}`` quaternion with finite components and non-zero norm."""
    if value is None:
        return (1.0, 0.0, 0.0, 0.0)
    if not isinstance(value, dict):
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name} must be an object", field_name)
    defaults = (("w", 1.0), ("x", 0.0), ("y", 0.0), ("z", 0.0))
    coords: list[float] = []
    for axis, fallback in defaults:
        raw = value.get(axis)
        axis_target = f"{field_name}.{axis}"
        num = (
            float(fallback)
            if raw is None
            else _finite_float(raw, field_name=axis_target, target=axis_target)
        )
        coords.append(num)
    norm_sq = sum(c * c for c in coords)
    if not math.isfinite(norm_sq) or norm_sq <= _QUAT_NORM_SQ_MIN:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be a non-zero quaternion (norm^2 > {_QUAT_NORM_SQ_MIN})",
            field_name,
        )
    return (coords[0], coords[1], coords[2], coords[3])


def resolve_decimation(task_revision: dict[str, Any], *, timestep: float) -> int:
    """Read TaskRevision.decimation and reject invalid timestep / control_dt mismatches."""
    timestep_f = parse_positive_float(
        timestep,
        default=0.005,
        field_name="scene.physics.timestep",
    )
    raw = task_revision.get("decimation", 4)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"decimation must be a positive integer (got {raw!r})",
            "decimation",
        )
    decimation = int(raw)

    control_dt = task_revision.get("control_dt")
    if control_dt is not None:
        control_dt_f = parse_positive_float(
            control_dt,
            default=timestep_f * float(decimation),
            field_name="control_dt",
        )
        expected = timestep_f * float(decimation)
        if not math.isfinite(expected) or abs(control_dt_f - expected) > _DT_TOL:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                (
                    f"control_dt={control_dt_f} != timestep*decimation="
                    f"{timestep_f}*{decimation}={expected}"
                ),
                "decimation",
            )
    return decimation


# Scene foundations (PET-197). Mirrors the pydantic models in backend tasks/scene.py; both are
# checked against backend/tests/fixtures/scene_foundation_cases.json.
def _scene_reject(target: str, message: str) -> SpecRejected:
    return SpecRejected("UNSUPPORTED_BY_ENGINE", f"{target} {message}", target)


def _fields(raw: Any, rules: dict[str, Any], target: str, *, required: tuple[str, ...] = ()) -> dict[str, Any]:
    """Validate an object against ``{key: rule(value, target)}``; returns only the given keys."""
    if not isinstance(raw, dict):
        raise _scene_reject(target, "must be an object")
    for key in raw:
        if key not in rules:
            raise _scene_reject(f"{target}.{key}", "is not a supported field")
    for key in required:
        if key not in raw:
            raise _scene_reject(f"{target}.{key}", "is required")
    return {key: rules[key](value, f"{target}.{key}") for key, value in raw.items()}


def _optional(rule: Any) -> Any:
    return lambda value, target: None if value is None else rule(value, target)


def _int_in(lo: int, hi: int) -> Any:
    def rule(value: Any, target: str) -> int:
        if type(value) is not int or not lo <= value <= hi:
            raise _scene_reject(target, f"must be an integer in [{lo}, {hi}]")
        return value

    return rule


def _float_in(lo: float, hi: float, *, exclusive_lo: bool = False) -> Any:
    def rule(value: Any, target: str) -> float:
        number = _finite_float(value, field_name=target, target=target)
        if not (lo < number if exclusive_lo else lo <= number) or number > hi:
            raise _scene_reject(target, f"is out of range {'(' if exclusive_lo else '['}{lo}, {hi}]")
        return number

    return rule


def _one_of(*choices: Any) -> Any:
    def rule(value: Any, target: str) -> Any:
        if type(value) is not type(choices[0]) or value not in choices:
            raise _scene_reject(target, f"must be one of {list(choices)}")
        return value

    return rule


def _name(value: Any, target: str) -> str:
    if not isinstance(value, str) or not value:
        raise _scene_reject(target, "must be a non-empty string")
    return value


def _names(max_items: int, *, regex: bool = False) -> Any:
    def rule(value: Any, target: str) -> tuple[str, ...]:
        if not isinstance(value, list) or not 1 <= len(value) <= max_items:
            raise _scene_reject(target, f"must be a list of 1 to {max_items} names")
        names = tuple(_name(item, target) for item in value)
        if len(set(names)) != len(names):
            raise _scene_reject(target, "names must be unique")
        if regex:
            for item in names:
                try:
                    re.compile(item)
                except re.error as exc:
                    raise _scene_reject(target, f"has an invalid regex {item!r}: {exc}") from exc
        return names

    return rule


def _friction(value: Any, target: str) -> tuple[float, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= 3:
        raise _scene_reject(target, "must be a list of 1 to 3 numbers")
    return tuple(_float_in(0.0, 100.0)(item, target) for item in value)


def _object(rules: dict[str, Any], *, required: tuple[str, ...] = (), defaults: dict[str, Any] | None = None) -> Any:
    def rule(value: Any, target: str) -> dict[str, Any]:
        return {**(defaults or {}), **_fields(value, rules, target, required=required)}

    return rule


_SENSOR_RULES = {
    "feet_contact": _optional(_object({"geom_names": _names(8)}, required=("geom_names",))),
    "self_collision": _optional(_object({"body_name": _name}, required=("body_name",))),
    "foot_height": _optional(
        _object(
            {
                "site_names": _names(8),
                "ring_radius": _float_in(0.0, 1.0, exclusive_lo=True),
                "ring_samples": _int_in(1, 32),
                "max_distance": _float_in(0.0, 10.0, exclusive_lo=True),
            },
            required=("site_names",),
            defaults={"ring_radius": 0.04, "ring_samples": 2, "max_distance": 1.0},
        )
    ),
    "angular_momentum": _optional(_object({"body_name": _name}, required=("body_name",))),
}
_OVERRIDE_RULES = {
    "geom_names": _names(64, regex=True),
    "contype": _optional(_int_in(0, 2**30)),
    "conaffinity": _optional(_int_in(0, 2**30)),
    "condim": _optional(_one_of(1, 3, 4, 6)),
    "priority": _optional(_int_in(0, 1000)),
    "friction": _optional(_friction),
}


def _overrides(value: Any, target: str) -> tuple[dict[str, Any], ...]:
    if not isinstance(value, list) or len(value) > 16:
        raise _scene_reject(target, "must be a list of at most 16 objects")
    rule = _object(_OVERRIDE_RULES, required=("geom_names",))
    parsed = tuple(rule(item, f"{target}.{idx}") for idx, item in enumerate(value))
    patterns = [p for item in parsed for p in item["geom_names"]]
    if len(set(patterns)) != len(patterns):
        raise _scene_reject(target, "a geom_names pattern may appear in only one override")
    return parsed


_FOUNDATION_RULES = {
    "sensors": _object(_SENSOR_RULES),
    "collisions": _object(
        {
            **_OVERRIDE_RULES,
            "contype": _int_in(0, 2**30),
            "conaffinity": _int_in(0, 2**30),
            "condim": _one_of(1, 3, 4, 6),
            "priority": _int_in(0, 1000),
            "disable_other_geoms": _one_of(True, False),
            "overrides": _overrides,
        },
        required=("geom_names",),
        defaults={
            "contype": 1,
            "conaffinity": 1,
            "condim": 3,
            "priority": 0,
            "friction": None,
            "disable_other_geoms": True,
            "overrides": (),
        },
    ),
    "solver": _object(
        {
            "iterations": _optional(_int_in(1, 1000)),
            "ls_iterations": _optional(_int_in(1, 1000)),
            "ccd_iterations": _optional(_int_in(1, 1000)),
            "impratio": _optional(_float_in(0.0, 1000.0, exclusive_lo=True)),
            "integrator": _optional(_one_of("euler", "implicitfast")),
            "cone": _optional(_one_of("pyramidal", "elliptic")),
            "solver": _optional(_one_of("newton", "cg")),
            "nconmax": _optional(_int_in(1, 4096)),
            "njmax": _optional(_int_in(1, 16384)),
            "contact_sensor_maxmatch": _optional(_int_in(1, 4096)),
        }
    ),
    "soft_joint_pos_limit_factor": _float_in(0.0, 1.0, exclusive_lo=True),
}


def parse_scene_foundations(scene: dict[str, Any]) -> dict[str, Any]:
    """Validated ``sensors`` / ``collisions`` / ``solver`` / soft limit factor; unset keys are absent."""
    out = {
        key: rule(scene[key], f"scene.{key}")
        for key, rule in _FOUNDATION_RULES.items()
        if scene.get(key) is not None
    }
    # What the scene alone decides; model-dependent rules are in check_collision_geoms.
    col = out.get("collisions")
    if col is None:
        return out
    if col["disable_other_geoms"] and not (
        col["contype"] or col["conaffinity"] or any(o.get("contype") or o.get("conaffinity") for o in col["overrides"])
    ):
        raise _scene_reject("scene.collisions", "disables every robot geom")
    for name in _feet_geoms(out):
        if _matches(col["geom_names"], name):
            if not _touches_terrain(col, name):
                raise _scene_reject("scene.collisions", f"leaves feet_contact geom {name!r} without terrain contact")
        elif col["disable_other_geoms"]:
            raise _scene_reject("scene.collisions", f"disables feet_contact geom {name!r}")
    return out


def _feet_geoms(foundations: dict[str, Any]) -> tuple[str, ...]:
    feet = (foundations.get("sensors") or {}).get("feet_contact")
    return feet["geom_names"] if feet else ()


def _matches(patterns: tuple[str, ...], name: str) -> bool:
    return any(re.match(pattern, name) for pattern in patterns)


def _touches_terrain(col: dict[str, Any], name: str) -> bool:
    """Effective contype/conaffinity bit 1 (the terrain's) for a geom in the base set."""

    def value(key: str) -> int:
        for item in col["overrides"]:
            if item.get(key) is not None and _matches(item["geom_names"], name):
                return item[key]
        return col[key]

    return bool((value("contype") | value("conaffinity")) & 1)


def check_collision_geoms(foundations: dict[str, Any], geoms: dict[str, tuple[int, int]]) -> None:
    """Reject collision setups that would silently lose contacts on this model.

    ``geoms`` maps each named MJCF geom to its (contype, conaffinity). The backend applies the
    same rules (tasks/scene.check_scene_collision_geoms) with a collides / does-not flag.
    """
    col = foundations.get("collisions")
    base: list[str] = []
    if col is not None:
        base = [name for name in geoms if _matches(col["geom_names"], name)]
        for pattern in col["geom_names"]:
            if not any(re.match(pattern, name) for name in geoms):
                raise _scene_reject("scene.collisions.geom_names", f"pattern {pattern!r} matches no geom")
        if not any(any(geoms[name]) for name in base):
            raise _scene_reject("scene.collisions.geom_names", "patterns match only non-collision geoms")
        for idx, item in enumerate(col["overrides"]):
            for pattern in item["geom_names"]:
                if not any(re.match(pattern, name) for name in base):
                    raise _scene_reject(
                        f"scene.collisions.overrides.{idx}.geom_names",
                        f"pattern {pattern!r} matches no geom selected by collisions.geom_names",
                    )
        if col["disable_other_geoms"] and not any(_touches_terrain(col, name) for name in base):
            raise _scene_reject("scene.collisions", "no robot geom can touch the terrain")
    for name in _feet_geoms(foundations):
        if name not in geoms:
            collides = False
        elif col is not None and name in base:
            collides = _touches_terrain(col, name)
        else:
            contype, conaffinity = geoms[name]
            collides = bool((contype | conaffinity) & 1) and not (col is not None and col["disable_other_geoms"])
        if not collides:
            raise _scene_reject(
                "scene.sensors.feet_contact.geom_names", f"geom {name!r} is missing or does not collide"
            )


def reject_unsupported_scene_fields(scene: dict[str, Any]) -> None:
    """Validate scene numerics/randomization ranges, reject scene.target, and constrain ground.friction."""
    parse_scene_randomization(scene)
    parse_scene_terrain(scene)
    parse_scene_foundations(scene)

    if scene.get("target") is not None:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "mjlab translator does not execute scene.target",
            "scene.target",
        )

    physics = scene.get("physics")
    if isinstance(physics, dict):
        if "timestep" in physics and physics["timestep"] is not None:
            parse_positive_float(
                physics["timestep"],
                default=0.005,
                field_name="scene.physics.timestep",
            )
        if "gravity" in physics and physics["gravity"] is not None:
            parse_vec3(
                physics["gravity"],
                default=(0.0, 0.0, -9.81),
                field_name="scene.physics.gravity",
            )

    robot_init = scene.get("robot_init")
    if isinstance(robot_init, dict):
        if robot_init.get("position") is not None:
            parse_vec3(
                robot_init["position"],
                default=(0.0, 0.0, 0.0),
                field_name="scene.robot_init.position",
            )
        if robot_init.get("orientation") is not None:
            parse_quat(
                robot_init["orientation"],
                field_name="scene.robot_init.orientation",
            )
        jpos = robot_init.get("joint_positions")
        if isinstance(jpos, dict):
            for jname, jval in jpos.items():
                _finite_float(
                    jval,
                    field_name=f"scene.robot_init.joint_positions.{jname}",
                    target=f"scene.robot_init.joint_positions.{jname}",
                )

    reset = scene.get("reset")
    if isinstance(reset, dict) and reset.get("fall_height") is not None:
        _finite_float(
            reset["fall_height"],
            field_name="scene.reset.fall_height",
            target="scene.reset.fall_height",
        )

    obstacles = scene.get("obstacles")
    if isinstance(obstacles, list):
        for idx, obs in enumerate(obstacles):
            if not isinstance(obs, dict):
                continue
            prefix = f"scene.obstacles[{idx}]"
            if obs.get("position") is not None:
                parse_vec3(
                    obs["position"],
                    default=(0.0, 0.0, 0.0),
                    field_name=f"{prefix}.position",
                )
            if obs.get("half_extents") is not None:
                parse_vec3(
                    obs["half_extents"],
                    default=(0.25, 0.25, 0.25),
                    field_name=f"{prefix}.half_extents",
                    positive=True,
                )
            if obs.get("orientation") is not None:
                parse_quat(
                    obs["orientation"],
                    field_name=f"{prefix}.orientation",
                )

    ground = scene.get("ground") or {}
    if isinstance(ground, dict):
        for size_key in ("size_x", "size_y"):
            if ground.get(size_key) is not None:
                parse_positive_float(
                    ground[size_key],
                    default=10.0,
                    field_name=f"scene.ground.{size_key}",
                )
        if ground.get("friction") is not None:
            friction = _finite_float(
                ground["friction"],
                field_name="scene.ground.friction",
                target="scene.ground.friction",
            )
            # mjlab 1.3.0 TerrainEntityCfg plane has no friction knob; MuJoCo plane default is 1.0.
            if abs(friction - _MUJOCO_PLANE_FRICTION) > _FRICTION_TOL:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    (
                        f"mjlab 1.3.0 cannot set plane friction; only friction={_MUJOCO_PLANE_FRICTION} "
                        f"is accepted (got {friction})"
                    ),
                    "scene.ground.friction",
                )


def resolve_mjcf_assets_dir(
    compiled_mjcf_path: Path,
    *,
    workspace_root: Path,
    model_assets_dir: Path | None = None,
) -> Path | None:
    """Resolve the model archive root holding external meshes/textures for a compiled MJCF."""
    workspace_resolved = workspace_root.resolve()
    if model_assets_dir is not None:
        resolved = ensure_within_root(
            model_assets_dir,
            workspace_resolved,
            field_name="model_assets_dir",
        )
        return resolved if resolved.is_dir() else None

    # ORBIT stores compiled revisions at models/<model_id>/revisions/<rev_id>/compiled.xml.
    # A revision may carry its own bundle at revisions/<rev_id>/original/ (ORW-74);
    # otherwise external meshes/textures remain under models/<model_id>/original/.
    if compiled_mjcf_path.parent.parent.name != "revisions":
        return None
    revision_dir = compiled_mjcf_path.parent
    revisions_root = revision_dir.parent
    revision_local = revision_dir / "original"
    if not revision_local.is_symlink() and revision_local.is_dir():
        resolved = revision_local.resolve()
        try:
            resolved.relative_to(workspace_resolved)
        except ValueError:
            return None
        return resolved

    # A revision that inherits another revision's bundle carries this marker; never
    # silently fall back to the base model original/ when model_assets_dir is absent.
    if (revision_dir / "source_bundle.json").is_file():
        raise SpecRejected(
            "PATH_ESCAPE",
            "revision inherits a source bundle; model_assets_dir is required",
            str(compiled_mjcf_path),
        )

    candidate = revisions_root.parent / "original"
    if candidate.is_symlink() or not candidate.is_dir():
        return None
    resolved = candidate.resolve()
    try:
        resolved.relative_to(workspace_resolved)
    except ValueError:
        return None
    return resolved


def collect_mjcf_assets(
    compiled_mjcf_path: Path,
    *,
    workspace_root: Path,
    model_assets_dir: Path | None = None,
) -> dict[str, bytes]:
    """Load non-XML model assets into a relative-path dict for ``mujoco.MjSpec.from_file``."""
    asset_root = resolve_mjcf_assets_dir(
        compiled_mjcf_path,
        workspace_root=workspace_root,
        model_assets_dir=model_assets_dir,
    )
    if asset_root is None:
        return {}

    workspace_resolved = workspace_root.resolve()
    assets: dict[str, bytes] = {}
    for entry in sorted(asset_root.rglob("*")):
        if entry.is_symlink() or not entry.is_file():
            continue
        if entry.suffix.lower() == ".xml":
            continue
        resolved_entry = entry.resolve()
        try:
            resolved_entry.relative_to(asset_root)
            resolved_entry.relative_to(workspace_resolved)
        except ValueError:
            continue
        rel = entry.relative_to(asset_root).as_posix()
        assets[rel] = entry.read_bytes()
    return assets


def _positive_int(value: Any, *, field_name: str, target: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be a positive integer (got {value!r})",
            target,
        )
    return value


def parse_positive_float(value: Any, *, default: float, field_name: str) -> float:
    """Validate an optional positive finite float, falling back to ``default``."""
    if value is None:
        return float(default)
    numeric = _finite_float(value, field_name=field_name, target=field_name)
    if numeric <= 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be > 0.0 (got {numeric})",
            field_name,
        )
    return numeric


def _clip_pair(value: Any, *, field_name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name} must be a [low, high] pair", field_name)
    low = _finite_float(value[0], field_name=f"{field_name}[0]", target=field_name)
    high = _finite_float(value[1], field_name=f"{field_name}[1]", target=field_name)
    if low >= high:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} requires low < high (got [{low}, {high}])",
            field_name,
        )
    return (low, high)


def resolve_action_clip(
    value: Any,
    *,
    joint_names: list[str],
    field_name: str,
) -> dict[str, tuple[float, float]] | None:
    """Resolve an ORBIT ``clip`` param to explicit per-joint ``{joint_name: (low, high)}`` bounds.

    Accepts a scalar symmetric limit, a ``[low, high]`` pair, or ``{joint_expr: [low, high]}``
    (``re.fullmatch`` regexes). Rejects non-finite values, ``low >= high``, expressions that
    match no controlled joint, and joints matched by more than one expression. Never drops a
    configured clip silently.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name} must be a number, pair, or mapping", field_name)
    rules: dict[str, tuple[float, float]]
    if isinstance(value, (int, float)):
        limit = _finite_float(value, field_name=field_name, target=field_name)
        if limit <= 0.0:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE", f"{field_name} scalar must be > 0.0 (got {limit})", field_name
            )
        rules = {".*": (-limit, limit)}
    elif isinstance(value, (list, tuple)):
        rules = {".*": _clip_pair(value, field_name=field_name)}
    elif isinstance(value, dict):
        if not value:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name} mapping must not be empty", field_name)
        rules = {}
        for expr, bounds in value.items():
            if not isinstance(expr, str) or not expr:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE", f"{field_name} keys must be non-empty strings", field_name
                )
            try:
                re.compile(expr)
            except re.error as exc:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE", f"{field_name} expression {expr!r} is invalid: {exc}", field_name
                ) from exc
            rules[expr] = _clip_pair(bounds, field_name=f"{field_name}[{expr!r}]")
    else:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name} must be a number, pair, or mapping", field_name)

    resolved: dict[str, tuple[float, float]] = {}
    for expr, bounds in rules.items():
        matched = [name for name in joint_names if re.fullmatch(expr, name)]
        if not matched:
            raise SpecRejected(
                "NAME_MISSING",
                f"{field_name} expression {expr!r} does not match any controlled joint",
                field_name,
            )
        for name in matched:
            if name in resolved:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"{field_name}: joint {name!r} is matched by more than one clip expression",
                    field_name,
                )
            resolved[name] = bounds
    return resolved


@dataclass(frozen=True)
class ActionScaleRandomizeParams:
    action_name: str | None
    scale_range: tuple[float, float]
    per_joint: bool


def parse_action_scale_randomize(params: dict[str, Any], *, field_name: str) -> ActionScaleRandomizeParams:
    """Validate ``action_scale_randomize`` params (``0 < low <= high``, finite)."""
    raw_range = params.get("scale_range")
    if raw_range is None:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name}.scale_range is required", field_name)
    low, high = validate_range_pair(raw_range, field_name=f"{field_name}.scale_range", non_negative=True)
    if low <= 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE", f"{field_name}.scale_range low ({low}) must be > 0.0", field_name
        )
    action_name = params.get("action_name")
    if action_name is not None and (not isinstance(action_name, str) or not action_name):
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name}.action_name must be a non-empty string", field_name)
    per_joint = params.get("per_joint", False)
    if not isinstance(per_joint, bool):
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name}.per_joint must be a boolean", field_name)
    return ActionScaleRandomizeParams(action_name=action_name, scale_range=(low, high), per_joint=per_joint)


def parse_action_runtime_scale_range(value: Any, *, field_name: str) -> tuple[float, float] | None:
    """Validate ``joint_position.runtime_scale_range`` (``0 < low <= high``, finite)."""
    if value is None:
        return None
    low, high = validate_range_pair(value, field_name=field_name, non_negative=True)
    if low <= 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} low ({low}) must be > 0.0",
            field_name,
        )
    return (low, high)


@dataclass(frozen=True)
class ActionOverLimitParams:
    action_name: str | None
    overshoot: float
    use_hardware_limits: bool


def parse_action_over_limit(params: dict[str, Any], *, field_name: str) -> ActionOverLimitParams:
    """Validate ``action_over_limit`` reward params (non-negative overshoot, bool flag)."""
    action_name = params.get("action_name")
    if action_name is not None and (not isinstance(action_name, str) or not action_name):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE", f"{field_name}.action_name must be a non-empty string", field_name
        )
    overshoot = parse_finite_float(
        params.get("overshoot"),
        default=0.3,
        field_name=f"{field_name}.overshoot",
    )
    if overshoot < 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE", f"{field_name}.overshoot must be >= 0.0 (got {overshoot})", field_name
        )
    use_hardware_limits = params.get("use_hardware_limits", False)
    if not isinstance(use_hardware_limits, bool):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name}.use_hardware_limits must be a boolean",
            field_name,
        )
    return ActionOverLimitParams(
        action_name=action_name,
        overshoot=overshoot,
        use_hardware_limits=use_hardware_limits,
    )


def resolve_target_body(
    params: dict[str, Any],
    *,
    base_body: str | None,
    bodies: set[str] | frozenset[str],
    component_type: str,
) -> str:
    """Resolve target body from ``params['body_name']`` or fallback ``role_binding.base_body``."""
    raw = params.get("body_name")
    if raw is not None:
        if not isinstance(raw, str) or not raw.strip():
            raise SpecRejected(
                "BINDING_INCOMPLETE",
                f"{component_type} body_name must be a non-empty string",
                f"{component_type}.body_name",
            )
        target_body = raw
    else:
        if not isinstance(base_body, str) or not base_body.strip():
            raise SpecRejected(
                "BINDING_INCOMPLETE",
                f"{component_type} requires body_name or role_binding.base_body",
                f"{component_type}.body_name",
            )
        target_body = base_body

    if target_body not in bodies:
        raise SpecRejected(
            "NAME_MISSING",
            f"{component_type} body not in compiled model: {target_body}",
            target_body,
        )
    return target_body


def resolve_reset_root_body(
    params: dict[str, Any],
    *,
    base_body: str | None,
    root_body: str | None,
    bodies: set[str] | frozenset[str],
    component_type: str = "reset_root_state",
) -> str:
    """Validate a root-only ``body_name`` (``reset_root_state`` by default); reject non-root bodies."""
    target_body = resolve_target_body(
        params,
        base_body=base_body,
        bodies=bodies,
        component_type=component_type,
    )
    if root_body is None or target_body != root_body:
        verb = "reset" if component_type != "push_root_velocity" else "push"
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            (
                f"{component_type} can only {verb} kinematic root body {root_body!r} "
                f"(got {target_body!r})"
            ),
            f"{component_type}.body_name",
        )
    return target_body


def resolve_max_episode_steps(task_revision: dict[str, Any]) -> int:
    """Unify ``scene.reset.max_episode_steps`` and ``time_out.params.max_episode_steps``.

    - If both are explicitly provided and unequal, reject with ``UNSUPPORTED_BY_ENGINE``.
    - If only one is provided, use it.
    - If neither is provided, default to ``DEFAULT_MAX_EPISODE_STEPS`` (1000).
    """
    scene_steps: int | None = None
    scene = task_revision.get("scene")
    if isinstance(scene, dict):
        reset = scene.get("reset")
        if isinstance(reset, dict) and reset.get("max_episode_steps") is not None:
            scene_steps = _positive_int(
                reset["max_episode_steps"],
                field_name="scene.reset.max_episode_steps",
                target="scene.reset.max_episode_steps",
            )

    timeout_steps: int | None = None
    terminations = task_revision.get("terminations") or []
    if isinstance(terminations, list):
        for item in terminations:
            if not isinstance(item, dict) or item.get("component_type") != "time_out":
                continue
            params = item.get("params") or {}
            if not isinstance(params, dict):
                continue
            raw_steps = params.get("max_episode_steps")
            if raw_steps is None:
                continue
            parsed = _positive_int(
                raw_steps,
                field_name="time_out.params.max_episode_steps",
                target="time_out.max_episode_steps",
            )
            if timeout_steps is not None and timeout_steps != parsed:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    (
                        f"conflicting time_out.params.max_episode_steps values: "
                        f"{timeout_steps} != {parsed}"
                    ),
                    "time_out.max_episode_steps",
                )
            timeout_steps = parsed

    if scene_steps is not None and timeout_steps is not None and scene_steps != timeout_steps:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            (
                f"conflicting max_episode_steps: scene.reset.max_episode_steps={scene_steps} "
                f"!= time_out.params.max_episode_steps={timeout_steps}"
            ),
            "scene.reset.max_episode_steps",
        )
    if scene_steps is not None:
        return scene_steps
    if timeout_steps is not None:
        return timeout_steps
    return DEFAULT_MAX_EPISODE_STEPS


def parse_uniform_vector_params(
    params: Any,
    *,
    field_prefix: str = "uniform_vector",
) -> UniformVectorCommandParams:
    """Validate ``uniform_vector`` command parameters."""
    if not isinstance(params, dict):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_prefix}.params must be an object",
            f"{field_prefix}.params",
        )
    raw_dim = params.get("dimension")
    if (
        isinstance(raw_dim, bool)
        or not isinstance(raw_dim, int)
        or not (1 <= raw_dim <= MAX_UNIFORM_VECTOR_DIM)
    ):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            (
                f"{field_prefix}.dimension must be an integer in "
                f"[1, {MAX_UNIFORM_VECTOR_DIM}] (got {raw_dim!r})"
            ),
            f"{field_prefix}.dimension",
        )

    def _parse_bound(raw: Any, *, name: str) -> tuple[float, ...]:
        if raw is None:
            return (0.0,) * raw_dim
        target = f"{field_prefix}.{name}"
        if not isinstance(raw, (list, tuple)) or len(raw) != raw_dim:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{target} must be a list of {raw_dim} finite numbers",
                target,
            )
        return tuple(
            _finite_float(item, field_name=f"{target}[{idx}]", target=target)
            for idx, item in enumerate(raw)
        )

    low_vals = _parse_bound(params.get("low"), name="low")
    high_vals = _parse_bound(params.get("high"), name="high")
    for idx, (lo, hi) in enumerate(zip(low_vals, high_vals, strict=True)):
        if lo > hi:
            bound_target = (
                f"{field_prefix}.high"
                if params.get("high") is not None
                else f"{field_prefix}.low"
            )
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{field_prefix} bound low[{idx}] ({lo}) must be <= high[{idx}] ({hi})",
                bound_target,
            )

    raw_rtr = params.get("resampling_time_range")
    if raw_rtr is None:
        resampling_time_range = (10.0, 10.0)
    else:
        rtr_target = f"{field_prefix}.resampling_time_range"
        resampling_time_range = validate_range_pair(
            raw_rtr,
            field_name=rtr_target,
            target=rtr_target,
            non_negative=False,
        )
        if resampling_time_range[0] <= 0.0:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{rtr_target} low ({resampling_time_range[0]}) must be > 0.0",
                rtr_target,
            )

    return UniformVectorCommandParams(
        dimension=raw_dim,
        low=low_vals,
        high=high_vals,
        resampling_time_range=resampling_time_range,
    )


def resolve_vector_command_name(
    params: Any,
    *,
    command_types: dict[str, str],
    field_prefix: str = "vector_commands",
) -> str:
    """Validate ``vector_commands.params.command_name`` against declared commands."""
    target = f"{field_prefix}.command_name"
    if not isinstance(params, dict):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_prefix} requires params.command_name",
            target,
        )
    raw_name = params.get("command_name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{target} must be a non-empty string",
            target,
        )
    if raw_name not in command_types:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{target} {raw_name!r} does not match any declared command",
            target,
        )
    if command_types[raw_name] != "uniform_vector":
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            (
                f"{target} {raw_name!r} references {command_types[raw_name]!r}, "
                "expected 'uniform_vector'"
            ),
            target,
        )
    return raw_name


def check_constant_reward_gpu_params(params: dict[str, Any]) -> float:
    """Validate ``constant_reward`` params for GPU execution; reject ``inject_non_finite=True``."""
    inject = params.get("inject_non_finite", False)
    if inject is not None and not isinstance(inject, bool):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"constant_reward.inject_non_finite must be a boolean (got {inject!r})",
            "constant_reward.inject_non_finite",
        )
    if inject is True:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "mjlab translator does not execute constant_reward.inject_non_finite=True (CPU debugger probe only)",
            "constant_reward.inject_non_finite",
        )
    return _finite_float(
        params.get("value", 0.0),
        field_name="constant_reward.value",
        target="constant_reward.value",
    )


MAX_ACTUATOR_DELAY_STEPS = 16
MAX_ACTUATOR_BACKLASH_RAD = 0.5
# Sub-control-step delay is expressed in physics steps (decimation substeps). The cap matches
# MAX_ACTUATOR_DELAY_STEPS control steps x decimation 4 so total latency stays bounded.
MAX_ACTUATOR_DELAY_PHYSICS_STEPS = 64
# Upper bounds for the optional actuator friction / joint-override parameters. They sit far
# below float32 limits even after squaring torques or multiplying by velocities, so accepted
# configs cannot overflow GPU float32 math.
MAX_ACTUATOR_JOINT_DAMPING = 1000.0
MAX_ACTUATOR_JOINT_FRICTIONLOSS = 1000.0
MAX_ACTUATOR_FRICTION_NM = 1000.0
# Lower bound keeps the divisor safely normal in float32 (1e-50 underflows to 0 -> 0/0 NaN).
MIN_ACTUATOR_STRIBECK_VELOCITY = 1e-3
MAX_ACTUATOR_STRIBECK_VELOCITY = 1000.0
MAX_ACTUATOR_STRIBECK_ALPHA = 16.0
MAX_ACTUATOR_LOAD_FRICTION_GAIN = 1000.0
MAX_ACTUATOR_LOAD_FRICTION_QUAD = 1000.0
ACTUATOR_MODEL_KINDS: frozenset[str] = frozenset(
    {"xml", "ideal_pd", "dc_motor", "parametric_servo"}
)
_ALLOWED_ACTUATOR_MODEL_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "target_names_expr",
        "kind",
        "stiffness",
        "damping",
        "effort_limit",
        "saturation_effort",
        "velocity_limit",
        "armature",
        "friction_viscous",
        "friction_coulomb",
        "back_emf_gain",
        "nominal_voltage",
        "operating_voltage",
        "voltage_sag_resistance",
        "torque_constant",
        "kp_scale",
        "kd_scale",
        "friction_scale",
        "friction_shape",
        "torque_speed_curve",
        "calibration",
        "delay_steps",
        "delay_steps_range",
        "delay_physics_steps",
        "delay_physics_steps_range",
        "backlash",
        "joint_damping",
        "joint_frictionloss",
        "friction_stribeck",
        "friction_stribeck_velocity",
        "friction_stribeck_alpha",
        "load_friction_motor",
        "load_friction_external",
        "load_friction_motor_stribeck",
        "load_friction_external_stribeck",
        "load_friction_motor_quad",
        "load_friction_external_quad",
        "supply_voltage_range",
        "voltage_sag_gain_range",
        "voltage_floor",
    }
)
_ALLOWED_BACKLASH_KEYS: frozenset[str] = frozenset(
    {
        "mode",
        "half_gap_rad",
        "half_gap_range",
        "half_gap_by_joint",
    }
)
_ALLOWED_ACTUATOR_DR_KEYS: frozenset[str] = frozenset(
    {
        "actuator_model_name",
        "kp_scale_range",
        "kd_scale_range",
        "voltage_range",
        "friction_scale_range",
        "delay_steps_range",
        "half_gap_range",
        "friction_shared",
        "scale_viscous",
    }
)
_ALLOWED_CALIBRATION_KEYS: frozenset[str] = frozenset(
    {
        "stiffness",
        "damping",
        "effort_limit",
        "saturation_effort",
        "velocity_limit",
        "armature",
        "friction_viscous",
        "friction_coulomb",
        "back_emf_gain",
        "nominal_voltage",
        "operating_voltage",
        "voltage_sag_resistance",
        "torque_constant",
        "torque_speed_curve",
    }
)


@dataclass(frozen=True)
class ActuatorBacklashSpec:
    """Validated pure-Python transmission backlash (deadband + hysteresis) config."""

    mode: str = "deadband_hysteresis"
    half_gap_rad: float = 0.0
    half_gap_range: tuple[float, float] | None = None
    half_gap_by_joint: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class ActuatorModelSpec:
    """Validated pure-Python actuator model specification for the mjlab translator."""

    name: str
    target_names_expr: tuple[str, ...]
    matched_joints: tuple[str, ...]
    kind: str
    stiffness: float | None = None
    damping: float | None = None
    effort_limit: float | None = None
    saturation_effort: float | None = None
    velocity_limit: float | None = None
    armature: float | None = None
    friction_viscous: float = 0.0
    friction_coulomb: float = 0.0
    back_emf_gain: float = 0.0
    nominal_voltage: float = 12.0
    operating_voltage: float = 12.0
    voltage_sag_resistance: float = 0.0
    torque_constant: float = 1.0
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    friction_scale: float = 1.0
    torque_speed_curve: tuple[tuple[float, float], ...] | None = None
    delay_steps: int = 0
    delay_steps_range: tuple[int, int] | None = None
    backlash: ActuatorBacklashSpec | None = None
    friction_shape: str | None = None
    joint_damping: float | None = None
    joint_frictionloss: float | None = None
    friction_stribeck: float | None = None
    friction_stribeck_velocity: float | None = None
    friction_stribeck_alpha: float | None = None
    load_friction_motor: float | None = None
    load_friction_external: float | None = None
    load_friction_motor_stribeck: float | None = None
    load_friction_external_stribeck: float | None = None
    load_friction_motor_quad: float | None = None
    load_friction_external_quad: float | None = None
    delay_physics_steps: int | None = None
    delay_physics_steps_range: tuple[int, int] | None = None
    supply_voltage_range: tuple[float, float] | None = None
    voltage_sag_gain_range: tuple[float, float] | None = None
    voltage_floor: float | None = None


@dataclass(frozen=True)
class ActuatorDynamicsRandomizeSpec:
    """Validated pure-Python ``actuator_dynamics_randomize`` specification."""

    actuator_model_name: str | None = None
    kp_scale_range: tuple[float, float] | None = None
    kd_scale_range: tuple[float, float] | None = None
    voltage_range: tuple[float, float] | None = None
    friction_scale_range: tuple[float, float] | None = None
    delay_steps_range: tuple[int, int] | None = None
    half_gap_range: tuple[float, float] | None = None
    friction_shared: bool = False
    scale_viscous: bool = True


def _parse_non_negative_float(value: Any, *, field_name: str) -> float:
    num = _finite_float(value, field_name=field_name, target=field_name)
    if num < 0.0:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name} must be >= 0.0 (got {num})", field_name)
    return num


def _parse_optional_bounded_float(
    value: Any,
    *,
    field_name: str,
    max_value: float,
    min_value: float = 0.0,
    strictly_positive: bool = False,
) -> float | None:
    if value is None:
        return None
    num = _finite_float(value, field_name=field_name, target=field_name)
    if strictly_positive and num <= 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be > 0.0 (got {num})",
            field_name,
        )
    if num < min_value:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be >= {min_value} (got {num})",
            field_name,
        )
    if num > max_value:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be <= {max_value} (got {num})",
            field_name,
        )
    return num


def _parse_optional_delay_physics_steps(value: Any, *, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be an integer in [0, {MAX_ACTUATOR_DELAY_PHYSICS_STEPS}]",
            field_name,
        )
    if not (0 <= value <= MAX_ACTUATOR_DELAY_PHYSICS_STEPS):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be in [0, {MAX_ACTUATOR_DELAY_PHYSICS_STEPS}] (got {value})",
            field_name,
        )
    return int(value)


def _parse_delay_physics_int_pair(value: Any, *, field_name: str) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
    ):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be a [min_lag, max_lag] integer pair",
            field_name,
        )
    lo, hi = int(value[0]), int(value[1])
    if lo < 0 or hi > MAX_ACTUATOR_DELAY_PHYSICS_STEPS or lo > hi:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must satisfy 0 <= min_lag <= max_lag <= "
            f"{MAX_ACTUATOR_DELAY_PHYSICS_STEPS} (got [{lo}, {hi}])",
            field_name,
        )
    return (lo, hi)


def _parse_delay_int_pair(value: Any, *, field_name: str) -> tuple[int, int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, int) for v in value)
    ):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be a [min_lag, max_lag] integer pair",
            field_name,
        )
    lo, hi = int(value[0]), int(value[1])
    if lo < 0 or hi > MAX_ACTUATOR_DELAY_STEPS or lo > hi:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must satisfy 0 <= min_lag <= max_lag <= {MAX_ACTUATOR_DELAY_STEPS} (got [{lo}, {hi}])",
            field_name,
        )
    return (lo, hi)


def _parse_torque_speed_curve(raw: Any, *, field_name: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must contain at least 2 [speed_rad_s, max_torque_nm] points",
            field_name,
        )
    points: list[tuple[float, float]] = []
    prev_speed = -1.0
    for idx, entry in enumerate(raw):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{field_name}[{idx}] must be a [speed_rad_s, max_torque_nm] pair",
                field_name,
            )
        speed = _parse_non_negative_float(entry[0], field_name=f"{field_name}[{idx}][0]")
        torque = _parse_non_negative_float(entry[1], field_name=f"{field_name}[{idx}][1]")
        if idx > 0 and speed <= prev_speed:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{field_name} speeds must be strictly increasing",
                field_name,
            )
        prev_speed = speed
        points.append((speed, torque))
    return tuple(points)


TERRAIN_KINDS = (
    "plane",
    "hf_random_uniform",
    "hf_pyramid_sloped",
    "hf_perlin_noise",
    "hf_wave",
    "box_random_grid",
)
# Keep in sync with orbit_backend.tasks.scene.TERRAIN_* (control plane cannot import the engine).
_TERRAIN_FIELDS = frozenset(
    {
        "kind",
        "size_x",
        "size_y",
        "num_rows",
        "num_cols",
        "border_width",
        "horizontal_scale",
        "vertical_scale",
        "platform_width",
        "amplitude_range",
        "slope_range",
        "difficulty_range",
        "seed",
        "num_waves",
        "grid_width",
    }
)
_TERRAIN_MIN_PATCH_SIZE_M = 1.0
_TERRAIN_MAX_PATCH_SIZE_M = 20.0
_TERRAIN_MAX_ROWS = 16
_TERRAIN_MAX_COLS = 16
_TERRAIN_MAX_PATCHES = 64
_TERRAIN_HORIZONTAL_SCALE = (0.02, 1.0)
_TERRAIN_VERTICAL_SCALE = (1e-4, 0.1)
_TERRAIN_MAX_TOTAL_HFIELD_CELLS = 2_000_000
_TERRAIN_MAX_TOTAL_BOX_GEOMS = 4096
_TERRAIN_MAX_ABS_AMPLITUDE_M = 2.0
_TERRAIN_MAX_SLOPE = 1.5
_TERRAIN_MAX_WAVES = 16
_TERRAIN_GRID_WIDTH = (0.05, 2.0)
_TERRAIN_MAX_SEED = 2**31 - 1
_TERRAIN_MAX_HEIGHT_UNITS = 30000
_TERRAIN_MAX_WAVE_AMPLITUDE_UNITS = 16000
_TERRAIN_MAX_RANDOM_UNIFORM_AMPLITUDE_UNITS = 9000
_TERRAIN_MAX_BOX_GRID_HEIGHT_M = 0.99
_TERRAIN_DEFAULT_BOX_BORDER_WIDTH_M = 0.25
_TERRAIN_MIN_HFIELD_SAMPLES_PER_AXIS = 8
_TERRAIN_MIN_RANDOM_UNIFORM_COARSE_SAMPLES = 4
_TERRAIN_RANDOM_UNIFORM_MAX_COARSE_SCALE_M = 0.25
_TERRAIN_RANDOM_UNIFORM_COARSE_DIVISOR = 8.0


def terrain_hfield_inner_pixels(size: float, border_width: float, horizontal_scale: float) -> int:
    """Heightfield samples along one axis inside the border, mirroring mjlab 1.3.0."""
    return int(size / horizontal_scale) - 2 * int(border_width / horizontal_scale)


def terrain_random_uniform_coarse_scale(
    size_x: float, size_y: float, border_width: float, horizontal_scale: float
) -> float:
    """Downsampled spacing passed to mjlab ``HfRandomUniformTerrainCfg.downsampled_scale``."""
    inner = min(size_x, size_y) - 2 * border_width
    return max(
        horizontal_scale,
        min(_TERRAIN_RANDOM_UNIFORM_MAX_COARSE_SCALE_M, inner / _TERRAIN_RANDOM_UNIFORM_COARSE_DIVISOR),
    )


def terrain_random_uniform_coarse_samples(
    size: float, border_width: float, horizontal_scale: float, coarse_scale: float
) -> int:
    """Coarse random samples along one axis, mirroring mjlab 1.3.0 HfRandomUniformTerrainCfg."""
    if int(border_width / horizontal_scale) > 0:
        inner_size = terrain_hfield_inner_pixels(size, border_width, horizontal_scale) * horizontal_scale
    else:
        inner_size = size
    return int(inner_size / coarse_scale)


@dataclass(frozen=True)
class TerrainSpec:
    """Validated procedural terrain parameters (only for non-plane terrains)."""

    kind: str
    size_x: float
    size_y: float
    num_rows: int
    num_cols: int
    border_width: float
    horizontal_scale: float
    vertical_scale: float
    platform_width: float
    amplitude_range: tuple[float, float] | None
    slope_range: tuple[float, float] | None
    difficulty_range: tuple[float, float]
    seed: int | None
    num_waves: int
    grid_width: float


def _terrain_reject(message: str, field: str) -> SpecRejected:
    return SpecRejected("UNSUPPORTED_BY_ENGINE", message, f"scene.terrain.{field}")


def _terrain_float(raw: dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    value = _finite_float(
        raw.get(key, default), field_name=f"scene.terrain.{key}", target=f"scene.terrain.{key}"
    )
    if not (lo <= value <= hi):
        raise _terrain_reject(f"scene.terrain.{key} must be in [{lo}, {hi}] (got {value})", key)
    return value


def _terrain_int(raw: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    value = raw.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _terrain_reject(f"scene.terrain.{key} must be an integer (got {value!r})", key)
    if not (lo <= value <= hi):
        raise _terrain_reject(f"scene.terrain.{key} must be in [{lo}, {hi}] (got {value})", key)
    return value


def parse_scene_terrain(scene: dict[str, Any]) -> TerrainSpec | None:
    """Parse and strictly validate ``scene.terrain``.

    Returns ``None`` when the terrain is absent or ``kind == "plane"`` (legacy flat-plane path).
    """
    raw = scene.get("terrain")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _terrain_reject("scene.terrain must be an object or null", "kind")
    unknown = sorted(set(raw) - _TERRAIN_FIELDS)
    if unknown:
        raise _terrain_reject(f"scene.terrain has unsupported fields: {', '.join(unknown)}", unknown[0])
    kind = raw.get("kind", "plane")
    if kind not in TERRAIN_KINDS:
        raise _terrain_reject(f"scene.terrain.kind {kind!r} is not one of {list(TERRAIN_KINDS)}", "kind")
    if kind == "plane":
        return None

    size_x = _terrain_float(raw, "size_x", 8.0, _TERRAIN_MIN_PATCH_SIZE_M, _TERRAIN_MAX_PATCH_SIZE_M)
    size_y = _terrain_float(raw, "size_y", 8.0, _TERRAIN_MIN_PATCH_SIZE_M, _TERRAIN_MAX_PATCH_SIZE_M)
    num_rows = _terrain_int(raw, "num_rows", 1, 1, _TERRAIN_MAX_ROWS)
    num_cols = _terrain_int(raw, "num_cols", 1, 1, _TERRAIN_MAX_COLS)
    patches = num_rows * num_cols
    if patches > _TERRAIN_MAX_PATCHES:
        raise _terrain_reject(f"num_rows * num_cols must be <= {_TERRAIN_MAX_PATCHES}", "num_rows")
    border_width = _terrain_float(raw, "border_width", 0.0, 0.0, _TERRAIN_MAX_PATCH_SIZE_M)
    horizontal_scale = _terrain_float(raw, "horizontal_scale", 0.1, *_TERRAIN_HORIZONTAL_SCALE)
    vertical_scale = _terrain_float(raw, "vertical_scale", 0.005, *_TERRAIN_VERTICAL_SCALE)
    platform_width = _terrain_float(raw, "platform_width", 1.0, 0.0, _TERRAIN_MAX_PATCH_SIZE_M)
    num_waves = _terrain_int(raw, "num_waves", 1, 1, _TERRAIN_MAX_WAVES)
    grid_width = _terrain_float(raw, "grid_width", 0.25, *_TERRAIN_GRID_WIDTH)

    def _pair(key: str, lo: float, hi: float) -> tuple[float, float] | None:
        value = raw.get(key)
        if value is None:
            return None
        low, high = validate_range_pair(
            value, field_name=f"scene.terrain.{key}", target=f"scene.terrain.{key}"
        )
        if low < lo or high > hi:
            raise _terrain_reject(f"scene.terrain.{key} must lie within [{lo}, {hi}]", key)
        return (low, high)

    amplitude_range = _pair("amplitude_range", -_TERRAIN_MAX_ABS_AMPLITUDE_M, _TERRAIN_MAX_ABS_AMPLITUDE_M)
    slope_range = _pair("slope_range", 0.0, _TERRAIN_MAX_SLOPE)
    difficulty_range = _pair("difficulty_range", 0.0, 1.0) or (0.0, 1.0)
    seed = raw.get("seed")
    if seed is not None:
        seed = _terrain_int(raw, "seed", 0, 0, _TERRAIN_MAX_SEED)

    if kind == "hf_pyramid_sloped":
        if slope_range is None:
            raise _terrain_reject("slope_range is required for kind 'hf_pyramid_sloped'", "slope_range")
        if amplitude_range is not None:
            raise _terrain_reject("amplitude_range is not valid for kind 'hf_pyramid_sloped'", "amplitude_range")
    else:
        if amplitude_range is None:
            raise _terrain_reject(f"amplitude_range is required for kind {kind!r}", "amplitude_range")
        if slope_range is not None:
            raise _terrain_reject("slope_range is only valid for kind 'hf_pyramid_sloped'", "slope_range")
        amp_low = amplitude_range[0]
        if kind in {"hf_perlin_noise", "box_random_grid"} and amp_low <= 0.0:
            raise _terrain_reject(f"amplitude_range low must be > 0 for kind {kind!r}", "amplitude_range")
        if kind in {"hf_random_uniform", "hf_wave"} and amp_low < 0.0:
            raise _terrain_reject(f"amplitude_range low must be >= 0 for kind {kind!r}", "amplitude_range")
        if kind == "box_random_grid" and amplitude_range[1] > _TERRAIN_MAX_BOX_GRID_HEIGHT_M:
            raise _terrain_reject(
                f"amplitude_range high must be <= {_TERRAIN_MAX_BOX_GRID_HEIGHT_M} m for kind "
                "'box_random_grid' (boxes are 1.0 m + noise tall)",
                "amplitude_range",
            )
    if kind in {"hf_pyramid_sloped", "box_random_grid"} and platform_width > min(size_x, size_y):
        raise _terrain_reject("platform_width must be <= min(size_x, size_y)", "platform_width")

    if kind == "box_random_grid":
        if platform_width <= 0.0:
            raise _terrain_reject("platform_width must be > 0 for kind 'box_random_grid'", "platform_width")
        if size_x != size_y:
            raise _terrain_reject("box_random_grid requires size_x == size_y", "size_y")
        border = border_width if border_width > 0 else _TERRAIN_DEFAULT_BOX_BORDER_WIDTH_M
        per_axis = int((size_x - 2 * border) / grid_width)
        if per_axis < 1 or size_x - per_axis * grid_width <= 0:
            raise _terrain_reject("grid_width/border_width leave no room for a box grid", "grid_width")
        # Per patch: grid cells + 4 border walls + 1 center platform.
        geoms = patches * (per_axis * per_axis + 5)
        if geoms > _TERRAIN_MAX_TOTAL_BOX_GEOMS:
            raise _terrain_reject(
                f"box_random_grid would create {geoms} geoms (limit {_TERRAIN_MAX_TOTAL_BOX_GEOMS})",
                "grid_width",
            )
    else:
        cells = int(size_x / horizontal_scale) * int(size_y / horizontal_scale) * patches
        if cells > _TERRAIN_MAX_TOTAL_HFIELD_CELLS:
            raise _terrain_reject(
                f"heightfield grid too large: {cells} cells exceeds {_TERRAIN_MAX_TOTAL_HFIELD_CELLS}",
                "horizontal_scale",
            )
        if border_width > 0 and border_width < horizontal_scale:
            raise _terrain_reject("border_width must be 0 or >= horizontal_scale", "border_width")
        for size in (size_x, size_y):
            if terrain_hfield_inner_pixels(size, border_width, horizontal_scale) < _TERRAIN_MIN_HFIELD_SAMPLES_PER_AXIS:
                raise _terrain_reject(
                    f"heightfield needs at least {_TERRAIN_MIN_HFIELD_SAMPLES_PER_AXIS} samples per axis "
                    "inside the border (reduce horizontal_scale/border_width or enlarge the patch)",
                    "horizontal_scale",
                )
        if kind == "hf_random_uniform":
            coarse = terrain_random_uniform_coarse_scale(size_x, size_y, border_width, horizontal_scale)
            for size in (size_x, size_y):
                if (
                    terrain_random_uniform_coarse_samples(size, border_width, horizontal_scale, coarse)
                    < _TERRAIN_MIN_RANDOM_UNIFORM_COARSE_SAMPLES
                ):
                    raise _terrain_reject(
                        f"hf_random_uniform needs at least {_TERRAIN_MIN_RANDOM_UNIFORM_COARSE_SAMPLES} "
                        "coarse samples per axis (reduce horizontal_scale or enlarge the patch)",
                        "horizontal_scale",
                    )
        # mjlab stores heightfield samples as int16 and computes (max - min) in int16.
        if kind == "hf_pyramid_sloped":
            assert slope_range is not None
            if slope_range[1] * size_x / 2.0 / vertical_scale > _TERRAIN_MAX_HEIGHT_UNITS:
                raise _terrain_reject(
                    "slope_range * size_x / vertical_scale exceeds the heightfield height range",
                    "vertical_scale",
                )
        elif kind in {"hf_wave", "hf_random_uniform"}:
            assert amplitude_range is not None
            limit = (
                _TERRAIN_MAX_WAVE_AMPLITUDE_UNITS
                if kind == "hf_wave"
                else _TERRAIN_MAX_RANDOM_UNIFORM_AMPLITUDE_UNITS
            )
            if amplitude_range[1] / vertical_scale > limit:
                raise _terrain_reject(
                    f"amplitude_range high / vertical_scale must be <= {limit} for kind {kind!r} "
                    "(heightfield samples are int16)",
                    "vertical_scale",
                )

    return TerrainSpec(
        kind=kind,
        size_x=size_x,
        size_y=size_y,
        num_rows=num_rows,
        num_cols=num_cols,
        border_width=border_width,
        horizontal_scale=horizontal_scale,
        vertical_scale=vertical_scale,
        platform_width=platform_width,
        amplitude_range=amplitude_range,
        slope_range=slope_range,
        difficulty_range=difficulty_range,
        seed=seed,
        num_waves=num_waves,
        grid_width=grid_width,
    )


def _parse_backlash(
    raw: Any,
    *,
    field_name: str,
    matched_joints: set[str] | frozenset[str] | list[str] | tuple[str, ...],
) -> ActuatorBacklashSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be an object",
            field_name,
        )
    unknown = sorted(set(raw) - _ALLOWED_BACKLASH_KEYS)
    if unknown:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} contains unsupported fields: {', '.join(unknown)}",
            f"{field_name}.{unknown[0]}",
        )
    mode = raw.get("mode", "deadband_hysteresis")
    if mode != "deadband_hysteresis":
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name}.mode must be 'deadband_hysteresis' (got {mode!r})",
            f"{field_name}.mode",
        )
    half_gap_rad = _parse_non_negative_float(
        raw.get("half_gap_rad", 0.0),
        field_name=f"{field_name}.half_gap_rad",
    )
    if half_gap_rad > MAX_ACTUATOR_BACKLASH_RAD:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name}.half_gap_rad must be <= {MAX_ACTUATOR_BACKLASH_RAD} (got {half_gap_rad})",
            f"{field_name}.half_gap_rad",
        )
    half_gap_range: tuple[float, float] | None = None
    raw_range = raw.get("half_gap_range")
    if raw_range is not None:
        half_gap_range = validate_range_pair(
            raw_range,
            field_name=f"{field_name}.half_gap_range",
            non_negative=True,
        )
        if half_gap_range[1] > MAX_ACTUATOR_BACKLASH_RAD:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{field_name}.half_gap_range must satisfy 0 <= low <= high <= "
                f"{MAX_ACTUATOR_BACKLASH_RAD} (got [{half_gap_range[0]}, {half_gap_range[1]}])",
                f"{field_name}.half_gap_range",
            )
        if half_gap_rad > 0.0 and not (half_gap_range[0] <= half_gap_rad <= half_gap_range[1]):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{field_name}.half_gap_rad ({half_gap_rad}) must be inside "
                f"half_gap_range {list(half_gap_range)}",
                f"{field_name}.half_gap_rad",
            )
    pairs: list[tuple[str, float]] = []
    raw_by_joint = raw.get("half_gap_by_joint")
    if raw_by_joint is not None:
        if not isinstance(raw_by_joint, dict) or not raw_by_joint:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{field_name}.half_gap_by_joint must be a non-empty object",
                f"{field_name}.half_gap_by_joint",
            )
        for joint_name, raw_gap in sorted(raw_by_joint.items()):
            if not isinstance(joint_name, str) or not joint_name.strip():
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"{field_name}.half_gap_by_joint keys must be non-empty joint names",
                    f"{field_name}.half_gap_by_joint",
                )
            if joint_name not in matched_joints:
                raise SpecRejected(
                    "NAME_MISSING",
                    f"{field_name}.half_gap_by_joint references unknown joint {joint_name!r}",
                    f"{field_name}.half_gap_by_joint",
                )
            gap = _parse_non_negative_float(
                raw_gap,
                field_name=f"{field_name}.half_gap_by_joint.{joint_name}",
            )
            if gap > MAX_ACTUATOR_BACKLASH_RAD:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"{field_name}.half_gap_by_joint.{joint_name} must be <= "
                    f"{MAX_ACTUATOR_BACKLASH_RAD} (got {gap})",
                    f"{field_name}.half_gap_by_joint",
                )
            pairs.append((joint_name, gap))
    if pairs and half_gap_range is not None:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name}.half_gap_by_joint cannot be combined with {field_name}.half_gap_range "
            "(per-joint gaps are not sampled per episode)",
            f"{field_name}.half_gap_by_joint",
        )
    return ActuatorBacklashSpec(
        mode=mode,
        half_gap_rad=half_gap_rad,
        half_gap_range=half_gap_range,
        half_gap_by_joint=tuple(pairs),
    )


def parse_scene_actuator_models(
    scene: dict[str, Any],
    *,
    controlled_joints: list[str],
) -> tuple[ActuatorModelSpec, ...] | None:
    """Parse and strictly validate ``scene.actuator_models`` against ``controlled_joints``.

    Returns ``None`` when ``scene.actuator_models`` is absent or ``None`` (legacy XmlActuatorCfg path).
    """
    raw_models = scene.get("actuator_models")
    if raw_models is None:
        return None
    if not isinstance(raw_models, list) or not raw_models:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "scene.actuator_models must be null or a non-empty list",
            "scene.actuator_models",
        )

    parsed: list[ActuatorModelSpec] = []
    seen_names: set[str] = set()
    covered_by: dict[str, str] = {}

    for idx, entry in enumerate(raw_models):
        prefix = f"scene.actuator_models[{idx}]"
        if not isinstance(entry, dict):
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{prefix} must be an object", prefix)
        unknown = sorted(set(entry) - _ALLOWED_ACTUATOR_MODEL_KEYS)
        if unknown:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{prefix} contains unsupported fields: {', '.join(unknown)}",
                f"{prefix}.{unknown[0]}",
            )

        name = entry.get("name")
        if not isinstance(name, str) or not name.strip() or len(name) > 64:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{prefix}.name must be a non-empty string (<=64 chars)", f"{prefix}.name")
        if name in seen_names:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"duplicate actuator model name {name!r}", f"{prefix}.name")
        seen_names.add(name)

        kind = entry.get("kind", "xml")
        if not isinstance(kind, str) or kind not in ACTUATOR_MODEL_KINDS:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{prefix}.kind must be one of {sorted(ACTUATOR_MODEL_KINDS)} (got {kind!r})",
                f"{prefix}.kind",
            )

        raw_exprs = entry.get("target_names_expr")
        if not isinstance(raw_exprs, list) or not raw_exprs:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{prefix}.target_names_expr must be a non-empty list of strings",
                f"{prefix}.target_names_expr",
            )
        exprs: list[str] = []
        matched_for_model: list[str] = []
        for expr_idx, expr in enumerate(raw_exprs):
            if not isinstance(expr, str) or not expr.strip():
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"{prefix}.target_names_expr[{expr_idx}] must be a non-empty string",
                    f"{prefix}.target_names_expr",
                )
            try:
                pattern = re.compile(expr)
            except re.error as exc:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"{prefix}.target_names_expr[{expr_idx}] is invalid regex {expr!r}: {exc}",
                    f"{prefix}.target_names_expr",
                ) from exc
            matched = [j for j in controlled_joints if pattern.fullmatch(j)]
            if not matched:
                raise SpecRejected(
                    "NAME_MISSING",
                    f"{prefix} expression {expr!r} does not match any controlled joint",
                    f"{prefix}.target_names_expr",
                )
            for jname in matched:
                prev = covered_by.get(jname)
                if prev is not None:
                    raise SpecRejected(
                        "UNSUPPORTED_BY_ENGINE",
                        f"joint {jname!r} is covered by multiple actuator models ({prev!r} and {name!r})",
                        f"{prefix}.target_names_expr",
                    )
                covered_by[jname] = name
                matched_for_model.append(jname)
            exprs.append(expr)

        problem = check_supply_fields(entry, model_count=len(raw_models))
        if problem is not None:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{prefix}: {problem[1]}",
                f"{prefix}.{problem[0]}",
            )

        raw_cal = entry.get("calibration")
        cal: dict[str, Any] = {}
        if raw_cal is not None:
            if not isinstance(raw_cal, dict):
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{prefix}.calibration must be an object", f"{prefix}.calibration")
            unknown_cal = sorted(set(raw_cal) - _ALLOWED_CALIBRATION_KEYS)
            if unknown_cal:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"{prefix}.calibration contains unsupported keys: {', '.join(unknown_cal)}",
                    f"{prefix}.calibration",
                )
            cal = dict(raw_cal)

        def _get(key: str) -> Any:
            val = entry.get(key)
            return val if val is not None else cal.get(key)

        stiffness = (
            _parse_non_negative_float(_get("stiffness"), field_name=f"{prefix}.stiffness")
            if _get("stiffness") is not None
            else None
        )
        damping = (
            _parse_non_negative_float(_get("damping"), field_name=f"{prefix}.damping")
            if _get("damping") is not None
            else None
        )
        effort_limit = (
            parse_positive_float(_get("effort_limit"), default=1.0, field_name=f"{prefix}.effort_limit")
            if _get("effort_limit") is not None
            else None
        )
        saturation_effort = (
            parse_positive_float(_get("saturation_effort"), default=1.0, field_name=f"{prefix}.saturation_effort")
            if _get("saturation_effort") is not None
            else None
        )
        velocity_limit = (
            parse_positive_float(_get("velocity_limit"), default=1.0, field_name=f"{prefix}.velocity_limit")
            if _get("velocity_limit") is not None
            else None
        )
        armature = (
            _parse_non_negative_float(_get("armature"), field_name=f"{prefix}.armature")
            if _get("armature") is not None
            else None
        )
        friction_viscous = (
            _parse_non_negative_float(_get("friction_viscous"), field_name=f"{prefix}.friction_viscous")
            if _get("friction_viscous") is not None
            else 0.0
        )
        friction_coulomb = (
            _parse_non_negative_float(_get("friction_coulomb"), field_name=f"{prefix}.friction_coulomb")
            if _get("friction_coulomb") is not None
            else 0.0
        )
        back_emf_gain = (
            _parse_non_negative_float(_get("back_emf_gain"), field_name=f"{prefix}.back_emf_gain")
            if _get("back_emf_gain") is not None
            else 0.0
        )
        nominal_voltage = (
            parse_positive_float(_get("nominal_voltage"), default=12.0, field_name=f"{prefix}.nominal_voltage")
            if _get("nominal_voltage") is not None
            else 12.0
        )
        operating_voltage = (
            parse_positive_float(
                _get("operating_voltage"),
                default=nominal_voltage,
                field_name=f"{prefix}.operating_voltage",
            )
            if _get("operating_voltage") is not None
            else nominal_voltage
        )
        voltage_sag_resistance = (
            _parse_non_negative_float(
                _get("voltage_sag_resistance"),
                field_name=f"{prefix}.voltage_sag_resistance",
            )
            if _get("voltage_sag_resistance") is not None
            else 0.0
        )
        torque_constant = (
            parse_positive_float(_get("torque_constant"), default=1.0, field_name=f"{prefix}.torque_constant")
            if _get("torque_constant") is not None
            else 1.0
        )
        kp_scale = (
            parse_positive_float(entry.get("kp_scale"), default=1.0, field_name=f"{prefix}.kp_scale")
            if entry.get("kp_scale") is not None
            else 1.0
        )
        kd_scale = (
            _parse_non_negative_float(entry.get("kd_scale"), field_name=f"{prefix}.kd_scale")
            if entry.get("kd_scale") is not None
            else 1.0
        )
        friction_scale = (
            _parse_non_negative_float(entry.get("friction_scale"), field_name=f"{prefix}.friction_scale")
            if entry.get("friction_scale") is not None
            else 1.0
        )
        raw_curve = _get("torque_speed_curve")
        curve = (
            _parse_torque_speed_curve(raw_curve, field_name=f"{prefix}.torque_speed_curve")
            if raw_curve is not None
            else None
        )

        # Optional joint-property overrides and M6 friction shape (top-level only; they are
        # not calibration-table keys). All unset = legacy behavior.
        raw_friction_shape = entry.get("friction_shape")
        if raw_friction_shape is None or raw_friction_shape == "tanh":
            # Explicit legacy "tanh" is normalized to None (same as unset, omitted from
            # backend serialization) so it does not change content_sha256.
            friction_shape = None
        elif isinstance(raw_friction_shape, str) and raw_friction_shape == "bam_m6":
            friction_shape = "bam_m6"
        else:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{prefix}.friction_shape must be 'tanh' or 'bam_m6' (got {raw_friction_shape!r})",
                f"{prefix}.friction_shape",
            )
        joint_damping = _parse_optional_bounded_float(
            entry.get("joint_damping"),
            field_name=f"{prefix}.joint_damping",
            max_value=MAX_ACTUATOR_JOINT_DAMPING,
        )
        joint_frictionloss = _parse_optional_bounded_float(
            entry.get("joint_frictionloss"),
            field_name=f"{prefix}.joint_frictionloss",
            max_value=MAX_ACTUATOR_JOINT_FRICTIONLOSS,
        )
        friction_stribeck = _parse_optional_bounded_float(
            entry.get("friction_stribeck"),
            field_name=f"{prefix}.friction_stribeck",
            max_value=MAX_ACTUATOR_FRICTION_NM,
        )
        friction_stribeck_velocity = _parse_optional_bounded_float(
            entry.get("friction_stribeck_velocity"),
            field_name=f"{prefix}.friction_stribeck_velocity",
            max_value=MAX_ACTUATOR_STRIBECK_VELOCITY,
            min_value=MIN_ACTUATOR_STRIBECK_VELOCITY,
        )
        friction_stribeck_alpha = _parse_optional_bounded_float(
            entry.get("friction_stribeck_alpha"),
            field_name=f"{prefix}.friction_stribeck_alpha",
            max_value=MAX_ACTUATOR_STRIBECK_ALPHA,
            strictly_positive=True,
        )
        load_friction_motor = _parse_optional_bounded_float(
            entry.get("load_friction_motor"),
            field_name=f"{prefix}.load_friction_motor",
            max_value=MAX_ACTUATOR_LOAD_FRICTION_GAIN,
        )
        load_friction_external = _parse_optional_bounded_float(
            entry.get("load_friction_external"),
            field_name=f"{prefix}.load_friction_external",
            max_value=MAX_ACTUATOR_LOAD_FRICTION_GAIN,
        )
        load_friction_motor_stribeck = _parse_optional_bounded_float(
            entry.get("load_friction_motor_stribeck"),
            field_name=f"{prefix}.load_friction_motor_stribeck",
            max_value=MAX_ACTUATOR_LOAD_FRICTION_GAIN,
        )
        load_friction_external_stribeck = _parse_optional_bounded_float(
            entry.get("load_friction_external_stribeck"),
            field_name=f"{prefix}.load_friction_external_stribeck",
            max_value=MAX_ACTUATOR_LOAD_FRICTION_GAIN,
        )
        load_friction_motor_quad = _parse_optional_bounded_float(
            entry.get("load_friction_motor_quad"),
            field_name=f"{prefix}.load_friction_motor_quad",
            max_value=MAX_ACTUATOR_LOAD_FRICTION_QUAD,
        )
        load_friction_external_quad = _parse_optional_bounded_float(
            entry.get("load_friction_external_quad"),
            field_name=f"{prefix}.load_friction_external_quad",
            max_value=MAX_ACTUATOR_LOAD_FRICTION_QUAD,
        )

        raw_delay = entry.get("delay_steps", 0)
        if isinstance(raw_delay, bool) or not isinstance(raw_delay, int) or not (0 <= raw_delay <= MAX_ACTUATOR_DELAY_STEPS):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{prefix}.delay_steps must be an integer in [0, {MAX_ACTUATOR_DELAY_STEPS}]",
                f"{prefix}.delay_steps",
            )
        delay_steps = int(raw_delay)
        raw_delay_range = entry.get("delay_steps_range")
        delay_steps_range = (
            _parse_delay_int_pair(raw_delay_range, field_name=f"{prefix}.delay_steps_range")
            if raw_delay_range is not None
            else None
        )
        if delay_steps_range is not None and delay_steps > 0:
            if not (delay_steps_range[0] <= delay_steps <= delay_steps_range[1]):
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"{prefix}.delay_steps ({delay_steps}) must be inside delay_steps_range {list(delay_steps_range)}",
                    f"{prefix}.delay_steps",
                )
        delay_physics_steps = _parse_optional_delay_physics_steps(
            entry.get("delay_physics_steps"),
            field_name=f"{prefix}.delay_physics_steps",
        )
        raw_delay_physics_range = entry.get("delay_physics_steps_range")
        delay_physics_steps_range = (
            _parse_delay_physics_int_pair(
                raw_delay_physics_range,
                field_name=f"{prefix}.delay_physics_steps_range",
            )
            if raw_delay_physics_range is not None
            else None
        )
        physics_delay_set = (
            delay_physics_steps is not None or delay_physics_steps_range is not None
        )
        if physics_delay_set and (delay_steps > 0 or delay_steps_range is not None):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                (
                    f"{prefix}.delay_physics_steps / delay_physics_steps_range (physics steps) "
                    "cannot be combined with delay_steps / delay_steps_range (control steps)"
                ),
                f"{prefix}.delay_physics_steps",
            )
        if (
            delay_physics_steps_range is not None
            and delay_physics_steps is not None
            and delay_physics_steps > 0
            and not (
                delay_physics_steps_range[0]
                <= delay_physics_steps
                <= delay_physics_steps_range[1]
            )
        ):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                (
                    f"{prefix}.delay_physics_steps ({delay_physics_steps}) must be inside "
                    f"delay_physics_steps_range {list(delay_physics_steps_range)}"
                ),
                f"{prefix}.delay_physics_steps",
            )

        extended_friction_values = (
            friction_stribeck,
            friction_stribeck_velocity,
            friction_stribeck_alpha,
            load_friction_motor,
            load_friction_external,
            load_friction_motor_stribeck,
            load_friction_external_stribeck,
            load_friction_motor_quad,
            load_friction_external_quad,
        )
        joint_and_friction_values = (
            joint_damping,
            joint_frictionloss,
            friction_shape,
            *extended_friction_values,
        )
        if any(value is not None for value in joint_and_friction_values) and kind != "parametric_servo":
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                (
                    "joint damping/frictionloss overrides, friction_shape and Stribeck/load-dependent "
                    f"friction are only supported for actuator kind 'parametric_servo' (got {kind!r})"
                ),
                f"{prefix}.kind",
            )
        if (friction_stribeck_velocity is None) != (friction_stribeck_alpha is None):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                (
                    f"{prefix}.friction_stribeck_velocity and {prefix}.friction_stribeck_alpha "
                    "must be set as a pair"
                ),
                f"{prefix}.friction_stribeck_velocity",
            )
        if friction_shape == "bam_m6":
            if joint_damping != 0.0 or joint_frictionloss != 0.0:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    (
                        f"{prefix}.friction_shape='bam_m6' requires {prefix}.joint_damping=0.0 and "
                        f"{prefix}.joint_frictionloss=0.0 (unset or non-zero MJCF values would "
                        "double-count friction/damping)"
                    ),
                    f"{prefix}.joint_frictionloss",
                )
        elif any(value is not None for value in extended_friction_values):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{prefix}.extended friction parameters require friction_shape='bam_m6'",
                f"{prefix}.friction_shape",
            )
        stribeck_dependent = (
            friction_stribeck,
            load_friction_motor_stribeck,
            load_friction_external_stribeck,
            load_friction_motor_quad,
            load_friction_external_quad,
        )
        if any(value is not None for value in stribeck_dependent) and (
            friction_stribeck_velocity is None or friction_stribeck_alpha is None
        ):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                (
                    f"{prefix}.friction_stribeck_velocity and {prefix}.friction_stribeck_alpha "
                    "are required when any Stribeck-dependent friction parameter is set"
                ),
                f"{prefix}.friction_stribeck_velocity",
            )

        backlash = _parse_backlash(
            entry.get("backlash"),
            field_name=f"{prefix}.backlash",
            matched_joints=matched_for_model,
        )

        if kind in {"ideal_pd", "dc_motor", "parametric_servo"}:
            if stiffness is None:
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{prefix}.stiffness is required for kind={kind!r}", f"{prefix}.stiffness")
            if damping is None:
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{prefix}.damping is required for kind={kind!r}", f"{prefix}.damping")
        if kind == "dc_motor":
            if velocity_limit is None:
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{prefix}.velocity_limit is required for kind='dc_motor'", f"{prefix}.velocity_limit")
            if saturation_effort is None and effort_limit is None:
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{prefix}.saturation_effort or effort_limit is required for kind='dc_motor'", f"{prefix}.effort_limit")
        if kind == "parametric_servo":
            if effort_limit is None and curve is None:
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{prefix}.effort_limit or torque_speed_curve is required for kind='parametric_servo'", f"{prefix}.effort_limit")
            if effort_limit is None and curve is not None:
                effort_limit = max(pt[1] for pt in curve)
                if effort_limit <= 0.0:
                    raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{prefix}.torque_speed_curve max torque must be > 0", f"{prefix}.torque_speed_curve")

        parsed.append(
            ActuatorModelSpec(
                name=name,
                target_names_expr=tuple(exprs),
                matched_joints=tuple(matched_for_model),
                kind=kind,
                stiffness=stiffness,
                damping=damping,
                effort_limit=effort_limit,
                saturation_effort=saturation_effort,
                velocity_limit=velocity_limit,
                armature=armature,
                friction_viscous=friction_viscous,
                friction_coulomb=friction_coulomb,
                back_emf_gain=back_emf_gain,
                nominal_voltage=nominal_voltage,
                operating_voltage=operating_voltage,
                voltage_sag_resistance=voltage_sag_resistance,
                torque_constant=torque_constant,
                kp_scale=kp_scale,
                kd_scale=kd_scale,
                friction_scale=friction_scale,
                friction_shape=friction_shape,
                torque_speed_curve=curve,
                delay_steps=delay_steps,
                delay_steps_range=delay_steps_range,
                backlash=backlash,
                joint_damping=joint_damping,
                joint_frictionloss=joint_frictionloss,
                friction_stribeck=friction_stribeck,
                friction_stribeck_velocity=friction_stribeck_velocity,
                friction_stribeck_alpha=friction_stribeck_alpha,
                load_friction_motor=load_friction_motor,
                load_friction_external=load_friction_external,
                load_friction_motor_stribeck=load_friction_motor_stribeck,
                load_friction_external_stribeck=load_friction_external_stribeck,
                load_friction_motor_quad=load_friction_motor_quad,
                load_friction_external_quad=load_friction_external_quad,
                delay_physics_steps=delay_physics_steps,
                delay_physics_steps_range=delay_physics_steps_range,
                supply_voltage_range=_opt_pair(entry.get("supply_voltage_range")),
                voltage_sag_gain_range=_opt_pair(entry.get("voltage_sag_gain_range")),
                voltage_floor=None if entry.get("voltage_floor") is None else float(entry["voltage_floor"]),
            )
        )

    uncovered = [j for j in controlled_joints if j not in covered_by]
    if uncovered:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "controlled joints not covered by scene.actuator_models: " + ", ".join(uncovered),
            "scene.actuator_models",
        )
    return tuple(parsed)


def parse_actuator_dynamics_randomize(
    params: dict[str, Any],
    *,
    model_names: set[str] | frozenset[str],
    field_name: str,
) -> ActuatorDynamicsRandomizeSpec:
    """Validate ``actuator_dynamics_randomize`` params."""
    unknown_keys = sorted(set(params) - _ALLOWED_ACTUATOR_DR_KEYS)
    if unknown_keys:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} contains unsupported fields: {', '.join(unknown_keys)}",
            f"{field_name}.{unknown_keys[0]}",
        )
    if not model_names:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} requires scene.actuator_models to be configured",
            field_name,
        )
    target_model = params.get("actuator_model_name")
    if target_model is not None:
        if not isinstance(target_model, str) or not target_model.strip():
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{field_name}.actuator_model_name must be a non-empty string",
                f"{field_name}.actuator_model_name",
            )
        if target_model not in model_names:
            raise SpecRejected(
                "NAME_MISSING",
                f"{field_name}.actuator_model_name {target_model!r} not found in scene.actuator_models",
                f"{field_name}.actuator_model_name",
            )

    kp_range = None
    if params.get("kp_scale_range") is not None:
        kp_range = validate_range_pair(params["kp_scale_range"], field_name=f"{field_name}.kp_scale_range", non_negative=True)
        if kp_range[0] <= 0.0:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name}.kp_scale_range low must be > 0.0", f"{field_name}.kp_scale_range")

    kd_range = None
    if params.get("kd_scale_range") is not None:
        kd_range = validate_range_pair(params["kd_scale_range"], field_name=f"{field_name}.kd_scale_range", non_negative=True)

    voltage_range = None
    if params.get("voltage_range") is not None:
        voltage_range = validate_range_pair(params["voltage_range"], field_name=f"{field_name}.voltage_range", non_negative=True)
        if voltage_range[0] <= 0.0:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"{field_name}.voltage_range low must be > 0.0", f"{field_name}.voltage_range")

    friction_range = None
    if params.get("friction_scale_range") is not None:
        friction_range = validate_range_pair(params["friction_scale_range"], field_name=f"{field_name}.friction_scale_range", non_negative=True)

    delay_range = None
    if params.get("delay_steps_range") is not None:
        delay_range = _parse_delay_int_pair(params["delay_steps_range"], field_name=f"{field_name}.delay_steps_range")

    half_gap_range = None
    if params.get("half_gap_range") is not None:
        half_gap_range = validate_range_pair(
            params["half_gap_range"],
            field_name=f"{field_name}.half_gap_range",
            non_negative=True,
        )
        if half_gap_range[1] > MAX_ACTUATOR_BACKLASH_RAD:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"{field_name}.half_gap_range must satisfy 0 <= low <= high <= "
                f"{MAX_ACTUATOR_BACKLASH_RAD} "
                f"(got [{half_gap_range[0]}, {half_gap_range[1]}])",
                f"{field_name}.half_gap_range",
            )

    flag_problem = check_friction_flags(params)
    if flag_problem is not None:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name}: {flag_problem[1]}",
            f"{field_name}.{flag_problem[0]}",
        )

    if not any(
        x is not None
        for x in (kp_range, kd_range, voltage_range, friction_range, delay_range, half_gap_range)
    ):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} requires at least one randomization range",
            field_name,
        )

    return ActuatorDynamicsRandomizeSpec(
        actuator_model_name=target_model,
        kp_scale_range=kp_range,
        kd_scale_range=kd_range,
        voltage_range=voltage_range,
        friction_scale_range=friction_range,
        delay_steps_range=delay_range,
        half_gap_range=half_gap_range,
        friction_shared=params.get("friction_shared") is True,
        scale_viscous=params.get("scale_viscous") is not False,
    )


def _opt_pair(value: Any) -> tuple[float, float] | None:
    return None if value is None else (float(value[0]), float(value[1]))


RELATIVE_TO_DEFAULT = "default"
# Shared with backend tasks/joint_pos.py: float32 default_joint_pos values are
# rounded to this many decimals before being written to contracts/manifests.
JOINT_POS_HOME_DECIMALS = 7
_REGEX_META = re.compile(r"[.^$*+?{}\[\]\\|()]")


def parse_joint_pos_relative_to(
    params: Any,
    *,
    field_prefix: str = "joint_pos",
) -> str | None:
    """Return ``"default"`` for relative joint_pos observations, ``None`` if unset."""
    if not isinstance(params, dict):
        return None
    raw = params.get("relative_to")
    if raw is None:
        return None
    if raw != RELATIVE_TO_DEFAULT or not isinstance(raw, str):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_prefix}.relative_to must be 'default' (got {raw!r})",
            f"{field_prefix}.relative_to",
        )
    return raw


def validate_joint_pos_home(
    robot_init_joint_positions: Any,
    *,
    field_prefix: str = "joint_pos",
    available_joint_names: list[str] | None = None,
) -> dict[str, float]:
    """Validate the explicit HOME pose required by ``relative_to='default'``.

    When ``available_joint_names`` is known, every HOME pattern must match at
    least one model joint so a typo cannot silently resolve to 0.0.
    """
    if not isinstance(robot_init_joint_positions, dict) or not robot_init_joint_positions:
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            (
                f"{field_prefix}.relative_to='default' requires a non-empty "
                "scene.robot_init.joint_positions HOME pose"
            ),
            f"{field_prefix}.relative_to",
        )
    home: dict[str, float] = {}
    for raw_name, raw_value in robot_init_joint_positions.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                "scene.robot_init.joint_positions keys must be non-empty joint names",
                "scene.robot_init.joint_positions",
            )
        try:
            pattern = re.compile(raw_name)
        except re.error as exc:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"scene.robot_init.joint_positions key {raw_name!r} is not a valid pattern: {exc}",
                "scene.robot_init.joint_positions",
            ) from exc
        if available_joint_names is not None:
            has_regex_meta = bool(_REGEX_META.search(raw_name))
            if has_regex_meta:
                matched = any(pattern.match(name) for name in available_joint_names)
            else:
                matched = any(pattern.fullmatch(name) for name in available_joint_names)
            if not matched:
                raise SpecRejected(
                    "BINDING_INCOMPLETE",
                    (
                        f"scene.robot_init.joint_positions key {raw_name!r} matches no joint "
                        f"of the bound model ({sorted(available_joint_names)})"
                    ),
                    "scene.robot_init.joint_positions",
                )
        value = _finite_float(
            raw_value,
            field_name=f"scene.robot_init.joint_positions.{raw_name}",
            target=f"scene.robot_init.joint_positions.{raw_name}",
        )
        home[raw_name] = value
    return home


def canonical_home_value(value: Any) -> float:
    """Canonicalize a HOME scalar like the float32 runtime tensor, then round.

    Both the backend JSON builder and the engine export builder use this exact
    function so pi/2 and similar values compare byte-for-byte.
    """
    as_f32 = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    return round(float(as_f32), JOINT_POS_HOME_DECIMALS)


def resolve_joint_pos_home(
    joint_names: list[str],
    joint_positions: dict[str, float],
) -> list[float]:
    """Resolve HOME values with mjlab ``resolve_expr`` semantics (match, default 0.0).

    Values are canonicalized to float32 and rounded to the shared contract
    precision ``JOINT_POS_HOME_DECIMALS``.
    """
    patterns = [(re.compile(pattern), float(value)) for pattern, value in joint_positions.items()]
    resolved: list[float] = []
    for name in joint_names:
        for pattern, value in patterns:
            if pattern.match(name):
                resolved.append(canonical_home_value(value))
                break
        else:
            resolved.append(0.0)
    return resolved


def validate_relative_joint_names(
    params: dict[str, Any],
    *,
    field_prefix: str = "joint_pos",
    available_joint_names: list[str] | None = None,
) -> list[str]:
    """Return the explicit literal ``joint_names`` that relative mode requires."""
    names = params.get("joint_names")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(item, str) and item and not _REGEX_META.search(item) for item in names)
        or len(set(names)) != len(names)
    ):
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            (
                f"{field_prefix}.relative_to='default' requires joint_names to list explicit, "
                f"unique joint names; regex, '*' and omitted joint_names are not supported "
                f"(got {names!r})"
            ),
            f"{field_prefix}.joint_names",
        )
    if available_joint_names is not None:
        unknown = [name for name in names if name not in available_joint_names]
        if unknown:
            raise SpecRejected(
                "BINDING_INCOMPLETE",
                f"{field_prefix}.joint_names {unknown} do not exist on the bound model",
                f"{field_prefix}.joint_names",
            )
    return list(names)


def validate_joint_pos_params(
    params: Any,
    *,
    robot_init_joint_positions: Any,
    field_prefix: str = "joint_pos",
    available_joint_names: list[str] | None = None,
) -> str | None:
    """Validate ``joint_pos.params`` semantics; returns relative target or ``None``."""
    relative_to = parse_joint_pos_relative_to(params, field_prefix=field_prefix)
    if relative_to == RELATIVE_TO_DEFAULT:
        validate_relative_joint_names(
            params, field_prefix=field_prefix, available_joint_names=available_joint_names
        )
        validate_joint_pos_home(
            robot_init_joint_positions,
            field_prefix=field_prefix,
            available_joint_names=available_joint_names,
        )
    return relative_to


def relative_joint_pos_values(asset_data: Any, joint_ids: Any) -> Any:
    """``q - default_joint_pos`` for selected joints (works on torch tensors or numpy)."""
    return asset_data.joint_pos[:, joint_ids] - asset_data.default_joint_pos[:, joint_ids]


def joint_pos_semantics(
    fields: list[Any],
    *,
    robot_init_joint_positions: Any = None,
) -> dict[str, dict[str, Any]]:
    """Build the manifest/contract ``joint_pos_semantics`` mapping per field."""
    joint_positions = robot_init_joint_positions if isinstance(robot_init_joint_positions, dict) else {}
    result: dict[str, dict[str, Any]] = {}
    for field in fields:
        if not isinstance(field, dict):
            continue
        if str(field.get("component_type") or "") != "joint_pos":
            continue
        name = str(field.get("name") or field.get("component_type") or "")
        if not name:
            continue
        params = dict(field.get("params") or {})
        relative_to = parse_joint_pos_relative_to(params, field_prefix=f"joint_pos.{name}")
        if relative_to is None:
            result[name] = {"mode": "absolute"}
            continue
        home_map = validate_joint_pos_home(joint_positions, field_prefix=f"joint_pos.{name}")
        names = validate_relative_joint_names(params, field_prefix=f"joint_pos.{name}")
        result[name] = {
            "mode": "relative",
            "relative_to": RELATIVE_TO_DEFAULT,
            "joint_names": names,
            "home": resolve_joint_pos_home(names, home_map),
        }
    return result


def semantics_has_relative(semantics: dict[str, Any] | None) -> bool:
    if not isinstance(semantics, dict):
        return False
    return any(
        isinstance(entry, dict) and entry.get("mode") == "relative"
        for entry in semantics.values()
    )
