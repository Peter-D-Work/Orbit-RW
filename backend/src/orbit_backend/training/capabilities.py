"""Control-plane engine capability gate (reads ``engine-mjlab/capabilities.json`` only).

Must never import ``orbit_engine_mjlab``, ``torch``, ``mjlab``, or ``warp``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from orbit_backend.envdiag.service import resolve_engine_root
from orbit_backend.tasks.finite import describe_problem, first_non_finite, safe_float
from orbit_backend.tasks.gait_params import GAIT_PARAMS, check_gait_component
from orbit_backend.tasks.observation_params import CORRUPTION_FLAGS, check_observation_contracts
from orbit_backend.tasks.curriculum_params import (
    CURRICULUM_TYPES,
    check_command_params,
    check_curriculum_component,
    check_curriculum_set,
)
from orbit_backend.tasks.dr_params import (
    DR_EVENT_PARAMS,
    check_dr_component,
    check_dr_conflicts,
    check_friction_flags,
    check_pose_range,
    check_supply_fields,
)
from orbit_backend.tasks.pose_params import POSE_REWARD_PARAMS, check_pose_component
from orbit_backend.tasks.recovery_params import (
    RECOVERY_COMPONENT_TYPES,
    check_free_joint_count,
    check_recovery_component,
    check_recovery_event_graph,
)
from orbit_backend.tasks.registry import BUILTIN_COMPONENTS, TASK_SECTIONS
from orbit_backend.tasks.action_clip import ActionClipError, parse_action_clip, resolve_action_clip
from orbit_backend.tasks.joint_pos import (
    JointPosParamError,
    model_structure_movable_joint_names,
    parse_joint_pos_relative_to,
    scene_robot_init_joint_positions,
    validate_relative_home,
    validate_relative_joint_names,
)
from orbit_backend.tasks.scene import (
    MAX_ACTUATOR_BACKLASH_RAD,
    MAX_ACTUATOR_DELAY_STEPS,
    SceneActuatorModel,
    SceneTerrain,
    TaskScene,
    default_task_scene,
)
from orbit_backend.training.algorithms import (
    DISTILLATION_ALGORITHM_KIND,
    DISTILLATION_HYPERPARAMETER_KEYS,
    PPO_ALGORITHM_KIND,
    PPO_HYPERPARAMETER_KEYS,
    REGISTERED_ALGORITHM_KINDS,
    get_algorithm_kind,
)

_RANDOMIZATION_FIELDS: tuple[str, ...] = (
    "friction_range",
    "gravity_z_range",
    "robot_xy_range",
)

SUPPORTED_TRAINING_BACKENDS: frozenset[str] = frozenset({"mjlab_warp"})
SUPPORTED_ALGORITHM_KINDS: frozenset[str] = REGISTERED_ALGORITHM_KINDS
_DT_TOL = 1e-6
_QUAT_NORM_SQ_MIN = 1e-12
_MAX_UNIFORM_VECTOR_DIM = 64
_RANGE_PARAM_RULES: dict[tuple[str, str], bool] = {
    ("uniform_velocity", "lin_vel_x"): False,
    ("uniform_velocity", "lin_vel_y"): False,
    ("uniform_velocity", "ang_vel_z"): False,
    ("reset_joints", "position_range"): False,
    ("joint_friction_randomize", "friction_scale"): True,
    ("actuator_gain_randomize", "gain_scale"): True,
    ("action_scale_randomize", "scale_range"): False,
    ("joint_position", "runtime_scale_range"): False,
    ("actuator_dynamics_randomize", "kp_scale_range"): True,
    ("actuator_dynamics_randomize", "kd_scale_range"): True,
    ("actuator_dynamics_randomize", "voltage_range"): True,
    ("actuator_dynamics_randomize", "friction_scale_range"): True,
    ("actuator_dynamics_randomize", "half_gap_range"): True,
}
_SCALE_PARAM_COMPONENTS: frozenset[str] = frozenset(
    {
        "base_lin_vel",
        "base_ang_vel",
        "imu_ang_vel",
        "joint_pos",
        "joint_vel",
        "joint_position",
        "joint_effort",
        "vector_commands",
    }
)
SUPPORTED_PPO_HYPERPARAMETERS: frozenset[str] = PPO_HYPERPARAMETER_KEYS
_ALLOWED_ALGORITHM_TOP_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "algorithm",
        "hyperparameters",
        # Optional ORW-68 profile metadata; ignored for execution.
        "version",
        "parent_profile_id",
        "content_sha256",
        "created_at",
    }
)


@dataclass(frozen=True)
class CapabilityRejection:
    code: str
    message: str
    target: str

    def as_error(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": self.message,
            "target": self.target,
        }


@dataclass(frozen=True)
class EngineCapabilities:
    components: frozenset[str]
    plugins: bool
    scene_supported: frozenset[str]
    max_box_obstacles: int
    decimation: int


class CapabilitiesLoadError(Exception):
    def __init__(self, rejection: CapabilityRejection) -> None:
        super().__init__(rejection.message)
        self.rejection = rejection


def resolve_capabilities_path(*, engine_root: Path | None = None) -> Path | None:
    root = resolve_engine_root(configured=engine_root)
    if root is None:
        return None
    return root / "capabilities.json"


def _fail_closed(message: str) -> CapabilitiesLoadError:
    return CapabilitiesLoadError(
        CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=message,
            target="capabilities.json",
        )
    )


def _string_set(raw: Any, *, field_name: str) -> frozenset[str]:
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise _fail_closed(f"capabilities.json field '{field_name}' must be a list of non-empty strings")
    return frozenset(raw)


def load_engine_capabilities(
    *,
    engine_root: Path | None = None,
    capabilities_path: Path | None = None,
) -> EngineCapabilities:
    """Load ``engine-mjlab/capabilities.json`` and fail closed on missing/invalid file."""
    path = capabilities_path if capabilities_path is not None else resolve_capabilities_path(engine_root=engine_root)
    if path is None or not path.is_file():
        raise _fail_closed(f"engine capabilities.json is missing: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _fail_closed(f"failed to read engine capabilities.json: {exc}") from exc
    if not isinstance(raw, dict):
        raise _fail_closed("capabilities.json root must be a JSON object")

    components = _string_set(raw.get("components"), field_name="components")

    plugins = raw.get("plugins")
    if not isinstance(plugins, bool):
        raise _fail_closed("capabilities.json field 'plugins' must be a boolean")

    scene = raw.get("scene")
    if not isinstance(scene, dict):
        raise _fail_closed("capabilities.json field 'scene' must be a JSON object")
    scene_supported = _string_set(scene.get("supported"), field_name="scene.supported")

    max_obstacles = scene.get("max_box_obstacles")
    if isinstance(max_obstacles, bool) or not isinstance(max_obstacles, int) or max_obstacles < 0:
        raise _fail_closed("capabilities.json field 'scene.max_box_obstacles' must be a non-negative integer")

    decimation = raw.get("decimation")
    if isinstance(decimation, bool) or not isinstance(decimation, int) or decimation <= 0:
        raise _fail_closed("capabilities.json field 'decimation' must be a positive integer")

    return EngineCapabilities(
        components=components,
        plugins=plugins,
        scene_supported=scene_supported,
        max_box_obstacles=max_obstacles,
        decimation=decimation,
    )


def _is_non_empty_range(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, dict, set, str)):
        return len(value) > 0
    return True


def _float_differs(value: Any, default: float) -> bool:
    try:
        numeric = safe_float(value)
    except (TypeError, ValueError):
        return True
    if not math.isfinite(numeric):
        return True
    return not math.isclose(numeric, default, rel_tol=0.0, abs_tol=1e-9)


def check_backend_id(backend_id: Any) -> CapabilityRejection | None:
    """Reject non-mjlab backends before launching GPU training."""
    if not isinstance(backend_id, str) or backend_id not in SUPPORTED_TRAINING_BACKENDS:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"training launch requires backend 'mjlab_warp' (got {backend_id!r})",
            target="backend_id",
        )
    return None


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _check_finite_range_pair(
    value: Any,
    *,
    target: str,
    non_negative: bool = False,
) -> CapabilityRejection | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"{target} must be a [low, high] pair",
            target=target,
        )
    raw_low, raw_high = value[0], value[1]
    if not (_is_finite_number(raw_low) and _is_finite_number(raw_high)):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"{target} bounds must be finite numbers",
            target=target,
        )
    low, high = float(raw_low), float(raw_high)
    if low > high:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"{target} must have finite low <= high",
            target=target,
        )
    if non_negative and low < 0.0:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"{target} low must be >= 0.0",
            target=target,
        )
    return None


def _check_vec3_dict(
    value: Any,
    *,
    target: str,
    positive: bool = False,
) -> CapabilityRejection | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"{target} must be an object",
            target=target,
        )
    for axis in ("x", "y", "z"):
        if axis not in value or value[axis] is None:
            continue
        raw = value[axis]
        if positive:
            if not _is_positive_finite_number(raw):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=f"{target}.{axis} must be a positive finite number",
                    target=f"{target}.{axis}",
                )
        elif not _is_finite_number(raw):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"{target}.{axis} must be a finite number",
                target=f"{target}.{axis}",
            )
    return None


def _check_quat_dict(value: Any, *, target: str) -> CapabilityRejection | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"{target} must be an object",
            target=target,
        )
    defaults = {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}
    coords: list[float] = []
    for axis, default in defaults.items():
        raw = value.get(axis, default)
        if not _is_finite_number(raw):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"{target}.{axis} must be a finite number",
                target=f"{target}.{axis}",
            )
        coords.append(float(raw))
    norm_sq = sum(c * c for c in coords)
    if not math.isfinite(norm_sq) or norm_sq <= _QUAT_NORM_SQ_MIN:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"{target} must be a non-zero quaternion",
            target=target,
        )
    return None


def _check_uniform_vector_params(params: Any) -> CapabilityRejection | None:
    if not isinstance(params, dict):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="uniform_vector.params must be an object",
            target="uniform_vector.params",
        )
    raw_dim = params.get("dimension")
    if (
        isinstance(raw_dim, bool)
        or not isinstance(raw_dim, int)
        or not (1 <= raw_dim <= _MAX_UNIFORM_VECTOR_DIM)
    ):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"uniform_vector.dimension must be an integer in [1, {_MAX_UNIFORM_VECTOR_DIM}]",
            target="uniform_vector.dimension",
        )
    raw_low = params.get("low")
    if raw_low is None:
        eff_low = [0.0] * raw_dim
    else:
        if (
            not isinstance(raw_low, list)
            or len(raw_low) != raw_dim
            or not all(_is_finite_number(v) for v in raw_low)
        ):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"uniform_vector.low must be a list of {raw_dim} finite numbers",
                target="uniform_vector.low",
            )
        eff_low = [float(v) for v in raw_low]
    raw_high = params.get("high")
    if raw_high is None:
        eff_high = [0.0] * raw_dim
    else:
        if (
            not isinstance(raw_high, list)
            or len(raw_high) != raw_dim
            or not all(_is_finite_number(v) for v in raw_high)
        ):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"uniform_vector.high must be a list of {raw_dim} finite numbers",
                target="uniform_vector.high",
            )
        eff_high = [float(v) for v in raw_high]
    for idx, (lo, hi) in enumerate(zip(eff_low, eff_high, strict=True)):
        if lo > hi:
            bound_target = "uniform_vector.high" if raw_high is not None else "uniform_vector.low"
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"uniform_vector bound low[{idx}] ({lo}) must be <= high[{idx}] ({hi})",
                target=bound_target,
            )
    raw_rtr = params.get("resampling_time_range")
    if raw_rtr is not None:
        rej = _check_finite_range_pair(
            raw_rtr,
            target="uniform_vector.resampling_time_range",
            non_negative=False,
        )
        if rej is not None:
            return rej
        if float(raw_rtr[0]) <= 0.0:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message="uniform_vector.resampling_time_range low must be > 0.0",
                target="uniform_vector.resampling_time_range",
            )
    return None


def _check_observation_corruption(
    task_snapshot: dict[str, Any], contracts: list[Any]
) -> CapabilityRejection | None:
    """ORW-80 rules, shared with the engine through ``tasks.observation_params``."""
    if not contracts:
        # The legacy list is used for the student, critic and evaluation groups alike.
        fields = task_snapshot.get("observations")
        if not isinstance(fields, list) or not fields:
            return None
        contracts = [{"role": role, "fields": fields} for role in ("student", "critic", "evaluation")]
    scene = task_snapshot.get("scene")
    problem = check_observation_contracts(
        contracts, sensors=scene.get("sensors") if isinstance(scene, dict) else None
    )
    if problem is None:
        return None
    return CapabilityRejection(code="UNSUPPORTED_BY_ENGINE", message=problem[1], target=problem[0])


def _check_joint_pos_params(
    params: Any,
    *,
    task_snapshot: dict[str, Any],
    model_structure: dict[str, Any] | None = None,
) -> CapabilityRejection | None:
    biased = params.get("biased") if isinstance(params, dict) else None
    if biased is not None and not isinstance(biased, bool):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="joint_pos.biased must be a boolean",
            target="joint_pos.biased",
        )
    try:
        relative_to = parse_joint_pos_relative_to(params, field_prefix="joint_pos")
        if relative_to == "default":
            available = model_structure_movable_joint_names(model_structure)
            validate_relative_joint_names(
                params, field_prefix="joint_pos", available_joint_names=available
            )
            validate_relative_home(
                scene_robot_init_joint_positions(task_snapshot.get("scene") or {}),
                field_prefix="joint_pos",
                available_joint_names=available,
            )
    except JointPosParamError as exc:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=exc.message,
            target="joint_pos.relative_to",
        )
    return None


def _action_joint_pool(
    params: dict[str, Any],
    task_snapshot: dict[str, Any],
    model_structure: dict[str, Any] | None,
) -> list[str]:
    """Candidate joint/actuator names for resolving action clip / target limit expressions."""
    pool: list[str] = []
    binding = task_snapshot.get("role_binding")
    if isinstance(binding, dict):
        for field in ("controlled_joints", "actuators"):
            raw_names = binding.get(field)
            if isinstance(raw_names, list):
                pool.extend(n for n in raw_names if isinstance(n, str) and n not in pool)
    raw_actuators = params.get("actuator_names")
    if isinstance(raw_actuators, list):
        pool.extend(n for n in raw_actuators if isinstance(n, str) and n != "*" and n not in pool)
    if isinstance(model_structure, dict):
        for field in ("joints", "actuators"):
            for item in model_structure.get(field) or []:
                if not isinstance(item, dict):
                    continue
                name = item.get("name")
                if isinstance(name, str) and name and name not in pool:
                    pool.append(name)
    return pool


def check_task_capabilities(
    task_snapshot: dict[str, Any],
    *,
    engine_root: Path | None = None,
    capabilities_path: Path | None = None,
    model_structure: dict[str, Any] | None = None,
    defer_unresolved_backlash: bool = False,
) -> CapabilityRejection | None:
    """Validate that a task snapshot only uses components and scene fields executed by mjlab.

    ``model_structure`` is optional; when supplied it is used for checks that need the
    model (e.g. XML actuator command field). Without it, unresolved backlash cases are
    rejected conservatively, unless ``defer_unresolved_backlash`` is set (protocol path
    when the model structure cannot be loaded), in which case they are deferred to the
    engine translator.
    """
    try:
        caps = load_engine_capabilities(
            engine_root=engine_root,
            capabilities_path=capabilities_path,
        )
    except CapabilitiesLoadError as exc:
        return exc.rejection

    timeout_steps: int | None = None
    declared_commands: dict[str, str] = {}
    extra_observation_fields: list[dict[str, Any]] = []
    raw_contracts = task_snapshot.get("observation_contracts") or []
    if raw_contracts and not isinstance(raw_contracts, list):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="observation_contracts must be a list",
            target="observation_contracts",
        )
    if isinstance(raw_contracts, list):
        for contract in raw_contracts:
            if not isinstance(contract, dict):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message="observation contract must be an object",
                    target="observation_contracts",
                )
            fields = contract.get("fields") or []
            if not isinstance(fields, list):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message="observation contract fields must be a list",
                    target="observation_contracts",
                )
            extra_observation_fields.extend(item for item in fields if isinstance(item, dict))

    rej = _check_observation_corruption(task_snapshot, raw_contracts)
    if rej is not None:
        return rej

    curriculum = task_snapshot.get("curriculum")
    duplicate = check_curriculum_set(curriculum) if isinstance(curriculum, list) else None
    if duplicate is not None:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE", message=duplicate[1], target=f"curriculum[{duplicate[0]}]"
        )

    for section in TASK_SECTIONS:
        items = task_snapshot.get(section) or []
        if not isinstance(items, list):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"task section '{section}' must be a list",
                target=section,
            )
        if section == "observations":
            items = list(items) + extra_observation_fields
        for item in items:
            if not isinstance(item, dict):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=f"component in '{section}' must be an object",
                    target=section,
                )
            ctype = str(item.get("component_type") or "")
            if not ctype:
                return CapabilityRejection(
                    code="UNKNOWN_COMPONENT",
                    message=f"component in '{section}' is missing component_type",
                    target=section,
                )
            if ctype.startswith("plugin://"):
                if not caps.plugins:
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message=f"mjlab engine does not execute plugin component: {ctype}",
                        target=ctype,
                    )
                continue
            if ctype not in BUILTIN_COMPONENTS:
                return CapabilityRejection(
                    code="UNKNOWN_COMPONENT",
                    message=f"component_type not in builtin registry: {ctype}",
                    target=ctype,
                )
            if ctype not in caps.components:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=f"mjlab engine does not support component_type: {ctype}",
                    target=ctype,
                )
            raw_weight = item.get("weight")
            if raw_weight is not None and not _is_finite_number(raw_weight):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=f"{ctype}.weight must be a finite number",
                    target=f"{ctype}.weight",
                )
            params = item.get("params")
            if ctype == "joint_pos" and section == "observations":
                rej = _check_joint_pos_params(
                    params,
                    task_snapshot=task_snapshot,
                    model_structure=model_structure,
                )
                if rej is not None:
                    return rej
            if ctype in GAIT_PARAMS or ctype in POSE_REWARD_PARAMS:
                rej = _check_gait_item(ctype, params, task_snapshot=task_snapshot)
                if rej is not None:
                    return rej
            if ctype in CURRICULUM_TYPES or ctype in {"uniform_velocity", "uniform_vector"}:
                rej = _check_curriculum_item(ctype, params, task_snapshot=task_snapshot)
                if rej is not None:
                    return rej
            if ctype in DR_EVENT_PARAMS or ctype == "reset_root_state":
                rej = _check_dr_item(ctype, params)
                if rej is not None:
                    return rej
            if ctype in RECOVERY_COMPONENT_TYPES:
                rej = _check_recovery_item(
                    ctype, params, task_snapshot=task_snapshot, model_structure=model_structure
                )
                if rej is not None:
                    return rej
            if section == "commands":
                cmd_name = str(item.get("name") or ctype)
                if cmd_name in declared_commands:
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message=f"duplicate command name in task.commands: {cmd_name}",
                        target=f"commands.{cmd_name}",
                    )
                declared_commands[cmd_name] = ctype
                if ctype == "uniform_vector":
                    rej = _check_uniform_vector_params(params)
                    if rej is not None:
                        return rej
            if ctype == "vector_commands":
                if not isinstance(params, dict):
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message="vector_commands requires params.command_name",
                        target="vector_commands.command_name",
                    )
                cmd_name = params.get("command_name")
                if not isinstance(cmd_name, str) or not cmd_name.strip():
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message="vector_commands.command_name must be a non-empty string",
                        target="vector_commands.command_name",
                    )
                if cmd_name not in declared_commands:
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message=f"vector_commands references undeclared command {cmd_name!r}",
                        target="vector_commands.command_name",
                    )
                if declared_commands[cmd_name] != "uniform_vector":
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message=(
                            f"vector_commands command_name {cmd_name!r} references "
                            f"{declared_commands[cmd_name]!r}, expected 'uniform_vector'"
                        ),
                        target="vector_commands.command_name",
                    )
            if isinstance(params, dict):
                for (rule_ctype, rule_key), non_neg in _RANGE_PARAM_RULES.items():
                    if ctype == rule_ctype and params.get(rule_key) is not None:
                        rej = _check_finite_range_pair(
                            params[rule_key],
                            target=f"{ctype}.{rule_key}",
                            non_negative=non_neg,
                        )
                        if rej is not None:
                            return rej
                if ctype in _SCALE_PARAM_COMPONENTS and params.get("scale") is not None:
                    if not _is_finite_number(params["scale"]):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"{ctype}.scale must be a finite number",
                            target=f"{ctype}.scale",
                        )
                if ctype in {"joint_position", "joint_effort"} and params.get("clip") is not None:
                    try:
                        clip = parse_action_clip(params["clip"])
                        pool = _action_joint_pool(params, task_snapshot, model_structure)
                        if pool:
                            resolve_action_clip(clip, pool)
                    except ActionClipError as exc:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"{ctype}.clip: {exc.message}",
                            target=f"{ctype}.clip",
                        )
                if ctype == "joint_position":
                    if params.get("runtime_scale_range") is not None:
                        raw_range = params["runtime_scale_range"]
                        if (
                            isinstance(raw_range, (list, tuple))
                            and len(raw_range) == 2
                            and _is_finite_number(raw_range[0])
                            and float(raw_range[0]) <= 0.0
                        ):
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message="joint_position.runtime_scale_range low must be > 0.0",
                                target="joint_position.runtime_scale_range",
                            )
                    if params.get("joint_target_limits") is not None:
                        try:
                            limits = parse_action_clip(params["joint_target_limits"])
                            pool = _action_joint_pool(params, task_snapshot, model_structure)
                            if pool:
                                resolve_action_clip(limits, pool)
                        except ActionClipError as exc:
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message=f"joint_position.joint_target_limits: {exc.message}",
                                target="joint_position.joint_target_limits",
                            )
                if ctype == "action_over_limit":
                    raw_overshoot = params.get("overshoot")
                    if raw_overshoot is not None and (
                        not _is_finite_number(raw_overshoot) or float(raw_overshoot) < 0.0
                    ):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="action_over_limit.overshoot must be a finite number >= 0.0",
                            target="action_over_limit.overshoot",
                        )
                    raw_flag = params.get("use_hardware_limits")
                    if raw_flag is not None and not isinstance(raw_flag, bool):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="action_over_limit.use_hardware_limits must be a boolean",
                            target="action_over_limit.use_hardware_limits",
                        )
                    action_names = [
                        str(a.get("name") or a.get("component_type") or "")
                        for a in task_snapshot.get("actions") or []
                        if isinstance(a, dict)
                    ]
                    raw_action_name = params.get("action_name")
                    if raw_action_name is not None and (
                        not isinstance(raw_action_name, str) or not raw_action_name
                    ):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="action_over_limit.action_name must be a non-empty string",
                            target="action_over_limit.action_name",
                        )
                    if isinstance(raw_action_name, str) and raw_action_name and raw_action_name not in action_names:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"action_over_limit.action_name {raw_action_name!r} does not match any task action",
                            target="action_over_limit.action_name",
                        )
                    if not action_names and raw_action_name is None:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="action_over_limit requires at least one task action",
                            target="action_over_limit.action_name",
                        )
                    resolved = (
                        raw_action_name
                        if isinstance(raw_action_name, str) and raw_action_name
                        else next(
                            (
                                str(a.get("name") or a.get("component_type") or "")
                                for a in task_snapshot.get("actions") or []
                                if isinstance(a, dict)
                            ),
                            "",
                        )
                    )
                    target_action = next(
                        (
                            a
                            for a in task_snapshot.get("actions") or []
                            if isinstance(a, dict)
                            and str(a.get("name") or a.get("component_type") or "") == resolved
                        ),
                        None,
                    )
                    if (
                        isinstance(target_action, dict)
                        and target_action.get("component_type") != "joint_position"
                    ):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=(
                                f"action_over_limit requires a joint_position action "
                                f"(action {resolved!r} is {target_action.get('component_type')!r})"
                            ),
                            target="action_over_limit.action_name",
                        )
                    if params.get("use_hardware_limits") is True:
                        declared = (
                            isinstance(target_action, dict)
                            and target_action.get("component_type") == "joint_position"
                            and isinstance(target_action.get("params"), dict)
                            and target_action["params"].get("joint_target_limits") is not None
                        )
                        if not declared:
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message=(
                                    f"action_over_limit.use_hardware_limits requires action {resolved!r} "
                                    "to declare joint_target_limits"
                                ),
                                target="action_over_limit.use_hardware_limits",
                            )
                if ctype == "action_scale_randomize":
                    raw_range = params.get("scale_range")
                    if (
                        isinstance(raw_range, (list, tuple))
                        and len(raw_range) == 2
                        and _is_finite_number(raw_range[0])
                        and float(raw_range[0]) <= 0.0
                    ):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="action_scale_randomize.scale_range low must be > 0.0",
                            target="action_scale_randomize.scale_range",
                        )
                    if raw_range is None:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="action_scale_randomize.scale_range is required",
                            target="action_scale_randomize.scale_range",
                        )
                    per_joint = params.get("per_joint")
                    if per_joint is not None and not isinstance(per_joint, bool):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="action_scale_randomize.per_joint must be a boolean",
                            target="action_scale_randomize.per_joint",
                        )
                    action_items = [a for a in task_snapshot.get("actions") or [] if isinstance(a, dict)]
                    raw_action_name = params.get("action_name")
                    resolved = (
                        raw_action_name
                        if isinstance(raw_action_name, str) and raw_action_name
                        else next(
                            (
                                str(a.get("name") or a.get("component_type") or "")
                                for a in action_items
                            ),
                            "",
                        )
                    )
                    for action_item in action_items:
                        if (
                            str(action_item.get("name") or action_item.get("component_type") or "") == resolved
                            and action_item.get("component_type") == "joint_position"
                            and isinstance(action_item.get("params"), dict)
                            and action_item["params"].get("runtime_scale_range") is not None
                        ):
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message=(
                                    f"action_scale_randomize cannot target action {resolved!r}: "
                                    "it declares runtime_scale_range (use one per-episode action scale source)"
                                ),
                                target="action_scale_randomize.action_name",
                            )
                if ctype == "actuator_dynamics_randomize":
                    rej = _check_actuator_dynamics_randomize_params(params, task_snapshot=task_snapshot)
                    if rej is not None:
                        return rej
                if ctype in {"track_lin_vel_xy", "track_ang_vel_z"}:
                    raw_std = params.get("std")
                    if raw_std is not None and not _is_positive_finite_number(raw_std):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"{ctype}.std must be a positive finite number",
                            target=f"{ctype}.std",
                        )
                elif ctype == "bad_orientation":
                    raw_angle = params.get("limit_angle")
                    if raw_angle is not None and (
                        not _is_finite_number(raw_angle)
                        or not (0.0 < float(raw_angle) <= math.pi)
                    ):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="bad_orientation.limit_angle must be finite and in (0, pi]",
                            target="bad_orientation.limit_angle",
                        )
                elif ctype == "reward_weight_curriculum":
                    for wkey in ("start_weight", "end_weight"):
                        if params.get(wkey) is not None and not _is_finite_number(params[wkey]):
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message=f"reward_weight_curriculum.{wkey} must be a finite number",
                                target=f"reward_weight_curriculum.{wkey}",
                            )
                    raw_start = params.get("start_iteration", 0)
                    if isinstance(raw_start, bool) or not isinstance(raw_start, int) or raw_start < 0:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="reward_weight_curriculum.start_iteration must be a non-negative integer",
                            target="reward_weight_curriculum.start_iteration",
                        )
                    raw_end = params.get("end_iteration")
                    if raw_end is not None and (
                        isinstance(raw_end, bool) or not isinstance(raw_end, int) or raw_end < raw_start
                    ):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="reward_weight_curriculum.end_iteration must be an integer >= start_iteration",
                            target="reward_weight_curriculum.end_iteration",
                        )
                if ctype == "constant_reward":
                    inject = params.get("inject_non_finite", False)
                    if inject is not None and not isinstance(inject, bool):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="constant_reward.inject_non_finite must be a boolean",
                            target="constant_reward.inject_non_finite",
                        )
                    if inject is True:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=(
                                "mjlab engine does not execute constant_reward.inject_non_finite=True "
                                "(CPU debugger probe only)"
                            ),
                            target="constant_reward.inject_non_finite",
                        )
                    raw_val = params.get("value")
                    if raw_val is not None and not _is_finite_number(raw_val):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="constant_reward.value must be a finite number",
                            target="constant_reward.value",
                        )
                elif ctype == "undesired_contacts":
                    raw_thresh = params.get("force_threshold")
                    if raw_thresh is not None and not _is_positive_finite_number(raw_thresh):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="undesired_contacts.force_threshold must be a positive finite number",
                            target="undesired_contacts.force_threshold",
                        )
                elif ctype == "time_out":
                    raw_steps = params.get("max_episode_steps")
                    if raw_steps is not None:
                        if not _is_positive_int(raw_steps):
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message="time_out.params.max_episode_steps must be a positive integer",
                                target="time_out.max_episode_steps",
                            )
                        if timeout_steps is not None and timeout_steps != raw_steps:
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message=(
                                    f"conflicting time_out.params.max_episode_steps values: "
                                    f"{timeout_steps} != {raw_steps}"
                                ),
                                target="time_out.max_episode_steps",
                            )
                        timeout_steps = raw_steps

    # Backstop for every component: a NaN/inf anywhere in params must never be executed (the
    # JSON snapshot path would otherwise have turned it into ``null``).
    for section in TASK_SECTIONS:
        for item in task_snapshot.get(section) or []:
            if not isinstance(item, dict):
                continue
            non_finite = first_non_finite(item.get("params"), "params")
            if non_finite is not None:
                ctype = str(item.get("component_type") or section)
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=f"{ctype}: " + describe_problem(non_finite[0], non_finite[1]),
                    target=f"{ctype}.{non_finite[0]}",
                )

    conflict = check_dr_conflicts(
        _snapshot_events(task_snapshot),
        [item for item in task_snapshot.get("randomization") or [] if isinstance(item, dict)],
        task_snapshot.get("scene"),
    )
    if conflict is not None:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE", message=conflict[1], target=conflict[0]
        )

    rej = _check_recovery_event_graph(task_snapshot)
    if rej is not None:
        return rej

    defaults = default_task_scene()
    timestep: float = float(defaults.physics.timestep)
    scene = task_snapshot.get("scene")
    if isinstance(scene, dict):
        physics = scene.get("physics")
        if isinstance(physics, dict):
            if "timestep" in physics and physics["timestep"] is not None:
                if not _is_positive_finite_number(physics["timestep"]):
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message="scene.physics.timestep must be a positive finite number",
                        target="scene.physics.timestep",
                    )
                timestep = float(physics["timestep"])
            rej = _check_vec3_dict(physics.get("gravity"), target="scene.physics.gravity")
            if rej is not None:
                return rej

        ground = scene.get("ground")
        friction_supported = (
            "ground.friction" in caps.scene_supported or "scene.ground.friction" in caps.scene_supported
        )
        if isinstance(ground, dict):
            for size_key in ("size_x", "size_y"):
                if ground.get(size_key) is not None and not _is_positive_finite_number(ground[size_key]):
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message=f"scene.ground.{size_key} must be a positive finite number",
                        target=f"scene.ground.{size_key}",
                    )
            if ground.get("friction") is not None:
                if friction_supported:
                    # mjlab 1.3.0 plane terrain has no friction knob; only MuJoCo default 1.0 is executable.
                    if _float_differs(ground["friction"], 1.0):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=(
                                f"mjlab 1.3.0 can only execute ground.friction=1.0 "
                                f"(got {ground['friction']})"
                            ),
                            target="scene.ground.friction",
                        )
                elif _float_differs(ground["friction"], defaults.ground.friction):
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message=(
                            f"mjlab engine does not execute ground.friction={ground['friction']} "
                            f"(default {defaults.ground.friction})"
                        ),
                        target="scene.ground.friction",
                    )

        robot_init = scene.get("robot_init")
        if isinstance(robot_init, dict):
            rej = _check_vec3_dict(robot_init.get("position"), target="scene.robot_init.position")
            if rej is not None:
                return rej
            rej = _check_quat_dict(robot_init.get("orientation"), target="scene.robot_init.orientation")
            if rej is not None:
                return rej
            jpos = robot_init.get("joint_positions")
            if isinstance(jpos, dict):
                for jname, jval in jpos.items():
                    if not _is_finite_number(jval):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"scene.robot_init.joint_positions.{jname} must be a finite number",
                            target=f"scene.robot_init.joint_positions.{jname}",
                        )

        randomization = scene.get("randomization")
        if isinstance(randomization, dict):
            all_randomization_supported = (
                "scene.randomization" in caps.scene_supported
                or "randomization" in caps.scene_supported
            )
            ordered_keys = list(_RANDOMIZATION_FIELDS) + sorted(
                key for key in randomization if key not in _RANDOMIZATION_FIELDS
            )
            for key in ordered_keys:
                if key not in randomization:
                    continue
                val = randomization[key]
                key_supported = (
                    all_randomization_supported
                    or f"scene.randomization.{key}" in caps.scene_supported
                    or f"randomization.{key}" in caps.scene_supported
                )
                if not key_supported:
                    if _is_non_empty_range(val):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"mjlab engine does not execute scene.randomization.{key}",
                            target=f"scene.randomization.{key}",
                        )
                    continue
                if key == "domain_randomization" or key in CORRUPTION_FLAGS:
                    if val is not None and not isinstance(val, bool):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"scene.randomization.{key} must be a boolean",
                            target=f"scene.randomization.{key}",
                        )
                    continue
                if val is not None:
                    if not isinstance(val, (list, tuple)) or len(val) != 2:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"scene.randomization.{key} must be a [low, high] pair",
                            target=f"scene.randomization.{key}",
                        )
                    raw_low, raw_high = val[0], val[1]
                    if (
                        isinstance(raw_low, bool)
                        or isinstance(raw_high, bool)
                        or not isinstance(raw_low, (int, float))
                        or not isinstance(raw_high, (int, float))
                    ):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"scene.randomization.{key} bounds must be finite numbers",
                            target=f"scene.randomization.{key}",
                        )
                    low, high = safe_float(raw_low), safe_float(raw_high)
                    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"scene.randomization.{key} must have finite low <= high",
                            target=f"scene.randomization.{key}",
                        )
                    if key == "friction_range" and low < 0.0:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="scene.randomization.friction_range low must be >= 0.0",
                            target="scene.randomization.friction_range",
                        )

        if (
            "target" not in caps.scene_supported
            and "scene.target" not in caps.scene_supported
            and scene.get("target") is not None
        ):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message="mjlab engine does not execute scene.target",
                target="scene.target",
            )

        if scene.get("actuator_models") is not None:
            if (
                "actuator_models" not in caps.scene_supported
                and "scene.actuator_models" not in caps.scene_supported
            ):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message="mjlab engine does not execute scene.actuator_models",
                    target="scene.actuator_models",
                )
            raw_models_for_backlash = scene["actuator_models"]
            if (
                isinstance(raw_models_for_backlash, list)
                and any(
                    isinstance(entry, dict) and entry.get("backlash") is not None
                    for entry in raw_models_for_backlash
                )
                and "scene.actuator_models.backlash" not in caps.scene_supported
                and "actuator_models.backlash" not in caps.scene_supported
            ):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message="mjlab engine does not execute scene.actuator_models.backlash",
                    target="scene.actuator_models.backlash",
                )
            rej = _check_scene_actuator_models(
                scene["actuator_models"],
                role_binding=task_snapshot.get("role_binding"),
                task_snapshot=task_snapshot,
                model_structure=model_structure,
                defer_unresolved_backlash=defer_unresolved_backlash,
            )
            if rej is not None:
                return rej

        if scene.get("terrain") is not None:
            if (
                "terrain" not in caps.scene_supported
                and "scene.terrain" not in caps.scene_supported
            ):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message="mjlab engine does not execute scene.terrain",
                    target="scene.terrain",
                )
            rej = _check_scene_terrain(scene["terrain"])
            if rej is not None:
                return rej

        foundations = {k: scene[k] for k in _SCENE_FOUNDATION_KEYS if scene.get(k) is not None}
        for key in foundations:
            if key not in caps.scene_supported and f"scene.{key}" not in caps.scene_supported:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=f"mjlab engine does not execute scene.{key}",
                    target=f"scene.{key}",
                )
        rej = _check_scene_foundation(foundations)
        if rej is not None:
            return rej

        reset = scene.get("reset")
        if isinstance(reset, dict) and reset.get("fall_height") is not None:
            if not _is_finite_number(reset["fall_height"]):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message="scene.reset.fall_height must be a finite number",
                    target="scene.reset.fall_height",
                )
        if (
            "reset.fall_height" not in caps.scene_supported
            and "scene.reset.fall_height" not in caps.scene_supported
            and isinstance(reset, dict)
            and reset.get("fall_height") is not None
            and _float_differs(reset["fall_height"], defaults.reset.fall_height)
        ):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=(
                    f"mjlab engine does not execute reset.fall_height={reset['fall_height']} "
                    f"(default {defaults.reset.fall_height})"
                ),
                target="scene.reset.fall_height",
            )
        if isinstance(reset, dict) and reset.get("max_episode_steps") is not None:
            scene_steps = reset["max_episode_steps"]
            if not _is_positive_int(scene_steps):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message="scene.reset.max_episode_steps must be a positive integer",
                    target="scene.reset.max_episode_steps",
                )
            if timeout_steps is not None and scene_steps != timeout_steps:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        f"conflicting max_episode_steps: scene.reset.max_episode_steps={scene_steps} "
                        f"!= time_out.params.max_episode_steps={timeout_steps}"
                    ),
                    target="scene.reset.max_episode_steps",
                )

        obstacles = scene.get("obstacles")
        if isinstance(obstacles, list):
            if len(obstacles) > caps.max_box_obstacles:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        f"mjlab engine supports at most {caps.max_box_obstacles} box obstacles "
                        f"(got {len(obstacles)})"
                    ),
                    target="scene.obstacles",
                )
            for idx, obs in enumerate(obstacles):
                if not isinstance(obs, dict):
                    continue
                obs_target = f"scene.obstacles[{idx}]"
                rej = _check_vec3_dict(obs.get("position"), target=f"{obs_target}.position")
                if rej is not None:
                    return rej
                rej = _check_vec3_dict(
                    obs.get("half_extents"),
                    target=f"{obs_target}.half_extents",
                    positive=True,
                )
                if rej is not None:
                    return rej
                rej = _check_quat_dict(obs.get("orientation"), target=f"{obs_target}.orientation")
                if rej is not None:
                    return rej

    raw_decimation = task_snapshot.get("decimation", caps.decimation)
    if not _is_positive_int(raw_decimation):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"decimation must be a positive integer (got {raw_decimation!r})",
            target="decimation",
        )
    decimation = int(raw_decimation)

    if "control_dt" in task_snapshot and task_snapshot["control_dt"] is not None:
        raw_control_dt = task_snapshot["control_dt"]
        if not _is_positive_finite_number(raw_control_dt):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"control_dt must be a positive finite number (got {raw_control_dt!r})",
                target="control_dt",
            )
        control_dt = float(raw_control_dt)
        expected_dt = timestep * float(decimation)
        if not math.isfinite(expected_dt) or abs(control_dt - expected_dt) > _DT_TOL:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=(
                    f"control_dt={control_dt} != scene.physics.timestep*decimation="
                    f"{timestep}*{decimation}={expected_dt}"
                ),
                target="control_dt",
            )

    return None


def _snapshot_events(task_snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    raw = task_snapshot.get("events") or []
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _snapshot_randomization(task_snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    raw = task_snapshot.get("randomization") or []
    return [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []


def _check_gait_item(
    ctype: str, params: Any, *, task_snapshot: dict[str, Any]
) -> CapabilityRejection | None:
    """ORW-81/82 rules, shared with the engine through ``tasks.gait_params`` and ``pose_params``."""
    scene = task_snapshot.get("scene")
    check = check_pose_component if ctype in POSE_REWARD_PARAMS else check_gait_component
    problem = check(
        ctype,
        {} if params is None else params,
        sensors=scene.get("sensors") if isinstance(scene, dict) else None,
        commands=[c for c in task_snapshot.get("commands") or [] if isinstance(c, dict)],
    )
    if problem is None:
        return None
    where, message = problem
    if not where.startswith("scene."):
        where = f"{ctype}.{where}" if where else ctype
    return CapabilityRejection(
        code="UNSUPPORTED_BY_ENGINE", message=f"{ctype}: {message}", target=where
    )


def _check_curriculum_item(
    ctype: str, params: Any, *, task_snapshot: dict[str, Any]
) -> CapabilityRejection | None:
    """ORW-84 rules, shared with the engine through ``tasks.curriculum_params``."""
    params = {} if params is None else params
    if ctype in CURRICULUM_TYPES:
        problem = check_curriculum_component(
            ctype,
            params,
            commands=[c for c in task_snapshot.get("commands") or [] if isinstance(c, dict)],
            reward_names={
                str(r.get("name") or r.get("component_type"))
                for r in task_snapshot.get("rewards") or []
                if isinstance(r, dict)
            },
        )
    else:
        problem = check_command_params(ctype, params)
    if problem is None:
        return None
    where, message = problem
    return CapabilityRejection(
        code="UNSUPPORTED_BY_ENGINE",
        message=f"{ctype}: {message}",
        target=f"{ctype}.{where}" if where else ctype,
    )


def _check_dr_item(ctype: str, params: Any) -> CapabilityRejection | None:
    """ORW-83 rules, shared with the engine through ``tasks.dr_params``."""
    params = {} if params is None else params
    if ctype == "reset_root_state":
        problem = check_pose_range(params.get("pose_range")) if isinstance(params, dict) else None
    else:
        problem = check_dr_component(ctype, params)
    if problem is None:
        return None
    where, message = problem
    return CapabilityRejection(
        code="UNSUPPORTED_BY_ENGINE",
        message=f"{ctype}: {message}",
        target=f"{ctype}.{where}" if where else ctype,
    )


def _check_recovery_item(
    ctype: str,
    params: Any,
    *,
    task_snapshot: dict[str, Any],
    model_structure: dict[str, Any] | None = None,
) -> CapabilityRejection | None:
    """Recovery / disturbance components (ORW-59): shared rules from ``tasks.recovery_params``.

    ``model_structure`` (when available) enables the fixed-base check for the root-only events;
    a non-root ``body_name`` is rejected by the engine translator (the structure has no parentage).
    """
    params_obj = {} if params is None else params
    target_items = _snapshot_events(task_snapshot)
    if ctype == "event_param_curriculum":
        target_items = target_items + _snapshot_randomization(task_snapshot)
    issues = check_recovery_component(ctype, params_obj, events=target_items)
    if issues:
        issue = issues[0]
        target = f"{ctype}.{issue.path}" if issue.path else ctype
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"{ctype}: {issue.message}",
            target=target,
        )
    joints = model_structure.get("joints") if isinstance(model_structure, dict) else None
    if isinstance(joints, list):
        free_count = sum(1 for j in joints if isinstance(j, dict) and j.get("type") == "free")
        free_issue = check_free_joint_count(ctype, free_count)
        if free_issue is not None:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=free_issue.message,
                target=f"{ctype}.{free_issue.path}",
            )
    if ctype != "event_param_curriculum" and params_obj.get("body_name") is None:
        binding = task_snapshot.get("role_binding")
        base_body = binding.get("base_body") if isinstance(binding, dict) else None
        if not isinstance(base_body, str) or not base_body.strip():
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"{ctype} requires body_name or role_binding.base_body",
                target=f"{ctype}.body_name",
            )
    return None


def _check_recovery_event_graph(task_snapshot: dict[str, Any]) -> CapabilityRejection | None:
    scene = task_snapshot.get("scene")
    randomization = scene.get("randomization") if isinstance(scene, dict) else None
    xy_set = isinstance(randomization, dict) and randomization.get("robot_xy_range") is not None
    problems = check_recovery_event_graph(_snapshot_events(task_snapshot), robot_xy_range_set=xy_set)
    if problems:
        index, issue = problems[0]
        name = _snapshot_events(task_snapshot)[index].get("name")
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=issue.message,
            target=f"events.{name}",
        )
    return None


def _check_scene_terrain(raw_terrain: Any) -> CapabilityRejection | None:
    if not isinstance(raw_terrain, dict):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="scene.terrain must be an object or null",
            target="scene.terrain",
        )
    try:
        SceneTerrain.model_validate(raw_terrain)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first.get("loc", ()))
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"scene.terrain is invalid: {first.get('msg', exc)}",
            target=f"scene.terrain.{loc}" if loc else "scene.terrain",
        )
    return None


_SCENE_FOUNDATION_KEYS = ("sensors", "collisions", "solver", "soft_joint_pos_limit_factor")


def _check_scene_foundation(foundations: dict[str, Any]) -> CapabilityRejection | None:
    # Validated together: collisions are checked against the feet_contact geoms.
    try:
        TaskScene.model_validate(foundations)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first.get("loc", ()))
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"scene.{loc or 'collisions'} is invalid: {first.get('msg', exc)}",
            target=f"scene.{loc or 'collisions'}",
        )
    return None


def _check_scene_actuator_models(
    raw_models: Any,
    *,
    role_binding: Any = None,
    task_snapshot: dict[str, Any] | None = None,
    model_structure: dict[str, Any] | None = None,
    defer_unresolved_backlash: bool = False,
) -> CapabilityRejection | None:
    if not isinstance(raw_models, list) or not raw_models:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="scene.actuator_models must be null or a non-empty list",
            target="scene.actuator_models",
        )
    parsed_models: list[SceneActuatorModel] = []
    seen_names: set[str] = set()
    for idx, entry in enumerate(raw_models):
        try:
            model = SceneActuatorModel.model_validate(entry)
        except ValidationError as exc:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"scene.actuator_models[{idx}] is invalid: {exc}",
                target=f"scene.actuator_models[{idx}]",
            )
        if model.name in seen_names:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"duplicate actuator model name {model.name!r} in scene.actuator_models",
                target=f"scene.actuator_models[{idx}].name",
            )
        seen_names.add(model.name)
        parsed_models.append(model)

    for idx, model in enumerate(parsed_models):
        problem = check_supply_fields(model.model_dump(), model_count=len(parsed_models))
        if problem is not None:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"scene.actuator_models[{idx}]: {problem[1]}",
                target=f"scene.actuator_models[{idx}].{problem[0]}",
            )

    controlled_joints: list[str] = []
    if isinstance(role_binding, dict):
        raw_joints = role_binding.get("controlled_joints")
        if isinstance(raw_joints, list):
            controlled_joints = [j for j in raw_joints if isinstance(j, str) and j]
    if not controlled_joints and isinstance(model_structure, dict):
        controlled_joints = [
            str(item.get("name"))
            for item in model_structure.get("joints") or []
            if isinstance(item, dict)
            and item.get("name")
            and item.get("type") == "hinge"
        ]

    # Per-joint override keys must resolve against real joints. Without controlled_joints
    # (and model structure), regex wildcards cannot be resolved, so require a literal match.
    for idx, model in enumerate(parsed_models):
        if model.backlash is None or not model.backlash.half_gap_by_joint:
            continue
        for joint_key in model.backlash.half_gap_by_joint:
            if controlled_joints:
                resolved = joint_key in controlled_joints and any(
                    re.fullmatch(expr, joint_key) for expr in model.target_names_expr
                )
            else:
                resolved = joint_key in model.target_names_expr
            if not resolved:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        f"scene.actuator_models[{idx}].backlash.half_gap_by_joint references "
                        f"unknown joint(s): {joint_key}"
                    ),
                    target=f"scene.actuator_models[{idx}].backlash.half_gap_by_joint",
                )

    # Position-command rule applies to every model receiving backlash, whether from a
    # static config or from actuator_dynamics_randomize.half_gap_range (incl. global DR).
    command_fields: dict[str, str] = {}
    if isinstance(model_structure, dict):
        for item in model_structure.get("actuators") or []:
            if isinstance(item, dict) and item.get("target") and item.get("command_field"):
                command_fields.setdefault(str(item["target"]), str(item["command_field"]))
    all_names = {model.name for model in parsed_models}
    static_names = {model.name for model in parsed_models if model.backlash is not None}
    dr_names: set[str] = set()
    raw_randomization = (task_snapshot or {}).get("randomization") or []
    if isinstance(raw_randomization, list):
        for item in raw_randomization:
            if not isinstance(item, dict):
                continue
            if item.get("component_type") != "actuator_dynamics_randomize":
                continue
            params = item.get("params")
            if not isinstance(params, dict) or params.get("half_gap_range") is None:
                continue
            target_name = params.get("actuator_model_name")
            if isinstance(target_name, str) and target_name:
                dr_names.add(target_name)
            else:
                dr_names.update(all_names)
    backlash_names = static_names | dr_names
    for idx, model in enumerate(parsed_models):
        if model.name not in backlash_names or model.kind != "xml":
            continue
        if not command_fields:
            if defer_unresolved_backlash:
                continue
            if model.name in dr_names:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        f"scene.actuator_models[{idx}].backlash from half_gap_range requires a "
                        "position command; cannot verify XML command field without model structure"
                    ),
                    target=f"scene.actuator_models[{idx}].backlash",
                )
            continue
        matched: list[str] = []
        for expr in model.target_names_expr:
            matched.extend(
                j for j in controlled_joints if re.fullmatch(expr, j) and j not in matched
            )
        for joint in matched:
            field = command_fields.get(joint)
            if field is None or field == "position":
                continue
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=(
                    f"scene.actuator_models[{idx}].backlash requires a position command; "
                    f"joint {joint!r} XML actuator resolves to command_field {field!r}"
                ),
                target=f"scene.actuator_models[{idx}].backlash",
            )

    if isinstance(role_binding, dict):
        raw_joints = role_binding.get("controlled_joints")
        if isinstance(raw_joints, list) and raw_joints:
            controlled_joints = [j for j in raw_joints if isinstance(j, str) and j]
            covered_by: dict[str, str] = {}
            for idx, model in enumerate(parsed_models):
                for expr in model.target_names_expr:
                    pattern = re.compile(expr)
                    matched = [j for j in controlled_joints if pattern.fullmatch(j)]
                    if not matched:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=(
                                f"scene.actuator_models[{idx}] expression {expr!r} "
                                "does not match any controlled joint"
                            ),
                            target=f"scene.actuator_models[{idx}].target_names_expr",
                        )
                    for joint_name in matched:
                        if joint_name in covered_by:
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message=(
                                    f"joint {joint_name!r} is covered by multiple actuator models "
                                    f"({covered_by[joint_name]!r} and {model.name!r})"
                                ),
                                target=f"scene.actuator_models[{idx}].target_names_expr",
                            )
                        covered_by[joint_name] = model.name
            uncovered = [j for j in controlled_joints if j not in covered_by]
            if uncovered:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        "controlled joints not covered by scene.actuator_models: "
                        + ", ".join(uncovered)
                    ),
                    target="scene.actuator_models",
                )
            for idx, model in enumerate(parsed_models):
                if model.backlash is None or not model.backlash.half_gap_by_joint:
                    continue
                model_joints = {j for j, owner in covered_by.items() if owner == model.name}
                unknown_joints = sorted(set(model.backlash.half_gap_by_joint) - model_joints)
                if unknown_joints:
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message=(
                            f"scene.actuator_models[{idx}].backlash.half_gap_by_joint references "
                            f"unknown joint(s): {', '.join(unknown_joints)}"
                        ),
                        target=f"scene.actuator_models[{idx}].backlash.half_gap_by_joint",
                    )
    return None


def _check_actuator_dynamics_randomize_params(
    params: dict[str, Any],
    *,
    task_snapshot: dict[str, Any],
) -> CapabilityRejection | None:
    scene = task_snapshot.get("scene")
    raw_models = scene.get("actuator_models") if isinstance(scene, dict) else None
    if not isinstance(raw_models, list) or not raw_models:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="actuator_dynamics_randomize requires scene.actuator_models to be configured",
            target="actuator_dynamics_randomize",
        )
    model_names = {
        str(item.get("name")) for item in raw_models if isinstance(item, dict) and item.get("name")
    }
    target_name = params.get("actuator_model_name")
    if target_name is not None:
        if not isinstance(target_name, str) or not target_name.strip():
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message="actuator_dynamics_randomize.actuator_model_name must be a non-empty string",
                target="actuator_dynamics_randomize.actuator_model_name",
            )
        if target_name not in model_names:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=(
                    f"actuator_dynamics_randomize.actuator_model_name {target_name!r} "
                    "does not match any scene.actuator_models entry"
                ),
                target="actuator_dynamics_randomize.actuator_model_name",
            )

    if params.get("half_gap_range") is not None:
        for model_item in raw_models:
            if not isinstance(model_item, dict):
                continue
            if target_name is not None and model_item.get("name") != target_name:
                continue
            item_backlash = model_item.get("backlash")
            if isinstance(item_backlash, dict) and item_backlash.get("half_gap_by_joint"):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        "actuator_dynamics_randomize.half_gap_range cannot be combined with "
                        f"half_gap_by_joint on actuator model {model_item.get('name')!r} "
                        "(per-joint gaps are not sampled per episode)"
                    ),
                    target="actuator_dynamics_randomize.half_gap_range",
                )

    problem = check_friction_flags(params)
    if problem is not None:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"actuator_dynamics_randomize: {problem[1]}",
            target=f"actuator_dynamics_randomize.{problem[0]}",
        )

    dr_keys = (
        "kp_scale_range",
        "kd_scale_range",
        "voltage_range",
        "friction_scale_range",
        "delay_steps_range",
        "half_gap_range",
    )
    if not any(params.get(key) is not None for key in dr_keys):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="actuator_dynamics_randomize requires at least one randomization range",
            target="actuator_dynamics_randomize",
        )

    for strict_pos_key in ("kp_scale_range", "voltage_range"):
        raw = params.get(strict_pos_key)
        if (
            isinstance(raw, (list, tuple))
            and len(raw) == 2
            and _is_finite_number(raw[0])
            and float(raw[0]) <= 0.0
        ):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"actuator_dynamics_randomize.{strict_pos_key} low must be > 0.0",
                target=f"actuator_dynamics_randomize.{strict_pos_key}",
            )

    raw_delay = params.get("delay_steps_range")
    if raw_delay is not None:
        if (
            not isinstance(raw_delay, (list, tuple))
            or len(raw_delay) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in raw_delay)
        ):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message="actuator_dynamics_randomize.delay_steps_range must be a [min_lag, max_lag] integer pair",
                target="actuator_dynamics_randomize.delay_steps_range",
            )
        lo, hi = int(raw_delay[0]), int(raw_delay[1])
        if lo < 0 or hi > MAX_ACTUATOR_DELAY_STEPS or lo > hi:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=(
                    f"actuator_dynamics_randomize.delay_steps_range must satisfy "
                    f"0 <= min_lag <= max_lag <= {MAX_ACTUATOR_DELAY_STEPS}"
                ),
                target="actuator_dynamics_randomize.delay_steps_range",
            )

    if raw_delay is not None and isinstance(raw_delay, (list, tuple)) and len(raw_delay) == 2:
        for model_item in raw_models:
            if not isinstance(model_item, dict):
                continue
            if target_name is not None and model_item.get("name") != target_name:
                continue
            if (
                model_item.get("delay_physics_steps") is not None
                or model_item.get("delay_physics_steps_range") is not None
            ):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        "actuator_dynamics_randomize.delay_steps_range (control steps) cannot be "
                        f"combined with physics-step delay on actuator model {model_item.get('name')!r}"
                    ),
                    target="actuator_dynamics_randomize.delay_steps_range",
                )

    raw_half_gap = params.get("half_gap_range")
    if raw_half_gap is not None:
        rej = _check_finite_range_pair(
            raw_half_gap,
            target="actuator_dynamics_randomize.half_gap_range",
            non_negative=True,
        )
        if rej is not None:
            return rej
        low_gap, high_gap = float(raw_half_gap[0]), float(raw_half_gap[1])
        if high_gap > MAX_ACTUATOR_BACKLASH_RAD:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=(
                    "actuator_dynamics_randomize.half_gap_range must satisfy "
                    f"0 <= low <= high <= {MAX_ACTUATOR_BACKLASH_RAD}"
                ),
                target="actuator_dynamics_randomize.half_gap_range",
            )
    return None


def _is_positive_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    numeric = safe_float(value)
    return math.isfinite(numeric) and numeric > 0.0


def _is_positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


_PPO_SCHEDULES: frozenset[str] = frozenset({"adaptive", "fixed"})


def _is_non_negative_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    numeric = safe_float(value)
    return math.isfinite(numeric) and numeric >= 0.0


def _is_finite_bounded_number(value: Any, *, low: float, high: float, low_open: bool) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    numeric = safe_float(value)
    if not math.isfinite(numeric) or numeric > high or numeric < low:
        return False
    return numeric > low if low_open else numeric >= low


def check_algorithm_profile(
    algorithm_payload: dict[str, Any] | None,
    *,
    save_interval: int | None = None,
) -> CapabilityRejection | None:
    """Validate AlgorithmProfile hyperparameters and save_interval before engine launch.

    Rejects unknown hyperparameter keys with ``UNSUPPORTED_BY_ENGINE`` rather than
    silently ignoring them.
    """
    if not isinstance(algorithm_payload, dict):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm profile must be an object",
            target="algorithm",
        )

    unknown_top = sorted(key for key in algorithm_payload if key not in _ALLOWED_ALGORITHM_TOP_KEYS)
    if unknown_top:
        key = unknown_top[0]
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"mjlab engine does not support algorithm profile field '{key}'",
            target=f"algorithm.{key}",
        )

    raw_id = algorithm_payload.get("id")
    if raw_id is not None and (not isinstance(raw_id, str) or not raw_id.strip()):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm profile 'id' must be a non-empty string",
            target="algorithm.id",
        )

    algo_kind = algorithm_payload.get("algorithm")
    if algo_kind is None:
        algo_kind = PPO_ALGORITHM_KIND
    registered = get_algorithm_kind(algo_kind if isinstance(algo_kind, str) else None)
    if not isinstance(algo_kind, str) or registered is None or algo_kind not in SUPPORTED_ALGORITHM_KINDS:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"mjlab engine does not support algorithm '{algo_kind}'",
            target="algorithm.algorithm",
        )

    hparams = algorithm_payload.get("hyperparameters")
    if hparams is None:
        hparams = {}
    elif not isinstance(hparams, dict):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameters must be an object",
            target="algorithm.hyperparameters",
        )

    allowed_keys = (
        DISTILLATION_HYPERPARAMETER_KEYS
        if algo_kind == DISTILLATION_ALGORITHM_KIND
        else SUPPORTED_PPO_HYPERPARAMETERS
    )
    unknown_keys = sorted(key for key in hparams if key not in allowed_keys)
    if unknown_keys:
        key = unknown_keys[0]
        runner_name = "distillation adapter" if algo_kind == DISTILLATION_ALGORITHM_KIND else "mjlab PPO runner"
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=(
                f"{runner_name} does not support algorithm hyperparameter '{key}' "
                f"(supported: {', '.join(sorted(allowed_keys))})"
            ),
            target=f"algorithm.hyperparameters.{key}",
        )

    for key in ("actor_hidden_dims", "critic_hidden_dims", "activation", "obs_normalization"):
        if key not in hparams:
            continue
        value = hparams[key]
        if key.endswith("_dims"):
            valid = isinstance(value, list) and bool(value) and all(type(v) is int and v > 0 for v in value)
        elif key == "activation":
            valid = value in ("elu", "relu", "tanh", "selu", "sigmoid")
        else:
            valid = isinstance(value, bool)
        if not valid:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE", message=f"invalid PPO network setting {key}",
                target=f"algorithm.hyperparameters.{key}",
            )

    if "learning_rate" in hparams and not _is_positive_finite_number(hparams["learning_rate"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'learning_rate' must be a positive finite number",
            target="algorithm.hyperparameters.learning_rate",
        )

    if "clip_param" in hparams and not _is_positive_finite_number(hparams["clip_param"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'clip_param' must be a positive finite number",
            target="algorithm.hyperparameters.clip_param",
        )

    if "num_steps_per_env" in hparams and not _is_positive_int(hparams["num_steps_per_env"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'num_steps_per_env' must be a positive integer",
            target="algorithm.hyperparameters.num_steps_per_env",
        )

    # ORW-85: optional RSL-RL PPO hyperparameters. Mirrors engine
    # orbit_engine_mjlab.ppo_config.validate_algorithm_profile; the shared
    # fixture backend/tests/fixtures/algorithm_profile_cases.json pins both.
    if "num_learning_epochs" in hparams and not _is_positive_int(hparams["num_learning_epochs"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'num_learning_epochs' must be a positive integer",
            target="algorithm.hyperparameters.num_learning_epochs",
        )
    if "entropy_coef" in hparams and not _is_non_negative_finite_number(hparams["entropy_coef"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'entropy_coef' must be a finite non-negative number",
            target="algorithm.hyperparameters.entropy_coef",
        )
    if "gamma" in hparams and not _is_finite_bounded_number(
        hparams["gamma"], low=0.0, high=1.0, low_open=True
    ):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'gamma' must be a finite number > 0 and <= 1",
            target="algorithm.hyperparameters.gamma",
        )
    if "lam" in hparams and not _is_finite_bounded_number(
        hparams["lam"], low=0.0, high=1.0, low_open=False
    ):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'lam' must be a finite number >= 0 and <= 1",
            target="algorithm.hyperparameters.lam",
        )
    if "value_loss_coef" in hparams and not _is_non_negative_finite_number(
        hparams["value_loss_coef"]
    ):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'value_loss_coef' must be a finite non-negative number",
            target="algorithm.hyperparameters.value_loss_coef",
        )
    if "use_clipped_value_loss" in hparams and not isinstance(
        hparams["use_clipped_value_loss"], bool
    ):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'use_clipped_value_loss' must be a boolean",
            target="algorithm.hyperparameters.use_clipped_value_loss",
        )
    if "max_grad_norm" in hparams and not _is_positive_finite_number(hparams["max_grad_norm"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'max_grad_norm' must be a positive finite number",
            target="algorithm.hyperparameters.max_grad_norm",
        )
    if "desired_kl" in hparams and not _is_positive_finite_number(hparams["desired_kl"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'desired_kl' must be a positive finite number",
            target="algorithm.hyperparameters.desired_kl",
        )
    if "schedule" in hparams and (
        not isinstance(hparams["schedule"], str) or hparams["schedule"] not in _PPO_SCHEDULES
    ):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'schedule' must be one of adaptive, fixed",
            target="algorithm.hyperparameters.schedule",
        )
    if "init_std" in hparams and not _is_positive_finite_number(hparams["init_std"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'init_std' must be a positive finite number",
            target="algorithm.hyperparameters.init_std",
        )

    if save_interval is not None and not _is_positive_int(save_interval):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="save_interval must be a positive integer",
            target="save_interval",
        )

    if algo_kind == DISTILLATION_ALGORITHM_KIND:
        coef_rejection = _check_distillation_coefficients(hparams)
        if coef_rejection is not None:
            return coef_rejection
        balancing_rejection = check_distillation_balancing(hparams)
        if balancing_rejection is not None:
            return balancing_rejection
        if "warm_start" in hparams:
            value = hparams["warm_start"]
            if not isinstance(value, str) or value not in _WARM_START_MODES:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        "algorithm hyperparameter 'warm_start' must be one of "
                        + ", ".join(_WARM_START_MODES)
                    ),
                    target="algorithm.hyperparameters.warm_start",
                )

    if not registered.implemented:
        return CapabilityRejection(
            code="ALGORITHM_NOT_IMPLEMENTED",
            message=f"algorithm '{algo_kind}' is registered but not implemented",
            target="algorithm.algorithm",
        )

    return None


# PET-153 / ORW-61 per-expert balancing and decoupled distillation optimizer.
# Mirrors orbit_engine_mjlab.distillation_config.validate_balancing_hyperparameters;
# backend/tests/fixtures/distillation_balancing_cases.json pins both validators.
_EXPERT_WEIGHT_KEYS = ("bc_weight", "distill_weight")
_SAMPLE_BALANCING_MODES = ("global_mean", "per_expert_mean", "balanced_oversample")
_SAMPLE_BALANCING_KEYS = ("mode", "min_expert_samples_per_minibatch", "max_oversample_ratio")
_DISTILL_OPTIMIZER_MODES = ("shared", "decoupled")
_DISTILL_LR_SCHEDULES = ("constant", "linear", "cosine")
_DISTILL_OPTIMIZER_KEYS = (
    "mode",
    "learning_rate",
    "lr_schedule",
    "min_learning_rate",
    "weight_decay",
    "max_grad_norm",
    "updates_per_iteration",
)
MAX_EXPERT_WEIGHT = 1.0e6
MAX_OVERSAMPLE_RATIO_BOUND = 1.0e6
MAX_MIN_EXPERT_SAMPLES = 1_000_000
MAX_DISTILL_LEARNING_RATE = 1.0
MAX_DISTILL_WEIGHT_DECAY = 1.0
MAX_DISTILL_GRAD_NORM = 1.0e6
MAX_DISTILL_UPDATES_PER_ITERATION = 10_000
# ORW-67: opt-in frozen-teacher warm start modes; absent = legacy copy.
_WARM_START_MODES = ("teacher_fold",)


def _balancing_reject(message: str, target: str) -> CapabilityRejection:
    return CapabilityRejection(
        code="UNSUPPORTED_BY_ENGINE",
        message=message,
        target=f"algorithm.hyperparameters.{target}",
    )


def _balancing_number(
    value: Any, *, target: str, low: float, high: float, low_open: bool
) -> CapabilityRejection | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _balancing_reject(f"{target} must be a finite number", target)
    try:
        numeric = float(value)
    except OverflowError:
        return _balancing_reject(f"{target} must be a finite number", target)
    if not math.isfinite(numeric) or numeric > high or numeric < low or (low_open and numeric <= low):
        bound = f"> {low}" if low_open else f">= {low}"
        return _balancing_reject(f"{target} must be a finite number {bound} and <= {high}", target)
    return numeric


def _balancing_int(value: Any, *, target: str, low: int, high: int) -> CapabilityRejection | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < low or value > high:
        return _balancing_reject(f"{target} must be an integer between {low} and {high}", target)
    return None


def _balancing_enum(value: Any, *, target: str, allowed: tuple[str, ...]) -> CapabilityRejection | None:
    if not isinstance(value, str) or value not in allowed:
        return _balancing_reject(f"{target} must be one of {', '.join(allowed)}", target)
    return None


def _balancing_object(value: Any, *, target: str, allowed: tuple[str, ...]) -> CapabilityRejection | None:
    if not isinstance(value, dict):
        return _balancing_reject(f"{target} must be an object", target)
    for key in value:
        if not isinstance(key, str) or key not in allowed:
            return _balancing_reject(f"{target} does not support field {key!r}", f"{target}.{key}")
    return None


def check_distillation_balancing(hparams: dict[str, Any]) -> CapabilityRejection | None:
    """Validate expert_weights, sample_balancing and distill_optimizer shapes and ranges."""
    if "expert_weights" in hparams:
        raw = hparams["expert_weights"]
        if not isinstance(raw, dict):
            return _balancing_reject("expert_weights must be an object keyed by expert_id", "expert_weights")
        for expert_id, entry in raw.items():
            target = f"expert_weights.{expert_id}"
            if not isinstance(expert_id, str) or not expert_id or expert_id != expert_id.strip():
                return _balancing_reject(
                    "expert_weights keys must be non-empty expert_ids without surrounding whitespace",
                    "expert_weights",
                )
            rejection = _balancing_object(entry, target=target, allowed=_EXPERT_WEIGHT_KEYS)
            if rejection is not None:
                return rejection
            for key in _EXPERT_WEIGHT_KEYS:
                if key not in entry:
                    continue
                checked = _balancing_number(
                    entry[key], target=f"{target}.{key}", low=0.0, high=MAX_EXPERT_WEIGHT, low_open=False
                )
                if isinstance(checked, CapabilityRejection):
                    return checked

    if "sample_balancing" in hparams:
        raw = hparams["sample_balancing"]
        rejection = _balancing_object(raw, target="sample_balancing", allowed=_SAMPLE_BALANCING_KEYS)
        if rejection is not None:
            return rejection
        mode = "global_mean"
        if "mode" in raw:
            rejection = _balancing_enum(raw["mode"], target="sample_balancing.mode", allowed=_SAMPLE_BALANCING_MODES)
            if rejection is not None:
                return rejection
            mode = raw["mode"]
        for key in ("min_expert_samples_per_minibatch", "max_oversample_ratio"):
            if key in raw and mode != "balanced_oversample":
                return _balancing_reject(
                    f"sample_balancing.{key} requires sample_balancing.mode 'balanced_oversample'",
                    f"sample_balancing.{key}",
                )
        if "min_expert_samples_per_minibatch" in raw:
            rejection = _balancing_int(
                raw["min_expert_samples_per_minibatch"],
                target="sample_balancing.min_expert_samples_per_minibatch",
                low=1,
                high=MAX_MIN_EXPERT_SAMPLES,
            )
            if rejection is not None:
                return rejection
        if "max_oversample_ratio" in raw:
            checked = _balancing_number(
                raw["max_oversample_ratio"],
                target="sample_balancing.max_oversample_ratio",
                low=1.0,
                high=MAX_OVERSAMPLE_RATIO_BOUND,
                low_open=False,
            )
            if isinstance(checked, CapabilityRejection):
                return checked

    if "distill_optimizer" in hparams:
        raw = hparams["distill_optimizer"]
        rejection = _balancing_object(raw, target="distill_optimizer", allowed=_DISTILL_OPTIMIZER_KEYS)
        if rejection is not None:
            return rejection
        mode = "shared"
        if "mode" in raw:
            rejection = _balancing_enum(raw["mode"], target="distill_optimizer.mode", allowed=_DISTILL_OPTIMIZER_MODES)
            if rejection is not None:
                return rejection
            mode = raw["mode"]
        if mode == "shared":
            for key in _DISTILL_OPTIMIZER_KEYS:
                if key != "mode" and key in raw:
                    return _balancing_reject(
                        f"distill_optimizer.{key} requires distill_optimizer.mode 'decoupled'",
                        f"distill_optimizer.{key}",
                    )
            return None
        if "learning_rate" not in raw:
            return _balancing_reject(
                "distill_optimizer.learning_rate is required when mode is 'decoupled'",
                "distill_optimizer.learning_rate",
            )
        learning_rate = _balancing_number(
            raw["learning_rate"],
            target="distill_optimizer.learning_rate",
            low=0.0,
            high=MAX_DISTILL_LEARNING_RATE,
            low_open=True,
        )
        if isinstance(learning_rate, CapabilityRejection):
            return learning_rate
        schedule = "constant"
        if "lr_schedule" in raw:
            rejection = _balancing_enum(
                raw["lr_schedule"], target="distill_optimizer.lr_schedule", allowed=_DISTILL_LR_SCHEDULES
            )
            if rejection is not None:
                return rejection
            schedule = raw["lr_schedule"]
        if "min_learning_rate" in raw:
            if schedule == "constant":
                return _balancing_reject(
                    "distill_optimizer.min_learning_rate requires lr_schedule 'linear' or 'cosine'",
                    "distill_optimizer.min_learning_rate",
                )
            checked = _balancing_number(
                raw["min_learning_rate"],
                target="distill_optimizer.min_learning_rate",
                low=0.0,
                high=learning_rate,
                low_open=False,
            )
            if isinstance(checked, CapabilityRejection):
                return checked
        for key, high in (("weight_decay", MAX_DISTILL_WEIGHT_DECAY), ("max_grad_norm", MAX_DISTILL_GRAD_NORM)):
            if key not in raw:
                continue
            checked = _balancing_number(
                raw[key],
                target=f"distill_optimizer.{key}",
                low=0.0,
                high=high,
                low_open=key == "max_grad_norm",
            )
            if isinstance(checked, CapabilityRejection):
                return checked
        if "updates_per_iteration" in raw:
            rejection = _balancing_int(
                raw["updates_per_iteration"],
                target="distill_optimizer.updates_per_iteration",
                low=1,
                high=MAX_DISTILL_UPDATES_PER_ITERATION,
            )
            if rejection is not None:
                return rejection
    return None


def check_distillation_expert_weight_ids(hparams: dict[str, Any], expert_ids: Any) -> CapabilityRejection | None:
    """Reject expert_weights entries naming an expert that is not a selected teacher."""
    weights = hparams.get("expert_weights")
    if not isinstance(weights, dict) or not weights:
        return None
    known = {str(item) for item in expert_ids}
    for expert_id in weights:
        if expert_id not in known:
            return _balancing_reject(
                f"expert_weights references unknown expert_id {expert_id!r}",
                f"expert_weights.{expert_id}",
            )
    return None


def _check_distillation_coefficients(hparams: dict[str, Any]) -> CapabilityRejection | None:
    values: dict[str, float] = {}
    for key in ("distill_coef", "bc_coef"):
        raw = hparams.get(key, 0.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(safe_float(raw)):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"algorithm hyperparameter '{key}' must be a finite non-negative number",
                target=f"algorithm.hyperparameters.{key}",
            )
        numeric = safe_float(raw)
        if numeric < 0.0:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"algorithm hyperparameter '{key}' must be a finite non-negative number",
                target=f"algorithm.hyperparameters.{key}",
            )
        values[key] = numeric
    if values["distill_coef"] <= 0.0 and values["bc_coef"] <= 0.0:
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="distill_coef and bc_coef must include at least one value greater than 0",
            target="algorithm.hyperparameters.distill_coef",
        )
    return None
