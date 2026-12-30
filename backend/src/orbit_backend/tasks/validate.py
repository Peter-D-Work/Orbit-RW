"""Static TaskRevision ↔ ModelRevision contract validation.

Checks component registration, parameter schemas, model entity references,
observation/action dimensions, and declared units. Returns precise diagnostic
items (level/code/message/target) without launching GPU simulation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from orbit_backend.domain import TaskComponentRef, TaskRevision
from orbit_backend.mjcf.structure import Diagnostic
from orbit_backend.tasks.observation_params import check_observation_contracts, foot_dim
from orbit_backend.tasks.action_clip import ActionClipError, parse_action_clip, resolve_action_clip
from orbit_backend.tasks.finite import safe_float
from orbit_backend.tasks.joint_pos import (
    JointPosParamError,
    parse_joint_pos_relative_to,
    scene_robot_init_joint_positions,
    validate_relative_home,
    validate_relative_joint_names,
    with_task_semantics,
)
from orbit_backend.tasks.plugins import PluginLoadError, load_plugin_ref
from orbit_backend.tasks.scene import (
    MAX_ACTUATOR_BACKLASH_RAD,
    MAX_ACTUATOR_DELAY_STEPS,
    SceneActuatorBacklash,
    TaskScene,
    check_scene_collision_geoms,
)
from orbit_backend.tasks.gait_params import GAIT_PARAMS, check_gait_component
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
)
from orbit_backend.tasks.pose_params import POSE_REWARD_PARAMS, check_pose_component
from orbit_backend.tasks.recovery_params import (
    RECOVERY_COMPONENT_TYPES,
    check_recovery_component,
    check_free_joint_count,
    check_recovery_event_graph,
    mixture_joint_offset_names,
)
from orbit_backend.tasks.registry import (
    BuiltinComponent,
    ParamSpec,
    RefKind,
    TASK_SECTIONS,
    TaskSection,
    get_component,
)

ValidationLevel = Literal["ERROR", "WARNING"]

_DT_TOL = 1e-6
_MAX_UNIFORM_VECTOR_DIM = 64

# (component_type, param_name) -> non_negative (True requires low >= 0.0)
_RANGE_PAIR_PARAMS: dict[tuple[str, str], bool] = {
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
_CLIP_COMPONENTS: frozenset[str] = frozenset({"joint_position", "joint_effort"})

_POSITIVE_FLOAT_PARAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("track_lin_vel_xy", "std"),
        ("track_ang_vel_z", "std"),
        ("undesired_contacts", "force_threshold"),
    }
)


@dataclass(frozen=True)
class ValidationItem:
    level: ValidationLevel
    code: str
    message: str
    target: str

    def as_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "code": self.code,
            "message": self.message,
            "target": self.target,
        }


@dataclass(frozen=True)
class TaskValidationResult:
    status: Literal["valid", "invalid"]
    diagnostics: list[ValidationItem]
    observation_dim: int | None
    action_dim: int | None
    plugin_hashes: dict[str, str]
    observation_contracts: list[dict[str, Any]] | None = None
    observation_field_dims: dict[str, dict[str, int]] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "diagnostics": [item.as_dict() for item in self.diagnostics],
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "plugin_hashes": dict(self.plugin_hashes),
            "observation_contracts": list(self.observation_contracts or []),
        }


def validate_task_against_model(
    task: TaskRevision,
    model_structure: dict[str, Any],
    *,
    plugins_root: Path | None = None,
    role_binding: Any | None = None,
    expert_rule_config: dict[str, Any] | None = None,
) -> TaskValidationResult:
    """Validate a task revision against an extracted model structure tree."""
    diagnostics: list[ValidationItem] = []
    plugin_hashes: dict[str, str] = {}
    effective_binding = role_binding if role_binding is not None else task.role_binding
    catalog = _ModelCatalog(model_structure, role_binding=effective_binding)

    obs_dim = 0
    action_dim = 0
    last_action_slots: list[str] = []
    reward_names = {item.name for item in task.rewards}
    command_types: dict[str, str] = {}
    vector_command_dims: dict[str, int] = {}

    _validate_task_timing(task, diagnostics=diagnostics)
    _validate_scene_actuator_models(task, catalog=catalog, diagnostics=diagnostics)
    _validate_scene_collision_geoms(task, model_structure, diagnostics=diagnostics)
    _validate_recovery_event_graph(task, diagnostics=diagnostics)
    conflict = check_dr_conflicts(
        _event_items(task),
        [item.model_dump() for item in task.randomization],
        task.scene if isinstance(task.scene, dict) else task.scene.model_dump(),
    )
    if conflict is not None:
        diagnostics.append(
            ValidationItem(
                level="ERROR", code="invalid_randomization", message=conflict[1], target=conflict[0]
            )
        )

    duplicate = check_curriculum_set([item.model_dump() for item in task.curriculum])
    if duplicate is not None:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="duplicate_curriculum",
                message=duplicate[1],
                target=f"curriculum[{duplicate[0]}]",
            )
        )

    from orbit_backend.tasks.observations import student_observation_fields

    for section in TASK_SECTIONS:
        components: list[TaskComponentRef] = (
            student_observation_fields(task) if section == "observations" else getattr(task, section)
        )
        for index, component in enumerate(components):
            target = f"{section}[{index}].{component.name}"
            if component.weight is not None and (
                isinstance(component.weight, bool)
                or not isinstance(component.weight, (int, float))
                or not math.isfinite(float(component.weight))
            ):
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="non_finite_weight",
                        message="component weight must be a finite number",
                        target=f"{target}.weight",
                    )
                )
            resolved = _resolve_component(
                component,
                section=section,
                target=target,
                diagnostics=diagnostics,
                plugins_root=plugins_root,
                plugin_hashes=plugin_hashes,
            )
            if resolved is None:
                continue

            params = dict(component.params)
            _validate_params(
                resolved,
                params,
                reward_names=reward_names,
                command_types=command_types,
                target=target,
                diagnostics=diagnostics,
            )
            resolved_refs = _resolve_and_check_refs(
                resolved,
                params,
                catalog=catalog,
                target=target,
                diagnostics=diagnostics,
            )
            if resolved.component_type == "joint_pos":
                _validate_joint_pos_relative(
                    component.params, task=task, catalog=catalog, target=target, diagnostics=diagnostics
                )

            if resolved.component_type in _CLIP_COMPONENTS and params.get("clip") is not None:
                _validate_action_clip(
                    params["clip"],
                    catalog=catalog,
                    actuator_names=resolved_refs.get("actuator_names", []),
                    target=f"{target}.params.clip",
                    diagnostics=diagnostics,
                )
            if (
                resolved.component_type == "joint_position"
                and params.get("joint_target_limits") is not None
            ):
                _validate_action_clip(
                    params["joint_target_limits"],
                    catalog=catalog,
                    actuator_names=resolved_refs.get("actuator_names", []),
                    target=f"{target}.params.joint_target_limits",
                    diagnostics=diagnostics,
                )
            if resolved.component_type == "action_scale_randomize":
                _validate_action_scale_randomize(
                    params,
                    action_names=[item.name for item in task.actions],
                    actions=list(task.actions),
                    target=target,
                    diagnostics=diagnostics,
                )
            if resolved.component_type == "action_over_limit":
                _validate_action_over_limit(
                    params,
                    actions=list(task.actions),
                    target=target,
                    diagnostics=diagnostics,
                )
            if resolved.component_type == "actuator_dynamics_randomize":
                _validate_actuator_dynamics_randomize(
                    task,
                    params,
                    target=target,
                    diagnostics=diagnostics,
                )

            if resolved.component_type in GAIT_PARAMS or resolved.component_type in POSE_REWARD_PARAMS:
                _validate_gait_component(
                    task,
                    resolved.component_type,
                    dict(component.params),
                    target=target,
                    diagnostics=diagnostics,
                )

            if resolved.component_type in CURRICULUM_TYPES or resolved.component_type in {
                "uniform_velocity",
                "uniform_vector",
            }:
                _validate_curriculum_component(
                    task,
                    resolved.component_type,
                    dict(component.params),
                    target=target,
                    diagnostics=diagnostics,
                )

            if resolved.component_type in DR_EVENT_PARAMS or resolved.component_type in {
                "reset_root_state",
                "actuator_dynamics_randomize",
            }:
                _validate_dr_component(
                    resolved.component_type,
                    dict(component.params),
                    target=target,
                    diagnostics=diagnostics,
                )

            if resolved.component_type in RECOVERY_COMPONENT_TYPES:
                _validate_recovery_component(
                    task,
                    resolved.component_type,
                    dict(component.params),
                    catalog=catalog,
                    role_binding=effective_binding,
                    target=target,
                    diagnostics=diagnostics,
                )

            dim = _compute_dim(
                resolved,
                params,
                resolved_refs,
                catalog=catalog,
                vector_command_dims=vector_command_dims,
                sensors=_scene_sensors(task),
                target=target,
                diagnostics=diagnostics,
            )
            if section == "commands":
                if component.name in command_types:
                    diagnostics.append(
                        ValidationItem(
                            level="ERROR",
                            code="duplicate_command_name",
                            message=f"duplicate command name {component.name!r} in task.commands",
                            target=target,
                        )
                    )
                else:
                    command_types[component.name] = resolved.component_type
                    if resolved.component_type == "uniform_vector" and dim is not None:
                        vector_command_dims[component.name] = dim
            elif section == "observations":
                if resolved.component_type == "last_action":
                    last_action_slots.append(target)
                elif dim is not None:
                    obs_dim += dim
            elif section == "actions" and dim is not None:
                action_dim += dim

    for slot in last_action_slots:
        if action_dim <= 0:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="last_action_requires_actions",
                    message="last_action observation requires a resolvable action dimension",
                    target=slot,
                )
            )
        else:
            obs_dim += action_dim

    contract_summaries_payload, contract_field_dims = _validate_heterogeneous_observations(
        task,
        catalog=catalog,
        action_dim=action_dim,
        diagnostics=diagnostics,
        plugins_root=plugins_root,
        plugin_hashes=plugin_hashes,
        reward_names=reward_names,
        command_types=command_types,
        vector_command_dims=vector_command_dims,
        student_dim=obs_dim,
    )
    if expert_rule_config is not None:
        diagnostics.extend(validate_expert_rule_config(task, expert_rule_config))

    if (
        action_dim > 0
        and catalog.expected_actuator_count > 0
        and action_dim != catalog.expected_actuator_count
    ):
        subject = (
            "bound actuator count"
            if "actuator" in catalog.role_lists
            else "model actuator count"
        )
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="action_dim_mismatch",
                message=(
                    f"action dimension {action_dim} does not match {subject} "
                    f"{catalog.expected_actuator_count}"
                ),
                target="actions",
            )
        )

    # Student fields are checked twice (observations and contracts); report relative errors once.
    seen_relative: set[tuple[str, str]] = set()
    unique: list[ValidationItem] = []
    for item in diagnostics:
        if item.code in _RELATIVE_JOINT_POS_CODES:
            if (item.code, item.message) in seen_relative:
                continue
            seen_relative.add((item.code, item.message))
        unique.append(item)
    diagnostics = unique
    errors = [item for item in diagnostics if item.level == "ERROR"]
    status: Literal["valid", "invalid"] = "invalid" if errors else "valid"
    return TaskValidationResult(
        status=status,
        diagnostics=diagnostics,
        observation_dim=obs_dim if status == "valid" else None,
        action_dim=action_dim if action_dim > 0 else (0 if status == "valid" else None),
        plugin_hashes=plugin_hashes,
        observation_contracts=contract_summaries_payload if status == "valid" else None,
        observation_field_dims=contract_field_dims if status == "valid" else None,
    )


def walking_task_template(*, task_id: str, content_sha256: str) -> TaskRevision:
    """Generic locomotion template using ``*`` refs so it binds across robots."""
    return TaskRevision(
        task_id=task_id,
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        commands=[
            TaskComponentRef(name="velocity", component_type="uniform_velocity", params={}),
        ],
        observations=[
            TaskComponentRef(
                name="base_lin_vel",
                component_type="base_lin_vel",
                params={"body_name": "__BASE_BODY__"},
            ),
            TaskComponentRef(
                name="base_ang_vel",
                component_type="base_ang_vel",
                params={"body_name": "__BASE_BODY__"},
            ),
            TaskComponentRef(
                name="projected_gravity",
                component_type="projected_gravity",
                params={"body_name": "__BASE_BODY__"},
            ),
            TaskComponentRef(
                name="joint_pos",
                component_type="joint_pos",
                params={"joint_names": ["*"]},
            ),
            TaskComponentRef(
                name="joint_vel",
                component_type="joint_vel",
                params={"joint_names": ["*"]},
            ),
            TaskComponentRef(name="last_action", component_type="last_action", params={}),
        ],
        actions=[
            TaskComponentRef(
                name="joint_pos",
                component_type="joint_position",
                params={"actuator_names": ["*"]},
            ),
        ],
        rewards=[
            TaskComponentRef(
                name="track_lin_vel",
                component_type="track_lin_vel_xy",
                params={"body_name": "__BASE_BODY__", "std": 0.5},
                weight=1.0,
            ),
            TaskComponentRef(
                name="track_ang_vel",
                component_type="track_ang_vel_z",
                params={"body_name": "__BASE_BODY__", "std": 0.5},
                weight=0.5,
            ),
            TaskComponentRef(
                name="orientation",
                component_type="flat_orientation_l2",
                params={"body_name": "__BASE_BODY__"},
                weight=-1.0,
            ),
            TaskComponentRef(
                name="action_rate",
                component_type="action_rate_l2",
                params={},
                weight=-0.01,
            ),
        ],
        terminations=[
            TaskComponentRef(
                name="bad_orientation",
                component_type="bad_orientation",
                params={"body_name": "__BASE_BODY__", "limit_angle": 1.0},
            ),
            TaskComponentRef(
                name="time_out",
                component_type="time_out",
                params={"max_episode_steps": 1000},
            ),
        ],
        events=[
            TaskComponentRef(
                name="reset_root",
                component_type="reset_root_state",
                params={"body_name": "__BASE_BODY__"},
            ),
            TaskComponentRef(
                name="reset_joints",
                component_type="reset_joints",
                params={"joint_names": ["*"]},
            ),
        ],
        randomization=[],
        curriculum=[],
        content_sha256=content_sha256,
    )


def bind_walking_template(task: TaskRevision, *, base_body: str) -> TaskRevision:
    """Replace ``__BASE_BODY__`` placeholders with a concrete model body name."""

    def _bind_list(items: list[TaskComponentRef]) -> list[TaskComponentRef]:
        bound: list[TaskComponentRef] = []
        for item in items:
            params = {
                key: (base_body if value == "__BASE_BODY__" else value)
                for key, value in item.params.items()
            }
            bound.append(
                TaskComponentRef(
                    name=item.name,
                    component_type=item.component_type,
                    params=params,
                    weight=item.weight,
                )
            )
        return bound

    return TaskRevision(
        id=task.id,
        task_id=task.task_id,
        revision_number=task.revision_number,
        parent_revision_id=task.parent_revision_id,
        control_dt=task.control_dt,
        decimation=task.decimation,
        commands=_bind_list(task.commands),
        observations=_bind_list(task.observations),
        observation_contracts=list(task.observation_contracts),
        observation_mappings=list(task.observation_mappings),
        action_contracts=list(task.action_contracts),
        actions=_bind_list(task.actions),
        rewards=_bind_list(task.rewards),
        terminations=_bind_list(task.terminations),
        events=_bind_list(task.events),
        randomization=_bind_list(task.randomization),
        curriculum=_bind_list(task.curriculum),
        scene=task.scene,
        role_binding=task.role_binding,
        content_sha256=task.content_sha256,
        created_at=task.created_at,
    )


class _ModelCatalog:
    def __init__(self, structure: dict[str, Any], *, role_binding: Any = None) -> None:
        self.bodies = _named_set(structure.get("bodies"))
        self.joints = _named_set(structure.get("joints"))
        self.joint_items: list[dict[str, Any]] = [
            item for item in structure.get("joints") or [] if isinstance(item, dict)
        ]
        self.joints_known = isinstance(structure.get("joints"), list)
        self.free_joint_count = sum(1 for item in self.joint_items if item.get("type") == "free")
        self.movable_joint_names = [
            str(item.get("name") or "")
            for item in self.joint_items
            if item.get("name") and item.get("type") != "free"
        ]
        self.hinge_joints = {
            str(item.get("name") or "")
            for item in structure.get("joints") or []
            if isinstance(item, dict) and item.get("type") == "hinge" and item.get("name")
        }
        self.actuators = _named_set(structure.get("actuators"))
        # target joint -> MJCF command field ("position" | "velocity" | "effort" | "unsupported")
        self.actuator_command_fields: dict[str, str] = {}
        for item in structure.get("actuators") or []:
            if isinstance(item, dict) and item.get("target") and item.get("command_field"):
                self.actuator_command_fields.setdefault(str(item["target"]), str(item["command_field"]))
        self.sensors = _named_set(structure.get("sensors"))
        self.sensor_dims: dict[str, int] = {}
        for item in structure.get("sensors") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            if not name:
                continue
            raw_dim = item.get("dim")
            if isinstance(raw_dim, int) and not isinstance(raw_dim, bool) and raw_dim > 0:
                self.sensor_dims[name] = raw_dim
        self.geoms = _named_set(structure.get("geoms"))
        self.sites = _named_set(structure.get("sites"))
        self.role_lists = _extract_role_binding_lists(role_binding)
        self.actuator_count = len(self.actuators)
        self.expected_actuator_count = (
            len(self.role_lists["actuator"])
            if "actuator" in self.role_lists
            else self.actuator_count
        )

    def names_for(self, kind: RefKind) -> set[str]:
        return {
            "body": self.bodies,
            "joint": self.joints,
            "actuator": self.actuators,
            "sensor": self.sensors,
            "geom": self.geoms,
            "site": self.sites,
        }[kind]

    def expand_star(self, kind: RefKind) -> list[str]:
        bound = self.role_lists.get(kind)
        if bound:
            return list(bound)
        if kind == "joint":
            return sorted(self.hinge_joints)
        if kind == "body":
            return sorted(name for name in self.bodies if name != "world")
        return sorted(self.names_for(kind))


def _extract_role_binding_lists(binding: Any) -> dict[RefKind, list[str]]:
    if binding is None:
        return {}
    mapping: dict[RefKind, str] = {
        "joint": "controlled_joints",
        "actuator": "actuators",
        "body": "contact_bodies",
        "sensor": "pose_sensors",
        "site": "target_sites",
    }
    result: dict[RefKind, list[str]] = {}
    for kind, field in mapping.items():
        raw = binding.get(field) if isinstance(binding, dict) else getattr(binding, field, None)
        if isinstance(raw, list) and raw:
            names = [str(item) for item in raw if isinstance(item, str) and item]
            if names:
                result[kind] = names
    return result


def _named_set(items: Any) -> set[str]:
    if not isinstance(items, list):
        return set()
    return {str(item.get("name") or "") for item in items if isinstance(item, dict) and item.get("name")}


def _resolve_component(
    component: TaskComponentRef,
    *,
    section: TaskSection,
    target: str,
    diagnostics: list[ValidationItem],
    plugins_root: Path | None,
    plugin_hashes: dict[str, str],
) -> BuiltinComponent | None:
    ctype = component.component_type
    if ctype.startswith("plugin://"):
        if plugins_root is None:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="plugin_root_required",
                    message="plugin components require a plugins whitelist directory",
                    target=target,
                )
            )
            return None
        try:
            loaded = load_plugin_ref(ctype, plugins_root=plugins_root)
        except PluginLoadError as exc:
            diagnostics.append(
                ValidationItem(level="ERROR", code=exc.code, message=exc.message, target=target)
            )
            return None
        plugin_hashes[ctype] = loaded.sha256
        return BuiltinComponent(
            component_type=ctype,
            section=section,
            description=f"plugin {loaded.module}:{loaded.symbol}",
            params_schema={},
            dim_mode="none",
        )

    builtin = get_component(ctype)
    if builtin is None:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="unknown_component_type",
                message=f"component_type {ctype!r} is not in the builtin registry",
                target=target,
            )
        )
        return None
    if builtin.section != section:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="component_section_mismatch",
                message=(
                    f"component {ctype!r} belongs to section {builtin.section!r}, "
                    f"not {section!r}"
                ),
                target=target,
            )
        )
        return None
    return builtin


def _validate_task_timing(
    task: TaskRevision,
    *,
    diagnostics: list[ValidationItem],
) -> None:
    scene = task.scene
    if isinstance(scene, dict):
        physics = scene.get("physics")
        raw_timestep = physics.get("timestep", 0.005) if isinstance(physics, dict) else 0.005
    else:
        raw_timestep = scene.physics.timestep

    control_dt_ok = (
        not isinstance(task.control_dt, bool)
        and isinstance(task.control_dt, (int, float))
        and math.isfinite(float(task.control_dt))
        and float(task.control_dt) > 0.0
    )
    if not control_dt_ok:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="invalid_control_dt",
                message=f"control_dt must be a positive finite number (got {task.control_dt!r})",
                target="control_dt",
            )
        )

    timestep_ok = (
        not isinstance(raw_timestep, bool)
        and isinstance(raw_timestep, (int, float))
        and math.isfinite(float(raw_timestep))
        and float(raw_timestep) > 0.0
    )
    if not timestep_ok:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="invalid_timestep",
                message=f"scene.physics.timestep must be a positive finite number (got {raw_timestep!r})",
                target="scene.physics.timestep",
            )
        )

    decimation_ok = (
        not isinstance(task.decimation, bool)
        and isinstance(task.decimation, int)
        and task.decimation >= 1
    )
    if not decimation_ok:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="invalid_decimation",
                message=f"decimation must be a positive integer (got {task.decimation!r})",
                target="decimation",
            )
        )

    if control_dt_ok and timestep_ok and decimation_ok:
        expected = float(raw_timestep) * float(task.decimation)
        actual = float(task.control_dt)
        if not math.isfinite(expected) or abs(actual - expected) > _DT_TOL:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="control_dt_mismatch",
                    message=(
                        f"control_dt ({actual}) must equal scene.physics.timestep * decimation "
                        f"({float(raw_timestep)} * {task.decimation} = {expected})"
                    ),
                    target="control_dt",
                )
            )


_RELATIVE_JOINT_POS_CODES = frozenset(
    {
        "invalid_relative_to",
        "invalid_home_joint_positions",
        "relative_joint_pos_home_missing",
        "relative_joint_pos_home_unmatched",
    }
)


def _validate_joint_pos_relative(
    params: dict[str, Any],
    *,
    task: TaskRevision,
    catalog: _ModelCatalog,
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    """Validate ``joint_pos.params.relative_to``, its joint names and HOME pose.

    ``params`` must be the authored params, before ref defaults are expanded.
    """
    try:
        relative_to = parse_joint_pos_relative_to(params, field_prefix=f"{target}.params")
        if relative_to == "default":
            validate_relative_joint_names(params, field_prefix=f"{target}.params")
            validate_relative_home(
                scene_robot_init_joint_positions(task.scene),
                field_prefix=f"{target}.params",
                available_joint_names=catalog.movable_joint_names,
            )
    except JointPosParamError as exc:
        target_suffix = {
            "relative_joint_pos_home_unmatched": "scene.robot_init.joint_positions",
            "joint_pos_explicit_names_required": "joint_names",
        }.get(exc.code, "relative_to")
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code=exc.code,
                message=exc.message,
                target=f"{target}.params.{target_suffix}",
            )
        )


def _validate_params(
    component: BuiltinComponent,
    params: dict[str, Any],
    *,
    reward_names: set[str],
    command_types: dict[str, str] | None = None,
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    schema = component.params_schema
    for key in params:
        if key not in schema:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="unknown_param",
                    message=f"unknown parameter {key!r} for {component.component_type}",
                    target=f"{target}.params.{key}",
                )
            )
    valid_keys: set[str] = set()
    for key, spec in schema.items():
        if key not in params:
            if spec.required and spec.default is None:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="missing_param",
                        message=f"missing required parameter {key!r}",
                        target=f"{target}.params.{key}",
                    )
                )
            continue
        if params[key] is None and not spec.required:
            continue
        if _check_param_type(spec, params[key], target=f"{target}.params.{key}", diagnostics=diagnostics):
            valid_keys.add(key)

    _validate_param_constraints(
        component,
        params,
        valid_keys=valid_keys,
        reward_names=reward_names,
        command_types=command_types,
        target=target,
        diagnostics=diagnostics,
    )


def _scene_robot_xy_range_set(task: TaskRevision) -> bool:
    scene = task.scene
    randomization = scene.get("randomization") if isinstance(scene, dict) else scene.randomization
    if isinstance(randomization, dict):
        return randomization.get("robot_xy_range") is not None
    return getattr(randomization, "robot_xy_range", None) is not None


def _event_items(task: TaskRevision) -> list[dict[str, Any]]:
    return [
        {"name": item.name, "component_type": item.component_type, "params": dict(item.params)}
        for item in task.events
    ]


def _randomization_items(task: TaskRevision) -> list[dict[str, Any]]:
    return [
        {"name": item.name, "component_type": item.component_type, "params": dict(item.params)}
        for item in task.randomization
    ]


def _validate_recovery_event_graph(
    task: TaskRevision,
    *,
    diagnostics: list[ValidationItem],
) -> None:
    for index, issue in check_recovery_event_graph(
        _event_items(task), robot_xy_range_set=_scene_robot_xy_range_set(task)
    ):
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code=issue.code,
                message=issue.message,
                target=f"events[{index}].{task.events[index].name}",
            )
        )


def _validate_recovery_component(
    task: TaskRevision,
    component_type: str,
    params: dict[str, Any],
    *,
    catalog: _ModelCatalog,
    role_binding: Any,
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    """Static checks for the ORW-59 recovery components.

    Known gap: ``reset_pose_mixture`` / ``push_root_velocity`` only act on the kinematic root
    body. The extracted model structure carries no body/joint parentage, so a non-root
    ``body_name`` cannot be rejected here; the engine translator rejects it before environment
    construction (``resolve_reset_root_body``). The structure records joint types only (no parent
    body), so the root-only events require exactly one free joint in the whole model: zero (fixed
    base) and several (robot plus free props) are rejected here. That the single free joint belongs
    to the task's root body is checked by the engine, which reads the MJCF.
    """
    for issue in check_recovery_component(
        component_type,
        params,
        events=_event_items(task) + _randomization_items(task),
    ):
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code=issue.code,
                message=issue.message,
                target=f"{target}.params.{issue.path}" if issue.path else f"{target}.params",
            )
        )
    if component_type == "event_param_curriculum":
        return
    free_joint_issue = (
        check_free_joint_count(component_type, catalog.free_joint_count) if catalog.joints_known else None
    )
    if free_joint_issue is not None:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code=free_joint_issue.code,
                message=free_joint_issue.message,
                target=f"{target}.params.body_name",
            )
        )
    if params.get("body_name") is None:
        base_body = (
            role_binding.get("base_body")
            if isinstance(role_binding, dict)
            else getattr(role_binding, "base_body", None)
        )
        if not isinstance(base_body, str) or not base_body.strip():
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="binding_incomplete",
                    message=f"{component_type} requires body_name or role_binding.base_body",
                    target=f"{target}.params.body_name",
                )
            )
        elif base_body not in catalog.bodies:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="unknown_body",
                    message=f"body {base_body!r} does not exist on the bound ModelRevision",
                    target=f"{target}.params.body_name",
                )
            )
    if component_type == "reset_pose_mixture":
        scalar_joints = {
            str(item.get("name") or "")
            for item in (_joint_items(catalog))
            if item.get("type") in {"hinge", "slide"}
        }
        for joint in mixture_joint_offset_names(params):
            if joint not in scalar_joints:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="unknown_joint",
                        message=(
                            f"joint {joint!r} in joint_position_offset is not a hinge/slide joint "
                            "on the bound ModelRevision"
                        ),
                        target=f"{target}.params.modes",
                    )
                )


def _validate_gait_component(
    task: TaskRevision,
    component_type: str,
    params: dict[str, Any],
    *,
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    """ORW-81/82 rules (tasks/gait_params.py, pose_params.py); entity names are checked through ref_params."""
    scene = task.scene if isinstance(task.scene, dict) else task.scene.model_dump()
    check = check_pose_component if component_type in POSE_REWARD_PARAMS else check_gait_component
    problem = check(
        component_type,
        params,
        sensors=scene.get("sensors"),
        commands=[item.model_dump() for item in task.commands],
    )
    if problem is None:
        return
    where, message = problem
    if not where.startswith("scene."):
        where = f"{target}.params.{where}" if where else f"{target}.params"
    diagnostics.append(
        ValidationItem(level="ERROR", code="invalid_gait_component", message=message, target=where)
    )


def _validate_curriculum_component(
    task: TaskRevision,
    component_type: str,
    params: dict[str, Any],
    *,
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    """ORW-84 rules (tasks/curriculum_params.py)."""
    if component_type in CURRICULUM_TYPES:
        problem = check_curriculum_component(
            component_type,
            params,
            commands=[item.model_dump() for item in task.commands],
            reward_names={item.name or item.component_type for item in task.rewards},
        )
    else:
        problem = check_command_params(component_type, params)
    if problem is None:
        return
    where, message = problem
    diagnostics.append(
        ValidationItem(
            level="ERROR",
            code="invalid_curriculum_component",
            message=message,
            target=f"{target}.params.{where}" if where else f"{target}.params",
        )
    )


def _validate_dr_component(
    component_type: str,
    params: dict[str, Any],
    *,
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    """ORW-83 rules (tasks/dr_params.py); entity names are checked through ref_params."""
    if component_type == "reset_root_state":
        problem = check_pose_range(params.get("pose_range"))
    elif component_type == "actuator_dynamics_randomize":
        problem = check_friction_flags(params)
    else:
        problem = check_dr_component(component_type, params)
    if problem is None:
        return
    where, message = problem
    diagnostics.append(
        ValidationItem(
            level="ERROR",
            code="invalid_randomization",
            message=message,
            target=f"{target}.params.{where}" if where else f"{target}.params",
        )
    )


def _joint_items(catalog: _ModelCatalog) -> list[dict[str, Any]]:
    return catalog.joint_items


def _validate_action_clip(
    value: Any,
    *,
    catalog: _ModelCatalog,
    actuator_names: list[str],
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    try:
        clip = parse_action_clip(value)
        joint_pool = list(catalog.role_lists.get("joint") or sorted(catalog.hinge_joints))
        joint_pool.extend(name for name in actuator_names if name not in joint_pool)
        resolve_action_clip(clip, joint_pool)
    except ActionClipError as exc:
        diagnostics.append(ValidationItem(level="ERROR", code=exc.code, message=exc.message, target=target))


def _validate_scene_collision_geoms(
    task: TaskRevision,
    model_structure: dict[str, Any],
    *,
    diagnostics: list[ValidationItem],
) -> None:
    scene = task.scene if isinstance(task.scene, TaskScene) else TaskScene.model_validate(task.scene)
    geoms = {
        str(item["name"]): not item.get("visual")
        for item in model_structure.get("geoms") or []
        if isinstance(item, dict) and item.get("name")
    }
    problem = check_scene_collision_geoms(scene, geoms)
    if problem is not None:
        target, message = problem
        diagnostics.append(
            ValidationItem(level="ERROR", code="invalid_scene_collisions", message=message, target=target)
        )


def _validate_scene_actuator_models(
    task: TaskRevision,
    *,
    catalog: _ModelCatalog,
    diagnostics: list[ValidationItem],
) -> None:
    scene = task.scene
    raw_models = scene.get("actuator_models") if isinstance(scene, dict) else scene.actuator_models
    if raw_models is None:
        return
    if not isinstance(raw_models, list) or not raw_models:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="invalid_actuator_models",
                message="scene.actuator_models must be null or a non-empty list",
                target="scene.actuator_models",
            )
        )
        return

    controlled_joints = list(catalog.role_lists.get("joint") or sorted(catalog.hinge_joints))
    covered_by: dict[str, str] = {}
    for idx, model in enumerate(raw_models):
        model_name = (
            str(model.get("name") or f"actuator_{idx}")
            if isinstance(model, dict)
            else model.name
        )
        exprs = (
            list(model.get("target_names_expr") or [])
            if isinstance(model, dict)
            else list(model.target_names_expr)
        )
        target_prefix = f"scene.actuator_models[{idx}]"
        raw_backlash = (
            model.get("backlash")
            if isinstance(model, dict)
            else getattr(model, "backlash", None)
        )
        backlash_overrides: dict[str, Any] = {}
        if isinstance(raw_backlash, dict):
            try:
                parsed_backlash = SceneActuatorBacklash.model_validate(raw_backlash)
            except Exception as exc:  # pydantic ValidationError
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_actuator_backlash",
                        message=f"invalid backlash configuration: {exc}",
                        target=f"{target_prefix}.backlash",
                    )
                )
            else:
                backlash_overrides = dict(parsed_backlash.half_gap_by_joint or {})
        elif raw_backlash is not None:
            backlash_overrides = dict(getattr(raw_backlash, "half_gap_by_joint", None) or {})
        model_matched_joints: set[str] = set()
        model_matched_any = False
        for expr_idx, expr in enumerate(exprs):
            try:
                pattern = re.compile(expr)
            except re.error as exc:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_actuator_target_expr",
                        message=f"invalid regex {expr!r}: {exc}",
                        target=f"{target_prefix}.target_names_expr[{expr_idx}]",
                    )
                )
                continue
            matched = [j for j in controlled_joints if pattern.fullmatch(j)]
            if not matched:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="actuator_model_unmatched_target",
                        message=(
                            f"actuator model {model_name!r} expression {expr!r} "
                            "does not match any controlled joint on the model"
                        ),
                        target=f"{target_prefix}.target_names_expr[{expr_idx}]",
                    )
                )
                continue
            model_matched_any = True
            model_matched_joints.update(matched)
            for joint_name in matched:
                prev = covered_by.get(joint_name)
                if prev is not None:
                    diagnostics.append(
                        ValidationItem(
                            level="ERROR",
                            code="actuator_model_duplicate_target",
                            message=(
                                f"joint {joint_name!r} is covered by multiple actuator models "
                                f"({prev!r} and {model_name!r})"
                            ),
                            target=f"{target_prefix}.target_names_expr[{expr_idx}]",
                        )
                    )
                else:
                    covered_by[joint_name] = model_name
        if backlash_overrides:
            unknown_joints = sorted(set(backlash_overrides) - model_matched_joints)
            if unknown_joints:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="actuator_model_unknown_backlash_joint",
                        message=(
                            f"backlash.half_gap_by_joint references unknown or unmatched "
                            f"joint(s) {unknown_joints!r} for actuator model {model_name!r}"
                        ),
                        target=f"{target_prefix}.backlash.half_gap_by_joint",
                    )
                )
        if not model_matched_any and exprs:
            # Already emitted unmatched error per expr; nothing further needed.
            pass

    uncovered = [j for j in controlled_joints if j not in covered_by]
    if uncovered:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="actuator_model_uncovered_joint",
                message=(
                    "controlled joints not covered by scene.actuator_models: "
                    + ", ".join(uncovered)
                ),
                target="scene.actuator_models",
            )
        )
    _validate_backlash_command_fields(
        task,
        raw_models,
        catalog=catalog,
        controlled_joints=controlled_joints,
        diagnostics=diagnostics,
    )


def _backlash_source_model_names(task: TaskRevision, raw_models: Any) -> set[str]:
    """Model names that receive backlash from static config or DR half_gap_range."""
    names: set[str] = set()
    all_names: set[str] = set()
    for idx, model in enumerate(raw_models or []):
        name = (
            str(model.get("name") or f"actuator_{idx}")
            if isinstance(model, dict)
            else model.name
        )
        all_names.add(name)
        backlash = (
            model.get("backlash") if isinstance(model, dict) else getattr(model, "backlash", None)
        )
        if backlash is not None:
            names.add(name)
    raw_randomization = getattr(task, "randomization", None) or []
    items = raw_randomization.values() if isinstance(raw_randomization, dict) else raw_randomization
    for component in items:
        ctype = (
            component.get("component_type")
            if isinstance(component, dict)
            else getattr(component, "component_type", None)
        )
        if ctype != "actuator_dynamics_randomize":
            continue
        params = (
            component.get("params")
            if isinstance(component, dict)
            else getattr(component, "params", None)
        ) or {}
        if params.get("half_gap_range") is None:
            continue
        target_name = params.get("actuator_model_name")
        if isinstance(target_name, str) and target_name:
            names.add(target_name)
        else:
            names.update(all_names)
    return names


def _validate_backlash_command_fields(
    task: TaskRevision,
    raw_models: Any,
    *,
    catalog: _ModelCatalog,
    controlled_joints: list[str],
    diagnostics: list[ValidationItem],
) -> None:
    """Reject backlash (static or DR half_gap_range) on non-position XML actuators."""
    backlash_names = _backlash_source_model_names(task, raw_models)
    for idx, model in enumerate(raw_models):
        if isinstance(model, dict):
            name = str(model.get("name") or f"actuator_{idx}")
            kind = model.get("kind") or "xml"
            exprs = list(model.get("target_names_expr") or [])
        else:
            name = model.name
            kind = model.kind
            exprs = list(model.target_names_expr)
        if name not in backlash_names or kind != "xml":
            continue
        matched: list[str] = []
        for expr in exprs:
            try:
                pattern = re.compile(expr)
            except re.error:
                continue
            matched.extend(j for j in controlled_joints if pattern.fullmatch(j) and j not in matched)
        for joint in matched:
            field = catalog.actuator_command_fields.get(joint)
            if field is None or field == "position":
                continue
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="backlash_requires_position_command",
                    message=(
                        f"scene.actuator_models[{idx}].backlash requires a position command; "
                        f"joint {joint!r} XML actuator resolves to command_field {field!r}"
                    ),
                    target=f"scene.actuator_models[{idx}].backlash",
                )
            )


def _validate_actuator_dynamics_randomize(
    task: TaskRevision,
    params: dict[str, Any],
    *,
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    scene = task.scene
    raw_models = scene.get("actuator_models") if isinstance(scene, dict) else scene.actuator_models
    if not raw_models:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="actuator_models_required",
                message="actuator_dynamics_randomize requires scene.actuator_models to be configured",
                target=target,
            )
        )
        model_names: set[str] = set()
    else:
        model_names = {
            str(m.get("name")) if isinstance(m, dict) else m.name for m in raw_models
        }

    model_name = params.get("actuator_model_name")
    if isinstance(model_name, str) and model_name and model_names and model_name not in model_names:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="unknown_actuator_model",
                message=(
                    f"actuator_model_name {model_name!r} does not match any entry "
                    "in scene.actuator_models"
                ),
                target=f"{target}.params.actuator_model_name",
            )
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
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="missing_param",
                message=(
                    "actuator_dynamics_randomize requires at least one of "
                    "kp_scale_range, kd_scale_range, voltage_range, "
                    "friction_scale_range, delay_steps_range, or half_gap_range"
                ),
                target=f"{target}.params",
            )
        )

    for strict_pos_key in ("kp_scale_range", "voltage_range"):
        raw = params.get(strict_pos_key)
        if (
            isinstance(raw, list)
            and len(raw) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw)
            and all(_float_is_finite(v) for v in raw)
            and float(raw[0]) <= 0.0
        ):
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="invalid_range",
                    message=f"{strict_pos_key} low ({float(raw[0])}) must be > 0.0",
                    target=f"{target}.params.{strict_pos_key}",
                )
            )

    delay_range = params.get("delay_steps_range")
    if delay_range is not None:
        if (
            not isinstance(delay_range, (list, tuple))
            or len(delay_range) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in delay_range)
        ):
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="invalid_range",
                    message="delay_steps_range must be a [min_lag, max_lag] pair of integers",
                    target=f"{target}.params.delay_steps_range",
                )
            )
        else:
            lo, hi = delay_range[0], delay_range[1]
            if lo < 0 or hi > MAX_ACTUATOR_DELAY_STEPS or lo > hi:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_range",
                        message=(
                            f"delay_steps_range must satisfy 0 <= min_lag <= max_lag <= "
                            f"{MAX_ACTUATOR_DELAY_STEPS} (got [{lo}, {hi}])"
                        ),
                        target=f"{target}.params.delay_steps_range",
                    )
                )

    if delay_range is not None and isinstance(delay_range, (list, tuple)) and len(delay_range) == 2:
        model_name = params.get("actuator_model_name")
        for model_item in raw_models or []:
            item_name = (
                str(model_item.get("name"))
                if isinstance(model_item, dict)
                else getattr(model_item, "name", None)
            )
            if isinstance(model_name, str) and model_name and item_name != model_name:
                continue
            item_delay_physics = (
                model_item.get("delay_physics_steps")
                if isinstance(model_item, dict)
                else getattr(model_item, "delay_physics_steps", None)
            )
            item_delay_physics_range = (
                model_item.get("delay_physics_steps_range")
                if isinstance(model_item, dict)
                else getattr(model_item, "delay_physics_steps_range", None)
            )
            if item_delay_physics is not None or item_delay_physics_range is not None:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_range",
                        message=(
                            "delay_steps_range (control steps) cannot be combined with "
                            f"physics-step delay on actuator model {item_name!r}"
                        ),
                        target=f"{target}.params.delay_steps_range",
                    )
                )
                break

    half_gap_range = params.get("half_gap_range")
    if half_gap_range is not None:
        if (
            not isinstance(half_gap_range, list)
            or len(half_gap_range) != 2
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float))
                for v in half_gap_range
            )
        ):
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="invalid_range",
                    message="half_gap_range must be a [low, high] pair of finite numbers",
                    target=f"{target}.params.half_gap_range",
                )
            )
        else:
            low_gap, high_gap = safe_float(half_gap_range[0]), safe_float(half_gap_range[1])
            if (
                not (math.isfinite(low_gap) and math.isfinite(high_gap))
                or low_gap < 0.0
                or high_gap > MAX_ACTUATOR_BACKLASH_RAD
                or low_gap > high_gap
            ):
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_range",
                        message=(
                            "half_gap_range must satisfy 0 <= low <= high <= "
                            f"{MAX_ACTUATOR_BACKLASH_RAD} "
                            f"(got [{low_gap}, {high_gap}])"
                        ),
                        target=f"{target}.params.half_gap_range",
                    )
                )
        for model_item in raw_models or []:
            item_name = (
                str(model_item.get("name")) if isinstance(model_item, dict) else model_item.name
            )
            if isinstance(model_name, str) and model_name and item_name != model_name:
                continue
            item_backlash = (
                model_item.get("backlash")
                if isinstance(model_item, dict)
                else getattr(model_item, "backlash", None)
            )
            item_by_joint = (
                item_backlash.get("half_gap_by_joint")
                if isinstance(item_backlash, dict)
                else getattr(item_backlash, "half_gap_by_joint", None)
            )
            if item_by_joint:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_range",
                        message=(
                            "half_gap_range cannot be combined with half_gap_by_joint on actuator "
                            f"model {item_name!r} (per-joint gaps are not sampled per episode)"
                        ),
                        target=f"{target}.params.half_gap_range",
                    )
                )


def _validate_action_scale_randomize(
    params: dict[str, Any],
    *,
    action_names: list[str],
    actions: list[TaskComponentRef] | None = None,
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    action_name = params.get("action_name")
    if isinstance(action_name, str) and action_name:
        if action_name not in action_names:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="unknown_action",
                    message=f"action_name {action_name!r} does not match any task action",
                    target=f"{target}.params.action_name",
                )
            )
    elif not action_names:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="unknown_action",
                message="action_scale_randomize requires at least one task action",
                target=f"{target}.params.action_name",
            )
        )
    if actions:
        resolved_name = action_name if isinstance(action_name, str) and action_name else actions[0].name
        for item in actions:
            if (
                item.name == resolved_name
                and item.component_type == "joint_position"
                and (item.params or {}).get("runtime_scale_range") is not None
            ):
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_randomization",
                        message=(
                            f"action_scale_randomize cannot target action {resolved_name!r}: "
                            "it declares runtime_scale_range (use one per-episode action scale source)"
                        ),
                        target=f"{target}.params.action_name",
                    )
                )
                break
    scale_range = params.get("scale_range")
    if (
        isinstance(scale_range, list)
        and len(scale_range) == 2
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in scale_range)
        and all(_float_is_finite(item) for item in scale_range)
        and float(scale_range[0]) <= 0.0
    ):
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="invalid_range",
                message=f"scale_range low ({float(scale_range[0])}) must be > 0.0",
                target=f"{target}.params.scale_range",
            )
        )


def _validate_action_over_limit(
    params: dict[str, Any],
    *,
    actions: list[TaskComponentRef],
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    action_names = [item.name for item in actions]
    action_name = params.get("action_name")
    resolved_name: str | None = None
    if isinstance(action_name, str) and action_name:
        if action_name not in action_names:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="unknown_action",
                    message=f"action_name {action_name!r} does not match any task action",
                    target=f"{target}.params.action_name",
                )
            )
        else:
            resolved_name = action_name
    elif not action_names:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="unknown_action",
                message="action_over_limit requires at least one task action",
                target=f"{target}.params.action_name",
            )
        )
    else:
        resolved_name = action_names[0]
    overshoot = params.get("overshoot")
    if (
        isinstance(overshoot, (int, float))
        and not isinstance(overshoot, bool)
        and _float_is_finite(overshoot)
        and float(overshoot) < 0.0
    ):
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="param_out_of_range",
                message=f"overshoot must be >= 0.0 (got {overshoot})",
                target=f"{target}.params.overshoot",
            )
        )
    target_action = next((item for item in actions if item.name == resolved_name), None)
    if (
        resolved_name is not None
        and isinstance(target_action, TaskComponentRef)
        and target_action.component_type != "joint_position"
    ):
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="invalid_action_over_limit",
                message=(
                    f"action_over_limit requires a joint_position action "
                    f"(action {resolved_name!r} is {target_action.component_type!r})"
                ),
                target=f"{target}.params.action_name",
            )
        )
    use_hardware_limits = params.get("use_hardware_limits")
    if use_hardware_limits is True and resolved_name is not None:
        declared = (
            isinstance(target_action, TaskComponentRef)
            and target_action.component_type == "joint_position"
            and (target_action.params or {}).get("joint_target_limits") is not None
        )
        if not declared:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="invalid_action_over_limit",
                    message=(
                        f"use_hardware_limits requires action {resolved_name!r} to declare "
                        "joint_target_limits"
                    ),
                    target=f"{target}.params.use_hardware_limits",
                )
            )


def _float_is_finite(value: Any) -> bool:
    """``isfinite`` that treats ints too large for a float as non-finite instead of raising."""
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _check_param_type(
    spec: ParamSpec,
    value: Any,
    *,
    target: str,
    diagnostics: list[ValidationItem],
) -> bool:
    expected = spec.type
    ok = False
    if expected == "float":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif expected == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif expected == "bool":
        ok = isinstance(value, bool)
    elif expected == "string":
        ok = isinstance(value, str) and bool(value)
    elif expected == "float_list":
        ok = isinstance(value, list) and all(
            isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
        )
    elif expected == "string_list":
        ok = isinstance(value, list) and all(isinstance(item, str) and item for item in value)
    elif expected == "json":
        ok = True
    if not ok:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="param_type_mismatch",
                message=f"parameter type mismatch: expected {expected}",
                target=target,
            )
        )
        return False
    if expected == "float" and not _float_is_finite(value):
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="non_finite_param",
                message=f"parameter must be a finite number (got {value!r})",
                target=target,
            )
        )
        return False
    if expected == "float_list" and not all(_float_is_finite(item) for item in value):
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="non_finite_param",
                message="parameter list must contain only finite numbers",
                target=target,
            )
        )
        return False
    if expected == "string_list" and value == ["*"] and not spec.allow_star:
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="star_not_allowed",
                message="['*'] expansion is not allowed for this parameter",
                target=target,
            )
        )
        return False
    return True


def _validate_param_constraints(
    component: BuiltinComponent,
    params: dict[str, Any],
    *,
    valid_keys: set[str],
    reward_names: set[str],
    command_types: dict[str, str] | None = None,
    target: str,
    diagnostics: list[ValidationItem],
) -> None:
    ctype = component.component_type

    for key in valid_keys:
        param_target = f"{target}.params.{key}"
        val = params[key]

        if (ctype, key) in _RANGE_PAIR_PARAMS:
            non_negative = _RANGE_PAIR_PARAMS[(ctype, key)]
            if len(val) != 2:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_range",
                        message=f"{key} must be a [low, high] pair of length 2",
                        target=param_target,
                    )
                )
            else:
                low, high = float(val[0]), float(val[1])
                if low > high:
                    diagnostics.append(
                        ValidationItem(
                            level="ERROR",
                            code="invalid_range",
                            message=f"{key} low ({low}) must be <= high ({high})",
                            target=param_target,
                        )
                    )
                elif non_negative and low < 0.0:
                    diagnostics.append(
                        ValidationItem(
                            level="ERROR",
                            code="invalid_range",
                            message=f"{key} low ({low}) must be >= 0.0",
                            target=param_target,
                        )
                    )

        if (ctype, key) in _POSITIVE_FLOAT_PARAMS and float(val) <= 0.0:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="param_out_of_range",
                    message=f"{key} must be > 0 (got {val})",
                    target=param_target,
                )
            )

        if (
            ctype == "joint_position"
            and key == "runtime_scale_range"
            and isinstance(val, list)
            and len(val) == 2
            and all(
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and _float_is_finite(item)
                for item in val
            )
            and float(val[0]) <= 0.0
        ):
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="invalid_range",
                    message=f"runtime_scale_range low ({float(val[0])}) must be > 0.0",
                    target=param_target,
                )
            )

        if ctype == "bad_orientation" and key == "limit_angle":
            angle = float(val)
            if not (0.0 < angle <= math.pi):
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="param_out_of_range",
                        message=f"limit_angle must be in (0, pi] (got {angle})",
                        target=param_target,
                    )
                )

        if ctype == "time_out" and key == "max_episode_steps" and val < 1:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="param_out_of_range",
                    message=f"max_episode_steps must be >= 1 (got {val})",
                    target=param_target,
                )
            )

    if ctype == "reward_weight_curriculum":
        if "target_name" in valid_keys:
            target_name = params["target_name"]
            if target_name not in reward_names:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="unknown_reward_target",
                        message=(
                            f"reward_weight_curriculum target_name {target_name!r} "
                            "does not match any reward in task.rewards"
                        ),
                        target=f"{target}.params.target_name",
                    )
                )
        start_iter = 0
        if "start_iteration" in valid_keys:
            start_iter = int(params["start_iteration"])
            if start_iter < 0:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="param_out_of_range",
                        message=f"start_iteration must be >= 0 (got {start_iter})",
                        target=f"{target}.params.start_iteration",
                    )
                )
                start_iter = 0
        if "end_iteration" in valid_keys:
            end_iter = int(params["end_iteration"])
            if end_iter < start_iter:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="param_out_of_range",
                        message=(
                            f"end_iteration ({end_iter}) must be >= start_iteration ({start_iter})"
                        ),
                        target=f"{target}.params.end_iteration",
                    )
                )

    if ctype == "uniform_vector":
        dim_ok: int | None = None
        if "dimension" in valid_keys:
            dim_val = int(params["dimension"])
            if not (1 <= dim_val <= _MAX_UNIFORM_VECTOR_DIM):
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="param_out_of_range",
                        message=(
                            f"dimension must be in [1, {_MAX_UNIFORM_VECTOR_DIM}] "
                            f"(got {dim_val})"
                        ),
                        target=f"{target}.params.dimension",
                    )
                )
            else:
                dim_ok = dim_val
        if "resampling_time_range" in valid_keys:
            rtr = params["resampling_time_range"]
            rtr_target = f"{target}.params.resampling_time_range"
            if len(rtr) != 2:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_range",
                        message="resampling_time_range must be a [low, high] pair of length 2",
                        target=rtr_target,
                    )
                )
            else:
                r_low, r_high = float(rtr[0]), float(rtr[1])
                if r_low <= 0.0:
                    diagnostics.append(
                        ValidationItem(
                            level="ERROR",
                            code="invalid_range",
                            message=f"resampling_time_range low ({r_low}) must be > 0.0",
                            target=rtr_target,
                        )
                    )
                elif r_low > r_high:
                    diagnostics.append(
                        ValidationItem(
                            level="ERROR",
                            code="invalid_range",
                            message=f"resampling_time_range low ({r_low}) must be <= high ({r_high})",
                            target=rtr_target,
                        )
                    )
        if dim_ok is not None:
            low_provided = params.get("low") is not None
            high_provided = params.get("high") is not None
            low_valid = not low_provided or "low" in valid_keys
            high_valid = not high_provided or "high" in valid_keys
            if "low" in valid_keys and len(params["low"]) != dim_ok:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_range",
                        message=(
                            f"low length ({len(params['low'])}) must equal dimension ({dim_ok})"
                        ),
                        target=f"{target}.params.low",
                    )
                )
                low_valid = False
            if "high" in valid_keys and len(params["high"]) != dim_ok:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="invalid_range",
                        message=(
                            f"high length ({len(params['high'])}) must equal dimension ({dim_ok})"
                        ),
                        target=f"{target}.params.high",
                    )
                )
                high_valid = False
            if low_valid and high_valid:
                eff_low = (
                    [float(item) for item in params["low"]]
                    if "low" in valid_keys
                    else [0.0] * dim_ok
                )
                eff_high = (
                    [float(item) for item in params["high"]]
                    if "high" in valid_keys
                    else [0.0] * dim_ok
                )
                for idx, (lo, hi) in enumerate(zip(eff_low, eff_high, strict=True)):
                    if lo > hi:
                        bound_target = (
                            f"{target}.params.high"
                            if "high" in valid_keys
                            else f"{target}.params.low"
                        )
                        diagnostics.append(
                            ValidationItem(
                                level="ERROR",
                                code="invalid_range",
                                message=f"low[{idx}] ({lo}) must be <= high[{idx}] ({hi})",
                                target=bound_target,
                            )
                        )
                        break

    if ctype == "vector_commands" and "command_name" in valid_keys and command_types is not None:
        cmd_name = params["command_name"]
        if cmd_name not in command_types:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="unknown_command",
                    message=(
                        f"vector_commands command_name {cmd_name!r} "
                        "does not match any command in task.commands"
                    ),
                    target=f"{target}.params.command_name",
                )
            )
        elif command_types[cmd_name] != "uniform_vector":
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="invalid_command_type",
                    message=(
                        f"vector_commands command_name {cmd_name!r} references "
                        f"{command_types[cmd_name]!r}, expected 'uniform_vector'"
                    ),
                    target=f"{target}.params.command_name",
                )
            )


def _resolve_and_check_refs(
    component: BuiltinComponent,
    params: dict[str, Any],
    *,
    catalog: _ModelCatalog,
    target: str,
    diagnostics: list[ValidationItem],
) -> dict[str, list[str]]:
    resolved: dict[str, list[str]] = {}
    for param_name, kind in component.ref_params.items():
        raw = params.get(param_name)
        if raw is None:
            default = component.params_schema.get(param_name)
            if default is not None and default.default is not None:
                raw = default.default
            else:
                continue
        names: list[str]
        if isinstance(raw, str):
            names = [raw]
        elif isinstance(raw, list) and raw == ["*"]:
            names = catalog.expand_star(kind)
            if not names:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="star_expansion_empty",
                        message=f"['*'] expanded to zero {kind} entities on the model",
                        target=f"{target}.params.{param_name}",
                    )
                )
        elif isinstance(raw, list):
            names = [str(item) for item in raw]
        else:
            continue

        known = catalog.names_for(kind)
        for name in names:
            if name not in known:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code=f"unknown_{kind}",
                        message=f"{kind} {name!r} does not exist on the bound ModelRevision",
                        target=f"{target}.params.{param_name}",
                    )
                )
        resolved[param_name] = names
        params[param_name] = names
    return resolved


def _scene_sensors(task: TaskRevision) -> Any:
    scene = task.scene if isinstance(task.scene, dict) else task.scene.model_dump()
    return scene.get("sensors")


def _compute_dim(
    component: BuiltinComponent,
    params: dict[str, Any],
    resolved_refs: dict[str, list[str]],
    *,
    catalog: _ModelCatalog | None = None,
    vector_command_dims: dict[str, int] | None = None,
    sensors: Any = None,
    target: str = "",
    diagnostics: list[ValidationItem] | None = None,
) -> int | None:
    if component.dim_mode == "sensor":
        return foot_dim(component.component_type, sensors)
    if component.component_type == "uniform_vector":
        raw_dim = params.get("dimension")
        if (
            not isinstance(raw_dim, bool)
            and isinstance(raw_dim, int)
            and 1 <= raw_dim <= _MAX_UNIFORM_VECTOR_DIM
        ):
            return raw_dim
        return None
    if component.component_type == "vector_commands":
        cmd_name = params.get("command_name")
        if isinstance(cmd_name, str) and vector_command_dims is not None:
            return vector_command_dims.get(cmd_name)
        return None
    if component.dim_mode == "none":
        return None
    if component.dim_mode == "fixed":
        return component.dim_fixed or 0
    if component.dim_mode == "refs":
        key = component.dim_refs_param
        if key is None:
            return None
        names = resolved_refs.get(key)
        if names is None:
            raw = params.get(key)
            if isinstance(raw, list):
                names = [str(item) for item in raw]
            elif isinstance(raw, str):
                names = [raw]
            else:
                return None
        if component.component_type == "sensor_reading":
            if catalog is None:
                return None
            total = 0
            valid = True
            for sensor_name in names:
                if sensor_name not in catalog.sensors:
                    valid = False
                    continue
                sensor_dim = catalog.sensor_dims.get(sensor_name)
                if sensor_dim is None:
                    valid = False
                    if diagnostics is not None:
                        diagnostics.append(
                            ValidationItem(
                                level="ERROR",
                                code="missing_sensor_dim",
                                message=(
                                    f"sensor {sensor_name!r} is missing compiled dimension "
                                    "metadata on the bound ModelRevision"
                                ),
                                target=f"{target}.params.{key}" if target else key,
                            )
                        )
                    continue
                total += sensor_dim
            return total if valid else None
        return len(names) * component.dim_per_ref
    return None


def _validate_heterogeneous_observations(
    task: TaskRevision,
    *,
    catalog: _ModelCatalog,
    action_dim: int,
    diagnostics: list[ValidationItem],
    plugins_root: Path | None,
    plugin_hashes: dict[str, str],
    reward_names: set[str],
    command_types: dict[str, str],
    vector_command_dims: dict[str, int],
    student_dim: int,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    from orbit_backend.tasks.observations import (
        check_normalization_independence,
        contract_summaries,
        resolve_observation_contracts,
        validate_action_contracts,
        validate_observation_contracts,
    )

    contracts = resolve_observation_contracts(task)
    if not contracts:
        if task.observation_mappings or task.action_contracts:
            validate_action_contracts(list(task.action_contracts), diagnostics=diagnostics)
        return [], {}
    validate_observation_contracts(
        contracts,
        list(task.observation_mappings),
        diagnostics=diagnostics,
    )
    problem = check_observation_contracts(
        [item.model_dump(mode="json") for item in contracts], sensors=_scene_sensors(task)
    )
    if problem is not None:
        diagnostics.append(
            ValidationItem(
                level="ERROR", code="invalid_observation_corruption", message=problem[1], target=problem[0]
            )
        )
    try:
        check_normalization_independence(contracts)
    except Exception as exc:  # ObservationContractError
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code=getattr(exc, "code", "OBS_NORMALIZATION_SHARED"),
                message=str(exc),
                target=getattr(exc, "target", "observation_contracts"),
            )
        )

    if task.observation_contracts and task.observations:
        student_fields = next((item.fields for item in contracts if item.role == "student"), [])
        legacy = [(item.name, item.component_type) for item in task.observations]
        student = [(item.name, item.component_type) for item in student_fields]
        if legacy != student:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="OBS_CONTRACT_STUDENT_MISMATCH",
                    message="task.observations must match the student observation contract",
                    target="observations",
                )
            )

    dimensions: dict[str, int] = {}
    contract_field_dims: dict[str, dict[str, int]] = {}
    for contract in contracts:
        dim = 0
        field_dims: dict[str, int] = {}
        last_action_slots: list[tuple[str, str]] = []
        for index, component in enumerate(contract.fields):
            target = f"observation_contracts.{contract.contract_id}.fields[{index}].{component.name}"
            resolved = _resolve_component(
                component,
                section="observations",
                target=target,
                diagnostics=diagnostics,
                plugins_root=plugins_root,
                plugin_hashes=plugin_hashes,
            )
            if resolved is None:
                continue
            params = dict(component.params)
            _validate_params(
                resolved,
                params,
                reward_names=reward_names,
                command_types=command_types,
                target=target,
                diagnostics=diagnostics,
            )
            resolved_refs = _resolve_and_check_refs(
                resolved,
                params,
                catalog=catalog,
                target=target,
                diagnostics=diagnostics,
            )
            if resolved.component_type == "joint_pos":
                _validate_joint_pos_relative(
                    component.params, task=task, catalog=catalog, target=target, diagnostics=diagnostics
                )
            field_dim = _compute_dim(
                resolved,
                params,
                resolved_refs,
                catalog=catalog,
                vector_command_dims=vector_command_dims,
                sensors=_scene_sensors(task),
                target=target,
                diagnostics=diagnostics,
            )
            if resolved.component_type == "last_action":
                last_action_slots.append((component.name, target))
            elif field_dim is not None:
                dim += field_dim
                field_dims[component.name] = field_dim
        if last_action_slots:
            if action_dim <= 0:
                for _field_name, slot in last_action_slots:
                    diagnostics.append(
                        ValidationItem(
                            level="ERROR",
                            code="last_action_requires_actions",
                            message="last_action observation requires a resolvable action dimension",
                            target=slot,
                        )
                    )
            else:
                dim += action_dim * len(last_action_slots)
                for field_name, _slot in last_action_slots:
                    field_dims[field_name] = action_dim
        dimensions[contract.contract_id] = dim
        contract_field_dims[contract.contract_id] = field_dims
        stats = contract.normalization
        for label, values in (("mean", stats.mean), ("std", stats.std)):
            if values and len(values) != dim:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="OBS_NORMALIZATION_DIM_MISMATCH",
                        message=(
                            f"normalization {label} length {len(values)} does not match "
                            f"contract dimension {dim}"
                        ),
                        target=f"observation_contracts.{contract.contract_id}.normalization.{label}",
                    )
                )
        if contract.declared_dimension is not None and contract.declared_dimension != dim:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="OBS_DIMENSION_MISMATCH",
                    message=(
                        f"declared dimension {contract.declared_dimension} does not match "
                        f"computed dimension {dim}"
                    ),
                    target=f"observation_contracts.{contract.contract_id}.declared_dimension",
                )
            )
        if contract.role == "student" and dim != student_dim:
            diagnostics.append(
                ValidationItem(
                    level="ERROR",
                    code="OBS_DIMENSION_MISMATCH",
                    message=(
                        f"student observation dimension {dim} does not match actor dimension {student_dim}"
                    ),
                    target="observation_contracts.student",
                )
            )

    for index, mapping in enumerate(task.observation_mappings):
        source_dims = contract_field_dims.get(mapping.source_contract_id, {})
        target_dims = contract_field_dims.get(mapping.target_contract_id, {})
        for field_index, item in enumerate(mapping.field_map):
            src_dim = source_dims.get(item.source_field)
            dst_dim = target_dims.get(item.target_field)
            if src_dim is not None and dst_dim is not None and src_dim != dst_dim:
                diagnostics.append(
                    ValidationItem(
                        level="ERROR",
                        code="OBS_MAPPING_INCOMPATIBLE",
                        message=(
                            f"dimension mismatch for field {item.source_field!r} ({src_dim}) -> "
                            f"{item.target_field!r} ({dst_dim})"
                        ),
                        target=f"observation_mappings[{index}].field_map[{field_index}]",
                    )
                )

    if task.action_contracts:
        validate_action_contracts(list(task.action_contracts), diagnostics=diagnostics)
    summaries = contract_summaries(contracts, dimensions)
    for index, summary in enumerate(summaries):
        try:
            summaries[index] = with_task_semantics(summary, task.scene)
        except JointPosParamError:
            continue  # already reported as a diagnostic above
    return summaries, contract_field_dims


def validate_expert_rule_config(
    task: TaskRevision,
    config: dict[str, Any] | None,
) -> list[ValidationItem]:
    """Hook: validate expert rules against ObservationContract.fields[].name."""
    from orbit_backend.tasks.expert_rules import validate_expert_rules

    return validate_expert_rules(config, task)


def diagnostics_as_structure_items(items: list[ValidationItem]) -> list[Diagnostic]:
    """Adapt task validation items to the MJCF Diagnostic dataclass when needed."""
    return [
        Diagnostic(level=item.level, code=item.code, message=item.message, target=item.target)
        for item in items
    ]
