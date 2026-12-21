"""Static TaskRevision ↔ ModelRevision contract validation.

Checks component registration, parameter schemas, model entity references,
observation/action dimensions, and declared units. Returns precise diagnostic
items (level/code/message/target) without launching GPU simulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from orbit_backend.domain import TaskComponentRef, TaskRevision
from orbit_backend.mjcf.structure import Diagnostic
from orbit_backend.tasks.plugins import PluginLoadError, load_plugin_ref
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

# (component_type, param_name) -> non_negative (True requires low >= 0.0)
_RANGE_PAIR_PARAMS: dict[tuple[str, str], bool] = {
    ("uniform_velocity", "lin_vel_x"): False,
    ("uniform_velocity", "lin_vel_y"): False,
    ("uniform_velocity", "ang_vel_z"): False,
    ("reset_joints", "position_range"): False,
    ("joint_friction_randomize", "friction_scale"): True,
    ("actuator_gain_randomize", "gain_scale"): True,
}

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

    _validate_task_timing(task, diagnostics=diagnostics)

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

            dim = _compute_dim(
                resolved,
                params,
                resolved_refs,
                catalog=catalog,
                target=target,
                diagnostics=diagnostics,
            )
            if section == "observations":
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

    contract_summaries_payload = _validate_heterogeneous_observations(
        task,
        catalog=catalog,
        action_dim=action_dim,
        diagnostics=diagnostics,
        plugins_root=plugins_root,
        plugin_hashes=plugin_hashes,
        reward_names=reward_names,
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

    errors = [item for item in diagnostics if item.level == "ERROR"]
    status: Literal["valid", "invalid"] = "invalid" if errors else "valid"
    return TaskValidationResult(
        status=status,
        diagnostics=diagnostics,
        observation_dim=obs_dim if status == "valid" else None,
        action_dim=action_dim if action_dim > 0 else (0 if status == "valid" else None),
        plugin_hashes=plugin_hashes,
        observation_contracts=contract_summaries_payload if status == "valid" else None,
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
        self.hinge_joints = {
            str(item.get("name") or "")
            for item in structure.get("joints") or []
            if isinstance(item, dict) and item.get("type") == "hinge" and item.get("name")
        }
        self.actuators = _named_set(structure.get("actuators"))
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


def _validate_params(
    component: BuiltinComponent,
    params: dict[str, Any],
    *,
    reward_names: set[str],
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
        if _check_param_type(spec, params[key], target=f"{target}.params.{key}", diagnostics=diagnostics):
            valid_keys.add(key)

    _validate_param_constraints(
        component,
        params,
        valid_keys=valid_keys,
        reward_names=reward_names,
        target=target,
        diagnostics=diagnostics,
    )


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
    if expected == "float" and not math.isfinite(float(value)):
        diagnostics.append(
            ValidationItem(
                level="ERROR",
                code="non_finite_param",
                message=f"parameter must be a finite number (got {value!r})",
                target=target,
            )
        )
        return False
    if expected == "float_list" and not all(math.isfinite(float(item)) for item in value):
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


def _compute_dim(
    component: BuiltinComponent,
    params: dict[str, Any],
    resolved_refs: dict[str, list[str]],
    *,
    catalog: _ModelCatalog | None = None,
    target: str = "",
    diagnostics: list[ValidationItem] | None = None,
) -> int | None:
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
    student_dim: int,
) -> list[dict[str, Any]]:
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
        return []
    validate_observation_contracts(
        contracts,
        list(task.observation_mappings),
        diagnostics=diagnostics,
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
    for contract in contracts:
        dim = 0
        last_action_slots: list[str] = []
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
            field_dim = _compute_dim(
                resolved,
                params,
                resolved_refs,
                catalog=catalog,
                target=target,
                diagnostics=diagnostics,
            )
            if resolved.component_type == "last_action":
                last_action_slots.append(target)
            elif field_dim is not None:
                dim += field_dim
        if last_action_slots:
            if action_dim <= 0:
                for slot in last_action_slots:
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
        dimensions[contract.contract_id] = dim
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

    if task.action_contracts:
        validate_action_contracts(list(task.action_contracts), diagnostics=diagnostics)
    return contract_summaries(contracts, dimensions)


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
