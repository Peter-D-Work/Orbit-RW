"""Builtin MDP component registry for declarative TaskRevision configuration.

Component IDs are stable registry keys used in ``TaskComponentRef.component_type``.
Scene/ground/obstacle/initial-pose domain randomization fields belong to PET-54 and
must not be modeled as ``ParameterOverride`` entries here.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TaskSection = Literal[
    "commands",
    "observations",
    "actions",
    "rewards",
    "terminations",
    "events",
    "randomization",
    "curriculum",
]

RefKind = Literal["joint", "body", "sensor", "actuator", "geom", "site"]
ParamType = Literal["float", "int", "bool", "string", "float_list", "string_list", "json"]
DimMode = Literal["none", "fixed", "refs"]


class ParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: ParamType
    required: bool = False
    default: Any = None
    unit: str | None = None
    description: str = ""
    allow_star: bool = False


class BuiltinComponent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    component_type: str
    section: TaskSection
    description: str
    params_schema: dict[str, ParamSpec] = Field(default_factory=dict)
    ref_params: dict[str, RefKind] = Field(default_factory=dict)
    dim_mode: DimMode = "none"
    dim_fixed: int | None = None
    dim_refs_param: str | None = None
    dim_per_ref: int = 1
    output_unit: str | None = None


def _p(
    type_: ParamType,
    *,
    required: bool = False,
    default: Any = None,
    unit: str | None = None,
    description: str = "",
    allow_star: bool = False,
) -> ParamSpec:
    return ParamSpec(
        type=type_,
        required=required,
        default=default,
        unit=unit,
        description=description,
        allow_star=allow_star,
    )


def _build_registry() -> dict[str, BuiltinComponent]:
    items: list[BuiltinComponent] = [
        BuiltinComponent(
            component_type="uniform_velocity",
            section="commands",
            description="Sample planar velocity commands (lin_x, lin_y, ang_z).",
            params_schema={
                "lin_vel_x": _p("float_list", default=[-1.0, 1.0], unit="m/s"),
                "lin_vel_y": _p("float_list", default=[-0.5, 0.5], unit="m/s"),
                "ang_vel_z": _p("float_list", default=[-1.0, 1.0], unit="rad/s"),
                "heading_command": _p("bool", default=False),
            },
            dim_mode="fixed",
            dim_fixed=3,
            output_unit="mixed",
        ),
        BuiltinComponent(
            component_type="uniform_vector",
            section="commands",
            description="Sample bounded continuous vector commands of configurable dimension.",
            params_schema={
                "dimension": _p(
                    "int",
                    required=True,
                    description="Vector command dimension (1..64)",
                ),
                "low": _p(
                    "float_list",
                    default=None,
                    description="Per-element lower bounds (defaults to zeros of length dimension)",
                ),
                "high": _p(
                    "float_list",
                    default=None,
                    description="Per-element upper bounds (defaults to zeros of length dimension)",
                ),
                "resampling_time_range": _p(
                    "float_list",
                    default=[10.0, 10.0],
                    unit="s",
                    description="Positive [min, max] resampling period in seconds",
                ),
            },
            dim_mode="none",
            output_unit="1",
        ),
        BuiltinComponent(
            component_type="base_lin_vel",
            section="observations",
            description="Base linear velocity in body frame.",
            params_schema={
                "body_name": _p("string", required=True, description="Root/base body name"),
                "scale": _p("float", default=1.0),
            },
            ref_params={"body_name": "body"},
            dim_mode="fixed",
            dim_fixed=3,
            output_unit="m/s",
        ),
        BuiltinComponent(
            component_type="base_ang_vel",
            section="observations",
            description="Base angular velocity in body frame.",
            params_schema={
                "body_name": _p("string", required=True),
                "scale": _p("float", default=1.0),
            },
            ref_params={"body_name": "body"},
            dim_mode="fixed",
            dim_fixed=3,
            output_unit="rad/s",
        ),
        BuiltinComponent(
            component_type="projected_gravity",
            section="observations",
            description="Gravity vector projected into the base frame.",
            params_schema={"body_name": _p("string", required=True)},
            ref_params={"body_name": "body"},
            dim_mode="fixed",
            dim_fixed=3,
            output_unit="1",
        ),
        BuiltinComponent(
            component_type="joint_pos",
            section="observations",
            description="Selected joint positions (rad).",
            params_schema={
                "joint_names": _p(
                    "string_list",
                    required=True,
                    allow_star=True,
                    description="Joint names, or ['*'] for all non-free joints",
                ),
                "scale": _p("float", default=1.0),
            },
            ref_params={"joint_names": "joint"},
            dim_mode="refs",
            dim_refs_param="joint_names",
            dim_per_ref=1,
            output_unit="rad",
        ),
        BuiltinComponent(
            component_type="joint_vel",
            section="observations",
            description="Selected joint velocities (rad/s).",
            params_schema={
                "joint_names": _p("string_list", required=True, allow_star=True),
                "scale": _p("float", default=1.0),
            },
            ref_params={"joint_names": "joint"},
            dim_mode="refs",
            dim_refs_param="joint_names",
            dim_per_ref=1,
            output_unit="rad/s",
        ),
        BuiltinComponent(
            component_type="last_action",
            section="observations",
            description="Previous action vector (mirrors action dimension).",
            params_schema={},
            dim_mode="none",
            output_unit="1",
        ),
        BuiltinComponent(
            component_type="velocity_commands",
            section="observations",
            description="Current velocity command observation.",
            params_schema={},
            dim_mode="fixed",
            dim_fixed=3,
            output_unit="mixed",
        ),
        BuiltinComponent(
            component_type="vector_commands",
            section="observations",
            description="Current vector command observation for a declared uniform_vector command.",
            params_schema={
                "command_name": _p(
                    "string",
                    required=True,
                    description="Name of a declared uniform_vector command in task.commands",
                ),
                "scale": _p("float", default=1.0),
            },
            dim_mode="none",
            output_unit="1",
        ),
        BuiltinComponent(
            component_type="contact",
            section="observations",
            description="Binary or force contact signals for named bodies/geoms.",
            params_schema={
                "body_names": _p("string_list", required=True, allow_star=True),
            },
            ref_params={"body_names": "body"},
            dim_mode="refs",
            dim_refs_param="body_names",
            dim_per_ref=1,
            output_unit="1",
        ),
        BuiltinComponent(
            component_type="sensor_reading",
            section="observations",
            description="Raw named sensor readings.",
            params_schema={
                "sensor_names": _p("string_list", required=True, allow_star=True),
            },
            ref_params={"sensor_names": "sensor"},
            dim_mode="refs",
            dim_refs_param="sensor_names",
            dim_per_ref=1,
            output_unit="sensor",
        ),
        BuiltinComponent(
            component_type="joint_position",
            section="actions",
            description="Joint-position targets mapped through actuators.",
            params_schema={
                "actuator_names": _p(
                    "string_list",
                    required=True,
                    allow_star=True,
                    description="Actuator names, or ['*'] for all actuators",
                ),
                "scale": _p("float", default=0.5, unit="rad"),
                "use_default_offset": _p("bool", default=True),
                "clip": _p(
                    "json",
                    unit="rad",
                    description=(
                        "Optional per-joint clamp on the final position target: scalar symmetric limit, "
                        "[low, high] pair, or {joint_name_or_regex: [low, high]}"
                    ),
                ),
            },
            ref_params={"actuator_names": "actuator"},
            dim_mode="refs",
            dim_refs_param="actuator_names",
            dim_per_ref=1,
            output_unit="rad",
        ),
        BuiltinComponent(
            component_type="joint_effort",
            section="actions",
            description="Direct effort/torque actions on actuators.",
            params_schema={
                "actuator_names": _p("string_list", required=True, allow_star=True),
                "scale": _p("float", default=1.0, unit="N·m"),
                "clip": _p(
                    "json",
                    unit="N·m",
                    description=(
                        "Optional per-joint clamp on the final effort target: scalar symmetric limit, "
                        "[low, high] pair, or {joint_name_or_regex: [low, high]}"
                    ),
                ),
            },
            ref_params={"actuator_names": "actuator"},
            dim_mode="refs",
            dim_refs_param="actuator_names",
            dim_per_ref=1,
            output_unit="N·m",
        ),
        BuiltinComponent(
            component_type="track_lin_vel_xy",
            section="rewards",
            description="Track commanded planar linear velocity.",
            params_schema={
                "std": _p("float", default=0.5, unit="m/s"),
                "body_name": _p("string", required=True),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="track_ang_vel_z",
            section="rewards",
            description="Track commanded yaw rate.",
            params_schema={
                "std": _p("float", default=0.5, unit="rad/s"),
                "body_name": _p("string", required=True),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="flat_orientation_l2",
            section="rewards",
            description="Penalize non-flat base orientation.",
            params_schema={"body_name": _p("string", required=True)},
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="action_rate_l2",
            section="rewards",
            description="Penalize action rate (smoothing).",
            params_schema={},
        ),
        BuiltinComponent(
            component_type="joint_torques_l2",
            section="rewards",
            description="Penalize joint torques.",
            params_schema={
                "actuator_names": _p("string_list", required=True, allow_star=True),
            },
            ref_params={"actuator_names": "actuator"},
        ),
        BuiltinComponent(
            component_type="undesired_contacts",
            section="rewards",
            description="Penalize contacts on non-foot bodies.",
            params_schema={
                "body_names": _p("string_list", required=True),
                "force_threshold": _p(
                    "float",
                    default=1.0,
                    unit="N",
                    description="Positive contact force magnitude threshold",
                ),
            },
            ref_params={"body_names": "body"},
        ),
        BuiltinComponent(
            component_type="termination_penalty",
            section="rewards",
            description="Constant penalty when an episode terminates early.",
            params_schema={},
        ),
        BuiltinComponent(
            component_type="constant_reward",
            section="rewards",
            description="Constant scalar reward (useful for debugger probes).",
            params_schema={
                "value": _p("float", default=0.0, description="Scalar reward value"),
                "inject_non_finite": _p(
                    "bool",
                    default=False,
                    description="When true, emit NaN so the debugger can prove non-finite stop handling",
                ),
            },
        ),
        BuiltinComponent(
            component_type="bad_orientation",
            section="terminations",
            description="Terminate when base tilt exceeds a limit.",
            params_schema={
                "body_name": _p("string", required=True),
                "limit_angle": _p("float", default=1.0, unit="rad"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="illegal_contact",
            section="terminations",
            description="Terminate on contact with forbidden bodies.",
            params_schema={
                "body_names": _p("string_list", required=True),
            },
            ref_params={"body_names": "body"},
        ),
        BuiltinComponent(
            component_type="time_out",
            section="terminations",
            description="Terminate when episode length is reached.",
            params_schema={
                "max_episode_steps": _p("int", default=1000),
            },
        ),
        BuiltinComponent(
            component_type="reset_joints",
            section="events",
            description="Reset selected joints to a pose range on episode start.",
            params_schema={
                "joint_names": _p("string_list", required=True, allow_star=True),
                "position_range": _p("float_list", default=[-0.1, 0.1], unit="rad"),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="reset_root_state",
            section="events",
            description="Reset root body pose/velocity (coarse; detailed scene pose lives on TaskRevision.scene).",
            params_schema={
                "body_name": _p("string", required=True),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="action_scale_randomize",
            section="events",
            description="Resample the action scale multiplier per environment on every episode reset.",
            params_schema={
                "action_name": _p(
                    "string",
                    description="Target action term name (defaults to the first action item)",
                ),
                "scale_range": _p(
                    "float_list",
                    required=True,
                    description="[low, high] multiplier range with 0 < low <= high",
                ),
                "per_joint": _p("bool", default=False),
            },
        ),
        BuiltinComponent(
            component_type="joint_friction_randomize",
            section="randomization",
            description="Randomize joint friction loss within a scale range.",
            params_schema={
                "joint_names": _p("string_list", required=True, allow_star=True),
                "friction_scale": _p("float_list", default=[0.5, 1.5]),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="actuator_gain_randomize",
            section="randomization",
            description="Randomize actuator gear/gain scale.",
            params_schema={
                "actuator_names": _p("string_list", required=True, allow_star=True),
                "gain_scale": _p("float_list", default=[0.8, 1.2]),
            },
            ref_params={"actuator_names": "actuator"},
        ),
        BuiltinComponent(
            component_type="actuator_dynamics_randomize",
            section="randomization",
            description=(
                "Randomize physical actuator dynamics parameters (kp/kd scales, supply voltage, "
                "friction scale, command delay steps, and gear backlash half-gap) per environment "
                "on episode reset."
            ),
            params_schema={
                "actuator_model_name": _p(
                    "string",
                    description="Optional SceneActuatorModel.name to target (defaults to all configured models)",
                ),
                "kp_scale_range": _p(
                    "float_list",
                    description="[low, high] stiffness scale multiplier with 0 < low <= high",
                ),
                "kd_scale_range": _p(
                    "float_list",
                    description="[low, high] damping scale multiplier with 0 <= low <= high",
                ),
                "voltage_range": _p(
                    "float_list",
                    unit="V",
                    description="[low, high] supply voltage range with 0 < low <= high",
                ),
                "friction_scale_range": _p(
                    "float_list",
                    description="[low, high] friction scale multiplier with 0 <= low <= high",
                ),
                "delay_steps_range": _p(
                    "json",
                    unit="steps",
                    description="[min_lag, max_lag] integer control-step delay range within [0, 16]",
                ),
                "half_gap_range": _p(
                    "float_list",
                    unit="rad",
                    description="[low, high] backlash half-gap range with 0 <= low <= high <= 0.5",
                ),
            },
        ),
        BuiltinComponent(
            component_type="reward_weight_curriculum",
            section="curriculum",
            description="Schedule reward weights over training iterations.",
            params_schema={
                "target_name": _p("string", required=True),
                "start_weight": _p("float", required=True),
                "end_weight": _p("float", required=True),
                "start_iteration": _p("int", default=0),
                "end_iteration": _p("int", required=True),
            },
        ),
    ]
    registry = {item.component_type: item for item in items}
    if len(registry) != len(items):
        raise RuntimeError("duplicate builtin component_type in registry")
    return registry


BUILTIN_COMPONENTS: dict[str, BuiltinComponent] = _build_registry()

TASK_SECTIONS: tuple[TaskSection, ...] = (
    "commands",
    "observations",
    "actions",
    "rewards",
    "terminations",
    "events",
    "randomization",
    "curriculum",
)


def get_component(component_type: str) -> BuiltinComponent | None:
    return BUILTIN_COMPONENTS.get(component_type)


def list_components(*, section: TaskSection | None = None) -> list[BuiltinComponent]:
    items = list(BUILTIN_COMPONENTS.values())
    if section is not None:
        items = [item for item in items if item.section == section]
    return sorted(items, key=lambda item: (item.section, item.component_type))
