"""Builtin MDP component registry for declarative TaskRevision configuration.

Component IDs are stable registry keys used in ``TaskComponentRef.component_type``.
Scene/ground/obstacle/initial-pose domain randomization fields belong to PET-54 and
must not be modeled as ``ParameterOverride`` entries here.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.tasks.gait_params import GAIT_DEFAULTS
from orbit_backend.tasks.observation_params import IMU_DEFAULT_MAX_MISALIGNMENT_DEG
from orbit_backend.tasks.pose_params import POSE_DEFAULTS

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
DimMode = Literal["none", "fixed", "refs", "sensor"]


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
                "resampling_time_range": _p("float_list", default=None, unit="s", description="[low, high]; default 10 s"),
                "rel_standing_envs": _p("float", description="Fraction of envs commanded to stand"),
                "rel_forward_envs": _p("float", description="Fraction driving straight: vx = max(|vx|, 0.3), vy = wz = 0"),
                "rel_heading_envs": _p("float", description="Fraction under heading control (heading_command)"),
                "heading_control_stiffness": _p("float"),
                "rel_turn_in_place_envs": _p("float", description="Fraction turning on the spot"),
                "turn_in_place_min_fraction": _p("float", description="Lower |wz| as a fraction of max (0.4)"),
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
                "zero_command_prob": _p("float", description="Probability that a resample is all zeros"),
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
            component_type="imu_ang_vel",
            section="observations",
            description=(
                "Base angular velocity (body state, not the gyro) rotated by a per-env IMU mounting "
                "error that imu_projected_gravity shares."
            ),
            params_schema={
                "body_name": _p("string", required=True),
                "scale": _p("float", default=1.0),
                "max_misalignment_deg": _p("float", default=IMU_DEFAULT_MAX_MISALIGNMENT_DEG, unit="deg"),
            },
            ref_params={"body_name": "body"},
            dim_mode="fixed",
            dim_fixed=3,
            output_unit="rad/s",
        ),
        BuiltinComponent(
            component_type="imu_projected_gravity",
            section="observations",
            description="Projected gravity rotated by the same per-env IMU mounting error as imu_ang_vel.",
            params_schema={
                "body_name": _p("string", required=True),
                "max_misalignment_deg": _p("float", default=IMU_DEFAULT_MAX_MISALIGNMENT_DEG, unit="deg"),
            },
            ref_params={"body_name": "body"},
            dim_mode="fixed",
            dim_fixed=3,
            output_unit="1",
        ),
        BuiltinComponent(
            component_type="foot_height",
            section="observations",
            description="Height of each scene.sensors.foot_height site above terrain (non-finite as 0).",
            params_schema={},
            dim_mode="sensor",
            output_unit="m",
        ),
        BuiltinComponent(
            component_type="foot_air_time",
            section="observations",
            description="Current air time of each scene.sensors.feet_contact geom (non-finite as 0).",
            params_schema={},
            dim_mode="sensor",
            output_unit="s",
        ),
        BuiltinComponent(
            component_type="foot_contact",
            section="observations",
            description="Contact flag of each scene.sensors.feet_contact geom.",
            params_schema={},
            dim_mode="sensor",
            output_unit="1",
        ),
        BuiltinComponent(
            component_type="foot_contact_forces",
            section="observations",
            description="sign(F) * log1p(abs(F)) of each feet_contact net force, 3 per geom (non-finite as 0).",
            params_schema={},
            dim_mode="sensor",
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
                "relative_to": _p(
                    "string",
                    default=None,
                    description=(
                        "Optional observation semantics: 'default' returns q - HOME "
                        "(scene.robot_init.joint_positions) and requires explicit joint_names; "
                        "unset returns absolute q"
                    ),
                ),
                "biased": _p(
                    "bool",
                    default=False,
                    description="Add the per-joint encoder bias set by encoder_bias_randomize",
                ),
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
                "runtime_scale_range": _p(
                    "float_list",
                    unit="1",
                    description=(
                        "Optional [low, high] per-episode action scale multiplier with 0 < low <= high; "
                        "sampled per environment on reset and applied on top of scale"
                    ),
                ),
                "joint_target_limits": _p(
                    "json",
                    unit="rad",
                    description=(
                        "Optional per-joint hardware hard clamp on the absolute position target: "
                        "[low, high] pair or {joint_name_or_regex: [low, high]}; applied after clip"
                    ),
                ),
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
            component_type="action_over_limit",
            section="rewards",
            description=(
                "Penalize commanding a joint position target beyond its hard limit plus an overshoot "
                "margin; uses MJCF joint limits, optionally intersected with the action's "
                "joint_target_limits. Returns a non-negative cost (use a negative weight)."
            ),
            params_schema={
                "action_name": _p(
                    "string",
                    description="Target action term name (defaults to the first action item)",
                ),
                "overshoot": _p(
                    "float",
                    default=0.3,
                    unit="rad",
                    description="Margin beyond the hard limit before penalising (>= 0)",
                ),
                "use_hardware_limits": _p(
                    "bool",
                    default=False,
                    description="Intersect MJCF limits with the action's hardware joint_target_limits",
                ),
            },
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
            component_type="orientation_progress",
            section="rewards",
            description=(
                "Potential-difference uprightness progress: cos(theta) of the target body now minus previous "
                "step, optionally gated and clipped. Zero on the first step after any reset."
            ),
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "active_below_upright": _p(
                    "float",
                    description="Reward only while the previous cos(theta) is below this value, in [-1, 1]",
                ),
                "max_delta": _p("float", description="Positive per-step clip on |progress|"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="height_progress",
            section="rewards",
            description=(
                "Potential-difference height progress of the target body above the env origin, capped at "
                "target_height. Zero on the first step after any reset."
            ),
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "target_height": _p("float", required=True, unit="m", description="Upper cap of the height potential"),
                "min_height": _p("float", unit="m", description="Optional lower clamp (< target_height)"),
                "max_delta": _p("float", unit="m", description="Positive per-step clip on |progress|"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="upward_velocity",
            section="rewards",
            description=(
                "Gated upward world-z velocity of the target body (positive part only): active when the height is "
                "below max_height or the tilt exceeds min_tilt_rad."
            ),
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "max_height": _p("float", unit="m", description="Gate: height above the env origin below this value"),
                "min_tilt_rad": _p("float", unit="rad", description="Gate: tilt angle above this value, in [0, pi]"),
                "max_velocity": _p("float", unit="m/s", description="Positive upper clip on the rewarded velocity"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="state_condition_penalty",
            section="rewards",
            description=(
                "Indicator (1.0) while all configured state conditions have held for hold_steps consecutive "
                "steps; use a negative weight for a persistent fallen-state penalty. The first evaluation "
                "after a reset returns 0 and counting starts at the next one."
            ),
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "upright_below": _p("float", description="Condition: gravity alignment cos(theta) below this value, in [-1, 1]"),
                "upright_above": _p("float", description="Condition: gravity alignment cos(theta) above this value, in [-1, 1]"),
                "height_below": _p("float", unit="m", description="Condition: body height above the env origin below this value"),
                "height_above": _p("float", unit="m", description="Condition: body height above the env origin above this value"),
                "hold_steps": _p("int", default=1, description="Consecutive control steps the condition must hold (1..100000)"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="recovery_success_bonus",
            section="rewards",
            description=(
                "Indicator (1.0) for a recovery: once (default) or every step (continuous) after all "
                "configured state conditions have held for hold_steps consecutive steps. The first "
                "evaluation after a reset returns 0, and mode=once only pays after the condition was "
                "observed false since the reset (a spawn that already satisfies it earns nothing)."
            ),
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "upright_below": _p("float", description="Condition: gravity alignment cos(theta) below this value, in [-1, 1]"),
                "upright_above": _p("float", description="Condition: gravity alignment cos(theta) above this value, in [-1, 1]"),
                "height_below": _p("float", unit="m", description="Condition: body height above the env origin below this value"),
                "height_above": _p("float", unit="m", description="Condition: body height above the env origin above this value"),
                "hold_steps": _p("int", default=1, description="Consecutive control steps the condition must hold (1..100000)"),
                "mode": _p("string", default="once", description="'once' per episode or 'continuous'"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="upright_gaussian",
            section="rewards",
            description="exp(-sin^2(tilt) / std^2) of a body.",
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "std": _p("float", required=True),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="posture_by_speed",
            section="rewards",
            description="exp(-mean((q - q_default)^2 / std^2)) with the std table picked by commanded speed.",
            params_schema={
                "joint_names": _p("string_list", required=True),
                "command_name": _p("string", description="Velocity command (default: the first uniform_velocity command)"),
                "std_standing": _p("json", required=True, description="Object of joint name regex to std (rad); each joint matches exactly one"),
                "std_walking": _p("json", required=True, description="Object of joint name regex to std (rad); each joint matches exactly one"),
                "std_running": _p("json", required=True, description="Object of joint name regex to std (rad); each joint matches exactly one"),
                "walking_threshold": _p("float", default=GAIT_DEFAULTS["posture_by_speed"]["walking_threshold"]),
                "running_threshold": _p("float", default=GAIT_DEFAULTS["posture_by_speed"]["running_threshold"]),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="body_ang_vel_xy_l2",
            section="rewards",
            description="Squared world-frame roll and pitch rate of a body. Penalty: use a negative weight.",
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "gate_height_low": _p("float", unit="m", description="Setting it gates the term on root height and tilt"),
                "gate_height_high": _p("float", default=GAIT_DEFAULTS["body_ang_vel_xy_l2"]["gate_height_high"], unit="m"),
                "gate_tilt_full_deg": _p("float", default=GAIT_DEFAULTS["body_ang_vel_xy_l2"]["gate_tilt_full_deg"], unit="deg"),
                "gate_tilt_zero_deg": _p("float", default=GAIT_DEFAULTS["body_ang_vel_xy_l2"]["gate_tilt_zero_deg"], unit="deg"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="angular_momentum_l2",
            section="rewards",
            description="Squared subtree angular momentum from scene.sensors.angular_momentum. Penalty: use a negative weight.",
            params_schema={},
        ),
        BuiltinComponent(
            component_type="joint_pos_limits",
            section="rewards",
            description="Sum of joint position excess over the soft limits (scene.soft_joint_pos_limit_factor). Penalty: use a negative weight.",
            params_schema={
                "joint_names": _p("string_list", allow_star=True, description="Unset or ['*'] means every joint"),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="feet_air_time",
            section="rewards",
            description="Number of feet whose air time is inside (threshold_min, threshold_max). Needs scene.sensors.feet_contact.",
            params_schema={
                "threshold_min": _p("float", default=GAIT_DEFAULTS["feet_air_time"]["threshold_min"], unit="s"),
                "threshold_max": _p("float", default=GAIT_DEFAULTS["feet_air_time"]["threshold_max"], unit="s"),
                "command_name": _p("string", description="Velocity command (default: the first uniform_velocity command)"),
                "command_threshold": _p("float", default=GAIT_DEFAULTS["feet_air_time"]["command_threshold"], description="Active when |lin_xy| + |yaw rate| of the command exceeds this"),
            },
        ),
        BuiltinComponent(
            component_type="feet_clearance",
            section="rewards",
            description="Sum of |foot height - target| times foot xy speed. Needs scene.sensors.foot_height. Penalty: use a negative weight.",
            params_schema={
                "target_height": _p("float", required=True, unit="m"),
                "command_name": _p("string", description="Velocity command (default: the first uniform_velocity command)"),
                "command_threshold": _p("float", default=GAIT_DEFAULTS["feet_clearance"]["command_threshold"], description="Active when |lin_xy| + |yaw rate| of the command exceeds this"),
            },
        ),
        BuiltinComponent(
            component_type="feet_swing_height",
            section="rewards",
            description="At touchdown, (swing peak height / target - 1)^2. Needs scene.sensors.feet_contact and foot_height. Penalty: use a negative weight.",
            params_schema={
                "target_height": _p("float", required=True, unit="m"),
                "command_name": _p("string", description="Velocity command (default: the first uniform_velocity command)"),
                "command_threshold": _p("float", default=GAIT_DEFAULTS["feet_swing_height"]["command_threshold"], description="Active when |lin_xy| + |yaw rate| of the command exceeds this"),
            },
        ),
        BuiltinComponent(
            component_type="feet_slip",
            section="rewards",
            description="Squared xy speed of feet in contact. Needs scene.sensors.feet_contact. Penalty: use a negative weight.",
            params_schema={
                "foot_site_names": _p("string_list", required=True, description="One site per feet_contact geom, same order"),
                "command_name": _p("string", description="Velocity command (default: the first uniform_velocity command)"),
                "command_threshold": _p("float", default=GAIT_DEFAULTS["feet_slip"]["command_threshold"], description="Active when |lin_xy| + |yaw rate| of the command exceeds this"),
            },
            ref_params={"foot_site_names": "site"},
        ),
        BuiltinComponent(
            component_type="self_collision",
            section="rewards",
            description="Contact match count of scene.sensors.self_collision. Penalty: use a negative weight.",
            params_schema={},
        ),
        BuiltinComponent(
            component_type="command_joint_pos_tracking",
            section="rewards",
            description="Mean over joints of exp(-((q - q_default - command) / std)^2).",
            params_schema={
                "joint_names": _p("string_list", required=True, description="Joints in command element order"),
                "command_name": _p("string", required=True, description="uniform_vector command of joint offsets from the default pose"),
                "std": _p("float", required=True, unit="rad"),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="command_joint_bias",
            section="rewards",
            description="Mean |exponential average of (q - q_default - command)|. Setting gate_height_low gates it to upright states. Penalty: use a negative weight.",
            params_schema={
                "joint_names": _p("string_list", required=True, description="Joints in command element order"),
                "command_name": _p("string", required=True, description="uniform_vector command of joint offsets from the default pose"),
                "tau_s": _p("float", default=GAIT_DEFAULTS["command_joint_bias"]["tau_s"], unit="s"),
                "gate_height_low": _p("float", unit="m"),
                "gate_height_high": _p("float", default=GAIT_DEFAULTS["command_joint_bias"]["gate_height_high"], unit="m"),
                "gate_tilt_full_deg": _p("float", default=GAIT_DEFAULTS["command_joint_bias"]["gate_tilt_full_deg"], unit="deg"),
                "gate_tilt_zero_deg": _p("float", default=GAIT_DEFAULTS["command_joint_bias"]["gate_tilt_zero_deg"], unit="deg"),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="joint_target_gaussian",
            section="rewards",
            description="Mean over joints of exp(-((q - target) / std)^2).",
            params_schema={
                "joint_names": _p("string_list", required=True),
                "std": _p("float", default=POSE_DEFAULTS["joint_target_gaussian"]["std"], unit="rad"),
                "target_overrides": _p("json", description="Object of joint name to target angle (rad); other joints target the default pose"),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="joint_target_l1",
            section="rewards",
            description="Mean over joints of |q - target|. Penalty: use a negative weight.",
            params_schema={
                "joint_names": _p("string_list", required=True),
                "target_overrides": _p("json", description="Object of joint name to target angle (rad); other joints target the default pose"),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="base_height_gaussian",
            section="rewards",
            description="exp(-((height - target_height) / std)^2) of a body above the env origin.",
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "target_height": _p("float", required=True, unit="m"),
                "std": _p("float", required=True, unit="m"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="base_height_l1",
            section="rewards",
            description="|height - target_height| of a body above the env origin. Penalty: use a negative weight.",
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "target_height": _p("float", required=True, unit="m"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="base_vertical_accel_l1",
            section="rewards",
            description="|change of body world-z velocity / control dt|. Penalty: use a negative weight.",
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="upright_cos",
            section="rewards",
            description="cos(tilt) of a body.",
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="upright_cos_gaussian",
            section="rewards",
            description="exp(-(1 - cos(tilt)) / std^2) of a body, optionally faded in between two heights.",
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "std": _p("float", default=POSE_DEFAULTS["upright_cos_gaussian"]["std"]),
                "gate_height_low": _p("float", unit="m"),
                "gate_height_high": _p("float", unit="m"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="standing_composite",
            section="rewards",
            description="Product of height, upright and joint pose Gaussians.",
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "target_height": _p("float", required=True, unit="m"),
                "height_std": _p("float", required=True, unit="m"),
                "upright_std": _p("float", default=POSE_DEFAULTS["standing_composite"]["upright_std"]),
                "pose_std": _p("float", default=POSE_DEFAULTS["standing_composite"]["pose_std"], unit="rad"),
                "joint_names": _p("string_list", required=True),
                "target_overrides": _p("json", description="Object of joint name to target angle (rad); other joints target the default pose"),
            },
            ref_params={"body_name": "body", "joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="body_pose_command_tracking",
            section="rewards",
            description="Weighted mean of height, roll and pitch Gaussians against a (dx, dy, dz, roll, pitch, yaw) command.",
            params_schema={
                "body_name": _p("string", description="Target body (defaults to role_binding.base_body)"),
                "command_name": _p("string", required=True, description="uniform_vector command of dimension 6"),
                "nominal_height": _p("float", required=True, unit="m"),
                "z_std": _p("float", required=True, unit="m"),
                "angle_std": _p("float", default=POSE_DEFAULTS["body_pose_command_tracking"]["angle_std"], unit="rad"),
                "axis_weights": _p("float_list", default=POSE_DEFAULTS["body_pose_command_tracking"]["axis_weights"], description="z, roll, pitch"),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="joint_torque_rate_l2",
            section="rewards",
            description="Sum over actuators of the squared actuator force change per control step. Penalty: use a negative weight.",
            params_schema={},
        ),
        BuiltinComponent(
            component_type="nan_state",
            section="terminations",
            description="Terminate on non-finite joint state, root state or feet_contact force.",
            params_schema={},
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
                "pose_range": _p(
                    "json",
                    description=(
                        "{x,y,z,roll,pitch,yaw: [low, high]} uniform offsets added to the default "
                        "root pose; x/y cannot be combined with scene.randomization.robot_xy_range"
                    ),
                ),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="reset_pose_mixture",
            section="events",
            description=(
                "Reset the root pose, root velocity (|v| <= 10 per axis) and joint positions from a probabilistic mixture of "
                "declared pose modes, sampled independently per environment. Replaces reset_root_state / "
                "reset_joints (combining them is rejected)."
            ),
            params_schema={
                "body_name": _p("string", description="Root body (defaults to role_binding.base_body)"),
                "modes": _p(
                    "json",
                    required=True,
                    description=(
                        "List of 1..16 modes {name, weight, root_position{x,y,z}, root_orientation_rpy"
                        "{roll,pitch,yaw} | root_orientation_quat{w,x,y,z}, root_position_noise, "
                        "root_orientation_noise, root_lin_vel_range, root_ang_vel_range, "
                        "joint_position_offset{joint: rad}, joint_position_noise, "
                        "joint_position_noise_std (Gaussian)}"
                    ),
                ),
                "clamp_joint_positions": _p(
                    "bool", default=True, description="Clamp reset joint positions to the soft limits"
                ),
            },
            ref_params={"body_name": "body"},
        ),
        BuiltinComponent(
            component_type="geom_friction_randomize",
            section="events",
            description=(
                "Randomize the sliding friction of selected geoms, per env."
            ),
            params_schema={
                "geom_names": _p("string_list", required=True),
                "range": _p("float_list", default=[0.7, 1.3]),
                "operation": _p("string", default="abs", description="'abs', 'scale' or 'add'"),
                "shared": _p("bool", default=True, description="One sample for all selected geoms"),
                "mode": _p("string", default="startup", description="'startup' or 'reset'"),
            },
            ref_params={"geom_names": "geom"},
        ),
        BuiltinComponent(
            component_type="encoder_bias_randomize",
            section="events",
            description=(
                "Per-joint encoder offset; shifts position targets and biased joint_pos observations."
            ),
            params_schema={
                "joint_names": _p("string_list", description="Defaults to all joints"),
                "range": _p("float_list", default=[-0.015, 0.015], unit="rad"),
                "mode": _p("string", default="startup", description="'startup' or 'reset'"),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="body_com_randomize",
            section="events",
            description=(
                "Offset each selected body CoM, independently per body and axis, from the model value."
            ),
            params_schema={
                "body_names": _p("string_list", required=True),
                "range": _p("float_list", default=[-0.003, 0.003], unit="m"),
                "mode": _p("string", default="reset", description="'startup' or 'reset'"),
            },
            ref_params={"body_names": "body"},
        ),
        BuiltinComponent(
            component_type="joint_armature_randomize",
            section="events",
            description=(
                "Scale the model armature of each selected joint."
            ),
            params_schema={
                "joint_names": _p("string_list", description="Defaults to all joints"),
                "scale_range": _p("float_list", default=[0.9, 1.1]),
                "mode": _p("string", default="reset", description="'startup' or 'reset'"),
            },
            ref_params={"joint_names": "joint"},
        ),
        BuiltinComponent(
            component_type="body_mass_inertia_randomize",
            section="events",
            description=(
                "Scale mass and inertia of selected bodies together (physically consistent)."
            ),
            params_schema={
                "body_names": _p("string_list", required=True),
                "scale_range": _p("float_list", default=[0.95, 1.05]),
                "mode": _p("string", default="startup", description="'startup' or 'reset'"),
            },
            ref_params={"body_names": "body"},
        ),
        BuiltinComponent(
            component_type="push_root_velocity",
            section="events",
            description=(
                "Periodically add a random velocity pulse to the root body (interval event). Per-axis "
                "|velocity| <= 3, and max |velocity| / min interval <= 20 per second (larger or faster "
                "pulses make the simulation diverge)."
            ),
            params_schema={
                "body_name": _p("string", description="Root body (defaults to role_binding.base_body)"),
                "interval_range_s": _p(
                    "float_list", required=True, unit="s", description="[min_s, max_s] with 0 < min_s <= max_s"
                ),
                "velocity_range": _p(
                    "json",
                    required=True,
                    description="{x,y,z,roll,pitch,yaw: [low, high]} velocity added in the world frame",
                ),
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
                "friction_shared": _p(
                    "bool", default=False, description="One friction factor per env, not one per joint"
                ),
                "scale_viscous": _p(
                    "bool", default=True, description="Also scale the viscous friction term"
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
        BuiltinComponent(
            component_type="event_param_curriculum",
            section="curriculum",
            description=(
                "Schedule a numeric parameter of an event over training iterations: mode_weights of a "
                "reset_pose_mixture, velocity_scale of a push_root_velocity, range of a "
                "body_com_randomize, or kp_scale_range / friction_scale_range of an "
                "actuator_dynamics_randomize."
            ),
            params_schema={
                "target_event": _p(
                    "string",
                    required=True,
                    description="Name of the target task event (events or randomization item)",
                ),
                "parameter": _p(
                    "string",
                    required=True,
                    description=(
                        "'mode_weights', 'velocity_scale', 'range' (body_com_randomize), "
                        "'kp_scale_range' or 'friction_scale_range' (actuator_dynamics_randomize)"
                    ),
                ),
                "stages": _p(
                    "json",
                    required=True,
                    description=(
                        "Increasing list of {iteration (0..1e9), value}; value is {mode: weight}, a "
                        "velocity scale in [0, 1] (the declared push range is the 1x maximum), or a "
                        "[low, high] range pair"
                    ),
                ),
                "interpolation": _p("string", default="linear", description="'linear' or 'step'"),
                "boundary": _p("string", description="With 'step': 'at' (>=, default) or 'after' (>) the stage step"),
            },
        ),
        BuiltinComponent(
            component_type="reward_weight_stage_curriculum",
            section="curriculum",
            description="Set a reward weight in steps over training iterations.",
            params_schema={
                "target_name": _p("string", required=True),
                "stages": _p("json", required=True, description="[{iteration, value}] starting at iteration 0"),
                "boundary": _p("string", description="'at' (>=, default) or 'after' (>) the stage step"),
            },
        ),
        BuiltinComponent(
            component_type="command_param_curriculum",
            section="curriculum",
            description="Set rel_standing_envs or vector command ranges in steps over training iterations.",
            params_schema={
                "command_name": _p("string", required=True),
                "parameter": _p("string", required=True, description="'rel_standing_envs' or 'ranges'"),
                "stages": _p(
                    "json",
                    required=True,
                    description="[{iteration, value}]; value is a fraction or {low: [...], high: [...]}",
                ),
                "boundary": _p("string", description="'at' (>=, default) or 'after' (>) the stage step"),
            },
        ),
    ]
    # ORW-80: every observation field accepts training-only corruption params.
    for item in items:
        if item.section == "observations":
            item.params_schema["noise"] = _p(
                "float_list", description="Additive uniform noise [low, high]; student/teacher contracts only"
            )
            item.params_schema["delay"] = _p(
                "json", description="{min_lag, max_lag, update_period, per_env, hold_prob} in control steps"
            )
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
