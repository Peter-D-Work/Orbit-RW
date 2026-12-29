"""Structured task-environment scene for TaskRevision (PET-54).

Scene is immutable task content (hashed with MDP sections). Robot mass/damping
remain ModelRevision ParameterOverrides — never scene fields.
"""

from __future__ import annotations

import math
import re
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from orbit_backend.domain import DomainModel
from orbit_backend.tasks.dr_params import SUPPLY_FIELDS, check_supply_fields

MAX_BOX_OBSTACLES = 8
MAX_ACTUATOR_DELAY_STEPS = 16
MAX_ACTUATOR_BACKLASH_RAD = 0.5
# Sub-control-step delay is expressed in physics steps (decimation substeps). The cap matches
# MAX_ACTUATOR_DELAY_STEPS control steps x decimation 4 so total latency stays bounded.
MAX_ACTUATOR_DELAY_PHYSICS_STEPS = 64
# Upper bounds for the optional actuator friction / joint-override parameters. They sit far
# below float32 limits even after squaring torques or multiplying by velocities, so accepted
# configs cannot overflow GPU float32 math.
MAX_ACTUATOR_JOINT_DAMPING = 1000.0  # N*m*s/rad
MAX_ACTUATOR_JOINT_FRICTIONLOSS = 1000.0  # N*m
MAX_ACTUATOR_FRICTION_NM = 1000.0  # N*m
# Lower bound keeps the divisor safely normal in float32 (1e-50 underflows to 0 -> 0/0 NaN).
MIN_ACTUATOR_STRIBECK_VELOCITY = 1e-3  # rad/s
MAX_ACTUATOR_STRIBECK_VELOCITY = 1000.0  # rad/s
MAX_ACTUATOR_STRIBECK_ALPHA = 16.0
MAX_ACTUATOR_LOAD_FRICTION_GAIN = 1000.0
MAX_ACTUATOR_LOAD_FRICTION_QUAD = 1000.0  # 1/N*m
ACTUATOR_MODEL_KINDS = ("xml", "ideal_pd", "dc_motor", "parametric_servo")
ActuatorModelKind = Literal["xml", "ideal_pd", "dc_motor", "parametric_servo"]

TERRAIN_KINDS = (
    "plane",
    "hf_random_uniform",
    "hf_pyramid_sloped",
    "hf_perlin_noise",
    "hf_wave",
    "box_random_grid",
)
TerrainKind = Literal[
    "plane",
    "hf_random_uniform",
    "hf_pyramid_sloped",
    "hf_perlin_noise",
    "hf_wave",
    "box_random_grid",
]
# Safe upper bounds so a procedural terrain cannot exhaust an 8 GB consumer GPU.
TERRAIN_MIN_PATCH_SIZE_M = 1.0
TERRAIN_MAX_PATCH_SIZE_M = 20.0
TERRAIN_MAX_ROWS = 16
TERRAIN_MAX_COLS = 16
TERRAIN_MAX_PATCHES = 64
TERRAIN_MIN_HORIZONTAL_SCALE = 0.02
TERRAIN_MAX_HORIZONTAL_SCALE = 1.0
TERRAIN_MIN_VERTICAL_SCALE = 1e-4
TERRAIN_MAX_VERTICAL_SCALE = 0.1
TERRAIN_MAX_TOTAL_HFIELD_CELLS = 2_000_000
TERRAIN_MAX_TOTAL_BOX_GEOMS = 4096
TERRAIN_MAX_ABS_AMPLITUDE_M = 2.0
TERRAIN_MAX_SLOPE = 1.5
TERRAIN_MAX_WAVES = 16
TERRAIN_MIN_GRID_WIDTH = 0.05
TERRAIN_MAX_GRID_WIDTH = 2.0
TERRAIN_MAX_SEED = 2**31 - 1
# mjlab stores heightfield samples as int16 and computes (max - min) in int16, so the
# height span in vertical_scale units must stay below 32767. Per-kind bounds on
# (peak height / vertical_scale), verified against mjlab 1.3.0:
# - hf_pyramid_sloped: span <= slope_high * size_x / 2 / vs, bounded by 30000.
# - hf_wave: span = 4 * int(amp / 2 / vs) <= 2 * amp / vs, so amp / vs <= 16000 (<32000 units).
# - hf_random_uniform: cubic-spline overshoot of the coarse random grid is up to ~2.9x the
#   sample span (checkerboard worst case), so amplitude_high / vs <= 9000 (3.6x margin).
# - hf_perlin_noise does not use int16 samples (normalized floats), so it has no such bound.
TERRAIN_MAX_HEIGHT_UNITS = 30000
TERRAIN_MAX_WAVE_AMPLITUDE_UNITS = 16000
TERRAIN_MAX_RANDOM_UNIFORM_AMPLITUDE_UNITS = 9000
# mjlab builds box_random_grid boxes with height 1.0 + noise, noise uniform in
# [-grid_height, +grid_height], grid_height = low + difficulty * (high - low) <= high.
# high must stay < 1.0 so a box can never reach non-positive height; keep a 1 cm margin.
TERRAIN_MAX_BOX_GRID_HEIGHT_M = 0.99
TERRAIN_DEFAULT_BOX_BORDER_WIDTH_M = 0.25
# Minimum heightfield samples per axis inside the border (generator stability).
TERRAIN_MIN_HFIELD_SAMPLES_PER_AXIS = 8
# hf_random_uniform interpolates a coarse grid with a cubic spline (needs > 3 points per axis).
TERRAIN_MIN_RANDOM_UNIFORM_COARSE_SAMPLES = 4
TERRAIN_RANDOM_UNIFORM_MAX_COARSE_SCALE_M = 0.25
TERRAIN_RANDOM_UNIFORM_COARSE_DIVISOR = 8.0


def terrain_hfield_inner_pixels(size: float, border_width: float, horizontal_scale: float) -> int:
    """Heightfield samples along one axis inside the border, mirroring mjlab 1.3.0."""
    return int(size / horizontal_scale) - 2 * int(border_width / horizontal_scale)


def terrain_random_uniform_coarse_scale(
    size_x: float, size_y: float, border_width: float, horizontal_scale: float
) -> float:
    """Downsampled spacing the engine passes to mjlab for ``hf_random_uniform``."""
    inner = min(size_x, size_y) - 2 * border_width
    return max(
        horizontal_scale,
        min(TERRAIN_RANDOM_UNIFORM_MAX_COARSE_SCALE_M, inner / TERRAIN_RANDOM_UNIFORM_COARSE_DIVISOR),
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

ALLOWED_CALIBRATION_KEYS: frozenset[str] = frozenset(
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


class SceneVec3(DomainModel):
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


class SceneQuat(DomainModel):
    w: float = 1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    @model_validator(mode="after")
    def _non_zero_norm(self) -> SceneQuat:
        norm_sq = self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
        if not math.isfinite(norm_sq) or norm_sq <= 1e-12:
            raise ValueError("quaternion must be non-zero (w^2 + x^2 + y^2 + z^2 > 1e-12)")
        return self


class SceneGround(DomainModel):
    size_x: float = Field(10.0, gt=0)
    size_y: float = Field(10.0, gt=0)
    friction: float = Field(1.0, ge=0)


class SceneRobotInit(DomainModel):
    position: SceneVec3 = Field(default_factory=SceneVec3)
    orientation: SceneQuat = Field(default_factory=SceneQuat)
    joint_positions: dict[str, float] = Field(default_factory=dict)

    @field_validator("joint_positions")
    @classmethod
    def _finite_joint_positions(cls, value: dict[str, float]) -> dict[str, float]:
        for joint_name, pos in value.items():
            if isinstance(pos, bool) or not math.isfinite(float(pos)):
                raise ValueError(f"joint_positions[{joint_name!r}] must be finite")
        return value


class SceneBoxObstacle(DomainModel):
    name: str = Field(min_length=1, max_length=64)
    position: SceneVec3 = Field(default_factory=SceneVec3)
    half_extents: SceneVec3 = Field(default_factory=lambda: SceneVec3(x=0.25, y=0.25, z=0.25))
    orientation: SceneQuat = Field(default_factory=SceneQuat)

    @field_validator("half_extents")
    @classmethod
    def _positive_extents(cls, value: SceneVec3) -> SceneVec3:
        if value.x <= 0 or value.y <= 0 or value.z <= 0:
            raise ValueError("obstacle half_extents must be > 0 on each axis")
        return value


class SceneTarget(DomainModel):
    mode: Literal["position", "direction"] = "position"
    position: SceneVec3 | None = None
    direction: SceneVec3 | None = None

    @model_validator(mode="after")
    def _require_mode_payload(self) -> SceneTarget:
        if self.mode == "position" and self.position is None:
            raise ValueError("target.position is required when mode is 'position'")
        if self.mode == "direction" and self.direction is None:
            raise ValueError("target.direction is required when mode is 'direction'")
        return self


class SceneReset(DomainModel):
    fall_height: float = -0.5
    max_episode_steps: int | None = Field(default=None, ge=1)


class ScenePhysics(DomainModel):
    gravity: SceneVec3 = Field(default_factory=lambda: SceneVec3(x=0.0, y=0.0, z=-9.81))
    timestep: float = Field(0.005, gt=0)


class SceneRandomization(DomainModel):
    """Ranges only — training-time sampling is out of scope for PET-54."""

    friction_range: list[float] | None = None
    gravity_z_range: list[float] | None = None
    robot_xy_range: list[float] | None = None
    # Evaluation and export run without ORW-83 domain randomization unless this is true
    # (see tasks.dr_params.nominal_evaluation_task). Training always applies it.
    domain_randomization: StrictBool | None = None
    # ORW-80: evaluation and export (first) and distillation teachers (second) read clean
    # observations unless these are true (see tasks.observation_params).
    observation_corruption: StrictBool | None = None
    teacher_observation_corruption: StrictBool | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_flag(self, handler: SerializerFunctionWrapHandler) -> Any:
        data = handler(self)
        if isinstance(data, dict):
            for flag in ("domain_randomization", "observation_corruption", "teacher_observation_corruption"):
                if data.get(flag) is None:
                    data.pop(flag, None)
        return data

    @field_validator("friction_range", "gravity_z_range", "robot_xy_range")
    @classmethod
    def _pair_range(
        cls,
        value: list[float] | None,
        info: ValidationInfo,
    ) -> list[float] | None:
        if value is None:
            return None
        if len(value) != 2:
            raise ValueError("randomization ranges must be [low, high]")
        low, high = float(value[0]), float(value[1])
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError("randomization range values must be finite")
        if low > high:
            raise ValueError("randomization range low must be <= high")
        if info.field_name == "friction_range" and low < 0.0:
            raise ValueError("friction_range low must be >= 0")
        return [low, high]


def _validate_finite_float(value: Any, *, field_name: str, min_value: float | None = None, strictly_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    try:
        numeric = float(value)
    except OverflowError:
        numeric = math.inf
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number")
    if strictly_positive and numeric <= 0.0:
        raise ValueError(f"{field_name} must be > 0")
    if min_value is not None and numeric < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}")
    return numeric


def _validate_optional_bounded_float(
    value: Any,
    *,
    field_name: str,
    min_value: float,
    max_value: float,
    strictly_positive: bool = False,
) -> float | None:
    if value is None:
        return None
    numeric = _validate_finite_float(
        value,
        field_name=field_name,
        min_value=min_value,
        strictly_positive=strictly_positive,
    )
    if numeric > max_value:
        raise ValueError(f"{field_name} must be <= {max_value} (got {numeric})")
    return numeric


def _validate_torque_speed_curve(raw: Any, *, field_name: str = "torque_speed_curve") -> list[list[float]]:
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError(f"{field_name} must be a list of at least 2 [speed_rad_s, max_torque_nm] points")
    points: list[list[float]] = []
    prev_speed = -1.0
    for idx, entry in enumerate(raw):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"{field_name}[{idx}] must be a [speed_rad_s, max_torque_nm] pair")
        speed = _validate_finite_float(entry[0], field_name=f"{field_name}[{idx}][0]", min_value=0.0)
        torque = _validate_finite_float(entry[1], field_name=f"{field_name}[{idx}][1]", min_value=0.0)
        if idx > 0 and speed <= prev_speed:
            raise ValueError(f"{field_name} speeds must be strictly increasing")
        prev_speed = speed
        points.append([speed, torque])
    return points


class SceneActuatorBacklash(DomainModel):
    """Transmission backlash (deadband + hysteresis) configuration for an actuator model.

    Units:
    - ``half_gap_rad``, ``half_gap_range``, ``half_gap_by_joint``: radians of the
      *position* command, finite, in [0, MAX_ACTUATOR_BACKLASH_RAD]. Only
      position-command actuators support backlash; the engine rejects other command
      fields, because a rad-valued deadband on velocity or effort is a unit error.
    - ``half_gap_range``: optional [low, high] per-episode sampling range (DR).
    - ``half_gap_by_joint``: optional per-joint overrides. It cannot be combined with
      ``half_gap_range``, because per-episode sampling would discard the overrides.

    Inputs are checked before pydantic coercion, so booleans and numeric strings are
    rejected here exactly as the engine translator rejects them.
    """

    mode: Literal["deadband_hysteresis"] = "deadband_hysteresis"
    half_gap_rad: float = 0.0
    half_gap_range: list[float] | None = None
    half_gap_by_joint: dict[str, float] | None = None

    @field_validator("half_gap_rad", mode="before")
    @classmethod
    def _valid_half_gap_rad(cls, value: Any) -> float:
        numeric = _validate_finite_float(value, field_name="backlash.half_gap_rad", min_value=0.0)
        if numeric > MAX_ACTUATOR_BACKLASH_RAD:
            raise ValueError(
                f"backlash.half_gap_rad must be in [0, {MAX_ACTUATOR_BACKLASH_RAD}]"
            )
        return numeric

    @field_validator("half_gap_range", mode="before")
    @classmethod
    def _valid_half_gap_range(cls, value: Any) -> list[float] | None:
        if value is None:
            return None
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError("backlash.half_gap_range must be a [low, high] pair")
        low = _validate_finite_float(value[0], field_name="backlash.half_gap_range[0]", min_value=0.0)
        high = _validate_finite_float(value[1], field_name="backlash.half_gap_range[1]", min_value=0.0)
        if low > high:
            raise ValueError("backlash.half_gap_range low must be <= high")
        if high > MAX_ACTUATOR_BACKLASH_RAD:
            raise ValueError(
                f"backlash.half_gap_range must satisfy 0 <= low <= high <= {MAX_ACTUATOR_BACKLASH_RAD}"
            )
        return [low, high]

    @field_validator("half_gap_by_joint", mode="before")
    @classmethod
    def _valid_half_gap_by_joint(cls, value: Any) -> dict[str, float] | None:
        if value is None:
            return None
        if not isinstance(value, dict) or not value:
            raise ValueError("backlash.half_gap_by_joint must be a non-empty object when set")
        cleaned: dict[str, float] = {}
        for joint_name, raw_gap in value.items():
            if not isinstance(joint_name, str) or not joint_name.strip():
                raise ValueError("backlash.half_gap_by_joint keys must be non-empty joint names")
            gap = _validate_finite_float(
                raw_gap,
                field_name=f"backlash.half_gap_by_joint.{joint_name}",
                min_value=0.0,
            )
            if gap > MAX_ACTUATOR_BACKLASH_RAD:
                raise ValueError(
                    f"backlash.half_gap_by_joint.{joint_name} must be in [0, {MAX_ACTUATOR_BACKLASH_RAD}]"
                )
            cleaned[joint_name] = gap
        return cleaned

    @model_validator(mode="after")
    def _cross_field_rules(self) -> SceneActuatorBacklash:
        if self.half_gap_by_joint and self.half_gap_range is not None:
            raise ValueError(
                "backlash.half_gap_by_joint cannot be combined with backlash.half_gap_range "
                "(per-joint gaps are not sampled per episode)"
            )
        if self.half_gap_range is not None and self.half_gap_rad > 0.0:
            lo, hi = self.half_gap_range
            if not (lo <= self.half_gap_rad <= hi):
                raise ValueError(
                    f"backlash.half_gap_rad ({self.half_gap_rad}) must fall within "
                    f"backlash.half_gap_range [{lo}, {hi}]"
                )
        return self


_OPTIONAL_ACTUATOR_MODEL_FIELDS: tuple[str, ...] = (
    "backlash",
    "friction_shape",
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
    "delay_physics_steps",
    "delay_physics_steps_range",
    "supply_voltage_range",
    "voltage_sag_gain_range",
    "voltage_floor",
)


class SceneActuatorModel(DomainModel):
    """Declarative physical actuator dynamics model for a group of controlled joints.

    Units:
    - ``stiffness`` (kp): N*m/rad (>= 0)
    - ``damping`` (kd): N*m*s/rad (>= 0)
    - ``effort_limit``, ``saturation_effort``: N*m (> 0)
    - ``velocity_limit``: rad/s (> 0)
    - ``armature``: kg*m^2 (>= 0)
    - ``friction_viscous``: N*m*s/rad (>= 0)
    - ``friction_coulomb``: N*m (>= 0)
    - ``back_emf_gain``: V*s/rad (>= 0)
    - ``nominal_voltage``, ``operating_voltage``: V (> 0)
    - ``voltage_sag_resistance``: Ohm (>= 0)
    - ``torque_constant``: N*m/A (> 0)
    - ``supply_voltage_range``: [low, high] V sampled per env once at startup
    - ``voltage_sag_gain_range``: [low, high] V/(N*m) sampled per env once at startup; the supply
      sags by gain times the summed absolute motor torque of all joints of this model
    - ``voltage_floor``: V (> 0), lower bound of the sagged voltage
    - ``delay_steps``, ``delay_steps_range``: control steps (integer in [0, 16])
    - ``delay_physics_steps``, ``delay_physics_steps_range``: physics substeps
      (integer in [0, 64]); sub-control-step delay that resamples every physics step.
      Cannot be combined with the control-step delay fields.
    - ``backlash``: optional deadband+hysteresis transmission gap configuration
    - ``joint_damping``, ``joint_frictionloss``: optional MJCF joint property overrides
      for ``parametric_servo`` (0.0 zeros the MJCF value; unset keeps the MJCF value).
    - ``friction_shape``: optional ``"bam_m6"`` (Replica BAM M6 friction budget written
      into ``dof_frictionloss`` / ``dof_damping`` every physics step, where MuJoCo's
      friction constraint supplies static friction at rest).  ``None`` and explicit
      legacy ``"tanh"`` are equivalent; ``"tanh"`` is normalized to ``None`` so it is
      omitted from serialization and does not change ``content_sha256``.
    - ``friction_stribeck`` (N*m), ``friction_stribeck_velocity`` (rad/s, >= 1e-3),
      ``friction_stribeck_alpha``: optional Stribeck term for ``friction_shape="bam_m6"``.
      ``friction_stribeck_velocity`` and ``friction_stribeck_alpha`` must be set as a pair.
    - ``load_friction_motor``, ``load_friction_external``,
      ``load_friction_motor_stribeck``, ``load_friction_external_stribeck``,
      ``load_friction_motor_quad``, ``load_friction_external_quad``: optional
      directional load-dependent friction terms for ``friction_shape="bam_m6"``.
      Extended friction parameters are only allowed when ``friction_shape="bam_m6"``;
      with ``friction_shape="bam_m6"`` the MJCF overrides ``joint_damping`` and
      ``joint_frictionloss`` must both be explicitly 0.0 (the budget is written every
      step, so non-zero MJCF values would be a configuration error).
    """

    name: str = Field(min_length=1, max_length=64)
    target_names_expr: list[str] = Field(min_length=1)
    kind: ActuatorModelKind = "xml"
    stiffness: float | None = None
    damping: float | None = None
    effort_limit: float | None = None
    saturation_effort: float | None = None
    velocity_limit: float | None = None
    armature: float | None = None
    friction_viscous: float | None = None
    friction_coulomb: float | None = None
    back_emf_gain: float | None = None
    nominal_voltage: float | None = None
    operating_voltage: float | None = None
    voltage_sag_resistance: float | None = None
    torque_constant: float | None = None
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    friction_scale: float = 1.0
    friction_shape: Literal["tanh", "bam_m6"] | None = None
    torque_speed_curve: list[list[float]] | None = None
    calibration: dict[str, Any] | None = None
    delay_steps: int = 0
    delay_steps_range: list[int] | None = None
    backlash: SceneActuatorBacklash | None = None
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
    delay_physics_steps_range: list[int] | None = None
    supply_voltage_range: list[float] | None = None
    voltage_sag_gain_range: list[float] | None = None
    voltage_floor: float | None = None

    @field_validator("friction_shape", mode="before")
    @classmethod
    def _normalize_friction_shape(cls, value: Any) -> Any:
        if value is None or value == "tanh":
            return None
        if value == "bam_m6":
            return "bam_m6"
        raise ValueError(f"friction_shape must be 'tanh' or 'bam_m6' (got {value!r})")

    @field_validator("target_names_expr")
    @classmethod
    def _valid_target_exprs(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("target_names_expr must contain at least one pattern")
        for idx, expr in enumerate(value):
            if not isinstance(expr, str) or not expr.strip():
                raise ValueError(f"target_names_expr[{idx}] must be a non-empty string")
            try:
                re.compile(expr)
            except re.error as exc:
                raise ValueError(f"target_names_expr[{idx}] is an invalid regex ({expr!r}): {exc}") from exc
        return value

    @field_validator("delay_steps")
    @classmethod
    def _valid_delay_steps(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("delay_steps must be an integer")
        if not (0 <= value <= MAX_ACTUATOR_DELAY_STEPS):
            raise ValueError(f"delay_steps must be in [0, {MAX_ACTUATOR_DELAY_STEPS}]")
        return value

    @field_validator("delay_steps_range")
    @classmethod
    def _valid_delay_steps_range(cls, value: list[int] | None) -> list[int] | None:
        if value is None:
            return None
        if len(value) != 2:
            raise ValueError("delay_steps_range must be [min_lag, max_lag]")
        lo, hi = value[0], value[1]
        if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
            raise ValueError("delay_steps_range bounds must be integers")
        if lo < 0 or hi > MAX_ACTUATOR_DELAY_STEPS or lo > hi:
            raise ValueError(
                f"delay_steps_range must satisfy 0 <= min_lag <= max_lag <= {MAX_ACTUATOR_DELAY_STEPS}"
            )
        return [lo, hi]

    @field_validator("torque_speed_curve")
    @classmethod
    def _valid_curve(cls, value: list[list[float]] | None) -> list[list[float]] | None:
        if value is None:
            return None
        return _validate_torque_speed_curve(value)

    @field_validator(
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
        mode="before",
    )
    @classmethod
    def _valid_optional_friction_fields(cls, value: Any, info: ValidationInfo) -> float | None:
        field = str(info.field_name)
        if field == "friction_stribeck_velocity":
            return _validate_optional_bounded_float(
                value,
                field_name=field,
                min_value=MIN_ACTUATOR_STRIBECK_VELOCITY,
                max_value=MAX_ACTUATOR_STRIBECK_VELOCITY,
            )
        if field == "friction_stribeck_alpha":
            return _validate_optional_bounded_float(
                value,
                field_name=field,
                min_value=0.0,
                max_value=MAX_ACTUATOR_STRIBECK_ALPHA,
                strictly_positive=True,
            )
        max_value = {
            "joint_damping": MAX_ACTUATOR_JOINT_DAMPING,
            "joint_frictionloss": MAX_ACTUATOR_JOINT_FRICTIONLOSS,
            "friction_stribeck": MAX_ACTUATOR_FRICTION_NM,
            "load_friction_motor": MAX_ACTUATOR_LOAD_FRICTION_GAIN,
            "load_friction_external": MAX_ACTUATOR_LOAD_FRICTION_GAIN,
            "load_friction_motor_stribeck": MAX_ACTUATOR_LOAD_FRICTION_GAIN,
            "load_friction_external_stribeck": MAX_ACTUATOR_LOAD_FRICTION_GAIN,
            "load_friction_motor_quad": MAX_ACTUATOR_LOAD_FRICTION_QUAD,
            "load_friction_external_quad": MAX_ACTUATOR_LOAD_FRICTION_QUAD,
        }[field]
        return _validate_optional_bounded_float(
            value, field_name=field, min_value=0.0, max_value=max_value
        )

    @field_validator("delay_physics_steps", mode="before")
    @classmethod
    def _valid_delay_physics_steps(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("delay_physics_steps must be an integer")
        if not (0 <= value <= MAX_ACTUATOR_DELAY_PHYSICS_STEPS):
            raise ValueError(
                f"delay_physics_steps must be in [0, {MAX_ACTUATOR_DELAY_PHYSICS_STEPS}]"
            )
        return value

    @field_validator("delay_physics_steps_range", mode="before")
    @classmethod
    def _valid_delay_physics_steps_range(cls, value: Any) -> list[int] | None:
        if value is None:
            return None
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError("delay_physics_steps_range must be [min_lag, max_lag]")
        lo, hi = value[0], value[1]
        if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
            raise ValueError("delay_physics_steps_range bounds must be integers")
        if lo < 0 or hi > MAX_ACTUATOR_DELAY_PHYSICS_STEPS or lo > hi:
            raise ValueError(
                "delay_physics_steps_range must satisfy 0 <= min_lag <= max_lag <= "
                f"{MAX_ACTUATOR_DELAY_PHYSICS_STEPS}"
            )
        return [lo, hi]

    @field_validator("calibration")
    @classmethod
    def _valid_calibration(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        unknown = sorted(set(value) - ALLOWED_CALIBRATION_KEYS)
        if unknown:
            raise ValueError(f"calibration contains unsupported keys: {', '.join(unknown)}")
        cleaned: dict[str, Any] = {}
        for key, raw in value.items():
            if raw is None:
                continue
            if key == "torque_speed_curve":
                cleaned[key] = _validate_torque_speed_curve(raw, field_name="calibration.torque_speed_curve")
            elif key in {
                "effort_limit",
                "saturation_effort",
                "velocity_limit",
                "nominal_voltage",
                "operating_voltage",
                "torque_constant",
            }:
                cleaned[key] = _validate_finite_float(
                    raw, field_name=f"calibration.{key}", strictly_positive=True
                )
            else:
                cleaned[key] = _validate_finite_float(
                    raw, field_name=f"calibration.{key}", min_value=0.0
                )
        return cleaned

    @model_validator(mode="after")
    def _validate_numeric_and_kind_requirements(self) -> SceneActuatorModel:
        non_negative_fields = (
            "stiffness",
            "damping",
            "armature",
            "friction_viscous",
            "friction_coulomb",
            "back_emf_gain",
            "voltage_sag_resistance",
            "kd_scale",
            "friction_scale",
        )
        strictly_positive_fields = (
            "effort_limit",
            "saturation_effort",
            "velocity_limit",
            "nominal_voltage",
            "operating_voltage",
            "torque_constant",
            "kp_scale",
        )
        for fname in non_negative_fields:
            val = getattr(self, fname)
            if val is not None:
                _validate_finite_float(val, field_name=fname, min_value=0.0)
        for fname in strictly_positive_fields:
            val = getattr(self, fname)
            if val is not None:
                _validate_finite_float(val, field_name=fname, strictly_positive=True)

        if self.delay_steps_range is not None and self.delay_steps > 0:
            lo, hi = self.delay_steps_range
            if not (lo <= self.delay_steps <= hi):
                raise ValueError(
                    f"delay_steps ({self.delay_steps}) must fall within delay_steps_range [{lo}, {hi}]"
                )

        extended_friction_fields = (
            "friction_stribeck",
            "friction_stribeck_velocity",
            "friction_stribeck_alpha",
            "load_friction_motor",
            "load_friction_external",
            "load_friction_motor_stribeck",
            "load_friction_external_stribeck",
            "load_friction_motor_quad",
            "load_friction_external_quad",
        )
        joint_and_friction_fields = (
            "joint_damping",
            "joint_frictionloss",
            "friction_shape",
            *extended_friction_fields,
        )
        if any(getattr(self, fname) is not None for fname in joint_and_friction_fields):
            if self.kind != "parametric_servo":
                raise ValueError(
                    "joint damping/frictionloss overrides, friction_shape and Stribeck/load-dependent "
                    f"friction are only supported for actuator kind 'parametric_servo' (got {self.kind!r})"
                )

        if (self.friction_stribeck_velocity is None) != (self.friction_stribeck_alpha is None):
            raise ValueError(
                "friction_stribeck_velocity and friction_stribeck_alpha must be set as a pair"
            )
        if self.friction_shape == "bam_m6":
            if self.joint_damping != 0.0 or self.joint_frictionloss != 0.0:
                raise ValueError(
                    "friction_shape='bam_m6' requires joint_damping=0.0 and "
                    "joint_frictionloss=0.0 (unset or non-zero MJCF values would "
                    "double-count friction/damping)"
                )
        elif any(getattr(self, fname) is not None for fname in extended_friction_fields):
            raise ValueError(
                "extended friction parameters require friction_shape='bam_m6'"
            )

        stribeck_dependent = (
            "friction_stribeck",
            "load_friction_motor_stribeck",
            "load_friction_external_stribeck",
            "load_friction_motor_quad",
            "load_friction_external_quad",
        )
        if any(getattr(self, fname) is not None for fname in stribeck_dependent):
            if self.friction_stribeck_velocity is None or self.friction_stribeck_alpha is None:
                raise ValueError(
                    "friction_stribeck_velocity and friction_stribeck_alpha are required when "
                    "any Stribeck-dependent friction parameter is set"
                )

        physics_delay_set = (
            self.delay_physics_steps is not None or self.delay_physics_steps_range is not None
        )
        if physics_delay_set and (self.delay_steps > 0 or self.delay_steps_range is not None):
            raise ValueError(
                "delay_physics_steps / delay_physics_steps_range (physics steps) cannot be "
                "combined with delay_steps / delay_steps_range (control steps)"
            )
        if (
            self.delay_physics_steps_range is not None
            and self.delay_physics_steps is not None
            and self.delay_physics_steps > 0
        ):
            lo, hi = self.delay_physics_steps_range
            if not (lo <= self.delay_physics_steps <= hi):
                raise ValueError(
                    f"delay_physics_steps ({self.delay_physics_steps}) must fall within "
                    f"delay_physics_steps_range [{lo}, {hi}]"
                )

        problem = check_supply_fields(
            {key: getattr(self, key) for key in (*SUPPLY_FIELDS, "kind", "voltage_sag_resistance", "calibration")},
            model_count=1,  # the scene-wide model count is checked by TaskScene
        )
        if problem is not None:
            raise ValueError(problem[1])

        cal = self.calibration or {}

        def _eff(key: str) -> Any:
            val = getattr(self, key)
            return val if val is not None else cal.get(key)

        if self.kind in {"ideal_pd", "dc_motor", "parametric_servo"}:
            if _eff("stiffness") is None:
                raise ValueError(f"stiffness is required for actuator kind {self.kind!r}")
            if _eff("damping") is None:
                raise ValueError(f"damping is required for actuator kind {self.kind!r}")
        if self.kind == "dc_motor":
            if _eff("velocity_limit") is None:
                raise ValueError("velocity_limit is required for actuator kind 'dc_motor'")
            if _eff("saturation_effort") is None and _eff("effort_limit") is None:
                raise ValueError(
                    "saturation_effort or effort_limit is required for actuator kind 'dc_motor'"
                )
        if self.kind == "parametric_servo":
            if _eff("effort_limit") is None and _eff("torque_speed_curve") is None:
                raise ValueError(
                    "effort_limit or torque_speed_curve is required for actuator kind 'parametric_servo'"
                )
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_optional_fields(self, handler: SerializerFunctionWrapHandler) -> Any:
        # Optional fields added after existing actuator model tasks were hashed are omitted
        # when unset so legacy payloads and content_sha256 stay byte-identical.
        data = handler(self)
        if isinstance(data, dict):
            for key in _OPTIONAL_ACTUATOR_MODEL_FIELDS:
                if data.get(key) is None:
                    data.pop(key, None)
        return data


def _finite_number(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    try:
        numeric = float(value)
    except OverflowError:
        numeric = math.inf
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number")
    return numeric


def _terrain_range(value: Any, *, field_name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field_name} must be a [low, high] pair")
    low = _finite_number(value[0], field_name=f"{field_name}[0]")
    high = _finite_number(value[1], field_name=f"{field_name}[1]")
    if low > high:
        raise ValueError(f"{field_name} low must be <= high")
    return [low, high]


class SceneTerrain(DomainModel):
    """Procedural terrain grid (heightfield or box-grid) for the training/eval ground.

    The terrain is a ``num_rows x num_cols`` grid of ``size_x x size_y`` patches centered at the
    world origin. Each patch samples a difficulty from ``difficulty_range`` using ``seed``.
    ``kind == "plane"`` is equivalent to leaving ``scene.terrain`` unset (flat ground).

    Units: sizes, ``border_width``, ``platform_width``, ``horizontal_scale``, ``vertical_scale``,
    ``grid_width`` and ``amplitude_range`` are meters; ``slope_range`` is rise/run.

    ``amplitude_range`` ``[low, high]`` (within +/-2 m) means, per kind:
    - ``hf_random_uniform``: range of sampled noise heights; requires ``low >= 0`` and
      ``high / vertical_scale <= 9000``.
    - ``hf_perlin_noise``: peak surface height, interpolated by difficulty; requires ``low > 0``.
    - ``hf_wave``: wave amplitude, interpolated by difficulty; requires ``low >= 0`` and
      ``high / vertical_scale <= 16000``.
    - ``box_random_grid``: cell-height bound (cells in ``[-h, +h]``); requires ``low > 0``,
      ``high <= 0.99`` and ``platform_width > 0``.
    ``hf_pyramid_sloped`` uses ``slope_range`` (in ``[0, 1.5]``) instead.

    Every heightfield kind needs at least 8 samples per axis inside the border
    (``int(size / horizontal_scale) - 2 * int(border_width / horizontal_scale)``).
    """

    kind: TerrainKind = "plane"
    size_x: float = 8.0
    size_y: float = 8.0
    num_rows: int = 1
    num_cols: int = 1
    border_width: float = 0.0
    horizontal_scale: float = 0.1
    vertical_scale: float = 0.005
    platform_width: float = 1.0
    amplitude_range: list[float] | None = None
    slope_range: list[float] | None = None
    difficulty_range: list[float] = Field(default_factory=lambda: [0.0, 1.0])
    seed: int | None = None
    num_waves: int = 1
    grid_width: float = 0.25

    @field_validator("size_x", "size_y", mode="before")
    @classmethod
    def _valid_patch_size(cls, value: Any, info: ValidationInfo) -> float:
        numeric = _finite_number(value, field_name=str(info.field_name))
        if not (TERRAIN_MIN_PATCH_SIZE_M <= numeric <= TERRAIN_MAX_PATCH_SIZE_M):
            raise ValueError(
                f"{info.field_name} must be in [{TERRAIN_MIN_PATCH_SIZE_M}, {TERRAIN_MAX_PATCH_SIZE_M}] m"
            )
        return numeric

    @field_validator("num_rows", "num_cols", "num_waves", mode="before")
    @classmethod
    def _valid_count(cls, value: Any, info: ValidationInfo) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{info.field_name} must be an integer")
        upper = {
            "num_rows": TERRAIN_MAX_ROWS,
            "num_cols": TERRAIN_MAX_COLS,
            "num_waves": TERRAIN_MAX_WAVES,
        }[str(info.field_name)]
        if not (1 <= value <= upper):
            raise ValueError(f"{info.field_name} must be in [1, {upper}]")
        return value

    @field_validator("border_width", "platform_width", mode="before")
    @classmethod
    def _valid_non_negative(cls, value: Any, info: ValidationInfo) -> float:
        numeric = _finite_number(value, field_name=str(info.field_name))
        if not (0.0 <= numeric <= TERRAIN_MAX_PATCH_SIZE_M):
            raise ValueError(f"{info.field_name} must be in [0.0, {TERRAIN_MAX_PATCH_SIZE_M}] m")
        return numeric

    @field_validator("horizontal_scale", mode="before")
    @classmethod
    def _valid_horizontal_scale(cls, value: Any) -> float:
        numeric = _finite_number(value, field_name="horizontal_scale")
        if not (TERRAIN_MIN_HORIZONTAL_SCALE <= numeric <= TERRAIN_MAX_HORIZONTAL_SCALE):
            raise ValueError(
                f"horizontal_scale must be in [{TERRAIN_MIN_HORIZONTAL_SCALE}, {TERRAIN_MAX_HORIZONTAL_SCALE}] m"
            )
        return numeric

    @field_validator("vertical_scale", mode="before")
    @classmethod
    def _valid_vertical_scale(cls, value: Any) -> float:
        numeric = _finite_number(value, field_name="vertical_scale")
        if not (TERRAIN_MIN_VERTICAL_SCALE <= numeric <= TERRAIN_MAX_VERTICAL_SCALE):
            raise ValueError(
                f"vertical_scale must be in [{TERRAIN_MIN_VERTICAL_SCALE}, {TERRAIN_MAX_VERTICAL_SCALE}] m"
            )
        return numeric

    @field_validator("grid_width", mode="before")
    @classmethod
    def _valid_grid_width(cls, value: Any) -> float:
        numeric = _finite_number(value, field_name="grid_width")
        if not (TERRAIN_MIN_GRID_WIDTH <= numeric <= TERRAIN_MAX_GRID_WIDTH):
            raise ValueError(f"grid_width must be in [{TERRAIN_MIN_GRID_WIDTH}, {TERRAIN_MAX_GRID_WIDTH}] m")
        return numeric

    @field_validator("amplitude_range", mode="before")
    @classmethod
    def _valid_amplitude_range(cls, value: Any) -> list[float] | None:
        if value is None:
            return None
        pair = _terrain_range(value, field_name="amplitude_range")
        if min(pair) < -TERRAIN_MAX_ABS_AMPLITUDE_M or max(pair) > TERRAIN_MAX_ABS_AMPLITUDE_M:
            raise ValueError(f"amplitude_range must lie within [-{TERRAIN_MAX_ABS_AMPLITUDE_M}, {TERRAIN_MAX_ABS_AMPLITUDE_M}] m")
        return pair

    @field_validator("slope_range", mode="before")
    @classmethod
    def _valid_slope_range(cls, value: Any) -> list[float] | None:
        if value is None:
            return None
        pair = _terrain_range(value, field_name="slope_range")
        if pair[0] < 0.0 or pair[1] > TERRAIN_MAX_SLOPE:
            raise ValueError(f"slope_range must lie within [0, {TERRAIN_MAX_SLOPE}]")
        return pair

    @field_validator("difficulty_range", mode="before")
    @classmethod
    def _valid_difficulty_range(cls, value: Any) -> list[float]:
        pair = _terrain_range(value, field_name="difficulty_range")
        if pair[0] < 0.0 or pair[1] > 1.0:
            raise ValueError("difficulty_range must lie within [0, 1]")
        return pair

    @field_validator("seed", mode="before")
    @classmethod
    def _valid_seed(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("seed must be an integer")
        if not (0 <= value <= TERRAIN_MAX_SEED):
            raise ValueError(f"seed must be in [0, {TERRAIN_MAX_SEED}]")
        return value

    @model_validator(mode="after")
    def _validate_kind_requirements(self) -> SceneTerrain:
        if self.kind == "plane":
            return self
        if self.num_rows * self.num_cols > TERRAIN_MAX_PATCHES:
            raise ValueError(f"num_rows * num_cols must be <= {TERRAIN_MAX_PATCHES}")
        patches = self.num_rows * self.num_cols
        if self.kind == "hf_pyramid_sloped":
            if self.slope_range is None:
                raise ValueError("slope_range is required for kind 'hf_pyramid_sloped'")
            if self.amplitude_range is not None:
                raise ValueError("amplitude_range is not valid for kind 'hf_pyramid_sloped'")
        else:
            if self.amplitude_range is None:
                raise ValueError(f"amplitude_range is required for kind {self.kind!r}")
            if self.slope_range is not None:
                raise ValueError("slope_range is only valid for kind 'hf_pyramid_sloped'")
            low = self.amplitude_range[0]
            if self.kind in {"hf_perlin_noise", "box_random_grid"} and low <= 0.0:
                raise ValueError(f"amplitude_range low must be > 0 for kind {self.kind!r}")
            if self.kind in {"hf_random_uniform", "hf_wave"} and low < 0.0:
                raise ValueError(f"amplitude_range low must be >= 0 for kind {self.kind!r}")
            if self.kind == "box_random_grid" and self.amplitude_range[1] > TERRAIN_MAX_BOX_GRID_HEIGHT_M:
                raise ValueError(
                    f"amplitude_range high must be <= {TERRAIN_MAX_BOX_GRID_HEIGHT_M} m for kind "
                    "'box_random_grid' (boxes are 1.0 m + noise tall)"
                )
        if self.kind in {"hf_pyramid_sloped", "box_random_grid"} and self.platform_width > min(
            self.size_x, self.size_y
        ):
            raise ValueError("platform_width must be <= min(size_x, size_y)")

        if self.kind == "box_random_grid":
            if self.platform_width <= 0.0:
                raise ValueError("platform_width must be > 0 for kind 'box_random_grid'")
            if self.size_x != self.size_y:
                raise ValueError("box_random_grid requires size_x == size_y (square patches)")
            border = self.border_width if self.border_width > 0 else TERRAIN_DEFAULT_BOX_BORDER_WIDTH_M
            per_axis = int((self.size_x - 2 * border) / self.grid_width)
            if per_axis < 1 or self.size_x - per_axis * self.grid_width <= 0:
                raise ValueError("grid_width/border_width leave no room for a box grid in size_x")
            # Per patch: grid cells + 4 border walls + 1 center platform.
            geoms = patches * (per_axis * per_axis + 5)
            if geoms > TERRAIN_MAX_TOTAL_BOX_GEOMS:
                raise ValueError(
                    f"box_random_grid would create {geoms} geoms (limit {TERRAIN_MAX_TOTAL_BOX_GEOMS})"
                )
            return self

        nx = int(self.size_x / self.horizontal_scale)
        ny = int(self.size_y / self.horizontal_scale)
        if nx * ny * patches > TERRAIN_MAX_TOTAL_HFIELD_CELLS:
            raise ValueError(
                f"heightfield grid too large: {nx * ny * patches} cells exceeds {TERRAIN_MAX_TOTAL_HFIELD_CELLS}"
            )
        if self.border_width > 0 and self.border_width < self.horizontal_scale:
            raise ValueError("border_width must be 0 or >= horizontal_scale")
        for size in (self.size_x, self.size_y):
            if (
                terrain_hfield_inner_pixels(size, self.border_width, self.horizontal_scale)
                < TERRAIN_MIN_HFIELD_SAMPLES_PER_AXIS
            ):
                raise ValueError(
                    "heightfield needs at least "
                    f"{TERRAIN_MIN_HFIELD_SAMPLES_PER_AXIS} samples per axis inside the border "
                    "(reduce horizontal_scale/border_width or enlarge the patch)"
                )
        if self.kind == "hf_random_uniform":
            coarse = terrain_random_uniform_coarse_scale(
                self.size_x, self.size_y, self.border_width, self.horizontal_scale
            )
            for size in (self.size_x, self.size_y):
                if (
                    terrain_random_uniform_coarse_samples(size, self.border_width, self.horizontal_scale, coarse)
                    < TERRAIN_MIN_RANDOM_UNIFORM_COARSE_SAMPLES
                ):
                    raise ValueError(
                        "hf_random_uniform needs at least "
                        f"{TERRAIN_MIN_RANDOM_UNIFORM_COARSE_SAMPLES} coarse samples per axis "
                        "(reduce horizontal_scale or enlarge the patch)"
                    )
        if self.kind == "hf_pyramid_sloped":
            assert self.slope_range is not None
            peak_units = self.slope_range[1] * self.size_x / 2.0 / self.vertical_scale
            if peak_units > TERRAIN_MAX_HEIGHT_UNITS:
                raise ValueError("slope_range * size_x / vertical_scale exceeds the heightfield height range")
        elif self.kind in {"hf_wave", "hf_random_uniform"}:
            assert self.amplitude_range is not None
            limit = (
                TERRAIN_MAX_WAVE_AMPLITUDE_UNITS
                if self.kind == "hf_wave"
                else TERRAIN_MAX_RANDOM_UNIFORM_AMPLITUDE_UNITS
            )
            if self.amplitude_range[1] / self.vertical_scale > limit:
                raise ValueError(
                    f"amplitude_range high / vertical_scale must be <= {limit} for kind {self.kind!r} "
                    "(heightfield samples are int16)"
                )
        return self

# Scene foundations (PET-197). Numbers are strict so this validator and the engine parser
# (translate_checks.parse_scene_foundations) accept exactly the same payloads.
def _name_list(value: list[str] | None, *, regex: bool = False) -> list[str] | None:
    if value is None:
        return None
    if any(not item for item in value) or len(set(value)) != len(value):
        raise ValueError("names must be non-empty and unique")
    if regex:
        for item in value:
            try:
                re.compile(item)
            except re.error as exc:
                raise ValueError(f"invalid regex {item!r}: {exc}") from exc
    return value


class SceneFeetContact(DomainModel):
    # Exact MJCF geom names; output columns follow this order (left first).
    geom_names: list[StrictStr] = Field(min_length=1, max_length=8)

    @field_validator("geom_names")
    @classmethod
    def _names(cls, value: list[str]) -> list[str]:
        return _name_list(value)


class SceneSelfCollision(DomainModel):
    body_name: StrictStr = Field(min_length=1)


class SceneFootHeight(DomainModel):
    site_names: list[StrictStr] = Field(min_length=1, max_length=8)
    ring_radius: StrictFloat = Field(0.04, gt=0, le=1.0)
    ring_samples: StrictInt = Field(2, ge=1, le=32)
    max_distance: StrictFloat = Field(1.0, gt=0, le=10.0)

    @field_validator("site_names")
    @classmethod
    def _names(cls, value: list[str]) -> list[str]:
        return _name_list(value)


class SceneAngularMomentum(DomainModel):
    body_name: StrictStr = Field(min_length=1)


class SceneSensors(DomainModel):
    feet_contact: SceneFeetContact | None = None
    self_collision: SceneSelfCollision | None = None
    foot_height: SceneFootHeight | None = None
    angular_momentum: SceneAngularMomentum | None = None


_Condim = Literal[1, 3, 4, 6]


def _condim_is_int(value: Any) -> Any:
    if value is not None and type(value) is not int:
        raise ValueError("condim must be an integer")
    return value


class SceneCollisionOverride(DomainModel):
    geom_names: list[StrictStr] = Field(min_length=1, max_length=64)
    contype: StrictInt | None = Field(None, ge=0, le=2**30)
    conaffinity: StrictInt | None = Field(None, ge=0, le=2**30)
    condim: _Condim | None = None
    priority: StrictInt | None = Field(None, ge=0, le=1000)
    friction: list[Annotated[StrictFloat, Field(ge=0, le=100)]] | None = Field(
        None, min_length=1, max_length=3
    )

    @field_validator("geom_names")
    @classmethod
    def _names(cls, value: list[str]) -> list[str]:
        return _name_list(value, regex=True)

    @field_validator("condim", mode="before")
    @classmethod
    def _condim(cls, value: Any) -> Any:
        return _condim_is_int(value)


class SceneCollisions(SceneCollisionOverride):
    """Robot collision geoms (mjlab CollisionCfg). ``overrides``: first match wins."""

    contype: StrictInt = Field(1, ge=0, le=2**30)
    conaffinity: StrictInt = Field(1, ge=0, le=2**30)
    condim: _Condim = 3
    priority: StrictInt = Field(0, ge=0, le=1000)
    disable_other_geoms: StrictBool = True
    overrides: list[SceneCollisionOverride] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def _distinct_override_patterns(self) -> SceneCollisions:
        patterns = [p for item in self.overrides for p in item.geom_names]
        if len(set(patterns)) != len(patterns):
            raise ValueError("a geom_names pattern may appear in only one override")
        return self


class SceneSolver(DomainModel):
    iterations: StrictInt | None = Field(None, ge=1, le=1000)
    ls_iterations: StrictInt | None = Field(None, ge=1, le=1000)
    ccd_iterations: StrictInt | None = Field(None, ge=1, le=1000)
    impratio: StrictFloat | None = Field(None, gt=0, le=1000)
    integrator: Literal["euler", "implicitfast"] | None = None
    cone: Literal["pyramidal", "elliptic"] | None = None
    solver: Literal["newton", "cg"] | None = None
    nconmax: StrictInt | None = Field(None, ge=1, le=4096)
    njmax: StrictInt | None = Field(None, ge=1, le=16384)
    contact_sensor_maxmatch: StrictInt | None = Field(None, ge=1, le=4096)


OPTIONAL_SCENE_SECTIONS = (
    "actuator_models",
    "terrain",
    "sensors",
    "collisions",
    "solver",
    "soft_joint_pos_limit_factor",
)


def _matches(patterns: list[str], name: str) -> bool:
    return any(re.match(pattern, name) for pattern in patterns)


def _touches_terrain(col: SceneCollisions, name: str) -> bool:
    """Effective contype/conaffinity bit 1 (the terrain's) for a geom in the base set."""

    def value(key: str) -> int:
        for item in col.overrides:
            if getattr(item, key) is not None and _matches(item.geom_names, name):
                return getattr(item, key)
        return getattr(col, key)

    return bool((value("contype") | value("conaffinity")) & 1)


def check_scene_collision_geoms(scene: TaskScene, geoms: dict[str, bool]) -> tuple[str, str] | None:
    """``(target, message)`` if the scene's collision setup breaks on a model, else None.

    ``geoms`` maps each named model geom to whether it collides in the MJCF. The engine
    applies the same rules (translate_checks.check_collision_geoms).
    """
    col = scene.collisions
    feet = scene.sensors.feet_contact if scene.sensors else None
    base: list[str] = []
    if col is not None:
        base = [name for name in geoms if _matches(col.geom_names, name)]
        for pattern in col.geom_names:
            if not any(re.match(pattern, name) for name in geoms):
                return "scene.collisions.geom_names", f"pattern {pattern!r} matches no geom"
        if not any(geoms[name] for name in base):
            return "scene.collisions.geom_names", "patterns match only non-collision geoms"
        for idx, item in enumerate(col.overrides):
            for pattern in item.geom_names:
                if not any(re.match(pattern, name) for name in base):
                    return (
                        f"scene.collisions.overrides.{idx}.geom_names",
                        f"pattern {pattern!r} matches no geom selected by collisions.geom_names",
                    )
        if col.disable_other_geoms and not any(_touches_terrain(col, name) for name in base):
            return "scene.collisions", "no robot geom can touch the terrain"
    for name in feet.geom_names if feet else []:
        if name not in geoms:
            collides = False
        elif col is not None and name in base:
            collides = _touches_terrain(col, name)
        else:
            collides = geoms[name] and not (col is not None and col.disable_other_geoms)
        if not collides:
            return "scene.sensors.feet_contact.geom_names", f"geom {name!r} is missing or does not collide"
    return None


class TaskScene(DomainModel):
    ground: SceneGround = Field(default_factory=SceneGround)
    robot_init: SceneRobotInit = Field(default_factory=SceneRobotInit)
    obstacles: list[SceneBoxObstacle] = Field(default_factory=list)
    target: SceneTarget | None = None
    reset: SceneReset = Field(default_factory=SceneReset)
    physics: ScenePhysics = Field(default_factory=ScenePhysics)
    randomization: SceneRandomization = Field(default_factory=SceneRandomization)
    actuator_models: list[SceneActuatorModel] | None = None
    terrain: SceneTerrain | None = None
    sensors: SceneSensors | None = None
    collisions: SceneCollisions | None = None
    solver: SceneSolver | None = None
    soft_joint_pos_limit_factor: StrictFloat | None = Field(None, gt=0, le=1.0)

    @model_validator(mode="after")
    def _collisions_leave_contacts(self) -> TaskScene:
        # What the scene alone decides; model-dependent rules are in check_scene_collision_geoms.
        col = self.collisions
        if col is None:
            return self
        if col.disable_other_geoms and not (
            col.contype or col.conaffinity or any(o.contype or o.conaffinity for o in col.overrides)
        ):
            raise ValueError("collisions disables every robot geom")
        feet = self.sensors.feet_contact if self.sensors else None
        for name in feet.geom_names if feet else []:
            if _matches(col.geom_names, name):
                if not _touches_terrain(col, name):
                    raise ValueError(f"collisions leave feet_contact geom {name!r} without terrain contact")
            elif col.disable_other_geoms:
                raise ValueError(f"collisions disables feet_contact geom {name!r}")
        return self

    @field_validator("obstacles")
    @classmethod
    def _limit_obstacles(cls, value: list[SceneBoxObstacle]) -> list[SceneBoxObstacle]:
        if len(value) > MAX_BOX_OBSTACLES:
            raise ValueError(f"at most {MAX_BOX_OBSTACLES} box obstacles are allowed")
        names = [item.name for item in value]
        if len(names) != len(set(names)):
            raise ValueError("obstacle names must be unique")
        return value

    @field_validator("actuator_models")
    @classmethod
    def _validate_actuator_models_list(
        cls, value: list[SceneActuatorModel] | None
    ) -> list[SceneActuatorModel] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("actuator_models must be null or a non-empty list")
        names = [item.name for item in value]
        if len(names) != len(set(names)):
            raise ValueError("actuator_models names must be unique")
        for item in value:
            problem = check_supply_fields(item.model_dump(), model_count=len(value))
            if problem is not None:
                raise ValueError(problem[1])
        return value

    @model_serializer(mode="wrap")
    def _omit_unset_optional_sections(self, handler: SerializerFunctionWrapHandler) -> Any:
        # Optional sections added after v0.2 are omitted when unset, so legacy scenes
        # serialize (API payloads and content hashes) exactly as before.
        data = handler(self)
        if isinstance(data, dict):
            for key in OPTIONAL_SCENE_SECTIONS:
                if data.get(key) is None:
                    data.pop(key, None)
        return data


def default_task_scene() -> TaskScene:
    """Ground plane + default robot root pose (model joint defaults remain empty)."""
    return TaskScene()


def scene_to_hash_dict(scene: TaskScene) -> dict:
    return scene.model_dump(mode="json")
