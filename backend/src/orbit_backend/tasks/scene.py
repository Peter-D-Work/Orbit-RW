"""Structured task-environment scene for TaskRevision (PET-54).

Scene is immutable task content (hashed with MDP sections). Robot mass/damping
remain ModelRevision ParameterOverrides — never scene fields.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from orbit_backend.domain import DomainModel

MAX_BOX_OBSTACLES = 8
MAX_ACTUATOR_DELAY_STEPS = 16
ACTUATOR_MODEL_KINDS = ("xml", "ideal_pd", "dc_motor", "parametric_servo")
ActuatorModelKind = Literal["xml", "ideal_pd", "dc_motor", "parametric_servo"]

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
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be a finite number")
    if strictly_positive and numeric <= 0.0:
        raise ValueError(f"{field_name} must be > 0")
    if min_value is not None and numeric < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}")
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
    - ``delay_steps``, ``delay_steps_range``: control steps (integer in [0, 16])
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
    torque_speed_curve: list[list[float]] | None = None
    calibration: dict[str, Any] | None = None
    delay_steps: int = 0
    delay_steps_range: list[int] | None = None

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


class TaskScene(DomainModel):
    ground: SceneGround = Field(default_factory=SceneGround)
    robot_init: SceneRobotInit = Field(default_factory=SceneRobotInit)
    obstacles: list[SceneBoxObstacle] = Field(default_factory=list)
    target: SceneTarget | None = None
    reset: SceneReset = Field(default_factory=SceneReset)
    physics: ScenePhysics = Field(default_factory=ScenePhysics)
    randomization: SceneRandomization = Field(default_factory=SceneRandomization)
    actuator_models: list[SceneActuatorModel] | None = None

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
        return value

    @model_serializer(mode="wrap")
    def _omit_unset_optional_sections(self, handler: SerializerFunctionWrapHandler) -> Any:
        # Optional sections added after v0.2 are omitted when unset, so legacy scenes
        # serialize (API payloads and content hashes) exactly as before.
        data = handler(self)
        if isinstance(data, dict) and data.get("actuator_models") is None:
            data.pop("actuator_models", None)
        return data


def default_task_scene() -> TaskScene:
    """Ground plane + default robot root pose (model joint defaults remain empty)."""
    return TaskScene()


def scene_to_hash_dict(scene: TaskScene) -> dict:
    return scene.model_dump(mode="json")
