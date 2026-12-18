"""Structured task-environment scene for TaskRevision (PET-54).

Scene is immutable task content (hashed with MDP sections). Robot mass/damping
remain ModelRevision ParameterOverrides — never scene fields.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, ValidationInfo, field_validator, model_validator

from orbit_backend.domain import DomainModel

MAX_BOX_OBSTACLES = 8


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


class TaskScene(DomainModel):
    ground: SceneGround = Field(default_factory=SceneGround)
    robot_init: SceneRobotInit = Field(default_factory=SceneRobotInit)
    obstacles: list[SceneBoxObstacle] = Field(default_factory=list)
    target: SceneTarget | None = None
    reset: SceneReset = Field(default_factory=SceneReset)
    physics: ScenePhysics = Field(default_factory=ScenePhysics)
    randomization: SceneRandomization = Field(default_factory=SceneRandomization)

    @field_validator("obstacles")
    @classmethod
    def _limit_obstacles(cls, value: list[SceneBoxObstacle]) -> list[SceneBoxObstacle]:
        if len(value) > MAX_BOX_OBSTACLES:
            raise ValueError(f"at most {MAX_BOX_OBSTACLES} box obstacles are allowed")
        names = [item.name for item in value]
        if len(names) != len(set(names)):
            raise ValueError("obstacle names must be unique")
        return value


def default_task_scene() -> TaskScene:
    """Ground plane + default robot root pose (model joint defaults remain empty)."""
    return TaskScene()


def scene_to_hash_dict(scene: TaskScene) -> dict:
    return scene.model_dump(mode="json")
