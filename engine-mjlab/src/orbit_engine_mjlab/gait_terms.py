"""mjlab rewards and terminations for velocity gait tasks (ORW-81).

Terms mjlab 1.3.0 already ships are reused unchanged. The rest follow the formulas in
``docs/architecture/hd1910-teacher-parity-spec.md`` section 3. All names come from the task.

``command_joint_pos_tracking``, ``command_joint_bias`` and ``robot_state_is_nan`` are ported from
the Apache-2.0 training code of Replica (upstream ``pollen-robotics/microduck_rl``), modified to
take explicit joint names and to reset per env.
Source, license and changes: ``third_party/microduck-replica/``.
"""

from __future__ import annotations

from typing import Any

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp import joint_pos_limits
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp import (
    angular_momentum_penalty,
    body_angular_velocity_penalty,
    feet_air_time,
    feet_clearance,
    feet_slip,
    feet_swing_height,
    self_collision_cost,
    upright,
    variable_posture,
)

_ROBOT = SceneEntityCfg("robot")


def _command_error(env: Any, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """``q - q0 - cmd`` over the selected joints; command elements follow the joint order."""
    asset: Entity = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    command = env.command_manager.get_command(command_name)
    return asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids] - command


def command_joint_pos_tracking(
    env: Any, command_name: str, std: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Mean over joints of ``exp(-(err / std)^2)``."""
    return torch.exp(-((_command_error(env, command_name, asset_cfg) / std) ** 2)).mean(dim=-1)


def _smoothstep(t: torch.Tensor) -> torch.Tensor:
    t = t.clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class command_joint_bias:
    """``mean |EMA(q - q0 - cmd)|``: cost of the sustained tracking error.

    With ``gate_height_low`` set, root height above the env origin and root tilt gate both the
    error fed to the EMA and the output.
    """

    def __init__(self, cfg: RewardTermCfg, env: Any) -> None:
        num_joints = len(cfg.params["joint_order"])
        self._ema = torch.zeros((env.num_envs, num_joints), device=env.device)

    def reset(self, env_ids: Any = None) -> None:
        self._ema[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(
        self,
        env: Any,
        command_name: str,
        joint_order: tuple[str, ...],
        tau_s: float = 1.0,
        gate_height_low: float | None = None,
        gate_height_high: float = 0.11,
        gate_tilt_full_deg: float = 20.0,
        gate_tilt_zero_deg: float = 45.0,
        asset_cfg: SceneEntityCfg = _ROBOT,
    ) -> torch.Tensor:
        del joint_order  # sizes the EMA at construction
        err = _command_error(env, command_name, asset_cfg)
        gate = None
        if gate_height_low is not None:
            data = env.scene[asset_cfg.name].data
            z = torch.nan_to_num(data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2], nan=0.0)
            gate = _smoothstep((z - gate_height_low) / max(gate_height_high - gate_height_low, 1e-6))
            quat = data.root_link_quat_w
            cos_tilt = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
            tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
            gate = gate * _smoothstep(
                (gate_tilt_zero_deg - tilt_deg) / max(gate_tilt_zero_deg - gate_tilt_full_deg, 1e-6)
            )
            err = err * gate.unsqueeze(-1)

        self._ema[env.episode_length_buf <= 1] = 0.0
        alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-6))
        self._ema = (1.0 - alpha) * self._ema + alpha * err
        out = self._ema.abs().mean(dim=-1)
        return out if gate is None else out * gate


class feet_swing_height_resettable(feet_swing_height):
    """mjlab ``feet_swing_height`` with the swing peak cleared on episode reset.

    mjlab 1.3.0 (and so Replica) carries the peak of an unfinished swing into the next episode.
    """

    def reset(self, env_ids: Any = None) -> None:
        self.peak_heights[slice(None) if env_ids is None else env_ids] = 0.0


def robot_state_is_nan(
    env: Any, sensor_names: tuple[str, ...] = (), asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """Non-finite joint state, root state or listed contact-sensor force."""
    data = env.scene[asset_cfg.name].data
    bad = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for values in (
        data.joint_pos,
        data.joint_vel,
        data.root_link_pos_w,
        data.root_link_quat_w,
        data.root_link_lin_vel_w,
        data.root_link_ang_vel_w,
        *(env.scene[name].data.force for name in sensor_names),
    ):
        bad |= ~torch.isfinite(values).flatten(start_dim=1).all(dim=1)
    return bad


__all__ = [
    "angular_momentum_penalty",
    "body_angular_velocity_penalty",
    "command_joint_bias",
    "command_joint_pos_tracking",
    "feet_air_time",
    "feet_clearance",
    "feet_slip",
    "feet_swing_height_resettable",
    "joint_pos_limits",
    "robot_state_is_nan",
    "self_collision_cost",
    "upright",
    "variable_posture",
]
