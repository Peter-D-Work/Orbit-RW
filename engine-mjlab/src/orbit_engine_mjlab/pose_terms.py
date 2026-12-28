"""mjlab rewards for recovery and pose tasks (ORW-82).

Formulas are in ``docs/architecture/hd1910-teacher-parity-spec.md`` section 4. Every term returns
a non-negative value, so penalties take a negative weight. All names come from the task.

Ported from the Apache-2.0 training code of Replica (upstream ``pollen-robotics/microduck_rl``),
modified to take explicit names and to return costs as positive values.
Source, license and changes: ``third_party/microduck-replica/``.
"""

from __future__ import annotations

from typing import Any

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from orbit_engine_mjlab.gait_terms import _smoothstep
from orbit_engine_mjlab.mdp_terms import _body_slice, _height

_ROBOT = SceneEntityCfg("robot")


def _z(env: Any, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Body height above the env origin; NaN from an unstable contact reads as 0."""
    return torch.nan_to_num(_height(env, asset_cfg), nan=0.0)


def _quat(env: Any, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return _body_slice(env.scene[asset_cfg.name].data.body_link_quat_w, asset_cfg)


def _vz(env: Any, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    return torch.nan_to_num(_body_slice(data.body_link_lin_vel_w, asset_cfg)[:, 2], nan=0.0)


def _tilt_sq(quat: torch.Tensor) -> torch.Tensor:
    """``T = 2 (qx^2 + qy^2) = 1 - cos(tilt)``."""
    qx, qy = quat[:, 1], quat[:, 2]
    return 2.0 * (qx * qx + qy * qy)


def _height_gate(z: torch.Tensor, low: float, high: float) -> torch.Tensor:
    return _smoothstep((z - low) / max(high - low, 1e-6))


def _joint_error(
    env: Any, asset_cfg: SceneEntityCfg, target_overrides: tuple[tuple[int, float], ...]
) -> torch.Tensor:
    """``q - target``; the target is the default pose with ``(column, angle)`` overrides."""
    data = env.scene[asset_cfg.name].data
    ids = asset_cfg.joint_ids
    target = data.default_joint_pos[:, ids].clone()
    for column, angle in target_overrides:
        target[:, column] = angle
    return data.joint_pos[:, ids] - target


def joint_target_gaussian(
    env: Any,
    std: float,
    target_overrides: tuple[tuple[int, float], ...] = (),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Mean over joints of ``exp(-(err / std)^2)``."""
    return torch.exp(-((_joint_error(env, asset_cfg, target_overrides) / std) ** 2)).mean(dim=-1)


def joint_target_l1(
    env: Any,
    target_overrides: tuple[tuple[int, float], ...] = (),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Mean over joints of ``|err|``."""
    return _joint_error(env, asset_cfg, target_overrides).abs().mean(dim=-1)


def base_height_gaussian(env: Any, target_height: float, std: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return torch.exp(-(((_z(env, asset_cfg) - target_height) / std) ** 2))


def base_height_l1(env: Any, target_height: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return (_z(env, asset_cfg) - target_height).abs()


class base_vertical_accel_l1:
    """``|d v_z / dt|``, 0 on the first step of an episode.

    As in Replica, the previous velocity is not cleared on reset; the first-step mask hides it.
    """

    def __init__(self, cfg: RewardTermCfg, env: Any) -> None:
        del cfg, env
        self._previous: torch.Tensor | None = None

    def __call__(self, env: Any, asset_cfg: SceneEntityCfg) -> torch.Tensor:
        vz = _vz(env, asset_cfg)
        previous = vz if self._previous is None else self._previous
        accel = (vz - previous) / env.step_dt
        accel = torch.where(env.episode_length_buf <= 1, torch.zeros_like(accel), accel)
        self._previous = vz.detach().clone()
        return accel.abs()


def upright_cos(env: Any, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """``cos(tilt) = 1 - 2 (qx^2 + qy^2)``."""
    return 1.0 - _tilt_sq(_quat(env, asset_cfg))


def upright_cos_gaussian(
    env: Any,
    std: float,
    asset_cfg: SceneEntityCfg,
    gate_height_low: float | None = None,
    gate_height_high: float | None = None,
) -> torch.Tensor:
    """``exp(-(1 - cos(tilt)) / std^2)``, optionally faded in between two root heights.

    Unlike mjlab ``upright``, which uses ``sin^2(tilt)``.
    """
    value = torch.exp(-_tilt_sq(_quat(env, asset_cfg)) / (std * std))
    if gate_height_low is None:
        return value
    return value * _height_gate(_z(env, asset_cfg), gate_height_low, gate_height_high)


def standing_composite(
    env: Any,
    target_height: float,
    height_std: float,
    upright_std: float,
    pose_std: float,
    body_cfg: SceneEntityCfg,
    target_overrides: tuple[tuple[int, float], ...] = (),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """Product of height, upright and pose scores."""
    height = torch.exp(-(((_z(env, body_cfg) - target_height) / height_std) ** 2))
    upright = torch.exp(-_tilt_sq(_quat(env, body_cfg)) / (upright_std * upright_std))
    pose_err_sq = (_joint_error(env, asset_cfg, target_overrides) ** 2).mean(dim=-1)
    return height * upright * torch.exp(-pose_err_sq / (pose_std * pose_std))


def body_pose_command_tracking(
    env: Any,
    command_name: str,
    nominal_height: float,
    z_std: float,
    angle_std: float,
    axis_weights: tuple[float, float, float],
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Weighted mean of height, roll and pitch Gaussians against command elements 2, 3 and 4."""
    command = env.command_manager.get_command(command_name)
    quat = _quat(env, asset_cfg)
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    roll = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    wz, wr, wp = axis_weights
    r_z = torch.exp(-(((_z(env, asset_cfg) - (nominal_height + command[:, 2])) / z_std) ** 2))
    r_r = torch.exp(-(((roll - command[:, 3]) / angle_std) ** 2))
    r_p = torch.exp(-(((pitch - command[:, 4]) / angle_std) ** 2))
    return (wz * r_z + wr * r_r + wp * r_p) / max(wz + wr + wp, 1e-6)


class joint_torque_rate_l2:
    """Sum over all actuators of the squared actuator-force change between control steps.

    The first evaluation returns 0. A reset env takes its force at reset time as the previous one.
    """

    def __init__(self, cfg: RewardTermCfg, env: Any) -> None:
        del cfg, env
        self._previous: torch.Tensor | None = None
        self._asset: Entity | None = None

    def reset(self, env_ids: Any = None) -> None:
        if self._previous is None:
            return
        ids = slice(None) if env_ids is None else env_ids
        self._previous[ids] = self._asset.data.actuator_force[ids]

    def __call__(self, env: Any, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
        self._asset = env.scene[asset_cfg.name]
        force = self._asset.data.actuator_force
        previous = force if self._previous is None else self._previous
        rate = force - previous
        self._previous = force.clone()
        return torch.sum(torch.square(rate), dim=1)


def body_ang_vel_xy_l2_gated(
    env: Any,
    gate_height_low: float,
    gate_height_high: float,
    gate_tilt_full_deg: float,
    gate_tilt_zero_deg: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """World-frame ``wx^2 + wy^2`` of a body, gated on root height and root tilt."""
    data = env.scene[asset_cfg.name].data
    ang_vel = _body_slice(data.body_link_ang_vel_w, asset_cfg)
    cost = torch.sum(torch.square(ang_vel[:, :2]), dim=1)
    z = torch.nan_to_num(data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2], nan=0.0)
    cos_tilt = 1.0 - _tilt_sq(data.root_link_quat_w)
    tilt_deg = torch.rad2deg(torch.acos(cos_tilt.clamp(-1.0, 1.0)))
    tilt_gate = _smoothstep(
        (gate_tilt_zero_deg - tilt_deg) / max(gate_tilt_zero_deg - gate_tilt_full_deg, 1e-6)
    )
    return cost * _height_gate(z, gate_height_low, gate_height_high) * tilt_gate
