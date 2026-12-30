"""mjlab MDP terms for multi-pose recovery training (ORW-59).

Events: ``reset_pose_mixture``, ``push_root_velocity``. Curriculum: ``event_param_curriculum``.
Rewards: ``orientation_progress``, ``height_progress``, ``upward_velocity`` and the state
condition rewards. All behaviour is configured through the task; nothing here is robot specific.

Reset-time state in mjlab
-------------------------
``ManagerBasedRlEnv._reset_idx`` runs curriculum compute, entity reset, reset events, then the
manager resets (observation, action, reward, ..., event), and only afterwards
``scene.write_data_to_sim()`` and ``sim.forward()``. Derived body quantities (``xpos``/``xquat``)
are therefore stale inside any reset hook. History based rewards must not sample them there.
Instead ``reset(env_ids)`` only marks the reset envs as *pending*; the first reward call after
the reset re-seeds the history from the current state and returns exactly 0 for those envs, so
no cross-episode spike is possible for any order, subset or repetition of resets. Several resets
may also happen before the next step (auto reset plus manual ``reset``); marking is idempotent.
If a term is skipped by the reward manager (zero weight) its history is invalidated for all envs.

State condition rewards (``state_condition_penalty`` / ``recovery_success_bonus``) follow the same
rule: the first evaluation after a reset returns exactly 0 for the reset envs and only seeds their
state, and a hold counter starts counting at the first evaluation after that seeding one.
``recovery_success_bonus`` with ``mode="once"`` pays for a *recovery*: the condition must have been
observed false (at the seeding evaluation or later) after the reset before it can fire, so an env
that spawns already satisfying the condition earns nothing until it leaves and re-enters it.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp import push_by_setting_velocity
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_from_euler_xyz, quat_mul

from orbit_engine_mjlab.recovery_checks import CurriculumStage, evaluate_event_curriculum

_ROBOT_ENTITY = "robot"


def env_id_mask(num_envs: int, env_ids: Any, device: str | torch.device) -> torch.Tensor:
    """Boolean ``[num_envs]`` mask for any PyTorch index expression.

    ``None``, slices, ints (also negative), lists, int tensors and bool masks all use the exact
    semantics of ``tensor[env_ids] = True``, instead of a hand rolled conversion.
    """
    mask = torch.zeros(num_envs, dtype=torch.bool, device=device)
    if env_ids is None:
        mask[:] = True
    else:
        if isinstance(env_ids, torch.Tensor) and env_ids.device != mask.device:
            env_ids = env_ids.to(mask.device)
        if isinstance(env_ids, torch.Tensor) and env_ids.dtype == torch.bool and env_ids.shape == mask.shape:
            mask |= env_ids  # bool mask: no boolean-mask indexing (it needs a host sync)
        elif (
            isinstance(env_ids, torch.Tensor)
            and env_ids.dtype in (torch.int32, torch.int64)
            and env_ids.ndim == 1
        ):
            ids = env_ids.to(torch.int64)
            mask.scatter_(0, torch.where(ids < 0, ids + num_envs, ids), True)  # no host sync
        else:
            mask[env_ids] = True  # ints / lists / slices: PyTorch indexing semantics
    return mask


def resolve_env_ids(env: Any, env_ids: Any) -> torch.Tensor:
    """Env indices (int64) selected by ``env_ids`` without a host sync for the common cases.

    mjlab passes int index tensors (``None`` / slices on full resets), which are used directly
    (negative ids wrapped) and may contain duplicates when a caller passes them: consumers must be
    duplicate-safe (``reset_pose_mixture`` draws per env then gathers). Lists, ints and bool masks
    go through ``env_id_mask`` (sorted, unique).
    """
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    if isinstance(env_ids, torch.Tensor) and env_ids.dtype in (torch.int32, torch.int64) and env_ids.ndim == 1:
        ids = env_ids.to(device=env.device, dtype=torch.int64)
        return torch.where(ids < 0, ids + env.num_envs, ids)
    return env_id_mask(env.num_envs, env_ids, env.device).nonzero(as_tuple=False).flatten()


def _f32_bound(value: float) -> float:
    """Clamp a Python float into the finite float32 range so tensor clamps never overflow."""
    return max(min(float(value), _F32_MAX), -_F32_MAX)


_F32_MAX = 3.0e38


def _body_slice(tensor: torch.Tensor, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """The single target body slice ``[num_envs, ...]`` of a ``[num_envs, num_bodies, ...]`` tensor.

    A resolved ``body_ids`` list is indexed with a Python int (a list index would build a device
    tensor from host data on every call, a host sync).
    """
    ids = asset_cfg.body_ids
    if isinstance(ids, list):
        if len(ids) != 1:
            raise ValueError(f"Expected exactly 1 body for {asset_cfg.body_names!r}, got {len(ids)}")
        return tensor[:, ids[0]]
    selected = tensor[:, ids]
    if selected.ndim == tensor.ndim:
        if selected.shape[1] != 1:
            raise ValueError(f"Expected exactly 1 body for {asset_cfg.body_names!r}, got {selected.shape[1]}")
        return selected.squeeze(1)
    return selected


def _upright_cos(env: Any, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """``cos(theta)`` between the body's up axis and world up: ``-projected_gravity_z``."""
    asset: Entity = env.scene[asset_cfg.name]
    quat_w = _body_slice(asset.data.body_link_quat_w, asset_cfg)
    return -quat_apply_inverse(quat_w, asset.data.gravity_vec_w)[:, 2]


def _height(env: Any, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Body world z minus the env origin z (the local ground reference of that env)."""
    asset: Entity = env.scene[asset_cfg.name]
    pos_w = _body_slice(asset.data.body_link_pos_w, asset_cfg)
    return pos_w[:, 2] - env.scene.env_origins[:, 2]


# --------------------------------------------------------------------------------------- events


class reset_pose_mixture:
    """Sample one pose mode per env and write root pose/velocity and joint positions.

    Modes are drawn independently per env from the categorical distribution given by the
    current mode weights (inverse CDF on ``torch.rand``, so seeded runs are reproducible and
    zero-weight modes are never drawn). Root positions are relative to ``env_origins``.
    Joint positions are ``default + offset + U(-noise, noise) + N(0, noise_std)``, clamped to the
    soft limits unless ``clamp_joint_positions`` is false, and
    all joint velocities are zero. Orientation noise is a world-frame rotation applied on top
    of the mode orientation.

    Random numbers are drawn per *env* (``[num_envs, ...]``) and then gathered by ``env_ids``, so
    an env id that appears twice in ``env_ids`` gets identical values for both writes and the
    result is deterministic. Everything runs without a host sync after the first call (which
    builds the per-mode tables).
    """

    def __init__(self, cfg: EventTermCfg, env: Any) -> None:
        self._num_envs = env.num_envs
        self._device = env.device
        self._specs = tuple(cfg.params["modes"])
        self.mode_names: tuple[str, ...] = tuple(spec.name for spec in self._specs)
        # Preallocated device buffer: curriculum updates ``copy_`` into it (see set_mode_weights).
        self._weights = torch.tensor(
            [spec.weight for spec in self._specs], dtype=torch.float64, device=self._device
        )
        self._last_positive = max(i for i, spec in enumerate(self._specs) if spec.weight > 0.0)
        self._built = False
        self.last_mode_ids = torch.full((env.num_envs,), -1, dtype=torch.long, device=self._device)
        self._clamp = bool(cfg.params.get("clamp_joint_positions", True))
        # Gaussian noise draws from the RNG only when a mode asks for it, so other tasks keep
        # their random stream.
        self._has_noise_std = any(spec.joint_noise_std > 0.0 for spec in self._specs)

    # -- curriculum hook -------------------------------------------------------------------

    def set_mode_weights(self, weights: tuple[float, ...] | list[float]) -> None:
        if len(weights) != len(self._specs):
            raise ValueError(f"expected {len(self._specs)} mode weights, got {len(weights)}")
        values = [float(w) for w in weights]  # host values: validated without any device sync
        if not all(math.isfinite(w) and w >= 0.0 for w in values) or not sum(values) > 0.0:
            raise ValueError(f"invalid mode weights: {list(weights)}")
        host = torch.tensor(values, dtype=torch.float64)
        if self._weights.is_cuda:
            # pinned source + non_blocking copy into the preallocated buffer: no host sync. The caching
            # host allocator keeps the pinned block alive until the copy has completed.
            self._weights.copy_(host.pin_memory(), non_blocking=True)
        else:
            self._weights.copy_(host)
        self._last_positive = max(i for i, w in enumerate(values) if w > 0.0)

    @property
    def mode_weights(self) -> torch.Tensor:
        return self._weights.clone()

    # -- internals -------------------------------------------------------------------------

    def _build(self, asset: Entity) -> None:
        if asset.is_fixed_base:
            raise ValueError("reset_pose_mixture requires a floating-base entity")
        dev = self._device
        nan = float("nan")
        joint_index = {name: i for i, name in enumerate(asset.joint_names)}
        num_joints = len(joint_index)
        pos, quat, has_quat = [], [], []
        pos_noise, ori_noise, lin_lo, lin_hi, ang_lo, ang_hi = [], [], [], [], [], []
        offsets, joint_noise, joint_noise_std = [], [], []
        for spec in self._specs:
            pos.append([nan if v is None else v for v in spec.position])
            has_quat.append(spec.quat is not None)
            quat.append(list(spec.quat) if spec.quat is not None else [1.0, 0.0, 0.0, 0.0])
            pos_noise.append(list(spec.position_noise))
            ori_noise.append(list(spec.orientation_noise))
            lin_lo.append([r[0] for r in spec.lin_vel_range])
            lin_hi.append([r[1] for r in spec.lin_vel_range])
            ang_lo.append([r[0] for r in spec.ang_vel_range])
            ang_hi.append([r[1] for r in spec.ang_vel_range])
            row = [0.0] * num_joints
            for name, value in spec.joint_offsets:
                if name not in joint_index:
                    raise ValueError(f"reset_pose_mixture joint {name!r} is not a scalar joint of the robot")
                row[joint_index[name]] = value
            offsets.append(row)
            joint_noise.append(spec.joint_noise)
            joint_noise_std.append(spec.joint_noise_std)

        def f32(data: Any) -> torch.Tensor:
            return torch.tensor(data, dtype=torch.float32, device=dev)

        self._pos, self._quat = f32(pos), f32(quat)
        self._has_quat = torch.tensor(has_quat, dtype=torch.bool, device=dev)
        self._pos_noise, self._ori_noise = f32(pos_noise), f32(ori_noise)
        self._lin_lo, self._lin_hi = f32(lin_lo), f32(lin_hi)
        self._ang_lo, self._ang_hi = f32(ang_lo), f32(ang_hi)
        self._offsets = f32(offsets).reshape(len(self._specs), num_joints)
        self._joint_noise = f32(joint_noise)
        self._joint_noise_std = f32(joint_noise_std)
        self._built = True

    def _sample_modes(self, n: int) -> torch.Tensor:
        """Mode index for each of ``n`` envs (inverse CDF; zero-weight modes are never drawn)."""
        weights = self._weights
        cdf = torch.cumsum(weights / weights.sum(), dim=0)
        cdf[self._last_positive :] = 1.0
        u = torch.rand(n, device=self._device, dtype=torch.float64)
        return torch.searchsorted(cdf, u, right=True).clamp_(max=len(self._specs) - 1)

    def __call__(
        self,
        env: Any,
        env_ids: Any,
        modes: Any,
        asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
        clamp_joint_positions: bool = True,
    ) -> None:
        del modes, clamp_joint_positions  # captured at construction; the curriculum changes weights
        ids = resolve_env_ids(env, env_ids)
        n = int(ids.numel())
        if n == 0:
            return
        asset: Entity = env.scene[asset_cfg.name]
        if not self._built:
            self._build(asset)
        dev = self._device
        total = self._num_envs
        idx = self._sample_modes(total)[ids]

        def uni(width: int) -> torch.Tensor:
            """``[n, width]`` U(0, 1) drawn per env and gathered by ``ids`` (duplicate-safe)."""
            return torch.rand((total, width), device=dev, dtype=torch.float32)[ids]

        def sym(width: int) -> torch.Tensor:
            return uni(width) * 2.0 - 1.0

        default_root = asset.data.default_root_state
        assert default_root is not None
        default_root = default_root[ids]
        mode_pos = self._pos[idx]
        pos = torch.where(torch.isnan(mode_pos), default_root[:, 0:3], mode_pos)
        pos = pos + sym(3) * self._pos_noise[idx] + env.scene.env_origins[ids]
        mode_quat = torch.where(self._has_quat[idx].unsqueeze(1), self._quat[idx], default_root[:, 3:7])
        rpy = sym(3) * self._ori_noise[idx]
        quat = quat_mul(quat_from_euler_xyz(rpy[:, 0], rpy[:, 1], rpy[:, 2]), mode_quat)
        lin = self._lin_lo[idx] + uni(3) * (self._lin_hi[idx] - self._lin_lo[idx])
        ang = self._ang_lo[idx] + uni(3) * (self._ang_hi[idx] - self._ang_lo[idx])
        asset.write_root_link_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=ids)
        asset.write_root_link_velocity_to_sim(torch.cat([lin, ang], dim=-1), env_ids=ids)

        if self._offsets.shape[1] > 0:
            default_pos = asset.data.default_joint_pos
            default_vel = asset.data.default_joint_vel
            limits = asset.data.soft_joint_pos_limits
            assert default_pos is not None and default_vel is not None and limits is not None
            joint_pos = default_pos[ids] + self._offsets[idx]
            joint_pos = joint_pos + sym(joint_pos.shape[1]) * self._joint_noise[idx].unsqueeze(1)
            if self._has_noise_std:
                gauss = torch.randn((total, joint_pos.shape[1]), device=dev, dtype=torch.float32)[ids]
                joint_pos = joint_pos + gauss * self._joint_noise_std[idx].unsqueeze(1)
            if self._clamp:
                lim = limits[ids]
                joint_pos = torch.maximum(torch.minimum(joint_pos, lim[..., 1]), lim[..., 0])
            asset.write_joint_state_to_sim(joint_pos, default_vel[ids].clone(), env_ids=ids)
        self.last_mode_ids[ids] = idx


class push_root_velocity:
    """Interval event: add a random world-frame velocity pulse to the root body.

    Wraps ``mjlab.envs.mdp.push_by_setting_velocity``. ``velocity_scale`` multiplies every axis
    range and is the knob driven by ``event_param_curriculum``. It is a class term so mjlab
    resamples the per-env interval timer on every episode reset.
    """

    def __init__(self, cfg: EventTermCfg, env: Any) -> None:
        del cfg, env
        self.velocity_scale = 1.0

    def reset(self, env_ids: Any = None) -> None:
        del env_ids

    def __call__(
        self,
        env: Any,
        env_ids: Any,
        velocity_range: dict[str, tuple[float, float]],
        asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
    ) -> None:
        ids = resolve_env_ids(env, env_ids)
        if ids.numel() == 0:
            return
        scale = float(self.velocity_scale)
        scaled = {axis: (low * scale, high * scale) for axis, (low, high) in velocity_range.items()}
        push_by_setting_velocity(env, ids, scaled, asset_cfg)


# ----------------------------------------------------------------------------------- curriculum


class event_param_curriculum:
    """Drive event parameters from the training step counter.

    Supported parameters: ``mode_weights`` / ``velocity_scale`` / ``range`` and the
    ``actuator_dynamics_randomize`` ranges ``kp_scale_range`` / ``friction_scale_range``.
    mjlab computes curriculum terms at the start of every ``_reset_idx``, before reset events,
    so the value used by a reset is always the one for the current step.
    """

    def __init__(self, cfg: Any, env: Any) -> None:
        params = cfg.params
        self._term_cfg = env.event_manager.get_term_cfg(params["target_event"])
        self._target = self._term_cfg.func
        parameter = params["parameter"]
        if parameter == "mode_weights" and not hasattr(self._target, "set_mode_weights"):
            raise ValueError(f"event {params['target_event']!r} does not support parameter {parameter!r}")
        if parameter == "velocity_scale" and not hasattr(self._target, "velocity_scale"):
            raise ValueError(f"event {params['target_event']!r} does not support parameter {parameter!r}")
        self._apply(
            int(env.common_step_counter),
            parameter,
            params["interpolation"],
            params["stages"],
            params["mode_names"],
            params["boundary"],
        )

    def _apply(
        self,
        step: int,
        parameter: str,
        interpolation: str,
        stages: tuple[CurriculumStage, ...],
        mode_names: tuple[str, ...],
        boundary: str,
    ) -> Any:
        value = evaluate_event_curriculum(stages, interpolation, step, boundary)
        if parameter == "mode_weights":
            assert isinstance(value, tuple)
            self._target.set_mode_weights(value)
            return {name: float(w) for name, w in zip(mode_names, value, strict=True)}
        if parameter in ("kp_scale_range", "friction_scale_range"):
            assert isinstance(value, tuple)
            low, high = float(value[0]), float(value[1])
            self._term_cfg.params[parameter] = (low, high)
            return low
        assert not isinstance(value, tuple)
        if parameter == "range":
            self._term_cfg.params["ranges"] = (-float(value), float(value))
            return float(value)
        self._target.velocity_scale = float(value)
        return float(value)

    def __call__(
        self,
        env: Any,
        env_ids: Any,
        target_event: str,
        parameter: str,
        interpolation: str,
        stages: tuple[CurriculumStage, ...],
        mode_names: tuple[str, ...],
        boundary: str,
    ) -> Any:
        del env_ids, target_event
        return self._apply(
            int(env.common_step_counter), parameter, interpolation, stages, mode_names, boundary
        )


# ------------------------------------------------------------------------------------- rewards


class _StatefulReward:
    """Per-env history with exact reset semantics (see module docstring)."""

    def __init__(self, cfg: RewardTermCfg, env: Any) -> None:
        del cfg
        self._num_envs = env.num_envs
        self._device = env.device
        self._pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self._last_step: int | None = None

    def reset(self, env_ids: Any = None) -> None:
        mask = env_id_mask(self._num_envs, env_ids, self._device)
        self._pending |= mask
        self._on_reset(mask)

    def _on_reset(self, mask: torch.Tensor) -> None:
        del mask

    def _begin(self, env: Any) -> torch.Tensor:
        step = int(env.common_step_counter)
        if self._last_step is not None and step - self._last_step not in (0, 1):
            self._pending[:] = True  # steps were skipped (e.g. zero weight): history is stale
            self._on_reset(torch.ones(self._num_envs, dtype=torch.bool, device=self._device))
        self._last_step = step
        return self._pending.clone()

    def _end(self) -> None:
        self._pending[:] = False


class _PotentialProgress(_StatefulReward):
    def __init__(self, cfg: RewardTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        self._prev = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)

    def _progress(
        self,
        env: Any,
        potential: torch.Tensor,
        *,
        gate_below: float | None,
        max_delta: float | None,
    ) -> torch.Tensor:
        pending = self._begin(env)
        delta = potential - self._prev
        if gate_below is not None:
            delta = torch.where(self._prev < gate_below, delta, torch.zeros_like(delta))
        if max_delta is not None:
            bound = _f32_bound(max_delta)
            delta = delta.clamp(-bound, bound)
        delta = torch.where(pending, torch.zeros_like(delta), delta)
        self._prev = potential.detach().clone()
        self._end()
        return delta


class orientation_progress(_PotentialProgress):
    """``cos(theta)_t - cos(theta)_{t-1}``; gated on the previous ``cos(theta)`` and clipped."""

    def __call__(
        self,
        env: Any,
        asset_cfg: SceneEntityCfg,
        active_below_upright: float | None = None,
        max_delta: float | None = None,
    ) -> torch.Tensor:
        return self._progress(
            env,
            _upright_cos(env, asset_cfg),
            gate_below=active_below_upright,
            max_delta=max_delta,
        )


class height_progress(_PotentialProgress):
    """Progress of ``clamp(height, min_height, target_height)``; height is above the env origin."""

    def __call__(
        self,
        env: Any,
        asset_cfg: SceneEntityCfg,
        target_height: float,
        min_height: float | None = None,
        max_delta: float | None = None,
    ) -> torch.Tensor:
        potential = _height(env, asset_cfg).clamp(max=_f32_bound(target_height))
        if min_height is not None:
            potential = potential.clamp(min=_f32_bound(min_height))
        return self._progress(env, potential, gate_below=None, max_delta=max_delta)


def upward_velocity(
    env: Any,
    asset_cfg: SceneEntityCfg,
    max_height: float | None = None,
    min_tilt_rad: float | None = None,
    max_velocity: float | None = None,
) -> torch.Tensor:
    """Positive world-z velocity of the body while low (``< max_height``) or tilted (``> min_tilt_rad``).

    With both gates unset the reward is always active; with one set, only that gate counts.
    """
    asset: Entity = env.scene[asset_cfg.name]
    vz = _body_slice(asset.data.body_link_lin_vel_w, asset_cfg)[:, 2]
    active = torch.zeros_like(vz, dtype=torch.bool)
    if max_height is None and min_tilt_rad is None:
        active[:] = True
    if max_height is not None:
        active |= _height(env, asset_cfg) < _f32_bound(max_height)
    if min_tilt_rad is not None:
        active |= torch.acos(_upright_cos(env, asset_cfg).clamp(-1.0, 1.0)) > min_tilt_rad
    reward = vz.clamp(min=0.0)
    if max_velocity is not None:
        reward = reward.clamp(max=_f32_bound(max_velocity))
    return torch.where(active, reward, torch.zeros_like(reward))


class state_condition(_StatefulReward):
    """Indicator of a state condition held for ``hold_steps`` consecutive steps.

    * The first evaluation after a reset returns exactly 0 and only seeds the state: the hold
      counter restarts at 0 and starts counting on the next evaluation.
    * ``mode="continuous"`` returns 1.0 on every evaluation after the condition has held for
      ``hold_steps`` consecutive evaluations (penalty use).
    * ``mode="once"`` returns 1.0 at most once per episode, and only for a *recovery*: the
      condition must have been observed false (at the seeding evaluation or later) before it
      can fire. An env that spawns satisfying the condition earns nothing until it leaves the
      condition and meets it again.
    """

    def __init__(self, cfg: RewardTermCfg, env: Any) -> None:
        super().__init__(cfg, env)
        self._count = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        self._awarded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._armed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def _on_reset(self, mask: torch.Tensor) -> None:
        # masked_fill_ (not boolean-mask indexing, which needs a host sync for the nonzero count)
        self._count.masked_fill_(mask, 0)
        self._awarded.masked_fill_(mask, False)
        self._armed.masked_fill_(mask, False)

    def __call__(
        self,
        env: Any,
        asset_cfg: SceneEntityCfg,
        upright_below: float | None = None,
        upright_above: float | None = None,
        height_below: float | None = None,
        height_above: float | None = None,
        hold_steps: int = 1,
        mode: str = "continuous",
    ) -> torch.Tensor:
        pending = self._begin(env)
        held = torch.ones(self._num_envs, dtype=torch.bool, device=self._device)
        if upright_below is not None or upright_above is not None:
            cos = _upright_cos(env, asset_cfg)
            if upright_below is not None:
                held &= cos < upright_below
            if upright_above is not None:
                held &= cos > upright_above
        if height_below is not None or height_above is not None:
            height = _height(env, asset_cfg)
            if height_below is not None:
                held &= height < height_below
            if height_above is not None:
                held &= height > height_above
        self._armed |= ~held
        counted = torch.where(held, self._count + 1, torch.zeros_like(self._count))
        self._count = torch.where(pending, torch.zeros_like(counted), counted)
        active = (self._count >= hold_steps) & ~pending
        if mode == "once":
            reward = active & self._armed & ~self._awarded
            self._awarded |= reward
        else:
            reward = active
        self._end()
        return reward.to(torch.float32)
