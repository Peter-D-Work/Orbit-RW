"""Composable GPU-native physical actuator dynamics pipeline for mjlab.

Pipeline execution order (per actuator group):
    raw_cmd
      -> CommandDelayStage (control-step FIFO delay queue)
      -> BacklashStage (deadband + hysteresis transmission gap)
      -> aux pre_dynamics_stages (orthogonal user hooks)
      -> inner electromechanical actuator (xml | ideal_pd | dc_motor | parametric_servo)
      -> post_dynamics_stages (optional torque-level hook)

All runtime math operates on batched ``(num_envs, num_targets)`` tensors with zero
Python per-environment loops.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import dataclasses
from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any, cast

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch

from mjlab.actuator.actuator import Actuator, ActuatorCfg, ActuatorCmd, CommandField, TransmissionType
from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg
from mjlab.actuator.xml_actuator import XmlActuator, XmlActuatorCfg
from mjlab.utils.mujoco import detect_command_field
from mjlab.utils.spec import create_motor_actuator

from orbit_engine_mjlab.actuator_friction import (
    BAM_M6_FRICTION_SOLIMP,
    BAM_M6_FRICTION_SOLREF,
)
from orbit_engine_mjlab.translate_checks import (
    ActuatorBacklashSpec,
    ActuatorModelSpec,
    MAX_ACTUATOR_BACKLASH_RAD,
    MAX_ACTUATOR_DELAY_PHYSICS_STEPS,
    MAX_ACTUATOR_DELAY_STEPS,
    MAX_ACTUATOR_FRICTION_NM,
    MAX_ACTUATOR_JOINT_DAMPING,
    MAX_ACTUATOR_JOINT_FRICTIONLOSS,
    MAX_ACTUATOR_LOAD_FRICTION_GAIN,
    MAX_ACTUATOR_LOAD_FRICTION_QUAD,
    MAX_ACTUATOR_STRIBECK_ALPHA,
    MAX_ACTUATOR_STRIBECK_VELOCITY,
    MIN_ACTUATOR_STRIBECK_VELOCITY,
)

if TYPE_CHECKING:
    from mjlab.entity import Entity


def _check_finite(value: float, *, name: str, min_value: float | None = None, strictly_positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number (got {value!r})")
    numeric = float(value)
    if strictly_positive and numeric <= 0.0:
        raise ValueError(f"{name} must be > 0.0 (got {numeric})")
    if min_value is not None and numeric < min_value:
        raise ValueError(f"{name} must be >= {min_value} (got {numeric})")


def _resolve_env_ids_tensor(
    num_envs: int,
    device: str | torch.device,
    env_ids: torch.Tensor | slice | None,
) -> torch.Tensor:
    """Resolve any env index expression to a 1-D long tensor of env indices.

    Uses PyTorch tensor indexing on ``arange(num_envs)`` so ints, negative ids,
    slices (with steps/None bounds), lists, long tensors and bool masks all follow
    PyTorch's own indexing semantics.
    """
    indices = torch.arange(num_envs, device=device, dtype=torch.long)
    if env_ids is None:
        return indices
    if isinstance(env_ids, torch.Tensor):
        index: Any = env_ids.to(device=device)
    elif isinstance(env_ids, slice):
        index = env_ids
    else:
        index = torch.as_tensor(env_ids, device=device)
    resolved = indices[index]
    if resolved.dim() == 0:
        resolved = resolved.reshape(1)
    return resolved.to(device=device, dtype=torch.long)


def _install_action_target_hook(entity: Any, callback: Any) -> None:
    """Invoke ``callback(written_cells)`` whenever mjlab writes joint position targets.

    ``written_cells`` is a boolean tensor shaped like
    ``entity._data.joint_pos_target`` marking exactly the (env, joint) cells that the
    entity write touched, computed with the same PyTorch indexing expression the
    entity uses. Action terms write processed policy targets only through
    ``entity.set_joint_position_target(...)`` (called from ``apply_actions`` on every
    physics substep). Wrapping that method gives the actuator pipeline a precise
    signal that real action targets arrived, separate from the zeroed targets that
    mjlab writes during reset.
    """
    hooks = getattr(entity, "_orbit_action_target_hooks", None)
    if hooks is None:
        hooks = []
        setattr(entity, "_orbit_action_target_hooks", hooks)
        original = entity.set_joint_position_target

        def _wrapped(position: Any, joint_ids: Any = None, env_ids: Any = None) -> None:
            env_index = slice(None) if env_ids is None else env_ids
            joint_index = slice(None) if joint_ids is None else joint_ids
            written_cells: torch.Tensor | None = None
            try:
                target_ref = entity._data.joint_pos_target
                written_cells = torch.zeros(
                    target_ref.shape, dtype=torch.bool, device=target_ref.device
                )
                written_cells[env_index, joint_index] = True
            except Exception:
                # Let the entity write raise its own error (or succeed and skip the hook
                # rather than failing with a different exception type).
                written_cells = None
            original(position, joint_ids=joint_ids, env_ids=env_ids)
            if written_cells is not None:
                for hook in list(hooks):
                    try:
                        hook(written_cells)
                    except Exception:
                        # A hook must never turn a successful entity write into an error.
                        continue

        setattr(entity, "set_joint_position_target", _wrapped)
    hooks.append(callback)


def _torch_field_tensor(value: Any) -> torch.Tensor:
    """Return a real ``torch.Tensor`` from a mjlab WarpBridge/TorchArray field."""
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, "_tensor"):
        return value._tensor
    return torch.as_tensor(value)


def _field_stride0(field: Any) -> int | None:
    stride = getattr(field, "stride", None)
    if stride is None:
        return None
    try:
        value = stride(0) if callable(stride) else stride[0]
        return int(value)
    except Exception:
        return None


def _require_per_world_friction_fields(
    frictionloss_field: Any,
    damping_field: Any,
    num_envs: int,
) -> None:
    """Raise unless dof_frictionloss/dof_damping have real per-world storage.

    mjlab's ``TorchArray`` expands a shared ``(1, nv)`` Warp array to
    ``(num_envs, nv)`` with ``stride(0) == 0``, so checking ``shape[0]`` alone can
    never detect an unexpanded field: every world would silently share the last
    env's friction budget. Require a non-zero stride along the world axis when
    there is more than one env (same check as Replica's ``BamActuator``).
    """
    if num_envs <= 1:
        return
    for name, field in (
        ("dof_frictionloss", frictionloss_field),
        ("dof_damping", damping_field),
    ):
        stride0 = _field_stride0(field)
        if stride0 is None or stride0 == 0:
            raise RuntimeError(
                "parametric_servo friction_shape='bam_m6' writes per-env "
                f"{name}, but that model field is not expanded per world "
                f"(shape[0]={getattr(field, 'shape', (None,))[0]}, stride(0)={stride0}); "
                "the translator adds a startup event requiring these fields. "
                "Call sim.expand_model_fields(('dof_frictionloss', 'dof_damping'))."
            )


def extended_friction_budget_torch(
    dq: torch.Tensor,
    motor_torque_prev: torch.Tensor,
    external_torque: torch.Tensor,
    cfg: "ParametricServoActuatorCfg",
) -> tuple[torch.Tensor, float]:
    """Vectorized BAM M6 friction budget; mirrors ``actuator_friction.extended_friction_budget``."""
    def _val(value: float | None) -> float:
        return 0.0 if value is None else float(value)

    if cfg.friction_stribeck_velocity is not None and cfg.friction_stribeck_alpha is not None:
        # Clamp the divisor defensively: tiny float32 values would underflow to 0 and 0/0 -> NaN.
        safe_velocity = max(
            float(cfg.friction_stribeck_velocity), MIN_ACTUATOR_STRIBECK_VELOCITY
        )
        stribeck_coeff = torch.exp(
            -torch.pow(dq.abs() / safe_velocity, float(cfg.friction_stribeck_alpha))
        )
    else:
        stribeck_coeff = torch.zeros_like(dq)

    frictionloss = torch.full_like(dq, float(cfg.friction_coulomb))
    frictionloss = frictionloss + stribeck_coeff * _val(cfg.friction_stribeck)

    gearbox_torque = (
        external_torque * _val(cfg.load_friction_external)
        - motor_torque_prev * _val(cfg.load_friction_motor)
    ).abs()
    frictionloss = frictionloss + gearbox_torque

    gearbox_torque_stribeck = (
        external_torque * _val(cfg.load_friction_external_stribeck)
        - motor_torque_prev * _val(cfg.load_friction_motor_stribeck)
    ).abs()
    frictionloss = frictionloss + stribeck_coeff * gearbox_torque_stribeck

    abs_ext = external_torque.abs()
    abs_mot = motor_torque_prev.abs()
    drive_mask = (abs_mot > abs_ext).to(dq.dtype)
    backdrive_mask = 1.0 - drive_mask
    quad_term = (
        drive_mask * _val(cfg.load_friction_external_quad) * abs_ext**2
        + backdrive_mask * _val(cfg.load_friction_motor_quad) * abs_mot**2
    )
    frictionloss = frictionloss + stribeck_coeff * quad_term
    return frictionloss, float(cfg.friction_viscous)


class ActuatorPipelineStage(ABC):
    """Pre-dynamics command transformation stage in the actuator pipeline.

    Designed for orthogonal composition: ``CommandDelayStage`` runs first, and
    downstream features such as PET-147 (gear backlash) can insert a stage via
    ``DelayedActuatorWrapper.insert_pre_dynamics_stage(...)`` without modifying
    the electromechanical torque law.
    """

    @abstractmethod
    def initialize(
        self,
        num_envs: int,
        num_targets: int,
        device: str,
        default_target: torch.Tensor,
    ) -> None:
        """Allocate per-environment GPU state tensors."""

    @abstractmethod
    def apply(self, cmd: ActuatorCmd) -> ActuatorCmd:
        """Transform an ``ActuatorCmd`` before electromechanical torque computation."""

    def reset(
        self,
        env_ids: torch.Tensor | slice | None = None,
        *,
        default_target: torch.Tensor | None = None,
    ) -> None:
        """Reset stage state for ``env_ids`` only."""
        del env_ids, default_target

    def update(self, dt: float) -> None:
        """Advance stage internal state after each physics substep."""
        del dt


class ActuatorTorqueStage(ABC):
    """Optional post-dynamics torque transformation stage."""

    @abstractmethod
    def initialize(self, num_envs: int, num_targets: int, device: str) -> None:
        """Allocate per-environment GPU state tensors."""

    @abstractmethod
    def apply(self, torque: torch.Tensor, cmd: ActuatorCmd) -> torch.Tensor:
        """Transform computed actuator torque."""

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Reset stage state for ``env_ids`` only."""
        del env_ids

    def update(self, dt: float) -> None:
        """Advance stage internal state after each physics substep."""
        del dt


class CommandDelayStage(ActuatorPipelineStage):
    """GPU-native control-step FIFO delay queue with per-environment integer lag.

    Units:
        ``delay_steps``, ``max_delay_steps``, ``delay_steps_range`` are measured in
        control steps (1 control step = ``decimation`` physics substeps).

    Semantics (control-step mode):
        - ``delay_steps == 0``: passes raw command through immediately.
        - ``delay_steps == k > 0``: holds the reset initial target for control steps
          ``0 .. k-1``, and emits the step-0 command starting at control step ``k``.
        - ``update(dt)`` advances the FIFO once every ``decimation`` physics substeps,
          so ``write_data_to_sim()`` calls during ``env.reset()`` never shift the FIFO
          of running environments.
        - ``reset(env_ids)`` resets ONLY the ``env_ids`` slice.

    Optional physics-step mode (``delay_physics_steps`` /
    ``delay_physics_steps_range``), mirroring mjlab's ``DelayBuffer`` used by
    Replica's BAM actuator:
        - Units are physics substeps (5 ms), independent of ``decimation``.
        - ``apply()`` appends the current target to a per-env history and returns
          the target from ``lag`` physics steps ago.  Every ``write_data_to_sim()``
          call appends, including the reset-time write mjlab issues for ALL envs
          after ``reset()`` (so on a partial auto-reset the non-reset envs also get
          one extra appended frame, exactly like ``DelayBuffer.append`` in
          ``_apply_actuator_controls``).  When ``delay_physics_steps_range`` is set
          the lag is resampled uniformly for every env on every physics step
          (``update_period=0``, ``hold_prob=0``).
        - History is cleared on ``reset(env_ids)`` and marked pending.  Following
          mjlab's reset -> ``write_data_to_sim()`` order, the first ``apply()`` for
          those envs seeds the history with ``default_target`` instead of the
          zeroed joint target (matching the control-step mode's reset hold and
          avoiding a zero-target torque spike on robots whose HOME pose is
          non-zero).  Pure zero-lag mode (``delay_physics_steps=0`` with no
          range, i.e. ``max_physics_delay_steps == 0``) is a pass-through and does
          not seed ``default_target`` (same as legacy ``delay_steps=0``).  The lag
          is clamped to the available history length, so the first action becomes
          effective as soon as history exists instead of being held for ``lag``
          whole control steps.
        - Cannot be combined with the control-step delay fields.
    """

    def __init__(
        self,
        *,
        command_field: CommandField,
        delay_steps: int = 0,
        max_delay_steps: int = 0,
        delay_steps_range: tuple[int, int] | None = None,
        decimation: int = 1,
        delay_physics_steps: int | None = None,
        delay_physics_steps_range: tuple[int, int] | None = None,
    ) -> None:
        if delay_steps < 0 or max_delay_steps < 0 or max_delay_steps > MAX_ACTUATOR_DELAY_STEPS:
            raise ValueError(
                f"delay_steps ({delay_steps}) / max_delay_steps ({max_delay_steps}) "
                f"must be in [0, {MAX_ACTUATOR_DELAY_STEPS}]"
            )
        if delay_steps > max_delay_steps:
            raise ValueError(f"delay_steps ({delay_steps}) must be <= max_delay_steps ({max_delay_steps})")
        if decimation < 1:
            raise ValueError(f"decimation must be >= 1 (got {decimation})")
        if delay_steps_range is not None:
            lo, hi = delay_steps_range
            if lo < 0 or hi > max_delay_steps or lo > hi:
                raise ValueError(
                    f"delay_steps_range {delay_steps_range} must satisfy 0 <= lo <= hi <= {max_delay_steps}"
                )

        physics_delay_mode = (
            delay_physics_steps is not None or delay_physics_steps_range is not None
        )
        if physics_delay_mode:
            if delay_steps != 0 or max_delay_steps != 0 or delay_steps_range is not None:
                raise ValueError(
                    "delay_physics_steps / delay_physics_steps_range (physics steps) cannot be "
                    "combined with delay_steps / delay_steps_range (control steps)"
                )
            if delay_physics_steps is not None:
                if isinstance(delay_physics_steps, bool) or not isinstance(delay_physics_steps, int):
                    raise ValueError("delay_physics_steps must be an integer")
                if not (0 <= delay_physics_steps <= MAX_ACTUATOR_DELAY_PHYSICS_STEPS):
                    raise ValueError(
                        f"delay_physics_steps must be in [0, {MAX_ACTUATOR_DELAY_PHYSICS_STEPS}]"
                    )
            if delay_physics_steps_range is not None:
                lo, hi = delay_physics_steps_range
                if (
                    isinstance(lo, bool)
                    or isinstance(hi, bool)
                    or not isinstance(lo, int)
                    or not isinstance(hi, int)
                    or lo < 0
                    or hi > MAX_ACTUATOR_DELAY_PHYSICS_STEPS
                    or lo > hi
                ):
                    raise ValueError(
                        "delay_physics_steps_range must satisfy 0 <= min_lag <= max_lag <= "
                        f"{MAX_ACTUATOR_DELAY_PHYSICS_STEPS}"
                    )
            max_physics = max(
                int(delay_physics_steps or 0),
                int(delay_physics_steps_range[1]) if delay_physics_steps_range else 0,
            )
        else:
            max_physics = 0

        self.command_field: CommandField = command_field
        self.initial_delay_steps: int = int(delay_steps)
        self.max_delay_steps: int = int(max_delay_steps)
        self.delay_steps_range: tuple[int, int] | None = delay_steps_range
        self.decimation: int = int(decimation)
        self.physics_delay_mode: bool = physics_delay_mode
        self.initial_physics_delay_steps: int = int(delay_physics_steps or 0)
        self.physics_delay_steps_range: tuple[int, int] | None = delay_physics_steps_range
        self.max_physics_delay_steps: int = max_physics

        self._num_envs: int = 0
        self._num_targets: int = 0
        self._device: str = "cpu"
        self._fifo: torch.Tensor | None = None
        self._delay_steps: torch.Tensor | None = None
        self._default_target: torch.Tensor | None = None
        self._last_raw: torch.Tensor | None = None
        self._substep_idx: int = 0
        self._phys_hist: torch.Tensor | None = None
        self._phys_len: torch.Tensor | None = None
        self._phys_delay: torch.Tensor | None = None
        self._phys_pending_reset: torch.Tensor | None = None
        self._has_pending_phys_reset: bool = False
        self._phys_ptr: int = -1

    @property
    def delay_steps(self) -> torch.Tensor:
        assert self._delay_steps is not None
        return self._delay_steps

    @property
    def delay_physics_steps(self) -> torch.Tensor:
        assert self._phys_delay is not None
        return self._phys_delay

    def initialize(
        self,
        num_envs: int,
        num_targets: int,
        device: str,
        default_target: torch.Tensor,
    ) -> None:
        self._num_envs = num_envs
        self._num_targets = num_targets
        self._device = device
        self._default_target = default_target.to(device=device, dtype=torch.float32).clone()
        if self.physics_delay_mode:
            size = self.max_physics_delay_steps + 1
            self._phys_hist = torch.zeros(
                (num_envs, size, num_targets), dtype=torch.float32, device=device
            )
            self._phys_len = torch.zeros((num_envs,), dtype=torch.long, device=device)
            self._phys_delay = torch.full(
                (num_envs,),
                self.initial_physics_delay_steps,
                dtype=torch.long,
                device=device,
            )
            self._phys_pending_reset = torch.zeros((num_envs,), dtype=torch.bool, device=device)
            self._has_pending_phys_reset = False
            self._phys_ptr = -1
            return
        self._delay_steps = torch.full(
            (num_envs,),
            self.initial_delay_steps,
            dtype=torch.long,
            device=device,
        )
        self._substep_idx = 0
        if self.max_delay_steps > 0:
            self._fifo = (
                self._default_target.unsqueeze(1)
                .expand(num_envs, self.max_delay_steps, num_targets)
                .clone()
            )
            self._last_raw = self._default_target.clone()
        else:
            self._fifo = None
            self._last_raw = None

    def set_delay_steps(
        self,
        lags: torch.Tensor,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """Update per-environment integer control-step delay for ``env_ids``."""
        if self.physics_delay_mode:
            raise ValueError(
                "set_delay_steps (control steps) is not supported when physics-step delay "
                "mode (delay_physics_steps / delay_physics_steps_range) is active"
            )
        assert self._delay_steps is not None
        clamped = torch.clamp(lags.to(device=self._device, dtype=torch.long), 0, self.max_delay_steps)
        if env_ids is None:
            self._delay_steps[:] = clamped
        else:
            self._delay_steps[env_ids] = clamped

    def _extract_target(self, cmd: ActuatorCmd) -> torch.Tensor:
        if self.command_field == "position":
            return cmd.position_target
        if self.command_field == "velocity":
            return cmd.velocity_target
        return cmd.effort_target

    def _replace_target(self, cmd: ActuatorCmd, target: torch.Tensor) -> ActuatorCmd:
        if self.command_field == "position":
            return dataclasses.replace(cmd, position_target=target)
        if self.command_field == "velocity":
            return dataclasses.replace(cmd, velocity_target=target)
        return dataclasses.replace(cmd, effort_target=target)

    def _apply_physics_delay(self, cmd: ActuatorCmd) -> ActuatorCmd:
        assert self._phys_hist is not None
        assert self._phys_len is not None
        assert self._phys_delay is not None
        assert self._default_target is not None
        raw = self._extract_target(cmd)
        if self._has_pending_phys_reset and self._phys_pending_reset is not None:
            raw = torch.where(
                self._phys_pending_reset.unsqueeze(1), self._default_target, raw
            )
            self._phys_pending_reset.zero_()
            self._has_pending_phys_reset = False
        size = int(self._phys_hist.shape[1])
        self._phys_ptr = (self._phys_ptr + 1) % size
        self._phys_hist[:, self._phys_ptr, :] = raw
        self._phys_len.add_(1).clamp_(max=size)
        if self.physics_delay_steps_range is not None:
            lo, hi = self.physics_delay_steps_range
            self._phys_delay.copy_(
                torch.randint(
                    lo, hi + 1, (self._num_envs,), dtype=torch.long, device=self._device
                )
            )
        # Clamp the sampled lag to the history available since reset (mjlab DelayBuffer).
        max_available = torch.clamp(self._phys_len - 1, min=0)
        effective_lag = torch.minimum(self._phys_delay, max_available).clamp_min(0)
        indices = torch.remainder(
            torch.full_like(effective_lag, self._phys_ptr) - effective_lag, size
        )
        gather_idx = indices.view(-1, 1, 1).expand(-1, 1, self._num_targets)
        delayed = torch.gather(self._phys_hist, dim=1, index=gather_idx).squeeze(1)
        return self._replace_target(cmd, delayed)

    def apply(self, cmd: ActuatorCmd) -> ActuatorCmd:
        if self.physics_delay_mode:
            if self._phys_hist is None or self._phys_len is None or self._phys_delay is None:
                return cmd
            return self._apply_physics_delay(cmd)
        if self.max_delay_steps == 0 or self._fifo is None or self._delay_steps is None:
            return cmd
        raw = self._extract_target(cmd)
        assert self._last_raw is not None
        self._last_raw.copy_(raw)
        # candidates[:, 0, :] = current raw cmd; candidates[:, d, :] = cmd from d control steps ago.
        candidates = torch.cat((raw.unsqueeze(1), self._fifo), dim=1)
        gather_idx = self._delay_steps.view(-1, 1, 1).expand(-1, 1, self._num_targets)
        delayed = torch.gather(candidates, dim=1, index=gather_idx).squeeze(1)
        return self._replace_target(cmd, delayed)

    def update(self, dt: float) -> None:
        del dt
        if self.physics_delay_mode:
            return
        if self.max_delay_steps == 0 or self._fifo is None or self._last_raw is None:
            return
        self._substep_idx += 1
        if self._substep_idx >= self.decimation:
            self._substep_idx = 0
            if self.max_delay_steps > 1:
                self._fifo[:, 1:, :].copy_(self._fifo[:, :-1, :].clone())
            self._fifo[:, 0, :].copy_(self._last_raw)

    def reset(
        self,
        env_ids: torch.Tensor | slice | None = None,
        *,
        default_target: torch.Tensor | None = None,
    ) -> None:
        if self.physics_delay_mode:
            if self._phys_len is None or self._phys_delay is None:
                return
            if default_target is not None and self._default_target is not None:
                self._default_target.copy_(
                    default_target.to(device=self._device, dtype=torch.float32)
                )
            resolved = _resolve_env_ids_tensor(self._num_envs, self._device, env_ids)
            if len(resolved) == 0:
                return
            self._phys_len[resolved] = 0
            self._phys_delay[resolved] = self.initial_physics_delay_steps
            if (
                self._phys_pending_reset is not None
                and self.max_physics_delay_steps > 0
            ):
                self._phys_pending_reset[resolved] = True
                self._has_pending_phys_reset = True
            return
        if self._default_target is None or self._delay_steps is None:
            return
        if default_target is not None:
            self._default_target.copy_(default_target.to(device=self._device, dtype=torch.float32))
        resolved = _resolve_env_ids_tensor(self._num_envs, self._device, env_ids)
        if len(resolved) == 0:
            return
        if self._fifo is not None and self._last_raw is not None:
            reset_val = self._default_target[resolved]
            self._fifo[resolved] = reset_val.unsqueeze(1)
            self._last_raw[resolved] = reset_val
        if self.delay_steps_range is not None:
            lo, hi = self.delay_steps_range
            sampled = torch.randint(lo, hi + 1, (len(resolved),), device=self._device, dtype=torch.long)
            self._delay_steps[resolved] = sampled


class BacklashStage(ActuatorPipelineStage):
    """GPU-vectorized transmission backlash (deadband + hysteresis) stage.

    Units: half gaps are radians of the *position* command. The stage only supports
    position-command actuators; applying a rad-valued deadband to velocity or effort
    commands would be a unit error, so those are rejected at construction.

    Play operator with per-env, per-actuator state ``last_input`` (u_prev) and
    ``offset`` (y_prev - u_prev, kept within +/- half_gap)::

        y = clamp(y_prev, u - h, u + h) == u + clamp(y_prev - u, -h, +h)

    Commands that stay inside the gap leave the transmitted output unchanged (dead
    travel of 2h), and the output follows the command once it moves past the gap.

    Reset contract:
        ``reset(env_ids)`` sets ``offset = 0`` and ``last_input = default_target`` for
        ``env_ids`` only and marks those envs as waiting for a real action command.
        Until that action arrives, every ``apply()`` on those envs passes the command
        through unchanged and leaves the hysteresis state untouched, no matter how
        many reset-time ``write_data_to_sim()`` calls occur (mjlab zeroes joint
        targets with ``clear_state`` before writing controls, so those commands are
        not real commands). The wait flag is cleared per env only when mjlab writes
        new action targets via ``entity.set_joint_position_target`` (the action term
        path), so a legitimate first command after reset is processed normally.
    """

    def __init__(
        self,
        *,
        command_field: CommandField,
        half_gap_rad: float = 0.0,
        half_gap_range: tuple[float, float] | None = None,
        half_gap_by_joint: dict[str, float] | None = None,
        target_names: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        if command_field != "position":
            raise ValueError(
                "backlash requires a position command; "
                f"got command_field {command_field!r}"
            )
        _check_finite(half_gap_rad, name="half_gap_rad", min_value=0.0)
        if float(half_gap_rad) > MAX_ACTUATOR_BACKLASH_RAD:
            raise ValueError(
                f"half_gap_rad must be <= {MAX_ACTUATOR_BACKLASH_RAD} (got {half_gap_rad})"
            )
        if half_gap_range is not None:
            lo, hi = float(half_gap_range[0]), float(half_gap_range[1])
            _check_finite(lo, name="half_gap_range[0]", min_value=0.0)
            _check_finite(hi, name="half_gap_range[1]", min_value=0.0)
            if lo > hi or hi > MAX_ACTUATOR_BACKLASH_RAD:
                raise ValueError(
                    f"half_gap_range {half_gap_range} must satisfy "
                    f"0 <= low <= high <= {MAX_ACTUATOR_BACKLASH_RAD}"
                )
            half_gap_range = (lo, hi)
        overrides = dict(half_gap_by_joint or {})
        if overrides and half_gap_range is not None:
            raise ValueError(
                "half_gap_by_joint cannot be combined with half_gap_range "
                "(per-joint gaps are not sampled per episode)"
            )

        self.command_field: CommandField = command_field
        self.half_gap_rad: float = float(half_gap_rad)
        self.half_gap_range: tuple[float, float] | None = half_gap_range
        self.half_gap_by_joint: dict[str, float] = overrides
        names = list(target_names or [])
        unknown_overrides = sorted(set(overrides) - set(names))
        if names and unknown_overrides:
            raise ValueError(
                f"half_gap_by_joint references unknown joint(s): {', '.join(unknown_overrides)}"
            )
        self._per_target_gap: list[float] | None = (
            [overrides.get(name, self.half_gap_rad) for name in names] if names else None
        )

        self._num_envs: int = 0
        self._num_targets: int = 0
        self._device: str = "cpu"
        self._default_target: torch.Tensor | None = None
        self._last_input: torch.Tensor | None = None
        self._offset: torch.Tensor | None = None
        self._half_gap: torch.Tensor | None = None
        self._pending_action: torch.Tensor | None = None

    @property
    def offset(self) -> torch.Tensor:
        assert self._offset is not None
        return self._offset

    @property
    def last_input(self) -> torch.Tensor:
        assert self._last_input is not None
        return self._last_input

    @property
    def half_gap(self) -> torch.Tensor:
        assert self._half_gap is not None
        return self._half_gap

    @property
    def pending_action(self) -> torch.Tensor:
        assert self._pending_action is not None
        return self._pending_action

    def initialize(
        self,
        num_envs: int,
        num_targets: int,
        device: str,
        default_target: torch.Tensor,
    ) -> None:
        self._num_envs = num_envs
        self._num_targets = num_targets
        self._device = device
        self._default_target = default_target.to(device=device, dtype=torch.float32).clone()
        self._last_input = self._default_target.clone()
        self._offset = torch.zeros_like(self._default_target)
        self._pending_action = torch.zeros(
            (num_envs, num_targets), dtype=torch.bool, device=device
        )
        if self._per_target_gap is not None and len(self._per_target_gap) == num_targets:
            base = torch.tensor(self._per_target_gap, device=device, dtype=torch.float32)
        else:
            base = torch.full((num_targets,), self.half_gap_rad, device=device, dtype=torch.float32)
        self._half_gap = base.unsqueeze(0).expand(num_envs, num_targets).clone()

    def set_half_gap(
        self,
        half_gaps: torch.Tensor,
        env_ids: torch.Tensor | slice | None = None,
    ) -> None:
        """Update per-environment half-gap (rad) for ``env_ids``."""
        assert self._half_gap is not None
        values = half_gaps.to(device=self._device, dtype=torch.float32)
        if values.dim() == 1:
            values = values.unsqueeze(-1)
        if values.shape[-1] == 1 and self._num_targets > 1:
            values = values.expand(-1, self._num_targets)
        values = torch.clamp(values, min=0.0, max=MAX_ACTUATOR_BACKLASH_RAD)
        if env_ids is None:
            self._half_gap[:] = values
        else:
            self._half_gap[env_ids] = values

    def clear_action_pending(
        self,
        env_ids: torch.Tensor | slice | None = None,
        *,
        target_mask: torch.Tensor | None = None,
    ) -> None:
        """Mark real action targets as available.

        Clears only the selected targets (all targets when ``target_mask`` is None) for
        the selected envs (all envs when ``env_ids`` is None).
        """
        if self._pending_action is None:
            return
        if target_mask is None:
            target_sel = torch.ones(
                self._num_targets, dtype=torch.bool, device=self._device
            )
        else:
            target_sel = target_mask.to(device=self._device, dtype=torch.bool)
        if env_ids is None:
            self._pending_action[:, target_sel] = False
            return
        resolved = _resolve_env_ids_tensor(self._num_envs, self._device, env_ids)
        if len(resolved) == 0:
            return
        rows = self._pending_action[resolved]
        rows[:, target_sel] = False
        self._pending_action[resolved] = rows

    def clear_written_targets(self, written_cells: torch.Tensor) -> None:
        """Clear pending cells for the ``(env, target)`` boolean mask ``written_cells``."""
        if self._pending_action is None:
            return
        mask = written_cells.to(device=self._device, dtype=torch.bool)
        if mask.shape != self._pending_action.shape:
            return
        self._pending_action.copy_(self._pending_action & ~mask)

    def _extract_target(self, cmd: ActuatorCmd) -> torch.Tensor:
        return cmd.position_target

    def _replace_target(self, cmd: ActuatorCmd, target: torch.Tensor) -> ActuatorCmd:
        return dataclasses.replace(cmd, position_target=target)

    def apply(self, cmd: ActuatorCmd) -> ActuatorCmd:
        if (
            self._offset is None
            or self._last_input is None
            or self._half_gap is None
            or self._pending_action is None
        ):
            return cmd
        target = self._extract_target(cmd)
        skip = self._pending_action
        prev_output = self._last_input + self._offset
        delta = prev_output - target
        new_offset = torch.minimum(torch.maximum(delta, -self._half_gap), self._half_gap)
        transmitted = torch.where(skip, target, target + new_offset)
        self._offset.copy_(torch.where(skip, self._offset, new_offset))
        self._last_input.copy_(torch.where(skip, self._last_input, target))
        return self._replace_target(cmd, transmitted)

    def reset(
        self,
        env_ids: torch.Tensor | slice | None = None,
        *,
        default_target: torch.Tensor | None = None,
    ) -> None:
        if (
            self._offset is None
            or self._last_input is None
            or self._default_target is None
            or self._pending_action is None
        ):
            return
        if default_target is not None:
            self._default_target.copy_(
                default_target.to(device=self._device, dtype=torch.float32)
            )
        resolved = _resolve_env_ids_tensor(self._num_envs, self._device, env_ids)
        if len(resolved) == 0:
            return
        self._offset[resolved] = 0.0
        self._last_input[resolved] = self._default_target[resolved]
        self._pending_action[resolved] = True
        if self.half_gap_range is not None and self._half_gap is not None:
            lo, hi = self.half_gap_range
            sampled = lo + (hi - lo) * torch.rand(
                (len(resolved), self._num_targets), device=self._device, dtype=torch.float32
            )
            self._half_gap[resolved] = sampled


@dataclass(kw_only=True)
class ParametricServoActuatorCfg(ActuatorCfg):
    """Generic GPU-vectorized electromechanical / servo actuator configuration.

    All units are SI:
    - ``stiffness`` (kp): N*m/rad (>= 0)
    - ``damping`` (kd): N*m*s/rad (>= 0)
    - ``effort_limit``: N*m (> 0)
    - ``velocity_limit``: rad/s (> 0, optional)
    - ``nominal_voltage``: V (> 0)
    - ``operating_voltage``: V (> 0, defaults to ``nominal_voltage``)
    - ``voltage_sag_resistance``: Ohm (>= 0)
    - ``torque_constant``: N*m/A (> 0)
    - ``back_emf_gain``: V*s/rad (>= 0)
    - ``friction_viscous``: N*m*s/rad (>= 0)
    - ``friction_coulomb``: N*m (>= 0)
    - ``torque_speed_curve``: optional tuple of ``(speed_rad_s, max_torque_nm)`` points
    - ``frictionloss`` (inherited): MJCF joint frictionloss override (N*m, >= 0);
      ``None`` keeps the MJCF value, ``0.0`` zeros it.
    - ``viscous_damping`` (inherited): MJCF joint damping override (N*m*s/rad,
      >= 0); ``None`` keeps the MJCF value, ``0.0`` zeros it.
    - ``friction_shape``: ``None`` / ``"tanh"`` keeps the legacy
      ``friction_coulomb * tanh(dq / 0.05)`` friction torque.  ``"bam_m6"`` writes
      the BAM M6 friction budget into the MuJoCo model's ``dof_frictionloss`` and
      ``dof_damping`` for this actuator's DOFs every physics step (exactly like
      Replica's ``BamActuator``), so the native friction constraint supplies static
      friction at rest.  It requires explicit ``frictionloss=0.0`` and
      ``viscous_damping=0.0`` (the MJCF values would otherwise double-count) and
      the per-world model fields must be expanded (the translator adds a startup
      event that does this).
    - ``supply_voltage_range``: ``(low, high)`` V, one supply voltage per env sampled once at
      startup (replaces ``operating_voltage``).
    - ``voltage_sag_gain_range``: ``(low, high)`` V/(N*m), one gain per env sampled once at
      startup.  Replaces the per-joint resistance sag with Replica BAM's whole-actuator sag
      ``V_eff = max(V - gain * sum_j |tau_prev_j|, voltage_floor)`` over this actuator's
      joints, using the previous physics step's motor torque (zeroed on reset).
    - ``voltage_floor``: V (> 0, optional), lower bound of the sagged voltage.
    - ``friction_stribeck`` (N*m), ``friction_stribeck_velocity`` (rad/s, >= 1e-3),
      ``friction_stribeck_alpha`` (> 0), and ``load_friction_{motor,external}`` /
      ``load_friction_{motor,external}_stribeck`` / ``load_friction_{motor,external}_quad``:
      optional BAM M6 terms, only allowed when ``friction_shape == "bam_m6"``.
      Velocity and alpha must be set as a pair.  Explicit ``"tanh"`` is normalized
      to ``None`` (legacy behavior, omitted from backend serialization).

    Fidelity differences from Replica's ``BamActuator``:
    - ``friction_scale`` (ORBIT's DR multiplier) scales both the written
      ``dof_frictionloss`` budget and the written ``dof_damping`` viscous term
      (Replica writes the unscaled viscous constant).
    - ``motor_torque_prev`` used by the load-dependent terms is this actuator's
      previous ``compute()`` clamped motor torque (zeroed on reset), not MuJoCo's
      ``qfrc_actuator`` from the previous solve.
    """

    stiffness: float
    damping: float
    effort_limit: float
    velocity_limit: float | None = None
    nominal_voltage: float = 12.0
    operating_voltage: float | None = None
    voltage_sag_resistance: float = 0.0
    torque_constant: float = 1.0
    back_emf_gain: float = 0.0
    friction_viscous: float = 0.0
    friction_coulomb: float = 0.0
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    friction_scale: float = 1.0
    friction_shape: str | None = None
    torque_speed_curve: tuple[tuple[float, float], ...] | None = None
    friction_stribeck: float | None = None
    friction_stribeck_velocity: float | None = None
    friction_stribeck_alpha: float | None = None
    load_friction_motor: float | None = None
    load_friction_external: float | None = None
    load_friction_motor_stribeck: float | None = None
    load_friction_external_stribeck: float | None = None
    load_friction_motor_quad: float | None = None
    load_friction_external_quad: float | None = None
    supply_voltage_range: tuple[float, float] | None = None
    voltage_sag_gain_range: tuple[float, float] | None = None
    voltage_floor: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_finite(self.stiffness, name="stiffness", min_value=0.0)
        _check_finite(self.damping, name="damping", min_value=0.0)
        _check_finite(self.effort_limit, name="effort_limit", strictly_positive=True)
        if self.velocity_limit is not None:
            _check_finite(self.velocity_limit, name="velocity_limit", strictly_positive=True)
        _check_finite(self.nominal_voltage, name="nominal_voltage", strictly_positive=True)
        if self.operating_voltage is None:
            self.operating_voltage = self.nominal_voltage
        _check_finite(self.operating_voltage, name="operating_voltage", strictly_positive=True)
        _check_finite(self.voltage_sag_resistance, name="voltage_sag_resistance", min_value=0.0)
        _check_finite(self.torque_constant, name="torque_constant", strictly_positive=True)
        _check_finite(self.back_emf_gain, name="back_emf_gain", min_value=0.0)
        _check_finite(self.friction_viscous, name="friction_viscous", min_value=0.0)
        _check_finite(self.friction_coulomb, name="friction_coulomb", min_value=0.0)
        _check_finite(self.kp_scale, name="kp_scale", strictly_positive=True)
        _check_finite(self.kd_scale, name="kd_scale", min_value=0.0)
        _check_finite(self.friction_scale, name="friction_scale", min_value=0.0)
        if self.friction_shape == "tanh":
            self.friction_shape = None
        if self.friction_shape not in (None, "bam_m6"):
            raise ValueError(
                f"friction_shape must be 'tanh' or 'bam_m6' (got {self.friction_shape!r})"
            )
        if self.frictionloss is not None:
            _check_finite(self.frictionloss, name="frictionloss", min_value=0.0)
            if self.frictionloss > MAX_ACTUATOR_JOINT_FRICTIONLOSS:
                raise ValueError(
                    f"frictionloss must be <= {MAX_ACTUATOR_JOINT_FRICTIONLOSS} (got {self.frictionloss})"
                )
        if self.viscous_damping is not None:
            _check_finite(self.viscous_damping, name="viscous_damping", min_value=0.0)
            if self.viscous_damping > MAX_ACTUATOR_JOINT_DAMPING:
                raise ValueError(
                    f"viscous_damping must be <= {MAX_ACTUATOR_JOINT_DAMPING} (got {self.viscous_damping})"
                )
        for fname, upper in (
            ("friction_stribeck", MAX_ACTUATOR_FRICTION_NM),
            ("load_friction_motor", MAX_ACTUATOR_LOAD_FRICTION_GAIN),
            ("load_friction_external", MAX_ACTUATOR_LOAD_FRICTION_GAIN),
            ("load_friction_motor_stribeck", MAX_ACTUATOR_LOAD_FRICTION_GAIN),
            ("load_friction_external_stribeck", MAX_ACTUATOR_LOAD_FRICTION_GAIN),
            ("load_friction_motor_quad", MAX_ACTUATOR_LOAD_FRICTION_QUAD),
            ("load_friction_external_quad", MAX_ACTUATOR_LOAD_FRICTION_QUAD),
        ):
            value = getattr(self, fname)
            if value is not None:
                _check_finite(value, name=fname, min_value=0.0)
                if float(value) > upper:
                    raise ValueError(f"{fname} must be <= {upper} (got {value})")
        if self.friction_stribeck_velocity is not None:
            _check_finite(
                self.friction_stribeck_velocity,
                name="friction_stribeck_velocity",
                min_value=MIN_ACTUATOR_STRIBECK_VELOCITY,
            )
            if self.friction_stribeck_velocity > MAX_ACTUATOR_STRIBECK_VELOCITY:
                raise ValueError(
                    "friction_stribeck_velocity must be <= "
                    f"{MAX_ACTUATOR_STRIBECK_VELOCITY} (got {self.friction_stribeck_velocity})"
                )
        if self.friction_stribeck_alpha is not None:
            _check_finite(
                self.friction_stribeck_alpha,
                name="friction_stribeck_alpha",
                strictly_positive=True,
            )
            if self.friction_stribeck_alpha > MAX_ACTUATOR_STRIBECK_ALPHA:
                raise ValueError(
                    f"friction_stribeck_alpha must be <= {MAX_ACTUATOR_STRIBECK_ALPHA} "
                    f"(got {self.friction_stribeck_alpha})"
                )
        if (self.friction_stribeck_velocity is None) != (self.friction_stribeck_alpha is None):
            raise ValueError(
                "friction_stribeck_velocity and friction_stribeck_alpha must be set as a pair"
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
        if self.friction_shape == "bam_m6":
            if self.frictionloss != 0.0 or self.viscous_damping != 0.0:
                raise ValueError(
                    "friction_shape='bam_m6' requires frictionloss=0.0 and viscous_damping=0.0 "
                    "(unset or non-zero MJCF values would double-count friction/damping)"
                )
        elif any(getattr(self, fname) is not None for fname in extended_friction_fields):
            raise ValueError(
                "extended friction parameters require friction_shape='bam_m6'"
            )
        if any(
            getattr(self, fname) is not None
            for fname in (
                "friction_stribeck",
                "load_friction_motor_stribeck",
                "load_friction_external_stribeck",
                "load_friction_motor_quad",
                "load_friction_external_quad",
            )
        ) and (self.friction_stribeck_velocity is None or self.friction_stribeck_alpha is None):
            raise ValueError(
                "friction_stribeck_velocity and friction_stribeck_alpha are required when "
                "any Stribeck-dependent friction parameter is set"
            )
        if self.torque_speed_curve is not None:
            if len(self.torque_speed_curve) < 2:
                raise ValueError("torque_speed_curve must have at least 2 points")
            prev = -1.0
            for idx, (spd, trq) in enumerate(self.torque_speed_curve):
                _check_finite(spd, name=f"torque_speed_curve[{idx}][0]", min_value=0.0)
                _check_finite(trq, name=f"torque_speed_curve[{idx}][1]", min_value=0.0)
                if idx > 0 and spd <= prev:
                    raise ValueError("torque_speed_curve speeds must be strictly increasing")
                prev = spd

    @property
    def uses_bam_m6_friction(self) -> bool:
        return self.friction_shape == "bam_m6"

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> ParametricServoActuator:
        return ParametricServoActuator(self, entity, target_ids, target_names)


class ParametricServoActuator(Actuator[ParametricServoActuatorCfg]):
    """GPU-vectorized parametric electromechanical servo actuator."""

    @property
    def command_field(self) -> CommandField:
        return "position"

    def __init__(
        self,
        cfg: ParametricServoActuatorCfg,
        entity: Entity,
        target_ids: list[int],
        target_names: list[str],
    ) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self.kp_scale: torch.Tensor | None = None
        self.kd_scale: torch.Tensor | None = None
        self.voltage: torch.Tensor | None = None
        self.friction_scale: torch.Tensor | None = None
        self._curve_speeds: torch.Tensor | None = None
        self._curve_torques: torch.Tensor | None = None
        self._bam_m6_friction: bool = cfg.uses_bam_m6_friction
        self._prev_motor_torque: torch.Tensor | None = None
        self._skip_prev_torque_update: torch.Tensor | None = None
        self._skip_prev_update_pending: bool = False
        self._sim_data: Any = None
        self._sim_model: Any = None
        self._dof_ids: torch.Tensor | None = None
        self._nv: int = 0
        self._friction_fields_checked: bool = False
        self.scale_viscous: bool = True
        self.sag_gain: torch.Tensor | None = None
        self._bus_prev_torque: torch.Tensor | None = None

    def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
        for target_name in target_names:
            actuator = create_motor_actuator(
                spec,
                target_name,
                effort_limit=self.cfg.effort_limit,
                armature=self.cfg.armature,
                frictionloss=self.cfg.frictionloss,
                viscous_damping=self.cfg.viscous_damping,
                transmission_type=self.cfg.transmission_type,
            )
            if self.cfg.uses_bam_m6_friction:
                joint = spec.joint(target_name)
                joint.solref_friction = np.array(BAM_M6_FRICTION_SOLREF, dtype=float)
                joint.solimp_friction = np.array(BAM_M6_FRICTION_SOLIMP, dtype=float)
            self._mjs_actuators.append(actuator)

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mjwarp.Model,
        data: mjwarp.Data,
        device: str,
    ) -> None:
        super().initialize(mj_model, model, data, device)
        num_envs = data.nworld
        num_targets = len(self._target_names)
        assert self.cfg.operating_voltage is not None

        self.kp_scale = torch.full((num_envs, num_targets), self.cfg.kp_scale, dtype=torch.float32, device=device)
        self.kd_scale = torch.full((num_envs, num_targets), self.cfg.kd_scale, dtype=torch.float32, device=device)
        self.voltage = torch.full(
            (num_envs, num_targets),
            self.cfg.operating_voltage,
            dtype=torch.float32,
            device=device,
        )
        self.friction_scale = torch.full(
            (num_envs, num_targets),
            self.cfg.friction_scale,
            dtype=torch.float32,
            device=device,
        )
        if self.cfg.supply_voltage_range is not None:
            low, high = self.cfg.supply_voltage_range
            supply = torch.empty((num_envs, 1), dtype=torch.float32, device=device).uniform_(low, high)
            self.voltage[:] = supply
        if self.cfg.voltage_sag_gain_range is not None:
            low, high = self.cfg.voltage_sag_gain_range
            self.sag_gain = torch.empty((num_envs, 1), dtype=torch.float32, device=device).uniform_(low, high)
            self._bus_prev_torque = torch.zeros((num_envs, num_targets), dtype=torch.float32, device=device)
        if self._bam_m6_friction:
            self._prev_motor_torque = torch.zeros(
                (num_envs, num_targets), dtype=torch.float32, device=device
            )
            self._skip_prev_torque_update = torch.zeros(
                (num_envs,), dtype=torch.bool, device=device
            )
            self._skip_prev_update_pending = False
            self._sim_data = data
            self._sim_model = model
            self._nv = int(mj_model.nv)
            jnt_dofadr = mj_model.jnt_dofadr
            entity_joint_ids = self.entity.indexing.joint_ids
            dof_ids = [
                int(jnt_dofadr[entity_joint_ids[tid].item()]) for tid in self._target_ids_list
            ]
            self._dof_ids = torch.tensor(dof_ids, dtype=torch.long, device=device)
        if self.cfg.torque_speed_curve is not None:
            self._curve_speeds = torch.tensor(
                [pt[0] for pt in self.cfg.torque_speed_curve],
                dtype=torch.float32,
                device=device,
            )
            self._curve_torques = torch.tensor(
                [pt[1] for pt in self.cfg.torque_speed_curve],
                dtype=torch.float32,
                device=device,
            )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        if self._bus_prev_torque is not None:
            if env_ids is None:
                self._bus_prev_torque.zero_()
            else:
                self._bus_prev_torque[env_ids] = 0.0
        if self._prev_motor_torque is None:
            return
        if env_ids is None:
            self._prev_motor_torque.zero_()
            if self._skip_prev_torque_update is not None:
                self._skip_prev_torque_update.fill_(True)
                self._skip_prev_update_pending = True
            return
        resolved = _resolve_env_ids_tensor(
            self._prev_motor_torque.shape[0], self._prev_motor_torque.device, env_ids
        )
        if len(resolved):
            self._prev_motor_torque[resolved] = 0.0
            if self._skip_prev_torque_update is not None:
                self._skip_prev_torque_update[resolved] = True
                self._skip_prev_update_pending = True

    def _write_friction_budget(self, magnitude: torch.Tensor, damping: float) -> None:
        """Write the per-step friction budget into dof_frictionloss/dof_damping."""
        assert self._sim_model is not None and self._dof_ids is not None
        if not self._friction_fields_checked:
            frictionloss_field = self._sim_model.dof_frictionloss
            damping_field = self._sim_model.dof_damping
            _require_per_world_friction_fields(
                frictionloss_field,
                damping_field,
                int(self._prev_motor_torque.shape[0]),  # type: ignore[union-attr]
            )
            self._friction_fields_checked = True
        scaled_magnitude = magnitude * self.friction_scale
        if self.scale_viscous:
            scaled_damping = self.friction_scale * float(damping)
        else:
            scaled_damping = torch.full_like(self.friction_scale, float(damping))
        self._sim_model.dof_frictionloss[:, self._dof_ids] = scaled_magnitude
        self._sim_model.dof_damping[:, self._dof_ids] = scaled_damping

    def _dof_friction_force(self, nv: int) -> torch.Tensor:
        """Per-DOF force of the previous solve's joint friction constraints."""
        data = self._sim_data
        efc = data.efc
        efc_type = _torch_field_tensor(efc.type)
        efc_id = _torch_field_tensor(efc.id)
        efc_force = _torch_field_tensor(efc.force)
        nefc = _torch_field_tensor(data.nefc)
        n_worlds, n_max = efc_type.shape
        qfrc_friction = torch.zeros(
            n_worlds, nv, dtype=efc_force.dtype, device=efc_force.device
        )
        if n_max == 0:
            return qfrc_friction
        friction_type = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
        valid = (
            torch.arange(n_max, device=efc_type.device).unsqueeze(0)
            < nefc.unsqueeze(1)
        )
        is_fric = valid & (efc_type == friction_type)
        contrib = torch.where(is_fric, efc_force, torch.zeros_like(efc_force))
        idx = torch.where(is_fric, efc_id, torch.zeros_like(efc_id)).long()
        qfrc_friction.scatter_add_(1, idx, contrib)
        return qfrc_friction

    def _external_torque(self) -> torch.Tensor:
        """External gearbox load: gravity/Coriolis + constraints minus friction force."""
        assert self._sim_data is not None and self._dof_ids is not None
        data = self._sim_data
        qfrc_bias = _torch_field_tensor(data.qfrc_bias)
        qfrc_constraint = _torch_field_tensor(data.qfrc_constraint)
        qfrc_friction = self._dof_friction_force(self._nv)
        return (
            -qfrc_bias[:, self._dof_ids]
            + qfrc_constraint[:, self._dof_ids]
            - qfrc_friction[:, self._dof_ids]
        )

    def _eval_torque_speed_curve(self, abs_vel: torch.Tensor, v_ratio: torch.Tensor) -> torch.Tensor:
        assert self._curve_speeds is not None
        assert self._curve_torques is not None
        # Scale speed axis and torque axis proportionally to effective voltage ratio.
        safe_v = torch.clamp(v_ratio, min=1e-6)
        equiv_speed = abs_vel / safe_v
        speeds = self._curve_speeds
        torques = self._curve_torques
        clamped_speed = torch.clamp(equiv_speed, min=speeds[0], max=speeds[-1])
        idx_hi = torch.searchsorted(speeds, clamped_speed, right=True)
        idx_hi = torch.clamp(idx_hi, min=1, max=speeds.numel() - 1)
        idx_lo = idx_hi - 1
        s0 = speeds[idx_lo]
        s1 = speeds[idx_hi]
        t0 = torques[idx_lo]
        t1 = torques[idx_hi]
        alpha = (clamped_speed - s0) / torch.clamp(s1 - s0, min=1e-9)
        base_torque = t0 + alpha * (t1 - t0)
        return torch.clamp(base_torque * v_ratio, min=0.0)

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        assert self.kp_scale is not None
        assert self.kd_scale is not None
        assert self.voltage is not None
        assert self.friction_scale is not None

        kp = self.cfg.stiffness * self.kp_scale
        kd = self.cfg.damping * self.kd_scale
        tau_raw = kp * (cmd.position_target - cmd.pos) + kd * (cmd.velocity_target - cmd.vel) + cmd.effort_target

        # Current-induced supply voltage sag: V_eff = max(0, V_bus - (|tau_dem| / Kt) * R_sag).
        effort_lim = self.cfg.effort_limit
        i_est = torch.clamp(tau_raw.abs(), max=effort_lim) / self.cfg.torque_constant
        v_eff = torch.clamp(self.voltage - i_est * self.cfg.voltage_sag_resistance, min=0.0)
        if self.sag_gain is not None:
            assert self._bus_prev_torque is not None
            load = self._bus_prev_torque.abs().sum(dim=-1, keepdim=True)
            v_eff = torch.clamp(self.voltage - self.sag_gain * load, min=self.cfg.voltage_floor or 0.0)
        v_ratio = v_eff / self.cfg.nominal_voltage
        tau_lim_v = effort_lim * v_ratio

        # Back-EMF speed attenuation: reduces available voltage headroom in motoring direction.
        if self.cfg.back_emf_gain > 0.0:
            pos_lim = torch.clamp(
                effort_lim * torch.clamp((v_eff - self.cfg.back_emf_gain * cmd.vel) / self.cfg.nominal_voltage, min=0.0),
                max=tau_lim_v,
            )
            neg_lim = -torch.clamp(
                effort_lim * torch.clamp((v_eff + self.cfg.back_emf_gain * cmd.vel) / self.cfg.nominal_voltage, min=0.0),
                max=tau_lim_v,
            )
        else:
            pos_lim = tau_lim_v
            neg_lim = -tau_lim_v

        # Torque-speed envelope saturation (piecewise curve or linear DC envelope).
        if self._curve_speeds is not None:
            curve_lim = self._eval_torque_speed_curve(cmd.vel.abs(), v_ratio)
            pos_lim = torch.minimum(pos_lim, curve_lim)
            neg_lim = torch.maximum(neg_lim, -curve_lim)
        elif self.cfg.velocity_limit is not None:
            vel_eff = torch.clamp(self.cfg.velocity_limit * v_ratio, min=1e-6)
            ts_pos = tau_lim_v * torch.clamp(1.0 - cmd.vel / vel_eff, min=0.0, max=1.0)
            ts_neg = -tau_lim_v * torch.clamp(1.0 + cmd.vel / vel_eff, min=0.0, max=1.0)
            pos_lim = torch.minimum(pos_lim, ts_pos)
            neg_lim = torch.maximum(neg_lim, ts_neg)

        tau_drive = torch.clamp(tau_raw, min=neg_lim, max=pos_lim)
        if self._bus_prev_torque is not None:
            self._bus_prev_torque.copy_(torch.clamp(tau_drive.detach(), min=-effort_lim, max=effort_lim))

        # BAM M6 friction shape: write the friction budget into MuJoCo's native
        # dof_frictionloss/dof_damping every physics step (like Replica's BamActuator) so the
        # friction constraint supplies static friction at dq == 0; the returned torque is the
        # pure motor torque.
        if self._bam_m6_friction:
            assert self._prev_motor_torque is not None
            external_torque = self._external_torque()
            magnitude, damping = extended_friction_budget_torch(
                cmd.vel, self._prev_motor_torque, external_torque, self.cfg
            )
            self._write_friction_budget(magnitude, damping)
            tau_motor = torch.clamp(tau_drive, min=-effort_lim, max=effort_lim)
            torque_detached = tau_motor.detach()
            if (
                self._skip_prev_update_pending
                and self._skip_prev_torque_update is not None
            ):
                self._prev_motor_torque.copy_(
                    torch.where(
                        self._skip_prev_torque_update.unsqueeze(1),
                        self._prev_motor_torque,
                        torque_detached,
                    )
                )
                self._skip_prev_torque_update.zero_()
                self._skip_prev_update_pending = False
            else:
                self._prev_motor_torque.copy_(torque_detached)
            return tau_motor

        # Legacy tanh Coulomb + viscous friction torque opposing joint motion.
        if self.cfg.friction_viscous > 0.0 or self.cfg.friction_coulomb > 0.0:
            viscous_scale = self.friction_scale if self.scale_viscous else 1.0
            tau_fric = (
                viscous_scale * self.cfg.friction_viscous * cmd.vel
                + self.friction_scale * self.cfg.friction_coulomb * torch.tanh(cmd.vel / 0.05)
            )
            tau_out = tau_drive - tau_fric
        else:
            tau_out = tau_drive

        return torch.clamp(tau_out, min=-effort_lim, max=effort_lim)

    def set_dynamics_params(
        self,
        env_ids: torch.Tensor | slice,
        *,
        kp_scale: torch.Tensor | None = None,
        kd_scale: torch.Tensor | None = None,
        voltage: torch.Tensor | None = None,
        friction_scale: torch.Tensor | None = None,
    ) -> None:
        assert self.kp_scale is not None
        assert self.kd_scale is not None
        assert self.voltage is not None
        assert self.friction_scale is not None
        if kp_scale is not None:
            self.kp_scale[env_ids] = kp_scale
        if kd_scale is not None:
            self.kd_scale[env_ids] = kd_scale
        if voltage is not None:
            self.voltage[env_ids] = voltage
        if friction_scale is not None:
            self.friction_scale[env_ids] = friction_scale


@dataclass(kw_only=True)
class DelayedActuatorWrapperCfg(ActuatorCfg):
    """Composable pipeline wrapper around any inner ``ActuatorCfg``.

    Pipeline stages:
        ``raw_cmd -> CommandDelayStage -> pre_dynamics_stages -> inner -> post_dynamics_stages``
    """

    model_name: str
    inner_cfg: ActuatorCfg
    delay_steps: int = 0
    max_delay_steps: int = 0
    delay_steps_range: tuple[int, int] | None = None
    delay_physics_steps: int | None = None
    delay_physics_steps_range: tuple[int, int] | None = None
    decimation: int = 1
    backlash: ActuatorBacklashSpec | None = None
    pre_dynamics_stages: tuple[ActuatorPipelineStage, ...] = field(default_factory=tuple)
    post_dynamics_stages: tuple[ActuatorTorqueStage, ...] = field(default_factory=tuple)

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> DelayedActuatorWrapper:
        return DelayedActuatorWrapper(self, entity, target_ids, target_names)


class DelayedActuatorWrapper(Actuator[DelayedActuatorWrapperCfg]):
    """Wraps an inner ``Actuator`` with a control-step delay queue and composable stage hooks."""

    def __init__(
        self,
        cfg: DelayedActuatorWrapperCfg,
        entity: Entity,
        target_ids: list[int],
        target_names: list[str],
    ) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self.model_name: str = cfg.model_name
        self._inner: Actuator[Any] = cfg.inner_cfg.build(entity, target_ids, target_names)
        self._delay_stage: CommandDelayStage | None = None
        self._backlash_stage: BacklashStage | None = None
        self._pre_dynamics_stages: list[ActuatorPipelineStage] = list(cfg.pre_dynamics_stages)
        self._post_dynamics_stages: list[ActuatorTorqueStage] = list(cfg.post_dynamics_stages)
        self._initialized: bool = False
        self._num_envs: int = 0
        self._device: str = "cpu"
        self._action_hook_installed: bool = False

    @property
    def inner_actuator(self) -> Actuator[Any]:
        return self._inner

    @property
    def delay_stage(self) -> CommandDelayStage | None:
        return self._delay_stage

    @property
    def backlash_stage(self) -> BacklashStage | None:
        return self._backlash_stage

    @property
    def pre_dynamics_stages(self) -> tuple[ActuatorPipelineStage, ...]:
        return tuple(self._pre_dynamics_stages)

    @property
    def post_dynamics_stages(self) -> tuple[ActuatorTorqueStage, ...]:
        return tuple(self._post_dynamics_stages)

    @property
    def command_field(self) -> CommandField | None:
        return self._inner.command_field

    def insert_pre_dynamics_stage(self, stage: ActuatorPipelineStage) -> None:
        """Attach an orthogonal command stage after delay and before electromechanical torque.

        Reserved extension hook for PET-147 (gear backlash).
        """
        if self._initialized:
            stage.initialize(
                self._num_envs,
                len(self._target_names),
                self._device,
                self._compute_default_target(self._num_envs, self._device),
            )
        self._pre_dynamics_stages.append(stage)

    def insert_post_dynamics_stage(self, stage: ActuatorTorqueStage) -> None:
        """Attach an optional torque-level stage after electromechanical torque computation."""
        if self._initialized:
            stage.initialize(self._num_envs, len(self._target_names), self._device)
        self._post_dynamics_stages.append(stage)

    def edit_spec(self, spec: mujoco.MjSpec, target_names: list[str]) -> None:
        if isinstance(self._inner, XmlActuator):
            # Support both batched and single-target calls from Entity._add_actuators(sort_actuators=True).
            for tname in target_names:
                found = self._inner._find_actuator_for_target(spec, tname)
                if found is None:
                    raise ValueError(
                        f"No XML actuator found for target {tname!r} in model {self.model_name!r}"
                    )
                self._inner._mjs_actuators.append(found)
                self._mjs_actuators.append(found)
                detected = (
                    self._inner.cfg.command_field
                    if self._inner.cfg.command_field is not None
                    else cast(CommandField, detect_command_field(found))
                )
                if self._inner._command_field is None:
                    self._inner._command_field = detected
                elif self._inner._command_field != detected:
                    raise ValueError(
                        f"Mixed XML actuator types in model {self.model_name!r}: "
                        f"{self._inner._command_field!r} vs {detected!r}"
                    )
            return

        # For non-XML actuators (ideal_pd, dc_motor, parametric_servo), remove any pre-existing
        # XML actuator targeting the same joint so MuJoCo does not apply duplicate forces, while
        # preserving the original actuator name for downstream rewards like joint_torques_l2.
        for tname in target_names:
            preserved_name: str | None = None
            for existing in list(spec.actuators):
                if existing.target == tname:
                    if preserved_name is None:
                        preserved_name = existing.name
                    spec.delete(existing)
            before_count = len(self._inner._mjs_actuators)
            self._inner.edit_spec(spec, [tname])
            for new_act in self._inner._mjs_actuators[before_count:]:
                if preserved_name is not None:
                    new_act.name = preserved_name
                self._mjs_actuators.append(new_act)

    def _compute_default_target(self, num_envs: int, device: str) -> torch.Tensor:
        num_targets = len(self._target_names)
        cf = self._inner.command_field or "position"
        entity_data = getattr(self.entity, "_data", None)
        if cf == "position" and entity_data is not None and self._target_ids is not None:
            return entity_data.default_joint_pos[:, self._target_ids].to(device=device, dtype=torch.float32)
        return torch.zeros((num_envs, num_targets), dtype=torch.float32, device=device)

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mjwarp.Model,
        data: mjwarp.Data,
        device: str,
    ) -> None:
        super().initialize(mj_model, model, data, device)
        self._inner.initialize(mj_model, model, data, device)
        self._num_envs = data.nworld
        self._device = device
        default_target = self._compute_default_target(data.nworld, device)
        cf: CommandField = self._inner.command_field or "position"
        self._delay_stage = CommandDelayStage(
            command_field=cf,
            delay_steps=self.cfg.delay_steps,
            max_delay_steps=self.cfg.max_delay_steps,
            delay_steps_range=self.cfg.delay_steps_range,
            decimation=self.cfg.decimation,
            delay_physics_steps=self.cfg.delay_physics_steps,
            delay_physics_steps_range=self.cfg.delay_physics_steps_range,
        )
        self._delay_stage.initialize(data.nworld, len(self._target_names), device, default_target)
        if self.cfg.backlash is not None and self._backlash_stage is None:
            # The command field is only known after the inner actuator resolved it (XML
            # actuators detect it from MJCF), so backlash is built here, not in __init__.
            if cf != "position":
                raise ValueError(
                    f"backlash requires a position command; actuator model {self.model_name!r} "
                    f"resolves to command_field {cf!r}"
                )
            self._backlash_stage = BacklashStage(
                command_field="position",
                half_gap_rad=self.cfg.backlash.half_gap_rad,
                half_gap_range=self.cfg.backlash.half_gap_range,
                half_gap_by_joint=dict(self.cfg.backlash.half_gap_by_joint),
                target_names=list(self._target_names),
            )
            # Built-in backlash runs immediately after the delay FIFO and before any
            # user-attached orthogonal pre-dynamics stages.
            self._pre_dynamics_stages.insert(0, self._backlash_stage)
        if self._backlash_stage is not None and not self._action_hook_installed:
            def _on_action_cells_written(written_cells: torch.Tensor) -> None:
                stage = self._backlash_stage
                if stage is None or self._target_ids is None:
                    return
                own_ids = self._target_ids.to(device=written_cells.device, dtype=torch.long)
                stage.clear_written_targets(written_cells[:, own_ids])

            _install_action_target_hook(self.entity, _on_action_cells_written)
            self._action_hook_installed = True
        for stage in self._pre_dynamics_stages:
            stage.initialize(data.nworld, len(self._target_names), device, default_target)
        for post_stage in self._post_dynamics_stages:
            post_stage.initialize(data.nworld, len(self._target_names), device)
        self._initialized = True

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        if self._delay_stage is not None:
            cmd = self._delay_stage.apply(cmd)
        for stage in self._pre_dynamics_stages:
            cmd = stage.apply(cmd)
        torque = self._inner.compute(cmd)
        for post_stage in self._post_dynamics_stages:
            torque = post_stage.apply(torque, cmd)
        return torque

    def update(self, dt: float) -> None:
        if self._delay_stage is not None:
            self._delay_stage.update(dt)
        for stage in self._pre_dynamics_stages:
            stage.update(dt)
        self._inner.update(dt)
        for post_stage in self._post_dynamics_stages:
            post_stage.update(dt)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        default_target = self._compute_default_target(self._num_envs, self._device)
        if self._delay_stage is not None:
            self._delay_stage.reset(env_ids, default_target=default_target)
        for stage in self._pre_dynamics_stages:
            stage.reset(env_ids, default_target=default_target)
        self._inner.reset(env_ids)
        for post_stage in self._post_dynamics_stages:
            post_stage.reset(env_ids)


def build_actuator_cfgs(
    models: tuple[ActuatorModelSpec, ...],
    *,
    decimation: int,
    extra_max_delay_by_model: dict[str, int] | None = None,
    global_extra_max_delay: int = 0,
    extra_max_half_gap_by_model: dict[str, float] | None = None,
    global_extra_max_half_gap: float = 0.0,
) -> tuple[ActuatorCfg, ...]:
    """Build mjlab ``ActuatorCfg`` tuple from validated ``ActuatorModelSpec`` entries."""
    extra_map = extra_max_delay_by_model or {}
    extra_half_gap_map = extra_max_half_gap_by_model or {}
    cfgs: list[ActuatorCfg] = []
    for spec in models:
        target_expr = tuple(spec.matched_joints)
        model_max_delay = spec.delay_steps
        if spec.delay_steps_range is not None:
            model_max_delay = max(model_max_delay, spec.delay_steps_range[1])
        max_delay = max(model_max_delay, extra_map.get(spec.name, 0), global_extra_max_delay)
        physics_delay_model = (
            spec.delay_physics_steps is not None or spec.delay_physics_steps_range is not None
        )
        if physics_delay_model and (
            max_delay > 0 or spec.delay_steps > 0 or spec.delay_steps_range is not None
        ):
            raise ValueError(
                f"actuator model {spec.name!r}: delay_physics_steps (physics steps) cannot be "
                "combined with control-step delay_steps / delay_steps_range"
            )
        model_max_half_gap = extra_half_gap_map.get(spec.name, 0.0)
        if spec.backlash is not None:
            model_max_half_gap = max(model_max_half_gap, spec.backlash.half_gap_rad)
            if spec.backlash.half_gap_range is not None:
                model_max_half_gap = max(model_max_half_gap, spec.backlash.half_gap_range[1])
            for _, gap in spec.backlash.half_gap_by_joint:
                model_max_half_gap = max(model_max_half_gap, gap)
        max_half_gap = max(model_max_half_gap, global_extra_max_half_gap)
        backlash_cfg = spec.backlash
        if backlash_cfg is None and max_half_gap > 0.0:
            # DR event supplies per-env half-gaps dynamically even without static config.
            backlash_cfg = ActuatorBacklashSpec()

        inner_cfg: ActuatorCfg
        if spec.kind == "xml":
            inner_cfg = XmlActuatorCfg(
                target_names_expr=target_expr,
                armature=spec.armature,
            )
        elif spec.kind == "ideal_pd":
            assert spec.stiffness is not None and spec.damping is not None
            inner_cfg = IdealPdActuatorCfg(
                target_names_expr=target_expr,
                stiffness=spec.stiffness * spec.kp_scale,
                damping=spec.damping * spec.kd_scale,
                effort_limit=spec.effort_limit if spec.effort_limit is not None else float("inf"),
                armature=spec.armature,
                frictionloss=spec.friction_coulomb * spec.friction_scale if spec.friction_coulomb > 0.0 else None,
                viscous_damping=spec.friction_viscous * spec.friction_scale if spec.friction_viscous > 0.0 else None,
            )
        elif spec.kind == "dc_motor":
            assert spec.stiffness is not None and spec.damping is not None and spec.velocity_limit is not None
            sat = spec.saturation_effort if spec.saturation_effort is not None else spec.effort_limit
            eff = spec.effort_limit if spec.effort_limit is not None else sat
            assert sat is not None and eff is not None
            inner_cfg = DcMotorActuatorCfg(
                target_names_expr=target_expr,
                stiffness=spec.stiffness * spec.kp_scale,
                damping=spec.damping * spec.kd_scale,
                effort_limit=eff,
                saturation_effort=sat,
                velocity_limit=spec.velocity_limit,
                armature=spec.armature,
                frictionloss=spec.friction_coulomb * spec.friction_scale if spec.friction_coulomb > 0.0 else None,
                viscous_damping=spec.friction_viscous * spec.friction_scale if spec.friction_viscous > 0.0 else None,
            )
        elif spec.kind == "parametric_servo":
            assert spec.stiffness is not None and spec.damping is not None and spec.effort_limit is not None
            inner_cfg = ParametricServoActuatorCfg(
                target_names_expr=target_expr,
                stiffness=spec.stiffness,
                damping=spec.damping,
                effort_limit=spec.effort_limit,
                velocity_limit=spec.velocity_limit,
                nominal_voltage=spec.nominal_voltage,
                operating_voltage=spec.operating_voltage,
                voltage_sag_resistance=spec.voltage_sag_resistance,
                torque_constant=spec.torque_constant,
                back_emf_gain=spec.back_emf_gain,
                friction_viscous=spec.friction_viscous,
                friction_coulomb=spec.friction_coulomb,
                kp_scale=spec.kp_scale,
                kd_scale=spec.kd_scale,
                friction_scale=spec.friction_scale,
                friction_shape=spec.friction_shape,
                torque_speed_curve=spec.torque_speed_curve,
                armature=spec.armature,
                frictionloss=spec.joint_frictionloss,
                viscous_damping=spec.joint_damping,
                friction_stribeck=spec.friction_stribeck,
                friction_stribeck_velocity=spec.friction_stribeck_velocity,
                friction_stribeck_alpha=spec.friction_stribeck_alpha,
                load_friction_motor=spec.load_friction_motor,
                load_friction_external=spec.load_friction_external,
                load_friction_motor_stribeck=spec.load_friction_motor_stribeck,
                load_friction_external_stribeck=spec.load_friction_external_stribeck,
                load_friction_motor_quad=spec.load_friction_motor_quad,
                load_friction_external_quad=spec.load_friction_external_quad,
                supply_voltage_range=spec.supply_voltage_range,
                voltage_sag_gain_range=spec.voltage_sag_gain_range,
                voltage_floor=spec.voltage_floor,
            )
        else:
            raise ValueError(f"Unsupported actuator kind: {spec.kind!r}")

        cfgs.append(
            DelayedActuatorWrapperCfg(
                model_name=spec.name,
                target_names_expr=target_expr,
                inner_cfg=inner_cfg,
                delay_steps=0 if physics_delay_model else spec.delay_steps,
                max_delay_steps=0 if physics_delay_model else max_delay,
                delay_steps_range=None if physics_delay_model else spec.delay_steps_range,
                delay_physics_steps=spec.delay_physics_steps,
                delay_physics_steps_range=spec.delay_physics_steps_range,
                backlash=backlash_cfg,
                decimation=decimation,
            )
        )
    return tuple(cfgs)


def actuator_dynamics_randomize(
    env: Any,
    env_ids: torch.Tensor | slice | None,
    *,
    actuator_model_name: str | None = None,
    kp_scale_range: tuple[float, float] | None = None,
    kd_scale_range: tuple[float, float] | None = None,
    voltage_range: tuple[float, float] | None = None,
    friction_scale_range: tuple[float, float] | None = None,
    delay_steps_range: tuple[int, int] | None = None,
    half_gap_range: tuple[float, float] | None = None,
    entity_name: str = "robot",
    friction_shared: bool = False,
    scale_viscous: bool = True,
) -> None:
    """Reset event that samples per-environment actuator dynamics parameters in-place."""
    entity: Entity = env.scene[entity_name]
    resolved = _resolve_env_ids_tensor(env.num_envs, env.device, env_ids)
    n_reset = len(resolved)
    if n_reset == 0:
        return

    shared_friction = None
    if friction_shared and friction_scale_range is not None:
        lo, hi = float(friction_scale_range[0]), float(friction_scale_range[1])
        shared_friction = lo + (hi - lo) * torch.rand((n_reset, 1), device=env.device, dtype=torch.float32)

    for act in entity.actuators:
        if not isinstance(act, DelayedActuatorWrapper):
            continue
        if actuator_model_name is not None and act.model_name != actuator_model_name:
            continue

        num_targets = len(act.target_names)
        inner = act.inner_actuator

        if delay_steps_range is not None and act.delay_stage is not None:
            lo_d, hi_d = int(delay_steps_range[0]), int(delay_steps_range[1])
            lags = torch.randint(lo_d, hi_d + 1, (n_reset,), device=env.device, dtype=torch.long)
            act.delay_stage.set_delay_steps(lags, resolved)

        if half_gap_range is not None and act.backlash_stage is not None:
            lo_g, hi_g = float(half_gap_range[0]), float(half_gap_range[1])
            gaps = lo_g + (hi_g - lo_g) * torch.rand(
                (n_reset, num_targets), device=env.device, dtype=torch.float32
            )
            act.backlash_stage.set_half_gap(gaps, resolved)

        if isinstance(inner, ParametricServoActuator):
            if friction_scale_range is not None:
                inner.scale_viscous = scale_viscous
            kp_s = None
            if kp_scale_range is not None:
                lo, hi = float(kp_scale_range[0]), float(kp_scale_range[1])
                kp_s = lo + (hi - lo) * torch.rand((n_reset, num_targets), device=env.device, dtype=torch.float32)
            kd_s = None
            if kd_scale_range is not None:
                lo, hi = float(kd_scale_range[0]), float(kd_scale_range[1])
                kd_s = lo + (hi - lo) * torch.rand((n_reset, num_targets), device=env.device, dtype=torch.float32)
            volt = None
            if voltage_range is not None:
                lo, hi = float(voltage_range[0]), float(voltage_range[1])
                # Supply bus voltage is shared across joints of a given robot environment.
                volt = (
                    lo + (hi - lo) * torch.rand((n_reset, 1), device=env.device, dtype=torch.float32)
                ).expand(n_reset, num_targets)
            fric_s = None
            if shared_friction is not None:
                fric_s = shared_friction.expand(n_reset, num_targets)
            elif friction_scale_range is not None:
                lo, hi = float(friction_scale_range[0]), float(friction_scale_range[1])
                fric_s = lo + (hi - lo) * torch.rand((n_reset, num_targets), device=env.device, dtype=torch.float32)
            inner.set_dynamics_params(
                resolved,
                kp_scale=kp_s,
                kd_scale=kd_s,
                voltage=volt,
                friction_scale=fric_s,
            )
        elif isinstance(inner, IdealPdActuator):
            assert inner.default_stiffness is not None and inner.default_damping is not None
            kp_new = None
            if kp_scale_range is not None:
                lo, hi = float(kp_scale_range[0]), float(kp_scale_range[1])
                kp_s = lo + (hi - lo) * torch.rand((n_reset, num_targets), device=env.device, dtype=torch.float32)
                kp_new = inner.default_stiffness[resolved] * kp_s
            kd_new = None
            if kd_scale_range is not None:
                lo, hi = float(kd_scale_range[0]), float(kd_scale_range[1])
                kd_s = lo + (hi - lo) * torch.rand((n_reset, num_targets), device=env.device, dtype=torch.float32)
                kd_new = inner.default_damping[resolved] * kd_s
            inner.set_gains(resolved, kp=kp_new, kd=kd_new)
