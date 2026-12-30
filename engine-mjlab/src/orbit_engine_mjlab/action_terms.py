"""Hardware-aligned joint-position action and over-limit action reward (PET-204).

Ported from the Apache-2.0 training code of microduck-replica
(``HardwareAlignedJointPositionActionCfg`` / ``HardwareAlignedJointPositionAction`` and
``action_over_limit_penalty`` in ``software/training/src/mjlab_microduck/tasks/mdp.py``).
Source, license and changes: ``third_party/microduck-replica/``.

Changes made for ORBIT:
- Hardware target limits are task configuration (``joint_target_limits_rad``), not read from a
  bundled robot hardware contract; the default is empty (no clamp).
- ``runtime_scale_range`` defaults to the identity ``(1.0, 1.0)`` instead of robot-specific
  values; the task config supplies the training range.
- The penalty keeps the Replica formula and sign (returns a non-negative cost so the reward
  weight is negative). It reads the action term's base ``scale``/``offset`` only, exactly like
  the Replica original; the per-episode ``runtime_scale`` multiplier is not part of the
  penalised command target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg


@dataclass(kw_only=True)
class HardwareAlignedJointPositionActionCfg(JointPositionActionCfg):
    """Joint-position action with per-episode runtime scale DR and absolute target clamps.

    Preserves the deployment contract fields (``scale``, ``offset``, ``use_default_offset``,
    ``clip``) while applying a per-environment runtime action scale multiplier and hard absolute
    target clamps (hardware limits) without changing the raw policy action observation.
    """

    runtime_scale_range: tuple[float, float] = (1.0, 1.0)
    joint_target_limits_rad: dict[str, tuple[float, float]] = field(default_factory=dict)

    def build(self, env: Any) -> "HardwareAlignedJointPositionAction":
        return HardwareAlignedJointPositionAction(self, env)


class HardwareAlignedJointPositionAction(JointPositionAction):
    """Joint-position action applying per-episode ``runtime_scale`` and absolute target clamps.

    - ``raw_action`` / ``last_action`` observation keeps the raw policy output (never polluted
      by ``runtime_scale`` or joint target clamping).
    - Executed target before encoder bias is
      ``clamp(clip(offset + (scale * runtime_scale) * raw_action), joint_target_limits_rad)``,
      where ``clip`` is the optional action ``clip`` and ``offset`` is ``default_joint_pos``
      (HOME) when ``use_default_offset=True``.
    """

    cfg: HardwareAlignedJointPositionActionCfg

    def __init__(
        self,
        cfg: HardwareAlignedJointPositionActionCfg,
        env: Any,
    ) -> None:
        super().__init__(cfg=cfg, env=env)
        lo, hi = float(cfg.runtime_scale_range[0]), float(cfg.runtime_scale_range[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo <= 0.0 or lo > hi:
            raise ValueError(
                f"Invalid runtime_scale_range={cfg.runtime_scale_range!r}; expected 0 < lo <= hi"
            )
        self._runtime_scale = torch.ones(
            (self.num_envs, 1), device=self.device, dtype=torch.float32
        )
        self._sample_runtime_scale(None)

        self._target_limit_low = torch.full(
            (1, self.action_dim), -float("inf"), device=self.device, dtype=torch.float32
        )
        self._target_limit_high = torch.full(
            (1, self.action_dim), float("inf"), device=self.device, dtype=torch.float32
        )
        self._has_joint_target_limits = bool(cfg.joint_target_limits_rad)
        if cfg.joint_target_limits_rad:
            name_to_idx = {name: i for i, name in enumerate(self._target_names)}
            for joint_name, bounds in cfg.joint_target_limits_rad.items():
                if joint_name not in name_to_idx:
                    raise ValueError(
                        f"Unknown joint {joint_name!r} in joint_target_limits_rad; "
                        f"available targets: {self._target_names}"
                    )
                low, high = float(bounds[0]), float(bounds[1])
                if not (math.isfinite(low) and math.isfinite(high)) or low > high:
                    raise ValueError(
                        f"Invalid target limits for {joint_name!r}: {bounds!r}"
                    )
                idx = name_to_idx[joint_name]
                self._target_limit_low[0, idx] = low
                self._target_limit_high[0, idx] = high

    @property
    def runtime_scale(self) -> torch.Tensor:
        """Per-environment episode action scale multiplier, shape (num_envs, 1)."""
        return self._runtime_scale

    def _sample_runtime_scale(
        self, env_ids: torch.Tensor | slice | None = None
    ) -> None:
        if env_ids is None:
            idx: slice | torch.Tensor = slice(None)
            n = self.num_envs
        elif isinstance(env_ids, slice):
            idx = env_ids
            n = int(self._runtime_scale[idx].shape[0])
        else:
            idx = env_ids
            n = int(len(env_ids))
        if n == 0:
            return
        lo, hi = float(self.cfg.runtime_scale_range[0]), float(self.cfg.runtime_scale_range[1])
        if lo == hi:
            self._runtime_scale[idx] = lo
        else:
            self._runtime_scale[idx] = (
                torch.rand((n, 1), device=self.device, dtype=self._runtime_scale.dtype)
                * (hi - lo)
                + lo
            )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        super().reset(env_ids)
        self._sample_runtime_scale(env_ids)

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        self._processed_actions = (
            self._raw_actions * (self._scale * self._runtime_scale) + self._offset
        )
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(
                self._processed_actions,
                min=self._clip[:, :, 0],
                max=self._clip[:, :, 1],
            )
        if self._has_joint_target_limits:
            self._processed_actions = torch.clamp(
                self._processed_actions,
                min=self._target_limit_low,
                max=self._target_limit_high,
            )


def action_over_limit_penalty(
    env: Any,
    action_name: str = "joint_pos",
    overshoot: float = 0.3,
    use_hardware_limits: bool = False,
) -> torch.Tensor:
    """Penalise commanding a joint target beyond its hard limit (+ overshoot), as a cost.

    Reads the commanded target (``raw_action * scale + offset``) and penalises only the part
    beyond ``hard_limit + overshoot``:

        penalty = sum_j relu(target - (hi + overshoot)) + relu((lo - overshoot) - target)

    When ``use_hardware_limits=True`` and the action term exposes hardware target clamps
    (``_target_limit_low`` / ``_target_limit_high``, e.g. from
    ``HardwareAlignedJointPositionAction``), each joint's hard limit is intersected with those
    clamps (``max(mjcf_lo, hw_lo)`` / ``min(mjcf_hi, hw_hi)``) before applying ``overshoot``.

    Returns a non-negative cost per environment; configure the reward term with a negative
    weight. Like the Replica original, the target uses the term's base ``scale``/``offset``
    (not the per-episode ``runtime_scale``).
    """
    term = env.action_manager.get_term(action_name)
    scale = term.scale if hasattr(term, "scale") else term._scale
    offset = term.offset if hasattr(term, "offset") else term._offset
    jnt_ids = term.target_ids if hasattr(term, "target_ids") else term._target_ids
    target = term.raw_action * scale + offset  # (B, action_dim) abs targets
    hard = env.scene["robot"].data.joint_pos_limits[:, jnt_ids]  # (B, action_dim, 2)
    hard_lo = hard[..., 0]
    hard_hi = hard[..., 1]
    if use_hardware_limits:
        hw_lo = getattr(term, "_target_limit_low", None)
        hw_hi = getattr(term, "_target_limit_high", None)
        if hw_lo is not None and hw_hi is not None:
            hard_lo = torch.maximum(
                hard_lo, hw_lo.to(device=hard_lo.device, dtype=hard_lo.dtype)
            )
            hard_hi = torch.minimum(
                hard_hi, hw_hi.to(device=hard_hi.device, dtype=hard_hi.dtype)
            )
    lo = hard_lo - overshoot
    hi = hard_hi + overshoot
    over = (target - hi).clip(min=0.0) + (lo - target).clip(min=0.0)
    return torch.sum(over, dim=-1)
