"""ORW-84 mjlab terms: turn-in-place velocity command and stepwise curricula.

mjlab computes curriculum terms at the start of every ``_reset_idx``, before reset events and
command resampling, so the envs being reset already see the new value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg

from orbit_engine_mjlab.curriculum_params import staged_value


class TurnInPlaceVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command where a fraction of envs only turns.

    Ported from microduck-replica ``VelocityCommandCommandOnly`` (Apache-2.0).
    """

    cfg: "TurnInPlaceVelocityCommandCfg"

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        r = torch.empty(len(env_ids), device=self.device)
        turn_ids = env_ids[r.uniform_(0.0, 1.0) < self.cfg.rel_turn_in_place_envs]
        if len(turn_ids) == 0:
            return
        self.vel_command_b[turn_ids, 0] = 0.0
        self.vel_command_b[turn_ids, 1] = 0.0
        low, high = self.cfg.ranges.ang_vel_z
        max_rate = max(abs(low), abs(high))
        rr = torch.empty(len(turn_ids), device=self.device)
        sign = torch.where(rr.uniform_(0.0, 1.0) < 0.5, -1.0, 1.0)
        magnitude = torch.empty(len(turn_ids), device=self.device).uniform_(
            self.cfg.turn_in_place_min_fraction * max_rate, max_rate
        )
        self.vel_command_b[turn_ids, 2] = sign * magnitude
        self.is_standing_env[turn_ids] = False
        self.vel_command_w[turn_ids] = self.vel_command_b[turn_ids]


@dataclass(kw_only=True)
class TurnInPlaceVelocityCommandCfg(UniformVelocityCommandCfg):
    rel_turn_in_place_envs: float = 0.0
    turn_in_place_min_fraction: float = 0.4

    def build(self, env: Any) -> TurnInPlaceVelocityCommand:
        return TurnInPlaceVelocityCommand(self, env)


class reward_weight_stage_curriculum:
    """Set a reward weight from ``[{iteration, value}]`` stages."""

    def __init__(self, cfg: Any, env: Any) -> None:
        self._term_cfg = env.reward_manager.get_term_cfg(cfg.params["target_name"])
        self(env, None, **cfg.params)

    def __call__(
        self,
        env: Any,
        env_ids: Any,
        target_name: str,
        stages: list[dict[str, Any]],
        boundary: str,
        steps_per_iteration: int,
    ) -> torch.Tensor:
        del env_ids, target_name
        weight = float(
            staged_value(
                stages, int(env.common_step_counter), steps_per_iteration=steps_per_iteration, boundary=boundary
            )
        )
        self._term_cfg.weight = weight
        return torch.tensor(weight, device=env.device, dtype=torch.float32)


class command_param_curriculum:
    """Set ``rel_standing_envs`` or vector ``ranges`` of a command from stages."""

    def __init__(self, cfg: Any, env: Any) -> None:
        self._term = env.command_manager.get_term(cfg.params["command_name"])
        self(env, None, **cfg.params)

    def __call__(
        self,
        env: Any,
        env_ids: Any,
        command_name: str,
        parameter: str,
        stages: list[dict[str, Any]],
        boundary: str,
        steps_per_iteration: int,
    ) -> torch.Tensor:
        del env_ids, command_name
        value = staged_value(
            stages, int(env.common_step_counter), steps_per_iteration=steps_per_iteration, boundary=boundary
        )
        if parameter == "rel_standing_envs":
            self._term.cfg.rel_standing_envs = float(value)
            logged = float(value)
        else:
            self._term.set_ranges(value["low"], value["high"])
            logged = max(abs(float(v)) for v in (*value["low"], *value["high"]))
        return torch.tensor(logged, device=env.device, dtype=torch.float32)
