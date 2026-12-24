"""Torch per-expert reductions and the decoupled distillation optimizer (PET-153).

Imports torch only, never mjlab, so the math runs on any CPU/CUDA torch build.
The reductions have no host synchronization: no ``.item()``, no boolean
indexing, no ``nonzero``. They mirror ``distillation_loss.reduce_per_expert``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

import torch

from orbit_engine_mjlab.distillation_config import (
    DEFAULT_MAX_OVERSAMPLE_RATIO,
    DEFAULT_MIN_EXPERT_SAMPLES,
    distill_learning_rate,
)


MIN_POSITIVE_STD = 1e-6


class ExpertReduction(NamedTuple):
    loss: torch.Tensor  # scalar, differentiable
    sums: torch.Tensor  # (E,) per-expert sum of per-sample losses
    counts: torch.Tensor  # (E,) per-expert supervised sample count (float)


def supervised_membership(
    expert_idx: torch.Tensor,
    supervised: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """(N, E) bool membership of supervised samples. Unsupervised or invalid rows are all False."""
    valid = supervised.to(torch.bool) & (expert_idx >= 0) & (expert_idx < num_experts)
    safe = expert_idx.clamp(0, max(num_experts - 1, 0))
    return torch.nn.functional.one_hot(safe, num_experts).to(torch.bool) & valid.unsqueeze(1)


def reduce_per_expert(
    per_sample: torch.Tensor,
    expert_idx: torch.Tensor,
    supervised: torch.Tensor,
    *,
    num_experts: int,
    weights: torch.Tensor,
    mode: str,
    min_expert_samples: int = DEFAULT_MIN_EXPERT_SAMPLES,
    max_oversample_ratio: float = DEFAULT_MAX_OVERSAMPLE_RATIO,
) -> ExpertReduction:
    """Reduce per-sample losses (N,) to a scalar.

    Masked sums over clamped counts keep an empty expert at exactly 0 with a
    finite gradient. Rows that are unsupervised, or whose expert index is out of
    range, are excluded exactly: their value (even NaN or inf) never reaches the
    loss or the gradient. Supervised rows must be finite.
    """
    member = supervised_membership(expert_idx, supervised, num_experts)
    counts = member.to(per_sample.dtype).sum(dim=0)
    # torch.where, not a 0/1 multiply: an excluded row contributes exactly 0 (forward and backward)
    # even if its per-sample value is NaN or inf, which 0 * NaN would turn into NaN.
    sums = torch.where(member, per_sample.unsqueeze(1), torch.zeros_like(per_sample).unsqueeze(1)).sum(dim=0)
    safe_counts = counts.clamp_min(1.0)
    weights = weights.to(dtype=per_sample.dtype)
    if mode == "global_mean":
        loss = (weights * sums).sum() / counts.sum().clamp_min(1.0)
    elif mode == "per_expert_mean":
        loss = (weights * (sums / safe_counts)).sum()
    elif mode == "balanced_oversample":
        target = counts.max().clamp_min(float(min_expert_samples))
        factors = torch.where(
            counts > 0.0,
            torch.clamp(target / safe_counts, max=float(max_oversample_ratio)),
            torch.ones_like(counts),
        ).detach()
        effective = (factors * counts).sum().clamp_min(1.0)
        loss = (weights * factors * sums).sum() / effective
    else:
        raise ValueError(f"unknown reduction mode {mode!r}")
    return ExpertReduction(loss=loss, sums=sums, counts=counts)


def sanitize_for_loss(
    supervised: torch.Tensor,
    *tensors: torch.Tensor,
    fill: tuple[float, ...],
) -> tuple[torch.Tensor, ...]:
    """Replace rows that are not supervised so the per-sample loss is finite everywhere.

    ``torch.where`` routes zero gradient to the replaced rows, and the replacement
    values are finite constants, so a NaN or inf on an unsupervised row cannot leak
    into the loss or its gradient.
    """
    keep = supervised.to(torch.bool).unsqueeze(-1)
    return tuple(
        torch.where(keep, tensor, torch.full_like(tensor, value))
        for tensor, value in zip(tensors, fill, strict=True)
    )


class DistillOptimizer:
    """Adam over the student actor with its own learning-rate schedule.

    It never reads or writes the PPO optimizer or ``alg.learning_rate``. The
    schedule position is the number of completed updates, so the learning rate
    is a pure function of ``step_count``. ``state_dict`` stores both Adam state
    and that position.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        settings: Mapping[str, Any],
        *,
        total_steps: int,
        fallback_max_grad_norm: float,
    ) -> None:
        self.settings = dict(settings)
        self.total_steps = max(int(total_steps), 1)
        self.params = list(module.parameters())
        # A raw (non-log) std parameter must stay positive: torch.normal rejects a negative scale,
        # and one large Adam step can cross zero. Log-parameterized std needs no guard.
        # Match the raw parameter only: "log_std_param" holds a log and must never be clamped.
        self._std_params = [
            p for name, p in module.named_parameters() if name.split(".")[-1] == "std_param"
        ]
        self.max_grad_norm = float(self.settings.get("max_grad_norm", fallback_max_grad_norm))
        self.optimizer = torch.optim.Adam(
            self.params,
            lr=float(self.settings["learning_rate"]),
            weight_decay=float(self.settings.get("weight_decay", 0.0)),
        )
        self.step_count = 0
        self.last_lr = self.learning_rate_at(0)

    def learning_rate_at(self, step: int) -> float:
        """Rate applied by update number ``step`` (0-based).

        Progress is ``step / total_steps``, so the last applied update has step
        ``total_steps - 1`` and never reaches ``min_learning_rate`` (or 0 for cosine
        without a floor). The floor is reached only at ``step == total_steps``.
        """
        return distill_learning_rate(self.settings, step, self.total_steps)

    def step(self, loss: torch.Tensor) -> float:
        """One optimizer update. Returns the learning rate that was applied."""
        lr = self.learning_rate_at(self.step_count)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, self.max_grad_norm)
        self.optimizer.step()
        with torch.no_grad():
            for param in self._std_params:
                param.clamp_(min=MIN_POSITIVE_STD)
        self.step_count += 1
        self.last_lr = lr
        return lr

    def state_dict(self) -> dict[str, Any]:
        return {"optimizer": self.optimizer.state_dict(), "step_count": int(self.step_count)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.step_count = int(state["step_count"])
        self.last_lr = self.learning_rate_at(max(self.step_count - 1, 0))
