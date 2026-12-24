"""CPU-safe mask-gated distillation and BC losses.

Must never import torch, mjlab, or warp. Unmasked samples do not enter a
teacher's distillation or BC loss. An empty supervised batch yields 0.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def _as_float_list(values: Sequence[Any]) -> list[float]:
    return [float(item) for item in values]


def masked_mse(
    student_actions: Sequence[Sequence[Any]],
    teacher_actions: Sequence[Sequence[Any]],
    mask: Sequence[bool],
) -> float:
    total = 0.0
    count = 0
    for student, teacher, flag in zip(student_actions, teacher_actions, mask, strict=True):
        if not flag:
            continue
        left = _as_float_list(student)
        right = _as_float_list(teacher)
        if len(left) != len(right):
            raise ValueError("student and teacher action dimensions must match")
        total += sum((a - b) ** 2 for a, b in zip(left, right, strict=True)) / max(len(left), 1)
        count += 1
    if count == 0:
        return 0.0
    return total / count


def masked_kl(
    student_means: Sequence[Sequence[Any]],
    teacher_means: Sequence[Sequence[Any]],
    mask: Sequence[bool],
    *,
    student_std: float = 1.0,
    teacher_std: float = 1.0,
) -> float:
    """Diagonal Gaussian KL used as the distillation supervision term."""
    total = 0.0
    count = 0
    s_var = max(float(student_std) ** 2, 1e-8)
    t_var = max(float(teacher_std) ** 2, 1e-8)
    for student, teacher, flag in zip(student_means, teacher_means, mask, strict=True):
        if not flag:
            continue
        left = _as_float_list(student)
        right = _as_float_list(teacher)
        if len(left) != len(right):
            raise ValueError("student and teacher action dimensions must match")
        kl = 0.0
        for mu_s, mu_t in zip(left, right, strict=True):
            kl += 0.5 * (
                (s_var / t_var)
                + ((mu_t - mu_s) ** 2) / t_var
                - 1.0
                + math.log(t_var / s_var)
            )
        total += kl / max(len(left), 1)
        count += 1
    if count == 0:
        return 0.0
    return total / count


def teacher_supervision_mask(
    *,
    expert_id: str,
    selections: Sequence[str | None],
    masks: dict[str, Sequence[bool]],
) -> list[bool]:
    teacher_mask = list(masks.get(expert_id) or [])
    gated: list[bool] = []
    for index, selected in enumerate(selections):
        in_mask = bool(teacher_mask[index]) if index < len(teacher_mask) else False
        gated.append(selected == expert_id and in_mask)
    return gated


def combine_iteration_losses(
    *,
    ppo_loss: float,
    distill_loss: float,
    bc_loss: float,
    distill_coef: float,
    bc_coef: float,
) -> float:
    return float(ppo_loss) + float(distill_coef) * float(distill_loss) + float(bc_coef) * float(bc_loss)


def supervised_batch_losses(
    *,
    student_actions: Sequence[Sequence[Any]],
    teacher_actions: dict[str, Sequence[Sequence[Any]]],
    teacher_means: dict[str, Sequence[Sequence[Any]]],
    student_means: Sequence[Sequence[Any]],
    selections: Sequence[str | None],
    masks: dict[str, Sequence[bool]],
) -> dict[str, Any]:
    distill_total = 0.0
    bc_total = 0.0
    teachers = 0
    per_teacher: dict[str, dict[str, float]] = {}
    for expert_id, actions in teacher_actions.items():
        gated = teacher_supervision_mask(expert_id=expert_id, selections=selections, masks=masks)
        bc = masked_mse(student_actions, actions, gated)
        distill = masked_kl(student_means, teacher_means.get(expert_id) or actions, gated)
        per_teacher[expert_id] = {"bc_loss": bc, "distill_loss": distill, "supervised": float(sum(1 for flag in gated if flag))}
        bc_total += bc
        distill_total += distill
        teachers += 1
    denom = float(teachers or 1)
    return {
        "bc_loss": bc_total / denom,
        "distill_loss": distill_total / denom,
        "teachers": per_teacher,
    }


# -- PET-153 / ORW-61: per-expert reductions --------------------------------------
#
# CPU-safe reference for the torch implementation in distillation_reduction_torch.py.
# ``per_sample`` holds one loss value per sample. Samples enter only when they are
# supervised and carry an expert index in ``range(num_experts)``. Every reduction
# is a masked sum divided by a clamped count, so an expert without samples gives
# exactly 0 and never a 0/0.

REDUCTION_MODES = ("global_mean", "per_expert_mean", "balanced_oversample")


def expert_sums_and_counts(
    per_sample: Sequence[float],
    expert_idx: Sequence[int],
    supervised: Sequence[bool],
    *,
    num_experts: int,
) -> tuple[list[float], list[int]]:
    sums = [0.0] * num_experts
    counts = [0] * num_experts
    for value, index, flag in zip(per_sample, expert_idx, supervised, strict=True):
        if not flag or index < 0 or index >= num_experts:
            continue
        sums[index] += float(value)
        counts[index] += 1
    return sums, counts


def oversample_factors(
    counts: Sequence[int],
    *,
    min_expert_samples: int = 1,
    max_oversample_ratio: float = 1.0,
) -> list[float]:
    """Per-expert sample amplification for ``balanced_oversample``.

    Every expert that has samples is virtually resampled up to the larger of the
    biggest expert's count and ``min_expert_samples``, but never by more than
    ``max_oversample_ratio``. Experts without samples keep factor 1 and add nothing.
    """
    target = max(max(counts, default=0), int(min_expert_samples))
    factors: list[float] = []
    for count in counts:
        if count <= 0:
            factors.append(1.0)
            continue
        factors.append(min(float(max_oversample_ratio), float(target) / float(count)))
    return factors


def reduce_per_expert(
    per_sample: Sequence[float],
    expert_idx: Sequence[int],
    supervised: Sequence[bool],
    *,
    num_experts: int,
    weights: Sequence[float] | None = None,
    mode: str = "global_mean",
    min_expert_samples: int = 1,
    max_oversample_ratio: float = 1.0,
) -> dict[str, Any]:
    """Reduce per-sample losses to one scalar plus per-expert diagnostics.

    ``global_mean``: sum_i w_{e(i)} l_i / n, one mean over all supervised samples.
    ``per_expert_mean``: sum_e w_e * mean_{i in e} l_i. Each expert is averaged
        first, so a rare expert is not diluted by a large one.
    ``balanced_oversample``: weighted global mean where expert e's samples are
        counted ``r_e`` times, r_e from ``oversample_factors``.
    ``expert_mean`` is the unweighted per-expert mean (0 when the expert has no samples).
    """
    if mode not in REDUCTION_MODES:
        raise ValueError(f"unknown reduction mode {mode!r}")
    weight_list = [1.0] * num_experts if weights is None else [float(item) for item in weights]
    if len(weight_list) != num_experts:
        raise ValueError("weights must have one entry per expert")
    sums, counts = expert_sums_and_counts(per_sample, expert_idx, supervised, num_experts=num_experts)
    expert_mean = [sums[e] / max(counts[e], 1) for e in range(num_experts)]
    if mode == "global_mean":
        total = sum(weight_list[e] * sums[e] for e in range(num_experts)) / max(sum(counts), 1)
    elif mode == "per_expert_mean":
        total = sum(weight_list[e] * expert_mean[e] for e in range(num_experts))
    else:
        factors = oversample_factors(
            counts, min_expert_samples=min_expert_samples, max_oversample_ratio=max_oversample_ratio
        )
        effective = sum(factors[e] * counts[e] for e in range(num_experts))
        total = sum(weight_list[e] * factors[e] * sums[e] for e in range(num_experts)) / max(effective, 1.0)
    return {"loss": total, "expert_mean": expert_mean, "counts": counts, "sums": sums}
