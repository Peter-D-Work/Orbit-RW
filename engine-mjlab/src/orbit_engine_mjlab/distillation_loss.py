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
