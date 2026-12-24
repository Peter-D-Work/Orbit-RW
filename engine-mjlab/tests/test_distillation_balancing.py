"""CPU-safe tests for per-expert balancing math, schedules and config validation (PET-153).

No torch, mjlab or warp: this module must run in the CPU-only CI group.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from orbit_engine_mjlab.algorithms.registry import DISTILLATION_HYPERPARAMETER_KEYS
from orbit_engine_mjlab.distillation_config import (
    effective_distillation_settings,
    check_distillation_expert_ids,
    distill_learning_rate,
    student_ppo_algorithm,
    validate_distillation_config,
)
from orbit_engine_mjlab.distillation_loss import (
    masked_mse,
    oversample_factors,
    reduce_per_expert,
)
from orbit_engine_mjlab.smoke_spec import SpecRejected

_CASES = json.loads(
    (Path(__file__).resolve().parents[2] / "backend" / "tests" / "fixtures" / "distillation_balancing_cases.json")
    .read_text(encoding="utf-8")
)
_BASE = {"distill_coef": 1.0, "bc_coef": 1.0}


def _validate(hyperparameters: dict, experts: list[str]) -> dict:
    resolved = validate_distillation_config(
        {"algorithm": "distillation", "hyperparameters": {**_BASE, **hyperparameters}}
    )
    check_distillation_expert_ids(resolved, experts)
    return resolved


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_boundary_cases_match_shared_expectation(case) -> None:
    # backend/tests/test_distillation_balancing.py asserts the same expectations for the
    # control-plane validator, so both validators must agree on every case.
    if case["valid"]:
        _validate(case["hyperparameters"], case["experts"])
    else:
        with pytest.raises(SpecRejected) as info:
            _validate(case["hyperparameters"], case["experts"])
        assert info.value.target.startswith("algorithm.hyperparameters.")


def test_registry_declares_new_keys_and_student_profile_drops_them() -> None:
    for key in ("expert_weights", "sample_balancing", "distill_optimizer"):
        assert key in DISTILLATION_HYPERPARAMETER_KEYS
    resolved = _validate(
        {
            "expert_weights": {"expert_a": {"bc_weight": 2}},
            "sample_balancing": {"mode": "per_expert_mean"},
            "distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3},
        },
        ["expert_a", "expert_b"],
    )
    student = student_ppo_algorithm(resolved)
    assert student["algorithm"] == "rsl_rl_ppo"
    assert set(student["hyperparameters"]) == set()


def test_unset_fields_are_omitted_and_legacy_payload_is_unchanged() -> None:
    legacy = {
        "id": "distillation_default",
        "algorithm": "distillation",
        "hyperparameters": {"learning_rate": 3e-4, "num_steps_per_env": 8, "distill_coef": 1.0, "bc_coef": 0.5},
    }
    resolved = validate_distillation_config(legacy)
    assert resolved == {
        "id": "distillation_default",
        "algorithm": "distillation",
        "hyperparameters": {"learning_rate": 3e-4, "num_steps_per_env": 8, "distill_coef": 1.0, "bc_coef": 0.5},
    }
    assert "null" not in json.dumps(resolved) and "None" not in repr(resolved)
    assert student_ppo_algorithm(legacy)["hyperparameters"] == {"learning_rate": 3e-4, "num_steps_per_env": 8}
    partial = _validate({"sample_balancing": {"mode": "per_expert_mean"}}, ["expert_a"])
    assert set(partial["hyperparameters"]) == {"distill_coef", "bc_coef", "sample_balancing"}
    assert partial["hyperparameters"]["sample_balancing"] == {"mode": "per_expert_mean"}


def test_resolved_values_are_normalized_numbers() -> None:
    resolved = _validate(
        {
            "expert_weights": {"expert_a": {"bc_weight": 2}},
            "sample_balancing": {"mode": "balanced_oversample", "max_oversample_ratio": 4},
        },
        ["expert_a"],
    )["hyperparameters"]
    assert resolved["expert_weights"] == {"expert_a": {"bc_weight": 2.0}}
    assert isinstance(resolved["expert_weights"]["expert_a"]["bc_weight"], float)
    assert resolved["sample_balancing"] == {"mode": "balanced_oversample", "max_oversample_ratio": 4.0}


def test_modules_stay_cpu_only() -> None:
    import ast

    import orbit_engine_mjlab.distillation_config as config
    import orbit_engine_mjlab.distillation_loss as loss

    for module in (config, loss):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imported = {
            (node.module or "").split(".")[0] if isinstance(node, ast.ImportFrom) else alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in (node.names if isinstance(node, ast.Import) else [None])
        }
        assert not ({"torch", "mjlab", "warp", "rsl_rl"} & imported)


# -- learning-rate schedules ------------------------------------------------------


def test_lr_schedules_follow_their_own_position() -> None:
    constant = {"learning_rate": 1e-3}
    assert [distill_learning_rate(constant, step, 100) for step in (0, 50, 99, 500)] == [1e-3] * 4
    linear = {"learning_rate": 1e-3, "lr_schedule": "linear", "min_learning_rate": 1e-4}
    assert distill_learning_rate(linear, 0, 100) == pytest.approx(1e-3)
    assert distill_learning_rate(linear, 50, 100) == pytest.approx(5.5e-4)
    assert distill_learning_rate(linear, 100, 100) == pytest.approx(1e-4)
    assert distill_learning_rate(linear, 10_000, 100) == pytest.approx(1e-4)
    cosine = {"learning_rate": 1e-3, "lr_schedule": "cosine"}
    values = [distill_learning_rate(cosine, step, 100) for step in range(101)]
    assert values[0] == pytest.approx(1e-3) and values[100] == pytest.approx(0.0, abs=1e-12)
    assert values[50] == pytest.approx(5e-4)
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert all(0.0 <= value <= 1e-3 for value in values)


def test_lr_schedule_never_depends_on_anything_but_step_and_total() -> None:
    cfg = {"learning_rate": 5e-4, "lr_schedule": "cosine", "min_learning_rate": 1e-5}
    assert distill_learning_rate(cfg, 7, 40) == distill_learning_rate(dict(cfg), 7, 40)
    assert distill_learning_rate(cfg, 0, 0) == pytest.approx(5e-4)


# -- reduction math ----------------------------------------------------------------


def test_global_mean_matches_masked_mse_and_ignores_unsupervised() -> None:
    rng = random.Random(3)
    student = [[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(30)]
    teacher = [[rng.uniform(-1, 1), rng.uniform(-1, 1)] for _ in range(30)]
    mask = [rng.random() < 0.6 for _ in range(30)]
    experts = [rng.randrange(3) for _ in range(30)]
    per_sample = [sum((a - b) ** 2 for a, b in zip(s, t)) / 2 for s, t in zip(student, teacher)]
    reduced = reduce_per_expert(per_sample, experts, mask, num_experts=3, mode="global_mean")
    assert reduced["loss"] == pytest.approx(masked_mse(student, teacher, mask), rel=1e-12)
    assert sum(reduced["counts"]) == sum(mask)


def test_per_expert_mean_is_weighted_sum_of_expert_means() -> None:
    per_sample = [1.0, 3.0, 10.0, 0.5]
    experts = [0, 0, 1, 2]
    mask = [True, True, True, False]
    reduced = reduce_per_expert(
        per_sample, experts, mask, num_experts=3, weights=[1.0, 0.5, 9.0], mode="per_expert_mean"
    )
    assert reduced["expert_mean"] == [2.0, 10.0, 0.0]
    assert reduced["counts"] == [2, 1, 0]
    assert reduced["loss"] == pytest.approx(2.0 + 0.5 * 10.0)


def test_global_mean_weights_scale_each_experts_samples() -> None:
    reduced = reduce_per_expert(
        [1.0, 1.0, 4.0], [0, 0, 1], [True] * 3, num_experts=2, weights=[2.0, 0.0], mode="global_mean"
    )
    assert reduced["loss"] == pytest.approx((2.0 * 2.0) / 3.0)


@pytest.mark.parametrize("mode", ["global_mean", "per_expert_mean", "balanced_oversample"])
def test_expert_without_samples_gives_exactly_zero_and_no_nan(mode: str) -> None:
    per_sample = [0.7, 0.2]
    reduced = reduce_per_expert(per_sample, [0, 0], [True, True], num_experts=3, mode=mode)
    assert reduced["expert_mean"][1] == 0.0 and reduced["expert_mean"][2] == 0.0
    assert math.isfinite(reduced["loss"])
    empty = reduce_per_expert(per_sample, [0, 1], [False, False], num_experts=3, mode=mode)
    assert empty["loss"] == 0.0 and empty["counts"] == [0, 0, 0]
    none_assigned = reduce_per_expert(per_sample, [-1, 7], [True, True], num_experts=3, mode=mode)
    assert none_assigned["loss"] == 0.0


def test_oversample_factors_are_bounded_and_deterministic() -> None:
    assert oversample_factors([99, 1], max_oversample_ratio=1e6) == [1.0, 99.0]
    assert oversample_factors([99, 1], max_oversample_ratio=10.0) == [1.0, 10.0]
    assert oversample_factors([99, 1], max_oversample_ratio=1.0) == [1.0, 1.0]
    assert oversample_factors([0, 5, 0], max_oversample_ratio=4.0) == [1.0, 1.0, 1.0]
    assert oversample_factors([4, 1], min_expert_samples=8, max_oversample_ratio=100.0) == [2.0, 8.0]
    assert oversample_factors([4, 1], min_expert_samples=8, max_oversample_ratio=3.0) == [2.0, 3.0]
    for counts in ([50, 3, 0, 1], [1], []):
        for ratio in (1.0, 2.5, 10.0):
            for factor in oversample_factors(counts, max_oversample_ratio=ratio):
                assert 1.0 <= factor <= ratio


def test_oversample_amplification_is_bounded_so_one_sample_cannot_dominate() -> None:
    per_sample = [0.0] * 99 + [1000.0]
    experts = [0] * 99 + [1]
    mask = [True] * 100
    capped = reduce_per_expert(
        per_sample, experts, mask, num_experts=2, mode="balanced_oversample", max_oversample_ratio=5.0
    )
    # The rare sample is counted at most 5 times in a virtual batch of 99 + 5.
    assert capped["loss"] == pytest.approx(5.0 * 1000.0 / (99 + 5))
    uncapped = reduce_per_expert(
        per_sample, experts, mask, num_experts=2, mode="balanced_oversample", max_oversample_ratio=1e6
    )
    assert uncapped["loss"] == pytest.approx(0.5 * 1000.0)
    assert capped["loss"] < uncapped["loss"]


def test_reference_loss_is_linear_in_samples_with_effective_weights() -> None:
    rng = random.Random(11)
    n = 25
    experts = [rng.randrange(3) for _ in range(n)]
    mask = [rng.random() < 0.7 for _ in range(n)]
    weights = [1.0, 2.0, 0.5]
    for mode in ("global_mean", "per_expert_mean", "balanced_oversample"):
        kwargs = dict(num_experts=3, weights=weights, mode=mode, max_oversample_ratio=3.0)
        values = [rng.random() for _ in range(n)]
        total = reduce_per_expert(values, experts, mask, **kwargs)["loss"]
        effective = [
            reduce_per_expert([1.0 if j == i else 0.0 for j in range(n)], experts, mask, **kwargs)["loss"]
            for i in range(n)
        ]
        assert total == pytest.approx(sum(w * v for w, v in zip(effective, values)))
        assert all(w >= 0.0 for w in effective)


def test_invalid_reference_arguments_are_rejected() -> None:
    with pytest.raises(ValueError):
        reduce_per_expert([1.0], [0], [True], num_experts=1, mode="bogus")
    with pytest.raises(ValueError):
        reduce_per_expert([1.0], [0], [True], num_experts=2, weights=[1.0], mode="global_mean")


# -- synthetic 99% / 1% imbalance on a CPU-only model -------------------------------


def _rare_expert_bc(mode: str, *, steps: int = 60, seed: int = 5) -> tuple[float, float]:
    """Gradient descent on one shared bias fitting two expert targets, via effective weights.

    The reduction itself is linear in the per-sample losses, so the exact gradient of
    sum_i g_i * (b - t_i)^2 is available from the reference reduction's effective weights.
    Returns (rare expert loss, main expert loss) after ``steps`` updates.
    """
    rng = random.Random(seed)
    n = 200
    experts = [1 if i % 100 == 0 else 0 for i in range(n)]  # 99% main, 1% rare
    rng.shuffle(experts)
    targets = [0.0 if e == 0 else 1.0 for e in experts]
    mask = [True] * n
    bias, lr = 0.0, 0.25
    kwargs = dict(num_experts=2, mode=mode, max_oversample_ratio=1000.0)
    for _ in range(steps):
        base = [(bias - t) ** 2 for t in targets]
        loss0 = reduce_per_expert(base, experts, mask, **kwargs)["loss"]
        grad = 0.0
        for i in range(n):
            unit = [1.0 if j == i else 0.0 for j in range(n)]
            weight = reduce_per_expert(unit, experts, mask, **kwargs)["loss"]
            grad += weight * 2.0 * (bias - targets[i])
        bias -= lr * grad
        assert math.isfinite(loss0)
    final = reduce_per_expert([(bias - t) ** 2 for t in targets], experts, mask, **kwargs)
    return final["expert_mean"][1], final["expert_mean"][0]


def test_rare_expert_loss_is_drowned_by_global_mean_but_not_by_new_modes() -> None:
    control_rare, control_main = _rare_expert_bc("global_mean")
    per_expert_rare, _ = _rare_expert_bc("per_expert_mean")
    oversample_rare, _ = _rare_expert_bc("balanced_oversample")
    # Control: a single shared bias tracks the 99% expert, so the rare expert stays near its initial loss of 1.
    assert control_rare > 0.9 and control_main < 0.01
    # With per-expert reduction the rare expert gets an equal share of the gradient.
    assert per_expert_rare < 0.5 * control_rare
    assert oversample_rare < 0.5 * control_rare


# -- effective defaults record ----------------------------------------------------


def test_effective_settings_fill_defaults_only_for_present_keys() -> None:
    kwargs = dict(default_updates_per_iteration=20, default_max_grad_norm=1.0)
    assert effective_distillation_settings({"distill_coef": 1.0}, **kwargs) == {}
    assert effective_distillation_settings({"sample_balancing": {"mode": "per_expert_mean"}}, **kwargs) == {
        "sample_balancing": {"mode": "per_expert_mean"}
    }
    implicit = effective_distillation_settings(
        {"sample_balancing": {"mode": "balanced_oversample"},
         "distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3, "lr_schedule": "cosine"},
         "expert_weights": {"expert_a": {"bc_weight": 3}}},
        **kwargs,
    )
    explicit = effective_distillation_settings(
        {"sample_balancing": {"mode": "balanced_oversample", "min_expert_samples_per_minibatch": 1,
                              "max_oversample_ratio": 10.0},
         "distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3, "lr_schedule": "cosine",
                               "min_learning_rate": 0.0, "weight_decay": 0.0, "max_grad_norm": 1.0,
                               "updates_per_iteration": 20},
         "expert_weights": {"expert_a": {"bc_weight": 3.0, "distill_weight": 1.0}}},
        **kwargs,
    )
    assert implicit == explicit
    assert implicit["expert_weights"] == {"expert_a": {"bc_weight": 3.0, "distill_weight": 1.0}}
    assert implicit["distill_optimizer"]["min_learning_rate"] == 0.0
    shared = effective_distillation_settings({"distill_optimizer": {"mode": "shared"}}, **kwargs)
    assert shared == {"distill_optimizer": {"mode": "shared"}}
