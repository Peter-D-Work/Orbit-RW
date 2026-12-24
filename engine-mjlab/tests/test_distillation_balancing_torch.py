"""Torch tests for per-expert reductions and the decoupled distill optimizer (PET-153).

Needs torch only (CPU is enough, CUDA adds a host-sync check). Skipped in the CPU-only CI group,
where the same math is covered by test_distillation_balancing.py through the pure-Python reference.
"""

from __future__ import annotations

import copy
import math
import random

import pytest

torch = pytest.importorskip("torch")

from orbit_engine_mjlab.distillation_config import distill_learning_rate  # noqa: E402
from orbit_engine_mjlab.distillation_loss import reduce_per_expert as reference  # noqa: E402
from orbit_engine_mjlab.distillation_reduction_torch import (  # noqa: E402
    DistillOptimizer,
    reduce_per_expert,
    sanitize_for_loss,
)

MODES = ("global_mean", "per_expert_mean", "balanced_oversample")


@pytest.mark.parametrize("mode", MODES)
def test_torch_reduction_matches_the_reference(mode: str) -> None:
    rng = random.Random(1)
    for _ in range(60):
        n, experts = rng.randint(1, 40), 3
        per_sample = [rng.random() for _ in range(n)]
        idx = [rng.randint(-1, experts - 1) for _ in range(n)]
        sup = [rng.random() < 0.8 for _ in range(n)]
        weights = [rng.random() * 2 for _ in range(experts)]
        kwargs = dict(min_expert_samples=3, max_oversample_ratio=4.0)
        expected = reference(per_sample, idx, sup, num_experts=experts, weights=weights, mode=mode, **kwargs)
        values = torch.tensor(per_sample, dtype=torch.float64, requires_grad=True)
        got = reduce_per_expert(
            values, torch.tensor(idx), torch.tensor(sup), num_experts=experts,
            weights=torch.tensor(weights, dtype=torch.float64), mode=mode, **kwargs,
        )
        assert got.loss.item() == pytest.approx(expected["loss"], abs=1e-12)
        assert got.counts.tolist() == expected["counts"]
        got.loss.backward()
        assert torch.isfinite(values.grad).all()


@pytest.mark.parametrize("mode", MODES)
def test_empty_expert_gives_exactly_zero_loss_and_finite_gradients(mode: str) -> None:
    student = torch.randn(8, 2, requires_grad=True)
    teacher = torch.randn(8, 2)
    per_sample = (student - teacher).pow(2).mean(-1)
    idx = torch.zeros(8, dtype=torch.long)
    weights = torch.ones(3)
    for supervised in (torch.ones(8, dtype=torch.bool), torch.zeros(8, dtype=torch.bool)):
        out = reduce_per_expert(per_sample, idx, supervised, num_experts=3, weights=weights, mode=mode)
        assert out.sums[1].item() == 0.0 and out.sums[2].item() == 0.0
        assert torch.isfinite(out.loss)
        student.grad = None
        out.loss.backward(retain_graph=True)
        assert torch.isfinite(student.grad).all()
        if not supervised.any():
            assert out.loss.item() == 0.0 and student.grad.abs().sum().item() == 0.0


def test_nan_on_unsupervised_rows_cannot_leak_into_loss_or_gradient() -> None:
    student = torch.randn(6, 2, requires_grad=True)
    teacher = torch.randn(6, 2)
    teacher[3:] = float("nan")
    std = torch.full((6, 2), 1.0, requires_grad=True)
    supervised = torch.tensor([True, True, True, False, False, False])
    s_mean, s_std, t_mean = sanitize_for_loss(supervised, student, std, teacher, fill=(0.0, 1.0, 0.0))
    per_sample = (s_mean - t_mean).pow(2).mean(-1) * s_std.mean(-1)
    out = reduce_per_expert(per_sample, torch.zeros(6, dtype=torch.long), supervised, num_experts=2,
                            weights=torch.ones(2), mode="per_expert_mean")
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert torch.isfinite(student.grad).all() and torch.isfinite(std.grad).all()
    assert student.grad[3:].abs().sum().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for the sync check")
@pytest.mark.parametrize("mode", MODES)
def test_reductions_do_not_synchronize_the_host(mode: str) -> None:
    device = "cuda"
    student = torch.randn(256, 4, device=device, requires_grad=True)
    teacher = torch.randn(256, 4, device=device)
    idx = torch.randint(-1, 3, (256,), device=device)
    supervised = torch.rand(256, device=device) > 0.3
    weights = torch.ones(3, device=device)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        s, t = sanitize_for_loss(supervised, student, teacher, fill=(0.0, 0.0))
        out = reduce_per_expert((s - t).pow(2).mean(-1), idx, supervised, num_experts=3, weights=weights,
                                mode=mode, min_expert_samples=4, max_oversample_ratio=8.0)
        out.loss.backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.isfinite(student.grad).all()


# -- synthetic 99% / 1% imbalance on a small network ---------------------------------


def _train_rare_expert(mode: str, *, ratio: float = 100.0, steps: int = 60, seed: int = 7) -> tuple[float, float]:
    torch.manual_seed(seed)
    n = 400
    experts = torch.zeros(n, dtype=torch.long)
    experts[::100] = 1  # 4 of 400 samples (1%) belong to the rare expert
    x = torch.randn(n, 6)
    x[:, 0] = torch.where(experts == 1, 1.5, -0.3) + 0.05 * torch.randn(n)
    target = torch.where(experts.unsqueeze(1) == 1, torch.full((n, 2), 1.0), torch.full((n, 2), -1.0))
    net = torch.nn.Sequential(torch.nn.Linear(6, 16), torch.nn.Tanh(), torch.nn.Linear(16, 2))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    everyone = torch.ones(n, dtype=torch.bool)
    for _ in range(steps):
        per_sample = (net(x) - target).pow(2).mean(-1)
        loss = reduce_per_expert(per_sample, experts, everyone, num_experts=2, weights=torch.ones(2), mode=mode,
                                 max_oversample_ratio=ratio).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = reduce_per_expert((net(x) - target).pow(2).mean(-1), experts, everyone, num_experts=2,
                                  weights=torch.ones(2), mode="per_expert_mean")
    means = (final.sums / final.counts).tolist()
    return means[1], means[0]


def test_rare_expert_bc_loss_is_not_drowned_out_by_balanced_modes() -> None:
    results = {mode: _train_rare_expert(mode) for mode in MODES}
    capped = _train_rare_expert("balanced_oversample", ratio=10.0)
    print("\nAC2 rare-expert BC loss after 60 steps (main-expert loss in parentheses):",
          {mode: (round(r, 5), round(m, 5)) for mode, (r, m) in results.items()},
          "oversample ratio cap 10:", (round(capped[0], 5), round(capped[1], 5)))
    control_rare, control_main = results["global_mean"]
    # Control: under a single global mean the rare expert keeps most of its initial loss (about 4.0).
    assert control_rare > 1.0
    assert results["per_expert_mean"][0] < 0.25 * control_rare
    assert results["balanced_oversample"][0] < 0.25 * control_rare
    # A tight cap bounds the amplification: better than the control, weaker than full balancing.
    assert results["balanced_oversample"][0] < capped[0] < control_rare
    assert all(math.isfinite(v) for pair in (*results.values(), capped) for v in pair)


# -- decoupled optimizer ---------------------------------------------------------------


def _actor() -> torch.nn.Module:
    torch.manual_seed(0)

    class Actor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Linear(3, 2)
            self.std_param = torch.nn.Parameter(torch.ones(2))

    return Actor()


def _loss(actor: torch.nn.Module) -> torch.Tensor:
    x = torch.linspace(-1, 1, 12).reshape(4, 3)
    return actor.net(x).pow(2).mean() + actor.std_param.pow(2).mean()


def test_distill_optimizer_follows_its_schedule_and_ignores_other_learning_rates() -> None:
    cfg = {"mode": "decoupled", "learning_rate": 1e-2, "lr_schedule": "linear", "min_learning_rate": 1e-3}
    actor = _actor()
    ppo_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    distill = DistillOptimizer(actor, cfg, total_steps=10, fallback_max_grad_norm=1.0)
    used = []
    for step in range(10):
        for group in ppo_optimizer.param_groups:
            group["lr"] = 1e-5  # PPO adaptive KL throttling must not matter
        used.append(distill.step(_loss(actor)))
    assert used == [distill_learning_rate(cfg, step, 10) for step in range(10)]
    assert used[0] == 1e-2 and used[-1] > 1e-3
    assert [g["lr"] for g in ppo_optimizer.param_groups] == [1e-5]


def test_save_load_continue_equals_uninterrupted_run() -> None:
    cfg = {"mode": "decoupled", "learning_rate": 1e-2, "lr_schedule": "cosine", "min_learning_rate": 1e-4,
           "weight_decay": 0.01, "max_grad_norm": 0.5}

    def run(actor, opt, steps):
        for _ in range(steps):
            opt.step(_loss(actor))

    straight = _actor()
    opt_a = DistillOptimizer(straight, cfg, total_steps=20, fallback_max_grad_norm=1.0)
    run(straight, opt_a, 20)

    first = _actor()
    opt_b = DistillOptimizer(first, cfg, total_steps=20, fallback_max_grad_norm=1.0)
    run(first, opt_b, 8)
    saved_model, saved_opt = copy.deepcopy(first.state_dict()), copy.deepcopy(opt_b.state_dict())
    assert saved_opt["step_count"] == 8

    resumed = _actor()
    resumed.load_state_dict(saved_model)
    opt_c = DistillOptimizer(resumed, cfg, total_steps=20, fallback_max_grad_norm=1.0)
    opt_c.load_state_dict(saved_opt)
    run(resumed, opt_c, 12)
    for key, value in straight.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key]), key
    assert opt_c.step_count == opt_a.step_count == 20

    # Without restoring state the schedule restarts at its initial rate, which is the documented
    # behaviour of a warm start (distillation runs reject resume).
    restarted = DistillOptimizer(_actor(), cfg, total_steps=20, fallback_max_grad_norm=1.0)
    assert restarted.learning_rate_at(restarted.step_count) == 1e-2


def test_std_parameter_stays_positive_after_a_huge_step() -> None:
    actor = _actor()
    opt = DistillOptimizer(actor, {"mode": "decoupled", "learning_rate": 1.0}, total_steps=5, fallback_max_grad_norm=1e6)
    for _ in range(5):
        opt.step(actor.std_param.sum() * 1e3)  # pushes std downwards
    assert (actor.std_param > 0).all() and torch.isfinite(actor.std_param).all()


def test_extreme_accepted_settings_stay_finite() -> None:
    actor = _actor()
    cfg = {"mode": "decoupled", "learning_rate": 1.0, "weight_decay": 1.0, "max_grad_norm": 1e-300}
    opt = DistillOptimizer(actor, cfg, total_steps=50, fallback_max_grad_norm=1.0)
    for _ in range(50):
        opt.step(_loss(actor) * 1e6)
    assert all(torch.isfinite(p).all() for p in actor.parameters())


def test_non_finite_rows_that_are_excluded_cannot_reach_sums_or_gradients() -> None:
    values = torch.tensor([1.0, 2.0, float("nan"), 4.0], requires_grad=True)
    idx = torch.tensor([0, 1, -1, 1])
    supervised = torch.ones(4, dtype=torch.bool)
    expected = reference([1.0, 2.0, 0.0, 4.0], [0, 1, -1, 1], [True] * 4, num_experts=2, mode="global_mean")
    for mode in MODES:
        out = reduce_per_expert(values, idx, supervised, num_experts=2, weights=torch.ones(2), mode=mode)
        assert out.sums.tolist() == expected["sums"] == [1.0, 6.0]
        assert out.counts.tolist() == [1.0, 2.0]
        assert torch.isfinite(out.loss)
        values.grad = None
        out.loss.backward()
        assert torch.isfinite(values.grad).all() and values.grad[2].item() == 0.0
    inf_row = torch.tensor([1.0, float("inf")])
    out = reduce_per_expert(inf_row, torch.tensor([0, 0]), torch.tensor([True, False]), num_experts=1,
                            weights=torch.ones(1), mode="per_expert_mean")
    assert out.loss.item() == 1.0


def test_only_the_raw_std_parameter_is_clamped_never_log_std() -> None:
    class Scalar(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.distribution = torch.nn.Module()
            self.distribution.std_param = torch.nn.Parameter(torch.ones(2))

    class LogStd(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.distribution = torch.nn.Module()
            self.distribution.log_std_param = torch.nn.Parameter(torch.full((2,), -2.0))

    cfg = {"mode": "decoupled", "learning_rate": 1.0}
    scalar, log_std = Scalar(), LogStd()
    for module, param in ((scalar, scalar.distribution.std_param), (log_std, log_std.distribution.log_std_param)):
        opt = DistillOptimizer(module, cfg, total_steps=3, fallback_max_grad_norm=1e6)
        opt.step(param.sum() * 1e3)  # large push downwards
    assert (scalar.distribution.std_param > 0).all()
    assert scalar.distribution.std_param.min().item() == pytest.approx(1e-6)
    # A log-std of -2 moved by Adam (lr 1) lands near -3, nowhere near the 1e-6 clamp value.
    assert torch.allclose(log_std.distribution.log_std_param, torch.full((2,), -3.0), atol=0.05)


def test_updates_are_spread_evenly_and_a_single_update_is_centered() -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.distillation import _distill_updates_for_minibatch as spread

    for minibatches in (1, 4, 20):
        for updates in (1, 3, 7, 20, 40, 10000):
            counts = [spread(i, updates, minibatches) for i in range(minibatches)]
            assert sum(counts) == updates and min(counts) >= 0
            assert max(counts) - min(counts) <= 1 + updates // minibatches
    assert [spread(i, 1, 20) for i in range(20)].index(1) == 9
