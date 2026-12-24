"""CUDA end-to-end checks for per-expert balancing and the decoupled distill optimizer (PET-153).

Not part of required GitHub CI. Runs a tiny two-teacher distillation on the local GPU.
"""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required")]

from test_distillation_rules_gpu import _setup_run  # noqa: E402

ITERATIONS = 3
LEGACY_ROW_KEYS = {"iteration", "reward", "episode_length", "fps", "ppo_loss", "distill_loss", "bc_loss", "mask_coverage"}
NEW_ROW_KEYS = {"per_expert_bc_loss", "per_expert_distill_loss", "ppo_lr", "distill_lr"}
NUM_MINI_BATCH_UPDATES = None  # resolved from the runner defaults inside the helper below


def _force_rare_routing():
    """Route env 0 to the second expert on every fourth step and everything else to the first.

    The arm fixture has no observation that varies per environment, so imbalance is injected
    into the rule result. Training, loss reduction and metrics see an ordinary routed batch.
    """
    from dataclasses import replace

    from orbit_engine_mjlab.expert_rules_torch import VectorizedExpertRules

    original = VectorizedExpertRules.evaluate_step
    calls = {"n": 0}

    def patched(self, obs):
        routed, when_masks = original(self, obs)
        n_env = routed.selected.shape[0]
        selected = torch.zeros_like(routed.selected)
        if calls["n"] % 4 == 0:
            selected[0] = 1
        calls["n"] += 1
        masks = torch.zeros_like(routed.masks)
        masks[selected, torch.arange(n_env, device=selected.device)] = True
        coverage = masks.to(routed.coverage.dtype).mean(dim=1)
        return replace(routed, selected=selected, masks=masks, coverage=coverage), when_masks

    VectorizedExpertRules.evaluate_step = patched
    return lambda: setattr(VectorizedExpertRules, "evaluate_step", original)


def _run(tmp_path: Path, hyperparameters: dict | None = None, *, iterations: int = ITERATIONS,
         force_ppo_lr_down: bool = False, seed: int = 0, rare: bool = True, warm: bool = False):
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter
    from orbit_engine_mjlab.translate import build_env_cfg

    tmp_path.mkdir(parents=True, exist_ok=True)
    # Seed before _setup_run: it draws the teacher weights from the global RNG, so an unseeded
    # setup would give every run different teachers.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    smoke, task, teachers, rules, out, warm_spec, _, _ = _setup_run(tmp_path, with_transforms=False, warm=warm)
    algorithm = deepcopy(smoke.algorithm)
    algorithm["hyperparameters"] = {**algorithm["hyperparameters"], **(hyperparameters or {})}
    import orbit_engine_mjlab.distillation as module

    original_runner = module.MjlabOnPolicyRunner
    if force_ppo_lr_down:
        class _Runner(original_runner):  # type: ignore[misc, valid-type]
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.alg.desired_kl = 1e-12  # every mini-batch exceeds 2x the target, so PPO divides its LR

        module.MjlabOnPolicyRunner = _Runner
    restore = _force_rare_routing() if rare else (lambda: None)
    try:
        result = DistillationAdapter().train(
            env_cfg=build_env_cfg(smoke), max_iterations=iterations, seed=seed, output_dir=out,
            algorithm=algorithm, save_interval=1, device="cuda:0", load_mode="warm_start" if warm else "train",
            spec=smoke, teachers=teachers, expert_rule_config=rules, task_revision=task,
            warm_start_teacher=warm_spec,
        )
    finally:
        restore()
        module.MjlabOnPolicyRunner = original_runner
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return result, metrics, out


def _state(result: dict) -> dict:
    payload = torch.load(Path(result["checkpoint_path"]), map_location="cpu", weights_only=False)
    return payload


def test_explicit_default_modes_are_bit_identical_to_a_run_without_the_new_fields(tmp_path: Path) -> None:
    result_a, rows_a, out_a = _run(tmp_path / "a", None, iterations=4, rare=False)
    result_b, rows_b, out_b = _run(
        tmp_path / "b",
        {"sample_balancing": {"mode": "global_mean"}, "distill_optimizer": {"mode": "shared"}},
        iterations=4,
        rare=False,
    )
    assert all(set(row) == LEGACY_ROW_KEYS for row in rows_a)
    assert all(set(row) == LEGACY_ROW_KEYS | NEW_ROW_KEYS for row in rows_b)
    for left, right in zip(rows_a, rows_b, strict=True):
        for key in ("ppo_loss", "distill_loss", "bc_loss", "reward", "episode_length", "mask_coverage"):
            assert left[key] == right[key], key
        assert right["distill_lr"] == right["ppo_lr"]
    state_a, state_b = _state(result_a), _state(result_b)
    assert set(state_a) == set(state_b)
    for key, value in state_a["actor_state_dict"].items():
        assert torch.equal(value, state_b["actor_state_dict"][key]), key
    lineage_a = json.loads((out_a / "distillation_lineage.json").read_text(encoding="utf-8"))
    assert set(lineage_a["algorithm"]["hyperparameters"]) == {
        "learning_rate", "num_steps_per_env", "distill_coef", "bc_coef", "actor_hidden_dims", "critic_hidden_dims"
    }
    manifest = json.loads((out_a / "run_manifest.json").read_text(encoding="utf-8")) if (out_a / "run_manifest.json").exists() else None
    if manifest is not None:
        assert "sample_balancing" not in json.dumps(manifest)


@pytest.mark.parametrize("mode", ["global_mean", "per_expert_mean", "balanced_oversample"])
def test_modes_train_with_rare_expert_and_empty_minibatches(tmp_path: Path, mode: str) -> None:
    result, rows, _ = _run(
        tmp_path,
        {
            "expert_weights": {"recovery_teacher": {"bc_weight": 2.0, "distill_weight": 0.5}},
            "sample_balancing": {"mode": mode} if mode != "balanced_oversample"
            else {"mode": mode, "min_expert_samples_per_minibatch": 2, "max_oversample_ratio": 4.0},
        },
    )
    assert result["finite"] is True
    assert len(rows) == ITERATIONS
    for row in rows:
        assert LEGACY_ROW_KEYS <= set(row) and NEW_ROW_KEYS <= set(row)
        assert set(row["per_expert_bc_loss"]) == {"walk_teacher", "recovery_teacher"}
        values = [row["ppo_loss"], row["distill_loss"], row["bc_loss"], *row["per_expert_bc_loss"].values(),
                  *row["per_expert_distill_loss"].values()]
        assert all(math.isfinite(v) for v in values)
        assert row["per_expert_bc_loss"]["walk_teacher"] > 0.0
    assert any(row["per_expert_bc_loss"]["recovery_teacher"] > 0.0 for row in rows)


def _expected_last_lrs(cfg: dict, iterations: int, updates_per_iteration: int) -> list[float]:
    from orbit_engine_mjlab.distillation_config import distill_learning_rate

    total = iterations * updates_per_iteration
    return [distill_learning_rate(cfg, (i + 1) * updates_per_iteration - 1, total) for i in range(iterations)]


def test_decoupled_distill_lr_ignores_ppo_adaptive_kl_throttling(tmp_path: Path) -> None:
    cfg = {"mode": "decoupled", "learning_rate": 2e-3, "lr_schedule": "cosine", "min_learning_rate": 1e-4,
           "updates_per_iteration": 6}
    iterations = 4
    result, rows, _ = _run(tmp_path, {"distill_optimizer": cfg}, iterations=iterations, force_ppo_lr_down=True)
    assert result["finite"] is True
    ppo = [row["ppo_lr"] for row in rows]
    distill = [row["distill_lr"] for row in rows]
    assert all(a >= b for a, b in zip(ppo, ppo[1:])), ppo  # PPO adaptive KL throttles down to its floor
    assert ppo[-1] <= 1e-5 * (1 + 1e-9) and ppo[0] < 3e-4 / 10.0
    assert distill == pytest.approx(_expected_last_lrs(cfg, iterations, 6), rel=1e-12)
    assert max(distill) > 100.0 * ppo[-1]  # the distill rate is not dragged down with the PPO rate
    print("\nAC3 decoupled ppo_lr:", ppo, "distill_lr:", distill)


def test_shared_mode_still_follows_the_ppo_learning_rate(tmp_path: Path) -> None:
    _, rows, _ = _run(tmp_path, {"distill_optimizer": {"mode": "shared"}}, iterations=4, force_ppo_lr_down=True)
    ppo = [row["ppo_lr"] for row in rows]
    assert [row["distill_lr"] for row in rows] == ppo
    assert all(a >= b for a, b in zip(ppo, ppo[1:])) and ppo[0] < 3e-4 / 10.0
    print("\nAC3 shared ppo_lr == distill_lr:", ppo)


def test_decoupled_updates_per_iteration_and_constant_schedule(tmp_path: Path) -> None:
    for updates in (1, 7, 40):  # fewer than, uneven with, and more than the 8 mini-batches per iteration
        cfg = {"mode": "decoupled", "learning_rate": 5e-4, "updates_per_iteration": updates}
        result, rows, _ = _run(tmp_path / f"u{updates}", {"distill_optimizer": cfg}, iterations=2)
        assert result["finite"] is True
        assert [row["distill_lr"] for row in rows] == [5e-4, 5e-4]


def test_decoupled_checkpoint_has_the_same_layout_and_is_finite_and_resume_stays_rejected(tmp_path: Path) -> None:
    legacy, _, _ = _run(tmp_path / "legacy", None, iterations=2)
    decoupled, rows, _ = _run(
        tmp_path / "dec", {"distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3, "weight_decay": 0.01,
                                                "max_grad_norm": 0.5}}, iterations=2,
    )
    assert decoupled["finite"] is True
    assert set(_state(legacy)) == set(_state(decoupled))
    for value in _state(decoupled)["actor_state_dict"].values():
        assert torch.isfinite(value).all()
    from orbit_engine_mjlab.distillation import run_distillation
    from orbit_engine_mjlab.smoke_spec import SpecRejected

    with pytest.raises(SpecRejected) as info:
        run_distillation(
            env_cfg=None, max_iterations=1, seed=0, output_dir=tmp_path / "r", algorithm=None, save_interval=1,
            device="cuda:0", load_mode="resume", warm_start_checkpoint=None, resume_checkpoint=None, teachers=[],
            expert_rule_config={}, task_revision={},
        )
    assert info.value.code == "INVALID_CHECKPOINT"


def test_frozen_teacher_warm_start_works_with_decoupled_and_balanced_modes(tmp_path: Path) -> None:
    result, rows, out = _run(
        tmp_path,
        {"sample_balancing": {"mode": "per_expert_mean"},
         "distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3, "lr_schedule": "linear"}},
        iterations=2, warm=True,
    )
    assert result["finite"] is True and result["load_mode"] == "warm_start"
    lineage = json.loads((out / "distillation_lineage.json").read_text(encoding="utf-8"))
    assert lineage["warm_start"]["mode"] == "frozen_teacher"
    assert lineage["algorithm"]["hyperparameters"]["distill_optimizer"]["lr_schedule"] == "linear"
    assert rows[-1]["distill_lr"] < rows[0]["distill_lr"]


def test_accepted_extreme_configs_train_without_nan(tmp_path: Path) -> None:
    extreme = {
        "expert_weights": {"walk_teacher": {"bc_weight": 1e6, "distill_weight": 0.0},
                           "recovery_teacher": {"bc_weight": 0.0, "distill_weight": 1e6}},
        "sample_balancing": {"mode": "balanced_oversample", "min_expert_samples_per_minibatch": 1000000,
                             "max_oversample_ratio": 1e6},
        "distill_optimizer": {"mode": "decoupled", "learning_rate": 1.0, "weight_decay": 1.0,
                              "max_grad_norm": 1e-300, "updates_per_iteration": 10000},
    }
    result, rows, _ = _run(tmp_path, extreme, iterations=1)
    assert result["finite"] is True
    assert all(math.isfinite(row["bc_loss"]) and math.isfinite(row["distill_loss"]) for row in rows)


def test_unknown_expert_weight_id_is_rejected_before_any_environment_is_built(tmp_path: Path) -> None:
    from orbit_engine_mjlab.smoke_spec import SpecRejected

    with pytest.raises(SpecRejected) as info:
        _run(tmp_path, {"expert_weights": {"not_a_teacher": {"bc_weight": 1.0}}})
    assert info.value.target == "algorithm.hyperparameters.expert_weights.not_a_teacher"


def test_effective_settings_are_recorded_only_when_new_keys_are_present(tmp_path: Path) -> None:
    _, _, out_default = _run(tmp_path / "default", None, iterations=1, rare=False)
    manifest = json.loads((out_default / "run_manifest.json").read_text(encoding="utf-8")) \
        if (out_default / "run_manifest.json").exists() else {}
    lineage = json.loads((out_default / "distillation_lineage.json").read_text(encoding="utf-8"))
    assert "effective_settings" not in lineage and "distillation_effective_settings" not in manifest
    assert "expert_weights" not in lineage["algorithm"]["hyperparameters"]

    implicit = {"sample_balancing": {"mode": "balanced_oversample"},
                "distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3, "lr_schedule": "linear"}}
    explicit = {"sample_balancing": {"mode": "balanced_oversample", "min_expert_samples_per_minibatch": 1,
                                     "max_oversample_ratio": 10.0},
                "distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3, "lr_schedule": "linear",
                                      "min_learning_rate": 0.0, "weight_decay": 0.0, "max_grad_norm": 1.0,
                                      "updates_per_iteration": 8}}
    _, _, out_a = _run(tmp_path / "implicit", implicit, iterations=1, rare=False)
    _, _, out_b = _run(tmp_path / "explicit", explicit, iterations=1, rare=False)
    lineage_a = json.loads((out_a / "distillation_lineage.json").read_text(encoding="utf-8"))
    lineage_b = json.loads((out_b / "distillation_lineage.json").read_text(encoding="utf-8"))
    assert lineage_a["effective_settings"] == lineage_b["effective_settings"]
    assert lineage_a["effective_settings"]["distill_optimizer"]["updates_per_iteration"] == 8  # epochs * mini-batches of the run
    assert lineage_a["effective_settings"]["sample_balancing"]["max_oversample_ratio"] == 10.0
    # The user-supplied config stays exactly as given.
    assert lineage_a["algorithm"]["hyperparameters"]["sample_balancing"] == {"mode": "balanced_oversample"}
