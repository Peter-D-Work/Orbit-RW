"""Verify ORW-85 PPO hyperparameters reach the RSL-RL runner configuration.

Requires the full GPU/engine environment (torch + mjlab); skipped on CPU-only CI.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
mjlab = pytest.importorskip("mjlab")

from orbit_engine_mjlab.ppo import build_ppo_runner_cfg  # noqa: E402


def test_build_ppo_runner_cfg_applies_profile_hyperparameters() -> None:
    algorithm = {
        "id": "ppo_tuned",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {
            "learning_rate": 1.5e-4,
            "num_steps_per_env": 32,
            "clip_param": 0.15,
            "actor_hidden_dims": [128, 64],
            "critic_hidden_dims": [256, 128],
            "activation": "relu",
            "obs_normalization": True,
            "num_learning_epochs": 5,
            "entropy_coef": 0.02,
            "gamma": 0.97,
            "lam": 0.9,
            "value_loss_coef": 0.5,
            "use_clipped_value_loss": False,
            "max_grad_norm": 0.5,
            "desired_kl": 0.02,
            "schedule": "fixed",
            "init_std": 0.25,
        },
    }
    cfg = build_ppo_runner_cfg(max_iterations=7, seed=3, algorithm=algorithm, save_interval=2)
    assert cfg.seed == 3
    assert cfg.max_iterations == 7
    assert cfg.save_interval == 2
    assert cfg.num_steps_per_env == 32
    assert cfg.algorithm.learning_rate == pytest.approx(1.5e-4)
    assert cfg.algorithm.clip_param == pytest.approx(0.15)
    assert cfg.algorithm.num_learning_epochs == 5
    assert cfg.algorithm.entropy_coef == pytest.approx(0.02)
    assert cfg.algorithm.gamma == pytest.approx(0.97)
    assert cfg.algorithm.lam == pytest.approx(0.9)
    assert cfg.algorithm.value_loss_coef == pytest.approx(0.5)
    assert cfg.algorithm.use_clipped_value_loss is False
    assert cfg.algorithm.max_grad_norm == pytest.approx(0.5)
    assert cfg.algorithm.desired_kl == pytest.approx(0.02)
    assert cfg.algorithm.schedule == "fixed"
    assert cfg.actor.hidden_dims == (128, 64)
    assert cfg.critic.hidden_dims == (256, 128)
    assert cfg.actor.activation == "relu"
    assert cfg.actor.obs_normalization is True
    assert cfg.actor.distribution_cfg["init_std"] == pytest.approx(0.25)
    assert cfg.actor.distribution_cfg["class_name"] == "GaussianDistribution"


def test_build_ppo_runner_cfg_keeps_engine_defaults_when_unset() -> None:
    cfg = build_ppo_runner_cfg(
        max_iterations=2,
        seed=0,
        algorithm={"id": "ppo_default", "algorithm": "rsl_rl_ppo", "hyperparameters": {}},
    )
    assert cfg.algorithm.num_learning_epochs == 2
    assert cfg.algorithm.entropy_coef == pytest.approx(0.01)
    assert cfg.algorithm.gamma == pytest.approx(0.99)
    assert cfg.algorithm.lam == pytest.approx(0.95)
    assert cfg.algorithm.value_loss_coef == pytest.approx(1.0)
    assert cfg.algorithm.use_clipped_value_loss is True
    assert cfg.algorithm.max_grad_norm == pytest.approx(1.0)
    assert cfg.algorithm.desired_kl == pytest.approx(0.01)
    assert cfg.algorithm.schedule == "adaptive"
    assert cfg.actor.distribution_cfg["init_std"] == pytest.approx(1.0)
