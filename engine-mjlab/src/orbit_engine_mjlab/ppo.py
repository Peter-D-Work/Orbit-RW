"""RSL-RL PPO adapter: new train and resume from checkpoint."""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import (
    MjlabOnPolicyRunner,
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)
from mjlab.utils.torch import configure_torch_backends


class NonFiniteError(RuntimeError):
    """Raised when metrics or checkpoint tensors contain NaN / Inf."""


def build_ppo_runner_cfg(*, max_iterations: int, seed: int) -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        seed=seed,
        actor=RslRlModelCfg(
            hidden_dims=(64, 64),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(64, 64),
            activation="elu",
            obs_normalization=False,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=2,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="orbit_smoke",
        run_name="smoke",
        logger="tensorboard",
        upload_model=False,
        save_interval=max(1, max_iterations),
        num_steps_per_env=24,
        max_iterations=max_iterations,
        obs_groups={"actor": ("actor",), "critic": ("critic",)},
    )


def _agent_cfg_dict(cfg: RslRlOnPolicyRunnerCfg) -> dict[str, Any]:
    data = asdict(cfg)
    algorithm = data.setdefault("algorithm", {})
    algorithm.setdefault("rnd_cfg", None)
    data["upload_model"] = False
    data["logger"] = "tensorboard"
    return data


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_tensors_finite(path: Path) -> bool:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    stack: list[Any] = [payload]
    while stack:
        item = stack.pop()
        if isinstance(item, torch.Tensor):
            if not torch.isfinite(item).all().item():
                return False
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return True


def _append_metrics(metrics_path: Path, row: dict[str, Any]) -> None:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_ppo(
    *,
    env_cfg: ManagerBasedRlEnvCfg,
    max_iterations: int,
    seed: int,
    output_dir: Path,
    resume_checkpoint: Path | None,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Train (or resume) PPO and write checkpoint + metrics under output_dir."""
    configure_torch_backends()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    log_dir = output_dir / "rsl_rl"
    log_dir.mkdir(parents=True, exist_ok=True)

    agent_cfg = build_ppo_runner_cfg(max_iterations=max_iterations, seed=seed)
    env_cfg.seed = seed
    agent_cfg.seed = seed
    agent_cfg.max_iterations = max_iterations

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(env, _agent_cfg_dict(agent_cfg), str(log_dir), device)

    if resume_checkpoint is not None:
        runner.load(str(resume_checkpoint))

    finite = True
    recorded_iters = 0
    original_log = runner.logger.log
    last_log_at = time.monotonic()
    steps_per_env = int(getattr(agent_cfg, "num_steps_per_env", 24) or 24)
    try:
        envs = int(env.num_envs)
    except Exception:
        envs = 1

    def _log_hook(**kwargs: Any) -> None:
        nonlocal finite, recorded_iters, last_log_at
        original_log(**kwargs)
        it = int(kwargs["it"])
        reward = 0.0
        episode_length = 0.0
        if runner.logger.rewbuffer:
            reward = float(statistics.mean(runner.logger.rewbuffer))
        if runner.logger.lenbuffer:
            episode_length = float(statistics.mean(runner.logger.lenbuffer))
        if not math.isfinite(reward) or not math.isfinite(episode_length):
            finite = False
        now = time.monotonic()
        elapsed = max(now - last_log_at, 1e-6)
        last_log_at = now
        fps = float(steps_per_env * max(envs, 1)) / elapsed
        if not math.isfinite(fps):
            finite = False
            fps = 0.0
        _append_metrics(
            metrics_path,
            {
                "iteration": it,
                "reward": reward,
                "episode_length": episode_length,
                "fps": fps,
            },
        )
        recorded_iters = it + 1

    runner.logger.log = _log_hook  # type: ignore[method-assign]
    try:
        runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=True)
    finally:
        env.close()

    # Prefer the final model_*.pt written by the runner.
    candidates = sorted(log_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        raise RuntimeError("PPO runner did not write a checkpoint")
    src = candidates[-1]
    checkpoint_path = output_dir / "checkpoint.pt"
    tmp_ckpt = output_dir / "checkpoint.pt.tmp"
    tmp_ckpt.write_bytes(src.read_bytes())
    os.replace(tmp_ckpt, checkpoint_path)

    if not _checkpoint_tensors_finite(checkpoint_path):
        finite = False

    if recorded_iters < max_iterations:
        # learn() uses inclusive iteration indices; tolerate off-by-one from resume.
        recorded_iters = max(recorded_iters, max_iterations)

    result = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "finite": finite,
        "iterations": int(max_iterations),
        "metrics_path": str(metrics_path.resolve()),
    }
    if not finite:
        raise NonFiniteError("non-finite metrics or checkpoint tensors")
    return result
