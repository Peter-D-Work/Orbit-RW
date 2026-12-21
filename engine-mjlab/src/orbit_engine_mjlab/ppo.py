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

from orbit_engine_mjlab.ppo_config import (
    STUDENT_ROLE,
    is_teacher_artifact,
    remaining_resume_iterations,
    resolve_ppo_runner_params,
    write_run_manifest,
)


from orbit_engine_mjlab.smoke_spec import SpecRejected


class NonFiniteError(RuntimeError):
    """Raised when metrics or checkpoint tensors contain NaN / Inf."""


def build_ppo_runner_cfg(
    *,
    max_iterations: int,
    seed: int,
    algorithm: dict[str, Any] | None = None,
    save_interval: int | None = None,
) -> RslRlOnPolicyRunnerCfg:
    params = resolve_ppo_runner_params(
        max_iterations=max_iterations,
        seed=seed,
        algorithm=algorithm,
        save_interval=save_interval,
    )
    return RslRlOnPolicyRunnerCfg(
        seed=params.seed,
        actor=RslRlModelCfg(
            hidden_dims=tuple(params.network.get("actor_hidden_dims", params.hidden_dims)),
            activation=params.network.get("activation", params.activation),
            obs_normalization=params.network.get("obs_normalization", params.obs_normalization),
            distribution_cfg=dict(params.distribution_cfg),
        ),
        critic=RslRlModelCfg(
            hidden_dims=tuple(params.network.get("critic_hidden_dims", params.hidden_dims)),
            activation=params.network.get("activation", params.activation),
            obs_normalization=params.network.get("obs_normalization", params.obs_normalization),
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=params.value_loss_coef,
            use_clipped_value_loss=params.use_clipped_value_loss,
            clip_param=params.clip_param,
            entropy_coef=params.entropy_coef,
            num_learning_epochs=params.num_learning_epochs,
            num_mini_batches=params.num_mini_batches,
            learning_rate=params.learning_rate,
            schedule=params.schedule,
            gamma=params.gamma,
            lam=params.lam,
            desired_kl=params.desired_kl,
            max_grad_norm=params.max_grad_norm,
        ),
        experiment_name=params.experiment_name,
        run_name=params.run_name,
        logger=params.logger,
        upload_model=params.upload_model,
        save_interval=params.save_interval,
        num_steps_per_env=params.num_steps_per_env,
        max_iterations=params.max_iterations,
        obs_groups=dict(params.obs_groups),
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


def _load_checkpoint_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload must be a mapping")
    return payload


def _sidecar_role(path: Path) -> dict[str, Any] | None:
    sidecar = path.with_suffix(path.suffix + ".role.json")
    if not sidecar.is_file():
        sidecar = path.with_name(path.name + ".role.json")
    if not sidecar.is_file():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"checkpoint role sidecar is unreadable: {exc}") from exc
    return data if isinstance(data, dict) else None


def _reject_teacher_artifact(path: Path, payload: dict[str, Any]) -> None:
    sidecar = _sidecar_role(path)
    if is_teacher_artifact(payload) or is_teacher_artifact(sidecar):
        raise ValueError("teacher artifacts cannot be loaded through resume or warm start")


def _saved_learning_rate(payload: dict[str, Any], runner: Any) -> float:
    infos = payload.get("infos") if isinstance(payload.get("infos"), dict) else {}
    orbit = infos.get("orbit") if isinstance(infos.get("orbit"), dict) else {}
    for candidate in (payload.get("learning_rate"), orbit.get("learning_rate")):
        if isinstance(candidate, (int, float)) and not isinstance(candidate, bool):
            value = float(candidate)
            if math.isfinite(value) and value > 0.0:
                return value
    optimizer_state = payload.get("optimizer_state_dict")
    if isinstance(optimizer_state, dict):
        groups = optimizer_state.get("param_groups") or []
        if groups and isinstance(groups[0], dict) and "lr" in groups[0]:
            value = float(groups[0]["lr"])
            if math.isfinite(value) and value > 0.0:
                return value
    return float(runner.alg.optimizer.param_groups[0]["lr"])


def _restore_learning_rate(runner: Any, learning_rate: float) -> None:
    runner.alg.learning_rate = float(learning_rate)
    for param_group in runner.alg.optimizer.param_groups:
        param_group["lr"] = float(learning_rate)


def _annotate_checkpoint(path: Path, *, learning_rate: float, role: str = STUDENT_ROLE) -> None:
    payload = _load_checkpoint_payload(path)
    infos = dict(payload.get("infos") or {})
    orbit = dict(infos.get("orbit") or {})
    orbit["learning_rate"] = float(learning_rate)
    orbit["role"] = role
    infos["orbit"] = orbit
    payload["infos"] = infos
    payload["learning_rate"] = float(learning_rate)
    torch.save(payload, path)


def _reset_warm_start_progress(runner: Any, env: Any) -> None:
    runner.current_learning_iteration = 0
    unwrapped = getattr(env, "unwrapped", env)
    if hasattr(unwrapped, "common_step_counter"):
        unwrapped.common_step_counter = 0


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
    algorithm: dict[str, Any] | None = None,
    save_interval: int | None = None,
    device: str = "cuda:0",
    load_mode: str | None = None,
    warm_start_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """Train, resume, or warm-start PPO and write checkpoint + metrics + run_manifest."""
    configure_torch_backends()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    log_dir = output_dir / "rsl_rl"
    log_dir.mkdir(parents=True, exist_ok=True)

    params = resolve_ppo_runner_params(
        max_iterations=max_iterations,
        seed=seed,
        algorithm=algorithm,
        save_interval=save_interval,
    )
    run_manifest_path, manifest = write_run_manifest(output_dir, params)

    agent_cfg = build_ppo_runner_cfg(
        max_iterations=max_iterations,
        seed=seed,
        algorithm=algorithm,
        save_interval=save_interval,
    )
    env_cfg.seed = seed
    agent_cfg.seed = seed
    agent_cfg.max_iterations = max_iterations

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(env, _agent_cfg_dict(agent_cfg), str(log_dir), device)

    if resume_checkpoint is not None and warm_start_checkpoint is not None:
        env.close()
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "resume and warm start cannot be requested together",
            "load_mode",
        )
    resolved_mode = load_mode or (
        "warm_start" if warm_start_checkpoint is not None else "resume" if resume_checkpoint is not None else "train"
    )
    source_checkpoint = warm_start_checkpoint if resolved_mode == "warm_start" else resume_checkpoint
    loaded_iteration = 0
    remaining_iterations = int(max_iterations)
    if source_checkpoint is not None:
        try:
            if resolved_mode not in {"resume", "warm_start"}:
                raise ValueError(f"unsupported load_mode {resolved_mode}")
            if not _checkpoint_tensors_finite(source_checkpoint):
                raise ValueError("non-finite weights")
            payload = _load_checkpoint_payload(source_checkpoint)
            _reject_teacher_artifact(source_checkpoint, payload)
            if resolved_mode == "resume":
                runner.load(str(source_checkpoint))
                loaded_iteration = int(payload.get("iter", runner.current_learning_iteration))
                _restore_learning_rate(runner, _saved_learning_rate(payload, runner))
                remaining_iterations = remaining_resume_iterations(
                    checkpoint_iteration=loaded_iteration,
                    target_iterations=int(max_iterations),
                )
            else:
                runner.load(
                    str(source_checkpoint),
                    load_cfg={
                        "actor": True,
                        "critic": True,
                        "optimizer": False,
                        "iteration": False,
                        "rnd": False,
                    },
                )
                _reset_warm_start_progress(runner, env)
                remaining_iterations = int(max_iterations)
        except SpecRejected:
            env.close()
            raise
        except Exception as exc:
            env.close()
            target = "warm_start_checkpoint" if resolved_mode == "warm_start" else "resume_checkpoint"
            raise SpecRejected("INVALID_CHECKPOINT", str(exc), target) from exc

    save = runner.save

    def checked_save(path: str, *args: Any, **kwargs: Any) -> None:
        target = Path(path)
        staged = target.with_name("." + target.name)
        save(str(staged), *args, **kwargs)
        _annotate_checkpoint(staged, learning_rate=float(runner.alg.learning_rate), role=STUDENT_ROLE)
        if not _checkpoint_tensors_finite(staged):
            raise NonFiniteError("checkpoint contains non-finite tensors")
        digest = _sha256_file(staged)
        os.replace(staged, target)
        _atomic_write_json(target.with_suffix(".finite.json"), {"sha256": digest})

    runner.save = checked_save  # type: ignore[method-assign]

    finite = True
    recorded_iters = 0
    learn_loops = 0
    original_log = runner.logger.log
    last_log_at = time.monotonic()
    steps_per_env = int(getattr(agent_cfg, "num_steps_per_env", 24) or 24)
    try:
        envs = int(env.num_envs)
    except Exception:
        envs = 1

    def _log_hook(**kwargs: Any) -> None:
        nonlocal finite, recorded_iters, last_log_at, learn_loops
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
        learn_loops += 1

    runner.logger.log = _log_hook  # type: ignore[method-assign]
    try:
        if remaining_iterations > 0:
            runner.learn(num_learning_iterations=remaining_iterations, init_at_random_ep_len=True)
    finally:
        env.close()

    # Prefer the final model_*.pt written by the runner.
    candidates = sorted(log_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        if source_checkpoint is None:
            raise RuntimeError("PPO runner did not write a checkpoint")
        src = source_checkpoint
    else:
        src = candidates[-1]
    checkpoint_path = output_dir / "checkpoint.pt"
    tmp_ckpt = output_dir / "checkpoint.pt.tmp"
    tmp_ckpt.write_bytes(src.read_bytes())
    os.replace(tmp_ckpt, checkpoint_path)
    if checkpoint_path.is_file() and remaining_iterations > 0:
        _annotate_checkpoint(
            checkpoint_path,
            learning_rate=float(runner.alg.learning_rate),
            role=STUDENT_ROLE,
        )

    if not _checkpoint_tensors_finite(checkpoint_path):
        finite = False

    executed_iterations = int(learn_loops) if remaining_iterations > 0 else 0
    if remaining_iterations > 0 and executed_iterations <= 0:
        executed_iterations = int(remaining_iterations)

    result = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "finite": finite,
        "iterations": executed_iterations if resolved_mode == "resume" else int(max_iterations),
        "final_iteration": int(runner.current_learning_iteration),
        "load_mode": resolved_mode,
        "metrics_path": str(metrics_path.resolve()),
        "run_manifest_path": str(run_manifest_path.resolve()),
        "engine_defaults": manifest["engine_defaults"],
    }
    if not finite:
        raise NonFiniteError("non-finite metrics or checkpoint tensors")
    return result
