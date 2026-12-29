"""Multi-teacher student distillation training loop.

Students train from actor observations. Each teacher reads ``teacher_{policy_id}``
and applies that teacher's own normalization statistics. Teachers stay frozen.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.torch import configure_torch_backends
from tensordict import TensorDict

from orbit_engine_mjlab.distillation_config import (
    BALANCING_HYPERPARAMETER_KEYS,
    DEFAULT_MAX_OVERSAMPLE_RATIO,
    effective_distillation_settings,
    DEFAULT_MIN_EXPERT_SAMPLES,
    check_distillation_expert_ids,
    field_layouts_from_terms,
    resolve_teacher_normalization,
    split_vector_fields,
    student_ppo_algorithm,
    validate_distillation_config,
)
from orbit_engine_mjlab.distillation_reduction_torch import (
    DistillOptimizer,
    reduce_per_expert,
    sanitize_for_loss,
)
from orbit_engine_mjlab.expert_rules import reject_post_norm_for_internal_normalization
from orbit_engine_mjlab.expert_rules_torch import (
    VectorizedExpertRules,
    ErrorTracker,
    route_teacher_outputs,
)
from orbit_engine_mjlab.observation_params import teacher_reads_student_group
from orbit_engine_mjlab.observation_contracts import (
    observation_group_name,
    resolve_observation_contracts,
)
from orbit_engine_mjlab.ppo import (
    NonFiniteError,
    _agent_cfg_dict,
    _annotate_checkpoint,
    _append_metrics,
    _atomic_write_json,
    _checkpoint_tensors_finite,
    _load_checkpoint_payload,
    _reject_teacher_artifact,
    _reset_warm_start_progress,
    _restore_learning_rate,
    _saved_learning_rate,
    _sha256_file,
    build_ppo_runner_cfg,
)
from orbit_engine_mjlab.ppo_config import STUDENT_ROLE, write_run_manifest, resolve_ppo_runner_params
from orbit_engine_mjlab.smoke_spec import SpecRejected, ensure_within_root


def _split_fields(
    vector: torch.Tensor,
    layout: list[tuple[str, int]],
) -> dict[str, float | list[float]]:
    values = [float(item) for item in vector.detach().cpu().reshape(-1).tolist()]
    return split_vector_fields(values, layout)


def _obs_group(obs: Any, name: str) -> torch.Tensor:
    if isinstance(obs, dict) or (hasattr(obs, "keys") and hasattr(obs, "__getitem__")):
        return obs[name]
    raise SpecRejected("OBS_MAPPING_INCOMPATIBLE", f"observation group {name!r} is missing", name)


def _apply_teacher_normalization(
    obs: torch.Tensor,
    stats: Any,
) -> torch.Tensor:
    if stats is None:
        return obs
    mean = list(stats.mean)
    std = list(stats.std)
    eps = float(stats.eps)
    if len(mean) != int(obs.shape[-1]) or len(std) != int(obs.shape[-1]):
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            "teacher normalization dimension does not match teacher observation",
            "normalization",
        )
    mean_t = torch.tensor(mean, dtype=obs.dtype, device=obs.device)
    std_t = torch.tensor(std, dtype=obs.dtype, device=obs.device)
    return (obs - mean_t) / (std_t + eps)


def _load_teacher_actor(
    *,
    checkpoint: Path,
    obs_dim: int,
    action_dim: int,
    architecture: dict[str, Any],
    group_name: str,
    device: str,
    allow_internal_normalization: bool,
) -> Any:
    from rsl_rl.models import MLPModel

    payload = _load_checkpoint_payload(checkpoint)
    hidden = architecture.get("actor_hidden_dims") or [64, 64]
    activation = str(architecture.get("activation") or "elu")
    raw_state = payload.get("actor_state_dict")
    if not isinstance(raw_state, dict) or not raw_state:
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "teacher checkpoint has no actor_state_dict",
            "teachers.checkpoint_path",
        )
    state = dict(raw_state)
    if "std" in state and "distribution.std_param" not in state:
        state["distribution.std_param"] = state.pop("std")
    if "log_std" in state and "distribution.log_std_param" not in state:
        state["distribution.log_std_param"] = state.pop("log_std")
    has_internal = any(str(key).startswith("obs_normalizer.") for key in state)
    internal_normalization = bool(allow_internal_normalization and has_internal)
    dummy = TensorDict(
        {group_name: torch.zeros(1, obs_dim, device=device)},
        batch_size=[1],
        device=device,
    )
    model = MLPModel(
        dummy,
        {"actor": [group_name]},
        "actor",
        action_dim,
        hidden_dims=tuple(int(item) for item in hidden),
        activation=activation,
        obs_normalization=internal_normalization,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    ).to(device)
    if not internal_normalization:
        # Artifact normalization is authoritative. Drop any normalizer state
        # embedded in the checkpoint so statistics are never applied twice.
        state = {key: value for key, value in state.items() if not str(key).startswith("obs_normalizer.")}
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            f"teacher actor weights do not match the recorded architecture: {exc}",
            "teachers.checkpoint_path",
        ) from exc
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _teacher_forward(model: Any, obs: torch.Tensor, group_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    td = TensorDict({group_name: obs}, batch_size=[obs.shape[0]], device=obs.device)
    with torch.no_grad():
        mean = model(td)
        distribution = getattr(model, "distribution", None)
        if distribution is not None and hasattr(distribution, "update"):
            # Deterministic forward returns the action mean. Update the
            # distribution so its own std parameter is available without
            # consuming random numbers or enabling gradients.
            distribution.update(mean)
            std = model.output_std
            if not torch.is_tensor(std):
                std = torch.ones_like(mean) * float(std)
            elif std.ndim == 1:
                std = std.unsqueeze(0).expand_as(mean)
            return mean.detach(), std.detach()
    return mean.detach(), torch.ones_like(mean)


def _gaussian_kl(student_mean: torch.Tensor, student_std: torch.Tensor, teacher_mean: torch.Tensor, teacher_std: torch.Tensor) -> torch.Tensor:
    s_var = student_std.clamp_min(1e-6).pow(2)
    t_var = teacher_std.clamp_min(1e-6).pow(2)
    kl = 0.5 * ((s_var / t_var) + (teacher_mean - student_mean).pow(2) / t_var - 1.0 + torch.log(t_var / s_var))
    return kl.mean(dim=-1)


@dataclass
class _BalancingRuntime:
    """Resolved PET-153 settings for one run. ``None`` means the original code path."""

    expert_ids: tuple[str, ...]
    mode: str
    min_samples: int
    max_ratio: float
    bc_weights: torch.Tensor
    distill_weights: torch.Tensor
    explicit_weights: bool
    distill_opt: DistillOptimizer | None
    updates_per_iteration: int | None

    @property
    def legacy_loss(self) -> bool:
        """global_mean without per-expert weights on the shared optimizer is the original math."""
        return self.mode == "global_mean" and not self.explicit_weights and self.distill_opt is None


def _distill_updates_for_minibatch(index: int, total_updates: int, num_minibatches: int) -> int:
    """Spread ``total_updates`` distill steps evenly over the mini-batches of one iteration.

    Uses round-half-up cumulative counts, c(i) = floor((2 i u + M) / (2 M)), so the counts
    telescope to exactly ``total_updates`` and a single update lands mid-iteration instead
    of on the last mini-batch.
    """
    m = num_minibatches
    u = total_updates
    return (2 * (index + 1) * u + m) // (2 * m) - (2 * index * u + m) // (2 * m)


def _build_balancing_runtime(
    hyperparameters: dict[str, Any],
    expert_ids: list[str],
    *,
    alg: Any,
    device: str,
    max_iterations: int,
) -> _BalancingRuntime | None:
    if not any(key in hyperparameters for key in BALANCING_HYPERPARAMETER_KEYS):
        return None
    expert_weights = dict(hyperparameters.get("expert_weights") or {})
    balancing = dict(hyperparameters.get("sample_balancing") or {})
    optimizer_cfg = dict(hyperparameters.get("distill_optimizer") or {})
    bc = [float(dict(expert_weights.get(item) or {}).get("bc_weight", 1.0)) for item in expert_ids]
    distill = [float(dict(expert_weights.get(item) or {}).get("distill_weight", 1.0)) for item in expert_ids]
    distill_opt = None
    updates = None
    if optimizer_cfg.get("mode", "shared") == "decoupled":
        per_iteration_minibatches = int(alg.num_learning_epochs) * int(alg.num_mini_batches)
        updates = int(optimizer_cfg.get("updates_per_iteration", per_iteration_minibatches))
        distill_opt = DistillOptimizer(
            alg.actor,
            optimizer_cfg,
            total_steps=int(max_iterations) * updates,
            fallback_max_grad_norm=float(alg.max_grad_norm),
        )
    return _BalancingRuntime(
        expert_ids=tuple(expert_ids),
        mode=str(balancing.get("mode", "global_mean")),
        min_samples=int(balancing.get("min_expert_samples_per_minibatch", DEFAULT_MIN_EXPERT_SAMPLES)),
        max_ratio=float(balancing.get("max_oversample_ratio", DEFAULT_MAX_OVERSAMPLE_RATIO)),
        bc_weights=torch.tensor(bc, dtype=torch.float32, device=device),
        distill_weights=torch.tensor(distill, dtype=torch.float32, device=device),
        explicit_weights="expert_weights" in hyperparameters,
        distill_opt=distill_opt,
        updates_per_iteration=updates,
    )


def _per_sample_supervised_losses(
    student_mean: torch.Tensor,
    student_std: torch.Tensor,
    teacher_action: torch.Tensor,
    teacher_mean: torch.Tensor,
    teacher_std: torch.Tensor,
    supervised: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample BC and distillation losses, finite on every row, no host sync."""
    s_mean, s_std, t_action, t_mean, t_std = sanitize_for_loss(
        supervised,
        student_mean,
        student_std,
        teacher_action,
        teacher_mean,
        teacher_std,
        fill=(0.0, 1.0, 0.0, 0.0, 1.0),
    )
    bc = (s_mean - t_action).pow(2).mean(dim=-1)
    return bc, _gaussian_kl(s_mean, s_std, t_mean, t_std)


def _combined_update(
    alg: Any,
    distill_coef: float,
    bc_coef: float,
    *,
    teacher_action: torch.Tensor,
    teacher_mean: torch.Tensor,
    teacher_std: torch.Tensor,
    supervise_mask: torch.Tensor,
    expert_idx: torch.Tensor | None = None,
    balancing: _BalancingRuntime | None = None,
) -> dict[str, Any]:
    storage = alg.storage
    batch_size = storage.num_envs * storage.num_transitions_per_env
    mini_batch_size = batch_size // alg.num_mini_batches
    observations = storage.observations.flatten(0, 1)
    actions = storage.actions.flatten(0, 1)
    values = storage.values.flatten(0, 1)
    returns = storage.returns.flatten(0, 1)
    old_actions_log_prob = storage.actions_log_prob.flatten(0, 1)
    advantages = storage.advantages.flatten(0, 1)
    old_distribution_params = tuple(p.flatten(0, 1) for p in storage.distribution_params)
    teacher_action_flat = teacher_action.flatten(0, 1)
    teacher_mean_flat = teacher_mean.flatten(0, 1)
    teacher_std_flat = teacher_std.flatten(0, 1)
    supervise_flat = supervise_mask.flatten(0, 1)
    expert_idx_flat = expert_idx.flatten(0, 1) if expert_idx is not None else None
    num_experts = len(balancing.expert_ids) if balancing is not None else 0
    if balancing is not None and expert_idx_flat is None:
        raise ValueError("expert_idx is required when balancing settings are configured")
    # Device-side accumulators for per-expert diagnostics: no host sync inside the loop.
    acc_bc_sum = acc_bc_count = acc_distill_sum = acc_distill_count = None
    if balancing is not None:
        zeros = torch.zeros(num_experts, dtype=torch.float32, device=alg.device)
        acc_bc_sum, acc_bc_count = zeros.clone(), zeros.clone()
        acc_distill_sum, acc_distill_count = zeros.clone(), zeros.clone()
    distill_lr = None
    distill_updates = 0
    acc_loss_bc = acc_loss_distill = None
    if balancing is not None and not balancing.legacy_loss:
        acc_loss_bc = torch.zeros((), dtype=torch.float32, device=alg.device)
        acc_loss_distill = torch.zeros((), dtype=torch.float32, device=alg.device)

    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_ppo = 0.0
    mean_distill = 0.0
    mean_bc = 0.0
    updates = 0

    minibatch_counter = 0
    total_minibatches = int(alg.num_learning_epochs) * int(alg.num_mini_batches)
    for _epoch in range(alg.num_learning_epochs):
        indices = torch.randperm(alg.num_mini_batches * mini_batch_size, device=alg.device)
        for i in range(alg.num_mini_batches):
            batch_idx = indices[i * mini_batch_size : (i + 1) * mini_batch_size]
            batch_obs = observations[batch_idx]
            batch_actions = actions[batch_idx]
            batch_values = values[batch_idx]
            batch_returns = returns[batch_idx]
            batch_old_log_prob = old_actions_log_prob[batch_idx]
            batch_adv = advantages[batch_idx]
            batch_old_dist = tuple(p[batch_idx] for p in old_distribution_params)
            if alg.normalize_advantage_per_mini_batch:
                batch_adv = (batch_adv - batch_adv.mean()) / (batch_adv.std() + 1e-8)

            alg.actor(batch_obs, stochastic_output=True)
            actions_log_prob = alg.actor.get_output_log_prob(batch_actions)
            critic_values = alg.critic(batch_obs)
            entropy = alg.actor.output_entropy
            distribution_params = alg.actor.output_distribution_params
            student_mean, student_std = distribution_params[0], distribution_params[1]

            if alg.desired_kl is not None and alg.schedule == "adaptive":
                with torch.inference_mode():
                    kl = alg.actor.get_kl_divergence(batch_old_dist, distribution_params)
                    kl_mean = torch.mean(kl)
                    if kl_mean > alg.desired_kl * 2.0:
                        alg.learning_rate = max(1e-5, alg.learning_rate / 1.5)
                    elif kl_mean < alg.desired_kl / 2.0 and kl_mean > 0.0:
                        alg.learning_rate = min(1e-2, alg.learning_rate * 1.5)
                    for param_group in alg.optimizer.param_groups:
                        param_group["lr"] = alg.learning_rate

            ratio = torch.exp(actions_log_prob - torch.squeeze(batch_old_log_prob))
            surrogate = -torch.squeeze(batch_adv) * ratio
            surrogate_clipped = -torch.squeeze(batch_adv) * torch.clamp(
                ratio, 1.0 - alg.clip_param, 1.0 + alg.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            if alg.use_clipped_value_loss:
                value_clipped = batch_values + (critic_values - batch_values).clamp(-alg.clip_param, alg.clip_param)
                value_losses = (critic_values - batch_returns).pow(2)
                value_losses_clipped = (value_clipped - batch_returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch_returns - critic_values).pow(2).mean()
            ppo_loss = surrogate_loss + alg.value_loss_coef * value_loss - alg.entropy_coef * entropy.mean()

            batch_mask = supervise_flat[batch_idx].reshape(-1) > 0.5
            batch_teacher_action = teacher_action_flat[batch_idx]
            batch_teacher_mean = teacher_mean_flat[batch_idx]
            batch_teacher_std = teacher_std_flat[batch_idx]
            batch_expert = expert_idx_flat[batch_idx].reshape(-1) if expert_idx_flat is not None else None

            if balancing is None or balancing.legacy_loss:
                if bool(batch_mask.any()):
                    bc_loss = torch.mean((student_mean[batch_mask] - batch_teacher_action[batch_mask]).pow(2))
                    distill_loss = _gaussian_kl(
                        student_mean[batch_mask],
                        student_std[batch_mask],
                        batch_teacher_mean[batch_mask],
                        batch_teacher_std[batch_mask],
                    ).mean()
                else:
                    bc_loss = student_mean.new_zeros(())
                    distill_loss = student_mean.new_zeros(())

                loss = ppo_loss + distill_coef * distill_loss + bc_coef * bc_loss
                alg.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(alg.actor.parameters(), alg.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(alg.critic.parameters(), alg.max_grad_norm)
                alg.optimizer.step()
                distill_updates += 1
                mean_distill += float(distill_loss.item())
                mean_bc += float(bc_loss.item())
                if balancing is not None:
                    # Diagnostics only. The training math above is the unchanged original path.
                    with torch.no_grad():
                        bc_ps, kl_ps = _per_sample_supervised_losses(
                            student_mean.detach(),
                            student_std.detach(),
                            batch_teacher_action,
                            batch_teacher_mean,
                            batch_teacher_std,
                            batch_mask,
                        )
                        for per_sample, sums_acc, count_acc in (
                            (bc_ps, acc_bc_sum, acc_bc_count),
                            (kl_ps, acc_distill_sum, acc_distill_count),
                        ):
                            reduction = reduce_per_expert(
                                per_sample, batch_expert, batch_mask, num_experts=num_experts,
                                weights=balancing.bc_weights, mode="global_mean",
                            )
                            sums_acc += reduction.sums
                            count_acc += reduction.counts
            else:
                assert batch_expert is not None

                def supervised_reductions(mean_t: torch.Tensor, std_t: torch.Tensor):
                    bc_ps, kl_ps = _per_sample_supervised_losses(
                        mean_t, std_t, batch_teacher_action, batch_teacher_mean, batch_teacher_std, batch_mask
                    )
                    common = dict(
                        num_experts=num_experts,
                        mode=balancing.mode,
                        min_expert_samples=balancing.min_samples,
                        max_oversample_ratio=balancing.max_ratio,
                    )
                    bc_red = reduce_per_expert(
                        bc_ps, batch_expert, batch_mask, weights=balancing.bc_weights, **common
                    )
                    kl_red = reduce_per_expert(
                        kl_ps, batch_expert, batch_mask, weights=balancing.distill_weights, **common
                    )
                    return bc_red, kl_red

                def record(bc_red: Any, kl_red: Any) -> None:
                    acc_bc_sum.add_(bc_red.sums.detach())
                    acc_bc_count.add_(bc_red.counts.detach())
                    acc_distill_sum.add_(kl_red.sums.detach())
                    acc_distill_count.add_(kl_red.counts.detach())
                    acc_loss_bc.add_(bc_red.loss.detach())
                    acc_loss_distill.add_(kl_red.loss.detach())

                if balancing.distill_opt is None:
                    # Shared optimizer: one combined step, PPO adaptive-KL learning rate applies.
                    bc_red, kl_red = supervised_reductions(student_mean, student_std)
                    loss = ppo_loss + distill_coef * kl_red.loss + bc_coef * bc_red.loss
                    alg.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(alg.actor.parameters(), alg.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(alg.critic.parameters(), alg.max_grad_norm)
                    alg.optimizer.step()
                    record(bc_red, kl_red)
                    distill_updates += 1
                else:
                    # Decoupled: the PPO step uses only the PPO loss and alg.optimizer, then
                    # independent BC/distillation steps run on the actor with their own Adam.
                    alg.optimizer.zero_grad()
                    ppo_loss.backward()
                    torch.nn.utils.clip_grad_norm_(alg.actor.parameters(), alg.max_grad_norm)
                    torch.nn.utils.clip_grad_norm_(alg.critic.parameters(), alg.max_grad_norm)
                    alg.optimizer.step()
                    for _ in range(
                        _distill_updates_for_minibatch(
                            minibatch_counter, balancing.updates_per_iteration, total_minibatches
                        )
                    ):
                        alg.actor(batch_obs, stochastic_output=True)
                        params_now = alg.actor.output_distribution_params
                        bc_red, kl_red = supervised_reductions(params_now[0], params_now[1])
                        distill_loss_total = distill_coef * kl_red.loss + bc_coef * bc_red.loss
                        distill_lr = balancing.distill_opt.step(distill_loss_total)
                        record(bc_red, kl_red)
                        distill_updates += 1
            minibatch_counter += 1

            mean_value_loss += float(value_loss.item())
            mean_surrogate_loss += float(surrogate_loss.item())
            mean_entropy += float(entropy.mean().item())
            mean_ppo += float(ppo_loss.item())
            updates += 1

    storage.clear()
    denom = float(updates or 1)
    result: dict[str, Any] = {
        "value": mean_value_loss / denom,
        "surrogate": mean_surrogate_loss / denom,
        "entropy": mean_entropy / denom,
        "ppo_loss": mean_ppo / denom,
    }
    distill_denom = float(distill_updates or 1)
    if acc_loss_bc is not None:
        result["distill_loss"] = float(acc_loss_distill.item()) / distill_denom
        result["bc_loss"] = float(acc_loss_bc.item()) / distill_denom
    else:
        result["distill_loss"] = mean_distill / distill_denom
        result["bc_loss"] = mean_bc / distill_denom
    if balancing is not None:
        # One host read per iteration for the diagnostics.
        bc_per_expert = (acc_bc_sum / acc_bc_count.clamp_min(1.0)).tolist()
        distill_per_expert = (acc_distill_sum / acc_distill_count.clamp_min(1.0)).tolist()
        result["per_expert_bc_loss"] = {
            expert_id: float(bc_per_expert[i]) for i, expert_id in enumerate(balancing.expert_ids)
        }
        result["per_expert_distill_loss"] = {
            expert_id: float(distill_per_expert[i]) for i, expert_id in enumerate(balancing.expert_ids)
        }
        result["ppo_lr"] = float(alg.learning_rate)
        result["distill_lr"] = float(distill_lr) if distill_lr is not None else float(alg.learning_rate)
    return result


def _update_episode_metrics(
    *,
    cur_reward_sum: torch.Tensor,
    cur_episode_length: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    reward_buffer: deque[float],
    length_buffer: deque[float],
) -> None:
    """Accumulate completed episodes exactly like the PPO runner logger."""
    step_rewards = rewards.reshape(-1).to(dtype=torch.float32)
    step_dones = dones.reshape(-1)
    if step_rewards.numel() != cur_reward_sum.numel() or step_dones.numel() != cur_reward_sum.numel():
        raise RuntimeError("environment reward/done shape does not match num_envs")
    cur_reward_sum += step_rewards
    cur_episode_length += 1.0
    done_indices = (step_dones > 0).nonzero(as_tuple=False).reshape(-1)
    if done_indices.numel():
        reward_buffer.extend(
            float(value)
            for value in cur_reward_sum[done_indices].detach().cpu().tolist()
        )
        length_buffer.extend(
            float(value)
            for value in cur_episode_length[done_indices].detach().cpu().tolist()
        )
        cur_reward_sum[done_indices] = 0.0
        cur_episode_length[done_indices] = 0.0


def _samples_for_rules(
    obs: Any,
    *,
    contracts: list[dict[str, Any]],
    layouts: dict[str, list[tuple[str, int]]],
) -> list[dict[str, Any]]:
    """Scalar reference path (host copy per env). Not used by the training loop.

    Kept as the oracle that equivalence tests feed to ``execute_expert_rules``.
    """
    contract_ids = {
        observation_group_name(contract): str(contract.get("contract_id") or "")
        for contract in contracts
    }
    actor = _obs_group(obs, "actor")
    samples: list[dict[str, Any]] = []
    for env_index in range(actor.shape[0]):
        sample: dict[str, Any] = {}
        for group_name, layout in layouts.items():
            tensor = _obs_group(obs, group_name)[env_index]
            sample[contract_ids[group_name]] = _split_fields(tensor, layout)
        samples.append(sample)
    return samples


def _state_mismatch(source: dict[str, Any], target: dict[str, Any]) -> str | None:
    missing = sorted(set(target) - set(source))
    unexpected = sorted(set(source) - set(target))
    if missing or unexpected:
        return f"missing keys {missing}, unexpected keys {unexpected}"
    for key, tensor in target.items():
        if tuple(source[key].shape) != tuple(tensor.shape):
            return f"shape mismatch at {key}: teacher {tuple(source[key].shape)} vs student {tuple(tensor.shape)}"
    return None


def _warm_start_from_frozen_teacher(
    runner: Any,
    env: Any,
    spec: dict[str, Any],
    *,
    output_dir: Path,
    warm_start_mode: str | None = None,
    warm_start_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy a frozen teacher's actor (and critic when it fits) into the fresh student.

    The teacher file is only read. The optimizer is not loaded, and iteration and
    environment step counters are reset. The student keeps STUDENT_ROLE because
    the teacher payload itself is never re-saved. ORW-67: ``warm_start_mode ==
    "teacher_fold"`` delegates to :mod:`orbit_engine_mjlab.warm_start` to fold a
    teacher with mismatched observation dimensions into the student actor.
    """
    if warm_start_mode == "teacher_fold":
        from orbit_engine_mjlab.warm_start import fold_teacher_warm_start

        return fold_teacher_warm_start(
            runner,
            env,
            spec,
            output_dir=output_dir,
            context=warm_start_context,
        )
    path = ensure_within_root(
        Path(str(spec.get("checkpoint_path") or "")), output_dir, field_name="warm_start_teacher.checkpoint_path"
    )
    hash_before = _sha256_file(path)
    declared = spec.get("file_hash")
    if not declared:
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "warm_start_teacher requires the frozen artifact file_hash",
            "warm_start_teacher.file_hash",
        )
    if str(declared) != hash_before:
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "warm start teacher file hash does not match the frozen artifact",
            "warm_start_teacher.file_hash",
        )
    payload = _load_checkpoint_payload(path)
    raw_actor = payload.get("actor_state_dict")
    if not isinstance(raw_actor, dict) or not raw_actor:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "warm start teacher checkpoint has no actor_state_dict",
            "warm_start_teacher.checkpoint_path",
        )
    actor_state = dict(raw_actor)
    if "std" in actor_state and "distribution.std_param" not in actor_state:
        actor_state["distribution.std_param"] = actor_state.pop("std")
    if "log_std" in actor_state and "distribution.log_std_param" not in actor_state:
        actor_state["distribution.log_std_param"] = actor_state.pop("log_std")
    problem = _state_mismatch(actor_state, runner.alg.actor.state_dict())
    if problem is not None:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            f"teacher actor is not structurally compatible with the student actor: {problem}",
            "warm_start_teacher",
        )
    runner.alg.actor.load_state_dict(actor_state, strict=True)
    critic_loaded = False
    critic_state = payload.get("critic_state_dict")
    if isinstance(critic_state, dict) and critic_state:
        if _state_mismatch(critic_state, runner.alg.critic.state_dict()) is None:
            runner.alg.critic.load_state_dict(critic_state, strict=True)
            critic_loaded = True
    _reset_warm_start_progress(runner, env)
    return {
        "mode": "frozen_teacher",
        "policy_artifact_id": spec.get("policy_artifact_id"),
        "version": spec.get("version"),
        "file_hash": declared,
        "checkpoint_path": str(path),
        "file_hash_before": hash_before,
        "actor_loaded": True,
        "critic_loaded": critic_loaded,
    }


# Checkpoint ``infos`` key holding what rsl_rl does not save for distillation.
RESUME_STATE_KEY = "orbit_distill_resume"


def _resume_rejection(message: str) -> SpecRejected:
    return SpecRejected("INVALID_CHECKPOINT", message, "resume_checkpoint")


def _load_resume_payload(path: Path, *, max_iterations: int) -> dict[str, Any]:
    """Read and check a distillation checkpoint before the environment is built."""
    try:
        if not _checkpoint_tensors_finite(path):
            raise ValueError("non-finite weights")
        payload = _load_checkpoint_payload(path)
        _reject_teacher_artifact(path, payload)
    except Exception as exc:
        raise _resume_rejection(str(exc)) from exc
    missing = [
        key
        for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter")
        if key not in payload
    ]
    if missing:
        raise _resume_rejection(f"checkpoint lacks training state: {', '.join(missing)}")
    completed = int(payload["iter"]) + 1
    if completed >= int(max_iterations):
        raise _resume_rejection(
            f"checkpoint already completed {completed} of {int(max_iterations)} iterations; nothing to resume"
        )
    return payload


def _restore_distillation_state(
    runner: Any,
    path: Path,
    payload: dict[str, Any],
    balancing: _BalancingRuntime | None,
) -> dict[str, Any]:
    """Restore student, critic, optimizers, counters and learning rates for Resume."""
    infos = payload.get("infos") if isinstance(payload.get("infos"), dict) else {}
    state = infos.get(RESUME_STATE_KEY) if isinstance(infos.get(RESUME_STATE_KEY), dict) else {}
    distill_opt = balancing.distill_opt if balancing is not None else None
    if distill_opt is not None:
        saved = state.get("distill_optimizer")
        if not isinstance(saved, dict):
            raise _resume_rejection(
                "checkpoint has no decoupled distillation optimizer state (written before resume support)"
            )
        schedule = str(distill_opt.settings.get("lr_schedule") or "constant")
        total = int(state.get("distill_total_steps") or 0)
        if schedule != "constant" and total != distill_opt.total_steps:
            raise _resume_rejection(
                f"{schedule} distill lr schedule spans {total} updates but this run declares "
                f"{distill_opt.total_steps}; keep max_iterations unchanged"
            )
    try:
        # Full load: actor, critic (with normalizers), PPO Adam, iter and common_step_counter.
        runner.load(str(path))
        _restore_learning_rate(runner, _saved_learning_rate(payload, runner))
        if distill_opt is not None:
            distill_opt.load_state_dict(state["distill_optimizer"])
    except Exception as exc:
        raise _resume_rejection(str(exc)) from exc
    return state


def run_distillation(
    *,
    env_cfg: Any,
    max_iterations: int,
    seed: int,
    output_dir: Path,
    algorithm: dict[str, Any] | None,
    save_interval: int | None,
    device: str,
    load_mode: str | None,
    warm_start_checkpoint: Path | None,
    resume_checkpoint: Path | None,
    teachers: list[dict[str, Any]] | None,
    expert_rule_config: dict[str, Any] | None,
    task_revision: dict[str, Any],
    teacher_student_mappings: list[dict[str, Any]] | None = None,
    observation_mappings: list[dict[str, Any]] | None = None,
    warm_start_teacher: dict[str, Any] | None = None,
    resume_lineage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if warm_start_teacher is not None and warm_start_checkpoint is not None:
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "warm_start_teacher and warm_start_checkpoint cannot both be set",
            "warm_start_teacher",
        )
    resuming = resume_checkpoint is not None or load_mode == "resume"
    if resuming:
        if resume_checkpoint is None:
            raise _resume_rejection("resume load_mode requires resume_checkpoint")
        if warm_start_checkpoint is not None or warm_start_teacher is not None:
            raise _resume_rejection("resume never re-applies a warm start")
    resolved = validate_distillation_config(algorithm)
    distill_coef = float(resolved["hyperparameters"]["distill_coef"])
    bc_coef = float(resolved["hyperparameters"]["bc_coef"])
    warm_start_mode = resolved["hyperparameters"].get("warm_start")
    if warm_start_mode == "teacher_fold" and warm_start_teacher is None and not resuming:
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "algorithm warm_start 'teacher_fold' requires warm_start_teacher",
            "algorithm.hyperparameters.warm_start",
        )
    if not isinstance(teachers, list) or len(teachers) < 2:
        raise SpecRejected("DISTILLATION_TEACHERS_REQUIRED", "distillation requires at least two frozen teachers", "teachers")
    if not isinstance(expert_rule_config, dict):
        raise SpecRejected("EXPERT_RULE_INVALID_CONFIG", "expert_rule_config is required for distillation", "expert_rule_config")
    check_distillation_expert_ids(resolved, [str(item.get("expert_id") or "") for item in teachers])
    resume_payload = (
        _load_resume_payload(resume_checkpoint, max_iterations=max_iterations) if resuming else None
    )

    configure_torch_backends()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    log_dir = output_dir / "rsl_rl"
    log_dir.mkdir(parents=True, exist_ok=True)

    student_algorithm = student_ppo_algorithm(resolved)
    params = resolve_ppo_runner_params(
        max_iterations=max_iterations,
        seed=seed,
        algorithm=student_algorithm,
        save_interval=save_interval,
    )
    run_manifest_path, manifest = write_run_manifest(output_dir, params)
    manifest["algorithm_profile"]["algorithm"] = "distillation"
    manifest["algorithm_profile"]["hyperparameters"]["distill_coef"] = distill_coef
    manifest["algorithm_profile"]["hyperparameters"]["bc_coef"] = bc_coef
    for key in BALANCING_HYPERPARAMETER_KEYS:
        if key in resolved["hyperparameters"]:
            manifest["algorithm_profile"]["hyperparameters"][key] = resolved["hyperparameters"][key]
    if "warm_start" in resolved["hyperparameters"]:
        manifest["algorithm_profile"]["hyperparameters"]["warm_start"] = resolved["hyperparameters"]["warm_start"]
    _atomic_write_json(run_manifest_path, manifest)

    teacher_hashes_before: dict[str, str] = {}
    loaded_teachers: list[dict[str, Any]] = []
    contracts = resolve_observation_contracts(task_revision)
    action_dim = 0

    env_cfg.seed = seed
    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    agent_cfg = build_ppo_runner_cfg(
        max_iterations=max_iterations,
        seed=seed,
        algorithm=student_algorithm,
        save_interval=save_interval,
    )
    env = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
    action_dim = int(getattr(env, "num_actions", 0) or 0)
    if action_dim < 1:
        env.close()
        raise SpecRejected(
            "ACTION_CONTRACT_MISMATCH",
            "environment did not expose a positive action dimension",
            "actions",
        )
    runner = MjlabOnPolicyRunner(env, _agent_cfg_dict(agent_cfg), str(log_dir), device)
    manager = getattr(raw_env, "observation_manager", None)
    if manager is None or not hasattr(manager, "active_terms") or not hasattr(manager, "group_obs_term_dim"):
        env.close()
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            "environment did not expose observation term metadata for rule evaluation",
            "observation_contracts",
        )
    try:
        field_layouts = field_layouts_from_terms(
            contracts,
            manager.active_terms,
            manager.group_obs_term_dim,
        )
    except Exception:
        env.close()
        raise

    resolved_mode = load_mode or (
        "warm_start" if warm_start_checkpoint is not None or warm_start_teacher is not None
        else "resume" if resuming else "train"
    )
    warm_start_report: dict[str, Any] | None = None
    if warm_start_teacher is not None:
        try:
            warm_start_report = _warm_start_from_frozen_teacher(
                runner,
                env,
                warm_start_teacher,
                output_dir=output_dir,
                warm_start_mode=warm_start_mode,
                warm_start_context={
                    "task_revision": task_revision,
                    "contracts": contracts,
                    "field_layouts": field_layouts,
                    "observation_mappings": observation_mappings
                    if observation_mappings
                    else (task_revision.get("observation_mappings") or []),
                    "teacher_student_mappings": teacher_student_mappings or [],
                    "teachers": teachers or [],
                    "resolved": resolved,
                    "expert_rule_config": expert_rule_config,
                },
            )
        except Exception:
            env.close()
            raise
    if warm_start_checkpoint is not None:
        payload = _load_checkpoint_payload(warm_start_checkpoint)
        _reject_teacher_artifact(warm_start_checkpoint, payload)
        runner.load(
            str(warm_start_checkpoint),
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False, "rnd": False},
        )
        _reset_warm_start_progress(runner, env)

    for item in teachers:
        path = Path(str(item["checkpoint_path"]))
        digest = _sha256_file(path)
        teacher_hashes_before[str(item["policy_artifact_id"])] = digest
        contract = dict(item.get("observation_contract") or {})
        group = str(item.get("observation_group") or observation_group_name(contract))
        student = next((c for c in contracts if c.get("role") == "student"), {})
        if teacher_reads_student_group(task_revision, contract.get("fields"), student.get("fields")):
            group = "actor"
        obs_dim = int(contract.get("declared_dimension") or 0)
        if obs_dim < 1:
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                "teacher observation contract must declare a positive dimension",
                "teachers.observation_contract.declared_dimension",
            )
        manual_stats = resolve_teacher_normalization(item.get("normalization"))
        if manual_stats is not None and len(manual_stats.mean) != obs_dim:
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                "teacher normalization dimension does not match teacher observation",
                "teachers.normalization",
            )
        model = _load_teacher_actor(
            checkpoint=path,
            obs_dim=obs_dim,
            action_dim=action_dim,
            architecture=dict(item.get("network_architecture") or {}),
            group_name=group,
            device=device,
            allow_internal_normalization=manual_stats is None,
        )
        loaded_teachers.append({
            **item,
            "model": model,
            "group": group,
            "obs_dim": obs_dim,
            "normalization_stats": manual_stats,
        })
    reject_post_norm_for_internal_normalization(
        expert_rule_config,
        {
            str(item["expert_id"]): any(
                str(key).startswith("obs_normalizer.") for key in item["model"].state_dict()
            )
            for item in loaded_teachers
        },
    )
    vector_rules = VectorizedExpertRules(
        expert_rule_config,
        task_revision,
        contracts=contracts,
        layouts=field_layouts,
        device=device,
    )
    rule_experts = {
        str(rule.get("expert_id") or "")
        for rule in (expert_rule_config.get("experts") or [])
        if isinstance(rule, dict)
    }
    loaded_experts = {str(item["expert_id"]) for item in loaded_teachers}
    if rule_experts != loaded_experts:
        raise SpecRejected(
            "EXPERT_RULE_INVALID_CONFIG",
            "expert_rule_config experts must match the selected teachers",
            "expert_rule_config.experts",
        )

    original_save = runner.save

    balancing: _BalancingRuntime | None = None
    reward_buffer: deque[float] = deque(maxlen=100)
    length_buffer: deque[float] = deque(maxlen=100)

    def checked_save(path: str) -> None:
        target = Path(path)
        staged = target.with_name("." + target.name)
        state: dict[str, Any] = {
            "reward_buffer": list(reward_buffer),
            "length_buffer": list(length_buffer),
        }
        if balancing is not None and balancing.distill_opt is not None:
            state["distill_optimizer"] = balancing.distill_opt.state_dict()
            state["distill_total_steps"] = balancing.distill_opt.total_steps
        original_save(str(staged), infos={RESUME_STATE_KEY: state})
        _annotate_checkpoint(staged, learning_rate=float(runner.alg.learning_rate), role=STUDENT_ROLE)
        if not _checkpoint_tensors_finite(staged):
            raise NonFiniteError("checkpoint contains non-finite tensors")
        digest = _sha256_file(staged)
        os.replace(staged, target)
        _atomic_write_json(target.with_suffix(".finite.json"), {"sha256": digest})

    runner.save = checked_save  # type: ignore[method-assign]

    obs = env.get_observations()
    for teacher in loaded_teachers:
        raw_teacher_obs = _obs_group(obs, teacher["group"])
        if int(raw_teacher_obs.shape[-1]) != int(teacher["obs_dim"]):
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                "teacher observation dimension does not match the artifact contract",
                f"teachers.{teacher['expert_id']}.observation_contract.declared_dimension",
            )
    try:
        balancing = _build_balancing_runtime(
            resolved["hyperparameters"],
            list(vector_rules.expert_ids),
            alg=runner.alg,
            device=device,
            max_iterations=int(max_iterations),
        )
    except Exception:
        env.close()
        raise
    effective_settings: dict[str, Any] = {}
    if balancing is not None:
        effective_settings = effective_distillation_settings(
            resolved["hyperparameters"],
            default_updates_per_iteration=int(runner.alg.num_learning_epochs) * int(runner.alg.num_mini_batches),
            default_max_grad_norm=float(runner.alg.max_grad_norm),
        )
        manifest["distillation_effective_settings"] = effective_settings
        _atomic_write_json(run_manifest_path, manifest)
    start_iteration = 0
    # Env steps after Resume during which finished episodes are not recorded.
    carry_steps = 0
    if resume_payload is not None:
        try:
            state = _restore_distillation_state(runner, resume_checkpoint, resume_payload, balancing)
        except Exception:
            env.close()
            raise
        start_iteration = int(resume_payload["iter"]) + 1
        reward_buffer.extend(state.get("reward_buffer") or [])
        length_buffer.extend(state.get("length_buffer") or [])
        # Envs restart from reset, so in-flight sums are not restored. Until every env is past one
        # full episode, finishers are randomly truncated or short-episode heavy: keep the restored
        # window meanwhile so reward and episode_length stay comparable across the Resume.
        if reward_buffer:
            carry_steps = int(env.max_episode_length)
        obs = env.get_observations()
    runner.alg.train_mode()
    vector_rules.enable_cuda_graph(obs)
    last_coverage = {str(item["expert_id"]): 0.0 for item in loaded_teachers}
    last_log_at = time.monotonic()
    finite = True
    num_envs = int(env.num_envs)
    cur_reward_sum = torch.zeros(num_envs, dtype=torch.float32, device=device)
    cur_episode_length = torch.zeros(num_envs, dtype=torch.float32, device=device)
    if hasattr(env, "episode_length_buf") and hasattr(env, "max_episode_length"):
        env.episode_length_buf = torch.randint_like(
            env.episode_length_buf,
            high=int(env.max_episode_length),
        )
    env_steps = 0
    try:
        for iteration in range(start_iteration, int(max_iterations)):
            steps = int(agent_cfg.num_steps_per_env)
            buf_action = torch.zeros(steps, num_envs, action_dim, device=device)
            buf_mean = torch.zeros_like(buf_action)
            buf_std = torch.ones_like(buf_action)
            buf_mask = torch.zeros(steps, num_envs, device=device)
            buf_expert_idx = torch.full((steps, num_envs), -1, dtype=torch.long, device=device)
            coverage_dev = torch.zeros(len(vector_rules.expert_ids), dtype=torch.float64, device=device)
            error_tracker = ErrorTracker(num_envs, device)
            with torch.inference_mode():
                for step in range(steps):
                    routed, when_masks = vector_rules.evaluate_step(obs)
                    coverage_dev += routed.coverage
                    error_tracker.update(routed.error_code)

                    teacher_means: dict[str, torch.Tensor] = {}
                    teacher_stds: dict[str, torch.Tensor] = {}
                    for teacher in loaded_teachers:
                        expert_id = str(teacher["expert_id"])
                        x = _obs_group(obs, teacher["group"])
                        x = vector_rules.apply_transforms(expert_id, "pre_norm", x, when_masks)
                        x = _apply_teacher_normalization(x, teacher.get("normalization_stats"))
                        x = vector_rules.apply_transforms(expert_id, "post_norm", x, when_masks)
                        mean, std = _teacher_forward(teacher["model"], x, teacher["group"])
                        teacher_means[expert_id] = mean
                        teacher_stds[expert_id] = std

                    selected_mean, selected_std, supervise = route_teacher_outputs(
                        routed,
                        torch.stack([teacher_means[i] for i in vector_rules.expert_ids]),
                        torch.stack([teacher_stds[i] for i in vector_rules.expert_ids]),
                    )
                    buf_action[step] = selected_mean
                    buf_mean[step] = selected_mean
                    buf_std[step] = selected_std
                    buf_mask[step] = supervise
                    buf_expert_idx[step] = routed.selected

                    actions = runner.alg.act(obs)
                    next_obs, rewards, dones, extras = env.step(actions.to(env.device))
                    next_obs = next_obs.to(device)
                    rewards = rewards.to(device)
                    dones = dones.to(device)
                    runner.alg.process_env_step(next_obs, rewards, dones, extras)
                    obs = next_obs
                    env_steps += 1
                    carried = env_steps <= carry_steps
                    _update_episode_metrics(
                        cur_reward_sum=cur_reward_sum,
                        cur_episode_length=cur_episode_length,
                        rewards=rewards,
                        dones=dones,
                        reward_buffer=deque() if carried else reward_buffer,
                        length_buffer=deque() if carried else length_buffer,
                    )

                runner.alg.compute_returns(obs)
            loss_dict = _combined_update(
                runner.alg,
                distill_coef,
                bc_coef,
                teacher_action=buf_action,
                teacher_mean=buf_mean,
                teacher_std=buf_std,
                supervise_mask=buf_mask,
                expert_idx=buf_expert_idx,
                balancing=balancing,
            )
            runner.current_learning_iteration = iteration
            # One host sync per iteration: rule errors and mask coverage. A rule error raised
            # here happens after this iteration's optimizer step but before its metrics,
            # checkpoint, and lineage are written, so nothing from the invalid iteration is persisted.
            error_tracker.raise_if_any()
            mean_coverage = (coverage_dev / max(steps, 1)).tolist()
            last_coverage = {
                expert_id: float(mean_coverage[i]) for i, expert_id in enumerate(vector_rules.expert_ids)
            }
            reward = float(statistics.mean(reward_buffer)) if reward_buffer else 0.0
            episode_length = float(statistics.mean(length_buffer)) if length_buffer else 0.0
            now = time.monotonic()
            fps = float(steps * max(int(env.num_envs), 1)) / max(now - last_log_at, 1e-6)
            last_log_at = now
            row = {
                "iteration": iteration,
                "reward": reward,
                "episode_length": episode_length,
                "fps": fps,
                "ppo_loss": loss_dict["ppo_loss"],
                "distill_loss": loss_dict["distill_loss"],
                "bc_loss": loss_dict["bc_loss"],
                "mask_coverage": last_coverage,
            }
            if env_steps <= carry_steps:
                row["episode_metrics_carried_over"] = True
            if balancing is not None:
                # Additive PET-153 diagnostics. Only present when a balancing or optimizer field is configured.
                for key in ("per_expert_bc_loss", "per_expert_distill_loss", "ppo_lr", "distill_lr"):
                    row[key] = loss_dict[key]
            if not all(math.isfinite(float(row[key])) for key in ("reward", "episode_length", "fps", "ppo_loss", "distill_loss", "bc_loss")):
                finite = False
            if balancing is not None and not all(
                math.isfinite(float(value))
                for key in ("per_expert_bc_loss", "per_expert_distill_loss")
                for value in row[key].values()
            ):
                finite = False
            _append_metrics(metrics_path, row)
            if save_interval and (iteration + 1) % int(save_interval) == 0:
                runner.save(str(log_dir / f"model_{iteration}.pt"))
        runner.save(str(log_dir / f"model_{max(int(max_iterations) - 1, 0)}.pt"))
    finally:
        env.close()

    candidates = sorted(
        log_dir.glob("model_*.pt"),
        key=lambda p: int(p.stem[6:]) if p.stem[6:].isdigit() else -1,
    )
    if not candidates:
        raise RuntimeError("distillation runner did not write a checkpoint")
    checkpoint_path = output_dir / "checkpoint.pt"
    tmp_ckpt = output_dir / "checkpoint.pt.tmp"
    # Runner saves are already annotated, finite-checked and atomically
    # published by checked_save above. Copy those exact bytes: re-saving the
    # copy would change the serialized bytes and make lineage hashes disagree.
    tmp_ckpt.write_bytes(candidates[-1].read_bytes())
    os.replace(tmp_ckpt, checkpoint_path)
    if not _checkpoint_tensors_finite(checkpoint_path):
        finite = False
    checkpoint_sha256 = _sha256_file(checkpoint_path)

    teacher_hashes_after = {
        str(item["policy_artifact_id"]): _sha256_file(Path(str(item["checkpoint_path"])))
        for item in loaded_teachers
    }
    if teacher_hashes_after != teacher_hashes_before:
        raise RuntimeError("teacher weights changed during distillation")

    if warm_start_report is not None:
        warm_start_report["file_hash_after"] = _sha256_file(Path(warm_start_report["checkpoint_path"]))
        if warm_start_report["file_hash_after"] != warm_start_report["file_hash_before"]:
            raise RuntimeError("warm start teacher weights changed during distillation")

    lineage = {
        "student_checkpoint_id": None,
        "student_checkpoint_path": str(checkpoint_path.resolve()),
        "student_checkpoint_sha256": checkpoint_sha256,
        "teachers": [
            {
                "policy_artifact_id": item["policy_artifact_id"],
                "version": item.get("version"),
                "file_hash": item.get("file_hash"),
                "observation_contract": item.get("observation_contract"),
                "normalization": item.get("normalization"),
                "file_hash_before": teacher_hashes_before[str(item["policy_artifact_id"])],
                "file_hash_after": teacher_hashes_after[str(item["policy_artifact_id"])],
            }
            for item in teachers
        ],
        "teacher_student_mappings": list(teacher_student_mappings or []),
        "observation_mappings": list(observation_mappings or task_revision.get("observation_mappings") or []),
        "expert_rule_config": expert_rule_config,
        "algorithm": resolved,
        "teacher_weight_sha256": {
            "before": teacher_hashes_before,
            "after": teacher_hashes_after,
        },
    }
    if effective_settings:
        lineage["effective_settings"] = effective_settings
    if warm_start_report is not None:
        lineage["warm_start"] = warm_start_report
    if resuming:
        lineage["resume"] = {**(resume_lineage or {}), "start_iteration": start_iteration}
    _atomic_write_json(output_dir / "distillation_lineage.json", lineage)

    result = {
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_sha256": checkpoint_sha256,
        "finite": finite,
        "iterations": int(max_iterations) - start_iteration,
        "final_iteration": int(runner.current_learning_iteration),
        "load_mode": resolved_mode,
        "metrics_path": str(metrics_path.resolve()),
        "run_manifest_path": str(run_manifest_path.resolve()),
        "engine_defaults": manifest["engine_defaults"],
    }
    if warm_start_report is not None:
        result["warm_start"] = warm_start_report
    if not finite:
        raise NonFiniteError("non-finite metrics or checkpoint tensors")
    return result
