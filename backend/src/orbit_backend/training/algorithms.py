"""Finite Algorithm Registry for the control plane.

Must never import ``orbit_engine_mjlab``, ``torch``, ``mjlab``, or ``warp``.
Training Service uses this registry to select an adapter kind; algorithm loss
math stays inside the engine adapter.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any


PPO_ALGORITHM_KIND = "rsl_rl_ppo"
DISTILLATION_ALGORITHM_KIND = "distillation"

PPO_HYPERPARAMETER_KEYS: frozenset[str] = frozenset(
    {
        "learning_rate",
        "num_steps_per_env",
        "clip_param",
        "actor_hidden_dims",
        "critic_hidden_dims",
        "activation",
        "obs_normalization",
        # ORW-85: RSL-RL PPO algorithm hyperparameters (optional; unset keeps engine defaults).
        "num_learning_epochs",
        "entropy_coef",
        "gamma",
        "lam",
        "value_loss_coef",
        "use_clipped_value_loss",
        "max_grad_norm",
        "desired_kl",
        "schedule",
        "init_std",
    }
)
# Training-only PPO hyperparameters stripped from inference (eval/export) specs.
PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS: frozenset[str] = frozenset(
    {
        "num_learning_epochs",
        "entropy_coef",
        "gamma",
        "lam",
        "value_loss_coef",
        "use_clipped_value_loss",
        "max_grad_norm",
        "desired_kl",
        "schedule",
        "init_std",
    }
)
# Distillation loss coefficients live on AlgorithmProfile.hyperparameters.
# PET-113 fills the concrete training math; PET-109 only reserves the location.
DISTILLATION_HYPERPARAMETER_KEYS: frozenset[str] = frozenset(
    {
        "learning_rate",
        "num_steps_per_env",
        "clip_param",
        "actor_hidden_dims",
        "critic_hidden_dims",
        "activation",
        "obs_normalization",
        "distill_coef",
        "bc_coef",
        "expert_weights",
        "sample_balancing",
        "distill_optimizer",
        "warm_start",
    }
)
# Training-only keys never belong in evaluation, export, playback or
# forensics algorithm snapshots (mirrors student_ppo_algorithm in the engine).
DISTILLATION_TRAINING_ONLY_KEYS: frozenset[str] = (
    DISTILLATION_HYPERPARAMETER_KEYS - PPO_HYPERPARAMETER_KEYS
)


@dataclass(frozen=True)
class AlgorithmKind:
    kind: str
    implemented: bool
    hyperparameter_keys: frozenset[str]
    observation_roles: tuple[str, ...]
    description: str


REGISTERED_ALGORITHMS: dict[str, AlgorithmKind] = {
    PPO_ALGORITHM_KIND: AlgorithmKind(
        kind=PPO_ALGORITHM_KIND,
        implemented=True,
        hyperparameter_keys=PPO_HYPERPARAMETER_KEYS,
        observation_roles=("student", "critic", "evaluation"),
        description="RSL-RL PPO adapter. Uses each policy observation contract.",
    ),
    DISTILLATION_ALGORITHM_KIND: AlgorithmKind(
        kind=DISTILLATION_ALGORITHM_KIND,
        implemented=True,
        hyperparameter_keys=DISTILLATION_HYPERPARAMETER_KEYS,
        observation_roles=("student", "critic", "teacher", "evaluation"),
        description=(
            "Multi-teacher distillation adapter. Students and teachers keep "
            "independent observation contracts; teachers stay frozen."
        ),
    ),
}

REGISTERED_ALGORITHM_KINDS: frozenset[str] = frozenset(REGISTERED_ALGORITHMS)


def get_algorithm_kind(kind: str | None) -> AlgorithmKind | None:
    if kind is None:
        return REGISTERED_ALGORITHMS[PPO_ALGORITHM_KIND]
    if not isinstance(kind, str):
        return None
    return REGISTERED_ALGORITHMS.get(kind)


def inference_algorithm_profile(
    algorithm_payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Return an inference-shaped copy of a frozen run algorithm snapshot.

    Training-only keys stay out of evaluation/export specs, meta, forensics
    and snapshot checks: distillation snapshots become PPO-shaped with
    distillation-only keys removed, while PPO snapshots drop the ORW-85
    training-only runner keys. The stored run snapshot is never mutated.
    """
    if not isinstance(algorithm_payload, dict):
        return algorithm_payload
    if algorithm_payload.get("algorithm") != DISTILLATION_ALGORITHM_KIND:
        return strip_ppo_training_hyperparameters(copy.deepcopy(algorithm_payload))
    hparams = algorithm_payload.get("hyperparameters")
    source = hparams if isinstance(hparams, dict) else {}
    cleaned = {
        key: copy.deepcopy(value)
        for key, value in source.items()
        if key not in DISTILLATION_TRAINING_ONLY_KEYS
        and key not in PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS
    }
    return {
        "id": algorithm_payload.get("id") or "distillation_default",
        "algorithm": PPO_ALGORITHM_KIND,
        "hyperparameters": cleaned,
    }


def algorithm_profile_content_sha256(algorithm: str, hyperparameters: dict[str, Any]) -> str:
    """Stable content hash for an AlgorithmProfile (id/lineage excluded)."""
    canonical = json.dumps(
        {"algorithm": algorithm, "hyperparameters": hyperparameters},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def strip_ppo_training_hyperparameters(algorithm: Any) -> Any:
    """Return an inference (eval/export) copy of an AlgorithmProfile snapshot.

    Training-only PPO hyperparameters are removed so they do not leak into
    eval/export specs; distillation and unknown-key payloads pass through
    unchanged so validation still rejects unsupported keys.
    """
    if not isinstance(algorithm, dict):
        return algorithm
    kind = algorithm.get("algorithm")
    if kind not in (None, PPO_ALGORITHM_KIND):
        return algorithm
    hyperparameters = algorithm.get("hyperparameters")
    if not isinstance(hyperparameters, dict):
        return algorithm
    if not any(key in hyperparameters for key in PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS):
        return algorithm
    stripped = dict(algorithm)
    stripped["hyperparameters"] = {
        key: value
        for key, value in hyperparameters.items()
        if key not in PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS
    }
    return stripped


def list_registered_algorithms() -> list[dict[str, Any]]:
    return [
        {
            "algorithm": item.kind,
            "implemented": item.implemented,
            "hyperparameter_keys": sorted(item.hyperparameter_keys),
            "observation_roles": list(item.observation_roles),
            "description": item.description,
        }
        for item in REGISTERED_ALGORITHMS.values()
    ]
