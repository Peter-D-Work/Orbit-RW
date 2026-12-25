"""Finite Algorithm Registry for the control plane.

Must never import ``orbit_engine_mjlab``, ``torch``, ``mjlab``, or ``warp``.
Training Service uses this registry to select an adapter kind; algorithm loss
math stays inside the engine adapter.
"""

from __future__ import annotations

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


def algorithm_profile_content_sha256(algorithm: str, hyperparameters: dict[str, Any]) -> str:
    """Stable content hash for an AlgorithmProfile (id/lineage excluded)."""
    canonical = json.dumps(
        {"algorithm": algorithm, "hyperparameters": hyperparameters},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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
