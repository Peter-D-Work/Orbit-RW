"""Finite engine Algorithm Registry and adapter lookup.

Must never import torch, mjlab, warp, or rsl_rl at module import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from orbit_engine_mjlab.smoke_spec import SpecRejected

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


REGISTERED_ALGORITHMS: dict[str, AlgorithmKind] = {
    PPO_ALGORITHM_KIND: AlgorithmKind(
        kind=PPO_ALGORITHM_KIND,
        implemented=True,
        hyperparameter_keys=PPO_HYPERPARAMETER_KEYS,
        observation_roles=("student", "critic", "evaluation"),
    ),
    DISTILLATION_ALGORITHM_KIND: AlgorithmKind(
        kind=DISTILLATION_ALGORITHM_KIND,
        implemented=True,
        hyperparameter_keys=DISTILLATION_HYPERPARAMETER_KEYS,
        observation_roles=("student", "critic", "teacher", "evaluation"),
    ),
}

REGISTERED_ALGORITHM_KINDS: frozenset[str] = frozenset(REGISTERED_ALGORITHMS)
IMPLEMENTED_ALGORITHM_KINDS: frozenset[str] = frozenset(
    kind for kind, item in REGISTERED_ALGORITHMS.items() if item.implemented
)


class AlgorithmAdapter(Protocol):
    kind: str

    def validate_config(self, algorithm_payload: dict[str, Any] | None) -> dict[str, Any]:
        """Validate algorithm configuration without launching training."""

    def train(self, **kwargs: Any) -> dict[str, Any]:
        """Run the algorithm training loop."""

    def save(self, **kwargs: Any) -> dict[str, Any]:
        """Persist algorithm checkpoint state."""

    def load(self, **kwargs: Any) -> Any:
        """Load a saved policy for evaluation or export."""

    def evaluate(self, **kwargs: Any) -> dict[str, Any]:
        """Rebuild the policy from the run snapshot and evaluate it."""

    def export(self, **kwargs: Any) -> dict[str, Any]:
        """Rebuild the policy from the run snapshot and export it."""


def resolve_algorithm_kind(algorithm_payload: dict[str, Any] | None) -> str:
    if algorithm_payload is None:
        return PPO_ALGORITHM_KIND
    if not isinstance(algorithm_payload, dict):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "algorithm profile must be an object",
            "algorithm",
        )
    raw_kind = algorithm_payload.get("algorithm")
    if raw_kind is None:
        return PPO_ALGORITHM_KIND
    if not isinstance(raw_kind, str) or raw_kind not in REGISTERED_ALGORITHM_KINDS:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"mjlab engine does not support algorithm '{raw_kind}'",
            "algorithm.algorithm",
        )
    return raw_kind


def require_implemented(kind: str) -> AlgorithmKind:
    item = REGISTERED_ALGORITHMS.get(kind)
    if item is None:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"mjlab engine does not support algorithm '{kind}'",
            "algorithm.algorithm",
        )
    if not item.implemented:
        raise SpecRejected(
            "ALGORITHM_NOT_IMPLEMENTED",
            f"algorithm '{kind}' is registered but not implemented",
            "algorithm.algorithm",
        )
    return item


def get_adapter(kind: str) -> AlgorithmAdapter:
    require_implemented(kind)
    if kind == PPO_ALGORITHM_KIND:
        from orbit_engine_mjlab.algorithms.ppo import PpoAdapter

        return PpoAdapter()
    from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter

    return DistillationAdapter()


def get_adapter_for_payload(algorithm_payload: dict[str, Any] | None) -> AlgorithmAdapter:
    return get_adapter(resolve_algorithm_kind(algorithm_payload))
