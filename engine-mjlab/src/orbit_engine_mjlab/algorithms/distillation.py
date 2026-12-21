"""Distillation Algorithm Adapter interface.

Training math is out of scope for PET-109. Selecting this algorithm must fail
before a training process starts. The adapter still accepts per-policy
observation contracts so PET-113 can implement heterogeneous teachers.
"""

from __future__ import annotations

from typing import Any

from orbit_engine_mjlab.algorithms.registry import (
    DISTILLATION_ALGORITHM_KIND,
    DISTILLATION_HYPERPARAMETER_KEYS,
)
from orbit_engine_mjlab.observation_contracts import policy_input_contract
from orbit_engine_mjlab.smoke_spec import SpecRejected

_ALLOWED_TOP_KEYS = frozenset({"id", "algorithm", "hyperparameters"})


class DistillationAdapter:
    kind = DISTILLATION_ALGORITHM_KIND

    def validate_config(self, algorithm_payload: dict[str, Any] | None) -> dict[str, Any]:
        if algorithm_payload is None or not isinstance(algorithm_payload, dict):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                "algorithm profile must be an object",
                "algorithm",
            )
        unknown_top = sorted(key for key in algorithm_payload if key not in _ALLOWED_TOP_KEYS)
        if unknown_top:
            key = unknown_top[0]
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"mjlab engine does not support algorithm profile field '{key}'",
                f"algorithm.{key}",
            )
        hparams = algorithm_payload.get("hyperparameters")
        if hparams is None:
            hparams = {}
        elif not isinstance(hparams, dict):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                "algorithm hyperparameters must be an object",
                "algorithm.hyperparameters",
            )
        unknown_keys = sorted(key for key in hparams if key not in DISTILLATION_HYPERPARAMETER_KEYS)
        if unknown_keys:
            key = unknown_keys[0]
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"distillation adapter does not support algorithm hyperparameter '{key}'",
                f"algorithm.hyperparameters.{key}",
            )
        return {
            "id": algorithm_payload.get("id") or "distillation_default",
            "algorithm": DISTILLATION_ALGORITHM_KIND,
            "hyperparameters": dict(hparams),
        }

    def observation_contract(self, task_revision: dict[str, Any], *, policy_id: str) -> dict[str, Any]:
        return policy_input_contract(task_revision, policy_id=policy_id)

    def _reject(self) -> None:
        raise SpecRejected(
            "ALGORITHM_NOT_IMPLEMENTED",
            "algorithm 'distillation' is registered but not implemented",
            "algorithm.algorithm",
        )

    def train(self, **kwargs: Any) -> dict[str, Any]:
        self.validate_config(kwargs.get("algorithm"))
        self._reject()
        raise AssertionError("unreachable")

    def save(self, **kwargs: Any) -> dict[str, Any]:
        self._reject()
        raise AssertionError("unreachable")

    def load(self, **kwargs: Any) -> Any:
        self._reject()
        raise AssertionError("unreachable")

    def evaluate(self, **kwargs: Any) -> dict[str, Any]:
        self._reject()
        raise AssertionError("unreachable")

    def export(self, **kwargs: Any) -> dict[str, Any]:
        self._reject()
        raise AssertionError("unreachable")
