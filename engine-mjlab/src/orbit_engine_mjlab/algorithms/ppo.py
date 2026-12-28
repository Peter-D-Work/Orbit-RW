"""PPO Algorithm Adapter. Keeps the existing train / eval / export contract."""

from __future__ import annotations

from typing import Any

from orbit_engine_mjlab.algorithms.registry import PPO_ALGORITHM_KIND
from orbit_engine_mjlab.observation_contracts import policy_input_contract
from orbit_engine_mjlab.ppo_config import validate_algorithm_profile


class PpoAdapter:
    kind = PPO_ALGORITHM_KIND

    def validate_config(self, algorithm_payload: dict[str, Any] | None) -> dict[str, Any]:
        profile = validate_algorithm_profile(algorithm_payload)
        return {
            "id": profile.profile_id,
            "algorithm": profile.algorithm,
            "hyperparameters": {
                "learning_rate": profile.learning_rate,
                "num_steps_per_env": profile.num_steps_per_env,
                "clip_param": profile.clip_param,
                **profile.network,
                **profile.ppo,
            },
        }

    def observation_contract(self, task_revision: dict[str, Any], *, policy_id: str = "student") -> dict[str, Any]:
        return policy_input_contract(task_revision, policy_id=policy_id)

    def train(self, **kwargs: Any) -> dict[str, Any]:
        from orbit_engine_mjlab.ppo import run_ppo

        return run_ppo(**kwargs)

    def save(self, **kwargs: Any) -> dict[str, Any]:
        # PPO checkpoints are written by run_ppo; keep the lifecycle method present.
        return dict(kwargs)

    def load(self, **kwargs: Any) -> Any:
        runner = kwargs["runner"]
        checkpoint = kwargs["checkpoint"]
        device = kwargs.get("device")
        runner.load(str(checkpoint), map_location=device)
        return runner.get_inference_policy(device=device)

    def evaluate(self, **kwargs: Any) -> dict[str, Any]:
        from orbit_engine_mjlab.evaluate import run_evaluation

        return run_evaluation(**kwargs)

    def export(self, **kwargs: Any) -> dict[str, Any]:
        from orbit_engine_mjlab.export_policy import run_export

        return run_export(**kwargs)
