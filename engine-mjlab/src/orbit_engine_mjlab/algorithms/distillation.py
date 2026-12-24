"""Distillation Algorithm Adapter.

Students and teachers keep independent observation contracts. Teachers stay
frozen. CPU import of this module must not pull torch, mjlab, warp, or rsl_rl.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from orbit_engine_mjlab.algorithms.registry import DISTILLATION_ALGORITHM_KIND
from orbit_engine_mjlab.distillation_config import student_ppo_algorithm, validate_distillation_config
from orbit_engine_mjlab.observation_contracts import policy_input_contract
from orbit_engine_mjlab.smoke_spec import SpecRejected


class DistillationAdapter:
    kind = DISTILLATION_ALGORITHM_KIND

    def validate_config(self, algorithm_payload: dict[str, Any] | None) -> dict[str, Any]:
        return validate_distillation_config(algorithm_payload)

    def observation_contract(self, task_revision: dict[str, Any], *, policy_id: str) -> dict[str, Any]:
        return policy_input_contract(task_revision, policy_id=policy_id)

    def train(self, **kwargs: Any) -> dict[str, Any]:
        self.validate_config(kwargs.get("algorithm"))
        if kwargs.get("resume_checkpoint") is not None or kwargs.get("load_mode") == "resume":
            raise SpecRejected(
                "INVALID_CHECKPOINT",
                "distillation runs reject resume; student initialization uses warm start",
                "resume_checkpoint",
            )
        spec = kwargs.get("spec")
        raw = getattr(spec, "raw", {}) if spec is not None else {}
        teachers = kwargs.get("teachers") or raw.get("teachers")
        expert_rule_config = kwargs.get("expert_rule_config") or raw.get("expert_rule_config")
        if not isinstance(teachers, list) or len(teachers) < 2:
            raise SpecRejected(
                "DISTILLATION_TEACHERS_REQUIRED",
                "distillation requires at least two frozen teachers",
                "teachers",
            )
        if not isinstance(expert_rule_config, dict):
            raise SpecRejected(
                "EXPERT_RULE_INVALID_CONFIG",
                "expert_rule_config is required for distillation",
                "expert_rule_config",
            )
        from orbit_engine_mjlab.distillation import run_distillation

        return run_distillation(
            env_cfg=kwargs["env_cfg"],
            max_iterations=kwargs["max_iterations"],
            seed=kwargs["seed"],
            output_dir=kwargs["output_dir"],
            algorithm=kwargs.get("algorithm"),
            save_interval=kwargs.get("save_interval"),
            device=kwargs.get("device") or "cuda:0",
            load_mode=kwargs.get("load_mode"),
            warm_start_checkpoint=kwargs.get("warm_start_checkpoint"),
            resume_checkpoint=kwargs.get("resume_checkpoint"),
            teachers=teachers,
            expert_rule_config=expert_rule_config,
            task_revision=kwargs.get("task_revision")
            or (spec.task_revision if spec is not None else {}),
            teacher_student_mappings=raw.get("teacher_student_mappings") or [],
            warm_start_teacher=kwargs.get("warm_start_teacher") or raw.get("warm_start_teacher"),
            observation_mappings=raw.get("observation_mappings")
            or ((spec.task_revision if spec is not None else {}) or {}).get("observation_mappings")
            or [],
        )

    def save(self, **kwargs: Any) -> dict[str, Any]:
        return dict(kwargs)

    def load(self, **kwargs: Any) -> Any:
        runner = kwargs["runner"]
        checkpoint = kwargs["checkpoint"]
        device = kwargs.get("device")
        runner.load(str(checkpoint), map_location=device)
        return runner.get_inference_policy(device=device)

    def evaluate(self, **kwargs: Any) -> dict[str, Any]:
        from orbit_engine_mjlab.evaluate import run_evaluation

        smoke = kwargs["smoke"]
        student_smoke = replace(smoke, algorithm=student_ppo_algorithm(smoke.algorithm))
        raw = dict(kwargs.get("raw") or {})
        raw.setdefault("policy_id", "student")
        return run_evaluation(smoke=student_smoke, raw=raw, output_dir=kwargs["output_dir"])

    def export(self, **kwargs: Any) -> dict[str, Any]:
        from orbit_engine_mjlab.export_policy import run_export

        smoke = kwargs["smoke"]
        # run_export writes student_input_contract(task_revision) as the input
        # contract and verifies ONNX against that student-only observation.
        student_smoke = replace(smoke, algorithm=student_ppo_algorithm(smoke.algorithm))
        return run_export(smoke=student_smoke, raw=kwargs.get("raw") or {}, output_dir=kwargs["output_dir"])
