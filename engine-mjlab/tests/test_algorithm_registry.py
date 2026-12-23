"""CPU tests for engine Algorithm Registry and Distillation rejection (PET-109)."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter
from orbit_engine_mjlab.algorithms.registry import (
    DISTILLATION_ALGORITHM_KIND,
    PPO_ALGORITHM_KIND,
    REGISTERED_ALGORITHM_KINDS,
    resolve_algorithm_kind,
)
from orbit_engine_mjlab.ppo_config import resolve_ppo_runner_params, validate_algorithm_profile
from orbit_engine_mjlab.smoke_spec import SpecRejected


def test_registry_contains_ppo_and_distillation() -> None:
    assert REGISTERED_ALGORITHM_KINDS == frozenset({PPO_ALGORITHM_KIND, DISTILLATION_ALGORITHM_KIND})
    assert resolve_algorithm_kind({"algorithm": "rsl_rl_ppo"}) == "rsl_rl_ppo"
    assert resolve_algorithm_kind({"algorithm": "distillation"}) == "distillation"


def test_ppo_config_still_validates() -> None:
    profile = validate_algorithm_profile(
        {
            "id": "ppo_default",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {"learning_rate": 3e-4, "num_steps_per_env": 24, "clip_param": 0.2},
        }
    )
    assert profile.algorithm == "rsl_rl_ppo"
    params = resolve_ppo_runner_params(
        max_iterations=2,
        seed=0,
        algorithm={"id": "ppo_custom", "algorithm": "rsl_rl_ppo", "hyperparameters": {"clip_param": 0.1}},
    )
    assert params.clip_param == 0.1


def test_unknown_algorithm_rejected() -> None:
    with pytest.raises(SpecRejected) as exc:
        validate_algorithm_profile({"id": "sac_1", "algorithm": "sac", "hyperparameters": {}})
    assert exc.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc.value.target == "algorithm.algorithm"


def test_distillation_config_is_implemented() -> None:
    payload = {
        "id": "distill_1",
        "algorithm": "distillation",
        "hyperparameters": {"distill_coef": 0.4},
    }
    resolved = DistillationAdapter().validate_config(payload)
    assert resolved["algorithm"] == "distillation"
    assert resolved["hyperparameters"]["distill_coef"] == 0.4
    profile = validate_algorithm_profile(payload)
    assert profile.algorithm == "distillation"
    with pytest.raises(SpecRejected) as train_exc:
        DistillationAdapter().train(algorithm=payload)
    assert train_exc.value.code == "DISTILLATION_TEACHERS_REQUIRED"


def _hetero_task() -> dict:
    student_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
        {"name": "last_action", "component_type": "last_action", "params": {}},
    ]
    recovery_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
        {"name": "joint_vel", "component_type": "joint_vel", "params": {"joint_names": ["hip"]}},
        {"name": "teacher_priv", "component_type": "base_lin_vel", "params": {"body_name": "base"}},
    ]

    def contract(contract_id: str, role: str, policy_id: str, fields: list[dict]) -> dict:
        units = {"joint_pos": "rad", "joint_vel": "rad/s", "last_action": "1", "base_lin_vel": "m/s"}
        frames = {"joint_pos": "joint", "joint_vel": "joint", "last_action": "action", "base_lin_vel": "body"}
        return {
            "contract_id": contract_id,
            "role": role,
            "policy_id": policy_id,
            "fields": fields,
            "source": "robot_state",
            "timestep": "control_step",
            "units": {item["name"]: units[item["component_type"]] for item in fields},
            "frames": {item["name"]: frames[item["component_type"]] for item in fields},
            "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
        }

    return {
        "observations": student_fields,
        "observation_contracts": [
            contract("student", "student", "student", student_fields),
            contract("critic", "critic", "critic", student_fields),
            contract("recovery_teacher", "teacher", "recovery_teacher", recovery_fields),
        ],
    }


def test_adapter_accepts_policy_observation_contract() -> None:
    task = _hetero_task()
    student = DistillationAdapter().observation_contract(task, policy_id="student")
    teacher = DistillationAdapter().observation_contract(task, policy_id="recovery_teacher")
    assert len(student["fields"]) != len(teacher["fields"])


def test_registry_modules_do_not_import_gpu_libraries() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else str(src_dir)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, orbit_engine_mjlab.algorithms.registry, "
                "orbit_engine_mjlab.algorithms.distillation; "
                "assert not ({'mjlab', 'torch', 'warp', 'rsl_rl'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr

    banned = {"mjlab", "torch", "warp", "rsl_rl"}
    registry_path = src_dir / "orbit_engine_mjlab" / "algorithms" / "registry.py"
    tree = ast.parse(registry_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned
