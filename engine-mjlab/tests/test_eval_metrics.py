"""CPU tests for protocol metric helpers. Must not import torch, mjlab, or warp."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

from orbit_engine_mjlab.eval_metrics import (
    aggregate_cells,
    compute_cell_metrics,
    terminated_episode_rate,
)
from orbit_engine_mjlab.evaluate import (
    _eval_obs_groups,
    _is_policy_artifact_target,
    _policy_artifact_architecture,
    _policy_artifact_normalization,
)
from orbit_engine_mjlab.smoke_spec import SmokeSpec


def test_eval_metrics_module_does_not_import_gpu_stack() -> None:
    source = Path(__file__).resolve().parents[1] / "src" / "orbit_engine_mjlab" / "eval_metrics.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".", 1)[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".", 1)[0])
    assert imported.isdisjoint({"torch", "mjlab", "warp"})


def test_terminated_episode_rate_counts_episodes_not_steps() -> None:
    assert terminated_episode_rate([True, False, False, False]) == 0.25


def test_cell_metrics_include_locomotion_and_recovery() -> None:
    metrics = compute_cell_metrics(
        [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
        step_rewards=[1.0, 1.0, 0.0],
        episode_returns=[2.0, 1.0],
        terminated_flags=[False, True],
        field_values={},
    )
    assert metrics["locomotion_return"] == 1.5
    assert metrics["recovery_success"] == 0.5
    cells = [
        {"seed": 1, "scene_id": "flat", "metrics": metrics},
        {"seed": 2, "scene_id": "flat", "metrics": metrics},
    ]
    aggregates = aggregate_cells(cells, ["locomotion_return", "recovery_success"])
    assert aggregates["locomotion_return"] == 1.5


def test_eval_obs_groups_bind_teacher_group_to_actor() -> None:
    assert _eval_obs_groups("actor") == {"actor": ("actor",), "critic": ("critic",)}
    assert _eval_obs_groups("teacher_walk_teacher") == {
        "actor": ("teacher_walk_teacher",),
        "critic": ("teacher_walk_teacher",),
    }


def test_evaluate_module_cpu_import_does_not_pull_gpu_stack() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else str(src_dir)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, orbit_engine_mjlab.evaluate; "
                "assert not ({'mjlab', 'torch', 'warp', 'rsl_rl'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_policy_artifact_eval_helpers_resolve_arch_and_normalization(tmp_path: Path) -> None:
    smoke = SmokeSpec(
        workspace_root=tmp_path,
        compiled_mjcf_path=tmp_path / "m.xml",
        task_revision={},
        num_envs=1,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=tmp_path,
        algorithm={
            "id": "policy_artifact:par_1",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "actor_hidden_dims": [128, 64],
                "critic_hidden_dims": [256, 256],
                "activation": "tanh",
                "obs_normalization": True,
            },
        },
    )
    assert _is_policy_artifact_target({"target": {"kind": "policy_artifact", "id": "par_1"}}) is True
    assert _is_policy_artifact_target({"target": {"kind": "checkpoint", "id": "ckpt_1"}}) is False
    assert _is_policy_artifact_target({}) is False

    # Prefers explicit network_architecture and falls back to algorithm hyperparameters.
    assert _policy_artifact_architecture(
        smoke, {"network_architecture": {"actor_hidden_dims": [32, 32], "activation": "relu"}}
    ) == {"actor_hidden_dims": [32, 32], "activation": "relu"}
    assert _policy_artifact_architecture(smoke, {}) == {
        "actor_hidden_dims": [128, 64],
        "activation": "tanh",
    }

    # Prefers explicit top-level normalization and falls back to observation_contract.normalization.
    explicit = {"mode": "independent", "mean": [0.1], "std": [1.0], "count": 4}
    contract_norm = {"mode": "independent", "mean": [0.5], "std": [2.0], "count": 2}
    assert _policy_artifact_normalization({"normalization": contract_norm}, {"normalization": explicit}) == explicit
    assert _policy_artifact_normalization({"normalization": contract_norm}, {}) == contract_norm
    assert _policy_artifact_normalization({}, {}) == {"mode": "none", "mean": [], "std": [], "count": 0}
