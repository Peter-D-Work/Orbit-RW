"""CPU tests for protocol metric helpers. Must not import torch, mjlab, or warp."""

from __future__ import annotations

import ast
from pathlib import Path

from orbit_engine_mjlab.eval_metrics import (
    aggregate_cells,
    compute_cell_metrics,
    terminated_episode_rate,
)
from orbit_engine_mjlab.evaluate import _eval_obs_groups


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
