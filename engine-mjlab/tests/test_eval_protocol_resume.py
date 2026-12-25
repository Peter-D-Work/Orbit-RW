"""CPU-only tests for per-cell protocol result persistence and resume (ORW-68).

Must never import torch, mjlab, or warp.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orbit_engine_mjlab import evaluate as evaluate_mod
from orbit_engine_mjlab.evaluate import protocol_cell_key, _run_protocol_evaluation
from orbit_engine_mjlab.smoke_spec import SmokeSpec


def _task_revision() -> dict[str, Any]:
    return {"id": "trev_x", "scene": {"ground": {"friction": 1.0}}, "observations": []}


def _smoke(tmp_path: Path) -> SmokeSpec:
    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    return SmokeSpec(
        workspace_root=tmp_path.resolve(),
        compiled_mjcf_path=(tmp_path / "robot.xml").resolve(),
        task_revision=_task_revision(),
        num_envs=1,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=out.resolve(),
        plugin_hashes={},
        raw={},
    )


def _protocol(*, content_sha256: str = "c" * 64) -> dict[str, Any]:
    return {
        "id": "epr_resume",
        "content_sha256": content_sha256,
        "seeds": [1, 2],
        "scenes": [
            {"scene_id": "flat", "scene": {"ground": {"friction": 1.0}}},
            {"scene_id": "slip", "scene": {"ground": {"friction": 0.4}}},
        ],
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
    }


def _install_fake_cell_runner(monkeypatch: pytest.MonkeyPatch, calls: list[tuple[int, str]], *, fail_on: str | None = None) -> None:
    def fake_run_single(*, smoke, raw, output_dir, collect_protocol=False, protocol_metrics=None):  # type: ignore[no-untyped-def]
        seed = int(raw["seed"])
        # Identify the scene by friction in the overlaid scene.
        friction = float(smoke.task_revision["scene"]["ground"]["friction"])
        scene_id = "flat" if friction == 1.0 else "slip"
        if fail_on == f"{seed}_{scene_id}":
            raise RuntimeError("simulated worker crash")
        calls.append((seed, scene_id))
        np.savez_compressed(
            output_dir / "trajectory.npz",
            joint_pos=np.zeros((2, 2), dtype=np.float32),
            dt=np.asarray([0.02], dtype=np.float32),
        )
        summary = {
            "steps": 2,
            "episodes": 1,
            "mean_reward": float(friction),
            "terminated_episodes": 0,
            "cell_metrics": {
                "locomotion_return": float(seed) + friction,
                "recovery_success": friction,
            },
        }
        (output_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        return {"ok": True, **summary}

    monkeypatch.setattr(evaluate_mod, "_run_single_evaluation", fake_run_single)


def test_protocol_cells_persist_and_resume_skips_completed_cells(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smoke = _smoke(tmp_path)
    raw = {"protocol": _protocol(), "target": {"kind": "checkpoint", "id": "ckpt_x"}}
    calls: list[tuple[int, str]] = []
    # Crash on the second cell (seed 1, slip): seed 1 flat must be persisted.
    _install_fake_cell_runner(monkeypatch, calls, fail_on="1_slip")
    with pytest.raises(RuntimeError, match="simulated worker crash"):
        _run_protocol_evaluation(smoke=smoke, raw=raw, output_dir=smoke.output_dir)
    assert calls == [(1, "flat")]
    cells_dir = smoke.output_dir / "cells"
    first_cell = cells_dir / f"{protocol_cell_key(1, 'flat')}.json"
    assert first_cell.is_file()
    assert not (cells_dir / f"{protocol_cell_key(1, 'slip')}.json").exists()
    assert (cells_dir / f"{protocol_cell_key(1, 'flat')}.npz").is_file()

    # Resume: only the three unfinished cells run; the persisted cell is reused.
    calls.clear()
    _install_fake_cell_runner(monkeypatch, calls)
    result = _run_protocol_evaluation(smoke=smoke, raw=raw, output_dir=smoke.output_dir)
    assert calls == [(1, "slip"), (2, "flat"), (2, "slip")]
    assert [(cell["seed"], cell["scene_id"]) for cell in result["cells"]] == [
        (1, "flat"),
        (1, "slip"),
        (2, "flat"),
        (2, "slip"),
    ]
    assert result["cells"][0]["metrics"]["locomotion_return"] == pytest.approx(2.0)
    assert result["resumed"] == {"reused_cells": 1, "computed_cells": 3}
    assert result["protocol_result"]["resumed"] == {"reused_cells": 1, "computed_cells": 3}
    assert (smoke.output_dir / "trajectory.npz").is_file()
    summary = json.loads((smoke.output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["aggregates"]["locomotion_return"] == pytest.approx(
        (2.0 + 1.4 + 3.0 + 2.4) / 4
    )


def test_resume_with_all_cells_done_restores_trajectory_without_recomputing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = _smoke(tmp_path)
    raw = {"protocol": _protocol(), "target": None}
    calls: list[tuple[int, str]] = []
    _install_fake_cell_runner(monkeypatch, calls)
    _run_protocol_evaluation(smoke=smoke, raw=raw, output_dir=smoke.output_dir)
    assert len(calls) == 4
    (smoke.output_dir / "trajectory.npz").unlink()
    calls.clear()
    result = _run_protocol_evaluation(smoke=smoke, raw=raw, output_dir=smoke.output_dir)
    assert calls == []
    assert result["resumed"] == {"reused_cells": 4, "computed_cells": 0}
    assert (smoke.output_dir / "trajectory.npz").is_file()
    summary = json.loads((smoke.output_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["mean_reward"] == pytest.approx(1.0)
    assert summary["steps"] == 2


def test_stale_cell_from_other_protocol_hash_is_recomputed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smoke = _smoke(tmp_path)
    raw = {"protocol": _protocol(content_sha256="a" * 64), "target": None}
    calls: list[tuple[int, str]] = []
    _install_fake_cell_runner(monkeypatch, calls)
    _run_protocol_evaluation(smoke=smoke, raw=raw, output_dir=smoke.output_dir)
    calls.clear()
    changed_raw = {"protocol": _protocol(content_sha256="b" * 64), "target": None}
    _install_fake_cell_runner(monkeypatch, calls)
    result = _run_protocol_evaluation(smoke=smoke, raw=changed_raw, output_dir=smoke.output_dir)
    assert len(calls) == 4
    assert "resumed" not in result


def test_inherit_task_scene_overlays_partial_scene_on_task_scene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = _smoke(tmp_path)
    smoke.task_revision["scene"] = {
        "actuator_models": [{"name": "hip", "target_names_expr": ["hip"], "kind": "ideal_pd"}],
        "ground": {"friction": 1.0, "size_x": 8.0, "size_y": 8.0},
        "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
    }
    captured: list[dict[str, Any]] = []

    def fake_run_single(*, smoke, raw, output_dir, collect_protocol=False, protocol_metrics=None):  # type: ignore[no-untyped-def]
        captured.append(smoke.task_revision)
        np.savez_compressed(output_dir / "trajectory.npz", dt=np.asarray([0.02], dtype=np.float32))
        return {"ok": True, "cell_metrics": {"locomotion_return": 1.0, "recovery_success": 1.0}}

    monkeypatch.setattr(evaluate_mod, "_run_single_evaluation", fake_run_single)
    protocol = {
        "id": "epr_inherit",
        "seeds": [1],
        "scenes": [
            {
                "scene_id": "slip",
                "scene": {"ground": {"friction": 0.4}},
                "inherit_task_scene": True,
            }
        ],
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
    }
    _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    scene = captured[0]["scene"]
    assert scene["actuator_models"][0]["name"] == "hip"
    assert scene["ground"] == {"friction": 0.4, "size_x": 8.0, "size_y": 8.0}
    assert scene["physics"]["gravity"]["z"] == -9.81
