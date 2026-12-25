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
from orbit_engine_mjlab.smoke_spec import SmokeSpec, SpecRejected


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


def test_engine_rejects_unresolved_inherit_task_scene_eval_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = _smoke(tmp_path)
    calls: list[object] = []

    def fake_run_single(*, smoke, raw, output_dir, collect_protocol=False, protocol_metrics=None):  # type: ignore[no-untyped-def]
        calls.append(smoke)
        return {"ok": True}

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
    with pytest.raises(SpecRejected, match="inherit_task_scene") as info:
        _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    assert info.value.code == "UNSUPPORTED_BY_ENGINE"
    assert calls == []


def test_cell_json_without_trajectory_npz_is_not_completed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smoke = _smoke(tmp_path)
    protocol = {
        "id": "epr_npz",
        "content_sha256": "c" * 64,
        "seeds": [1],
        "scenes": [
            {"scene_id": "flat", "scene": {"ground": {"friction": 1.0}}},
            {"scene_id": "slip", "scene": {"ground": {"friction": 0.4}}},
        ],
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
    }
    calls: list[tuple[int, str]] = []
    _install_fake_cell_runner(monkeypatch, calls)
    _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    cells_dir = smoke.output_dir / "cells"
    flat_json = cells_dir / f"{protocol_cell_key(1, 'flat')}.json"
    flat_npz = cells_dir / f"{protocol_cell_key(1, 'flat')}.npz"
    slip_json = cells_dir / f"{protocol_cell_key(1, 'slip')}.json"
    slip_npz = cells_dir / f"{protocol_cell_key(1, 'slip')}.npz"
    assert flat_json.is_file() and flat_npz.is_file()
    assert slip_json.is_file() and slip_npz.is_file()
    # Simulate a crash state: JSON committed without npz, and npz written without
    # the JSON commit point. Both cells must be recomputed.
    flat_npz.unlink()
    slip_json.unlink()
    calls.clear()
    result = _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    assert calls == [(1, "flat"), (1, "slip")]
    assert "resumed" not in result
    assert flat_npz.is_file() and slip_json.is_file()


def test_cell_json_is_written_after_cell_trajectory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smoke = _smoke(tmp_path)
    protocol = {
        "id": "epr_commit",
        "content_sha256": "c" * 64,
        "seeds": [1],
        "scenes": [{"scene_id": "flat", "scene": {"ground": {"friction": 1.0}}}],
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
    }
    calls: list[tuple[int, str]] = []
    _install_fake_cell_runner(monkeypatch, calls)
    original_write = evaluate_mod._atomic_write_bytes

    def fail_on_cell_npz(path: Path, data: bytes) -> None:
        if path.parent.name == "cells" and path.suffix == ".npz":
            raise OSError("simulated crash before trajectory commit")
        original_write(path, data)

    monkeypatch.setattr(evaluate_mod, "_atomic_write_bytes", fail_on_cell_npz)
    with pytest.raises(OSError, match="simulated crash"):
        _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    cells_dir = smoke.output_dir / "cells"
    assert list(cells_dir.glob("*.json")) == []
    monkeypatch.setattr(evaluate_mod, "_atomic_write_bytes", original_write)
    result = _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    assert len(result["cells"]) == 1
    assert (cells_dir / f"{protocol_cell_key(1, 'flat')}.json").is_file()
    assert (cells_dir / f"{protocol_cell_key(1, 'flat')}.npz").is_file()


def test_cell_result_without_stored_protocol_hash_is_recomputed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = _smoke(tmp_path)
    protocol = {
        "id": "epr_hash",
        "content_sha256": "c" * 64,
        "seeds": [1],
        "scenes": [
            {"scene_id": "flat", "scene": {"ground": {"friction": 1.0}}},
            {"scene_id": "slip", "scene": {"ground": {"friction": 0.4}}},
        ],
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
    }
    calls: list[tuple[int, str]] = []
    _install_fake_cell_runner(monkeypatch, calls)
    _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    cell_file = smoke.output_dir / "cells" / f"{protocol_cell_key(1, 'flat')}.json"
    payload = json.loads(cell_file.read_text(encoding="utf-8"))
    payload.pop("protocol_content_sha256")
    cell_file.write_text(json.dumps(payload), encoding="utf-8")
    calls.clear()
    result = _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    assert calls == [(1, "flat")]
    assert result["resumed"] == {"reused_cells": 1, "computed_cells": 1}


def test_multi_scene_engine_overlay_does_not_leak_sections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = _smoke(tmp_path)
    task_scene = {
        "ground": {"friction": 1.0, "size_x": 10.0, "size_y": 10.0},
        "robot_init": {
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
            "joint_positions": {},
        },
    }
    from dataclasses import replace

    smoke = replace(smoke, task_revision={"id": "trev_x", "scene": task_scene, "observations": []})
    captured: list[tuple[str, dict[str, Any]]] = []
    metrics = [
        {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
        {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
    ]

    # Backend-resolved scenes: each stored protocol scene is complete and applied once.
    stored_scenes = [
        {
            "scene_id": "s0",
            "scene": {
                **task_scene,
                "terrain": {"kind": "plane"},
                "actuator_models": [
                    {"name": "hip_servo", "target_names_expr": ["hip"], "kind": "xml"}
                ],
            },
        },
        {"scene_id": "s1", "scene": {**task_scene, "robot_init": {**task_scene["robot_init"], "position": {"x": 0.1, "y": 0.0, "z": 0.0}}}},
        {"scene_id": "s2", "scene": dict(task_scene)},
    ]
    # Make the fake runner report which scene ran by hashing the scene content.
    def fake_run_with_id(*, smoke, raw, output_dir, collect_protocol=False, protocol_metrics=None):  # type: ignore[no-untyped-def]
        scene = smoke.task_revision["scene"]
        captured.append((json.dumps(scene, sort_keys=True), scene))
        np.savez_compressed(output_dir / "trajectory.npz", dt=np.asarray([0.02], dtype=np.float32))
        return {"ok": True, "cell_metrics": {"locomotion_return": 1.0, "recovery_success": 1.0}}

    monkeypatch.setattr(evaluate_mod, "_run_single_evaluation", fake_run_with_id)
    task_copy = json.loads(json.dumps(task_scene))
    _run_protocol_evaluation(
        smoke=smoke,
        raw={"protocol": {"id": "epr_multi", "seeds": [1], "scenes": stored_scenes, "metrics": metrics}},
        output_dir=smoke.output_dir,
    )
    assert smoke.task_revision["scene"] == task_copy
    for item in stored_scenes:
        expected = json.dumps(item["scene"], sort_keys=True)
        assert any(key == expected and scene == item["scene"] for key, scene in captured), item["scene_id"]
    # No inherited section from s0 leaked into s1 or s2.
    by_scene = {json.dumps(scene, sort_keys=True): scene for _key, scene in captured}
    s1 = next(item["scene"] for item in stored_scenes if item["scene_id"] == "s1")
    assert "terrain" not in by_scene[json.dumps(s1, sort_keys=True)]
    assert "actuator_models" not in by_scene[json.dumps(s1, sort_keys=True)]


def test_scene_id_path_traversal_cannot_escape_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = _smoke(tmp_path)
    seen_dirs: list[Path] = []

    def fake_run(*, smoke, raw, output_dir, collect_protocol=False, protocol_metrics=None):  # type: ignore[no-untyped-def]
        seen_dirs.append(output_dir)
        np.savez_compressed(output_dir / "trajectory.npz", dt=np.asarray([0.02], dtype=np.float32))
        return {"ok": True, "cell_metrics": {"locomotion_return": 1.0, "recovery_success": 1.0}}

    monkeypatch.setattr(evaluate_mod, "_run_single_evaluation", fake_run)
    protocol = {
        "id": "epr_escape",
        "seeds": [1],
        "scenes": [{"scene_id": "../../escape", "scene": {"ground": {"friction": 1.0}}}],
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
    }
    _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    assert len(seen_dirs) == 1
    assert seen_dirs[0].parent == smoke.output_dir
    assert seen_dirs[0].name == f"cell_{protocol_cell_key(1, '../../escape')}"
    assert not (smoke.output_dir.parent / "escape").exists()


def test_cell_without_cell_schema_version_is_recomputed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = _smoke(tmp_path)
    protocol = {
        "id": "epr_schema",
        "content_sha256": "c" * 64,
        "seeds": [1],
        "scenes": [
            {"scene_id": "flat", "scene": {"ground": {"friction": 1.0}}},
            {"scene_id": "slip", "scene": {"ground": {"friction": 0.4}}},
        ],
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
        ],
    }
    calls: list[tuple[int, str]] = []
    _install_fake_cell_runner(monkeypatch, calls)
    _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    cell_file = smoke.output_dir / "cells" / f"{protocol_cell_key(1, 'flat')}.json"
    payload = json.loads(cell_file.read_text(encoding="utf-8"))
    assert payload["cell_schema_version"] == evaluate_mod.CELL_SCHEMA_VERSION
    payload.pop("cell_schema_version")
    cell_file.write_text(json.dumps(payload), encoding="utf-8")
    calls.clear()
    result = _run_protocol_evaluation(smoke=smoke, raw={"protocol": protocol}, output_dir=smoke.output_dir)
    # The legacy-schema cell is recomputed; the other cell stays reused.
    assert calls == [(1, "flat")]
    assert result["resumed"] == {"reused_cells": 1, "computed_cells": 1}
