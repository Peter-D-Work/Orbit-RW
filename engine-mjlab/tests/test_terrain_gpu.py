"""WSL2 + CUDA tests for procedural heightfield / rough terrain (PET-146).

Generic floating-base multibody MJCF only; no robot-specific parameters.

Run locally with CUDA::

    uv run pytest tests/test_terrain_gpu.py -v -rs
"""

from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

from test_translate_env_cfg_gpu import (  # noqa: E402
    _floating_robot_mjcf,
    _full_floating_task_revision,
    _smoke_spec,
)

DEVICE = "cuda:0"

_TERRAINS: dict[str, dict[str, Any]] = {
    "hf_random_uniform": {
        "kind": "hf_random_uniform",
        "size_x": 4.0,
        "size_y": 4.0,
        "num_rows": 2,
        "num_cols": 2,
        "horizontal_scale": 0.1,
        "amplitude_range": [0.0, 0.04],
        "seed": 3,
    },
    "hf_pyramid_sloped": {
        "kind": "hf_pyramid_sloped",
        "size_x": 4.0,
        "size_y": 4.0,
        "num_rows": 2,
        "num_cols": 2,
        "border_width": 0.2,
        "platform_width": 1.0,
        "slope_range": [0.05, 0.25],
        "seed": 3,
    },
    "hf_perlin_noise": {
        "kind": "hf_perlin_noise",
        "size_x": 4.0,
        "size_y": 4.0,
        "num_rows": 2,
        "num_cols": 2,
        "amplitude_range": [0.02, 0.08],
        "seed": 3,
    },
    "hf_wave": {
        "kind": "hf_wave",
        "size_x": 4.0,
        "size_y": 4.0,
        "num_rows": 2,
        "num_cols": 2,
        "amplitude_range": [0.01, 0.06],
        "num_waves": 2,
        "seed": 3,
    },
    "box_random_grid": {
        "kind": "box_random_grid",
        "size_x": 4.0,
        "size_y": 4.0,
        "num_rows": 2,
        "num_cols": 2,
        "grid_width": 0.5,
        "amplitude_range": [0.0, 0.05],
        "seed": 3,
    },
}


def _task_with_terrain(terrain: dict[str, Any] | None, **kwargs: Any) -> dict[str, Any]:
    task = _full_floating_task_revision(action_type="joint_position", **kwargs)
    if terrain is not None:
        task["scene"]["terrain"] = copy.deepcopy(terrain)
    return task


def _build_env(tmp_path: Path, terrain: dict[str, Any] | None, *, num_envs: int = 4):
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.translate import build_env_cfg

    spec = _smoke_spec(
        tmp_path,
        _task_with_terrain(terrain),
        mjcf_xml=_floating_robot_mjcf(actuator_kind="position"),
        num_envs=num_envs,
    )
    return ManagerBasedRlEnv(build_env_cfg(spec), device=DEVICE)


def _all_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_all_finite(v) for v in value.values())
    return bool(torch.isfinite(value).all())


@pytest.mark.parametrize("name", list(_TERRAINS))
def test_ac2_terrain_kind_builds_resets_and_steps_finite(tmp_path: Path, name: str) -> None:
    env = _build_env(tmp_path, _TERRAINS[name])
    try:
        terrain_cfg = env.cfg.scene.terrain
        assert terrain_cfg.terrain_type == "generator"
        assert terrain_cfg.terrain_generator is not None
        assert terrain_cfg.terrain_generator.seed == 3
        assert set(terrain_cfg.terrain_generator.sub_terrains) == {name}
        obs, _ = env.reset()
        assert _all_finite(obs)
        origins = env.scene.env_origins
        assert origins.shape == (4, 3) and bool(torch.isfinite(origins).all())
        for _ in range(8):
            action = torch.randn((4, 2), device=DEVICE) * 0.3
            obs, reward, terminated, truncated, _ = env.step(action)
            assert _all_finite(obs)
            assert bool(torch.isfinite(reward).all())
        root_pos = env.scene["robot"].data.root_link_pos_w
        assert bool(torch.isfinite(root_pos).all())
        # Robot spawns relative to env_origins (patch center, at the highest terrain point) and
        # must not be buried or thrown below the terrain after a few steps.
        assert bool((root_pos[:, 2] > -0.2).all())
    finally:
        env.close()


@pytest.mark.parametrize("terrain", [None, {"kind": "plane"}], ids=["unset", "plane"])
def test_plane_and_unset_terrain_keep_legacy_plane_path(tmp_path: Path, terrain: dict[str, Any] | None) -> None:
    env = _build_env(tmp_path, terrain, num_envs=2)
    try:
        assert env.cfg.scene.terrain.terrain_type == "plane"
        assert env.cfg.scene.terrain.terrain_generator is None
        obs, _ = env.reset()
        assert _all_finite(obs)
    finally:
        env.close()


def test_terrain_seed_is_deterministic(tmp_path: Path) -> None:
    import numpy as np

    snapshots = []
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        env = _build_env(tmp_path / sub, _TERRAINS["hf_random_uniform"], num_envs=2)
        try:
            snapshots.append(np.array(env.sim.mj_model.hfield_data, copy=True))
        finally:
            env.close()
    assert snapshots[0].size > 0
    assert np.array_equal(snapshots[0], snapshots[1])


def _arm_free_task(terrain: dict[str, Any]) -> dict[str, Any]:
    task = _task_with_terrain(terrain, max_episode_steps=16)
    task["randomization"] = []
    task["curriculum"] = []
    task["id"] = "trev_terrain_gpu"
    task["task_id"] = "tsk_terrain_gpu"
    task["revision_number"] = 1
    task["content_sha256"] = "a" * 64
    return task


def test_ac2_ac3_ppo_smoke_and_protocol_eval_on_heightfield_scenes(tmp_path: Path) -> None:
    os.environ["MUJOCO_GL"] = "egl"

    from orbit_engine_mjlab.evaluate import _load_eval_as_smoke, run_evaluation
    from orbit_engine_mjlab.ppo import run_ppo
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "robot.xml"
    mjcf.write_text(_floating_robot_mjcf(actuator_kind="position"), encoding="utf-8")

    checkpoints: dict[str, Path] = {}
    for name in ("hf_random_uniform", "hf_pyramid_sloped"):
        train_out = artifacts / f"train_{name}"
        train_out.mkdir()
        smoke = SmokeSpec(
            workspace_root=workspace.resolve(),
            compiled_mjcf_path=mjcf.resolve(),
            task_revision=_arm_free_task(_TERRAINS[name]),
            num_envs=8,
            max_iterations=1,
            seed=0,
            resume_checkpoint=None,
            output_dir=train_out.resolve(),
            plugin_hashes={},
            raw={},
        )
        result = run_ppo(
            env_cfg=build_env_cfg(smoke),
            max_iterations=1,
            seed=0,
            output_dir=train_out,
            resume_checkpoint=None,
            device=DEVICE,
        )
        assert result["finite"] is True, name
        assert Path(result["checkpoint_path"]).is_file()
        checkpoints[name] = Path(result["checkpoint_path"])

    # Protocol: base task is trained on random-uniform terrain; the protocol scenes override
    # terrain (fixed seed + deterministic difficulty) without touching the base task revision.
    base_task = _arm_free_task(_TERRAINS["hf_random_uniform"])
    base_scene_before = copy.deepcopy(base_task["scene"])
    scenes = []
    for scene_id, terrain in (
        ("rough_fixed", {**_TERRAINS["hf_random_uniform"], "seed": 11, "difficulty_range": [0.5, 0.5]}),
        ("slope_fixed", {**_TERRAINS["hf_pyramid_sloped"], "seed": 11, "difficulty_range": [0.5, 0.5]}),
        ("flat", None),
    ):
        scene = copy.deepcopy(base_task["scene"])
        scene.pop("terrain", None)
        if terrain is not None:
            scene["terrain"] = terrain
        scenes.append({"scene_id": scene_id, "scene": scene})

    eval_out = artifacts / "protocol-eval"
    eval_out.mkdir()
    ckpt_local = eval_out / "checkpoint.pt"
    shutil.copy2(checkpoints["hf_random_uniform"], ckpt_local)
    eval_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": base_task,
        "policy_id": "student",
        "checkpoint_path": str(ckpt_local.resolve()),
        "output_dir": str(eval_out.resolve()),
        "num_episodes": 1,
        "seed": 1,
        "max_steps": 16,
        "device": DEVICE,
        "mujoco_gl": "egl",
        "record_video": False,
        "num_envs": 1,
        "max_iterations": 1,
        "protocol": {
            "id": "epr_terrain_gpu",
            "seeds": [1, 2],
            "scenes": scenes,
            "metrics": [
                {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
                {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
            ],
            "num_episodes": 1,
            "max_steps": 16,
        },
        "target": {"kind": "checkpoint", "id": "ckpt_terrain_gpu"},
    }
    spec_path = eval_out / "eval_spec.json"
    spec_path.write_text(json.dumps(eval_spec, indent=2) + "\n", encoding="utf-8")
    smoke_eval, raw_eval = _load_eval_as_smoke(spec_path)
    result = run_evaluation(smoke=smoke_eval, raw=raw_eval, output_dir=eval_out)

    assert result["ok"] is True
    assert base_task["scene"] == base_scene_before
    cells = result["cells"]
    assert sorted((c["seed"], c["scene_id"]) for c in cells) == sorted(
        (seed, sid) for seed in (1, 2) for sid in ("rough_fixed", "slope_fixed", "flat")
    )
    for cell in cells:
        assert set(cell["metrics"]) == {"locomotion_return", "recovery_success"}
        for value in cell["metrics"].values():
            assert value == value and abs(float(value)) != float("inf")
    assert result["aggregates"]
    summary = json.loads((eval_out / "summary.json").read_text(encoding="utf-8"))
    assert summary["cells"] == cells and summary["aggregates"] == result["aggregates"]
    for sid in ("rough_fixed", "slope_fixed", "flat"):
        assert (eval_out / f"cell_1_{sid}" / "trajectory.npz").is_file()
