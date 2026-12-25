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
        "amplitude_range": [0.01, 0.05],
        "seed": 3,
    },
}


_ROBOT_INIT_Z = 0.45  # _full_floating_task_revision robot_init.position.z
_SPAWN_MARGIN = 0.4


def _task_with_terrain(
    terrain: dict[str, Any] | None, *, root_reset_event: bool = True, **kwargs: Any
) -> dict[str, Any]:
    task = _full_floating_task_revision(action_type="joint_position", **kwargs)
    assert task["scene"]["robot_init"]["position"]["z"] == _ROBOT_INIT_Z
    if terrain is not None:
        task["scene"]["terrain"] = copy.deepcopy(terrain)
    if not root_reset_event:
        task["events"] = [e for e in task["events"] if e["component_type"] != "reset_root_state"]
        assert task["scene"]["randomization"]["robot_xy_range"] is None
    return task


def _hfield_tops_under(env, xy: torch.Tensor) -> list[float]:
    """Top z of every terrain heightfield whose footprint contains ``xy``."""
    import mujoco

    model = env.sim.mj_model
    tops: list[float] = []
    for gid in range(model.ngeom):
        if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_HFIELD):
            continue
        hid = int(model.geom_dataid[gid])
        body = int(model.geom_bodyid[gid])
        pos = model.geom_pos[gid] + model.body_pos[body]
        half_x, half_y, top, _ = model.hfield_size[hid]
        if abs(float(xy[0]) - pos[0]) <= half_x + 1e-6 and abs(float(xy[1]) - pos[1]) <= half_y + 1e-6:
            tops.append(float(pos[2] + top))
    return tops


def _assert_spawned_on_origins(env, name: str) -> None:
    origins = env.scene.env_origins
    root_pos = env.scene["robot"].data.root_link_pos_w
    assert bool(torch.isfinite(origins).all()) and bool(torch.isfinite(root_pos).all())
    # Right after reset the root must sit at env_origin + robot_init.position, i.e. above the
    # terrain surface the origin was computed from (not at world z=robot_init.z).
    assert bool((root_pos[:, 2] >= origins[:, 2] + _SPAWN_MARGIN).all()), (name, root_pos, origins)
    assert torch.allclose(root_pos[:, :2], origins[:, :2], atol=1e-4), (name, root_pos, origins)
    if name.startswith("hf_"):
        for env_id in range(origins.shape[0]):
            tops = _hfield_tops_under(env, origins[env_id, :2].cpu())
            assert tops, (name, env_id)
            assert float(origins[env_id, 2]) >= max(tops) - 1e-5, (name, env_id, tops)


def _build_env(
    tmp_path: Path,
    terrain: dict[str, Any] | None,
    *,
    num_envs: int = 4,
    root_reset_event: bool = True,
):
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.translate import build_env_cfg

    spec = _smoke_spec(
        tmp_path,
        _task_with_terrain(terrain, root_reset_event=root_reset_event),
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
        assert env.scene.env_origins.shape == (4, 3)
        _assert_spawned_on_origins(env, name)
        for _ in range(8):
            action = torch.randn((4, 2), device=DEVICE) * 0.3
            obs, reward, terminated, truncated, _ = env.step(action)
            assert _all_finite(obs)
            assert bool(torch.isfinite(reward).all())
        assert bool(torch.isfinite(env.scene["robot"].data.root_link_pos_w).all())
    finally:
        env.close()


@pytest.mark.parametrize("name", ["hf_pyramid_sloped", "hf_random_uniform", "box_random_grid"])
def test_terrain_spawn_uses_env_origins_without_reset_root_event(tmp_path: Path, name: str) -> None:
    """Without reset_root_state / robot_xy_range the translator must still place robots on the
    terrain env_origins (steep pyramid: origin z ~1.2 m, far above robot_init.z)."""
    terrain = copy.deepcopy(_TERRAINS[name])
    if name == "hf_pyramid_sloped":
        terrain.update(size_x=8.0, size_y=8.0, slope_range=[0.4, 0.4], border_width=0.0)
    env = _build_env(tmp_path, terrain, root_reset_event=False)
    try:
        assert any(
            "terrain_root_origin_reset" in key for key in env.cfg.events
        ), list(env.cfg.events)
        env.reset()
        if name == "hf_pyramid_sloped":
            assert bool((env.scene.env_origins[:, 2] > 1.0).all())
        _assert_spawned_on_origins(env, name)
    finally:
        env.close()


def test_plane_without_reset_root_event_adds_no_extra_event(tmp_path: Path) -> None:
    env = _build_env(tmp_path, None, num_envs=2, root_reset_event=False)
    try:
        assert not any("terrain_root_origin_reset" in key for key in env.cfg.events)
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
    from orbit_engine_mjlab.evaluate import protocol_cell_key

    for sid in ("rough_fixed", "slope_fixed", "flat"):
        assert (eval_out / f"cell_{protocol_cell_key(1, sid)}" / "trajectory.npz").is_file()


_BOUNDARY_CASES = json.loads(
    (
        Path(__file__).resolve().parents[2] / "backend" / "tests" / "fixtures" / "terrain_boundary_cases.json"
    ).read_text(encoding="utf-8")
)


@pytest.mark.parametrize(
    "case",
    [c for c in _BOUNDARY_CASES if c["valid"] and c["terrain"].get("kind") != "plane"],
    ids=lambda c: c["id"],
)
def test_accepted_boundary_configs_generate_in_mjlab(case: dict[str, Any]) -> None:
    """Every config the validators accept must generate without raising in mjlab 1.3.0,
    for both difficulty extremes and several seeds, with positive geom/hfield sizes."""
    import mujoco
    from mjlab.terrains.terrain_generator import TerrainGenerator
    from orbit_engine_mjlab.translate import _build_terrain_entity_cfg
    from orbit_engine_mjlab.translate_checks import parse_scene_terrain

    for seed in range(5):
        spec = parse_scene_terrain({"terrain": {**case["terrain"], "seed": seed}})
        assert spec is not None
        for difficulty in (0.0, 1.0):
            gen_cfg = _build_terrain_entity_cfg(spec, env_spacing=2.0).terrain_generator
            assert gen_cfg is not None
            gen_cfg.difficulty_range = (difficulty, difficulty)
            mj_spec = mujoco.MjSpec()
            generator = TerrainGenerator(gen_cfg)
            generator.compile(mj_spec)
            model = mj_spec.compile()
            assert np_isfinite(generator.terrain_origins)
            if spec.kind == "box_random_grid":
                assert float(model.geom_size[:, :3].min()) > 0.0
            if spec.kind.startswith("hf_"):
                hf_sizes = model.hfield_size
                assert bool((hf_sizes[:, :3] > 0).all()) and bool((hf_sizes[:, 3] >= 0).all())
                top = max(
                    float(model.geom_pos[g][2] + model.hfield_size[int(model.geom_dataid[g])][2])
                    for g in range(model.ngeom)
                    if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_HFIELD)
                )
                assert float(generator.terrain_origins[..., 2].min()) >= -1e-6
                assert float(generator.terrain_origins[..., 2].max()) <= top + 1e-6


def np_isfinite(arr: Any) -> bool:
    import numpy as np

    return bool(np.isfinite(arr).all())
