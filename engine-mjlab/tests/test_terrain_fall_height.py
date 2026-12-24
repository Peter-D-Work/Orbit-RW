"""Terrain-relative ``scene.reset.fall_height`` (follow-up to PET-146).

CPU tests check the ground height raster against MuJoCo ray casts.  GPU tests
check the translated termination on a raised pyramid (absolute Z would never
fire) and in a wave trough below Z=0 (absolute Z would fire falsely).

Run the GPU part locally with CUDA::

    uv run pytest tests/test_terrain_fall_height.py -v -rs
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

from orbit_engine_mjlab.terrain_height import build_ground_height_map  # noqa: E402

_PYRAMID: dict[str, Any] = {
    "kind": "hf_pyramid_sloped",
    "size_x": 8.0,
    "size_y": 8.0,
    "num_rows": 1,
    "num_cols": 1,
    "slope_range": [0.4, 0.4],
    "platform_width": 1.0,
    "seed": 1,
}
_WAVE: dict[str, Any] = {
    "kind": "hf_wave",
    "size_x": 4.0,
    "size_y": 4.0,
    "num_rows": 2,
    "num_cols": 2,
    "amplitude_range": [0.1, 0.2],
    "num_waves": 2,
    "seed": 1,
}


def _terrain_model(terrain: dict[str, Any]) -> tuple[mujoco.MjModel, mujoco.MjData]:
    from mjlab.terrains.terrain_entity import TerrainEntity

    from orbit_engine_mjlab.translate import _build_terrain_entity_cfg
    from orbit_engine_mjlab.translate_checks import parse_scene_terrain

    cfg = _build_terrain_entity_cfg(parse_scene_terrain({"terrain": terrain}), env_spacing=2.0)
    cfg.num_envs = 4
    model = TerrainEntity(cfg, device="cpu").spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _ray_ground_z(model: mujoco.MjModel, data: mujoco.MjData, xy: np.ndarray) -> float | None:
    geom_id = np.array([-1], dtype=np.int32)
    dist = mujoco.mj_ray(model, data, np.array([xy[0], xy[1], 50.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, geom_id)
    return None if dist < 0 else 50.0 - float(dist)


@pytest.mark.parametrize(
    "terrain,tolerance",
    [
        (_PYRAMID, 0.03),
        (_WAVE, 0.03),
        (
            {
                "kind": "box_random_grid",
                "size_x": 4.0,
                "size_y": 4.0,
                "num_rows": 2,
                "num_cols": 2,
                "grid_width": 0.5,
                "amplitude_range": [0.02, 0.05],
                "seed": 1,
            },
            0.05,
        ),
    ],
    ids=["hf_pyramid_sloped", "hf_wave", "box_random_grid"],
)
def test_ground_height_map_matches_ray_cast(terrain: dict[str, Any], tolerance: float) -> None:
    model, data = _terrain_model(terrain)
    ground = build_ground_height_map(model, data)
    rng = np.random.default_rng(0)
    half = (terrain["num_rows"] * terrain["size_x"] / 2, terrain["num_cols"] * terrain["size_y"] / 2)
    errors: list[float] = []
    for _ in range(300):
        xy = rng.uniform((-half[0], -half[1]), half)
        expected = _ray_ground_z(model, data, xy)
        if expected is None:
            continue
        actual = float(ground.height_at(xy[None, :])[0])
        errors.append(abs(actual - expected))
    errors = np.asarray(errors)
    assert len(errors) > 200
    assert float(errors.max()) <= tolerance, float(errors.max())
    if terrain["kind"] == "box_random_grid":
        # Boxes aligned with the raster are exact away from the (differently sized) border.
        assert float(np.mean(errors <= 1e-6)) >= 0.8


def test_ground_height_map_outside_terrain_falls_back_to_zero() -> None:
    model, data = _terrain_model(_PYRAMID)
    ground = build_ground_height_map(model, data)
    far = np.array([[100.0, 100.0], [-100.0, 3.0]])
    assert np.allclose(ground.height_at(far), 0.0)


def test_ground_height_map_ignores_dynamic_bodies_and_uses_world_plane() -> None:
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], pos=[0, 0, 0.25])
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[1, 1, 0.3], pos=[0, 0, 0.3])
    body = spec.worldbody.add_body(name="robot", pos=[0, 0, 5])
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.5, 0.5, 0.5], mass=1.0)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ground = build_ground_height_map(model, data)
    heights = ground.height_at(np.array([[0.0, 0.0], [3.0, 3.0], [900.0, 900.0]]))
    assert heights[0] == pytest.approx(0.6)  # box top beats the plane
    assert heights[1] == pytest.approx(0.25)  # plane only
    assert heights[2] == pytest.approx(0.25)  # outside the raster -> plane fallback


def _box_scene(box_euler_deg: tuple[float, float, float], pos, size) -> tuple[mujoco.MjModel, mujoco.MjData]:
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[4.0, 4.0, 0.1], pos=[0, 0, -0.1])
    box = spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(size), pos=list(pos))
    box.quat = _euler_to_quat(box_euler_deg)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def _euler_to_quat(deg: tuple[float, float, float]) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.radians(np.asarray(deg, dtype=np.float64)), "xyz")
    return quat


@pytest.mark.parametrize(
    "euler,pos,size",
    [
        ((0.0, 0.0, 0.0), (0.5, 0.0, 0.4), (0.3, 0.6, 0.4)),  # edges not on the raster grid
        ((0.0, 0.0, 33.0), (0.5, -0.2, 0.4), (0.7, 0.4, 0.4)),  # rotated about Z
        ((30.0, 0.0, 0.0), (0.0, 0.0, 0.6), (1.0, 0.4, 0.05)),  # tilted slab
        ((20.0, -15.0, 40.0), (-0.3, 0.4, 0.5), (0.6, 0.5, 0.3)),  # fully tilted
    ],
    ids=["offgrid", "z-rotated", "tilted-slab", "fully-tilted"],
)
def test_box_ground_is_a_tight_lower_bound(euler, pos, size) -> None:
    model, data = _box_scene(euler, pos, size)
    ground = build_ground_height_map(model, data)
    rng = np.random.default_rng(1)
    exact = 0
    total = 0
    for _ in range(600):
        xy = rng.uniform(-3.0, 3.0, size=2)
        expected = _ray_ground_z(model, data, xy)
        assert expected is not None
        actual = float(ground.height_at(xy[None, :])[0])
        # Never invents ground (no phantom height, no false "fallen"); may miss it within a cell.
        assert actual <= expected + 1e-6, (xy, actual, expected)
        total += 1
        exact += abs(actual - expected) <= 1e-6
    # Away from box edges the map is exact: edge cells are a small fraction of the area.
    assert exact / total > 0.85
    assert ground.resolution <= 0.5 * float(min(size[:2]))
    # A point well inside the box reads the box top (the review's misaligned-edge repro).
    inside = np.array([[pos[0], pos[1]]])
    # On a tilted top the corner minimum sits below the center by at most slope * cell size.
    up = np.array(data.geom_xmat[model.ngeom - 1]).reshape(3, 3)[2, 2]
    slope = float(np.sqrt(max(1.0 - up * up, 0.0)) / max(abs(up), 1e-6))
    tolerance = 1e-6 + slope * ground.resolution * 1.5
    assert float(ground.height_at(inside)[0]) == pytest.approx(_ray_ground_z(model, data, inside[0]), abs=tolerance)


def test_box_edge_query_inside_box_does_not_read_floor_by_a_full_box_height() -> None:
    # One box at x in [0.2, 0.8]; the old nearest-center raster read the floor at x=0.7.
    model, data = _box_scene((0.0, 0.0, 0.0), (0.5, 0.0, 0.4), (0.3, 0.6, 0.4))
    ground = build_ground_height_map(model, data)
    assert float(ground.height_at(np.array([[0.7, 0.0]]))[0]) == pytest.approx(0.8, abs=1e-6)


# ---------------------------------------------------------------- GPU (translated env)

DEVICE = "cuda:0"
_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required")


def _build_env(tmp_path: Path, terrain: dict[str, Any] | None, fall_height: float):
    from test_terrain_gpu import _task_with_terrain
    from test_translate_env_cfg_gpu import _floating_robot_mjcf, _smoke_spec

    from mjlab.envs import ManagerBasedRlEnv

    from orbit_engine_mjlab.translate import build_env_cfg

    task = _task_with_terrain(terrain)
    task["scene"]["reset"]["fall_height"] = fall_height
    spec = _smoke_spec(
        tmp_path,
        task,
        mjcf_xml=_floating_robot_mjcf(actuator_kind="position"),
        num_envs=4,
    )
    return ManagerBasedRlEnv(build_env_cfg(spec), device=DEVICE)


def _fall_flags(env, positions: torch.Tensor) -> torch.Tensor:
    robot = env.scene["robot"]
    pose = torch.zeros((positions.shape[0], 7), device=positions.device)
    pose[:, :3] = positions
    pose[:, 3] = 1.0
    robot.write_root_link_pose_to_sim(pose)
    env.sim.forward()  # root_link_pos_w reads xpos, which only follows qpos after forward
    env.termination_manager.compute()
    return env.termination_manager.get_term("fall_height").clone()


@_gpu
def test_fall_height_is_relative_to_raised_pyramid(tmp_path: Path) -> None:
    from orbit_engine_mjlab.terrain_height import TerrainGroundHeight

    env = _build_env(tmp_path, _PYRAMID, fall_height=-0.5)
    try:
        env.reset()
        ground = TerrainGroundHeight.from_env(env)
        xy = env.scene.env_origins[:, :2].clone()
        floor = ground.height_at(xy)
        assert float(floor.min()) > 1.0  # platform of a slope-0.4 pyramid is well above z=0
        standing = torch.cat([xy, (floor + 0.1)[:, None]], dim=1)
        buried = torch.cat([xy, (floor - 0.6)[:, None]], dim=1)
        assert not bool(_fall_flags(env, standing).any())
        # Absolute Z would read ~0.6 here and never terminate; relative to ground it must.
        assert bool((buried[:, 2] > -0.5).all())
        assert bool(_fall_flags(env, buried).all())
    finally:
        env.close()


@_gpu
def test_fall_height_does_not_fire_falsely_in_wave_trough(tmp_path: Path) -> None:
    from orbit_engine_mjlab.terrain_height import TerrainGroundHeight

    env = _build_env(tmp_path, _WAVE, fall_height=0.0)
    try:
        env.reset()
        ground = TerrainGroundHeight.from_env(env)
        heights = torch.as_tensor(ground.map.heights, device=DEVICE)
        assert float(heights.min()) < -0.02  # trough below world z=0
        iy, ix = divmod(int(torch.argmin(heights)), heights.shape[1])
        xy = torch.tensor(
            [[ground.map.origin_xy[0] + ix * ground.map.resolution, ground.map.origin_xy[1] + iy * ground.map.resolution]],
            device=DEVICE,
        ).repeat(env.num_envs, 1)
        floor = ground.height_at(xy)
        standing = torch.cat([xy, (floor + 0.05)[:, None]], dim=1)
        assert bool((standing[:, 2] < 0.0).all())  # absolute Z < fall_height would fire
        assert not bool(_fall_flags(env, standing).any())
        below = torch.cat([xy, (floor - 0.05)[:, None]], dim=1)
        assert bool(_fall_flags(env, below).all())
    finally:
        env.close()


@_gpu
@pytest.mark.parametrize("terrain", [None, {"kind": "plane"}], ids=["unset", "plane"])
def test_fall_height_keeps_absolute_term_without_terrain(tmp_path: Path, terrain: dict[str, Any] | None) -> None:
    from mjlab.envs.mdp.terminations import root_height_below_minimum

    env = _build_env(tmp_path, terrain, fall_height=-0.5)
    try:
        assert env.termination_manager.get_term_cfg("fall_height").func is root_height_below_minimum
    finally:
        env.close()
