"""CUDA smoke for scene foundations (PET-197): the sensors produce values on a small biped."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

from test_translate_env_cfg_gpu import _full_floating_task_revision, _smoke_spec  # noqa: E402

# Feet are declared right-then-left so configured order differs from model order. The unnamed
# geom covers visual geoms without names under ``disable_other_geoms``.
# On the right foot, overlapping the top of the left foot at HOME: one self-collision hit.
_BUMPER = """
          <geom name="bumper_collision" type="sphere" size="0.02" pos="0 0.12 0.025" mass="0.001"/>"""

_LEG = """
      <body name="{s}_leg" pos="0 {y} -0.05">
        <inertial pos="0 0 -0.1" mass="0.3" diaginertia="0.002 0.002 0.002"/>
        <joint name="{j}" type="hinge" axis="0 1 0" range="-1 1" damping="0.5"/>
        <geom name="{s}_shin_collision" type="capsule" fromto="0 0 0 0 0 -0.15" size="0.02"/>
        <geom type="sphere" size="0.01" contype="0" conaffinity="0"/>
        <body name="{s}_foot" pos="0 0 -0.18">
          <geom name="{s}_foot_collision" type="box" size="0.05 0.03 0.01" mass="0.1"/>
          <site name="{s}_sole" pos="0 0 -0.01" size="0.005"/>{extra}
        </body>
      </body>"""

_MJCF = f"""<mujoco model="mini_biped">
  <worldbody>
    <body name="base" pos="0 0 0.4">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <freejoint name="root"/>
      <geom name="torso_collision" type="box" size="0.05 0.08 0.04"/>
      <geom name="torso_visual" type="sphere" size="0.02" contype="0" conaffinity="0"/>
      <site name="imu" pos="0 0 0" size="0.01"/>{_LEG.format(s="right", y=-0.06, j="knee", extra=_BUMPER)}{_LEG.format(s="left", y=0.06, j="hip", extra="")}
    </body>
  </worldbody>
  <actuator>
    <motor name="hip_motor" joint="hip" gear="1" ctrlrange="-1 1"/>
    <motor name="knee_motor" joint="knee" gear="1" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <!-- Same type and name a task might expect to be free. -->
    <subtreeangmom name="angular_momentum" body="base"/>
    <jointpos name="hip_pos_sensor" joint="hip"/>
    <gyro name="imu_gyro" site="imu"/>
  </sensor>
</mujoco>
"""

_FOUNDATIONS = {
    "sensors": {
        "feet_contact": {"geom_names": ["left_foot_collision", "right_foot_collision"]},
        "self_collision": {"body_name": "base"},
        "foot_height": {"site_names": ["left_sole", "right_sole"]},
        "angular_momentum": {"body_name": "base"},
    },
    "collisions": {
        "geom_names": [".*_collision"],
        "condim": 1,
        "overrides": [{"geom_names": [".*_foot_collision"], "condim": 3, "priority": 1, "friction": [1.0]}],
    },
    "solver": {"iterations": 10, "ls_iterations": 20, "nconmax": 35, "njmax": 1500},
    "soft_joint_pos_limit_factor": 0.9,
}


def _task() -> dict:
    task = _full_floating_task_revision()
    task["role_binding"]["contact_bodies"] = ["base"]
    task["events"] = []  # start every env exactly at HOME
    task["scene"]["robot_init"]["position"]["z"] = 0.3
    for section in ("observations", "rewards", "terminations"):
        for item in task[section]:
            if "body_names" in item["params"]:
                item["params"]["body_names"] = ["base"]
    return task


def test_collisions_that_disable_the_feet_are_rejected(tmp_path: Path) -> None:
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _task()
    task["scene"]["sensors"] = _FOUNDATIONS["sensors"]
    # Keeps the other geoms, but the visual-only one selected here has no collision.
    task["scene"]["collisions"] = {"geom_names": ["torso_visual"], "disable_other_geoms": False}
    with pytest.raises(SpecRejected, match="non-collision"):
        build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_MJCF, num_envs=4))


def test_scene_foundations_smoke(tmp_path: Path) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    from orbit_engine_mjlab.translate import (
        ANGULAR_MOMENTUM_SENSOR,
        FEET_CONTACT_SENSOR,
        FOOT_HEIGHT_SENSOR,
        SELF_COLLISION_SENSOR,
        build_env_cfg,
    )

    legacy = build_env_cfg(_smoke_spec(tmp_path, _task(), mjcf_xml=_MJCF, num_envs=4))
    robot = legacy.scene.entities["robot"]
    assert robot.collisions == ()
    assert robot.articulation.soft_joint_pos_limit_factor == 1.0
    assert (legacy.sim.nconmax, legacy.sim.njmax, legacy.sim.mujoco.iterations) == (64, 128, 100)

    task = _task()
    task["scene"].update(_FOUNDATIONS)
    cfg = build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_MJCF, num_envs=4))
    assert (cfg.sim.nconmax, cfg.sim.njmax) == (35, 1500)

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        model = env.sim.mj_model
        assert (model.opt.iterations, model.opt.ls_iterations) == (10, 20)
        foot = model.geom("robot/left_foot_collision")
        assert (foot.condim[0], foot.priority[0], foot.contype[0]) == (3, 1, 1)
        assert model.geom("robot/torso_collision").condim[0] == 1
        assert model.geom("robot/torso_visual").contype[0] == 0

        data = env.scene["robot"].data
        hard, soft = data.default_joint_pos_limits, data.soft_joint_pos_limits
        assert torch.allclose(soft[..., 1] - soft[..., 0], 0.9 * (hard[..., 1] - hard[..., 0]))

        env.reset()
        feet = env.scene[FEET_CONTACT_SENSOR]
        height = env.scene[FOOT_HEIGHT_SENSOR]
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        env.step(action)
        assert env.scene[SELF_COLLISION_SENSOR].data.found.gt(0).any()
        assert height.data.heights.shape == (4, 2)
        start = height.data.heights.max().item()
        assert 0.0 < start < 0.2
        for _ in range(20):
            env.step(action)

        names = [slot.primary_name for slot in feet._slots if slot.field_name == "found"]
        assert names == ["robot/left_foot_collision", "robot/right_foot_collision"]
        assert feet.data.found.shape == (4, 2)
        assert feet.data.force.shape == (4, 2, 3)
        assert (feet.data.found > 0).any()
        assert feet.data.force.abs().sum() > 0
        assert (feet.data.current_contact_time > 0).any()
        assert feet.data.current_air_time.shape == feet.data.last_air_time.shape == (4, 2)
        assert torch.isfinite(height.data.heights).all() and height.data.heights.max() < start
        momentum = env.scene[ANGULAR_MOMENTUM_SENSOR].data
        assert momentum.shape == (4, 3) and torch.isfinite(momentum).all()
        assert momentum.abs().sum() > 0
    finally:
        env.close()
