"""WSL2 + CUDA local only: build_env_cfg for the supported locomotion MDP set.

Not part of required CPU CI (``engine-mjlab`` job uses ``--only-group ci`` without
mjlab/torch). Run locally with CUDA::

    uv run pytest tests/test_translate_env_cfg_gpu.py -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

FIXTURE_ARM = (
    Path(__file__).resolve().parents[2]
    / "backend"
    / "tests"
    / "fixtures"
    / "mjcf"
    / "arm"
    / "robot.xml"
)


def _locomotion_task_revision(**overrides: object) -> dict:
    task = {
        "control_dt": 0.02,
        "decimation": 4,
        "scene": {
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.4},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {},
            },
            "obstacles": [],
            "physics": {
                "gravity": {"x": 0.0, "y": 0.0, "z": -9.81},
                "timestep": 0.005,
            },
            "reset": {"fall_height": -0.5, "max_episode_steps": 200},
            "randomization": {
                "friction_range": None,
                "gravity_z_range": None,
                "robot_xy_range": None,
            },
            "target": None,
        },
        "role_binding": {
            "base_body": "base",
            "controlled_joints": ["shoulder", "elbow"],
            "actuators": ["shoulder_motor", "elbow_motor"],
            "contact_bodies": ["base"],
            "pose_sensors": [],
            "target_sites": [],
        },
        "commands": [
            {
                "name": "velocity",
                "component_type": "uniform_velocity",
                "params": {
                    "lin_vel_x": [-1.0, 1.0],
                    "lin_vel_y": [-0.5, 0.5],
                    "ang_vel_z": [-1.0, 1.0],
                    "heading_command": False,
                },
            }
        ],
        "observations": [
            {"name": "base_lin_vel", "component_type": "base_lin_vel", "params": {"body_name": "base"}},
            {"name": "base_ang_vel", "component_type": "base_ang_vel", "params": {"body_name": "base"}},
            {
                "name": "projected_gravity",
                "component_type": "projected_gravity",
                "params": {"body_name": "base"},
            },
            {
                "name": "joint_pos",
                "component_type": "joint_pos",
                "params": {"joint_names": ["shoulder", "elbow"]},
            },
            {
                "name": "joint_vel",
                "component_type": "joint_vel",
                "params": {"joint_names": ["shoulder", "elbow"]},
            },
            {"name": "last_action", "component_type": "last_action", "params": {}},
            {"name": "velocity_commands", "component_type": "velocity_commands", "params": {}},
        ],
        "actions": [
            {
                "name": "joint_position",
                "component_type": "joint_position",
                "params": {
                    "actuator_names": ["shoulder_motor", "elbow_motor"],
                    "scale": 0.5,
                },
            }
        ],
        "rewards": [
            {
                "name": "track_lin",
                "component_type": "track_lin_vel_xy",
                "params": {"std": 0.5, "body_name": "base"},
                "weight": 1.0,
            },
            {
                "name": "track_ang",
                "component_type": "track_ang_vel_z",
                "params": {"std": 0.5, "body_name": "base"},
                "weight": 0.5,
            },
            {
                "name": "upright",
                "component_type": "flat_orientation_l2",
                "params": {"body_name": "base"},
                "weight": -1.0,
            },
            {"name": "action_rate", "component_type": "action_rate_l2", "params": {}, "weight": -0.01},
            {
                "name": "term_pen",
                "component_type": "termination_penalty",
                "params": {},
                "weight": -1.0,
            },
        ],
        "terminations": [
            {
                "name": "timeout",
                "component_type": "time_out",
                "params": {"max_episode_steps": 100},
            },
            {
                "name": "tilt",
                "component_type": "bad_orientation",
                "params": {"body_name": "base", "limit_angle": 1.0},
            },
            {
                "name": "illegal",
                "component_type": "illegal_contact",
                "params": {"body_names": ["base"]},
            },
        ],
        "events": [
            {
                "name": "reset_root",
                "component_type": "reset_root_state",
                "params": {"body_name": "base"},
            },
            {
                "name": "reset_joints",
                "component_type": "reset_joints",
                "params": {
                    "joint_names": ["shoulder", "elbow"],
                    "position_range": [-0.1, 0.1],
                },
            },
        ],
        "randomization": [],
        "curriculum": [],
    }
    task.update(overrides)  # type: ignore[arg-type]
    return task


def _smoke_spec(
    tmp_path: Path,
    task_revision: dict,
    *,
    mjcf_xml: str | None = None,
    num_envs: int = 2,
    algorithm: dict | None = None,
):
    from orbit_engine_mjlab.smoke_spec import SmokeSpec

    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    compiled = workspace / "compiled.xml"
    if mjcf_xml is None:
        compiled.write_bytes(FIXTURE_ARM.read_bytes())
    else:
        compiled.write_text(mjcf_xml, encoding="utf-8")
    out = workspace / "out"
    out.mkdir(exist_ok=True)
    return SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task_revision,
        num_envs=num_envs,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=out.resolve(),
        plugin_hashes={},
        raw={},
        algorithm=algorithm,
    )


def _floating_robot_mjcf(*, actuator_kind: str = "motor") -> str:
    if actuator_kind == "motor":
        actuators = """
    <motor name="hip_motor" joint="hip" gear="10" ctrlrange="-1 1"/>
    <motor name="knee_motor" joint="knee" gear="10" ctrlrange="-1 1"/>
"""
    elif actuator_kind == "position":
        actuators = """
    <position name="hip_motor" joint="hip" kp="40" kv="2" ctrlrange="-1.5 1.5"/>
    <position name="knee_motor" joint="knee" kp="30" kv="1.5" ctrlrange="-1.5 1.5"/>
"""
    else:
        raise ValueError(actuator_kind)
    return f"""<mujoco model="floating_test_bot">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <freejoint name="root"/>
      <geom name="torso_geom" type="box" size="0.1 0.1 0.05"/>
      <site name="imu" pos="0 0 0" size="0.01"/>
      <body name="thigh" pos="0 0 -0.15">
        <inertial pos="0 0 -0.05" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip" type="hinge" axis="0 1 0" damping="0.5" frictionloss="0.4"/>
        <geom name="thigh_geom" type="capsule" fromto="0 0 0 0 0 -0.15" size="0.03"/>
        <body name="foot" pos="0 0 -0.15">
          <inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>
          <joint name="knee" type="hinge" axis="0 1 0" damping="0.3" frictionloss="0.2"/>
          <geom name="foot_geom" type="sphere" size="0.04"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>{actuators}  </actuator>
  <sensor>
    <jointpos name="hip_pos_sensor" joint="hip"/>
    <gyro name="imu_gyro" site="imu"/>
  </sensor>
</mujoco>
"""


def _full_floating_task_revision(
    *,
    action_type: str = "joint_effort",
    scene_randomization: dict | None = None,
    max_episode_steps: int = 100,
) -> dict:
    action_params: dict = {"actuator_names": ["hip_motor", "knee_motor"], "scale": 1.0}
    if action_type == "joint_position":
        action_params["scale"] = 0.5
        action_params["use_default_offset"] = True
    return {
        "control_dt": 0.02,
        "decimation": 4,
        "scene": {
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.45},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {"hip": 0.0, "knee": 0.0},
            },
            "obstacles": [],
            "physics": {
                "gravity": {"x": 0.0, "y": 0.0, "z": -9.81},
                "timestep": 0.005,
            },
            "reset": {"fall_height": -0.5, "max_episode_steps": max_episode_steps},
            "randomization": scene_randomization
            if scene_randomization is not None
            else {
                "friction_range": None,
                "gravity_z_range": None,
                "robot_xy_range": None,
            },
            "target": None,
        },
        "role_binding": {
            "base_body": "base",
            "controlled_joints": ["hip", "knee"],
            "actuators": ["hip_motor", "knee_motor"],
            "contact_bodies": ["base", "foot"],
            "pose_sensors": ["hip_pos_sensor", "imu_gyro"],
            "target_sites": [],
        },
        "commands": [
            {
                "name": "velocity",
                "component_type": "uniform_velocity",
                "params": {
                    "lin_vel_x": [-1.0, 1.0],
                    "lin_vel_y": [-0.5, 0.5],
                    "ang_vel_z": [-1.0, 1.0],
                    "heading_command": False,
                },
            }
        ],
        "observations": [
            {"name": "base_lin_vel", "component_type": "base_lin_vel", "params": {"body_name": "base"}},
            {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["hip", "knee"]}},
            {"name": "foot_contact", "component_type": "contact", "params": {"body_names": ["foot", "base"]}},
            {
                "name": "imu_and_joint",
                "component_type": "sensor_reading",
                "params": {"sensor_names": ["hip_pos_sensor", "imu_gyro"]},
            },
        ],
        "actions": [
            {
                "name": "act",
                "component_type": action_type,
                "params": action_params,
            }
        ],
        "rewards": [
            {
                "name": "torque_pen",
                "component_type": "joint_torques_l2",
                "params": {"actuator_names": ["hip_motor", "knee_motor"]},
                "weight": -0.01,
            },
            {
                "name": "bad_contact_pen",
                "component_type": "undesired_contacts",
                "params": {"body_names": ["base", "thigh"]},
                "weight": -1.0,
            },
            {
                "name": "alive",
                "component_type": "constant_reward",
                "params": {"value": 1.0},
                "weight": 1.0,
            },
        ],
        "terminations": [
            {
                "name": "timeout",
                "component_type": "time_out",
                "params": {"max_episode_steps": max_episode_steps},
            },
            {
                "name": "illegal",
                "component_type": "illegal_contact",
                "params": {"body_names": ["base"]},
            },
        ],
        "events": [
            {"name": "reset_root", "component_type": "reset_root_state", "params": {"body_name": "base"}},
            {
                "name": "reset_joints",
                "component_type": "reset_joints",
                "params": {"joint_names": ["hip", "knee"], "position_range": [-0.05, 0.05]},
            },
        ],
        "randomization": [
            {
                "name": "joint_fric",
                "component_type": "joint_friction_randomize",
                "params": {"joint_names": ["hip", "knee"], "friction_scale": [0.5, 1.5]},
            },
            {
                "name": "act_gain",
                "component_type": "actuator_gain_randomize",
                "params": {"actuator_names": ["hip_motor", "knee_motor"], "gain_scale": [0.8, 1.2]},
            },
        ],
        "curriculum": [
            {
                "name": "torque_sched",
                "component_type": "reward_weight_curriculum",
                "params": {
                    "target_name": "torque_pen",
                    "start_weight": -0.01,
                    "end_weight": -0.11,
                    "start_iteration": 0,
                    "end_iteration": 2,
                },
            }
        ],
    }


def test_build_env_cfg_locomotion_support_set(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.translate import build_env_cfg

    cfg = build_env_cfg(_smoke_spec(tmp_path, _locomotion_task_revision()))
    assert cfg.decimation == 4
    assert abs(cfg.episode_length_s - (100 * 0.005 * 4)) < 1e-9
    assert "velocity" in cfg.commands
    assert set(cfg.observations["actor"].terms) >= {
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "last_action",
        "velocity_commands",
    }
    assert "track_lin" in cfg.rewards
    assert "track_ang" in cfg.rewards
    assert "upright" in cfg.rewards
    assert "action_rate" in cfg.rewards
    assert "term_pen" in cfg.rewards
    assert "tilt" in cfg.terminations
    assert "illegal" in cfg.terminations
    assert "fall_height" in cfg.terminations
    assert "reset_root" in cfg.events
    assert "reset_joints" in cfg.events
    assert cfg.observations["actor"].terms.keys() == cfg.observations["critic"].terms.keys()


def test_build_env_cfg_and_step_all_remaining_components_motor_and_scene_rand(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.envs.mdp.actions import JointEffortActionCfg
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _full_floating_task_revision(
        action_type="joint_effort",
        scene_randomization={
            "friction_range": [0.4, 0.8],
            "robot_xy_range": [-0.3, 0.3],
            "gravity_z_range": [-11.5, -8.0],
        },
        max_episode_steps=4,
    )
    spec = _smoke_spec(
        tmp_path,
        task,
        mjcf_xml=_floating_robot_mjcf(actuator_kind="motor"),
        num_envs=8,
        algorithm={"hyperparameters": {"num_steps_per_env": 4}},
    )
    cfg = build_env_cfg(spec)

    # Verify each newly supported component appears in its corresponding manager.
    assert "foot_contact" in cfg.observations["actor"].terms
    assert "imu_and_joint" in cfg.observations["actor"].terms
    assert isinstance(cfg.actions["act"], JointEffortActionCfg)
    assert "torque_pen" in cfg.rewards
    assert "bad_contact_pen" in cfg.rewards
    assert "joint_fric" in cfg.events
    assert "act_gain" in cfg.events
    assert "scene_friction_randomize" in cfg.events
    assert "scene_gravity_z_randomize" in cfg.events
    assert cfg.events["reset_root"].params["pose_range"] == {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}
    assert "torque_sched" in cfg.curriculum
    # 3 distinct contact sensors (obs contact, undesired_contacts reward, illegal_contact termination)
    sensor_names = [s.name for s in cfg.scene.sensors]
    assert len(sensor_names) == 3
    assert len(set(sensor_names)) == 3

    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        obs, _ = env.reset()
        actor_obs = obs["actor"]
        # 3 (base_lin_vel) + 2 (joint_pos) + 2 (contact: foot, base) + 4 (hip_pos 1 + imu_gyro 3) = 11
        assert actor_obs.shape == (8, 11)
        assert torch.isfinite(actor_obs).all()

        # Check contact observation values are binary floats in {0.0, 1.0}.
        contact_slice = actor_obs[:, 5:7]
        assert ((contact_slice == 0.0) | (contact_slice == 1.0)).all()

        # Check joint_friction_randomize scaled dof_frictionloss within [0.5, 1.5] of defaults (0.4, 0.2).
        robot = env.scene["robot"]
        dof_ids = robot.indexing.joint_v_adr
        fric = env.sim.model.dof_frictionloss[:, dof_ids]
        assert (fric[:, 0] >= 0.4 * 0.5 - 1e-5).all() and (fric[:, 0] <= 0.4 * 1.5 + 1e-5).all()
        assert (fric[:, 1] >= 0.2 * 0.5 - 1e-5).all() and (fric[:, 1] <= 0.2 * 1.5 + 1e-5).all()

        # Check actuator_gain_randomize scaled actuator_gainprm[..., 0] within [0.8, 1.2] of default 1.0.
        ctrl_ids = robot.indexing.ctrl_ids
        assert ctrl_ids is not None
        gains = env.sim.model.actuator_gainprm[:, ctrl_ids, 0]
        assert (gains >= 0.8 - 1e-5).all() and (gains <= 1.2 + 1e-5).all()

        # Check scene.randomization.friction_range applied in [0.4, 0.8].
        geom_fric = env.sim.model.geom_friction[:, :, 0]
        assert (geom_fric >= 0.4 - 1e-5).all() and (geom_fric <= 0.8 + 1e-5).all()

        # Check scene.randomization.gravity_z_range applied per-env in [-11.5, -8.0].
        grav_z = env.sim.model.opt.gravity[:, 2]
        assert grav_z.shape == (8,)
        assert (grav_z >= -11.5 - 1e-5).all() and (grav_z <= -8.0 + 1e-5).all()
        assert float(grav_z.max() - grav_z.min()) > 1e-3

        # Check scene.randomization.robot_xy_range perturbed root XY relative to env_origins.
        rel_xy = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        assert (rel_xy >= -0.3 - 1e-4).all() and (rel_xy <= 0.3 + 1e-4).all()
        assert float(rel_xy.abs().max()) > 1e-3

        # Check reward_weight_curriculum starts at -0.01 and reaches -0.11 by step 8 (end_iteration=2 * 4).
        term_cfg = env.reward_manager.get_term_cfg("torque_pen")
        assert term_cfg.weight == pytest.approx(-0.01)

        action = torch.full((8, 2), 0.25, device="cuda:0")
        for _ in range(4):
            obs, rew, term, trunc, _ = env.step(action)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(rew).all()

        # After 4 steps (timeout reset at step 4 -> iteration 1 of 2), weight should be halfway (-0.06).
        assert env.common_step_counter == 4
        assert term_cfg.weight == pytest.approx(-0.06, abs=1e-5)

        for _ in range(4):
            obs, rew, term, trunc, _ = env.step(action)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(rew).all()

        # After 8 steps (timeout reset at step 8 -> iteration 2 of 2), weight should reach -0.11.
        assert env.common_step_counter == 8
        assert term_cfg.weight == pytest.approx(-0.11, abs=1e-5)
    finally:
        env.close()


def test_actuator_gain_randomize_position_xml_actuator_and_null_scene_rand(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.translate import build_env_cfg

    # Null scene.randomization fields must leave friction, gravity, and root XY unrandomized.
    task = _full_floating_task_revision(
        action_type="joint_position",
        scene_randomization={
            "friction_range": None,
            "robot_xy_range": None,
            "gravity_z_range": None,
        },
        max_episode_steps=20,
    )
    spec = _smoke_spec(
        tmp_path,
        task,
        mjcf_xml=_floating_robot_mjcf(actuator_kind="position"),
        num_envs=4,
    )
    cfg = build_env_cfg(spec)
    assert "scene_friction_randomize" not in cfg.events
    assert "scene_gravity_z_randomize" not in cfg.events
    assert cfg.events["reset_root"].params["pose_range"] == {}

    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        obs, _ = env.reset()
        assert torch.isfinite(obs["actor"]).all()

        # Position actuator defaults: kp=(40, 30), kv=(2, 1.5), gain_scale=[0.8, 1.2].
        robot = env.scene["robot"]
        ctrl_ids = robot.indexing.ctrl_ids
        assert ctrl_ids is not None
        kp_gain = env.sim.model.actuator_gainprm[:, ctrl_ids, 0]
        kp_bias = env.sim.model.actuator_biasprm[:, ctrl_ids, 1]
        kv_bias = env.sim.model.actuator_biasprm[:, ctrl_ids, 2]
        assert torch.allclose(kp_gain, -kp_bias, atol=1e-4)
        assert (kp_gain[:, 0] >= 40.0 * 0.8 - 1e-4).all() and (kp_gain[:, 0] <= 40.0 * 1.2 + 1e-4).all()
        assert (kv_bias[:, 0] <= -2.0 * 0.8 + 1e-4).all() and (kv_bias[:, 0] >= -2.0 * 1.2 - 1e-4).all()

        # Unrandomized gravity and root XY remain at exact scene defaults.
        assert torch.allclose(
            env.sim.model.opt.gravity[:, 2],
            torch.full((4,), -9.81, device="cuda:0"),
            atol=1e-5,
        )
        rel_xy = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        assert torch.allclose(rel_xy, torch.zeros_like(rel_xy), atol=1e-5)

        action = torch.zeros((4, 2), device="cuda:0")
        obs, rew, _, _, _ = env.step(action)
        assert torch.isfinite(obs["actor"]).all()
        assert torch.isfinite(rew).all()
    finally:
        env.close()


def test_build_env_cfg_rejects_decimation_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _locomotion_task_revision(control_dt=0.01, decimation=4)
    with pytest.raises(SpecRejected) as excinfo:
        build_env_cfg(_smoke_spec(tmp_path, task))
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"


def test_build_env_cfg_rejects_plugin_and_scene_target(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    task_plugin = _locomotion_task_revision()
    task_plugin["rewards"] = [
        {"name": "custom", "component_type": "plugin://custom.py", "params": {}, "weight": 1.0}
    ]
    with pytest.raises(SpecRejected) as excinfo:
        build_env_cfg(_smoke_spec(tmp_path, task_plugin))
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "plugin://custom.py"

    task_target = _locomotion_task_revision()
    task_target["scene"]["target"] = {
        "mode": "position",
        "position": {"x": 1.0, "y": 0.0, "z": 0.0},
    }
    with pytest.raises(SpecRejected) as excinfo2:
        build_env_cfg(_smoke_spec(tmp_path, task_target))
    assert excinfo2.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo2.value.target == "scene.target"
