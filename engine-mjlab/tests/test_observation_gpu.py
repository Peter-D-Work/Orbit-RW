"""CUDA smoke for ORW-80: the teacher observation groups on a 14-joint biped with two feet."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

from test_observation_params import _FIXTURE, _JOINTS, _task  # noqa: E402
from test_translate_env_cfg_gpu import _smoke_spec  # noqa: E402

_NUM_ENVS = 256
_ACTOR_DIMS = [3, 3, 14, 14, 14, 3, 4, 6]
_CRITIC_DIMS = [3, 3, 3, 14, 14, 14, 3, 2, 2, 2, 6, 4, 6]


def _mjcf() -> str:
    def leg(side: str, y: float, joints: list[str]) -> str:
        inner = (
            f'<geom name="{side}_foot_collision" type="box" size="0.04 0.03 0.01" mass="0.05"/>'
            f'<site name="{side}_sole" pos="0 0 -0.01" size="0.005"/>'
        )
        for name in reversed(joints):
            inner = (
                f'<body pos="0 0 -0.03"><inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>'
                f'<joint name="{name}" type="hinge" axis="0 1 0" range="-1 1" damping="0.5"/>{inner}</body>'
            )
        return f'<body name="{side}_leg" pos="0 {y} 0">{inner}</body>'

    motors = "".join(f'<motor name="{j}" joint="{j}" ctrlrange="-1 1"/>' for j in _JOINTS)
    return f"""<mujoco>
  <worldbody>
    <body name="base" pos="0 0 0.3">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <freejoint name="root"/>
      <geom name="torso_collision" type="box" size="0.05 0.08 0.04"/>
      <site name="imu" size="0.01"/>{leg("left", 0.06, _JOINTS[:7])}{leg("right", -0.06, _JOINTS[7:])}
    </body>
  </worldbody>
  <actuator>{motors}</actuator>
  <sensor><gyro name="imu_gyro" site="imu"/></sensor>
</mujoco>
"""


def _env_task(randomization: dict | None = None) -> dict:
    task = _task(randomization)
    task["observation_mappings"] = []
    task["control_dt"], task["decimation"] = 0.02, 4
    task["role_binding"] = {"base_body": "base", "controlled_joints": _JOINTS, "actuators": _JOINTS}
    task["commands"] += [{"name": "velocity", "component_type": "uniform_velocity", "params": {}}]
    for command in task["commands"][:2]:
        size = command["params"]["dimension"]
        command["params"].update(low=[-0.1] * size, high=[0.1] * size)
    task["actions"] = [
        {"name": "joint_pos", "component_type": "joint_position", "params": {"actuator_names": _JOINTS}}
    ]
    task["rewards"] = [{"name": "action_rate", "component_type": "action_rate_l2", "params": {}, "weight": -0.1}]
    task["terminations"] = [
        {"name": "time_out", "component_type": "time_out", "params": {"max_episode_steps": 500}}
    ]
    return task


def _split(group: torch.Tensor, dims: list[int]) -> list[torch.Tensor]:
    return list(torch.split(group, dims, dim=1))


def test_teacher_observation_groups(tmp_path: Path) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    from orbit_engine_mjlab.dr_params import nominal_evaluation_task
    from orbit_engine_mjlab.translate import build_env_cfg

    spec = _smoke_spec(tmp_path, _env_task(), mjcf_xml=_mjcf(), num_envs=_NUM_ENVS)
    cfg = build_env_cfg(spec)
    assert cfg.observations["actor"].enable_corruption is True
    assert cfg.observations["critic"].enable_corruption is False
    assert cfg.observations["teacher_walk"].enable_corruption is False
    terms = cfg.observations["actor"].terms
    assert list(terms) == [f["name"] for f in _FIXTURE["teacher"]["actor"]]
    assert list(cfg.observations["critic"].terms) == [f["name"] for f in _FIXTURE["teacher"]["velocity_critic"]]

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        manager = env.observation_manager
        assert [d[0] for d in manager.group_obs_term_dim["actor"]] == _ACTOR_DIMS
        assert [d[0] for d in manager.group_obs_term_dim["critic"]] == _CRITIC_DIMS
        assert (sum(_ACTOR_DIMS), sum(_CRITIC_DIMS)) == (61, 76)
        env.reset()
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        for _ in range(3):
            obs = env.step(action)[0]
        actor, critic = _split(obs["actor"], _ACTOR_DIMS), _split(obs["critic"], _CRITIC_DIMS)
        teacher = _split(obs["teacher_walk"], _ACTOR_DIMS)
        assert torch.isfinite(obs["actor"]).all() and torch.isfinite(obs["critic"]).all()

        data = env.scene["robot"].data
        assert torch.allclose(critic[2], data.projected_gravity_b, atol=1e-5)
        assert torch.allclose(critic[4], data.joint_vel, atol=1e-5)
        assert torch.allclose(teacher[1], data.projected_gravity_b, atol=1e-5)
        # Noise on joint_pos stays inside its range; the critic has none.
        error = actor[2] - (data.joint_pos - data.default_joint_pos)
        assert 5e-4 < error.abs().max() <= 1e-3 + 1e-6

        # One mounting rotation per env, below 6 degrees, shared by both IMU terms.
        axis, unit = env._orbit_imu_mounting[next(iter(env._orbit_imu_mounting))]
        assert len(env._orbit_imu_mounting) == 1 and axis.shape == (_NUM_ENVS, 3)
        cos = torch.nn.functional.cosine_similarity(actor[1], data.projected_gravity_b, dim=1)
        angle = torch.rad2deg(torch.acos(cos.clamp(-1, 1)))
        assert 1.0 < angle.max() < 8.0

        buffers = manager._group_obs_term_delay_buffer["actor"]
        assert set(buffers) == {"base_ang_vel", "projected_gravity", "joint_vel"}
        assert buffers["joint_vel"].current_lags.eq(1).all()
        assert set(buffers["projected_gravity"].current_lags.tolist()) == {0, 1}
        assert not manager._group_obs_term_delay_buffer["critic"]
    finally:
        env.close()

    clean = build_env_cfg(replace(spec, task_revision=nominal_evaluation_task(spec.task_revision)))
    env = ManagerBasedRlEnv(cfg=clean, device="cuda:0")
    try:
        assert clean.observations["actor"].enable_corruption is False
        env.reset()
        obs = env.step(torch.zeros_like(action))[0]
        actor = _split(obs["actor"], _ACTOR_DIMS)
        data = env.scene["robot"].data
        assert torch.allclose(actor[0], data.root_link_ang_vel_b, atol=1e-5)
        assert torch.allclose(actor[1], data.projected_gravity_b, atol=1e-5)
        assert torch.allclose(actor[2], data.joint_pos - data.default_joint_pos, atol=1e-5)
    finally:
        env.close()


def test_teacher_group_opt_in(tmp_path: Path) -> None:
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _env_task({"teacher_observation_corruption": True})
    cfg = build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_mjcf()))
    assert cfg.observations["teacher_walk"].enable_corruption is True


def test_critic_drops_bias_and_delay(tmp_path: Path) -> None:
    """Implicit critic, and an explicit critic that declares ``biased``."""
    from orbit_engine_mjlab.translate import build_env_cfg

    implicit = _env_task()
    implicit["observation_contracts"] = implicit["observation_contracts"][:1]
    explicit = _env_task()
    for field in explicit["observation_contracts"][1]["fields"]:
        if field["name"] == "joint_pos":
            field["params"]["biased"] = True
    for task in (implicit, explicit):
        cfg = build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_mjcf()))
        critic = cfg.observations["critic"]
        assert critic.enable_corruption is False
        assert "biased" not in critic.terms["joint_pos"].params
        assert critic.terms["joint_vel"].delay_max_lag == 0
        assert cfg.observations["actor"].terms["joint_pos"].params["biased"] is True
        assert cfg.observations["actor"].terms["joint_vel"].delay_max_lag == 1
    implicit_cfg = build_env_cfg(_smoke_spec(tmp_path, implicit, mjcf_xml=_mjcf()))
    term = implicit_cfg.observations["critic"].terms["projected_gravity"]
    assert term.params["max_misalignment_deg"] == 0.0 and term.delay_max_lag == 0
