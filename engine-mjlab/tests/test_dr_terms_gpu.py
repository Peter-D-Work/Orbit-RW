"""CUDA smoke for the ORW-83 randomization: per-env values actually change in the simulation."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

from test_scene_foundations_gpu import _FOUNDATIONS, _MJCF, _task  # noqa: E402
from test_translate_env_cfg_gpu import _smoke_spec  # noqa: E402

_NUM_ENVS = 8
# A non-zero model armature, so that scaling it is visible.
_DR_MJCF = _MJCF.replace('type="hinge"', 'type="hinge" armature="0.01"')
_SERVO = {
    "name": "servo",
    "target_names_expr": ["hip", "knee"],
    "kind": "parametric_servo",
    "stiffness": 5.0,
    "damping": 0.1,
    "effort_limit": 1.0,
    "nominal_voltage": 7.7,
    "friction_shape": "bam_m6",
    "friction_coulomb": 0.05,
    "friction_viscous": 0.01,
    "joint_damping": 0.0,
    "joint_frictionloss": 0.0,
    "supply_voltage_range": [7.4, 8.0],
    "voltage_sag_gain_range": [0.0, 0.2],
    "voltage_floor": 7.0,
}


def _events() -> list[dict]:
    def event(name: str, component_type: str, **params) -> dict:
        return {"name": name, "component_type": component_type, "params": params}

    return [
        event("reset_base", "reset_root_state", body_name="base", pose_range={"z": [0.01, 0.05]}),
        event(
            "foot_friction",
            "geom_friction_randomize",
            geom_names=["left_foot_collision", "right_foot_collision"],
        ),
        event("encoder_bias", "encoder_bias_randomize"),
        event("com", "body_com_randomize", body_names=["base"]),
        event("leg_com", "body_com_randomize", body_names=["left_leg", "right_leg"]),
        event("armature", "joint_armature_randomize"),
        event("mass", "body_mass_inertia_randomize", body_names=["base"]),
    ]


def test_randomization_changes_per_env_values(tmp_path: Path) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    from orbit_engine_mjlab.translate import build_env_cfg

    task = _task()
    task["scene"].update(_FOUNDATIONS)
    task["scene"]["actuator_models"] = [_SERVO]
    task["events"] = _events()
    task["randomization"] = [
        {
            "name": "joint_friction",
            "component_type": "actuator_dynamics_randomize",
            "params": {"friction_scale_range": [0.9, 1.1], "friction_shared": True, "scale_viscous": False},
        }
    ]
    joints = {"joint_names": ["hip", "knee"], "relative_to": "default"}
    task["scene"]["robot_init"]["joint_positions"] = {"hip": 0.0, "knee": 0.0}
    task["observations"] = [
        {"name": "biased", "component_type": "joint_pos", "params": {**joints, "biased": True}},
        {"name": "clean", "component_type": "joint_pos", "params": joints},
    ]
    task["curriculum"] = []
    cfg = build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_DR_MJCF, num_envs=_NUM_ENVS))

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        model = env.sim.model

        def ids(kind: str, names: list[str]) -> torch.Tensor:
            found, _ = getattr(robot, f"find_{kind}")(names, preserve_order=True)
            table = {"geoms": robot.indexing.geom_ids, "bodies": robot.indexing.body_ids}[kind]
            return table[found]

        def varies(values: torch.Tensor) -> bool:
            return bool((values.amax(dim=0) - values.amin(dim=0)).max() > 1e-6)

        def default(field: str) -> torch.Tensor:
            return env.sim.get_default_field(field)

        feet = ids("geoms", ["left_foot_collision", "right_foot_collision"])
        friction = model.geom_friction[:, feet, 0]
        assert varies(friction)
        assert torch.equal(friction[:, 0], friction[:, 1])  # one value shared by both feet
        assert ((friction >= 0.7) & (friction <= 1.3)).all()

        bias = robot.data.encoder_bias.clone()
        assert varies(bias) and bias.abs().max() <= 0.015
        joint_order, _ = robot.find_joints(["hip", "knee"], preserve_order=True)
        torch.testing.assert_close(obs["actor"][:, :2] - obs["actor"][:, 2:4], bias[:, joint_order])

        base = ids("bodies", ["base"])
        legs = ids("bodies", ["left_leg", "right_leg"])
        com = model.body_ipos[:, base] - default("body_ipos")[base]
        leg_com = model.body_ipos[:, legs] - default("body_ipos")[legs]
        assert varies(com[:, 0]) and com.abs().max() <= 0.003 + 1e-6
        assert varies(leg_com[:, 0]) and varies(leg_com[:, 1])
        assert not torch.allclose(leg_com[:, 0], leg_com[:, 1])  # independent per body

        dofs = robot.indexing.joint_v_adr
        armature = model.dof_armature[:, dofs]
        assert varies(armature)

        mass_scale = model.body_mass[:, base] / default("body_mass")[base]
        inertia_scale = model.body_inertia[:, base] / default("body_inertia")[base]
        assert varies(mass_scale) and ((mass_scale > 0.949) & (mass_scale < 1.051)).all()
        torch.testing.assert_close(inertia_scale, mass_scale.unsqueeze(-1).expand_as(inertia_scale), rtol=1e-4, atol=1e-4)

        servo = next(iter(robot.actuators)).inner_actuator
        supply, gain = servo.voltage.clone(), servo.sag_gain.clone()
        assert varies(supply) and torch.equal(supply[:, 0], supply[:, 1])
        assert ((supply >= 7.4) & (supply <= 8.0)).all()
        assert varies(gain) and ((gain >= 0.0) & (gain <= 0.2)).all()
        scale = servo.friction_scale.clone()
        assert varies(scale) and torch.equal(scale[:, 0], scale[:, 1])

        z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        assert varies(z.unsqueeze(1))

        action = torch.ones((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        for _ in range(3):
            env.step(action)
        assert servo._bus_prev_torque.abs().sum() > 0  # load that the sag sums over
        torch.testing.assert_close(model.dof_damping[:, dofs], torch.full_like(armature, 0.01))

        env.reset()
        assert torch.equal(servo.voltage, supply) and torch.equal(servo.sag_gain, gain)
        assert torch.equal(model.geom_friction[:, feet, 0], friction)
        assert torch.equal(robot.data.encoder_bias, bias)
        assert not torch.equal(model.dof_armature[:, dofs], armature)
        assert not torch.equal(servo.friction_scale, scale)
        assert not torch.equal(model.body_ipos[:, base] - default("body_ipos")[base], com)
    finally:
        env.close()


def test_ground_state_gaussian_joint_noise(tmp_path: Path) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    from orbit_engine_mjlab.translate import build_env_cfg

    task = _task()
    task["scene"].update(_FOUNDATIONS)
    task["events"] = [
        {
            "name": "ground",
            "component_type": "reset_pose_mixture",
            "params": {
                "body_name": "base",
                "clamp_joint_positions": False,
                "modes": [{"name": "sit", "weight": 1.0, "joint_position_noise_std": 2.0}],
            },
        }
    ]
    task["observations"] = [{"name": "actions", "component_type": "last_action", "params": {}}]
    task["curriculum"] = []
    cfg = build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_MJCF, num_envs=64))

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        env.reset()
        joint_pos = env.scene["robot"].data.joint_pos
        # std 2 rad against a +-1 rad range: unclamped values leave the range.
        assert joint_pos.abs().max() > 1.0
        assert joint_pos.std() > 1.0
    finally:
        env.close()
