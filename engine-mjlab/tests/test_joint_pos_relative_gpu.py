"""WSL2 + CUDA smoke: relative joint_pos observation uses the HOME pose (ORW-71).

Not part of required CPU CI.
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


def _task() -> dict:
    return {
        "id": "trev_rel",
        "task_id": "tsk_rel",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "a" * 64,
        "scene": {
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.4},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {"shoulder": 0.2, "elbow": -0.3},
            },
            "obstacles": [],
            "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
            "reset": {"fall_height": -0.5, "max_episode_steps": 100},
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
        "commands": [],
        "observations": [
            {
                "name": "q_abs",
                "component_type": "joint_pos",
                "params": {"joint_names": ["shoulder", "elbow"]},
            },
            {
                "name": "q_rel",
                "component_type": "joint_pos",
                "params": {"joint_names": ["shoulder", "elbow"], "relative_to": "default"},
            },
            {
                "name": "q_rev",
                "component_type": "joint_pos",
                "params": {"joint_names": ["elbow", "shoulder"], "relative_to": "default"},
            },
            {
                "name": "q_abs_rev",
                "component_type": "joint_pos",
                "params": {"joint_names": ["elbow", "shoulder"]},
            },
            {
                "name": "q_vel",
                "component_type": "joint_vel",
                "params": {"joint_names": ["elbow", "shoulder"]},
            },
        ],
        "actions": [
            {
                "name": "joint_pos",
                "component_type": "joint_position",
                "params": {"actuator_names": ["shoulder_motor", "elbow_motor"], "scale": 0.5},
            }
        ],
        "rewards": [
            {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
        ],
        "terminations": [
            {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 100}}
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
                "params": {"joint_names": ["*"], "position_range": [0.0, 0.0]},
            },
        ],
        "randomization": [],
        "curriculum": [],
    }


def test_relative_joint_pos_matches_q_minus_home(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv

    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=_task(),
        num_envs=1,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=out.resolve(),
        plugin_hashes={},
        raw={},
    )
    cfg = build_env_cfg(smoke)
    assert cfg.observations["actor"].terms["q_abs"].func.__name__ == "joint_pos"
    assert cfg.observations["actor"].terms["q_rel"].func.__name__ == "joint_pos_rel"
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        env.reset()
        obs = env.observation_manager.compute()["actor"]
        asset = env.scene["robot"]
        default_q = asset.data.default_joint_pos[:, :2]
        torch.testing.assert_close(
            default_q, torch.tensor([[0.2, -0.3]], device=default_q.device)
        )
        q = asset.data.joint_pos[:, :2]
        torch.testing.assert_close(obs[:, 0:2], q)
        torch.testing.assert_close(obs[:, 2:4], q - default_q)
        # Relative mode preserves params order ["elbow", "shoulder"].
        torch.testing.assert_close(obs[:, 4:6], (q - default_q)[:, [1, 0]])
        # Legacy absolute order stays model order and matches joint_vel order.
        torch.testing.assert_close(obs[:, 6:8], obs[:, 0:2])
        vel_term = env.observation_manager.get_term_cfg("actor", "q_vel")
        vel_ids = vel_term.params["asset_cfg"].joint_ids
        torch.testing.assert_close(obs[:, 8:10], asset.data.joint_vel[:, vel_ids])
        assert list(env.observation_manager.get_term_cfg("actor", "q_abs_rev").params["asset_cfg"].joint_names) == [
            "shoulder",
            "elbow",
        ]
        from orbit_engine_mjlab.export_policy import _resolved_joint_pos_semantics
        from orbit_engine_mjlab.observation_contracts import student_input_contract

        semantics = _resolved_joint_pos_semantics(
            env,
            student_input_contract(_task(), available_joint_names=list(asset.joint_names)),
        )
        assert semantics["q_abs"] == {"mode": "absolute"}
        assert semantics["q_abs_rev"] == {"mode": "absolute"}
        assert semantics["q_rel"] == {
            "mode": "relative",
            "relative_to": "default",
            "joint_names": ["shoulder", "elbow"],
            "home": [0.2, -0.3],
        }
        assert semantics["q_rev"] == {
            "mode": "relative",
            "relative_to": "default",
            "joint_names": ["elbow", "shoulder"],
            "home": [-0.3, 0.2],
        }
    finally:
        env.close()
