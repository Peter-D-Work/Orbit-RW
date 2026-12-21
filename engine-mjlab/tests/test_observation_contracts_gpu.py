"""WSL2 + CUDA: environment emits observations for heterogeneous policy contracts.

Not part of required CPU CI. Formal training is out of scope.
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


def _contract(contract_id: str, role: str, policy_id: str, fields: list[dict]) -> dict:
    units = {
        "joint_pos": "rad",
        "joint_vel": "rad/s",
        "last_action": "1",
        "base_ang_vel": "rad/s",
    }
    frames = {
        "joint_pos": "joint",
        "joint_vel": "joint",
        "last_action": "action",
        "base_ang_vel": "body",
    }
    return {
        "contract_id": contract_id,
        "role": role,
        "policy_id": policy_id,
        "fields": fields,
        "source": "robot_state",
        "timestep": "control_step",
        "units": {item["name"]: units[item["component_type"]] for item in fields},
        "frames": {item["name"]: frames[item["component_type"]] for item in fields},
        "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
    }


def test_env_emits_observations_for_each_policy_contract(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.translate import build_env_cfg

    student_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "last_action", "component_type": "last_action", "params": {}},
    ]
    walk_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
    ]
    recovery_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "joint_vel", "component_type": "joint_vel", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "base_ang_vel", "component_type": "base_ang_vel", "params": {"body_name": "base"}},
    ]
    task = {
        "id": "trev_obs",
        "task_id": "tsk_obs",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "a" * 64,
        "scene": {
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.4},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {},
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
        "observations": student_fields,
        "observation_contracts": [
            _contract("student", "student", "student", student_fields),
            _contract("critic", "critic", "critic", student_fields),
            _contract("walk_teacher", "teacher", "walk_teacher", walk_fields),
            _contract("recovery_teacher", "teacher", "recovery_teacher", recovery_fields),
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
        "events": [],
        "randomization": [],
        "curriculum": [],
    }
    from orbit_engine_mjlab.smoke_spec import SmokeSpec

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task,
        num_envs=1,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=out.resolve(),
        plugin_hashes={},
        raw={},
    )
    cfg = build_env_cfg(smoke)
    assert "actor" in cfg.observations
    assert "teacher_walk_teacher" in cfg.observations
    assert "teacher_recovery_teacher" in cfg.observations
    assert set(cfg.observations["actor"].terms) == {"joint_pos", "last_action"}
    assert set(cfg.observations["teacher_walk_teacher"].terms) == {"joint_pos"}
    assert set(cfg.observations["teacher_recovery_teacher"].terms) == {
        "joint_pos",
        "joint_vel",
        "base_ang_vel",
    }

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        env.reset()
        obs = env.observation_manager.compute(update_history=True)
        actor = obs["actor"]
        walk = obs["teacher_walk_teacher"]
        recovery = obs["teacher_recovery_teacher"]
        actor_dim = int(actor.shape[-1])
        walk_dim = int(walk.shape[-1])
        recovery_dim = int(recovery.shape[-1])
        assert actor_dim != walk_dim
        assert walk_dim != recovery_dim
        assert actor_dim != recovery_dim
        assert "teacher_priv" not in cfg.observations["actor"].terms
    finally:
        env.close()
