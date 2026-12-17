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


def _smoke_spec(tmp_path: Path, task_revision: dict):
    from orbit_engine_mjlab.smoke_spec import SmokeSpec

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    return SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task_revision,
        num_envs=2,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=out.resolve(),
        plugin_hashes={},
        raw={},
    )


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


def test_build_env_cfg_rejects_decimation_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _locomotion_task_revision(control_dt=0.01, decimation=4)
    with pytest.raises(SpecRejected) as excinfo:
        build_env_cfg(_smoke_spec(tmp_path, task))
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"


def test_build_env_cfg_rejects_contact_observation(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _locomotion_task_revision()
    task["observations"] = [
        {"name": "c", "component_type": "contact", "params": {"body_names": ["base"]}}
    ]
    with pytest.raises(SpecRejected) as excinfo:
        build_env_cfg(_smoke_spec(tmp_path, task))
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "contact"


def test_build_env_cfg_rejects_scene_randomization(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _locomotion_task_revision()
    task["scene"]["randomization"] = {"friction_range": [0.5, 1.2]}
    with pytest.raises(SpecRejected) as excinfo:
        build_env_cfg(_smoke_spec(tmp_path, task))
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
