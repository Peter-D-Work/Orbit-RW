"""WSL2 + CUDA local GPU tests for uniform_vector and vector_commands (PET-143).

Verifies:
- Deterministic constant vector output when low == high (with scale).
- Bounded uniform sampling strictly within [low, high], all finite, plus resampling.
- Four-way dimension parity (expected static dim == GPU ManagerBasedRlEnv == ONNX Export Manifest).
- PPO short training + ONNX export with multiple uniform_vector commands (4-D + 6-D).
- Multi-teacher distillation with teacher-only 4-D + 6-D vector_commands + student ONNX export.
"""

from __future__ import annotations

import hashlib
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

FIXTURE_ARM = (
    Path(__file__).resolve().parents[2]
    / "backend"
    / "tests"
    / "fixtures"
    / "mjcf"
    / "arm"
    / "robot.xml"
)


def _arm_scene() -> dict[str, Any]:
    return {
        "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
        "robot_init": {
            "position": {"x": 0.0, "y": 0.0, "z": 0.4},
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
            "joint_positions": {},
        },
        "obstacles": [],
        "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
        "reset": {"fall_height": -0.5, "max_episode_steps": 32},
        "randomization": {
            "friction_range": None,
            "gravity_z_range": None,
            "robot_xy_range": None,
        },
        "target": None,
    }


def _arm_binding() -> dict[str, Any]:
    return {
        "base_body": "base",
        "controlled_joints": ["shoulder", "elbow"],
        "actuators": ["shoulder_motor", "elbow_motor"],
        "contact_bodies": ["base"],
        "pose_sensors": [],
        "target_sites": [],
    }


def _multi_vector_task() -> dict[str, Any]:
    return {
        "id": "trev_vec_ppo",
        "task_id": "tsk_vec_ppo",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "a" * 64,
        "scene": _arm_scene(),
        "role_binding": _arm_binding(),
        "commands": [
            {
                "name": "velocity",
                "component_type": "uniform_velocity",
                "params": {
                    "lin_vel_x": [-0.5, 0.5],
                    "lin_vel_y": [-0.2, 0.2],
                    "ang_vel_z": [-0.5, 0.5],
                },
            },
            {
                "name": "aux_const_4",
                "component_type": "uniform_vector",
                "params": {
                    "dimension": 4,
                    "low": [0.25, -0.5, 1.0, 0.0],
                    "high": [0.25, -0.5, 1.0, 0.0],
                    "resampling_time_range": [0.04, 0.04],
                },
            },
            {
                "name": "aux_range_6",
                "component_type": "uniform_vector",
                "params": {
                    "dimension": 6,
                    "low": [-1.0, 0.0, 0.5, -2.0, 1.0, -0.25],
                    "high": [1.0, 2.0, 1.5, -1.0, 3.0, 0.25],
                    "resampling_time_range": [0.04, 0.04],
                },
            },
        ],
        "observations": [
            {
                "name": "joint_pos",
                "component_type": "joint_pos",
                "params": {"joint_names": ["shoulder", "elbow"]},
            },
            {"name": "vel_cmd", "component_type": "velocity_commands", "params": {}},
            {
                "name": "aux_obs_4",
                "component_type": "vector_commands",
                "params": {"command_name": "aux_const_4", "scale": 2.0},
            },
            {
                "name": "aux_obs_6",
                "component_type": "vector_commands",
                "params": {"command_name": "aux_range_6", "scale": 1.0},
            },
            {"name": "last_action", "component_type": "last_action", "params": {}},
        ],
        "actions": [
            {
                "name": "joint_pos",
                "component_type": "joint_position",
                "params": {"actuator_names": ["shoulder_motor", "elbow_motor"], "scale": 0.5},
            }
        ],
        "rewards": [
            {
                "name": "alive",
                "component_type": "constant_reward",
                "params": {"value": 1.0},
                "weight": 1.0,
            }
        ],
        "terminations": [
            {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 32}}
        ],
        "events": [],
        "randomization": [],
        "curriculum": [],
    }


def _write_teacher(path: Path, *, obs_dim: int, action_dim: int, group: str) -> str:
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    dummy = TensorDict({group: torch.zeros(1, obs_dim)}, batch_size=[1])
    model = MLPModel(
        dummy,
        {"actor": [group]},
        "actor",
        action_dim,
        hidden_dims=(32, 32),
        activation="elu",
        obs_normalization=False,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )
    torch.save({"actor_state_dict": model.state_dict()}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_uniform_vector_runtime_semantics_bounds_determinism_and_resampling(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    os.environ["MUJOCO_GL"] = "egl"
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "ws"
    workspace.mkdir()
    compiled = workspace / "arm.xml"
    shutil.copy2(FIXTURE_ARM, compiled)
    out = workspace / "out"
    out.mkdir()

    task = _multi_vector_task()
    spec = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task,
        num_envs=16,
        max_iterations=1,
        seed=7,
        resume_checkpoint=None,
        output_dir=out.resolve(),
    )
    env_cfg = build_env_cfg(spec)
    env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    try:
        obs, _ = env.reset()
        actor = obs["actor"]
        # joint_pos(2) + vel_cmd(3) + aux_obs_4(4) + aux_obs_6(6) + last_action(2) = 17
        assert actor.shape == (16, 17)
        assert torch.isfinite(actor).all()

        # Constant vector command with scale=2.0 -> slice [5:9]
        expected_const = torch.tensor([0.5, -1.0, 2.0, 0.0], device=actor.device, dtype=torch.float32)
        const_slice = actor[:, 5:9]
        assert torch.allclose(const_slice, expected_const.unsqueeze(0).expand(16, -1), atol=1e-6)

        # Bounded uniform range -> slice [9:15]
        low = torch.tensor([-1.0, 0.0, 0.5, -2.0, 1.0, -0.25], device=actor.device, dtype=torch.float32)
        high = torch.tensor([1.0, 2.0, 1.5, -1.0, 3.0, 0.25], device=actor.device, dtype=torch.float32)
        range_slice_0 = actor[:, 9:15].clone()
        assert (range_slice_0 >= low).all()
        assert (range_slice_0 <= high).all()
        assert float(range_slice_0.std(dim=0).min().item()) > 0.0

        # Step past resampling_time_range (0.04s = 2 control steps at control_dt=0.02s)
        zero_actions = torch.zeros((16, 2), device=env.device, dtype=torch.float32)
        for _ in range(4):
            obs, _, _, _, _ = env.step(zero_actions)

        actor_after = obs["actor"]
        assert torch.isfinite(actor_after).all()
        assert torch.allclose(
            actor_after[:, 5:9],
            expected_const.unsqueeze(0).expand(16, -1),
            atol=1e-6,
        )
        range_slice_after = actor_after[:, 9:15]
        assert (range_slice_after >= low).all()
        assert (range_slice_after <= high).all()
        assert not torch.allclose(range_slice_0, range_slice_after)
    finally:
        env.close()


def test_uniform_vector_ppo_train_and_onnx_export_dim_parity(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    os.environ["MUJOCO_GL"] = "egl"
    from orbit_engine_mjlab.export_policy import run_export
    from orbit_engine_mjlab.ppo import run_ppo
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "ws_ppo"
    workspace.mkdir()
    compiled = workspace / "arm.xml"
    shutil.copy2(FIXTURE_ARM, compiled)
    out = workspace / "run"
    out.mkdir()

    task = _multi_vector_task()
    algorithm = {
        "id": "ppo_vec",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {
            "learning_rate": 3e-4,
            "num_steps_per_env": 4,
            "clip_param": 0.2,
            "actor_hidden_dims": [32, 32],
            "critic_hidden_dims": [32, 32],
            "activation": "elu",
        },
    }
    spec = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task,
        num_envs=8,
        max_iterations=2,
        seed=11,
        resume_checkpoint=None,
        output_dir=out.resolve(),
        algorithm=algorithm,
        save_interval=2,
    )
    train_result = run_ppo(
        env_cfg=build_env_cfg(spec),
        max_iterations=2,
        seed=11,
        output_dir=out,
        resume_checkpoint=None,
        algorithm=algorithm,
        save_interval=2,
        device="cuda:0",
    )
    assert train_result["finite"] is True
    ckpt_path = Path(train_result["checkpoint_path"])
    assert ckpt_path.is_file()

    export_raw = {
        "export_id": "xprt_vec",
        "checkpoint_id": "ckpt_vec",
        "checkpoint_path": str(ckpt_path),
        "model_revision_id": "mrev_vec",
        "device": "cuda:0",
        "seed": 11,
    }
    export_result = run_export(smoke=spec, raw=export_raw, output_dir=out)
    assert export_result["ok"] is True
    assert export_result["passed"] is True

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    # Matches Validator(17) == Debugger(17) == GPU Env(17) == ONNX Manifest(17)
    assert manifest["observation_dim"] == 17
    assert manifest["action_dim"] == 2
    assert manifest["consistency"]["passed"] is True


def test_uniform_vector_multi_teacher_distillation_and_export(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    os.environ["MUJOCO_GL"] = "egl"
    from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "ws_distill"
    workspace.mkdir()
    compiled = workspace / "arm.xml"
    shutil.copy2(FIXTURE_ARM, compiled)
    teachers_dir = workspace / "teachers"
    teachers_dir.mkdir()
    out = workspace / "distill"
    out.mkdir()

    # Student has 4-D obs: joint_pos(2) + last_action(2) (NO vector_commands)
    # Teacher A has 11-D obs: shoulder_pos(1) + aux_cmd_4(4) + aux_cmd_6(6)
    # Teacher B has 5-D obs: shoulder_pos(1) + aux_cmd_4(4)
    student_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "last_action", "component_type": "last_action", "params": {}},
    ]
    teacher_a_fields = [
        {"name": "shoulder_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder"]}},
        {"name": "aux_obs_4", "component_type": "vector_commands", "params": {"command_name": "aux_cmd_4"}},
        {"name": "aux_obs_6", "component_type": "vector_commands", "params": {"command_name": "aux_cmd_6"}},
    ]
    teacher_b_fields = [
        {"name": "shoulder_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder"]}},
        {"name": "aux_obs_4", "component_type": "vector_commands", "params": {"command_name": "aux_cmd_4"}},
    ]

    def _make_contract(cid: str, role: str, pid: str, fields: list[dict[str, Any]], dim: int) -> dict[str, Any]:
        unit_map = {"joint_pos": "rad", "last_action": "1", "vector_commands": "1"}
        frame_map = {"joint_pos": "joint", "last_action": "action", "vector_commands": "command"}
        return {
            "contract_id": cid,
            "role": role,
            "policy_id": pid,
            "fields": fields,
            "source": "robot_state",
            "timestep": "control_step",
            "units": {f["name"]: unit_map[f["component_type"]] for f in fields},
            "frames": {f["name"]: frame_map[f["component_type"]] for f in fields},
            "declared_dimension": dim,
            "normalization": {"mode": "independent", "mean": [0.0] * dim, "std": [1.0] * dim, "count": 4},
        }

    student_contract = _make_contract("student", "student", "student", student_fields, 4)
    critic_contract = _make_contract("critic", "critic", "critic", student_fields, 4)
    teacher_a_contract = _make_contract("teacher_a", "teacher", "teacher_a", teacher_a_fields, 11)
    teacher_b_contract = _make_contract("teacher_b", "teacher", "teacher_b", teacher_b_fields, 5)

    task = {
        "id": "trev_vec_distill",
        "task_id": "tsk_vec_distill",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "b" * 64,
        "scene": _arm_scene(),
        "role_binding": _arm_binding(),
        "commands": [
            {
                "name": "aux_cmd_4",
                "component_type": "uniform_vector",
                "params": {"dimension": 4, "low": [-0.5] * 4, "high": [0.5] * 4},
            },
            {
                "name": "aux_cmd_6",
                "component_type": "uniform_vector",
                "params": {"dimension": 6, "low": [0.1] * 6, "high": [0.1] * 6},
            },
        ],
        "observations": student_fields,
        "observation_contracts": [
            student_contract,
            critic_contract,
            teacher_a_contract,
            teacher_b_contract,
        ],
        "observation_mappings": [],
        "actions": [
            {
                "name": "joint_pos",
                "component_type": "joint_position",
                "params": {"actuator_names": ["shoulder_motor", "elbow_motor"], "scale": 0.5},
            }
        ],
        "rewards": [
            {
                "name": "alive",
                "component_type": "constant_reward",
                "params": {"value": 1.0},
                "weight": 1.0,
            }
        ],
        "terminations": [
            {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 32}}
        ],
        "events": [],
        "randomization": [],
        "curriculum": [],
    }

    t_a_path = teachers_dir / "teacher_a.pt"
    t_b_path = teachers_dir / "teacher_b.pt"
    t_a_hash = _write_teacher(t_a_path, obs_dim=11, action_dim=2, group="teacher_teacher_a")
    t_b_hash = _write_teacher(t_b_path, obs_dim=5, action_dim=2, group="teacher_teacher_b")

    teachers = [
        {
            "expert_id": "teacher_a",
            "policy_artifact_id": "par_a",
            "policy_id": "teacher_a",
            "version": 1,
            "file_hash": t_a_hash,
            "checkpoint_path": str(t_a_path),
            "observation_contract": teacher_a_contract,
            "normalization": teacher_a_contract["normalization"],
            "network_architecture": {"actor_hidden_dims": [32, 32], "activation": "elu"},
            "observation_group": "teacher_teacher_a",
        },
        {
            "expert_id": "teacher_b",
            "policy_artifact_id": "par_b",
            "policy_id": "teacher_b",
            "version": 1,
            "file_hash": t_b_hash,
            "checkpoint_path": str(t_b_path),
            "observation_contract": teacher_b_contract,
            "normalization": teacher_b_contract["normalization"],
            "network_architecture": {"actor_hidden_dims": [32, 32], "activation": "elu"},
            "observation_group": "teacher_teacher_b",
        },
    ]
    rules = {
        "experts": [
            {
                "expert_id": "teacher_a",
                "priority": 20,
                "observation_contract_id": "teacher_a",
                "selection": {"type": "threshold", "field": "shoulder_pos", "op": "lt", "value": 10.0},
                "mask": {"type": "threshold", "field": "shoulder_pos", "op": "lt", "value": 10.0},
            },
            {
                "expert_id": "teacher_b",
                "priority": 10,
                "observation_contract_id": "teacher_b",
                "selection": {"type": "threshold", "field": "shoulder_pos", "op": "gt", "value": -10.0},
                "mask": {"type": "threshold", "field": "shoulder_pos", "op": "gt", "value": -10.0},
            },
        ],
        "no_match_policy": {"strategy": "none"},
    }
    algorithm = {
        "id": "distill_vec",
        "algorithm": "distillation",
        "hyperparameters": {
            "learning_rate": 3e-4,
            "num_steps_per_env": 4,
            "distill_coef": 1.0,
            "bc_coef": 1.0,
        },
    }
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task,
        num_envs=8,
        max_iterations=1,
        seed=13,
        resume_checkpoint=None,
        output_dir=out.resolve(),
        plugin_hashes={},
        raw={
            "teachers": teachers,
            "expert_rule_config": rules,
            "teacher_student_mappings": [],
            "observation_mappings": task["observation_mappings"],
        },
        algorithm=algorithm,
        save_interval=1,
    )
    adapter = DistillationAdapter()
    train_res = adapter.train(
        env_cfg=build_env_cfg(smoke),
        max_iterations=1,
        seed=13,
        output_dir=out,
        algorithm=algorithm,
        save_interval=1,
        device="cuda:0",
        load_mode="train",
        spec=smoke,
        teachers=teachers,
        expert_rule_config=rules,
        task_revision=task,
    )
    assert train_res["finite"] is True
    ckpt_path = Path(train_res["checkpoint_path"])
    assert ckpt_path.is_file()

    export_res = adapter.export(
        smoke=smoke,
        raw={
            "export_id": "xprt_distill_vec",
            "checkpoint_id": "ckpt_distill_vec",
            "checkpoint_path": str(ckpt_path),
            "model_revision_id": "mrev_distill_vec",
            "device": "cuda:0",
            "seed": 13,
        },
        output_dir=out,
    )
    assert export_res["ok"] is True
    assert export_res["passed"] is True

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    # Student contract is 4-D and does NOT leak teacher-only vector_commands
    assert manifest["observation_dim"] == 4
    assert manifest["action_dim"] == 2
    exported_field_names = [f["name"] for f in manifest["observation_contract"]["fields"]]
    assert exported_field_names == ["joint_pos", "last_action"]
