"""GPU smoke: train 1 iter → evaluate (trajectory+mp4) → export ONNX (<1e-5)."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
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


def _task_revision() -> dict:
    return {
        "id": "trev_gpu_eval",
        "task_id": "tsk_gpu_eval",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "a" * 64,
        "scene": {
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 0.8},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {},
            },
            "obstacles": [],
            "physics": {
                "gravity": {"x": 0.0, "y": 0.0, "z": -9.81},
                "timestep": 0.005,
            },
            "reset": {"fall_height": -0.5, "max_episode_steps": 64},
        },
        "role_binding": {
            "base_body": "base",
            "controlled_joints": ["shoulder", "elbow"],
            "actuators": ["shoulder_motor", "elbow_motor"],
            "contact_bodies": [],
            "pose_sensors": [],
            "target_sites": [],
        },
        "commands": [],
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["shoulder", "elbow"]},
                "weight": 1.0,
            }
        ],
        "actions": [
            {
                "name": "a",
                "component_type": "joint_position",
                "params": {
                    "actuator_names": ["shoulder_motor", "elbow_motor"],
                    "scale": 0.5,
                },
                "weight": 1.0,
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
            {
                "name": "timeout",
                "component_type": "time_out",
                "params": {"max_episode_steps": 64},
                "weight": 1.0,
            }
        ],
        "events": [],
        "randomization": [],
        "curriculum": [],
    }


def test_real_checkpoint_eval_and_onnx_export(tmp_path: Path) -> None:
    os.environ["MUJOCO_GL"] = "egl"

    from orbit_engine_mjlab.evaluate import run_evaluation, _load_eval_as_smoke
    from orbit_engine_mjlab.export_policy import run_export, _load_export_as_smoke
    from orbit_engine_mjlab.ppo import run_ppo
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "arm.xml"
    shutil.copy2(FIXTURE_ARM, mjcf)

    train_out = artifacts / "train"
    train_out.mkdir()
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=mjcf.resolve(),
        task_revision=_task_revision(),
        num_envs=16,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=train_out.resolve(),
        plugin_hashes={},
        raw={},
    )
    env_cfg = build_env_cfg(smoke)
    train_result = run_ppo(
        env_cfg=env_cfg,
        max_iterations=1,
        seed=0,
        output_dir=train_out,
        resume_checkpoint=None,
        device="cuda:0",
    )
    checkpoint = Path(train_result["checkpoint_path"])
    assert checkpoint.is_file()

    eval_out = artifacts / "eval"
    eval_out.mkdir()
    ckpt_local = eval_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_local)
    eval_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": _task_revision(),
        "checkpoint_path": str(ckpt_local.resolve()),
        "output_dir": str(eval_out.resolve()),
        "num_episodes": 1,
        "seed": 0,
        "max_steps": 32,
        "device": "cuda:0",
        "mujoco_gl": "egl",
        "num_envs": 1,
        "max_iterations": 1,
    }
    eval_spec_path = eval_out / "eval_spec.json"
    eval_spec_path.write_text(json.dumps(eval_spec, indent=2) + "\n", encoding="utf-8")
    smoke_eval, raw_eval = _load_eval_as_smoke(eval_spec_path)
    eval_result = run_evaluation(smoke=smoke_eval, raw=raw_eval, output_dir=eval_out)

    traj = eval_out / "trajectory.npz"
    video = eval_out / "rollout.mp4"
    assert traj.is_file()
    assert video.is_file()
    assert video.stat().st_size > 64, "expected VideoRecorder MP4, not tiny placeholder"
    data = np.load(traj)
    assert data["joint_pos"].shape[0] >= 1
    assert data["imu"].shape[0] >= 1
    assert "reward_terms" in data.files
    assert eval_result["ok"] is True

    export_out = artifacts / "export"
    export_out.mkdir()
    ckpt_export = export_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_export)
    export_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": _task_revision(),
        "checkpoint_path": str(ckpt_export.resolve()),
        "checkpoint_id": "ckpt_gpu_smoke",
        "checkpoint_sha256": "b" * 64,
        "model_revision_id": "mrev_gpu_smoke",
        "export_id": "xprt_gpu_smoke",
        "output_dir": str(export_out.resolve()),
        "device": "cpu",
        "seed": 0,
        "num_envs": 1,
        "max_iterations": 1,
    }
    export_spec_path = export_out / "export_spec.json"
    export_spec_path.write_text(json.dumps(export_spec, indent=2) + "\n", encoding="utf-8")
    smoke_export, raw_export = _load_export_as_smoke(export_spec_path)
    export_result = run_export(smoke=smoke_export, raw=raw_export, output_dir=export_out)

    assert export_result["ok"] is True
    assert float(export_result["max_abs_error"]) < 1e-5
    assert (export_out / "policy.onnx").is_file()
    assert (export_out / "policy.pt").is_file()
    manifest = json.loads((export_out / "manifest.json").read_text(encoding="utf-8"))
    assert "balance_config" not in manifest["task_revision"]
    assert manifest["consistency"]["passed"] is True
    assert float(manifest["consistency"]["max_abs_error"]) < 1e-5
