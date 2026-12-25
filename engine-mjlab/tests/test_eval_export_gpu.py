"""GPU smoke: train 1 iter → evaluate (trajectory+mp4) → export ONNX (<1e-5)."""

from __future__ import annotations

import hashlib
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
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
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
                    "clip": {"shoulder": [-0.5, 0.5], "elbow": [-1.0, 1.0]},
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
    from orbit_engine_mjlab.smoke_spec import SpecRejected

    def resume(path: Path, name: str):
        out = artifacts / name
        out.mkdir()
        return run_ppo(env_cfg=build_env_cfg(smoke), max_iterations=2, seed=0,
                       output_dir=out, resume_checkpoint=path, device="cuda:0")

    resumed = resume(checkpoint, "resumed")
    assert resumed["finite"] and (artifacts / "resumed" / "metrics.jsonl").stat().st_size
    import torch
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor = weights.get("actor_state_dict") or weights["model_state_dict"]
    key = next(k for k, v in actor.items() if isinstance(v, torch.Tensor) and v.ndim == 2)
    actor[key] = actor[key][:0]
    bad = artifacts / "bad.pt"
    torch.save(weights, bad)
    with pytest.raises(SpecRejected):
        resume(bad, "rejected")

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
    assert "deployment_extensions" not in export_result
    assert (export_out / "policy.onnx").is_file()
    assert (export_out / "policy.pt").is_file()
    manifest = json.loads((export_out / "manifest.json").read_text(encoding="utf-8"))
    assert "balance_config" not in manifest["task_revision"]
    assert "deployment_extensions" not in manifest
    assert manifest["consistency"]["passed"] is True
    assert float(manifest["consistency"]["max_abs_error"]) < 1e-5

    import onnxruntime as ort

    session = ort.InferenceSession(str(export_out / "policy.onnx"), providers=["CPUExecutionProvider"])
    onnx_input_dim = int(session.get_inputs()[0].shape[-1])
    assert manifest["observation_dim"] == onnx_input_dim == 2
    assert manifest["action_dim"] == 2
    assert manifest["joint_pos_semantics"] == {"q": {"mode": "absolute"}}
    assert manifest["observation_contract"]["joint_pos_semantics"] == {
        "q": {"mode": "absolute"}
    }
    assert manifest["action_clip"] == {"a": {"shoulder": [-0.5, 0.5], "elbow": [-1.0, 1.0]}}
    assert manifest["task_revision"]["actions"][0]["params"]["clip"] == {
        "shoulder": [-0.5, 0.5],
        "elbow": [-1.0, 1.0],
    }

    # Second export with a registered mock deployment adapter on the same
    # checkpoint (CPU export path; keeps GPU usage small).
    export_out_adapter = artifacts / "export_adapter"
    export_out_adapter.mkdir()
    ckpt_adapter = export_out_adapter / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_adapter)
    adapter_spec = {
        **export_spec,
        "checkpoint_path": str(ckpt_adapter.resolve()),
        "export_id": "xprt_gpu_smoke_adapter",
        "output_dir": str(export_out_adapter.resolve()),
        "deployment_adapter": {
            "name": "gpu-mock-deployment",
            "config": {"flavor": "gpu-smoke"},
        },
    }
    adapter_spec_path = export_out_adapter / "export_spec.json"
    adapter_spec_path.write_text(json.dumps(adapter_spec, indent=2) + "\n", encoding="utf-8")
    smoke_adapter, raw_adapter = _load_export_as_smoke(adapter_spec_path)
    from orbit_engine_mjlab.deployment_adapter import (
        register_deployment_adapter,
        unregister_deployment_adapter,
    )

    class _MockDeploymentAdapter:
        adapter_id = "mock-deployment"
        adapter_version = "0.1.0"

        def export(self, context):  # noqa: ANN001, ANN201
            target = context.output_dir / "deployment" / "execution.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "task_id": context.task_revision.get("task_id"),
                "control_dt": context.manifest["task_revision"]["control_dt"],
                "action_clip": context.manifest["action_clip"],
                "config": context.adapter_config,
                "onnx_sha256": context.manifest["files"]["policy.onnx"]["sha256"],
            }
            target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return {
                "adapter_id": self.adapter_id,
                "adapter_version": self.adapter_version,
                "generated_files": ["deployment/execution.json"],
                "preflight": {
                    "passed": True,
                    "checks": [{"name": "contract", "ok": True}],
                    "errors": [],
                },
                "metadata": {"runtime": "mock"},
            }

    register_deployment_adapter("gpu-mock-deployment", _MockDeploymentAdapter)
    try:
        adapter_export_result = run_export(
            smoke=smoke_adapter, raw=raw_adapter, output_dir=export_out_adapter
        )
    finally:
        unregister_deployment_adapter("gpu-mock-deployment")

    assert adapter_export_result["ok"] is True
    adapter_manifest = json.loads(
        (export_out_adapter / "manifest.json").read_text(encoding="utf-8")
    )
    extension = adapter_manifest["deployment_extensions"]
    assert extension["adapter_id"] == "mock-deployment"
    assert extension["preflight"]["passed"] is True
    exec_path = export_out_adapter / "deployment" / "execution.json"
    assert extension["generated_files"] == [
        {
            "name": "deployment/execution.json",
            "sha256": hashlib.sha256(exec_path.read_bytes()).hexdigest(),
            "size_bytes": exec_path.stat().st_size,
        }
    ]
    assert adapter_export_result["deployment_extensions"] == extension
    exec_payload = json.loads(exec_path.read_text(encoding="utf-8"))
    assert exec_payload["task_id"] == "tsk_gpu_eval"
    assert exec_payload["control_dt"] == 0.02
    assert exec_payload["action_clip"] == adapter_manifest["action_clip"]
    assert exec_payload["config"] == {"flavor": "gpu-smoke"}


MULTI_BODY_MULTI_SENSOR_XML = """<mujoco model="passive_and_sensors_gpu">
  <worldbody>
    <body name="base" pos="0 0 0.4">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="3.0" diaginertia="0.03 0.03 0.03"/>
      <geom name="base_col" type="box" size="0.12 0.1 0.05"/>
      <site name="imu_site" pos="0 0 0" size="0.01"/>
      <body name="leg_l" pos="0 0.1 0">
        <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip_l" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom name="leg_l_col" type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/>
        <site name="foot_site" pos="0 0 -0.2" size="0.015"/>
      </body>
      <body name="leg_r" pos="0 -0.1 0">
        <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip_r" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom name="leg_r_col" type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/>
      </body>
      <body name="passive_tail" pos="-0.15 0 0">
        <inertial pos="-0.05 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>
        <joint name="tail_passive" type="hinge" axis="0 1 0" range="-0.5 0.5"/>
        <geom name="tail_col" type="capsule" fromto="0 0 0 -0.1 0 0" size="0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip_l_motor" joint="hip_l" ctrlrange="-1 1"/>
    <motor name="hip_r_motor" joint="hip_r" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <framequat name="orientation" objtype="site" objname="imu_site"/>
    <gyro name="imu_ang_vel" site="imu_site"/>
    <touch name="foot_touch" site="foot_site"/>
  </sensor>
</mujoco>
"""


def test_multidim_sensor_and_star_binding_export_manifest_consistency_gpu(tmp_path: Path) -> None:
    os.environ["MUJOCO_GL"] = "disabled"

    import onnxruntime as ort

    from orbit_engine_mjlab.export_policy import _load_export_as_smoke, run_export
    from orbit_engine_mjlab.ppo import run_ppo
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "robot.xml"
    mjcf.write_text(MULTI_BODY_MULTI_SENSOR_XML, encoding="utf-8")

    task_revision = {
        "id": "trev_gpu_obs_consistency",
        "task_id": "tsk_gpu_obs_consistency",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "c" * 64,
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
            "reset": {"fall_height": 0.05, "max_episode_steps": 64},
        },
        "role_binding": {
            "base_body": "base",
            "controlled_joints": ["hip_l", "hip_r"],
            "actuators": ["hip_l_motor", "hip_r_motor"],
            "contact_bodies": ["leg_l", "leg_r"],
            "pose_sensors": ["orientation", "imu_ang_vel"],
            "target_sites": [],
        },
        "commands": [],
        "observations": [
            {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["*"]}},
            {"name": "qd", "component_type": "joint_vel", "params": {"joint_names": ["*"]}},
            {"name": "contacts", "component_type": "contact", "params": {"body_names": ["*"]}},
            {"name": "imu", "component_type": "sensor_reading", "params": {"sensor_names": ["*"]}},
            {"name": "prev_act", "component_type": "last_action", "params": {}},
        ],
        "actions": [
            {"name": "a", "component_type": "joint_position", "params": {"actuator_names": ["*"]}}
        ],
        "rewards": [
            {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
        ],
        "terminations": [
            {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 64}}
        ],
        "events": [],
        "randomization": [],
        "curriculum": [],
    }

    train_out = artifacts / "train"
    train_out.mkdir()
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=mjcf.resolve(),
        task_revision=task_revision,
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

    export_out = artifacts / "export"
    export_out.mkdir()
    ckpt_export = export_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_export)
    export_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": task_revision,
        "checkpoint_path": str(ckpt_export.resolve()),
        "checkpoint_id": "ckpt_gpu_obs",
        "checkpoint_sha256": "d" * 64,
        "model_revision_id": "mrev_gpu_obs",
        "export_id": "xprt_gpu_obs",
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

    manifest = json.loads((export_out / "manifest.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(export_out / "policy.onnx"), providers=["CPUExecutionProvider"])
    onnx_input_dim = int(session.get_inputs()[0].shape[-1])
    # q(2) + qd(2) + contacts(2) + imu(4+3=7) + prev_act(2) = 15 (excludes passive joint & foot_touch)
    assert manifest["observation_dim"] == onnx_input_dim == 15
    assert manifest["action_dim"] == 2


@pytest.mark.parametrize("action", ["joint_effort", "joint_position"])
def test_full_mdp_smoke_train_eval_export_gpu(tmp_path: Path, action: str) -> None:
    """Generic multi-body full-MDP GPU E2E: effort or position + terrain contact + sensor_reading + DR + curriculum."""
    os.environ["MUJOCO_GL"] = "egl"

    import onnxruntime as ort

    from orbit_engine_mjlab.evaluate import _load_eval_as_smoke, run_evaluation
    from orbit_engine_mjlab.export_policy import _load_export_as_smoke, run_export
    from orbit_engine_mjlab.ppo import run_ppo
    from orbit_engine_mjlab.smoke import EXIT_OK, main as smoke_main
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "robot.xml"
    mjcf.write_text(MULTI_BODY_MULTI_SENSOR_XML, encoding="utf-8")

    algorithm = None
    if action == "joint_position":
        algorithm = {
            "id": "ppo_custom", "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "actor_hidden_dims": [128, 64], "critic_hidden_dims": [96, 64],
                "activation": "relu", "obs_normalization": False,
            },
        }
    task_revision = {
        "id": "trev_gpu_joint_effort_full_mdp",
        "task_id": "tsk_gpu_joint_effort_full_mdp",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "e" * 64,
        "scene": {
            "ground": {"size_x": 8.0, "size_y": 8.0, "friction": 1.0},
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
            "reset": {"fall_height": 0.05, "max_episode_steps": 64},
            "randomization": {
                "friction_range": [0.7, 1.3],
                "gravity_z_range": [-10.0, -9.6],
                "robot_xy_range": [-0.1, 0.1],
            },
        },
        "role_binding": {
            "base_body": "base",
            "controlled_joints": ["hip_l", "hip_r"],
            "actuators": ["hip_l_motor", "hip_r_motor"],
            "contact_bodies": ["leg_l", "leg_r"],
            "pose_sensors": ["orientation", "imu_ang_vel"],
            "target_sites": [],
        },
        "commands": [
            {
                "name": "twist",
                "component_type": "uniform_velocity",
                "params": {
                    "lin_vel_x": [-0.3, 0.3],
                    "lin_vel_y": [-0.2, 0.2],
                    "ang_vel_z": [-0.5, 0.5],
                    "heading_command": False,
                },
            }
        ],
        "observations": [
            {"name": "base_lin_vel", "component_type": "base_lin_vel", "params": {"body_name": "base", "scale": 1.0}},
            {"name": "base_ang_vel", "component_type": "base_ang_vel", "params": {"body_name": "base", "scale": 1.0}},
            {"name": "projected_gravity", "component_type": "projected_gravity", "params": {"body_name": "base"}},
            {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["*"]}},
            {"name": "qd", "component_type": "joint_vel", "params": {"joint_names": ["*"]}},
            {"name": "prev_act", "component_type": "last_action", "params": {}},
            {"name": "vel_cmd", "component_type": "velocity_commands", "params": {}},
            {"name": "contacts", "component_type": "contact", "params": {"body_names": ["*"]}},
            {"name": "imu", "component_type": "sensor_reading", "params": {"sensor_names": ["*"]}},
        ],
        "actions": [
            {
                "name": "effort",
                "component_type": action,
                "params": {"actuator_names": ["*"], "scale": 1.0},
            }
        ],
        "rewards": [
            {
                "name": "track_lin_vel",
                "component_type": "track_lin_vel_xy",
                "params": {"body_name": "base", "std": 0.5},
                "weight": 1.0,
            },
            {
                "name": "track_ang_vel",
                "component_type": "track_ang_vel_z",
                "params": {"body_name": "base", "std": 0.5},
                "weight": 1.0,
            },
            {
                "name": "upright",
                "component_type": "flat_orientation_l2",
                "params": {"body_name": "base"},
                "weight": -1.0,
            },
            {
                "name": "action_rate_l2",
                "component_type": "action_rate_l2",
                "params": {},
                "weight": -0.1,
            },
            {
                "name": "joint_torques_l2",
                "component_type": "joint_torques_l2",
                "params": {"actuator_names": ["*"]},
                "weight": -0.01,
            },
            {
                "name": "undesired_contacts",
                "component_type": "undesired_contacts",
                "params": {"body_names": ["base"], "force_threshold": 1.0},
                "weight": -0.5,
            },
        ],
        "terminations": [
            {
                "name": "fell_over",
                "component_type": "bad_orientation",
                "params": {"body_name": "base", "limit_angle": 1.2},
            },
            {
                "name": "timeout",
                "component_type": "time_out",
                "params": {"max_episode_steps": 64},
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
                "params": {"joint_names": ["*"], "position_range": [-0.05, 0.05]},
            },
        ],
        "randomization": [
            {
                "name": "joint_friction_dr",
                "component_type": "joint_friction_randomize",
                "params": {"joint_names": ["*"], "friction_scale": [0.9, 1.1]},
            },
            {
                "name": "actuator_gain_dr",
                "component_type": "actuator_gain_randomize",
                "params": {"actuator_names": ["*"], "gain_scale": [0.85, 1.15]},
            },
        ],
        "curriculum": [
            {
                "name": "action_rate_weight",
                "component_type": "reward_weight_curriculum",
                "params": {
                    "target_name": "action_rate_l2",
                    "start_weight": -0.1,
                    "end_weight": -0.5,
                    "start_iteration": 0,
                    "end_iteration": 10,
                },
            }
        ],
    }

    # Static expected obs dim:
    # base_lin_vel(3) + base_ang_vel(3) + projected_gravity(3) + q(2) + qd(2)
    # + prev_act(2) + vel_cmd(3) + contacts(2) + imu(4+3=7) = 27
    expected_obs_dim = 27
    expected_action_dim = 2

    # 1. Smoke stage (via CLI entrypoint)
    smoke_out = artifacts / "smoke"
    smoke_out.mkdir()
    smoke_spec_payload = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": task_revision,
        "algorithm": algorithm,
        "num_envs": 16,
        "max_iterations": 1,
        "save_interval": 1,
        "seed": 0,
        "resume_checkpoint": None,
        "output_dir": str(smoke_out.resolve()),
        "plugin_hashes": {},
    }
    smoke_spec_path = smoke_out / "smoke_spec.json"
    smoke_spec_path.write_text(json.dumps(smoke_spec_payload, indent=2) + "\n", encoding="utf-8")
    exit_code = smoke_main(["--spec", str(smoke_spec_path), "--output-dir", str(smoke_out)])
    assert exit_code == EXIT_OK
    smoke_result = json.loads((smoke_out / "result.json").read_text(encoding="utf-8"))
    assert smoke_result["status"] == "completed"
    assert smoke_result["finite"] is True
    assert smoke_result["error"] is None
    smoke_manifest = json.loads((smoke_out / "run_manifest.json").read_text(encoding="utf-8"))
    assert smoke_manifest.get("engine_defaults")

    # 2. Train stage (PPO multi-iteration)
    train_out = artifacts / "train"
    train_out.mkdir()
    train_spec = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=mjcf.resolve(),
        task_revision=task_revision,
        num_envs=16,
        max_iterations=2,
        seed=0,
        resume_checkpoint=None,
        output_dir=train_out.resolve(),
        plugin_hashes={},
        raw={},
        save_interval=1,
        algorithm=algorithm,
    )
    env_cfg = build_env_cfg(train_spec)
    train_result = run_ppo(
        env_cfg=env_cfg,
        max_iterations=2,
        seed=0,
        output_dir=train_out,
        resume_checkpoint=None,
        save_interval=1,
        algorithm=algorithm,
        device="cuda:0",
    )
    checkpoint = Path(train_result["checkpoint_path"])
    assert checkpoint.is_file()
    ckpt_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor_sd = ckpt_payload.get("actor_state_dict") or ckpt_payload.get("model_state_dict") or {}
    first_weight = next(
        v
        for k, v in actor_sd.items()
        if ("actor.0.weight" in k or "mlp.0.weight" in k) and hasattr(v, "shape") and len(v.shape) == 2
    )
    assert first_weight.shape[0] == (128 if algorithm else 64)
    assert int(first_weight.shape[1]) == expected_obs_dim

    # 3. Evaluate stage (trajectory.npz + rollout.mp4)
    eval_out = artifacts / "eval"
    eval_out.mkdir()
    ckpt_eval = eval_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_eval)
    eval_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": task_revision,
        "algorithm": algorithm,
        "checkpoint_path": str(ckpt_eval.resolve()),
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
    assert eval_result["ok"] is True

    traj_path = eval_out / "trajectory.npz"
    video_path = eval_out / "rollout.mp4"
    assert traj_path.is_file()
    assert video_path.is_file()
    assert video_path.stat().st_size > 64
    traj_data = np.load(traj_path, allow_pickle=False)
    assert traj_data["joint_pos"].shape[0] >= 1
    for key in traj_data.files:
        arr = traj_data[key]
        if np.issubdtype(arr.dtype, np.number):
            assert bool(np.all(np.isfinite(arr))), f"non-finite values in trajectory[{key!r}]"

    # 4. Export ONNX stage (< 1e-5 + manifest/ONNX/static observation_dim consistency)
    export_out = artifacts / "export"
    export_out.mkdir()
    ckpt_export = export_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_export)
    export_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": task_revision,
        "algorithm": algorithm,
        "checkpoint_path": str(ckpt_export.resolve()),
        "checkpoint_id": "ckpt_gpu_joint_effort",
        "checkpoint_sha256": "f" * 64,
        "model_revision_id": "mrev_gpu_joint_effort",
        "export_id": "xprt_gpu_joint_effort",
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
    assert manifest["consistency"]["passed"] is True
    assert float(manifest["consistency"]["max_abs_error"]) < 1e-5
    session = ort.InferenceSession(str(export_out / "policy.onnx"), providers=["CPUExecutionProvider"])
    onnx_input_dim = int(session.get_inputs()[0].shape[-1])
    assert manifest["observation_dim"] == onnx_input_dim == expected_obs_dim
    assert manifest["action_dim"] == expected_action_dim
