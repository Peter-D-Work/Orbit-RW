"""WSL2 CUDA short Resume / Warm Start checks. Not part of GitHub required CI."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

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
        "id": "trev_gpu_lifecycle",
        "task_id": "tsk_gpu_lifecycle",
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
                "params": {"actuator_names": ["shoulder_motor", "elbow_motor"], "scale": 0.5},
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


def _algorithm() -> dict:
    return {
        "id": "ppo_norm",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {
            "learning_rate": 3e-4,
            "obs_normalization": True,
            "actor_hidden_dims": [32, 32],
            "critic_hidden_dims": [32, 32],
        },
    }


def _smoke(workspace: Path, output_dir: Path, mjcf: Path):
    from orbit_engine_mjlab.smoke_spec import SmokeSpec

    return SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=mjcf.resolve(),
        task_revision=_task_revision(),
        num_envs=8,
        max_iterations=8,
        seed=0,
        resume_checkpoint=None,
        output_dir=output_dir.resolve(),
        plugin_hashes={},
        raw={},
        algorithm=_algorithm(),
    )


def _build_runner(smoke, output_dir: Path, device: str = "cuda:0"):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from orbit_engine_mjlab.ppo import _agent_cfg_dict, build_ppo_runner_cfg
    from orbit_engine_mjlab.translate import build_env_cfg

    env_cfg = build_env_cfg(smoke)
    env_cfg.seed = smoke.seed
    env_cfg.scene.num_envs = smoke.num_envs
    agent_cfg = build_ppo_runner_cfg(
        max_iterations=smoke.max_iterations,
        seed=smoke.seed,
        algorithm=smoke.algorithm,
    )
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = MjlabOnPolicyRunner(env, _agent_cfg_dict(agent_cfg), str(output_dir / "rsl_rl"), device)
    return env, runner


def test_short_resume_and_warm_start_gpu(tmp_path: Path) -> None:
    os.environ["MUJOCO_GL"] = "egl"

    from orbit_engine_mjlab.ppo import (
        _restore_learning_rate,
        _saved_learning_rate,
        run_ppo,
    )
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "arm.xml"
    shutil.copy2(FIXTURE_ARM, mjcf)

    train_out = artifacts / "train"
    train_out.mkdir()
    smoke = _smoke(workspace, train_out, mjcf)
    env_cfg = build_env_cfg(smoke)
    trained = run_ppo(
        env_cfg=env_cfg,
        max_iterations=8,
        seed=0,
        output_dir=train_out,
        resume_checkpoint=None,
        algorithm=_algorithm(),
        device="cuda:0",
    )
    checkpoint = Path(trained["checkpoint_path"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert int(payload["iter"]) == 7
    saved_lr = float(payload.get("learning_rate") or payload["optimizer_state_dict"]["param_groups"][0]["lr"])
    saved_mean = payload["actor_state_dict"]["obs_normalizer._mean"].clone()
    saved_count = payload["actor_state_dict"]["obs_normalizer.count"].clone()
    assert int(saved_count.item()) > 0

    inspect_out = artifacts / "inspect"
    inspect_out.mkdir()
    env, runner = _build_runner(smoke, inspect_out)
    try:
        runner.load(str(checkpoint))
        _restore_learning_rate(runner, _saved_learning_rate(payload, runner))
        assert runner.current_learning_iteration == 7
        assert runner.alg.learning_rate == pytest.approx(saved_lr)
        first_update_lr = float(runner.alg.learning_rate)
        assert first_update_lr == pytest.approx(saved_lr)
        torch.testing.assert_close(runner.alg.actor.obs_normalizer._mean.cpu(), saved_mean)
        torch.testing.assert_close(runner.alg.actor.obs_normalizer.count.cpu(), saved_count)
        loaded_opt = runner.alg.optimizer.state_dict()["state"]
        assert loaded_opt
    finally:
        env.close()

    resume_out = artifacts / "resume"
    resume_out.mkdir()
    resumed = run_ppo(
        env_cfg=build_env_cfg(smoke),
        max_iterations=10,
        seed=0,
        output_dir=resume_out,
        resume_checkpoint=checkpoint,
        algorithm=_algorithm(),
        load_mode="resume",
        device="cuda:0",
    )
    assert resumed["iterations"] == 3
    metrics = (resume_out / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metrics) == 3

    warm_inspect = artifacts / "warm_inspect"
    warm_inspect.mkdir()
    env, runner = _build_runner(smoke, warm_inspect)
    try:
        runner.load(
            str(checkpoint),
            load_cfg={
                "actor": True,
                "critic": True,
                "optimizer": False,
                "iteration": False,
                "rnd": False,
            },
        )
        runner.current_learning_iteration = 0
        assert runner.current_learning_iteration == 0
        assert runner.alg.optimizer.state_dict()["state"] == {}
    finally:
        env.close()

    warm_out = artifacts / "warm"
    warm_out.mkdir()
    warmed = run_ppo(
        env_cfg=build_env_cfg(smoke),
        max_iterations=2,
        seed=1,
        output_dir=warm_out,
        resume_checkpoint=None,
        warm_start_checkpoint=checkpoint,
        algorithm=_algorithm(),
        load_mode="warm_start",
        device="cuda:0",
    )
    assert warmed["load_mode"] == "warm_start"
    assert warmed["iterations"] == 2
    assert warmed["final_iteration"] == 1

    teacher = artifacts / "teacher.pt"
    teacher_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    infos = dict(teacher_payload.get("infos") or {})
    orbit = dict(infos.get("orbit") or {})
    orbit["role"] = "teacher"
    infos["orbit"] = orbit
    teacher_payload["infos"] = infos
    torch.save(teacher_payload, teacher)
    teacher_out = artifacts / "teacher_resume"
    teacher_out.mkdir()
    with pytest.raises(SpecRejected):
        run_ppo(
            env_cfg=build_env_cfg(smoke),
            max_iterations=10,
            seed=0,
            output_dir=teacher_out,
            resume_checkpoint=teacher,
            algorithm=_algorithm(),
            load_mode="resume",
            device="cuda:0",
        )
