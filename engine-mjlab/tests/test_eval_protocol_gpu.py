"""GPU protocol evaluation against a freshly trained PPO checkpoint."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]

from test_eval_export_gpu import FIXTURE_ARM, _task_revision  # noqa: E402


def test_protocol_two_seeds_on_existing_checkpoint(tmp_path: Path) -> None:
    os.environ["MUJOCO_GL"] = "egl"

    from orbit_engine_mjlab.evaluate import run_evaluation, _load_eval_as_smoke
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
    train_result = run_ppo(
        env_cfg=build_env_cfg(smoke),
        max_iterations=1,
        seed=0,
        output_dir=train_out,
        resume_checkpoint=None,
        device="cuda:0",
    )
    checkpoint = Path(train_result["checkpoint_path"])
    eval_out = artifacts / "protocol-eval"
    eval_out.mkdir()
    ckpt_local = eval_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_local)
    scene = _task_revision()["scene"]
    eval_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": _task_revision(),
        "policy_id": "student",
        "checkpoint_path": str(ckpt_local.resolve()),
        "output_dir": str(eval_out.resolve()),
        "num_episodes": 1,
        "seed": 1,
        "max_steps": 16,
        "device": "cuda:0",
        "mujoco_gl": "egl",
        "record_video": False,
        "num_envs": 1,
        "max_iterations": 1,
        "protocol": {
            "id": "epr_gpu",
            "seeds": [1, 2],
            "scenes": [{"scene_id": "flat", "scene": scene}],
            "metrics": [
                {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
                {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
                {
                    "metric_id": "joint_pos_ok",
                    "group": "recovery",
                    "kind": "field_threshold_rate",
                    "observation_contract_id": "student",
                    "field_name": "q",
                    "threshold": -100.0,
                    "comparison": "gte",
                },
            ],
            "num_episodes": 1,
            "max_steps": 16,
        },
        "target": {"kind": "checkpoint", "id": "ckpt_gpu"},
    }
    spec_path = eval_out / "eval_spec.json"
    spec_path.write_text(json.dumps(eval_spec, indent=2) + "\n", encoding="utf-8")
    smoke_eval, raw_eval = _load_eval_as_smoke(spec_path)
    result = run_evaluation(smoke=smoke_eval, raw=raw_eval, output_dir=eval_out)
    assert result["ok"] is True
    cells = result["cells"]
    assert [cell["seed"] for cell in cells] == [1, 2]
    for cell in cells:
        assert set(cell["metrics"]) == {"locomotion_return", "recovery_success", "joint_pos_ok"}
        assert cell["metrics"]["joint_pos_ok"] == 1.0
        for value in cell["metrics"].values():
            assert value == value  # not NaN
            assert abs(float(value)) != float("inf")
    assert (eval_out / "trajectory.npz").is_file()


def _contract(contract_id: str, role: str, policy_id: str, fields: list[dict]) -> dict:
    units = {"joint_pos": "rad", "joint_vel": "rad/s"}
    frames = {"joint_pos": "joint", "joint_vel": "joint"}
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
        "declared_dimension": None,
    }


def _hetero_task() -> dict:
    student_fields = [
        {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
    ]
    teacher_fields = [
        {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "dq", "component_type": "joint_vel", "params": {"joint_names": ["shoulder", "elbow"]}},
    ]
    task = _task_revision()
    task["observations"] = student_fields
    task["observation_contracts"] = [
        _contract("student", "student", "student", student_fields),
        _contract("critic", "critic", "critic", student_fields),
        _contract("walk_teacher", "teacher", "walk_teacher", teacher_fields),
    ]
    return task


def _train_checkpoint(tmp_path: Path, task: dict, name: str) -> tuple[Path, Path, Path]:
    from orbit_engine_mjlab.ppo import run_ppo
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / f"workspace-{name}"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "arm.xml"
    shutil.copy2(FIXTURE_ARM, mjcf)
    train_out = artifacts / "train"
    train_out.mkdir()
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=mjcf.resolve(),
        task_revision=task,
        num_envs=16,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=train_out.resolve(),
        plugin_hashes={},
        raw={},
    )
    result = run_ppo(
        env_cfg=build_env_cfg(smoke),
        max_iterations=1,
        seed=0,
        output_dir=train_out,
        resume_checkpoint=None,
        device="cuda:0",
    )
    return workspace, mjcf, Path(result["checkpoint_path"])


def _run_protocol(workspace: Path, mjcf: Path, checkpoint: Path, task: dict, *, policy_id: str, group: str, out_name: str) -> dict:
    from orbit_engine_mjlab.evaluate import run_evaluation, _load_eval_as_smoke

    eval_out = workspace / "artifacts" / out_name
    eval_out.mkdir()
    ckpt_local = eval_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_local)
    scene = task["scene"]
    eval_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": task,
        "policy_id": policy_id,
        "observation_group": group,
        "checkpoint_path": str(ckpt_local.resolve()),
        "output_dir": str(eval_out.resolve()),
        "num_episodes": 1,
        "seed": 1,
        "max_steps": 8,
        "device": "cuda:0",
        "mujoco_gl": "egl",
        "record_video": False,
        "num_envs": 1,
        "max_iterations": 1,
        "protocol": {
            "id": "epr_hetero",
            "seeds": [1],
            "scenes": [{"scene_id": "flat", "scene": scene}],
            "metrics": [
                {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
                {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
            ],
            "num_episodes": 1,
            "max_steps": 8,
        },
        "target": {"kind": "checkpoint" if policy_id == "student" else "policy_artifact", "id": policy_id},
    }
    spec_path = eval_out / "eval_spec.json"
    spec_path.write_text(json.dumps(eval_spec, indent=2) + "\n", encoding="utf-8")
    smoke_eval, raw_eval = _load_eval_as_smoke(spec_path)
    return run_evaluation(smoke=smoke_eval, raw=raw_eval, output_dir=eval_out)


def test_same_protocol_evaluates_student_and_teacher_with_own_groups(tmp_path: Path) -> None:
    os.environ["MUJOCO_GL"] = "egl"
    hetero = _hetero_task()
    student_ws, student_mjcf, student_ckpt = _train_checkpoint(tmp_path, hetero, "student")
    teacher_task = _task_revision()
    teacher_task["observations"] = [
        {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "dq", "component_type": "joint_vel", "params": {"joint_names": ["shoulder", "elbow"]}},
    ]
    teacher_ws, teacher_mjcf, teacher_ckpt = _train_checkpoint(tmp_path, teacher_task, "teacher")

    student = _run_protocol(
        student_ws, student_mjcf, student_ckpt, hetero,
        policy_id="student", group="actor", out_name="eval-student",
    )
    teacher = _run_protocol(
        teacher_ws, teacher_mjcf, teacher_ckpt, hetero,
        policy_id="walk_teacher", group="teacher_walk_teacher", out_name="eval-teacher",
    )
    assert student["ok"] is True
    assert teacher["ok"] is True
    assert student["observation_group"] == "actor"
    assert teacher["observation_group"] == "teacher_walk_teacher"
    assert student["observation_dim"] == 2
    assert teacher["observation_dim"] == 4
    for result in (student, teacher):
        for cell in result["cells"]:
            assert set(cell["metrics"]) == {"locomotion_return", "recovery_success"}
            for value in cell["metrics"].values():
                assert value == value
                assert abs(float(value)) != float("inf")


def _write_external_teacher_with_mismatched_critic(
    path: Path,
    *,
    actor_obs_dim: int,
    critic_obs_dim: int,
    action_dim: int,
    actor_hidden_dims: tuple[int, ...] = (32, 32),
    critic_hidden_dims: tuple[int, ...] = (128, 64),
    activation: str = "tanh",
    obs_normalization: bool = False,
) -> str:
    import hashlib
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    actor_dummy = TensorDict({"actor": torch.zeros(1, actor_obs_dim)}, batch_size=[1])
    actor = MLPModel(
        actor_dummy,
        {"actor": ["actor"]},
        "actor",
        action_dim,
        hidden_dims=actor_hidden_dims,
        activation=activation,
        obs_normalization=obs_normalization,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )
    critic_dummy = TensorDict({"critic": torch.zeros(1, critic_obs_dim)}, batch_size=[1])
    critic = MLPModel(
        critic_dummy,
        {"critic": ["critic"]},
        "critic",
        1,
        hidden_dims=critic_hidden_dims,
        activation="elu",
        obs_normalization=True,
    )
    torch.save(
        {
            "actor_state_dict": actor.state_dict(),
            "critic_state_dict": critic.state_dict(),
            "optimizer_state_dict": {"state": {}, "param_groups": [{"lr": 1e-3, "params": [0, 1]}]},
            "iter": 42,
        },
        path,
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_policy_artifact_with_different_critic_dim_evaluates_cleanly(tmp_path: Path) -> None:
    import hashlib
    from orbit_engine_mjlab.evaluate import _load_eval_as_smoke, run_evaluation
    from orbit_engine_mjlab.smoke_spec import SpecRejected

    os.environ["MUJOCO_GL"] = "egl"
    hetero = _hetero_task()
    teacher_norm = {
        "mode": "independent",
        "mean": [0.1, -0.1, 0.2, -0.2],
        "std": [1.5, 2.0, 1.0, 0.5],
        "count": 16,
    }
    for contract in hetero["observation_contracts"]:
        if contract["policy_id"] == "walk_teacher":
            contract["declared_dimension"] = 4
            contract["normalization"] = teacher_norm

    workspace = tmp_path / "workspace-ext-teacher"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "arm.xml"
    shutil.copy2(FIXTURE_ARM, mjcf)

    # Critic dim = 19 differs completely from protocol task student/critic dim (2) and teacher dim (4).
    source_ckpt = artifacts / "external_teacher.pt"
    sha_source_before = _write_external_teacher_with_mismatched_critic(
        source_ckpt,
        actor_obs_dim=4,
        critic_obs_dim=19,
        action_dim=2,
        actor_hidden_dims=(32, 32),
        critic_hidden_dims=(128, 64),
        activation="tanh",
        obs_normalization=True,
    )

    eval_out = artifacts / "eval-ext-independent-norm"
    eval_out.mkdir()
    ckpt_local = eval_out / "checkpoint.pt"
    shutil.copy2(source_ckpt, ckpt_local)
    sha_local_before = hashlib.sha256(ckpt_local.read_bytes()).hexdigest()
    assert sha_local_before == sha_source_before

    eval_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": hetero,
        "policy_id": "walk_teacher",
        "observation_group": "teacher_walk_teacher",
        "normalization": teacher_norm,
        "network_architecture": {
            "actor_hidden_dims": [32, 32],
            "critic_hidden_dims": [128, 64],
            "activation": "tanh",
        },
        "algorithm": {
            "id": "policy_artifact:par_ext_walk",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "actor_hidden_dims": [32, 32],
                "critic_hidden_dims": [128, 64],
                "activation": "tanh",
                "obs_normalization": True,
            },
        },
        "checkpoint_path": str(ckpt_local.resolve()),
        "output_dir": str(eval_out.resolve()),
        "num_episodes": 1,
        "seed": 3,
        "max_steps": 8,
        "device": "cuda:0",
        "mujoco_gl": "egl",
        "record_video": False,
        "num_envs": 1,
        "max_iterations": 1,
        "protocol": {
            "id": "epr_ext_critic_mismatch",
            "seeds": [3, 5],
            "scenes": [{"scene_id": "flat", "scene": hetero["scene"]}],
            "metrics": [
                {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
                {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
            ],
            "num_episodes": 1,
            "max_steps": 8,
        },
        "target": {"kind": "policy_artifact", "id": "par_ext_walk"},
    }
    spec_path = eval_out / "eval_spec.json"
    spec_path.write_text(json.dumps(eval_spec, indent=2) + "\n", encoding="utf-8")
    smoke_eval, raw_eval = _load_eval_as_smoke(spec_path)
    result = run_evaluation(smoke=smoke_eval, raw=raw_eval, output_dir=eval_out)

    assert result["ok"] is True
    assert result["observation_group"] == "teacher_walk_teacher"
    assert result["observation_dim"] == 4
    assert [cell["seed"] for cell in result["cells"]] == [3, 5]
    assert set(result["aggregates"]) == {"locomotion_return", "recovery_success"}
    for value in result["aggregates"].values():
        assert value == value
        assert abs(float(value)) != float("inf")
    assert (eval_out / "summary.json").is_file()
    assert (eval_out / "trajectory.npz").is_file()
    assert hashlib.sha256(ckpt_local.read_bytes()).hexdigest() == sha_local_before
    assert hashlib.sha256(source_ckpt.read_bytes()).hexdigest() == sha_source_before

    # Also test internal obs_normalizer when artifact normalization mode is "none".
    hetero_internal = _hetero_task()
    for contract in hetero_internal["observation_contracts"]:
        if contract["policy_id"] == "walk_teacher":
            contract["declared_dimension"] = 4
    eval_out_int = artifacts / "eval-ext-internal-norm"
    eval_out_int.mkdir()
    ckpt_int = eval_out_int / "checkpoint.pt"
    shutil.copy2(source_ckpt, ckpt_int)
    spec_int = {
        **eval_spec,
        "task_revision": hetero_internal,
        "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
        "checkpoint_path": str(ckpt_int.resolve()),
        "output_dir": str(eval_out_int.resolve()),
    }
    spec_int_path = eval_out_int / "eval_spec.json"
    spec_int_path.write_text(json.dumps(spec_int, indent=2) + "\n", encoding="utf-8")
    smoke_int, raw_int = _load_eval_as_smoke(spec_int_path)
    res_int = run_evaluation(smoke=smoke_int, raw=raw_int, output_dir=eval_out_int)
    assert res_int["ok"] is True
    assert hashlib.sha256(ckpt_int.read_bytes()).hexdigest() == sha_source_before

    # Mismatched actor_hidden_dims must still fail closed with INVALID_CHECKPOINT.
    eval_out_bad = artifacts / "eval-ext-bad-arch"
    eval_out_bad.mkdir()
    ckpt_bad = eval_out_bad / "checkpoint.pt"
    shutil.copy2(source_ckpt, ckpt_bad)
    spec_bad = {
        **eval_spec,
        "network_architecture": {"actor_hidden_dims": [16, 16], "activation": "tanh"},
        "checkpoint_path": str(ckpt_bad.resolve()),
        "output_dir": str(eval_out_bad.resolve()),
    }
    spec_bad_path = eval_out_bad / "eval_spec.json"
    spec_bad_path.write_text(json.dumps(spec_bad, indent=2) + "\n", encoding="utf-8")
    smoke_bad, raw_bad = _load_eval_as_smoke(spec_bad_path)
    with pytest.raises(SpecRejected) as excinfo:
        run_evaluation(smoke=smoke_bad, raw=raw_bad, output_dir=eval_out_bad)
    assert excinfo.value.code == "INVALID_CHECKPOINT"
