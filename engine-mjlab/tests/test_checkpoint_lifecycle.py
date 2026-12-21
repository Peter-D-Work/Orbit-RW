"""CPU tests for resume iteration math, manifest network widths, and load-mode parsing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_engine_mjlab.ppo_config import (
    build_engine_defaults,
    is_teacher_artifact,
    remaining_resume_iterations,
    resolve_ppo_runner_params,
    write_run_manifest,
)
from orbit_engine_mjlab.smoke_spec import SpecRejected, load_smoke_spec

FIXTURE_ARM = (
    Path(__file__).resolve().parents[2]
    / "backend"
    / "tests"
    / "fixtures"
    / "mjcf"
    / "arm"
    / "robot.xml"
)


def _arm_task_revision() -> dict:
    return {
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
            "reset": {"fall_height": -0.5, "max_episode_steps": 200},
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
                "params": {"max_episode_steps": 100},
                "weight": 1.0,
            }
        ],
        "events": [],
        "randomization": [],
        "curriculum": [],
    }


def test_resume_from_iteration_7_toward_target_10_runs_three_times() -> None:
    assert remaining_resume_iterations(checkpoint_iteration=7, target_iterations=10) == 3
    assert remaining_resume_iterations(checkpoint_iteration=10, target_iterations=10) == 0
    assert remaining_resume_iterations(checkpoint_iteration=12, target_iterations=10) == 0


def test_manifest_records_profile_actor_and_critic_widths(tmp_path: Path) -> None:
    params = resolve_ppo_runner_params(
        max_iterations=10,
        seed=0,
        algorithm={
            "id": "ppo_custom",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "actor_hidden_dims": [128, 64],
                "critic_hidden_dims": [96, 32],
            },
        },
    )
    _, manifest = write_run_manifest(tmp_path, params)
    defaults = manifest["engine_defaults"]
    assert defaults["actor_hidden_dims"] == [128, 64]
    assert defaults["critic_hidden_dims"] == [96, 32]
    assert defaults["hidden_dims"] == [128, 64]
    assert build_engine_defaults(params)["actor_hidden_dims"] == [128, 64]


def test_teacher_marker_is_detected_from_payload_and_sidecar() -> None:
    assert is_teacher_artifact({"infos": {"orbit": {"role": "teacher"}}})
    assert is_teacher_artifact({"role": "teacher", "frozen": True})
    assert not is_teacher_artifact({"iter": 7, "infos": {"orbit": {"role": "student"}}})


def _write_spec(tmp_path: Path, **overrides: object) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    payload = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(compiled.resolve()),
        "task_revision": _arm_task_revision(),
        "num_envs": 8,
        "max_iterations": 5,
        "seed": 0,
        "resume_checkpoint": None,
        "output_dir": str(out.resolve()),
        "plugin_hashes": {},
    }
    payload.update(overrides)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    return spec_path


def test_smoke_spec_distinguishes_resume_and_warm_start(tmp_path: Path) -> None:
    resume_spec = _write_spec(tmp_path / "resume")
    resume_ckpt = Path(json.loads(resume_spec.read_text(encoding="utf-8"))["output_dir"]) / "resume_checkpoint.pt"
    resume_ckpt.write_bytes(b"ckpt")
    payload = json.loads(resume_spec.read_text(encoding="utf-8"))
    payload["resume_checkpoint"] = str(resume_ckpt.resolve())
    resume_spec.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_smoke_spec(resume_spec)
    assert loaded.load_mode == "resume"
    assert loaded.resume_checkpoint == resume_ckpt.resolve()
    assert loaded.warm_start_checkpoint is None

    warm_spec = _write_spec(tmp_path / "warm")
    warm_ckpt = Path(json.loads(warm_spec.read_text(encoding="utf-8"))["output_dir"]) / "warm_start_checkpoint.pt"
    warm_ckpt.write_bytes(b"ckpt")
    warm_payload = json.loads(warm_spec.read_text(encoding="utf-8"))
    warm_payload["warm_start_checkpoint"] = str(warm_ckpt.resolve())
    warm_payload["load_mode"] = "warm_start"
    warm_spec.write_text(json.dumps(warm_payload), encoding="utf-8")
    warm_loaded = load_smoke_spec(warm_spec)
    assert warm_loaded.load_mode == "warm_start"
    assert warm_loaded.warm_start_checkpoint == warm_ckpt.resolve()
    assert warm_loaded.resume_checkpoint is None


def test_smoke_spec_rejects_resume_and_warm_start_together(tmp_path: Path) -> None:
    spec_path = _write_spec(tmp_path)
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    out = Path(raw["output_dir"])
    resume = out / "resume_checkpoint.pt"
    warm = out / "warm_start_checkpoint.pt"
    resume.write_bytes(b"a")
    warm.write_bytes(b"b")
    raw["resume_checkpoint"] = str(resume.resolve())
    raw["warm_start_checkpoint"] = str(warm.resolve())
    spec_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SpecRejected) as exc:
        load_smoke_spec(spec_path)
    assert exc.value.target == "load_mode"
