"""CPU-only tests for PPO algorithm profile mapping, validation, and run_manifest (PET-70 / ORW-29).

Must never import ``mjlab``, ``torch``, ``warp``, or ``rsl_rl``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orbit_engine_mjlab.ppo_config import (
    DEFAULT_ALGORITHM_ID,
    DEFAULT_ALGORITHM_KIND,
    DEFAULT_CLIP_PARAM,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_STEPS_PER_ENV,
    ENGINE_DEFAULT_ENTROPY_COEF,
    ENGINE_DEFAULT_GAMMA,
    ENGINE_DEFAULT_HIDDEN_DIMS,
    ENGINE_DEFAULT_INIT_STD,
    ENGINE_DEFAULT_LAM,
    ENGINE_DEFAULT_NUM_LEARNING_EPOCHS,
    ENGINE_DEFAULT_NUM_MINI_BATCHES,
    PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS,
    build_engine_defaults,
    build_run_manifest,
    resolve_ppo_runner_params,
    strip_ppo_training_hyperparameters,
    validate_algorithm_profile,
    write_run_manifest,
)
from orbit_engine_mjlab.smoke import EXIT_SPEC_REJECTED, main as smoke_main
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


def _write_arm_spec(tmp_path: Path, **overrides: object) -> tuple[Path, Path]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir(exist_ok=True)
    payload: dict[str, object] = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(compiled.resolve()),
        "task_revision": {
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
                }
            ],
            "actions": [
                {
                    "name": "a",
                    "component_type": "joint_position",
                    "params": {"actuator_names": ["shoulder_motor", "elbow_motor"]},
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
                }
            ],
            "events": [],
            "randomization": [],
            "curriculum": [],
        },
        "num_envs": 64,
        "max_iterations": 5,
        "seed": 42,
        "resume_checkpoint": None,
        "output_dir": str(out.resolve()),
        "plugin_hashes": {},
    }
    payload.update(overrides)
    spec_path = tmp_path / "smoke_spec.json"
    spec_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return spec_path, out


def test_default_profile_mapping_matches_seeded_hyperparameters_and_save_interval() -> None:
    seeded_profile = {
        "id": DEFAULT_ALGORITHM_ID,
        "algorithm": DEFAULT_ALGORITHM_KIND,
        "hyperparameters": {
            "learning_rate": 3e-4,
            "num_steps_per_env": 24,
            "clip_param": 0.2,
        },
    }
    params = resolve_ppo_runner_params(
        max_iterations=1000,
        seed=42,
        algorithm=seeded_profile,
        save_interval=50,
    )
    assert params.learning_rate == pytest.approx(3e-4)
    assert params.clip_param == pytest.approx(0.2)
    assert params.num_steps_per_env == 24
    assert params.save_interval == 50
    assert params.max_iterations == 1000
    assert params.seed == 42


def test_smoke_and_train_share_identical_profile_mapping() -> None:
    profile = {
        "id": "ppo_default",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {
            "learning_rate": 3e-4,
            "num_steps_per_env": 24,
            "clip_param": 0.2,
        },
    }
    smoke_params = resolve_ppo_runner_params(
        max_iterations=5,
        seed=42,
        algorithm=profile,
        save_interval=50,
    )
    train_params = resolve_ppo_runner_params(
        max_iterations=1000,
        seed=42,
        algorithm=profile,
        save_interval=50,
    )
    assert smoke_params.learning_rate == train_params.learning_rate == pytest.approx(3e-4)
    assert smoke_params.clip_param == train_params.clip_param == pytest.approx(0.2)
    assert smoke_params.num_steps_per_env == train_params.num_steps_per_env == 24
    assert smoke_params.save_interval == train_params.save_interval == 50


def test_custom_profile_values_and_omitted_backward_compatible_defaults() -> None:
    custom = resolve_ppo_runner_params(
        max_iterations=200,
        seed=7,
        algorithm={
            "id": "ppo_custom",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "learning_rate": 1.5e-4,
                "num_steps_per_env": 32,
                "clip_param": 0.15,
            },
        },
        save_interval=25,
    )
    assert custom.profile_id == "ppo_custom"
    assert custom.learning_rate == pytest.approx(1.5e-4)
    assert custom.num_steps_per_env == 32
    assert custom.clip_param == pytest.approx(0.15)
    assert custom.save_interval == 25

    omitted = resolve_ppo_runner_params(max_iterations=5, seed=0)
    assert omitted.learning_rate == pytest.approx(DEFAULT_LEARNING_RATE)
    assert omitted.clip_param == pytest.approx(DEFAULT_CLIP_PARAM)
    assert omitted.num_steps_per_env == DEFAULT_NUM_STEPS_PER_ENV
    assert omitted.save_interval == 5


@pytest.mark.parametrize(
    "unknown_key",
    ["hidden_dims", "num_mini_batches", "unknown_param", "warm_start"],
)
def test_unknown_hyperparameter_key_rejected_with_unsupported_by_engine(unknown_key: str) -> None:
    with pytest.raises(SpecRejected) as excinfo:
        validate_algorithm_profile(
            {
                "id": "ppo_invalid",
                "algorithm": "rsl_rl_ppo",
                "hyperparameters": {
                    "learning_rate": 3e-4,
                    unknown_key: 0.99,
                },
            }
        )
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == f"algorithm.hyperparameters.{unknown_key}"


def test_invalid_algorithm_kind_and_invalid_values_rejected() -> None:
    with pytest.raises(SpecRejected) as exc_kind:
        resolve_ppo_runner_params(
            max_iterations=5,
            seed=0,
            algorithm={"id": "sac_1", "algorithm": "sac", "hyperparameters": {}},
        )
    assert exc_kind.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_kind.value.target == "algorithm.algorithm"

    with pytest.raises(SpecRejected) as exc_lr:
        resolve_ppo_runner_params(
            max_iterations=5,
            seed=0,
            algorithm={"id": "ppo_bad", "algorithm": "rsl_rl_ppo", "hyperparameters": {"learning_rate": -1e-4}},
        )
    assert exc_lr.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_lr.value.target == "algorithm.hyperparameters.learning_rate"

    with pytest.raises(SpecRejected) as exc_steps:
        resolve_ppo_runner_params(
            max_iterations=5,
            seed=0,
            algorithm={"id": "ppo_bad", "algorithm": "rsl_rl_ppo", "hyperparameters": {"num_steps_per_env": True}},
        )
    assert exc_steps.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_steps.value.target == "algorithm.hyperparameters.num_steps_per_env"

    with pytest.raises(SpecRejected) as exc_save:
        resolve_ppo_runner_params(max_iterations=5, seed=0, save_interval=0)
    assert exc_save.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_save.value.target == "save_interval"


def test_load_smoke_spec_validates_algorithm_and_save_interval(tmp_path: Path) -> None:
    spec_path, _ = _write_arm_spec(
        tmp_path,
        algorithm={
            "id": "ppo_default",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "learning_rate": 3e-4,
                "num_steps_per_env": 24,
                "clip_param": 0.2,
            },
        },
        save_interval=50,
    )
    loaded = load_smoke_spec(spec_path)
    assert loaded.save_interval == 50
    assert loaded.algorithm == {
        "id": "ppo_default",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {
            "learning_rate": 3e-4,
            "num_steps_per_env": 24,
            "clip_param": 0.2,
        },
    }

    bad_spec_path, out_dir = _write_arm_spec(
        tmp_path / "bad",
        algorithm={
            "id": "ppo_bad",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {"learning_rate": 3e-4, "gamma": 1.5},
        },
        save_interval=50,
    )
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(bad_spec_path)
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "algorithm.hyperparameters.gamma"

    # Also verify smoke CLI rejects before GPU env_check / mjlab import.
    exit_code = smoke_main(["--spec", str(bad_spec_path), "--output-dir", str(out_dir)])
    assert exit_code == EXIT_SPEC_REJECTED


def test_run_manifest_records_engine_defaults_distinct_from_user_profile(tmp_path: Path) -> None:
    params = resolve_ppo_runner_params(
        max_iterations=100,
        seed=42,
        algorithm={
            "id": "ppo_default",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {
                "learning_rate": 3e-4,
                "num_steps_per_env": 24,
                "clip_param": 0.2,
            },
        },
        save_interval=50,
    )
    manifest_path, manifest = write_run_manifest(tmp_path, params)
    assert manifest_path == tmp_path / "run_manifest.json"
    assert manifest_path.is_file()

    disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert disk == manifest == build_run_manifest(params)

    assert disk["algorithm_profile"]["source"] == "algorithm_profile"
    assert disk["algorithm_profile"]["user_configurable"] is True
    assert disk["algorithm_profile"]["hyperparameters"] == {
        "learning_rate": 3e-4,
        "num_steps_per_env": 24,
        "clip_param": 0.2,
    }
    assert disk["experiment"]["user_configurable"] is True
    assert disk["experiment"]["save_interval"] == 50

    defaults = disk["engine_defaults"]
    assert defaults == build_engine_defaults(params)
    assert defaults["source"] == "engine_default"
    assert defaults["user_configurable"] is False
    assert defaults["gamma"] == pytest.approx(ENGINE_DEFAULT_GAMMA)
    assert defaults["lam"] == pytest.approx(ENGINE_DEFAULT_LAM)
    assert defaults["entropy_coef"] == pytest.approx(ENGINE_DEFAULT_ENTROPY_COEF)
    assert defaults["hidden_dims"] == list(ENGINE_DEFAULT_HIDDEN_DIMS)
    assert defaults["num_learning_epochs"] == ENGINE_DEFAULT_NUM_LEARNING_EPOCHS
    assert defaults["num_mini_batches"] == ENGINE_DEFAULT_NUM_MINI_BATCHES


def test_ppo_module_delegates_to_ppo_config_without_hardcoded_smoke_lr() -> None:
    ppo_path = Path(__file__).resolve().parents[1] / "src" / "orbit_engine_mjlab" / "ppo.py"
    source = ppo_path.read_text(encoding="utf-8")
    assert "resolve_ppo_runner_params" in source
    assert "write_run_manifest" in source
    assert "1.0e-3" not in source
    assert "orbit_smoke" not in source
    assert "run_manifest_path" in source
    assert "engine_defaults" in source


def test_ppo_config_and_smoke_spec_do_not_import_gpu_stack() -> None:
    import orbit_engine_mjlab.ppo_config as ppo_config_mod

    banned = {"mjlab", "torch", "warp", "rsl_rl"}
    for name in banned:
        assert name not in ppo_config_mod.__dict__

    tree = ast.parse(Path(ppo_config_mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned

    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(src_dir)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, orbit_engine_mjlab.ppo_config, orbit_engine_mjlab.smoke_spec; "
                "assert not ({'mjlab', 'torch', 'warp', 'rsl_rl'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr



@pytest.mark.parametrize("key,value", [
    ("actor_hidden_dims", []), ("critic_hidden_dims", [True]),
    ("activation", "invalid"), ("obs_normalization", "false"),
])
def test_invalid_network_settings_are_rejected(key, value):
    with pytest.raises(SpecRejected) as exc:
        resolve_ppo_runner_params(max_iterations=1, seed=0, algorithm={
            "id": "ppo_custom", "algorithm": "rsl_rl_ppo", "hyperparameters": {key: value},
        })
    assert exc.value.target == f"algorithm.hyperparameters.{key}"


def test_ppo_runner_hyperparameters_default_when_unset_and_reach_runner_params(tmp_path: Path) -> None:
    omitted = resolve_ppo_runner_params(max_iterations=5, seed=0)
    assert omitted.gamma == pytest.approx(ENGINE_DEFAULT_GAMMA)
    assert omitted.lam == pytest.approx(ENGINE_DEFAULT_LAM)
    assert omitted.entropy_coef == pytest.approx(ENGINE_DEFAULT_ENTROPY_COEF)
    assert omitted.num_learning_epochs == ENGINE_DEFAULT_NUM_LEARNING_EPOCHS
    assert omitted.init_std == pytest.approx(ENGINE_DEFAULT_INIT_STD)
    assert omitted.distribution_cfg["init_std"] == pytest.approx(ENGINE_DEFAULT_INIT_STD)
    assert omitted.explicit_hyperparameters == {}
    omitted_manifest = build_run_manifest(omitted)
    assert omitted_manifest["algorithm_profile"]["hyperparameters"] == {
        "learning_rate": DEFAULT_LEARNING_RATE,
        "num_steps_per_env": DEFAULT_NUM_STEPS_PER_ENV,
        "clip_param": DEFAULT_CLIP_PARAM,
    }
    assert "init_std" not in omitted_manifest["engine_defaults"]

    overrides = {
        "num_learning_epochs": 6,
        "entropy_coef": 0.03,
        "gamma": 0.97,
        "lam": 0.9,
        "value_loss_coef": 0.5,
        "use_clipped_value_loss": False,
        "max_grad_norm": 0.5,
        "desired_kl": 0.02,
        "schedule": "fixed",
        "init_std": 0.25,
    }
    params = resolve_ppo_runner_params(
        max_iterations=5,
        seed=0,
        algorithm={
            "id": "ppo_tuned",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": overrides,
        },
    )
    assert params.gamma == pytest.approx(0.97)
    assert params.lam == pytest.approx(0.9)
    assert params.entropy_coef == pytest.approx(0.03)
    assert params.num_learning_epochs == 6
    assert params.value_loss_coef == pytest.approx(0.5)
    assert params.use_clipped_value_loss is False
    assert params.max_grad_norm == pytest.approx(0.5)
    assert params.desired_kl == pytest.approx(0.02)
    assert params.schedule == "fixed"
    assert params.init_std == pytest.approx(0.25)
    assert params.distribution_cfg["init_std"] == pytest.approx(0.25)
    assert params.explicit_hyperparameters == overrides

    manifest = build_run_manifest(params)
    for key, value in overrides.items():
        assert manifest["algorithm_profile"]["hyperparameters"][key] == value
        assert manifest["engine_defaults"][key] == value
    manifest_path, _ = write_run_manifest(tmp_path, params)
    disk = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert disk["algorithm_profile"]["hyperparameters"]["init_std"] == pytest.approx(0.25)


def test_load_smoke_spec_preserves_ppo_runner_hyperparameters(tmp_path: Path) -> None:
    overrides = {
        "num_learning_epochs": 3,
        "gamma": 0.95,
        "entropy_coef": 0.02,
        "schedule": "fixed",
        "init_std": 0.75,
    }
    spec_path, _ = _write_arm_spec(
        tmp_path,
        algorithm={
            "id": "ppo_tuned",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {"learning_rate": 3e-4, **overrides},
        },
    )
    loaded = load_smoke_spec(spec_path)
    for key, value in overrides.items():
        assert loaded.algorithm["hyperparameters"][key] == value


def test_strip_ppo_training_hyperparameters_for_inference_specs() -> None:
    profile = {
        "id": "ppo_tuned",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {
            "learning_rate": 3e-4,
            "actor_hidden_dims": [64, 64],
            "gamma": 0.95,
            **{key: 1 for key in PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS if key != "gamma"},
            "schedule": "fixed",
            "init_std": 0.5,
        },
    }
    stripped = strip_ppo_training_hyperparameters(profile)
    assert stripped is not None
    assert stripped["hyperparameters"] == {
        "learning_rate": 3e-4,
        "actor_hidden_dims": [64, 64],
    }
    # Original profile is not mutated.
    assert "gamma" in profile["hyperparameters"]
    unchanged = {
        "id": "ppo_net",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {"actor_hidden_dims": [64, 64]},
    }
    assert strip_ppo_training_hyperparameters(unchanged) is unchanged
    distill = {
        "id": "distill",
        "algorithm": "distillation",
        "hyperparameters": {"distill_coef": 1.0, "bc_coef": 1.0},
    }
    assert strip_ppo_training_hyperparameters(distill) is distill
    assert strip_ppo_training_hyperparameters(None) is None
