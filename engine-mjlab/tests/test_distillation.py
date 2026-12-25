"""CPU tests for mask-gated distillation losses and student export contracts."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from orbit_engine_mjlab.distillation_config import (
    TeacherNormalizationStats,
    field_layouts_from_terms,
    resolve_teacher_normalization,
    split_vector_fields,
    student_ppo_algorithm,
    validate_distillation_config,
)
from orbit_engine_mjlab.expert_rules import execute_expert_rules
from orbit_engine_mjlab.distillation_loss import (
    combine_iteration_losses,
    masked_kl,
    masked_mse,
    supervised_batch_losses,
    teacher_supervision_mask,
)
from orbit_engine_mjlab.observation_contracts import student_input_contract
from orbit_engine_mjlab.smoke_spec import SpecRejected, load_smoke_spec


def test_unmasked_samples_do_not_enter_teacher_losses() -> None:
    student = [[0.0], [1.0], [2.0]]
    teacher = [[1.0], [1.0], [0.0]]
    mask = teacher_supervision_mask(
        expert_id="walk_teacher",
        selections=["walk_teacher", "recovery_teacher", "walk_teacher"],
        masks={"walk_teacher": [True, True, False], "recovery_teacher": [False, True, False]},
    )
    assert mask == [True, False, False]
    assert masked_mse(student, teacher, mask) == 1.0
    assert masked_mse(student, teacher, [False, False, False]) == 0.0
    assert masked_kl(student, teacher, [False, False, False]) == 0.0
    expected_kl = 0.5 * (0.25 - 1.0 + __import__("math").log(4.0))
    assert masked_kl([[0.0]], [[0.0]], [True], student_std=1.0, teacher_std=2.0) == pytest.approx(expected_kl)


def test_empty_supervised_batch_keeps_ppo_and_zeros_supervised_terms() -> None:
    losses = supervised_batch_losses(
        student_actions=[[0.0], [1.0]],
        teacher_actions={"walk_teacher": [[1.0], [1.0]], "recovery_teacher": [[0.5], [0.5]]},
        teacher_means={"walk_teacher": [[1.0], [1.0]], "recovery_teacher": [[0.5], [0.5]]},
        student_means=[[0.0], [1.0]],
        selections=[None, None],
        masks={"walk_teacher": [False, False], "recovery_teacher": [False, False]},
    )
    assert losses["bc_loss"] == 0.0
    assert losses["distill_loss"] == 0.0
    assert combine_iteration_losses(
        ppo_loss=1.5,
        distill_loss=losses["distill_loss"],
        bc_loss=losses["bc_loss"],
        distill_coef=1.0,
        bc_coef=1.0,
    ) == 1.5


def test_student_export_contract_excludes_teacher_only_fields() -> None:
    task = {
        "observation_contracts": [
            {
                "contract_id": "student",
                "role": "student",
                "policy_id": "student",
                "fields": [{"name": "joint_pos", "component_type": "joint_pos", "params": {}}],
                "source": "robot_state",
                "timestep": "control_step",
                "units": {"joint_pos": "rad"},
                "frames": {"joint_pos": "joint"},
            },
            {
                "contract_id": "recovery_teacher",
                "role": "teacher",
                "policy_id": "recovery_teacher",
                "fields": [
                    {"name": "joint_pos", "component_type": "joint_pos", "params": {}},
                    {"name": "priv", "component_type": "base_lin_vel", "params": {}},
                ],
                "source": "robot_state",
                "timestep": "control_step",
                "units": {"joint_pos": "rad", "priv": "m/s"},
                "frames": {"joint_pos": "joint", "priv": "body"},
            },
        ]
    }
    student = student_input_contract(task)
    names = [field["name"] for field in student["fields"]]
    assert names == ["joint_pos"]
    assert "priv" not in names


def test_field_layouts_follow_engine_terms_for_star_contact_and_sensors() -> None:
    fields = [
        {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["*"]}},
        {"name": "qd", "component_type": "joint_vel", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "omega", "component_type": "base_ang_vel", "params": {"body_name": "base"}},
        {"name": "touch", "component_type": "contact", "params": {"body_names": ["*"]}},
        {"name": "sensors", "component_type": "sensor_reading", "params": {"sensor_names": ["*"]}},
        {"name": "elbow", "component_type": "joint_pos", "params": {"joint_names": ["elbow"]}},
    ]
    contract = {
        "contract_id": "student",
        "role": "student",
        "policy_id": "student",
        "fields": fields,
        "source": "robot_state",
        "timestep": "control_step",
        "declared_dimension": 16,
    }
    layouts = field_layouts_from_terms(
        [contract],
        {"actor": ["q", "qd", "omega", "touch", "sensors", "elbow"]},
        {"actor": [(2,), (2,), (3,), (3,), (5,), (1,)]},
    )
    assert layouts["actor"] == [
        ("q", 2),
        ("qd", 2),
        ("omega", 3),
        ("touch", 3),
        ("sensors", 5),
        ("elbow", 1),
    ]
    values = [
        10.0, 20.0,
        0.1, 0.2,
        0.0, 0.0, -1.0,
        1.0, 0.0, 1.0,
        2.0, 3.0, 4.0, 5.0, 6.0,
        0.75,
    ]
    sample = split_vector_fields(values, layouts["actor"])
    assert sample["q"] == [10.0, 20.0]
    assert sample["qd"] == [0.1, 0.2]
    assert sample["omega"] == [0.0, 0.0, -1.0]
    assert sample["touch"] == [1.0, 0.0, 1.0]
    assert sample["sensors"] == [2.0, 3.0, 4.0, 5.0, 6.0]
    assert sample["elbow"] == 0.75

    task = {"observation_contracts": [contract]}
    scalar_rules = {
        "experts": [
            {
                "expert_id": "scalar_teacher",
                "priority": 1,
                "observation_contract_id": "student",
                "selection": {"type": "threshold", "field": "elbow", "op": "lt", "value": 10.0},
                "mask": {"type": "range", "field": "elbow", "min": -10.0, "max": 10.0},
            }
        ],
        "no_match_policy": {"strategy": "none"},
    }
    executed = execute_expert_rules(scalar_rules, [{"student": sample}], task)
    assert executed["selections"] == ["scalar_teacher"]
    assert executed["masks"]["scalar_teacher"] == [True]

    vector_rules = {
        "experts": [
            {
                "expert_id": "vector_teacher",
                "priority": 1,
                "observation_contract_id": "student",
                "selection": {"type": "threshold", "field": "q", "op": "lt", "value": 100.0},
            }
        ],
        "no_match_policy": {"strategy": "none"},
    }
    with pytest.raises(SpecRejected) as excinfo:
        execute_expert_rules(vector_rules, [{"student": sample}], task)
    assert excinfo.value.code == "EXPERT_RULE_NON_SCALAR"


def test_field_layout_rejects_contract_dimension_mismatch() -> None:
    contract = {
        "contract_id": "student",
        "role": "student",
        "policy_id": "student",
        "fields": [{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["*"]}}],
        "source": "robot_state",
        "timestep": "control_step",
        "declared_dimension": 1,
    }
    with pytest.raises(SpecRejected) as excinfo:
        field_layouts_from_terms(
            [contract],
            {"actor": ["q"]},
            {"actor": [(2,)]},
        )
    assert excinfo.value.code == "OBS_MAPPING_INCOMPATIBLE"


def test_teacher_normalization_uses_artifact_stats_and_rejects_invalid_dimensions() -> None:
    stats = resolve_teacher_normalization(
        {"mode": "independent", "mean": [0.1, 0.2], "std": [2.0, 4.0], "count": 5}
    )
    assert stats == TeacherNormalizationStats(mean=[0.1, 0.2], std=[2.0, 4.0], eps=0.0)
    with_eps = resolve_teacher_normalization(
        {"mode": "independent", "mean": [0.1, 0.2], "std": [2.0, 4.0], "count": 5, "eps": 0.01}
    )
    assert with_eps == TeacherNormalizationStats(mean=[0.1, 0.2], std=[2.0, 4.0], eps=0.01)
    other = resolve_teacher_normalization(
        {"mode": "independent", "mean": [5.0, 6.0], "std": [1.0, 1.0], "count": 5}
    )
    assert other != stats
    assert resolve_teacher_normalization({"mode": "none"}) is None
    with pytest.raises(SpecRejected) as excinfo:
        resolve_teacher_normalization({"mode": "independent", "mean": [0.1], "std": [1.0, 1.0]})
    assert excinfo.value.code == "OBS_MAPPING_INCOMPATIBLE"
    for bad_eps in (-0.01, float("nan"), float("inf"), True):
        for payload in (
            {"mode": "independent", "mean": [0.1], "std": [1.0], "eps": bad_eps},
            {"mode": "none", "eps": bad_eps},
        ):
            with pytest.raises(SpecRejected) as eps_exc:
                resolve_teacher_normalization(payload)
            assert eps_exc.value.code == "OBS_MAPPING_INCOMPATIBLE"


def test_apply_teacher_normalization_eps_denominator() -> None:
    torch = pytest.importorskip("torch")
    from orbit_engine_mjlab.distillation import _apply_teacher_normalization

    obs = torch.tensor([[2.0, 4.0]])
    legacy = TeacherNormalizationStats(mean=[0.0, 0.0], std=[1.0, 2.0])
    torch.testing.assert_close(
        _apply_teacher_normalization(obs, legacy), torch.tensor([[2.0, 2.0]])
    )
    with_eps = TeacherNormalizationStats(mean=[0.0, 0.0], std=[1.0, 2.0], eps=0.01)
    torch.testing.assert_close(
        _apply_teacher_normalization(obs, with_eps),
        torch.tensor([[2.0 / 1.01, 4.0 / 2.01]]),
    )


def test_distillation_config_rejects_nonfinite_and_nonpositive_terms() -> None:
    for hparams in (
        {"distill_coef": float("nan"), "bc_coef": 1.0},
        {"distill_coef": float("inf"), "bc_coef": 1.0},
        {"distill_coef": -0.1, "bc_coef": 1.0},
        {"distill_coef": 0.0, "bc_coef": 0.0},
        {"distill_coef": True, "bc_coef": 1.0},
    ):
        with pytest.raises(SpecRejected) as excinfo:
            validate_distillation_config(
                {"id": "distill_bad", "algorithm": "distillation", "hyperparameters": hparams}
            )
        assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"


def test_student_ppo_algorithm_keeps_network_and_drops_distill_keys() -> None:
    resolved = validate_distillation_config(
        {
            "id": "distillation_default",
            "algorithm": "distillation",
            "hyperparameters": {
                "learning_rate": 1e-4,
                "actor_hidden_dims": [32, 32],
                "distill_coef": 0.5,
                "bc_coef": 0.25,
            },
        }
    )
    student = student_ppo_algorithm(resolved)
    assert student["algorithm"] == "rsl_rl_ppo"
    assert student["hyperparameters"]["actor_hidden_dims"] == [32, 32]
    assert "distill_coef" not in student["hyperparameters"]
    assert "bc_coef" not in student["hyperparameters"]


def test_cpu_distillation_modules_do_not_import_gpu_libraries() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else str(src_dir)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, orbit_engine_mjlab.distillation_config, "
                "orbit_engine_mjlab.distillation_loss, "
                "orbit_engine_mjlab.algorithms.distillation; "
                "assert not ({'mjlab', 'torch', 'warp', 'rsl_rl'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


def test_load_smoke_spec_keeps_distillation_coefficients(tmp_path: Path) -> None:
    from test_smoke_spec import _write_spec

    spec_path = _write_spec(
        tmp_path,
        algorithm={
            "id": "distillation_default",
            "algorithm": "distillation",
            "hyperparameters": {"learning_rate": 3e-4, "distill_coef": 1.0, "bc_coef": 0.5},
        },
    )
    loaded = load_smoke_spec(spec_path)
    assert loaded.algorithm is not None
    assert loaded.algorithm["algorithm"] == "distillation"
    assert loaded.algorithm["hyperparameters"]["distill_coef"] == 1.0
    assert loaded.algorithm["hyperparameters"]["bc_coef"] == 0.5
