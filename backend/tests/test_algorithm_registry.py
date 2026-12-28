"""CPU tests for the Algorithm Registry and adapter rejection paths (PET-109).

Must never import ``orbit_engine_mjlab``, ``torch``, ``mjlab``, or ``warp``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from orbit_backend.domain import AlgorithmProfile
from orbit_backend.training.algorithms import (
    DISTILLATION_ALGORITHM_KIND,
    PPO_ALGORITHM_KIND,
    REGISTERED_ALGORITHM_KINDS,
    list_registered_algorithms,
)
from orbit_backend.training.capabilities import check_algorithm_profile
from test_ppo_profile import _seed_experiment


def test_registry_lists_ppo_and_distillation() -> None:
    kinds = {item["algorithm"] for item in list_registered_algorithms()}
    assert kinds == {PPO_ALGORITHM_KIND, DISTILLATION_ALGORITHM_KIND}
    assert REGISTERED_ALGORITHM_KINDS == kinds
    ppo = next(item for item in list_registered_algorithms() if item["algorithm"] == PPO_ALGORITHM_KIND)
    distill = next(
        item for item in list_registered_algorithms() if item["algorithm"] == DISTILLATION_ALGORITHM_KIND
    )
    assert ppo["implemented"] is True
    assert distill["implemented"] is True
    assert "learning_rate" in ppo["hyperparameter_keys"]
    for key in (
        "num_learning_epochs",
        "entropy_coef",
        "gamma",
        "lam",
        "value_loss_coef",
        "use_clipped_value_loss",
        "max_grad_norm",
        "desired_kl",
        "schedule",
        "init_std",
    ):
        assert key in ppo["hyperparameter_keys"]
        assert key not in distill["hyperparameter_keys"]
    assert "distill_coef" in distill["hyperparameter_keys"]
    assert "teacher" in distill["observation_roles"]


def test_ppo_profile_still_passes_existing_validation() -> None:
    assert (
        check_algorithm_profile(
            {
                "id": "ppo_default",
                "algorithm": "rsl_rl_ppo",
                "hyperparameters": {
                    "learning_rate": 3e-4,
                    "num_steps_per_env": 24,
                    "clip_param": 0.2,
                },
            }
        )
        is None
    )


def test_unknown_algorithm_is_rejected() -> None:
    rejection = check_algorithm_profile(
        {"id": "sac_1", "algorithm": "sac", "hyperparameters": {}}
    )
    assert rejection is not None
    assert rejection.code == "UNSUPPORTED_BY_ENGINE"
    assert rejection.target == "algorithm.algorithm"


def test_distillation_profile_is_implemented() -> None:
    rejection = check_algorithm_profile(
        {
            "id": "distill_1",
            "algorithm": "distillation",
            "hyperparameters": {"distill_coef": 0.5, "bc_coef": 0.1},
        }
    )
    assert rejection is None


def test_distillation_coefficients_must_include_a_positive_term() -> None:
    rejection = check_algorithm_profile(
        {
            "id": "distill_1",
            "algorithm": "distillation",
            "hyperparameters": {"distill_coef": 0.0, "bc_coef": 0.0},
        }
    )
    assert rejection is not None
    assert rejection.code == "UNSUPPORTED_BY_ENGINE"


def test_unknown_algorithm_rejected_before_engine_launch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(
        client,
        algorithm_profile=AlgorithmProfile(
            id="sac_profile",
            algorithm="sac",
            hyperparameters={},
        ),
    )
    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )
    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": "smoke", "created_by": "gui"},
    )
    assert resp.status_code == 201, resp.text
    run = resp.json()
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "UNSUPPORTED_BY_ENGINE"
    assert run["spec_snapshot"]["algorithm"]["algorithm"] == "sac"
    assert started == []


def test_distillation_rejected_before_engine_launch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(
        client,
        algorithm_profile=AlgorithmProfile(
            id="distill_profile",
            algorithm="distillation",
            hyperparameters={"distill_coef": 1.0},
        ),
    )
    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )
    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": "smoke", "created_by": "gui"},
    )
    assert resp.status_code == 201, resp.text
    run = resp.json()
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "DISTILLATION_TEACHERS_REQUIRED"
    assert started == []
    result_path = Path(run["spec_snapshot"]["output_dir"]) / "result.json"
    disk = json.loads(result_path.read_text(encoding="utf-8"))
    assert disk["error"]["code"] == "DISTILLATION_TEACHERS_REQUIRED"


def test_algorithm_profiles_rest_exposes_algorithm_kind(client) -> None:  # type: ignore[no-untyped-def]
    resp = client.get("/api/v1/algorithm-profiles")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "rsl_rl_ppo" in body["algorithm"]
    assert "distillation" in body["algorithm"]
    default = next(item for item in body["profiles"] if item["id"] == "ppo_default")
    assert default["algorithm"] == "rsl_rl_ppo"


def test_create_experiment_accepts_shared_algorithm_field(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(client)
    mismatch = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "mismatch",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "algorithm_profile_id": "ppo_default",
            "algorithm": "distillation",
        },
    )
    assert mismatch.status_code == 400, mismatch.text

    listed = client.get(f"/api/v1/projects/{ids['project_id']}/experiments")
    assert listed.status_code == 200
    created = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "ppo-kind",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "algorithm_profile_id": "ppo_default",
            "algorithm": "rsl_rl_ppo",
        },
    )
    assert created.status_code == 201, created.text
    assert created.json()["algorithm_profile_id"] == "ppo_default"


def test_training_service_does_not_compute_algorithm_losses() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "orbit_backend" / "training"
    banned = ("clip_param", "entropy_coef", "distill_coef", "surrogate", "ppo_loss")
    for path in (root / "service.py", root / "orchestrator.py"):
        text = path.read_text(encoding="utf-8")
        for token in banned:
            assert token not in text, f"{path.name} must not contain {token}"
