"""Control-plane validation of per-expert balancing and the decoupled distill optimizer (PET-153).

Must never import torch, mjlab, warp, or orbit_engine_mjlab. The shared boundary
fixture is also consumed by engine-mjlab/tests/test_distillation_balancing.py,
so both validators must accept and reject exactly the same cases.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.training.algorithms import DISTILLATION_HYPERPARAMETER_KEYS
from orbit_backend.training.capabilities import (
    check_algorithm_profile,
    check_distillation_expert_weight_ids,
)
from test_distillation import _rules, _seed_distillation, _start

_CASES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "distillation_balancing_cases.json").read_text(encoding="utf-8")
)
_BASE = {"distill_coef": 1.0, "bc_coef": 1.0}


def _verdict(hyperparameters: dict[str, Any], experts: list[str]) -> str | None:
    payload = {"algorithm": "distillation", "hyperparameters": {**_BASE, **hyperparameters}}
    rejection = check_algorithm_profile(payload)
    if rejection is None:
        rejection = check_distillation_expert_weight_ids(payload["hyperparameters"], experts)
    return None if rejection is None else rejection.target


@pytest.mark.parametrize("case", _CASES, ids=[c["id"] for c in _CASES])
def test_boundary_cases_match_shared_expectation(case) -> None:
    target = _verdict(case["hyperparameters"], case["experts"])
    if case["valid"]:
        assert target is None
    else:
        assert target is not None and target.startswith("algorithm.hyperparameters.")


def test_fixture_covers_every_new_key_and_both_outcomes() -> None:
    assert {c["valid"] for c in _CASES} == {True, False}
    for key in ("expert_weights", "sample_balancing", "distill_optimizer"):
        assert any(key in c["hyperparameters"] for c in _CASES if c["valid"])
        assert any(key in c["hyperparameters"] for c in _CASES if not c["valid"])


def test_new_keys_are_distillation_only() -> None:
    for key in ("expert_weights", "sample_balancing", "distill_optimizer"):
        assert key in DISTILLATION_HYPERPARAMETER_KEYS
        rejection = check_algorithm_profile({"algorithm": "rsl_rl_ppo", "hyperparameters": {key: {}}})
        assert rejection is not None and rejection.code == "UNSUPPORTED_BY_ENGINE"


def test_validators_do_not_import_gpu_libraries() -> None:
    assert not ({"torch", "mjlab", "warp", "orbit_engine_mjlab"} & set(sys.modules))


_NEW = {
    "expert_weights": {"walk_teacher": {"bc_weight": 1.0}, "recovery_teacher": {"bc_weight": 4.0}},
    "sample_balancing": {"mode": "balanced_oversample", "max_oversample_ratio": 8.0},
    "distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-4, "lr_schedule": "cosine"},
}


def test_new_fields_reach_snapshot_and_smoke_spec_and_unset_fields_are_omitted(client, monkeypatch, tmp_path) -> None:  # type: ignore[no-untyped-def]
    body = lambda ids: {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()}  # noqa: E731
    legacy_ids = _seed_distillation(client)
    legacy_run, started = _start(client, legacy_ids, monkeypatch, body(legacy_ids))
    assert legacy_run["status"] != "failed" and started
    legacy_hparams = legacy_run["spec_snapshot"]["algorithm"]["hyperparameters"]
    assert set(legacy_hparams) == {"distill_coef", "bc_coef", "learning_rate"}
    legacy_smoke = json.loads((Path(legacy_run["spec_snapshot"]["output_dir"]) / "smoke_spec.json").read_text("utf-8"))
    assert set(legacy_smoke["algorithm"]["hyperparameters"]) == set(legacy_hparams)
    assert "null" not in json.dumps(legacy_smoke["algorithm"])

    new_ids = _seed_distillation(client, hyperparameters=_NEW)
    run, started = _start(client, new_ids, monkeypatch, body(new_ids))
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started
    for key, value in _NEW.items():
        assert run["spec_snapshot"]["algorithm"]["hyperparameters"][key] == value
    smoke = json.loads((Path(run["spec_snapshot"]["output_dir"]) / "smoke_spec.json").read_text("utf-8"))
    assert smoke["algorithm"]["hyperparameters"]["distill_optimizer"] == _NEW["distill_optimizer"]


@pytest.mark.parametrize(
    ("hyperparameters", "target"),
    [
        ({"expert_weights": {"missing_expert": {"bc_weight": 1.0}}}, "expert_weights.missing_expert"),
        ({"expert_weights": {"walk_teacher": {"bc_weight": -1.0}}}, "expert_weights.walk_teacher.bc_weight"),
        ({"sample_balancing": {"mode": "bogus"}}, "sample_balancing.mode"),
        ({"distill_optimizer": {"mode": "decoupled"}}, "distill_optimizer.learning_rate"),
    ],
)
def test_invalid_new_fields_reject_before_launch(client, monkeypatch, hyperparameters, target) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client, hyperparameters=hyperparameters)
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()},
    )
    assert run["status"] == "failed"
    error = run["spec_snapshot"]["error"]
    assert error["code"] == "UNSUPPORTED_BY_ENGINE"
    assert error["target"] == f"algorithm.hyperparameters.{target}"
    assert started == []


def test_expert_weights_naming_a_rule_expert_that_is_not_a_selected_teacher_matches_the_engine(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client, hyperparameters={"expert_weights": {"extra_rule_expert": {"bc_weight": 2.0}}})
    rules = _rules()
    rules["experts"].append({**rules["experts"][1], "expert_id": "extra_rule_expert", "priority": 5})
    run, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": rules},
    )
    assert run["status"] == "failed" and started == []
    error = run["spec_snapshot"]["error"]
    # Same code and target as orbit_engine_mjlab.distillation_config.check_distillation_expert_ids.
    assert error["code"] == "UNSUPPORTED_BY_ENGINE"
    assert error["target"] == "algorithm.hyperparameters.expert_weights.extra_rule_expert"
