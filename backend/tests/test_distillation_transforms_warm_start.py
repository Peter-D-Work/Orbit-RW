"""CPU tests: teacher_input_transforms validation and frozen-teacher warm start (ORW-60).

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
"""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import PolicyArtifact
from orbit_backend.tasks.expert_rules import validate_expert_rules
from test_distillation import _rules, _seed_distillation, _start, WEIGHTS_A

NETWORK = {"actor_hidden_dims": [32, 32], "critic_hidden_dims": [32, 32], "activation": "elu"}


def _transform(**overrides: Any) -> dict[str, Any]:
    item = {
        "expert_id": "recovery_teacher",
        "when": {"type": "threshold", "field": "q", "op": "gt", "value": 0.5},
        "fields": ["qd"],
        "op": "zero",
        "stage": "pre_norm",
    }
    item.update(overrides)
    return item


def _rules_with(*transforms: dict[str, Any]) -> dict[str, Any]:
    rules = _rules()
    rules["teacher_input_transforms"] = list(transforms)
    return rules


def _body(ids: dict[str, Any], rules: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": rules, **extra}


# -- teacher_input_transforms ----------------------------------------------------


def test_transforms_flow_into_snapshot_and_smoke_spec_unchanged(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    rules = _rules_with(_transform(), _transform(op="constant", value=0.25, stage="post_norm", fields=["q"]))
    run, started = _start(client, ids, monkeypatch, _body(ids, rules))
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started
    snapshot = run["spec_snapshot"]
    assert snapshot["expert_rule_config"]["teacher_input_transforms"] == rules["teacher_input_transforms"]
    smoke_spec = json.loads((Path(snapshot["output_dir"]) / "smoke_spec.json").read_text(encoding="utf-8"))
    assert smoke_spec["expert_rule_config"]["teacher_input_transforms"] == rules["teacher_input_transforms"]


@pytest.mark.parametrize(
    "overrides, code",
    [
        ({"expert_id": "ghost"}, "EXPERT_RULE_INVALID_CONFIG"),
        ({"fields": ["nope"]}, "EXPERT_RULE_UNKNOWN_FIELD"),
        ({"fields": ["qd"], "expert_id": "walk_teacher"}, "EXPERT_RULE_UNKNOWN_FIELD"),
        ({"fields": []}, "EXPERT_RULE_INVALID_CONFIG"),
        ({"op": "scale"}, "EXPERT_RULE_INVALID_CONFIG"),
        ({"stage": "whenever"}, "EXPERT_RULE_INVALID_CONFIG"),
        ({"op": "constant"}, "EXPERT_RULE_INVALID_CONFIG"),
        ({"value": 1.0}, "EXPERT_RULE_INVALID_CONFIG"),
        ({"bogus": 1}, "EXPERT_RULE_INVALID_CONFIG"),
        ({"when": {"type": "nope"}}, "EXPERT_RULE_INVALID_CONFIG"),
        ({"when": {"type": "threshold", "field": "ghost", "op": "gt", "value": 1}}, "EXPERT_RULE_UNKNOWN_FIELD"),
    ],
)
def test_invalid_transform_rejects_before_launch(client, monkeypatch, overrides, code) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    run, started = _start(client, ids, monkeypatch, _body(ids, _rules_with(_transform(**overrides))))
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == code
    assert started == []


def test_missing_stage_and_non_list_transforms_rejected(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    item = _transform()
    del item["stage"]
    run, _ = _start(client, ids, monkeypatch, _body(ids, _rules_with(item)))
    assert run["spec_snapshot"]["error"]["code"] == "EXPERT_RULE_INVALID_CONFIG"
    rules = _rules()
    rules["teacher_input_transforms"] = {"expert_id": "walk_teacher"}
    run, _ = _start(client, ids, monkeypatch, _body(ids, rules))
    assert run["spec_snapshot"]["error"]["code"] == "EXPERT_RULE_INVALID_CONFIG"


def test_rules_without_transforms_are_untouched_and_omit_the_key(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """PET-115-style config: no transforms, no warm start. Payloads carry no new keys."""
    ids = _seed_distillation(client)
    rules = _rules()
    expected_hash = hashlib.sha256(json.dumps(rules, sort_keys=True).encode()).hexdigest()
    run, started = _start(client, ids, monkeypatch, _body(ids, deepcopy(rules)))
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started
    snapshot = run["spec_snapshot"]
    assert "teacher_input_transforms" not in snapshot["expert_rule_config"]
    assert hashlib.sha256(json.dumps(snapshot["expert_rule_config"], sort_keys=True).encode()).hexdigest() == expected_hash
    assert "warm_start_teacher" not in snapshot
    assert "warm_start_teacher_artifact_id" not in snapshot
    assert snapshot["load_mode"] == "train"
    smoke_spec = json.loads((Path(snapshot["output_dir"]) / "smoke_spec.json").read_text(encoding="utf-8"))
    assert "warm_start_teacher" not in smoke_spec
    assert smoke_spec["load_mode"] == "train"
    assert smoke_spec["expert_rule_config"] == rules


def test_validate_expert_rules_reports_every_transform_problem_as_diagnostic(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    from orbit_backend.domain import TaskRevision

    with session_scope(client.app.state.session_factory) as session:
        task = Repository(session, TaskRevision).get(ids["task_revision_id"])
        assert task is not None
        codes = {
            item.code
            for item in validate_expert_rules(
                _rules_with(_transform(fields=["nope"], op="x", stage="y")), task
            )
        }
        assert {"EXPERT_RULE_UNKNOWN_FIELD", "EXPERT_RULE_INVALID_CONFIG"} <= codes
        assert validate_expert_rules(_rules_with(_transform()), task) == []


# -- frozen teacher warm start ---------------------------------------------------


def _warm_ids(client) -> dict[str, Any]:
    return _seed_distillation(client, hyperparameters={"actor_hidden_dims": [32, 32], "critic_hidden_dims": [32, 32]})


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_teacher_warm_start_copies_weights_and_leaves_source_untouched(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _warm_ids(client)
    store = client.app.state.artifact_store
    with session_scope(client.app.state.session_factory) as session:
        artifact = Repository(session, PolicyArtifact).get(ids["walk_teacher_id"])
        assert artifact is not None
        source = store.resolve(artifact.checkpoint_relative_path)
        source_dir_listing = sorted(p.name for p in source.parent.iterdir())
        source_hash = artifact.file_hash
    before = _sha(source)
    assert before == source_hash
    run, started = _start(
        client, ids, monkeypatch, _body(ids, _rules(), warm_start_teacher_artifact_id=ids["walk_teacher_id"])
    )
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started
    snapshot = run["spec_snapshot"]
    assert snapshot["load_mode"] == "warm_start"
    assert snapshot["warm_start_teacher_artifact_id"] == ids["walk_teacher_id"]
    assert snapshot["warm_start_checkpoint_id"] is None
    warm = snapshot["warm_start_teacher"]
    assert warm["policy_artifact_id"] == ids["walk_teacher_id"]
    output_dir = Path(snapshot["output_dir"])
    copied = Path(warm["checkpoint_path"])
    assert copied.is_relative_to(output_dir / "warm_start_teacher")
    assert copied.read_bytes() == WEIGHTS_A
    smoke_spec = json.loads((output_dir / "smoke_spec.json").read_text(encoding="utf-8"))
    assert smoke_spec["load_mode"] == "warm_start"
    assert smoke_spec["warm_start_checkpoint"] is None
    assert smoke_spec["warm_start_teacher"]["policy_artifact_id"] == ids["walk_teacher_id"]
    assert smoke_spec["warm_start_teacher"]["file_hash"] == source_hash
    assert _sha(source) == before
    assert sorted(p.name for p in source.parent.iterdir()) == source_dir_listing


def test_warm_start_teacher_requires_explicit_opt_in_and_never_loads_via_student_paths(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _warm_ids(client)
    # Using a teacher's checkpoint as a student warm start is still refused.
    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json=_body(ids, _rules(), warm_start_checkpoint_id=ids["walk_checkpoint_id"]),
    )
    assert resp.status_code == 409
    # Both sources at once.
    run, started = _start(
        client, ids, monkeypatch,
        _body(ids, _rules(), warm_start_teacher_artifact_id=ids["walk_teacher_id"], warm_start_checkpoint_id=ids["walk_checkpoint_id"]),
    )
    assert run["status"] == "failed" and run["spec_snapshot"]["error"]["code"] == "INVALID_CHECKPOINT"
    assert started == []
    # Combined with resume.
    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json=_body(ids, _rules(), warm_start_teacher_artifact_id=ids["walk_teacher_id"], resume_checkpoint_id=ids["walk_checkpoint_id"]),
    )
    assert resp.status_code == 400, resp.text


def test_warm_start_teacher_rejections(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _warm_ids(client)

    def attempt(artifact_id: str) -> dict[str, Any]:
        run, started = _start(client, ids, monkeypatch, _body(ids, _rules(), warm_start_teacher_artifact_id=artifact_id))
        assert run["status"] == "failed"
        assert started == []
        return run["spec_snapshot"]["error"]

    assert attempt("par_missing")["code"] == "TEACHER_NOT_FOUND"

    # Observation dimension mismatch: the recovery teacher reads 2 values, the student 1.
    assert attempt(ids["recovery_teacher_id"])["code"] == "WARM_START_TEACHER_INCOMPATIBLE"

    def mutate(**changes: Any) -> None:
        with session_scope(client.app.state.session_factory) as session:
            Repository(session, PolicyArtifact).update(ids["walk_teacher_id"], **changes)

    mutate(network_architecture={**NETWORK, "actor_hidden_dims": [64, 64]})
    error = attempt(ids["walk_teacher_id"])
    assert error["code"] == "WARM_START_TEACHER_INCOMPATIBLE" and "network" in error["message"]
    mutate(network_architecture=NETWORK, action_contract={"policy_id": "walk_teacher", "dimension": 3, "semantic": "joint_position"})
    assert attempt(ids["walk_teacher_id"])["code"] in {"WARM_START_TEACHER_INCOMPATIBLE", "ACTION_CONTRACT_MISMATCH"}
    mutate(action_contract={"policy_id": "walk_teacher", "dimension": 1, "semantic": "joint_position", "joint_actuator_mapping": [{"joint": "hip", "actuator": "hip_motor"}]}, frozen=False)
    assert attempt(ids["walk_teacher_id"])["code"] == "TEACHER_NOT_FROZEN"
    mutate(frozen=True, file_hash="0" * 64)
    assert attempt(ids["walk_teacher_id"])["code"] in {"TEACHER_HASH_MISMATCH"}


def test_warm_start_teacher_is_distillation_only(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from orbit_backend.domain import AlgorithmProfile
    from test_ppo_profile import _seed_experiment

    ppo = _seed_experiment(
        client,
        algorithm_profile=AlgorithmProfile(id="ppo_warm_teacher", algorithm="rsl_rl_ppo", hyperparameters={"learning_rate": 3e-4}),
    )
    run, started = _start(
        client, ppo, monkeypatch, {"kind": "smoke", "created_by": "gui", "warm_start_teacher_artifact_id": "par_x"}
    )
    assert run["status"] == "failed"
    assert run["spec_snapshot"]["error"]["code"] == "UNSUPPORTED_BY_ENGINE"
    assert started == []


def test_padded_ids_and_out_of_range_priority_rejected_in_preflight(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    variants = []
    padded = _rules()
    padded["experts"][0]["expert_id"] = " walk_teacher "
    variants.append(padded)
    fallback = _rules()
    fallback["no_match_policy"] = {"strategy": "fallback", "fallback_expert_id": " walk_teacher "}
    variants.append(fallback)
    variants.append(_rules_with(_transform(expert_id=" recovery_teacher ")))
    huge = _rules()
    huge["experts"][0]["priority"] = 2**63
    variants.append(huge)
    for rules in variants:
        run, started = _start(client, ids, monkeypatch, _body(ids, rules))
        assert run["status"] == "failed", rules
        assert run["spec_snapshot"]["error"]["code"] == "EXPERT_RULE_INVALID_CONFIG"
        assert started == []


def test_post_norm_for_none_mode_teacher_is_left_to_the_engine(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The control plane cannot see checkpoint keys, so it must not reject post_norm on mode none."""
    ids = _seed_distillation(client)
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, PolicyArtifact).update(
            ids["recovery_teacher_id"], normalization={"mode": "none", "mean": [], "std": [], "count": 0}
        )
    for stage in ("post_norm", "pre_norm"):
        run, started = _start(client, ids, monkeypatch, _body(ids, _rules_with(_transform(stage=stage))))
        assert run["status"] != "failed", run["spec_snapshot"]
        assert started


def test_warm_start_with_student_obs_normalization_and_independent_teacher_passes_preflight(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Engine strips obs_normalizer.* for externally normalized teachers, so this pairing is valid."""
    ids = _seed_distillation(
        client, hyperparameters={"actor_hidden_dims": [32, 32], "critic_hidden_dims": [32, 32], "obs_normalization": True}
    )
    run, started = _start(client, ids, monkeypatch, _body(ids, _rules(), warm_start_teacher_artifact_id=ids["walk_teacher_id"]))
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started


def test_warm_start_teacher_rejects_action_transform_mismatch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """PET-204: clip / runtime scale range / hardware limits are not silently ignored."""
    ids = _warm_ids(client)
    base_action = {
        "policy_id": "walk_teacher",
        "dimension": 1,
        "semantic": "joint_position",
        "joint_actuator_mapping": [{"joint": "hip", "actuator": "hip_motor"}],
    }

    def attempt() -> dict[str, Any]:
        run, started = _start(
            client, ids, monkeypatch, _body(ids, _rules(), warm_start_teacher_artifact_id=ids["walk_teacher_id"])
        )
        assert run["status"] == "failed"
        assert started == []
        return run["spec_snapshot"]["error"]

    for field, value in (
        ("runtime_scale_range", [0.88, 1.02]),
        ("joint_target_limits", {"hip": [-0.5, 0.5]}),
        ("action_clip", {".*": [-1.0, 1.0]}),
    ):
        with session_scope(client.app.state.session_factory) as session:
            Repository(session, PolicyArtifact).update(
                ids["walk_teacher_id"], action_contract={**base_action, field: value}
            )
        error = attempt()
        assert error["code"] in {"WARM_START_TEACHER_INCOMPATIBLE", "ACTION_CONTRACT_MISMATCH"}
        assert field in error["message"]
