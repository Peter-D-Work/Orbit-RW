"""AlgorithmProfile create/get/list API (ORW-68).

Control-plane only: must never import orbit_engine_mjlab, torch, mjlab, or warp.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import AlgorithmProfile, AuditLog
from orbit_backend.training.capabilities import check_algorithm_profile
from orbit_backend.training.profiles import algorithm_profile_content_sha256

_CASES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "algorithm_profile_cases.json").read_text(
        encoding="utf-8"
    )
)

PPO_BODY = {
    "id": "ppo_orw68",
    "algorithm": "rsl_rl_ppo",
    "hyperparameters": {"learning_rate": 1.5e-4, "num_steps_per_env": 32, "clip_param": 0.15},
}


def test_backend_algorithm_profile_validator_matches_shared_fixture() -> None:
    for case in _CASES:
        rejection = check_algorithm_profile(case["payload"])
        if case["valid"]:
            assert rejection is None, case["id"]
        else:
            assert rejection is not None, case["id"]
            assert rejection.code == case["code"], case["id"]
            assert rejection.target == case["target"], case["id"]


def test_create_get_list_roundtrip_with_version_hash_and_audit(client) -> None:  # type: ignore[no-untyped-def]
    created = client.post(
        "/api/v1/algorithm-profiles",
        headers={"X-Orbit-Actor": "cli"},
        json=PPO_BODY,
    )
    assert created.status_code == 201, created.text
    body = created.json()
    expected_hash = algorithm_profile_content_sha256(
        PPO_BODY["algorithm"], PPO_BODY["hyperparameters"]
    )
    assert body["id"] == "ppo_orw68"
    assert body["algorithm"] == "rsl_rl_ppo"
    assert body["version"] == 1
    assert "parent_profile_id" not in body
    assert body["content_sha256"] == expected_hash
    assert body["created_at"]
    assert body["implemented"] is True
    assert body["dry_run"] is False

    fetched = client.get("/api/v1/algorithm-profiles/ppo_orw68")
    assert fetched.status_code == 200, fetched.text
    assert fetched.json()["content_sha256"] == expected_hash
    assert fetched.json()["version"] == 1

    listed = client.get("/api/v1/algorithm-profiles")
    assert listed.status_code == 200
    profile = next(item for item in listed.json()["profiles"] if item["id"] == "ppo_orw68")
    assert profile["content_sha256"] == expected_hash
    assert profile["version"] == 1
    assert profile["implemented"] is True

    with session_scope(client.app.state.session_factory) as session:
        audits = Repository(session, AuditLog).find(tool="create_algorithm_profile")
        assert len(audits) == 1
        assert audits[0].actor == "cli"
        assert audits[0].status == "ok"
        assert audits[0].diff_summary["profile_id"] == "ppo_orw68"
        assert audits[0].diff_summary["content_sha256"] == expected_hash


def test_create_is_idempotent_for_same_content_and_conflicts_on_change(client) -> None:  # type: ignore[no-untyped-def]
    first = client.post("/api/v1/algorithm-profiles", json=PPO_BODY)
    assert first.status_code == 201, first.text
    repeat = client.post("/api/v1/algorithm-profiles", json=PPO_BODY)
    assert repeat.status_code == 200, repeat.text
    assert repeat.json()["content_sha256"] == first.json()["content_sha256"]
    assert repeat.json()["created_at"] == first.json()["created_at"]

    changed = {**PPO_BODY, "hyperparameters": {**PPO_BODY["hyperparameters"], "clip_param": 0.2}}
    conflict = client.post("/api/v1/algorithm-profiles", json=changed)
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()["error"]["code"] == "ALGORITHM_PROFILE_CONFLICT"

    with session_scope(client.app.state.session_factory) as session:
        assert len(Repository(session, AlgorithmProfile).find(id="ppo_orw68")) == 1


def test_parent_profile_creates_new_version_with_lineage(client) -> None:  # type: ignore[no-untyped-def]
    parent = client.post("/api/v1/algorithm-profiles", json=PPO_BODY)
    assert parent.status_code == 201, parent.text
    child = client.post(
        "/api/v1/algorithm-profiles",
        json={
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {**PPO_BODY["hyperparameters"], "learning_rate": 2e-4},
            "parent_profile_id": "ppo_orw68",
        },
    )
    assert child.status_code == 201, child.text
    child_body = child.json()
    assert child_body["id"] == "ppo_orw68_v2"
    assert child_body["version"] == 2
    assert child_body["parent_profile_id"] == "ppo_orw68"
    assert child_body["content_sha256"] != parent.json()["content_sha256"]

    grandchild = client.post(
        "/api/v1/algorithm-profiles",
        json={
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {"learning_rate": 2.5e-4},
            "parent_profile_id": child_body["id"],
        },
    )
    assert grandchild.status_code == 201, grandchild.text
    assert grandchild.json()["id"] == "ppo_orw68_v2_v3"
    assert grandchild.json()["version"] == 3

    mismatch = client.post(
        "/api/v1/algorithm-profiles",
        json={
            "algorithm": "distillation",
            "hyperparameters": {"distill_coef": 1.0, "bc_coef": 1.0},
            "parent_profile_id": "ppo_orw68",
        },
    )
    assert mismatch.status_code == 400, mismatch.text
    assert mismatch.json()["error"]["code"] == "ALGORITHM_PROFILE_INVALID"


def test_invalid_profiles_are_rejected_and_dry_run_does_not_persist(client) -> None:  # type: ignore[no-untyped-def]
    bad = client.post(
        "/api/v1/algorithm-profiles",
        json={
            "id": "ppo_bad_orw68",
            "algorithm": "rsl_rl_ppo",
            "hyperparameters": {"num_mini_batches": 4},
        },
    )
    assert bad.status_code == 400, bad.text
    error = bad.json()["error"]
    assert error["code"] == "ALGORITHM_PROFILE_INVALID"
    assert "algorithm.hyperparameters.num_mini_batches" in error["message"]

    bad_id = client.post(
        "/api/v1/algorithm-profiles",
        json={"id": "Upper Case", "algorithm": "rsl_rl_ppo", "hyperparameters": {}},
    )
    assert bad_id.status_code == 422

    extra = client.post(
        "/api/v1/algorithm-profiles",
        json={**PPO_BODY, "id": "ppo_extra_orw68", "unexpected": True},
    )
    assert extra.status_code == 422

    dry = client.post(
        "/api/v1/algorithm-profiles",
        json={**PPO_BODY, "id": "ppo_dry_orw68", "dry_run": True},
    )
    assert dry.status_code == 201, dry.text
    assert dry.json()["dry_run"] is True
    assert dry.json()["content_sha256"] == algorithm_profile_content_sha256(
        PPO_BODY["algorithm"], PPO_BODY["hyperparameters"]
    )
    missing = client.get("/api/v1/algorithm-profiles/ppo_dry_orw68")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "ALGORITHM_PROFILE_NOT_FOUND"

    auto = client.post(
        "/api/v1/algorithm-profiles",
        json={"algorithm": "rsl_rl_ppo", "hyperparameters": {"learning_rate": 1e-4}},
    )
    assert auto.status_code == 201, auto.text
    assert auto.json()["id"].startswith("alg_")
    assert auto.json()["version"] == 1


def test_legacy_profile_omits_unset_metadata_and_created_profile_records_it(client) -> None:  # type: ignore[no-untyped-def]
    legacy = client.get("/api/v1/algorithm-profiles/ppo_default")
    assert legacy.status_code == 200, legacy.text
    body = legacy.json()
    assert body["id"] == "ppo_default"
    assert body["version"] == 1
    assert body["content_sha256"] == algorithm_profile_content_sha256(
        body["algorithm"], body["hyperparameters"]
    )
    assert body["created_at"]
    assert "parent_profile_id" not in body

    created = client.post("/api/v1/algorithm-profiles", json={**PPO_BODY, "id": "ppo_meta_orw68"})
    assert created.status_code == 201, created.text
    with session_scope(client.app.state.session_factory) as session:
        stored = Repository(session, AlgorithmProfile).get("ppo_meta_orw68")
        assert stored is not None
        dumped = stored.model_dump(mode="json")
        assert dumped["version"] == 1
        assert dumped["content_sha256"] == created.json()["content_sha256"]
        # Unset optional fields must be omitted (no null leakage).
        assert all(value is not None for value in dumped.values())
        assert "parent_profile_id" not in dumped


def test_profile_payload_with_metadata_is_accepted_by_training_preflight() -> None:
    payload: dict[str, Any] = {
        "id": "ppo_meta",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {"learning_rate": 1e-4},
        "version": 1,
        "content_sha256": "b" * 64,
    }
    assert check_algorithm_profile(payload) is None
