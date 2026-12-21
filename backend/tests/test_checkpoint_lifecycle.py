"""CPU tests for Resume / Warm Start entry points and teacher rejection."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import ExperimentRun
from test_training_api import _install_fake_worker, _seed_model_and_task

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")


def _wait_status(client, run_id: str, wanted: str, attempts: int = 120) -> dict:  # type: ignore[no-untyped-def]
    body: dict = {}
    for _ in range(attempts):
        body = client.get(f"/api/v1/runs/{run_id}").json()
        if body["status"] == wanted:
            return body
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} stayed {body.get('status')} instead of {wanted}")


def _complete_smoke_and_train(client, settings, tmp_path: Path):  # type: ignore[no-untyped-def]
    ids = _seed_model_and_task(client, settings.workspace)
    exp = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "lifecycle",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "num_envs": 8,
            "max_iterations": 10,
        },
    ).json()
    original = _install_fake_worker(tmp_path, hold=False)
    smoke = client.post(f"/api/v1/experiments/{exp['id']}/runs", json={"kind": "smoke"}).json()
    _wait_status(client, smoke["id"], "completed")
    _install_fake_worker(tmp_path, hold=True)
    train = client.post(f"/api/v1/experiments/{exp['id']}/runs", json={"kind": "train"}).json()
    for _ in range(120):
        metrics = client.get(f"/api/v1/runs/{train['id']}/metrics").json()
        if metrics["checkpoints"]:
            break
        time.sleep(0.05)
    client.post(f"/api/v1/runs/{train['id']}/stop")
    _wait_status(client, train["id"], "stopped")
    ckpt = client.get(f"/api/v1/runs/{train['id']}/checkpoints").json()[0]
    return ids, exp, train, ckpt, original


def test_resume_and_warm_start_are_distinct_api_entries(client, settings, tmp_path):  # type: ignore[no-untyped-def]
    from orbit_backend.training import service as training_service

    ids, exp, train, ckpt, original = _complete_smoke_and_train(client, settings, tmp_path)
    try:
        both = client.post(
            f"/api/v1/experiments/{exp['id']}/runs",
            json={
                "kind": "train",
                "resume_checkpoint_id": ckpt["id"],
                "warm_start_checkpoint_id": ckpt["id"],
            },
        )
        assert both.status_code == 400

        _install_fake_worker(tmp_path, hold=False)
        resumed = client.post(
            f"/api/v1/experiments/{exp['id']}/runs",
            json={"kind": "train", "resume_checkpoint_id": ckpt["id"], "parent_run_id": train["id"]},
        )
        assert resumed.status_code == 201, resumed.text
        resume_body = resumed.json()
        assert resume_body["resume_checkpoint_id"] == ckpt["id"]
        assert resume_body["spec_snapshot"]["load_mode"] == "resume"
        _wait_status(client, resume_body["id"], "completed")
        resume_spec = Path(resume_body["spec_snapshot"]["output_dir"]) / "smoke_spec.json"
        resume_payload = __import__("json").loads(resume_spec.read_text(encoding="utf-8"))
        assert resume_payload["load_mode"] == "resume"
        assert resume_payload["resume_checkpoint"]
        assert resume_payload["warm_start_checkpoint"] is None

        warmed = client.post(
            f"/api/v1/experiments/{exp['id']}/runs",
            json={"kind": "train", "warm_start_checkpoint_id": ckpt["id"]},
        )
        assert warmed.status_code == 201, warmed.text
        warm_body = warmed.json()
        assert warm_body["resume_checkpoint_id"] is None
        assert warm_body["spec_snapshot"]["load_mode"] == "warm_start"
        assert warm_body["spec_snapshot"]["warm_start_checkpoint_id"] == ckpt["id"]
        _wait_status(client, warm_body["id"], "completed")
        warm_spec = Path(warm_body["spec_snapshot"]["output_dir"]) / "smoke_spec.json"
        warm_payload = __import__("json").loads(warm_spec.read_text(encoding="utf-8"))
        assert warm_payload["load_mode"] == "warm_start"
        assert warm_payload["warm_start_checkpoint"]
        assert warm_payload["resume_checkpoint"] is None
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]


def test_resume_rejects_teacher_marked_checkpoint(client, settings, tmp_path):  # type: ignore[no-untyped-def]
    from orbit_backend.training import service as training_service

    _ids, exp, train, ckpt, original = _complete_smoke_and_train(client, settings, tmp_path)
    try:
        imported = client.post(
            "/api/v1/teachers/import",
            json={
                "checkpoint_id": ckpt["id"],
                "observation_contract": {
                    "contract_id": "teacher_obs",
                    "role": "teacher",
                    "policy_id": "teacher",
                    "fields": [{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}],
                    "source": "robot_state",
                    "timestep": "control_step",
                    "units": {"q": "rad"},
                    "frames": {"q": "joint"},
                    "declared_dimension": 1,
                    "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
                },
                "action_contract": {
                    "policy_id": "teacher",
                    "dimension": 1,
                    "semantic": "joint_position",
                    "joint_actuator_mapping": [{"joint": "hip", "actuator": "hip_motor"}],
                },
                "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
                "network_architecture": {"actor_hidden_dims": [64, 64], "activation": "elu"},
            },
        )
        assert imported.status_code == 201, imported.text
        assert imported.json()["frozen"] is True
        assert imported.json()["role"] == "teacher"

        _install_fake_worker(tmp_path, hold=False)
        rejected = client.post(
            f"/api/v1/experiments/{exp['id']}/runs",
            json={"kind": "train", "resume_checkpoint_id": ckpt["id"], "parent_run_id": train["id"]},
        )
        assert rejected.status_code == 409
        warm_rejected = client.post(
            f"/api/v1/experiments/{exp['id']}/runs",
            json={"kind": "train", "warm_start_checkpoint_id": ckpt["id"]},
        )
        assert warm_rejected.status_code == 409
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]


def test_resume_still_rejects_incompatible_snapshot_dims_network_and_digest(client, settings, tmp_path):  # type: ignore[no-untyped-def]
    from orbit_backend.training import service as training_service

    ids, exp, train, ckpt, original = _complete_smoke_and_train(client, settings, tmp_path)
    factory = client.app.state.session_factory
    try:
        with session_scope(factory) as session:
            run = Repository(session, ExperimentRun).get(train["id"])
            assert run is not None
            snapshot = dict(run.spec_snapshot)
            snapshot["task_revision"] = {**snapshot["task_revision"], "content_sha256": "d" * 64}
            snapshot["observation_dim"] = int(snapshot.get("observation_dim") or 1) + 3
            algorithm = dict(snapshot["algorithm"])
            hyperparameters = dict(algorithm.get("hyperparameters") or {})
            hyperparameters["actor_hidden_dims"] = [256, 256]
            algorithm["hyperparameters"] = hyperparameters
            snapshot["algorithm"] = algorithm
            Repository(session, ExperimentRun).update(train["id"], spec_snapshot=snapshot)

        _install_fake_worker(tmp_path, hold=False)
        endpoint = f"/api/v1/experiments/{exp['id']}/runs"
        payload = {"kind": "train", "resume_checkpoint_id": ckpt["id"], "parent_run_id": train["id"]}
        assert client.post(endpoint, json=payload).status_code == 409

        artifact = next((settings.workspace / "artifacts").rglob(f"{train['id']}/checkpoints/model_7.pt"))
        artifact.write_bytes(b"tampered")
        assert client.post(endpoint, json=payload).status_code == 409
        _ = ids
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]
