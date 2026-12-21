"""CPU tests for frozen teacher Policy Artifact registry (PET-111)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Artifact, Checkpoint, ExperimentRun
from orbit_backend.teachers.errors import FrozenTeacherError
from orbit_backend.teachers.service import TeacherRegistryService
from test_training_api import _seed_model_and_task

WEIGHTS = b"orbit-teacher-checkpoint-v1"


def _obs(policy_id: str, dim: int, mean: float) -> dict:
    return {
        "contract_id": f"{policy_id}_obs",
        "role": "teacher" if policy_id != "student" else "student",
        "policy_id": policy_id,
        "fields": [{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}],
        "source": "robot_state",
        "timestep": "control_step",
        "units": {"q": "rad"},
        "frames": {"q": "joint"},
        "declared_dimension": dim,
        "normalization": {
            "mode": "independent",
            "mean": [mean] * dim,
            "std": [1.0] * dim,
            "count": 8,
        },
    }


def _action(*, dimension: int = 1, semantic: str = "joint_position") -> dict:
    return {
        "policy_id": "teacher",
        "dimension": dimension,
        "semantic": semantic,
        "joint_actuator_mapping": [{"joint": "hip", "actuator": "hip_motor"}],
    }


def _network() -> dict:
    return {"actor_hidden_dims": [32, 32], "critic_hidden_dims": [32, 32], "activation": "elu"}


def _payload(**overrides: object) -> dict:
    body = {
        "name": "walk-teacher",
        "observation_contract": _obs("walk_teacher", 4, 0.1),
        "action_contract": _action(),
        "normalization": {
            "mode": "independent",
            "mean": [0.1, 0.1, 0.1, 0.1],
            "std": [1.0, 1.0, 1.0, 1.0],
            "count": 8,
        },
        "network_architecture": _network(),
    }
    body.update(overrides)
    return body


def _seed_checkpoint(client, settings) -> dict:  # type: ignore[no-untyped-def]
    ids = _seed_model_and_task(client, settings.workspace)
    experiment = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "teacher-src",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "num_envs": 8,
            "max_iterations": 4,
        },
    ).json()
    digest = hashlib.sha256(WEIGHTS).hexdigest()
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    with session_scope(factory) as session:
        run = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=experiment["id"],
                kind="train",
                status="completed",
                spec_snapshot={"project_id": ids["project_id"]},
                dependency_versions={},
                created_by="gui",
            )
        )
        relative = (
            f"{ids['project_id']}/experiments/{experiment['id']}/runs/{run.id}/"
            "checkpoints/model_4.pt"
        )
        stored = store.write_bytes_atomic(relative, WEIGHTS)
        artifact = Repository(session, Artifact).add(
            Artifact(
                kind="checkpoint_pt",
                relative_path=relative,
                size_bytes=stored.size_bytes,
                sha256=stored.sha256,
                owner_type="run",
                owner_id=run.id,
            )
        )
        checkpoint = Repository(session, Checkpoint).add(
            Checkpoint(run_id=run.id, iteration=4, artifact_id=artifact.id, verified_finite=True)
        )
    ids.update(
        {
            "experiment_id": experiment["id"],
            "checkpoint_id": checkpoint.id,
            "checkpoint_path": store.resolve(relative),
            "checkpoint_hash": digest,
        }
    )
    return ids


def test_import_records_required_fields_and_matching_hash(client, settings) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, settings)
    original = Path(ids["checkpoint_path"]).read_bytes()
    response = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json=_payload(checkpoint_id=ids["checkpoint_id"]),
    )
    assert response.status_code == 201, response.text
    body = response.json()
    for field in (
        "model_identity",
        "model_revision_id",
        "observation_contract",
        "action_contract",
        "normalization",
        "network_architecture",
        "checkpoint",
        "source_experiment",
        "version",
        "file_hash",
        "compatibility_status",
    ):
        assert body[field] not in (None, "", {}, [])
    stored = client.app.state.artifact_store.resolve(body["checkpoint_relative_path"]).read_bytes()
    assert hashlib.sha256(stored).hexdigest() == body["file_hash"]
    assert body["file_hash"] == ids["checkpoint_hash"]
    assert Path(ids["checkpoint_path"]).read_bytes() == original


def test_import_fails_when_required_contracts_are_missing(client, settings) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, settings)
    for missing in (
        "observation_contract",
        "action_contract",
        "normalization",
        "network_architecture",
    ):
        payload = _payload(checkpoint_id=ids["checkpoint_id"])
        payload.pop(missing)
        response = client.post(
            f"/api/v1/projects/{ids['project_id']}/teachers/import",
            json=payload,
        )
        assert response.status_code == 400, missing
        assert client.get(f"/api/v1/projects/{ids['project_id']}/teachers").json() == []


def test_two_teachers_keep_independent_observation_dims_and_stats(client, settings) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, settings)
    first = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json=_payload(checkpoint_id=ids["checkpoint_id"], name="walk"),
    )
    assert first.status_code == 201, first.text
    second_weights = b"orbit-teacher-checkpoint-v2"
    digest = hashlib.sha256(second_weights).hexdigest()
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    with session_scope(factory) as session:
        run = Repository(session, ExperimentRun).find(experiment_spec_id=ids["experiment_id"])[0]
        relative = (
            f"{ids['project_id']}/experiments/{ids['experiment_id']}/runs/{run.id}/"
            "checkpoints/model_5.pt"
        )
        stored = store.write_bytes_atomic(relative, second_weights)
        artifact = Repository(session, Artifact).add(
            Artifact(
                kind="checkpoint_pt",
                relative_path=relative,
                size_bytes=stored.size_bytes,
                sha256=digest,
                owner_type="run",
                owner_id=run.id,
            )
        )
        checkpoint = Repository(session, Checkpoint).add(
            Checkpoint(run_id=run.id, iteration=5, artifact_id=artifact.id, verified_finite=True)
        )
    second = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json=_payload(
            checkpoint_id=checkpoint.id,
            name="recovery",
            observation_contract=_obs("recovery_teacher", 7, 0.9),
            normalization={
                "mode": "independent",
                "mean": [0.9] * 7,
                "std": [1.0] * 7,
                "count": 4,
            },
        ),
    )
    assert second.status_code == 201, second.text
    listed = client.get(f"/api/v1/projects/{ids['project_id']}/teachers").json()
    dims = {row["name"]: row["observation_contract"]["declared_dimension"] for row in listed}
    means = {row["name"]: row["normalization"]["mean"] for row in listed}
    assert dims["walk"] == 4
    assert dims["recovery"] == 7
    assert means["walk"] != means["recovery"]


def test_action_mismatch_rejects_import_and_mapping(client, settings) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, settings)
    rejected = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json=_payload(
            checkpoint_id=ids["checkpoint_id"],
            student_action_contract=_action(dimension=3),
        ),
    )
    assert rejected.status_code == 409
    imported = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json=_payload(checkpoint_id=ids["checkpoint_id"]),
    ).json()
    mapping = client.post(
        "/api/v1/teachers/mappings",
        json={
            "project_id": ids["project_id"],
            "teacher_artifact_id": imported["id"],
            "student_observation_contract": _obs("student", 2, 0.0),
            "student_action_contract": _action(semantic="joint_torque"),
        },
    )
    assert mapping.status_code == 409
    teacher = client.get(f"/api/v1/teachers/{imported['id']}").json()
    assert teacher["compatibility_status"] == "incompatible"


def test_reimport_creates_new_version_without_overwriting(client, settings) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, settings)
    first = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json=_payload(checkpoint_id=ids["checkpoint_id"]),
    ).json()
    first_bytes = client.app.state.artifact_store.resolve(first["checkpoint_relative_path"]).read_bytes()
    second = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json=_payload(checkpoint_id=ids["checkpoint_id"]),
    )
    assert second.status_code == 201, second.text
    body = second.json()
    assert body["id"] != first["id"]
    assert body["version"] == first["version"] + 1
    assert first["id"] in body["lineage"]
    assert body["parent_artifact_id"] == first["id"]
    assert client.app.state.artifact_store.resolve(first["checkpoint_relative_path"]).read_bytes() == first_bytes
    listed = client.get(f"/api/v1/projects/{ids['project_id']}/teachers").json()
    assert len(listed) == 2


def test_frozen_teacher_weights_cannot_be_rewritten(client, settings) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, settings)
    imported = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        json=_payload(checkpoint_id=ids["checkpoint_id"]),
    ).json()
    path = client.app.state.artifact_store.resolve(imported["checkpoint_relative_path"])
    before = path.read_bytes()
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        service = TeacherRegistryService(
            session,
            settings=settings,
            artifact_store=client.app.state.artifact_store,
        )
        try:
            service.rewrite_teacher_weights(imported["id"], b"mutated")
            raise AssertionError("frozen teacher rewrite should fail")
        except FrozenTeacherError:
            pass
    assert path.read_bytes() == before
    frozen = client.post(f"/api/v1/teachers/{imported['id']}/freeze")
    assert frozen.status_code == 200
    assert frozen.json()["frozen"] is True


def test_external_import_requires_user_confirmation(client, settings, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, settings)
    external = tmp_path / "external.pt"
    external.write_bytes(b"external-teacher-bytes")
    payload = _payload(
        model_identity=ids["model_id"],
        model_revision_id=ids["model_revision_id"],
        source_experiment_id=ids["experiment_id"],
    )
    denied = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        data={"payload": __import__("json").dumps(payload)},
        files={"file": ("external.pt", external.read_bytes(), "application/octet-stream")},
    )
    assert denied.status_code == 403
    payload["confirm_external"] = True
    accepted = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        data={"payload": __import__("json").dumps(payload)},
        files={"file": ("external.pt", external.read_bytes(), "application/octet-stream")},
        headers={"X-Orbit-Actor": "gui"},
    )
    assert accepted.status_code == 201, accepted.text
    mcp_denied = client.post(
        f"/api/v1/projects/{ids['project_id']}/teachers/import",
        data={"payload": __import__("json").dumps(payload)},
        files={"file": ("external.pt", external.read_bytes(), "application/octet-stream")},
        headers={"X-Orbit-Actor": "mcp"},
    )
    assert mcp_denied.status_code == 403
