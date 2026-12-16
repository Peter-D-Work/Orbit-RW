"""HTTP tests for Policy / artifact library (PET-58 / ORW-23)."""

from __future__ import annotations

from pathlib import Path

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    Artifact,
    Checkpoint,
    Evaluation,
    ExperimentRun,
    ExperimentSpec,
    ModelRevision,
    RobotModel,
    TaskDefinition,
    TaskRevision,
)

SHA = "e" * 64
SHA2 = "f" * 64


def _seed_checkpoint(client, workspace: Path, *, name: str = "policy-proj") -> dict[str, str]:  # type: ignore[no-untyped-def]
    project = client.post("/api/v1/projects", json={"name": name}).json()
    project_id = project["id"]
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store

    compiled_rel = f"{project_id}/models/m1/compiled.xml"
    abs_path = store.root / compiled_rel
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_text(
        "<mujoco><worldbody><body name='base'><freejoint/></body></worldbody></mujoco>",
        encoding="utf-8",
    )

    ckpt_rel = f"{project_id}/experiments/exp/runs/run/checkpoints/model_1.pt"
    ckpt_abs = store.root / ckpt_rel
    ckpt_abs.parent.mkdir(parents=True, exist_ok=True)
    ckpt_abs.write_bytes(b"fake-checkpoint-bytes")

    with session_scope(factory) as session:
        bundle = Repository(session, Artifact).add(
            Artifact(kind="mjcf_bundle", relative_path=f"{project_id}/robot.xml", size_bytes=1, sha256=SHA)
        )
        compiled = Repository(session, Artifact).add(
            Artifact(kind="compiled_mjcf", relative_path=compiled_rel, size_bytes=10, sha256=SHA)
        )
        ckpt_art = Repository(session, Artifact).add(
            Artifact(kind="checkpoint_pt", relative_path=ckpt_rel, size_bytes=20, sha256=SHA)
        )
        robot = Repository(session, RobotModel).add(
            RobotModel(project_id=project_id, name="bot", base_asset_bundle_id=bundle.id)
        )
        mrev = Repository(session, ModelRevision).add(
            ModelRevision(
                model_id=robot.id,
                revision_number=1,
                compiled_mjcf_artifact_id=compiled.id,
                content_sha256=SHA,
                created_by="gui",
            )
        )
        task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=project_id, name="walk")
        )
        trev = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                content_sha256=SHA,
                observations=[{"name": "jp", "component_type": "joint_pos", "params": {}}],
                actions=[{"name": "act", "component_type": "joint_position", "params": {}}],
                rewards=[{"name": "r", "component_type": "constant_reward", "params": {"value": 1.0}}],
                role_binding={
                    "base_body": "base",
                    "controlled_joints": [],
                    "actuators": ["m1"],
                    "contact_bodies": [],
                    "pose_sensors": [],
                    "target_sites": [],
                },
            )
        )
        spec = Repository(session, ExperimentSpec).add(
            ExperimentSpec(
                project_id=project_id,
                name="exp-alpha",
                model_revision_id=mrev.id,
                task_revision_id=trev.id,
                backend_id="mjlab_warp",
                algorithm_profile_id="ppo_default",
                num_envs=64,
                max_iterations=5,
                save_interval=5,
            )
        )
        run = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=spec.id,
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": project_id},
                dependency_versions={},
                created_by="gui",
            )
        )
        ckpt = Repository(session, Checkpoint).add(
            Checkpoint(
                run_id=run.id,
                iteration=1,
                artifact_id=ckpt_art.id,
                metrics_snapshot={"reward": 1.0},
                verified_finite=True,
            )
        )
        return {
            "project_id": project_id,
            "checkpoint_id": ckpt.id,
            "checkpoint_artifact_id": ckpt_art.id,
            "task_id": task.id,
            "task_revision_id": trev.id,
            "model_revision_id": mrev.id,
            "experiment_id": spec.id,
            "experiment_name": spec.name,
        }


def test_name_checkpoint_persists_in_policy_list(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    seeded = _seed_checkpoint(client, tmp_path)
    created = client.post(
        f"/api/v1/projects/{seeded['project_id']}/policies",
        json={"name": "Walk-v1", "checkpoint_id": seeded["checkpoint_id"]},
    )
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["policy"]["name"] == "Walk-v1"
    assert body["experiment_name"] == "exp-alpha"
    assert body["model_revision_id"] == seeded["model_revision_id"]
    assert body["status"] == "unevaluated"
    assert body["resume_checkpoint_id"] == seeded["checkpoint_id"]
    assert "hardware" not in str(body).lower()
    assert "robot verified" not in str(body).lower()

    listed = client.get(f"/api/v1/projects/{seeded['project_id']}/policies")
    assert listed.status_code == 200
    rows = listed.json()
    assert len(rows) == 1
    assert rows[0]["policy"]["name"] == "Walk-v1"
    assert rows[0]["experiment_name"] == "exp-alpha"
    assert rows[0]["model_revision_id"] == seeded["model_revision_id"]


def test_unevaluated_and_never_hardware_verified(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    seeded = _seed_checkpoint(client, tmp_path, name="status-proj")
    created = client.post(
        f"/api/v1/projects/{seeded['project_id']}/policies",
        json={"name": "Base", "checkpoint_id": seeded["checkpoint_id"]},
    ).json()
    assert created["status"] == "unevaluated"

    with session_scope(client.app.state.session_factory) as session:
        Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=seeded["checkpoint_id"],
                num_episodes=1,
                seed=1,
                status="completed",
                summary_metrics={"mean_reward": 2.5},
            )
        )

    refreshed = client.get(f"/api/v1/policies/{created['policy']['id']}").json()
    assert refreshed["status"] == "sim_accepted"
    assert refreshed["evaluation_summary"]["mean_reward"] == 2.5
    blob = str(refreshed).lower()
    assert "hardware" not in blob
    assert "实体" not in blob
    assert refreshed["status"] in {"unevaluated", "evaluated", "sim_accepted", "exported"}


def test_policy_download_links_reuse_artifact_containment(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    seeded = _seed_checkpoint(client, tmp_path, name="dl-proj")
    created = client.post(
        f"/api/v1/projects/{seeded['project_id']}/policies",
        json={"name": "Exportable", "checkpoint_id": seeded["checkpoint_id"]},
    ).json()
    pt_href = created["downloads"]["checkpoint_pt"]
    assert pt_href == f"/api/v1/artifacts/{seeded['checkpoint_artifact_id']}/content"

    ok = client.get(pt_href)
    assert ok.status_code == 200

    # Escape attempts still rejected by the shared artifact create path.
    bad = client.post(
        "/api/v1/artifacts",
        json={
            "kind": "checkpoint_pt",
            "relative_path": "../escape.pt",
            "content_text": "nope",
        },
    )
    assert bad.status_code in {400, 403, 422}
    assert bad.json()["error"]["code"] in {"INVALID_PATH", "PATH_CONTAINMENT_VIOLATION"}


def test_archive_keeps_checkpoint_file(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    seeded = _seed_checkpoint(client, tmp_path, name="archive-proj")
    created = client.post(
        f"/api/v1/projects/{seeded['project_id']}/policies",
        json={"name": "Temp", "checkpoint_id": seeded["checkpoint_id"]},
    ).json()
    policy_id = created["policy"]["id"]

    store = client.app.state.artifact_store
    with session_scope(client.app.state.session_factory) as session:
        art = Repository(session, Artifact).get(seeded["checkpoint_artifact_id"])
        assert art is not None
        path = store.resolve(art.relative_path)
        assert path.is_file()

    archived = client.post(f"/api/v1/policies/{policy_id}/archive")
    assert archived.status_code == 200
    assert archived.json()["policy"]["archived_at"] is not None
    assert path.is_file()

    active = client.get(f"/api/v1/projects/{seeded['project_id']}/policies").json()
    assert active == []


def test_compare_two_policies(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    left = _seed_checkpoint(client, tmp_path, name="cmp-left")
    # Second checkpoint in a new project would not share compare easily; seed another
    # checkpoint under the same project by cloning via DB.
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    project_id = left["project_id"]
    ckpt_rel = f"{project_id}/experiments/exp/runs/run2/checkpoints/model_2.pt"
    (store.root / ckpt_rel).parent.mkdir(parents=True, exist_ok=True)
    (store.root / ckpt_rel).write_bytes(b"other-checkpoint")

    with session_scope(factory) as session:
        ckpt_art = Repository(session, Artifact).add(
            Artifact(kind="checkpoint_pt", relative_path=ckpt_rel, size_bytes=16, sha256=SHA2)
        )
        # Reuse same experiment / revisions for a second checkpoint on another run.
        from orbit_backend.domain import ExperimentRun as ER

        run = Repository(session, ER).add(
            ER(
                experiment_spec_id=left["experiment_id"],
                kind="train",
                status="completed",
                spec_snapshot={"project_id": project_id},
                dependency_versions={},
                created_by="gui",
            )
        )
        ckpt2 = Repository(session, Checkpoint).add(
            Checkpoint(
                run_id=run.id,
                iteration=2,
                artifact_id=ckpt_art.id,
                metrics_snapshot={},
                verified_finite=True,
            )
        )
        right_ckpt = ckpt2.id

    p1 = client.post(
        f"/api/v1/projects/{project_id}/policies",
        json={"name": "A", "checkpoint_id": left["checkpoint_id"]},
    ).json()
    p2 = client.post(
        f"/api/v1/projects/{project_id}/policies",
        json={"name": "B", "checkpoint_id": right_ckpt},
    ).json()

    with session_scope(factory) as session:
        Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=left["checkpoint_id"],
                num_episodes=1,
                seed=1,
                status="completed",
                summary_metrics={"mean_reward": 1.0},
            )
        )
        Repository(session, Evaluation).add(
            Evaluation(
                checkpoint_id=right_ckpt,
                num_episodes=1,
                seed=1,
                status="completed",
                summary_metrics={"mean_reward": 3.0},
            )
        )

    compared = client.post(
        "/api/v1/policies/compare",
        json={"policy_ids": [p1["policy"]["id"], p2["policy"]["id"]]},
    )
    assert compared.status_code == 200, compared.text
    payload = compared.json()
    assert "evaluation_diff" in payload
    assert payload["evaluation_diff"]["mean_reward"]["left"] == 1.0
    assert payload["evaluation_diff"]["mean_reward"]["right"] == 3.0
