"""Model revisions carrying their own asset bundle (ORW-74 / PET-185)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from fastapi.testclient import TestClient
from sqlalchemy import text

from orbit_backend.db.engine import make_engine, session_scope
from orbit_backend.db.migrate import alembic_config
from orbit_backend.db.repository import Repository
from orbit_backend.db.schema import metadata
from orbit_backend.domain import ModelRevision, Project, RobotModel
from orbit_backend.ids import new_id
from orbit_backend.mjcf.errors import InvalidMjcfPackage
from orbit_backend.mjcf.package import MjcfPackage
from orbit_backend.mjcf.service import (
    ModelImportService,
    resolve_source_bundle,
    revision_assets_dir,
)
from orbit_backend.training.errors import TrainingConfigError
from orbit_backend.training.service import ExperimentService

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
SHA = "a" * 64

BUNDLE_XML = """<mujoco model="arm-bundle">
  <worldbody>
    <body name="base">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.05"/>
      <geom name="base_vis" type="box" size="0.08 0.08 0.04" contype="0" conaffinity="0" rgba="0.6 0.6 0.6 1"/>
      <body name="link1" pos="0 0 0.08">
        <inertial pos="0 0 0.1" mass="0.4" diaginertia="0.001 0.001 0.001"/>
        <joint name="shoulder" type="hinge" axis="0 0 1" range="-1.57 1.57"/>
        <geom name="link1_col" type="capsule" fromto="0 0 0 0 0 0.2" size="0.03"/>
        <body name="link2" pos="0 0 0.2">
          <inertial pos="0.08 0 0.1" mass="0.3" diaginertia="0.001 0.001 0.001"/>
          <joint name="elbow" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
          <geom name="link2_col" type="capsule" fromto="0 0 0 0 0 0.2" size="0.025"/>
          <site name="ee" pos="0 0 0.2" size="0.01"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="shoulder_motor" joint="shoulder" ctrlrange="-1 1"/>
    <motor name="elbow_motor" joint="elbow" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <jointpos name="shoulder_pos" joint="shoulder"/>
    <jointpos name="elbow_pos" joint="elbow"/>
  </sensor>
</mujoco>
"""


def test_revision_serialization_omits_unset_source_bundle() -> None:
    legacy = ModelRevision(
        model_id=new_id("mdl"),
        revision_number=1,
        content_sha256=SHA,
        created_by="gui",
    )
    payload = legacy.model_dump(mode="json")
    assert "source_bundle_artifact_id" not in payload
    assert payload["content_sha256"] == SHA
    assert set(payload) == {
        "id",
        "model_id",
        "revision_number",
        "parent_revision_id",
        "overrides",
        "compiled_mjcf_artifact_id",
        "validation_status",
        "diagnostics",
        "content_sha256",
        "created_by",
        "created_at",
    }

    bundle_id = new_id("art")
    bundled = ModelRevision(
        model_id=new_id("mdl"),
        revision_number=2,
        source_bundle_artifact_id=bundle_id,
        content_sha256=SHA,
        created_by="gui",
    )
    assert bundled.model_dump(mode="json")["source_bundle_artifact_id"] == bundle_id


def test_migration_0013_is_additive_and_preserves_content_sha256(tmp_path: Path) -> None:
    db_path = tmp_path / "bundle.sqlite"
    url = f"sqlite:///{db_path}"
    config = alembic_config(url)
    command.upgrade(config, "0011")
    engine = make_engine(url)
    legacy_sha = hashlib.sha256(b"legacy-revision").hexdigest()
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO projects (id, name, description, created_at, updated_at, archived_at)
                VALUES ('prj_legacy', 'legacy', '', '2026-12-20 00:00:00.000000',
                        '2026-12-20 00:00:00.000000', NULL)
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO robot_models (
                    id, project_id, name, base_asset_bundle_id, created_at, updated_at,
                    archived_at
                ) VALUES (
                    'mdl_legacy', 'prj_legacy', 'legacy', NULL,
                    '2026-12-20 00:00:00.000000', '2026-12-20 00:00:00.000000', NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO model_revisions (
                    id, model_id, revision_number, parent_revision_id, overrides,
                    compiled_mjcf_artifact_id, validation_status, diagnostics,
                    content_sha256, created_by, created_at
                ) VALUES (
                    'mrev_legacy', 'mdl_legacy', 1, NULL, '[]', NULL, 'valid', '[]',
                    :sha, 'gui', '2026-12-20 00:00:00.000000'
                )
                """
            ),
            {"sha": legacy_sha},
        )
        conn.execute(
            text(
                """
                INSERT INTO task_definitions (id, project_id, name, created_at, updated_at)
                VALUES ('tsk_legacy', 'prj_legacy', 'walk', '2026-12-20 00:00:00.000000',
                        '2026-12-20 00:00:00.000000')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO simulation_backends (id, display_name, requires_gpu, default_gl)
                VALUES ('mujoco_cpu', 'MuJoCo CPU', 0, 'egl')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO algorithm_profiles (id, algorithm, hyperparameters)
                VALUES ('ppo_default', 'ppo', '{}')
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO task_revisions (
                    id, task_id, revision_number, parent_revision_id, control_dt,
                    decimation, commands, observations, actions, rewards, terminations,
                    events, randomization, curriculum, observation_contracts,
                    observation_mappings, action_contracts, scene, role_binding,
                    content_sha256, created_at
                ) VALUES (
                    'trev_legacy', 'tsk_legacy', 1, NULL, 0.02, 4, '[]', '[]', '[]',
                    '[]', '[]', '[]', '[]', '[]', '[]', '[]', '[]', '{}', '{}', :sha,
                    '2026-12-20 00:00:00.000000'
                )
                """
            ),
            {"sha": "b" * 64},
        )
        conn.execute(
            text(
                """
                INSERT INTO experiment_specs (
                    id, project_id, name, model_revision_id, task_revision_id,
                    backend_id, algorithm_profile_id, num_envs, max_iterations,
                    save_interval, seed
                ) VALUES (
                    'exp_legacy', 'prj_legacy', 'exp', 'mrev_legacy', 'trev_legacy',
                    'mujoco_cpu', 'ppo_default', 64, 5, 5, 0
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO evaluation_protocols (
                    id, project_id, name, model_revision_id, task_revision_id, seeds,
                    scenes, num_episodes, max_steps, metrics, regression_thresholds,
                    pass_criteria, content_sha256, created_at
                ) VALUES (
                    'epr_legacy', 'prj_legacy', 'proto', 'mrev_legacy', 'trev_legacy',
                    '[0]', '[]', 1, 1, '[]', '{}', NULL, :sha,
                    '2026-12-20 00:00:00.000000'
                )
                """
            ),
            {"sha": "c" * 64},
        )
    engine.dispose()

    command.upgrade(config, "head")
    engine = make_engine(url)
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text(
                    "SELECT content_sha256, source_bundle_artifact_id "
                    "FROM model_revisions WHERE id = 'mrev_legacy'"
                )
            ).one()
            assert row[0] == legacy_sha
            assert row[1] is None
            assert conn.execute(text("SELECT count(*) FROM experiment_specs")).scalar() == 1
            assert conn.execute(text("SELECT count(*) FROM evaluation_protocols")).scalar() == 1
            assert conn.execute(text("PRAGMA foreign_key_check")).all() == []
            assert compare_metadata(MigrationContext.configure(conn), metadata) == []
    finally:
        engine.dispose()

    command.downgrade(config, "0011")
    engine = make_engine(url)
    try:
        with engine.connect() as conn:
            columns = {
                row[1]
                for row in conn.execute(text("PRAGMA table_info(model_revisions)")).all()
            }
            assert "source_bundle_artifact_id" not in columns
            assert conn.execute(text("SELECT count(*) FROM experiment_specs")).scalar() == 1
            assert conn.execute(text("SELECT count(*) FROM evaluation_protocols")).scalar() == 1
            assert conn.execute(text("PRAGMA foreign_key_check")).all() == []
    finally:
        engine.dispose()


def _create_project(client: TestClient) -> str:
    with session_scope(client.app.state.session_factory) as session:
        return Repository(session, Project).add(Project(name="bundle-proj")).id


def _import_arm(client: TestClient, project_id: str) -> tuple[str, str]:
    response = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "arm"},
        files={"file": ("robot.xml", (FIXTURES / "arm" / "robot.xml").read_bytes(), "application/xml")},
    )
    assert response.status_code == 201, response.text
    body = response.json()
    assert "source_bundle_artifact_id" not in body
    return body["model_id"], body["revision_id"]


def test_bundle_revision_resolves_compile_scene_files_sim_and_services(client: TestClient) -> None:
    project_id = _create_project(client)
    model_id, base_revision_id = _import_arm(client, project_id)
    base_scene = client.get(f"/api/v1/models/{model_id}/revisions/{base_revision_id}/scene").json()
    base_xml = (FIXTURES / "arm" / "robot.xml").read_bytes()
    base_sha = hashlib.sha256(base_xml).hexdigest()

    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    package = MjcfPackage(files={"robot.xml": BUNDLE_XML.encode("utf-8")}, root_mjcf="robot.xml")
    with session_scope(factory) as session:
        result = ModelImportService(session, store).create_bundle_revision(
            model_id=model_id,
            parent_revision_id=base_revision_id,
            package=package,
            created_by="cli",
        )
        bundle_revision_id = result.revision.id
        bundle_artifact_id = result.revision.source_bundle_artifact_id
        assert bundle_artifact_id is not None
    assert bundle_revision_id != base_revision_id

    # API response exposes the bundle id only for bundle-backed revisions.
    loaded = client.get(f"/api/v1/models/{model_id}/revisions/{bundle_revision_id}").json()
    assert loaded["source_bundle_artifact_id"] == bundle_artifact_id
    base_loaded = client.get(f"/api/v1/models/{model_id}/revisions/{base_revision_id}").json()
    assert "source_bundle_artifact_id" not in base_loaded
    summaries = client.get(f"/api/v1/models/{model_id}/revisions").json()
    by_id = {item["revision_id"]: item for item in summaries}
    assert by_id[bundle_revision_id]["source_bundle_artifact_id"] == bundle_artifact_id
    assert "source_bundle_artifact_id" not in by_id[base_revision_id]
    assert by_id[base_revision_id]["content_sha256"] == base_sha

    # Compile/structure resolves the revision bundle, not the base bundle.
    base_body = next(item for item in loaded["structure"]["bodies"] if item["name"] == "base")
    assert base_body["mass"] == 2.0

    # Scene resolves the revision bundle.
    scene = client.get(f"/api/v1/models/{model_id}/revisions/{bundle_revision_id}/scene").json()
    geom = next(item for item in scene["geoms"] if item["name"] == "base_col")
    assert geom["size"] == [0.1, 0.1, 0.05]
    assert scene["original_prefix"].endswith(f"/revisions/{bundle_revision_id}/original")

    # File reads resolve the revision bundle and reject the base prefix for this revision.
    via_prefix = client.get(
        f"/api/v1/models/{model_id}/revisions/{bundle_revision_id}/files",
        params={"path": f"{scene['original_prefix']}/robot.xml"},
    )
    assert via_prefix.status_code == 200
    assert via_prefix.content == BUNDLE_XML.encode("utf-8")
    via_short = client.get(
        f"/api/v1/models/{model_id}/revisions/{bundle_revision_id}/files",
        params={"path": "robot.xml"},
    )
    assert via_short.status_code == 200
    assert via_short.content == BUNDLE_XML.encode("utf-8")
    wrong_prefix = client.get(
        f"/api/v1/models/{model_id}/revisions/{bundle_revision_id}/files",
        params={"path": f"{base_scene['original_prefix']}/robot.xml"},
    )
    assert wrong_prefix.status_code in (400, 403)
    compiled = client.get(
        f"/api/v1/models/{model_id}/revisions/{bundle_revision_id}/files",
        params={"path": "compiled.xml"},
    )
    assert compiled.status_code == 200
    assert b"base_col" in compiled.content

    # Base revision remains untouched.
    base_scene_after = client.get(f"/api/v1/models/{model_id}/revisions/{base_revision_id}/scene").json()
    base_geom = next(item for item in base_scene_after["geoms"] if item["name"] == "base_col")
    assert base_geom["size"] == [0.08, 0.08, 0.04]
    base_file = client.get(
        f"/api/v1/models/{model_id}/revisions/{base_revision_id}/files",
        params={"path": "robot.xml"},
    )
    assert base_file.content == base_xml

    # Simulation compiles the revision bundle.
    sim = client.post(f"/api/v1/models/{model_id}/revisions/{bundle_revision_id}/sim")
    assert sim.status_code == 200, sim.text
    sim_base = client.post(f"/api/v1/models/{model_id}/revisions/{base_revision_id}/sim")
    assert sim_base.status_code == 200
    assert sim.json()["joints"] == sim_base.json()["joints"]

    with session_scope(factory) as session:
        robot = Repository(session, RobotModel).get(model_id)
        base_rev = Repository(session, ModelRevision).get(base_revision_id)
        bundle_rev = Repository(session, ModelRevision).get(bundle_revision_id)
        assert robot is not None and base_rev is not None and bundle_rev is not None
        base_dir = revision_assets_dir(store, session, robot, base_rev)
        bundle_dir = revision_assets_dir(store, session, robot, bundle_rev)
        assert base_dir is not None and bundle_dir is not None
        assert base_dir != bundle_dir
        assert bundle_dir == store.resolve(f"{project_id}/models/{model_id}/revisions/{bundle_revision_id}/original")
        service = ExperimentService(
            session,
            settings=client.app.state.settings,
            artifact_store=store,
            orchestrator=None,  # type: ignore[arg-type]
        )
        assert service._resolve_model_assets_dir(base_rev) == base_dir  # noqa: SLF001
        assert service._resolve_model_assets_dir(bundle_rev) == bundle_dir  # noqa: SLF001

    # Override revisions on top of a bundle revision inherit and resolve its bundle.
    override_response = client.post(
        f"/api/v1/models/{model_id}/revisions",
        json={
            "parent_revision_id": bundle_revision_id,
            "overrides": [
                {"target_type": "joint", "target_name": "shoulder", "attribute": "damping", "value": 0.5}
            ],
        },
    )
    assert override_response.status_code == 200, override_response.text
    override = override_response.json()
    assert override["source_bundle_artifact_id"] == bundle_artifact_id
    marker_path = store.resolve(
        f"{project_id}/models/{model_id}/revisions/{override['revision_id']}/source_bundle.json"
    )
    assert marker_path.is_file()
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    assert marker["source_bundle_artifact_id"] == bundle_artifact_id
    assert marker["bundle_relative_path"].endswith(f"/revisions/{bundle_revision_id}/original/robot.xml")
    assert not store.resolve(
        f"{project_id}/models/{model_id}/revisions/{bundle_revision_id}/source_bundle.json"
    ).exists()
    override_scene = client.get(
        f"/api/v1/models/{model_id}/revisions/{override['revision_id']}/scene"
    ).json()
    override_geom = next(item for item in override_scene["geoms"] if item["name"] == "base_col")
    assert override_geom["size"] == [0.1, 0.1, 0.05]
    override_loaded = client.get(
        f"/api/v1/models/{model_id}/revisions/{override['revision_id']}"
    ).json()
    shoulder = next(
        item for item in override_loaded["structure"]["joints"] if item["name"] == "shoulder"
    )
    assert shoulder["damping"] == 0.5
    with session_scope(factory) as session:
        robot = Repository(session, RobotModel).get(model_id)
        override_rev = Repository(session, ModelRevision).get(override["revision_id"])
        assert robot is not None and override_rev is not None
        inherited_dir = revision_assets_dir(store, session, robot, override_rev)
        assert inherited_dir is not None
        assert inherited_dir == bundle_dir
        assert inherited_dir != base_dir
        service = ExperimentService(
            session,
            settings=client.app.state.settings,
            artifact_store=store,
            orchestrator=None,  # type: ignore[arg-type]
        )
        assert service._resolve_model_assets_dir(override_rev) == bundle_dir  # noqa: SLF001

    # Rollback to the bundle revision uses the target's source bundle.
    rolled = client.post(
        f"/api/v1/models/{model_id}/revisions/{override['revision_id']}/rollback",
        json={"target_revision_id": bundle_revision_id},
    )
    assert rolled.status_code == 200, rolled.text
    rolled_body = rolled.json()
    assert rolled_body["source_bundle_artifact_id"] == bundle_artifact_id
    rolled_marker = store.resolve(
        f"{project_id}/models/{model_id}/revisions/{rolled_body['revision_id']}/source_bundle.json"
    )
    assert rolled_marker.is_file()
    rolled_scene = client.get(
        f"/api/v1/models/{model_id}/revisions/{rolled_body['revision_id']}/scene"
    ).json()
    rolled_geom = next(item for item in rolled_scene["geoms"] if item["name"] == "base_col")
    assert rolled_geom["size"] == [0.1, 0.1, 0.05]
    with session_scope(factory) as session:
        robot = Repository(session, RobotModel).get(model_id)
        rolled_rev = Repository(session, ModelRevision).get(rolled_body["revision_id"])
        assert robot is not None and rolled_rev is not None
        assert revision_assets_dir(store, session, robot, rolled_rev) == bundle_dir


def test_missing_source_bundle_fails_loudly(client: TestClient) -> None:
    project_id = _create_project(client)
    model_id, base_revision_id = _import_arm(client, project_id)
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    package = MjcfPackage(files={"robot.xml": BUNDLE_XML.encode("utf-8")}, root_mjcf="robot.xml")
    with session_scope(factory) as session:
        result = ModelImportService(session, store).create_bundle_revision(
            model_id=model_id,
            parent_revision_id=base_revision_id,
            package=package,
        )
        bundle_revision_id = result.revision.id

    with session_scope(factory) as session:
        robot = Repository(session, RobotModel).get(model_id)
        revision = Repository(session, ModelRevision).get(bundle_revision_id)
        assert robot is not None and revision is not None
        missing_artifact_rev = revision.model_copy(
            update={"source_bundle_artifact_id": new_id("art")}
        )
        with pytest.raises(InvalidMjcfPackage):
            resolve_source_bundle(session, robot, missing_artifact_rev)

    bundle_dir = store.resolve(
        f"{project_id}/models/{model_id}/revisions/{bundle_revision_id}/original"
    )
    shutil.rmtree(bundle_dir)
    with session_scope(factory) as session:
        robot = Repository(session, RobotModel).get(model_id)
        revision = Repository(session, ModelRevision).get(bundle_revision_id)
        assert robot is not None and revision is not None
        with pytest.raises(InvalidMjcfPackage):
            revision_assets_dir(store, session, robot, revision)
        service = ExperimentService(
            session,
            settings=client.app.state.settings,
            artifact_store=store,
            orchestrator=None,  # type: ignore[arg-type]
        )
        with pytest.raises(TrainingConfigError):
            service._resolve_model_assets_dir(revision)  # noqa: SLF001


def test_bundle_revision_compile_failure_leaves_no_files_or_rows(client: TestClient) -> None:
    project_id = _create_project(client)
    model_id, base_revision_id = _import_arm(client, project_id)
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    broken = MjcfPackage(
        files={"robot.xml": b"<mujoco><worldbody><body name='x'><geom type='mesh'/></body></worldbody></mujoco>"},
        root_mjcf="robot.xml",
    )
    before = len(list(store.root.rglob("compiled.xml")))
    try:
        with session_scope(factory) as session:
            ModelImportService(session, store).create_bundle_revision(
                model_id=model_id,
                parent_revision_id=base_revision_id,
                package=broken,
            )
    except Exception as exc:  # noqa: BLE001 - assert error type via code attribute
        assert getattr(exc, "code", None) == "COMPILE_FAILED"
    else:
        raise AssertionError("expected compile failure")
    assert len(list(store.root.rglob("compiled.xml"))) == before
    with session_scope(factory) as session:
        revisions = Repository(session, ModelRevision).find(model_id=model_id, limit=100)
        assert [item.id for item in revisions] == [base_revision_id]
        assert json.dumps(revisions[0].model_dump(mode="json")).find("source_bundle_artifact_id") == -1
