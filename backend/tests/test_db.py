from datetime import UTC, datetime

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import IntegrityError

from orbit_backend import domain
from orbit_backend.db import schema
from orbit_backend.db.engine import make_session_factory, session_scope
from orbit_backend.db.repository import TABLE_BY_MODEL, EntityNotFound, Repository
from orbit_backend.db.seed import seed_simulation_backends

SHA = "b" * 64


@pytest.fixture
def factory(migrated_engine):  # type: ignore[no-untyped-def]
    return make_session_factory(migrated_engine)


def _chain(session):  # type: ignore[no-untyped-def]
    """Create one row of every entity, respecting foreign keys."""
    seed_simulation_backends(session)
    project = Repository(session, domain.Project).add(domain.Project(name="orbit-test"))
    mjcf = Repository(session, domain.Artifact).add(
        domain.Artifact(kind="mjcf_bundle", relative_path="p/original/robot.xml", size_bytes=10, sha256=SHA)
    )
    compiled = Repository(session, domain.Artifact).add(
        domain.Artifact(kind="compiled_mjcf", relative_path="p/rev/compiled.xml", size_bytes=12, sha256=SHA)
    )
    robot = Repository(session, domain.RobotModel).add(
        domain.RobotModel(project_id=project.id, name="microduck", base_asset_bundle_id=mjcf.id)
    )
    mrev = Repository(session, domain.ModelRevision).add(
        domain.ModelRevision(
            model_id=robot.id,
            revision_number=1,
            compiled_mjcf_artifact_id=compiled.id,
            content_sha256=SHA,
            created_by="gui",
        )
    )
    task = Repository(session, domain.TaskDefinition).add(domain.TaskDefinition(project_id=project.id, name="walk"))
    trev = Repository(session, domain.TaskRevision).add(
        domain.TaskRevision(
            task_id=task.id,
            revision_number=1,
            control_dt=0.02,
            decimation=4,
            commands=[domain.TaskComponentRef(name="vel", component_type="uniform_velocity", params={"x": 0.5})],
            content_sha256=SHA,
        )
    )
    algo = Repository(session, domain.AlgorithmProfile).add(
        domain.AlgorithmProfile(id="ppo_default", algorithm="rsl_rl_ppo", hyperparameters={"learning_rate": 3e-4})
    )
    spec = Repository(session, domain.ExperimentSpec).add(
        domain.ExperimentSpec(
            project_id=project.id,
            name="smoke-spec",
            model_revision_id=mrev.id,
            task_revision_id=trev.id,
            backend_id="mujoco_cpu",
            algorithm_profile_id=algo.id,
            num_envs=64,
            max_iterations=5,
            save_interval=5,
        )
    )
    run = Repository(session, domain.ExperimentRun).add(
        domain.ExperimentRun(
            experiment_spec_id=spec.id,
            kind="smoke",
            status="completed",
            spec_snapshot={"num_envs": 64},
            dependency_versions={"python": "3.12.16"},
            created_by="cli",
        )
    )
    ckpt_file = Repository(session, domain.Artifact).add(
        domain.Artifact(kind="checkpoint_pt", relative_path="p/runs/model_5.pt", size_bytes=99, sha256=SHA)
    )
    ckpt = Repository(session, domain.Checkpoint).add(
        domain.Checkpoint(run_id=run.id, iteration=5, artifact_id=ckpt_file.id, metrics_snapshot={"reward": 1.5})
    )
    evaluation = Repository(session, domain.Evaluation).add(
        domain.Evaluation(checkpoint_id=ckpt.id, num_episodes=2, seed=7, status="completed")
    )
    return {
        "project": project,
        "mjcf": mjcf,
        "compiled": compiled,
        "robot": robot,
        "mrev": mrev,
        "task": task,
        "trev": trev,
        "algo": algo,
        "spec": spec,
        "run": run,
        "ckpt_file": ckpt_file,
        "ckpt": ckpt,
        "evaluation": evaluation,
    }


def test_wal_mode_and_foreign_keys_are_enabled(migrated_engine) -> None:  # type: ignore[no-untyped-def]
    with migrated_engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"
        assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1


def test_all_entities_crud_roundtrip(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        created = _chain(session)

    with session_scope(factory) as session:
        for key, model_type in [
            ("project", domain.Project),
            ("robot", domain.RobotModel),
            ("mrev", domain.ModelRevision),
            ("task", domain.TaskDefinition),
            ("trev", domain.TaskRevision),
            ("algo", domain.AlgorithmProfile),
            ("spec", domain.ExperimentSpec),
            ("run", domain.ExperimentRun),
            ("ckpt", domain.Checkpoint),
            ("evaluation", domain.Evaluation),
            ("mjcf", domain.Artifact),
        ]:
            loaded = Repository(session, model_type).get(created[key].id)
            assert loaded == created[key], key

        assert Repository(session, domain.SimulationBackend).get("mjlab_warp") is not None


def test_update_and_delete(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        created = _chain(session)
        project_id = created["project"].id
        evaluation_id = created["evaluation"].id

    with session_scope(factory) as session:
        updated = Repository(session, domain.Project).update(project_id, name="renamed")
        assert updated.name == "renamed"
        assert Repository(session, domain.Evaluation).delete(evaluation_id) is True
        assert Repository(session, domain.Evaluation).get(evaluation_id) is None

    with session_scope(factory) as session:
        with pytest.raises(EntityNotFound):
            Repository(session, domain.Project).update("prj_00000000000000000000000000", name="x")


def test_unique_active_project_name_is_enforced(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        Repository(session, domain.Project).add(domain.Project(name="dup"))
    with pytest.raises(IntegrityError):
        with session_scope(factory) as session:
            Repository(session, domain.Project).add(domain.Project(name="dup"))

    with session_scope(factory) as session:
        active = Repository(session, domain.Project).find(name="dup")[0]
        Repository(session, domain.Project).update(active.id, archived_at=datetime.now(UTC))
        reused = Repository(session, domain.Project).add(domain.Project(name="dup"))
        assert reused.archived_at is None
        assert Repository(session, domain.Project).get(active.id) is not None


def test_unique_model_revision_number_is_enforced(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        created = _chain(session)
        model_id = created["robot"].id
    with pytest.raises(IntegrityError):
        with session_scope(factory) as session:
            Repository(session, domain.ModelRevision).add(
                domain.ModelRevision(model_id=model_id, revision_number=1, content_sha256=SHA, created_by="gui")
            )


def test_audit_log_crud(factory) -> None:  # type: ignore[no-untyped-def]
    entry = domain.AuditLog(
        actor="mcp",
        tool="update_model_parameters",
        request_hash=SHA,
        diff_summary={"changed": ["mass"]},
        status="dry_run",
    )
    with session_scope(factory) as session:
        Repository(session, domain.AuditLog).add(entry)
    with session_scope(factory) as session:
        assert Repository(session, domain.AuditLog).get(entry.id) == entry
        updated = Repository(session, domain.AuditLog).update(entry.id, status="applied")
        assert updated.status == "applied"
        assert Repository(session, domain.AuditLog).delete(entry.id) is True
    with session_scope(factory) as session:
        assert Repository(session, domain.AuditLog).get(entry.id) is None


def test_unique_robot_model_name_per_project(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        created = _chain(session)
        project_id = created["project"].id
    with pytest.raises(IntegrityError):
        with session_scope(factory) as session:
            Repository(session, domain.RobotModel).add(domain.RobotModel(project_id=project_id, name="microduck"))


def test_unique_task_definition_name_per_project(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        created = _chain(session)
        project_id = created["project"].id
    with pytest.raises(IntegrityError):
        with session_scope(factory) as session:
            Repository(session, domain.TaskDefinition).add(domain.TaskDefinition(project_id=project_id, name="walk"))


def test_unique_task_revision_number_per_task(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        created = _chain(session)
        task_id = created["task"].id
    with pytest.raises(IntegrityError):
        with session_scope(factory) as session:
            Repository(session, domain.TaskRevision).add(
                domain.TaskRevision(task_id=task_id, revision_number=1, control_dt=0.02, decimation=4, content_sha256=SHA)
            )


def test_unique_checkpoint_iteration_per_run(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        created = _chain(session)
        run_id = created["run"].id
        extra_file = Repository(session, domain.Artifact).add(
            domain.Artifact(kind="checkpoint_pt", relative_path="p/runs/model_5_dup.pt", size_bytes=1, sha256=SHA)
        )
    with pytest.raises(IntegrityError):
        with session_scope(factory) as session:
            Repository(session, domain.Checkpoint).add(
                domain.Checkpoint(run_id=run_id, iteration=5, artifact_id=extra_file.id)
            )


def test_unique_artifact_relative_path(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        _chain(session)
    with pytest.raises(IntegrityError):
        with session_scope(factory) as session:
            Repository(session, domain.Artifact).add(
                domain.Artifact(kind="trajectory", relative_path="p/original/robot.xml", size_bytes=1, sha256=SHA)
            )


def test_foreign_key_violation_is_rejected(factory) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(IntegrityError):
        with session_scope(factory) as session:
            Repository(session, domain.RobotModel).add(
                domain.RobotModel(project_id="prj_00000000000000000000000000", name="orphan")
            )


def test_failed_transaction_rolls_back(factory) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(RuntimeError):
        with session_scope(factory) as session:
            Repository(session, domain.Project).add(domain.Project(name="rolled-back"))
            raise RuntimeError("boom")
    with session_scope(factory) as session:
        assert Repository(session, domain.Project).find(name="rolled-back") == []


def test_find_filters_and_paginates(factory) -> None:  # type: ignore[no-untyped-def]
    with session_scope(factory) as session:
        for index in range(3):
            Repository(session, domain.Project).add(domain.Project(name=f"p{index}"))
    with session_scope(factory) as session:
        assert len(Repository(session, domain.Project).find(limit=2)) == 2
        assert len(Repository(session, domain.Project).find(limit=2, offset=2)) == 1
        assert Repository(session, domain.Project).find(name="p1")[0].name == "p1"
        with pytest.raises(ValueError):
            Repository(session, domain.Project).find(no_such_column=1)


def test_datetimes_are_returned_as_utc(factory) -> None:  # type: ignore[no-untyped-def]
    stamp = datetime(2026, 12, 11, 2, 30, tzinfo=UTC)
    with session_scope(factory) as session:
        Repository(session, domain.Project).add(domain.Project(name="tz", created_at=stamp, updated_at=stamp))
    with session_scope(factory) as session:
        loaded = Repository(session, domain.Project).find(name="tz")[0]
        assert loaded.created_at == stamp
        assert loaded.created_at.utcoffset().total_seconds() == 0


def test_schema_columns_match_pydantic_fields() -> None:
    for model_type, table in TABLE_BY_MODEL.items():
        assert set(model_type.model_fields) == set(table.c.keys()), model_type.__name__


def test_every_domain_table_is_created_by_migrations(migrated_engine) -> None:  # type: ignore[no-untyped-def]
    existing = set(inspect(migrated_engine).get_table_names())
    expected = {table.name for table in schema.metadata.sorted_tables}
    assert expected <= existing
    assert "alembic_version" in existing
