import json

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import IntegrityError

from orbit_backend.db.migrate import alembic_config
from orbit_backend.db.schema import metadata


def test_migrations_match_sqlalchemy_metadata(migrated_engine) -> None:  # type: ignore[no-untyped-def]
    with migrated_engine.connect() as connection:
        context = MigrationContext.configure(connection)
        diff = compare_metadata(context, metadata)
    assert diff == []


def test_migration_0011_dedupes_running_resume_children(tmp_path) -> None:  # type: ignore[no-untyped-def]
    db_path = tmp_path / "dirty.sqlite"
    url = f"sqlite:///{db_path}"
    config = alembic_config(url)
    command.upgrade(config, "0010")
    engine = create_engine(url)
    insert_sql = text(
        """
        INSERT INTO evaluations (
            id, checkpoint_id, policy_artifact_id, protocol_id,
            resumed_from_evaluation_id, num_episodes, seed, status,
            summary_metrics, protocol_result, trajectory_artifact_id,
            video_artifact_id, forensics_artifact_id, created_at
        ) VALUES (
            :id, NULL, NULL, NULL, :resumed_from, 1, 7, :status,
            :summary, NULL, NULL, NULL, NULL, :created_at
        )
        """
    )
    rows = [
        {"id": "evl_src1", "resumed_from": None, "status": "failed", "summary": "{}", "created_at": "2026-12-20 00:00:00.000000"},
        {"id": "evl_old", "resumed_from": "evl_src1", "status": "running", "summary": json.dumps({"reward": 1.5}), "created_at": "2026-12-21 00:00:00.000000"},
        {"id": "evl_new", "resumed_from": "evl_src1", "status": "running", "summary": json.dumps({"reward": 2.0}), "created_at": "2026-12-22 00:00:00.000000"},
        {"id": "evl_other", "resumed_from": "evl_src2", "status": "running", "summary": "{}", "created_at": "2026-12-21 00:00:00.000000"},
    ]
    with engine.begin() as conn:
        for row in rows:
            conn.execute(insert_sql, row)
    engine.dispose()

    command.upgrade(config, "head")
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            statuses = {
                row[0]: (row[1], row[2])
                for row in conn.execute(
                    text("SELECT id, status, summary_metrics FROM evaluations")
                ).fetchall()
            }
        assert statuses["evl_new"][0] == "running"
        assert statuses["evl_other"][0] == "running"
        old_status, old_summary_raw = statuses["evl_old"]
        assert old_status == "interrupted"
        old_summary = old_summary_raw if isinstance(old_summary_raw, dict) else json.loads(old_summary_raw)
        assert old_summary == {
            "reward": 1.5,
            "interrupted": True,
            "resumable": True,
            "error": "interrupted by server restart",
        }
        indexes = {index["name"]: index for index in inspect(engine).get_indexes("evaluations")}
        assert indexes["uq_evaluations_resumed_from_running"]["unique"] == 1
        with pytest.raises(IntegrityError):
            with engine.begin() as conn:
                conn.execute(
                    insert_sql,
                    {
                        "id": "evl_dup",
                        "resumed_from": "evl_src1",
                        "status": "running",
                        "summary": "{}",
                        "created_at": "2026-12-23 00:00:00.000000",
                    },
                )
    finally:
        engine.dispose()
