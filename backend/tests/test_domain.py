from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from orbit_backend.domain import (
    Artifact,
    ExperimentRun,
    ModelRevision,
    ParameterOverride,
    Project,
    RobotModel,
)

SHA = "a" * 64


def test_defaults_generate_prefixed_ids_and_utc_timestamps() -> None:
    project = Project(name="arm")
    assert project.id.startswith("prj_")
    assert project.created_at.tzinfo is not None


def test_invalid_id_prefix_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Project(id="mdl_00000000000000000000000000", name="arm")


def test_reference_id_must_match_target_prefix() -> None:
    project = Project(name="arm")
    with pytest.raises(ValidationError):
        RobotModel(project_id=project.id.replace("prj_", "mdl_"), name="m")


def test_unknown_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Project(name="arm", unexpected="x")  # type: ignore[call-arg]


def test_model_revision_is_immutable() -> None:
    revision = ModelRevision(
        model_id="mdl_00000000000000000000000000",
        revision_number=1,
        content_sha256=SHA,
        created_by="gui",
        overrides=[ParameterOverride(target_type="body", target_name="base", attribute="mass", value=1.2)],
    )
    with pytest.raises(ValidationError):
        revision.revision_number = 2  # type: ignore[misc]


def test_revision_number_must_be_positive() -> None:
    with pytest.raises(ValidationError):
        ModelRevision(
            model_id="mdl_00000000000000000000000000",
            revision_number=0,
            content_sha256=SHA,
            created_by="cli",
        )


def test_run_status_is_restricted_to_state_machine_values() -> None:
    with pytest.raises(ValidationError):
        ExperimentRun(
            experiment_spec_id="exp_00000000000000000000000000",
            kind="train",
            status="done",  # type: ignore[arg-type]
            spec_snapshot={},
            dependency_versions={},
            created_by="gui",
        )


@pytest.mark.parametrize(
    "bad_path",
    ["../escape.bin", "/etc/passwd", "a/../../b", "C:/x", "a\\b"],
)
def test_artifact_model_rejects_uncontained_paths(bad_path: str) -> None:
    with pytest.raises(ValidationError):
        Artifact(kind="compiled_mjcf", relative_path=bad_path, size_bytes=1, sha256=SHA)


def test_artifact_timestamp_roundtrip_preserves_timezone() -> None:
    artifact = Artifact(
        kind="compiled_mjcf",
        relative_path="models/a.xml",
        size_bytes=1,
        sha256=SHA,
        created_at=datetime(2026, 12, 11, 10, 0, tzinfo=UTC),
    )
    assert artifact.created_at.utcoffset().total_seconds() == 0
