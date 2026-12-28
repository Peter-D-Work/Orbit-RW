"""Teacher Import and Policy Artifact registry."""

from __future__ import annotations

import hashlib
import os
import stat
from typing import Any

from sqlalchemy.orm import Session

from orbit_backend.config import Settings
from orbit_backend.db.repository import Repository
from orbit_backend.ids import new_id
from orbit_backend.domain import (
    Artifact,
    Checkpoint,
    CreatedBy,
    ExperimentRun,
    ExperimentSpec,
    ModelRevision,
    PolicyArtifact,
    Project,
    RobotModel,
    StudentInitialization,
    TeacherStudentMapping,
    utcnow,
)
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.storage.errors import ArtifactConflict, InvalidArtifactPath, PathContainmentViolation
from orbit_backend.teachers.errors import (
    FrozenTeacherError,
    TeacherConfigError,
    TeacherConfirmationRequired,
    TeacherNotFound,
)
from orbit_backend.teachers.validate import (
    parse_action_contract,
    parse_network_architecture,
    parse_normalization,
    parse_observation_contract,
    require_joint_pos_semantics,
    require_matching_actions,
)
from orbit_backend.training.errors import CheckpointNotFound


class TeacherRegistryService:
    def __init__(
        self,
        session: Session,
        *,
        settings: Settings,
        artifact_store: ArtifactStore,
    ) -> None:
        self._session = session
        self._settings = settings
        self._store = artifact_store

    def list_teachers(self, project_id: str) -> list[dict[str, Any]]:
        self._require_project(project_id)
        rows = Repository(self._session, PolicyArtifact).find(project_id=project_id, limit=10_000)
        return [self._public(row) for row in rows]

    def get_teacher(self, artifact_id: str) -> dict[str, Any]:
        return self._public(self._require_artifact(artifact_id))

    def freeze_teacher(self, artifact_id: str) -> dict[str, Any]:
        artifact = self._require_artifact(artifact_id)
        self._protect_weights(artifact.checkpoint_relative_path)
        updated = Repository(self._session, PolicyArtifact).update(
            artifact.id,
            frozen=True,
            updated_at=utcnow(),
        )
        return self._public(updated)

    def import_teacher(
        self,
        *,
        project_id: str,
        payload: dict[str, Any],
        created_by: CreatedBy,
        file_bytes: bytes | None = None,
        original_name: str | None = None,
    ) -> dict[str, Any]:
        self._require_project(project_id)
        observation = parse_observation_contract(payload.get("observation_contract"))
        require_joint_pos_semantics(observation)
        action = parse_action_contract(payload.get("action_contract"))
        normalization = parse_normalization(
            payload.get("normalization"),
            dimension=observation.declared_dimension or 0,
        )
        architecture = parse_network_architecture(payload.get("network_architecture"))

        student_action_raw = payload.get("student_action_contract")
        compatibility = "unknown"
        if student_action_raw is not None:
            student_action = parse_action_contract(student_action_raw)
            require_matching_actions(action, student_action)
            compatibility = "compatible"

        checkpoint_id = payload.get("checkpoint_id")
        source_kind = "workspace_checkpoint" if checkpoint_id else "external_file"
        if source_kind == "external_file":
            self._require_external_confirmation(payload, created_by=created_by)
            if not file_bytes:
                raise TeacherConfigError("external teacher import requires a checkpoint file")
            source_bytes = file_bytes
            source_checkpoint_id = None
            source_experiment_id = payload.get("source_experiment_id")
            model_identity = payload.get("model_identity")
            model_revision_id = payload.get("model_revision_id")
            original_path = None
            original_hash = hashlib.sha256(source_bytes).hexdigest()
        else:
            source_bytes, meta = self._read_workspace_checkpoint(str(checkpoint_id), project_id)
            source_checkpoint_id = meta["checkpoint_id"]
            source_experiment_id = meta["experiment_id"]
            model_identity = payload.get("model_identity") or meta["model_id"]
            model_revision_id = payload.get("model_revision_id") or meta["model_revision_id"]
            original_path = meta["path"]
            original_hash = meta["sha256"]
            original_bytes = original_path.read_bytes()
            if original_bytes != source_bytes:
                raise TeacherConfigError("checkpoint file changed during import")

        if not model_identity or not model_revision_id:
            raise TeacherConfigError("model_identity and model_revision_id are required")
        self._require_model(str(model_identity), str(model_revision_id), project_id)
        if source_experiment_id:
            self._require_experiment(str(source_experiment_id), project_id)

        expected_hash = payload.get("file_hash")
        digest = hashlib.sha256(source_bytes).hexdigest()
        if expected_hash and expected_hash != digest:
            raise TeacherConfigError("file_hash does not match checkpoint bytes")
        if digest != original_hash:
            raise TeacherConfigError("file_hash does not match source checkpoint")

        previous = self._latest_same_file(project_id, digest)
        version = 1 if previous is None else previous.version + 1
        lineage = [] if previous is None else [*previous.lineage, previous.id]
        name = str(payload.get("name") or (previous.name if previous is not None else f"teacher-{digest[:8]}"))

        artifact_id = new_id("par")
        relative_path = f"{project_id}/teachers/{artifact_id}/v{version}/checkpoint.pt"
        stored = self._store.write_bytes_atomic(relative_path, source_bytes)
        if stored.sha256 != digest:
            self._store.discard(relative_path)
            raise TeacherConfigError("stored teacher hash does not match source file")
        self._protect_weights(relative_path)

        artifact_row = Artifact(
            kind="checkpoint_pt",
            relative_path=relative_path,
            size_bytes=stored.size_bytes,
            sha256=stored.sha256,
            owner_type="policy_artifact",
            owner_id=artifact_id,
        )
        record = PolicyArtifact(
            id=artifact_id,
            project_id=project_id,
            name=name,
            model_identity=str(model_identity),
            model_revision_id=str(model_revision_id),
            observation_contract=observation.model_dump(mode="json"),
            action_contract=action.model_dump(mode="json"),
            normalization=normalization.model_dump(mode="json"),
            network_architecture=architecture.model_dump(mode="json"),
            checkpoint_artifact_id=artifact_row.id,
            checkpoint_relative_path=relative_path,
            source_experiment_id=str(source_experiment_id) if source_experiment_id else None,
            source_checkpoint_id=source_checkpoint_id,
            source_kind=source_kind,  # type: ignore[arg-type]
            version=version,
            file_hash=stored.sha256,
            compatibility_status=compatibility,  # type: ignore[arg-type]
            frozen=True,
            parent_artifact_id=None if previous is None else previous.id,
            lineage=lineage,
        )
        try:
            Repository(self._session, Artifact).add(artifact_row)
            Repository(self._session, PolicyArtifact).add(record)
        except Exception:
            self._store.discard(relative_path)
            raise

        if original_path is not None:
            after = original_path.read_bytes()
            after_hash = hashlib.sha256(after).hexdigest()
            if after != source_bytes or after_hash != original_hash:
                raise TeacherConfigError("historical checkpoint file was modified during import")
        return self._public(record)

    def create_mapping(
        self,
        *,
        project_id: str,
        teacher_artifact_id: str,
        student_observation_contract: dict[str, Any],
        student_action_contract: dict[str, Any],
    ) -> dict[str, Any]:
        teacher = self._require_artifact(teacher_artifact_id)
        if teacher.project_id != project_id:
            raise TeacherConfigError("teacher artifact belongs to another project")
        teacher_obs = parse_observation_contract(teacher.observation_contract)
        student_obs = parse_observation_contract(student_observation_contract)
        teacher_action = parse_action_contract(teacher.action_contract)
        student_action = parse_action_contract(student_action_contract)
        try:
            require_matching_actions(teacher_action, student_action)
        except Exception:
            Repository(self._session, PolicyArtifact).update(
                teacher.id,
                compatibility_status="incompatible",
                updated_at=utcnow(),
            )
            raise
        mapping = TeacherStudentMapping(
            project_id=project_id,
            teacher_artifact_id=teacher.id,
            teacher_observation_contract=teacher_obs.model_dump(mode="json"),
            student_observation_contract=student_obs.model_dump(mode="json"),
            teacher_action_contract=teacher_action.model_dump(mode="json"),
            student_action_contract=student_action.model_dump(mode="json"),
            compatibility_status="compatible",
        )
        Repository(self._session, TeacherStudentMapping).add(mapping)
        Repository(self._session, PolicyArtifact).update(
            teacher.id,
            compatibility_status="compatible",
            updated_at=utcnow(),
        )
        return mapping.model_dump(mode="json")

    def list_mappings(self, project_id: str) -> list[dict[str, Any]]:
        self._require_project(project_id)
        rows = Repository(self._session, TeacherStudentMapping).find(project_id=project_id, limit=10_000)
        return [row.model_dump(mode="json") for row in rows]

    def record_student_initialization(
        self,
        *,
        project_id: str,
        student_experiment_id: str,
        policy_artifact_id: str,
    ) -> dict[str, Any]:
        teacher = self._require_artifact(policy_artifact_id)
        if teacher.project_id != project_id:
            raise TeacherConfigError("teacher artifact belongs to another project")
        if not teacher.frozen:
            raise FrozenTeacherError("student initialization requires a frozen teacher artifact")
        if teacher.compatibility_status == "incompatible":
            raise TeacherConfigError("incompatible teacher cannot be used for student initialization")
        self._require_experiment(student_experiment_id, project_id)
        record = StudentInitialization(
            project_id=project_id,
            student_experiment_id=student_experiment_id,
            policy_artifact_id=policy_artifact_id,
        )
        Repository(self._session, StudentInitialization).add(record)
        return record.model_dump(mode="json")

    def list_student_initializations(self, project_id: str) -> list[dict[str, Any]]:
        self._require_project(project_id)
        rows = Repository(self._session, StudentInitialization).find(project_id=project_id, limit=10_000)
        return [row.model_dump(mode="json") for row in rows]

    def rewrite_teacher_weights(self, artifact_id: str, _data: bytes) -> None:
        artifact = self._require_artifact(artifact_id)
        if artifact.frozen:
            raise FrozenTeacherError("frozen teacher weights cannot be rewritten by a training entry")
        raise FrozenTeacherError("teacher weights are immutable")

    def _public(self, artifact: PolicyArtifact) -> dict[str, Any]:
        payload = artifact.model_dump(mode="json")
        payload["checkpoint"] = artifact.checkpoint_relative_path
        payload["model_identity"] = artifact.model_identity
        payload["model_revision"] = artifact.model_revision_id
        payload["source_experiment"] = artifact.source_experiment_id
        return payload

    def _require_project(self, project_id: str) -> Project:
        project = Repository(self._session, Project).get(project_id)
        if project is None:
            raise TeacherNotFound(f"project not found: {project_id}")
        return project

    def _require_artifact(self, artifact_id: str) -> PolicyArtifact:
        artifact = Repository(self._session, PolicyArtifact).get(artifact_id)
        if artifact is None:
            raise TeacherNotFound(f"teacher artifact not found: {artifact_id}")
        return artifact

    def _require_model(self, model_id: str, revision_id: str, project_id: str) -> None:
        model = Repository(self._session, RobotModel).get(model_id)
        revision = Repository(self._session, ModelRevision).get(revision_id)
        if model is None or model.project_id != project_id:
            raise TeacherConfigError("model_identity does not belong to this project")
        if revision is None or revision.model_id != model_id:
            raise TeacherConfigError("model_revision_id does not match model_identity")

    def _require_experiment(self, experiment_id: str, project_id: str) -> ExperimentSpec:
        spec = Repository(self._session, ExperimentSpec).get(experiment_id)
        if spec is None or spec.project_id != project_id:
            raise TeacherConfigError("source experiment does not belong to this project")
        return spec

    def _latest_same_file(self, project_id: str, file_hash: str) -> PolicyArtifact | None:
        rows = Repository(self._session, PolicyArtifact).find(
            project_id=project_id,
            file_hash=file_hash,
            limit=10_000,
        )
        if not rows:
            return None
        return max(rows, key=lambda item: item.version)

    def _read_workspace_checkpoint(
        self,
        checkpoint_id: str,
        project_id: str,
    ) -> tuple[bytes, dict[str, Any]]:
        checkpoint = Repository(self._session, Checkpoint).get(checkpoint_id)
        if checkpoint is None:
            raise CheckpointNotFound(f"checkpoint not found: {checkpoint_id}")
        run = Repository(self._session, ExperimentRun).get(checkpoint.run_id)
        if run is None:
            raise TeacherConfigError("checkpoint source run missing")
        spec = Repository(self._session, ExperimentSpec).get(run.experiment_spec_id)
        if spec is None or spec.project_id != project_id:
            raise TeacherConfigError("checkpoint does not belong to this project")
        artifact = Repository(self._session, Artifact).get(checkpoint.artifact_id)
        if artifact is None or artifact.kind != "checkpoint_pt":
            raise TeacherConfigError("invalid checkpoint artifact")
        try:
            path = self._store.resolve(artifact.relative_path)
            data = path.read_bytes()
        except (OSError, InvalidArtifactPath, PathContainmentViolation) as exc:
            raise TeacherConfigError("checkpoint file unavailable") from exc
        digest = hashlib.sha256(data).hexdigest() if data else ""
        if not data or digest != artifact.sha256:
            raise TeacherConfigError("checkpoint digest mismatch")
        revision = Repository(self._session, ModelRevision).get(spec.model_revision_id)
        if revision is None:
            raise TeacherConfigError("model revision missing")
        return data, {
            "checkpoint_id": checkpoint.id,
            "experiment_id": spec.id,
            "model_id": revision.model_id,
            "model_revision_id": spec.model_revision_id,
            "path": path,
            "sha256": digest,
        }

    def _require_external_confirmation(self, payload: dict[str, Any], *, created_by: CreatedBy) -> None:
        confirmed = bool(payload.get("confirm_external"))
        if created_by == "mcp" or not confirmed:
            raise TeacherConfirmationRequired(
                "importing external teacher weights requires explicit user confirmation"
            )

    def _protect_weights(self, relative_path: str) -> None:
        path = self._store.resolve(relative_path)
        try:
            os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        except OSError:
            return
