"""TaskService: create TaskDefinition/TaskRevision and validate against models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ModelRevision,
    Project,
    TaskComponentRef,
    TaskDefinition,
    TaskRevision,
    utcnow,
)
from orbit_backend.mjcf.service import ModelImportService
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.validate import TaskValidationResult, validate_task_against_model


@dataclass(frozen=True)
class TaskCreateResult:
    task: TaskDefinition
    revision: TaskRevision
    dry_run: bool = False


class TaskService:
    def __init__(self, session: Session, *, plugins_root: Path) -> None:
        self._session = session
        self._plugins_root = plugins_root

    def create_task(
        self,
        *,
        project_id: str,
        name: str,
        control_dt: float,
        decimation: int,
        commands: list[TaskComponentRef] | None = None,
        observations: list[TaskComponentRef] | None = None,
        actions: list[TaskComponentRef] | None = None,
        rewards: list[TaskComponentRef] | None = None,
        terminations: list[TaskComponentRef] | None = None,
        events: list[TaskComponentRef] | None = None,
        randomization: list[TaskComponentRef] | None = None,
        curriculum: list[TaskComponentRef] | None = None,
        dry_run: bool = False,
    ) -> TaskCreateResult:
        project = Repository(self._session, Project).get(project_id)
        if project is None:
            raise LookupError(project_id)

        commands = commands or []
        observations = observations or []
        actions = actions or []
        rewards = rewards or []
        terminations = terminations or []
        events = events or []
        randomization = randomization or []
        curriculum = curriculum or []
        digest = task_content_sha256(
            control_dt=control_dt,
            decimation=decimation,
            commands=commands,
            observations=observations,
            actions=actions,
            rewards=rewards,
            terminations=terminations,
            events=events,
            randomization=randomization,
            curriculum=curriculum,
        )

        if dry_run:
            task = TaskDefinition(project_id=project_id, name=name)
            revision = TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=control_dt,
                decimation=decimation,
                commands=commands,
                observations=observations,
                actions=actions,
                rewards=rewards,
                terminations=terminations,
                events=events,
                randomization=randomization,
                curriculum=curriculum,
                content_sha256=digest,
            )
            return TaskCreateResult(task=task, revision=revision, dry_run=True)

        task = Repository(self._session, TaskDefinition).add(
            TaskDefinition(project_id=project_id, name=name)
        )
        revision = Repository(self._session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=control_dt,
                decimation=decimation,
                commands=commands,
                observations=observations,
                actions=actions,
                rewards=rewards,
                terminations=terminations,
                events=events,
                randomization=randomization,
                curriculum=curriculum,
                content_sha256=digest,
            )
        )
        task.updated_at = utcnow()
        return TaskCreateResult(task=task, revision=revision, dry_run=False)

    def get_revision(self, *, task_id: str, revision_id: str) -> TaskRevision:
        task = Repository(self._session, TaskDefinition).get(task_id)
        if task is None:
            raise LookupError(task_id)
        revision = Repository(self._session, TaskRevision).get(revision_id)
        if revision is None or revision.task_id != task_id:
            raise LookupError(revision_id)
        return revision

    def validate_revision(
        self,
        *,
        task_id: str,
        revision_id: str,
        model_revision_id: str,
        artifact_store: Any,
    ) -> TaskValidationResult:
        revision = self.get_revision(task_id=task_id, revision_id=revision_id)
        model_revision = Repository(self._session, ModelRevision).get(model_revision_id)
        if model_revision is None:
            raise LookupError(model_revision_id)

        importer = ModelImportService(self._session, artifact_store)
        inspected = importer.get_revision(
            model_id=model_revision.model_id, revision_id=model_revision_id
        )
        return validate_task_against_model(
            revision,
            inspected.structure,
            plugins_root=self._plugins_root,
        )
