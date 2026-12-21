"""Generic repository mapping Pydantic domain models to SQLAlchemy tables."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel
from sqlalchemy import DateTime, Table, delete, insert, select, update
from sqlalchemy.orm import Session

from orbit_backend import domain
from orbit_backend.db import schema

ModelT = TypeVar("ModelT", bound=BaseModel)

TABLE_BY_MODEL: dict[type[BaseModel], Table] = {
    domain.Project: schema.projects,
    domain.RobotModel: schema.robot_models,
    domain.ModelRevision: schema.model_revisions,
    domain.TaskDefinition: schema.task_definitions,
    domain.TaskRevision: schema.task_revisions,
    domain.SimulationBackend: schema.simulation_backends,
    domain.AlgorithmProfile: schema.algorithm_profiles,
    domain.ExperimentSpec: schema.experiment_specs,
    domain.ExperimentRun: schema.experiment_runs,
    domain.Checkpoint: schema.checkpoints,
    domain.EvaluationProtocol: schema.evaluation_protocols,
    domain.Evaluation: schema.evaluations,
    domain.Artifact: schema.artifacts,
    domain.Policy: schema.policies,
    domain.PolicyArtifact: schema.policy_artifacts,
    domain.TeacherStudentMapping: schema.teacher_student_mappings,
    domain.StudentInitialization: schema.student_initializations,
    domain.AuditLog: schema.audit_logs,
}


class EntityNotFound(LookupError):
    pass


def _to_db_value(value: Any) -> Any:
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            return value.astimezone(UTC).replace(tzinfo=None)
        return value
    return value


def _from_db_value(value: Any) -> Any:
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


class Repository(Generic[ModelT]):
    """CRUD for one domain model type within a caller-owned session/transaction."""

    def __init__(self, session: Session, model_type: type[ModelT]) -> None:
        self._session = session
        self._model = model_type
        self._table = TABLE_BY_MODEL[model_type]

    @property
    def table(self) -> Table:
        return self._table

    def add(self, entity: ModelT) -> ModelT:
        self._session.execute(insert(self._table).values(self._row_for(entity)))
        return entity

    def get(self, entity_id: str) -> ModelT | None:
        row = self._session.execute(
            select(self._table).where(self._table.c.id == entity_id)
        ).mappings().first()
        return None if row is None else self._entity_for(row)

    def find(self, *, limit: int = 100, offset: int = 0, **filters: Any) -> list[ModelT]:
        query = select(self._table)
        for column_name, value in filters.items():
            if column_name not in self._table.c:
                raise ValueError(f"unknown column for {self._table.name}: {column_name}")
            query = query.where(self._table.c[column_name] == _to_db_value(value))
        query = query.order_by(self._table.c.id).limit(limit).offset(offset)
        rows = self._session.execute(query).mappings().all()
        return [self._entity_for(row) for row in rows]

    def update(self, entity_id: str, **changes: Any) -> ModelT:
        for column_name in changes:
            if column_name not in self._table.c or column_name == "id":
                raise ValueError(f"cannot update column {column_name} on {self._table.name}")
        if changes:
            values = {key: _to_db_value(value) for key, value in changes.items()}
            result = self._session.execute(
                update(self._table).where(self._table.c.id == entity_id).values(**values)
            )
            if result.rowcount != 1:
                raise EntityNotFound(f"{self._table.name} {entity_id} not found")
        entity = self.get(entity_id)
        if entity is None:
            raise EntityNotFound(f"{self._table.name} {entity_id} not found")
        return entity

    def delete(self, entity_id: str) -> bool:
        result = self._session.execute(delete(self._table).where(self._table.c.id == entity_id))
        return result.rowcount == 1

    def _row_for(self, entity: ModelT) -> dict[str, Any]:
        return {key: _to_db_value(value) for key, value in entity.model_dump().items()}

    def _entity_for(self, row: Any) -> ModelT:
        data = dict(row)
        for column in self._table.columns:
            if isinstance(column.type, DateTime) and data.get(column.name) is not None:
                data[column.name] = _from_db_value(data[column.name])
        return self._model.model_validate(data)
