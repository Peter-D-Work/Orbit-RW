"""TaskService: create TaskDefinition/TaskRevision and validate against models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from sqlalchemy.orm import Session

from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ActionContract,
    ModelRevision,
    ObservationContract,
    ObservationMapping,
    Project,
    TaskComponentRef,
    TaskDefinition,
    TaskRevision,
    utcnow,
)
from orbit_backend.ids import new_id
from orbit_backend.mjcf.service import CompileFailed, ModelImportService
from orbit_backend.tasks.binding import (
    BindingEvaluation,
    BindingValidationError,
    TaskRoleBinding,
    default_task_role_binding,
    evaluate_role_binding,
    is_binding_empty,
)
from orbit_backend.tasks.debug import (
    MAX_DEBUG_STEPS,
    TaskDebugRejected,
    TaskDebugSession,
    TaskDebugStore,
)
from orbit_backend.tasks.finite import reject_non_finite_components
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.scene import TaskScene, default_task_scene
from orbit_backend.tasks.smoke import run_cpu_smoke
from orbit_backend.tasks.validate import (
    TaskValidationResult,
    bind_walking_template,
    validate_task_against_model,
    walking_task_template,
)

TASK_TEMPLATES: dict[str, str] = {
    "walking": "Portable locomotion MDP with velocity tracking rewards.",
}


@dataclass(frozen=True)
class TaskCreateResult:
    task: TaskDefinition
    revision: TaskRevision
    dry_run: bool = False


@dataclass(frozen=True)
class TaskListItem:
    task: TaskDefinition
    latest_revision: TaskRevision


@dataclass(frozen=True)
class TaskSmokeResult:
    status: Literal["passed", "failed"]
    validation: TaskValidationResult
    steps_run: int
    sim_time: float | None
    error: str | None = None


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
        observation_contracts: list[ObservationContract] | None = None,
        observation_mappings: list[ObservationMapping] | None = None,
        action_contracts: list[ActionContract] | None = None,
        actions: list[TaskComponentRef] | None = None,
        rewards: list[TaskComponentRef] | None = None,
        terminations: list[TaskComponentRef] | None = None,
        events: list[TaskComponentRef] | None = None,
        randomization: list[TaskComponentRef] | None = None,
        curriculum: list[TaskComponentRef] | None = None,
        scene: TaskScene | None = None,
        role_binding: TaskRoleBinding | None = None,
        dry_run: bool = False,
    ) -> TaskCreateResult:
        project = Repository(self._session, Project).get(project_id)
        if project is None:
            raise LookupError(project_id)

        commands = commands or []
        observations = observations or []
        observation_contracts = observation_contracts or []
        observation_mappings = observation_mappings or []
        action_contracts = action_contracts or []
        if observation_contracts and not observations:
            student = next((item for item in observation_contracts if item.role == "student"), None)
            if student is not None:
                observations = list(student.fields)
        actions = actions or []
        rewards = rewards or []
        terminations = terminations or []
        events = events or []
        randomization = randomization or []
        curriculum = curriculum or []
        scene = scene if scene is not None else default_task_scene()
        role_binding = role_binding if role_binding is not None else default_task_role_binding()
        reject_non_finite_components(
            {
                "commands": commands,
                "observations": observations,
                "actions": actions,
                "rewards": rewards,
                "terminations": terminations,
                "events": events,
                "randomization": randomization,
                "curriculum": curriculum,
                **{
                    f"observation_contracts[{i}].fields": list(contract.fields)
                    for i, contract in enumerate(observation_contracts)
                },
            }
        )
        digest = task_content_sha256(
            control_dt=control_dt,
            decimation=decimation,
            commands=commands,
            observations=observations,
            observation_contracts=observation_contracts,
            observation_mappings=observation_mappings,
            action_contracts=action_contracts,
            actions=actions,
            rewards=rewards,
            terminations=terminations,
            events=events,
            randomization=randomization,
            curriculum=curriculum,
            scene=scene,
            role_binding=role_binding,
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
                observation_contracts=observation_contracts,
                observation_mappings=observation_mappings,
                action_contracts=action_contracts,
                actions=actions,
                rewards=rewards,
                terminations=terminations,
                events=events,
                randomization=randomization,
                curriculum=curriculum,
                scene=scene,
                role_binding=role_binding,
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
                observation_contracts=observation_contracts,
                observation_mappings=observation_mappings,
                action_contracts=action_contracts,
                actions=actions,
                rewards=rewards,
                terminations=terminations,
                events=events,
                randomization=randomization,
                curriculum=curriculum,
                scene=scene,
                role_binding=role_binding,
                content_sha256=digest,
            )
        )
        task.updated_at = utcnow()
        return TaskCreateResult(task=task, revision=revision, dry_run=False)

    def list_tasks(self, *, project_id: str) -> list[TaskListItem]:
        project = Repository(self._session, Project).get(project_id)
        if project is None:
            raise LookupError(project_id)
        tasks = Repository(self._session, TaskDefinition).find(project_id=project_id, limit=10_000)
        items: list[TaskListItem] = []
        for task in sorted(tasks, key=lambda item: item.name.lower()):
            revisions = Repository(self._session, TaskRevision).find(task_id=task.id, limit=10_000)
            if not revisions:
                continue
            latest = max(revisions, key=lambda item: item.revision_number)
            items.append(TaskListItem(task=task, latest_revision=latest))
        return items

    def get_revision(self, *, task_id: str, revision_id: str) -> TaskRevision:
        task = Repository(self._session, TaskDefinition).get(task_id)
        if task is None:
            raise LookupError(task_id)
        revision = Repository(self._session, TaskRevision).get(revision_id)
        if revision is None or revision.task_id != task_id:
            raise LookupError(revision_id)
        return revision

    def get_task(self, *, task_id: str) -> TaskDefinition:
        task = Repository(self._session, TaskDefinition).get(task_id)
        if task is None:
            raise LookupError(task_id)
        return task

    def create_revision(
        self,
        *,
        task_id: str,
        parent_revision_id: str,
        scene: TaskScene | None = None,
        role_binding: TaskRoleBinding | None = None,
        validate_model_revision_id: str | None = None,
        artifact_store: Any | None = None,
        control_dt: float | None = None,
        decimation: int | None = None,
        commands: list[TaskComponentRef] | None = None,
        observations: list[TaskComponentRef] | None = None,
        observation_contracts: list[ObservationContract] | None = None,
        observation_mappings: list[ObservationMapping] | None = None,
        action_contracts: list[ActionContract] | None = None,
        actions: list[TaskComponentRef] | None = None,
        rewards: list[TaskComponentRef] | None = None,
        terminations: list[TaskComponentRef] | None = None,
        events: list[TaskComponentRef] | None = None,
        randomization: list[TaskComponentRef] | None = None,
        curriculum: list[TaskComponentRef] | None = None,
        dry_run: bool = False,
    ) -> TaskRevision:
        task = self.get_task(task_id=task_id)
        parent = self.get_revision(task_id=task_id, revision_id=parent_revision_id)
        existing = Repository(self._session, TaskRevision).find(task_id=task_id, limit=10_000)
        next_number = max((item.revision_number for item in existing), default=0) + 1

        next_scene = scene if scene is not None else _as_scene(parent.scene)
        next_control_dt = control_dt if control_dt is not None else parent.control_dt
        next_decimation = decimation if decimation is not None else parent.decimation
        next_commands = commands if commands is not None else list(parent.commands)
        next_observations = observations if observations is not None else list(parent.observations)
        next_observation_contracts = (
            observation_contracts
            if observation_contracts is not None
            else list(parent.observation_contracts)
        )
        next_observation_mappings = (
            observation_mappings
            if observation_mappings is not None
            else list(parent.observation_mappings)
        )
        next_action_contracts = (
            action_contracts if action_contracts is not None else list(parent.action_contracts)
        )
        if observations is not None and observation_contracts is None and next_observation_contracts:
            next_observation_contracts = [
                item.model_copy(update={"fields": list(next_observations)})
                if item.role == "student"
                else item
                for item in next_observation_contracts
            ]
        next_actions = actions if actions is not None else list(parent.actions)
        next_rewards = rewards if rewards is not None else list(parent.rewards)
        next_terminations = terminations if terminations is not None else list(parent.terminations)
        next_events = events if events is not None else list(parent.events)
        next_randomization = randomization if randomization is not None else list(parent.randomization)
        next_curriculum = curriculum if curriculum is not None else list(parent.curriculum)
        next_binding = (
            role_binding if role_binding is not None else _as_binding(parent.role_binding)
        )
        reject_non_finite_components(
            {
                "commands": next_commands,
                "observations": next_observations,
                "actions": next_actions,
                "rewards": next_rewards,
                "terminations": next_terminations,
                "events": next_events,
                "randomization": next_randomization,
                "curriculum": next_curriculum,
                **{
                    f"observation_contracts[{i}].fields": list(contract.fields)
                    for i, contract in enumerate(next_observation_contracts)
                },
            }
        )

        if role_binding is not None and not is_binding_empty(role_binding):
            if not validate_model_revision_id:
                raise ValueError("model_revision_id is required when saving a non-empty role binding")
            if artifact_store is None:
                raise ValueError("artifact_store is required when validating a role binding")
            draft = TaskRevision(
                task_id=task.id,
                revision_number=next_number,
                parent_revision_id=parent.id,
                control_dt=next_control_dt,
                decimation=next_decimation,
                commands=next_commands,
                observations=next_observations,
                observation_contracts=next_observation_contracts,
                observation_mappings=next_observation_mappings,
                action_contracts=next_action_contracts,
                actions=next_actions,
                rewards=next_rewards,
                terminations=next_terminations,
                events=next_events,
                randomization=next_randomization,
                curriculum=next_curriculum,
                scene=next_scene,
                role_binding=next_binding,
                content_sha256="0" * 64,
            )
            evaluation = self.evaluate_role_binding(
                revision=draft,
                model_revision_id=validate_model_revision_id,
                artifact_store=artifact_store,
                binding=role_binding,
            )
            if evaluation.status != "valid":
                raise BindingValidationError(evaluation)
            next_binding = TaskRoleBinding.model_validate(
                {
                    **role_binding.model_dump(mode="json"),
                    "model_revision_id": validate_model_revision_id,
                }
            )

        digest = task_content_sha256(
            control_dt=next_control_dt,
            decimation=next_decimation,
            commands=next_commands,
            observations=next_observations,
            observation_contracts=next_observation_contracts,
            observation_mappings=next_observation_mappings,
            action_contracts=next_action_contracts,
            actions=next_actions,
            rewards=next_rewards,
            terminations=next_terminations,
            events=next_events,
            randomization=next_randomization,
            curriculum=next_curriculum,
            scene=next_scene,
            role_binding=next_binding,
        )
        candidate = TaskRevision(
            task_id=task.id,
            revision_number=next_number,
            parent_revision_id=parent.id,
            control_dt=next_control_dt,
            decimation=next_decimation,
            commands=next_commands,
            observations=next_observations,
            observation_contracts=next_observation_contracts,
            observation_mappings=next_observation_mappings,
            action_contracts=next_action_contracts,
            actions=next_actions,
            rewards=next_rewards,
            terminations=next_terminations,
            events=next_events,
            randomization=next_randomization,
            curriculum=next_curriculum,
            scene=next_scene,
            role_binding=next_binding,
            content_sha256=digest,
        )
        if dry_run:
            return candidate
        revision = Repository(self._session, TaskRevision).add(candidate)
        task.updated_at = utcnow()
        return revision

    def create_from_template(
        self,
        *,
        project_id: str,
        name: str,
        template_id: str,
        base_body: str,
        dry_run: bool = False,
    ) -> TaskCreateResult:
        if template_id not in TASK_TEMPLATES:
            raise ValueError(f"unknown template: {template_id}")
        if not base_body.strip():
            raise ValueError("base_body is required")

        stub = walking_task_template(task_id=new_id("tsk"), content_sha256="0" * 64)
        bound = bind_walking_template(stub, base_body=base_body.strip())
        return self.create_task(
            project_id=project_id,
            name=name,
            control_dt=bound.control_dt,
            decimation=bound.decimation,
            commands=list(bound.commands),
            observations=list(bound.observations),
            actions=list(bound.actions),
            rewards=list(bound.rewards),
            terminations=list(bound.terminations),
            events=list(bound.events),
            randomization=list(bound.randomization),
            curriculum=list(bound.curriculum),
            dry_run=dry_run,
        )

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

    def evaluate_role_binding(
        self,
        *,
        revision: TaskRevision,
        model_revision_id: str,
        artifact_store: Any,
        binding: TaskRoleBinding | None = None,
    ) -> BindingEvaluation:
        model_revision = Repository(self._session, ModelRevision).get(model_revision_id)
        if model_revision is None:
            raise LookupError(model_revision_id)

        importer = ModelImportService(self._session, artifact_store)
        inspected = importer.get_revision(
            model_id=model_revision.model_id, revision_id=model_revision_id
        )
        effective_binding = binding if binding is not None else _as_binding(revision.role_binding)
        task_validation = validate_task_against_model(
            revision,
            inspected.structure,
            plugins_root=self._plugins_root,
            role_binding=effective_binding,
        )
        return evaluate_role_binding(
            effective_binding,
            inspected.structure,
            task=revision,
            observation_dim=task_validation.observation_dim,
            action_dim=task_validation.action_dim,
        )

    def role_binding_status(
        self,
        *,
        task_id: str,
        revision_id: str,
        model_revision_id: str,
        artifact_store: Any,
        binding: TaskRoleBinding | None = None,
    ) -> BindingEvaluation:
        revision = self.get_revision(task_id=task_id, revision_id=revision_id)
        return self.evaluate_role_binding(
            revision=revision,
            model_revision_id=model_revision_id,
            artifact_store=artifact_store,
            binding=binding,
        )

    def role_binding_suggestions(
        self,
        *,
        model_revision_id: str,
        artifact_store: Any,
    ) -> dict[str, Any]:
        from orbit_backend.tasks.binding import suggest_role_binding

        model_revision = Repository(self._session, ModelRevision).get(model_revision_id)
        if model_revision is None:
            raise LookupError(model_revision_id)
        importer = ModelImportService(self._session, artifact_store)
        inspected = importer.get_revision(
            model_id=model_revision.model_id, revision_id=model_revision_id
        )
        return suggest_role_binding(inspected.structure)

    def open_debug_session(
        self,
        *,
        task_id: str,
        revision_id: str,
        model_revision_id: str,
        artifact_store: Any,
        debug_store: TaskDebugStore,
        max_steps: int = MAX_DEBUG_STEPS,
    ) -> TaskDebugSession:
        revision = self.get_revision(task_id=task_id, revision_id=revision_id)
        binding = _as_binding(revision.role_binding)
        if is_binding_empty(binding):
            raise TaskDebugRejected("role_binding is required before single-environment debug")

        evaluation = self.evaluate_role_binding(
            revision=revision,
            model_revision_id=model_revision_id,
            artifact_store=artifact_store,
            binding=binding,
        )
        if evaluation.status != "valid":
            missing = "; ".join(item.message for item in evaluation.diagnostics if item.level == "ERROR")
            raise TaskDebugRejected(f"role_binding invalid for model revision: {missing}")

        model_revision = Repository(self._session, ModelRevision).get(model_revision_id)
        if model_revision is None:
            raise LookupError(model_revision_id)
        importer = ModelImportService(self._session, artifact_store)
        try:
            model = importer.compile_for_simulation(
                model_id=model_revision.model_id,
                revision_id=model_revision_id,
            )
        except CompileFailed as exc:
            raise TaskDebugRejected(f"model compile failed: {exc}") from exc

        session = TaskDebugSession(
            model_id=model_revision.model_id,
            model_revision_id=model_revision_id,
            task_id=task_id,
            task_revision_id=revision_id,
            task=revision,
            scene=_as_scene(revision.scene),
            binding=binding,
            model=model,
            max_steps=max_steps,
        )
        return debug_store.put(session)

    def run_smoke(
        self,
        *,
        task_id: str,
        revision_id: str,
        model_revision_id: str,
        artifact_store: Any,
        steps: int = 16,
    ) -> TaskSmokeResult:
        revision = self.get_revision(task_id=task_id, revision_id=revision_id)
        validation = self.validate_revision(
            task_id=task_id,
            revision_id=revision_id,
            model_revision_id=model_revision_id,
            artifact_store=artifact_store,
        )
        if validation.status != "valid":
            return TaskSmokeResult(
                status="failed",
                validation=validation,
                steps_run=0,
                sim_time=None,
                error="validation_failed",
            )

        model_revision = Repository(self._session, ModelRevision).get(model_revision_id)
        if model_revision is None:
            raise LookupError(model_revision_id)

        importer = ModelImportService(self._session, artifact_store)
        try:
            model = importer.compile_for_simulation(
                model_id=model_revision.model_id,
                revision_id=model_revision_id,
            )
        except CompileFailed as exc:
            return TaskSmokeResult(
                status="failed",
                validation=validation,
                steps_run=0,
                sim_time=None,
                error=str(exc),
            )

        try:
            probe = run_cpu_smoke(model=model, scene=_as_scene(revision.scene), steps=steps)
        except Exception as exc:  # noqa: BLE001 — surface any CPU probe failure to the studio
            return TaskSmokeResult(
                status="failed",
                validation=validation,
                steps_run=0,
                sim_time=None,
                error=f"{type(exc).__name__}: {exc}",
            )

        return TaskSmokeResult(
            status="passed",
            validation=validation,
            steps_run=probe.steps,
            sim_time=probe.sim_time,
            error=None,
        )


def _as_scene(value: Any) -> TaskScene:
    if isinstance(value, TaskScene):
        return value
    return TaskScene.model_validate(value)


def _as_binding(value: Any) -> TaskRoleBinding:
    if isinstance(value, TaskRoleBinding):
        return value
    return TaskRoleBinding.model_validate(value)
