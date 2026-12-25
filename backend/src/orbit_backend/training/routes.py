"""REST routes for Training Studio / Experiment Manager."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Body, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.agent.audit import record_audit, resolve_actor
from orbit_backend.db.engine import session_scope
from orbit_backend.domain import (
    AlgorithmId,
    AlgorithmProfile,
    Checkpoint,
    CreatedBy,
    ExperimentRun,
    ExperimentSpec,
    RunKind,
)
from orbit_backend.training.algorithms import get_algorithm_kind, list_registered_algorithms
from orbit_backend.training.errors import TrainingError
from orbit_backend.training.profiles import create_algorithm_profile, get_algorithm_profile
from orbit_backend.training.service import ExperimentService

router = APIRouter(prefix="/api/v1", tags=["training"])


class AlgorithmProfileCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: AlgorithmId | None = None
    algorithm: str = Field(min_length=1, max_length=64)
    hyperparameters: dict[str, Any]
    parent_profile_id: AlgorithmId | None = None
    dry_run: bool = False


class ExperimentCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200)
    model_revision_id: str
    task_revision_id: str
    backend_id: Literal["mujoco_cpu", "mjlab_warp"] = "mjlab_warp"
    algorithm_profile_id: str = "ppo_default"
    algorithm: str | None = None
    num_envs: int = Field(default=512, ge=1, le=65536)
    max_iterations: int = Field(default=1000, ge=1)
    save_interval: int = Field(default=50, ge=1)
    seed: int = 42


class DistillationTeacherIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expert_id: str
    policy_artifact_id: str


class RunCreateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: RunKind
    created_by: CreatedBy = "gui"
    resume_checkpoint_id: str | None = None
    warm_start_checkpoint_id: str | None = None
    warm_start_teacher_artifact_id: str | None = None
    parent_run_id: str | None = None
    approve: bool = False
    teachers: list[DistillationTeacherIn] | None = None
    expert_rule_config: dict[str, Any] | None = None


class TeacherImportIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str
    name: str | None = None
    observation_contract: dict | None = None
    action_contract: dict | None = None
    normalization: dict | None = None
    network_architecture: dict | None = None
    student_action_contract: dict | None = None
    file_hash: str | None = None


class ApproveRunIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: CreatedBy = "gui"
    approval_token: str | None = None
    comment: str = ""


class RejectRunIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: CreatedBy = "gui"
    reason: str = ""


class ResumeRunIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_id: str | None = None
    created_by: CreatedBy = "gui"


class CompareIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_ids: list[str] = Field(min_length=2, max_length=8)


class PauseOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run: ExperimentRun
    warning: str


def _service(request: Request, session: Any) -> ExperimentService:
    return ExperimentService(
        session,
        settings=request.app.state.settings,
        artifact_store=request.app.state.artifact_store,
        orchestrator=request.app.state.training_orchestrator,
    )


def _profile_implemented(algorithm: str) -> bool:
    kind = get_algorithm_kind(algorithm)
    return bool(kind is not None and kind.implemented)


def _profile_payload(profile: AlgorithmProfile) -> dict[str, Any]:
    payload = profile.model_dump(mode="json")
    payload["implemented"] = _profile_implemented(profile.algorithm)
    return payload


@router.get("/algorithm-profiles")
def list_algorithm_profiles(request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        profiles = _service(request, session).list_algorithm_profiles()
        return {
            "algorithm": [item["algorithm"] for item in list_registered_algorithms()],
            "registry": list_registered_algorithms(),
            "profiles": profiles,
        }


@router.post(
    "/algorithm-profiles",
    status_code=201,
    response_model=dict,
)
def create_algorithm_profile_route(
    body: AlgorithmProfileCreateIn,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        result = create_algorithm_profile(
            session,
            algorithm=body.algorithm,
            hyperparameters=body.hyperparameters,
            profile_id=body.id,
            parent_profile_id=body.parent_profile_id,
            dry_run=body.dry_run,
        )
        profile = result.profile
        audit_status = "dry_run" if result.dry_run else ("ok" if result.created else "noop")
        record_audit(
            session,
            actor=actor,
            tool="create_algorithm_profile",
            request_payload=body.model_dump(mode="json"),
            diff_summary={
                "profile_id": profile.id,
                "algorithm": profile.algorithm,
                "version": profile.version,
                "parent_profile_id": profile.parent_profile_id,
                "content_sha256": profile.content_sha256,
                "dry_run": result.dry_run,
                "created": result.created,
                "diff": {
                    "algorithm": {"from": None, "to": profile.algorithm},
                    "hyperparameters": {"from": None, "to": profile.hyperparameters},
                },
            },
            status=audit_status,
            event_bus=bus,
            request=request,
        )
        if result.created and not result.dry_run:
            if bus is not None:
                bus.publish(
                    "algorithm_profile.created",
                    {
                        "profile_id": profile.id,
                        "algorithm": profile.algorithm,
                        "version": profile.version,
                        "actor": actor,
                    },
                )
        elif not result.created:
            # Idempotent repeat of an existing identical profile.
            response.status_code = 200
        payload = _profile_payload(profile)
        payload["dry_run"] = result.dry_run
        return payload


@router.get("/algorithm-profiles/{profile_id}")
def get_algorithm_profile_route(profile_id: str, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _profile_payload(get_algorithm_profile(session, profile_id))


@router.get("/projects/{project_id}/experiments", response_model=list[ExperimentSpec])
def list_experiments(project_id: str, request: Request) -> list[ExperimentSpec]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_experiments(project_id)


@router.post("/projects/{project_id}/experiments", status_code=201, response_model=ExperimentSpec)
def create_experiment(project_id: str, body: ExperimentCreateIn, request: Request) -> ExperimentSpec:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        spec = _service(request, session).create_experiment(
            project_id=project_id,
            name=body.name,
            model_revision_id=body.model_revision_id,
            task_revision_id=body.task_revision_id,
            backend_id=body.backend_id,
            algorithm_profile_id=body.algorithm_profile_id,
            algorithm=body.algorithm,
            num_envs=body.num_envs,
            max_iterations=body.max_iterations,
            save_interval=body.save_interval,
            seed=body.seed,
        )
        record_audit(
            session,
            actor=actor,
            tool="create_experiment",
            request_payload={"project_id": project_id, **body.model_dump(mode="json")},
            diff_summary={
                "project_id": project_id,
                "experiment_id": spec.id,
                "name": spec.name,
                "model_revision_id": spec.model_revision_id,
                "task_revision_id": spec.task_revision_id,
                "num_envs": spec.num_envs,
                "max_iterations": spec.max_iterations,
            },
            status="ok",
            event_bus=bus,
            request=request,
        )
        if bus is not None:
            bus.publish(
                "experiment.created",
                {"project_id": project_id, "experiment_id": spec.id, "actor": actor},
            )
        return spec


@router.get("/experiments/{experiment_id}", response_model=ExperimentSpec)
def get_experiment(experiment_id: str, request: Request) -> ExperimentSpec:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).get_experiment(experiment_id)


def _public_run(run: ExperimentRun) -> ExperimentRun:
    snapshot = dict(run.spec_snapshot)
    if "_approval" in snapshot:
        approval = dict(snapshot["_approval"])
        approval.pop("token", None)
        snapshot["_approval"] = approval
    return run.model_copy(update={"spec_snapshot": snapshot})


@router.get("/experiments/{experiment_id}/runs", response_model=list[ExperimentRun])
def list_runs(experiment_id: str, request: Request) -> list[ExperimentRun]:
    with session_scope(request.app.state.session_factory) as session:
        return [_public_run(run) for run in _service(request, session).list_runs(experiment_id)]


@router.post("/experiments/{experiment_id}/runs", status_code=201, response_model=ExperimentRun)
def create_run(experiment_id: str, body: RunCreateIn, request: Request) -> ExperimentRun:
    actor = resolve_actor(request, fallback=body.created_by)
    bus = getattr(request.app.state, "event_bus", None)
    tool_name = "run_smoke_test" if body.kind == "smoke" else "start_training"
    with session_scope(request.app.state.session_factory) as session:
        run = _service(request, session).start_run(
            experiment_id=experiment_id,
            kind=body.kind,
            created_by=actor,
            resume_checkpoint_id=body.resume_checkpoint_id,
            warm_start_checkpoint_id=body.warm_start_checkpoint_id,
            warm_start_teacher_artifact_id=body.warm_start_teacher_artifact_id,
            parent_run_id=body.parent_run_id,
            approve=body.approve,
            teachers=(
                [item.model_dump(mode="json") for item in body.teachers]
                if body.teachers is not None
                else None
            ),
            expert_rule_config=body.expert_rule_config,
        )
        snap = run.spec_snapshot or {}
        diff_summary: dict[str, Any] = {
            "project_id": snap.get("project_id"),
            "experiment_id": experiment_id,
            "run_id": run.id,
            "kind": run.kind,
            "status": run.status,
            "num_envs": snap.get("num_envs"),
            "max_iterations": snap.get("max_iterations"),
        }
        runtime_error = (snap.get("_runtime") or {}).get("error") if isinstance(snap.get("_runtime"), dict) else None
        if run.status == "failed" and isinstance(runtime_error, str):
            diff_summary["error"] = runtime_error
        record_audit(
            session,
            actor=actor,
            tool=tool_name,
            request_payload={"experiment_id": experiment_id, **body.model_dump(mode="json")},
            diff_summary=diff_summary,
            status=run.status,
            event_bus=bus,
            request=request,
        )
        if bus is not None:
            if run.status == "pending_approval":
                event_type = "approval.requested"
            elif run.status == "failed":
                event_type = "run.failed"
            else:
                event_type = "run.started"
            bus.publish(
                event_type,
                {
                    "project_id": snap.get("project_id"),
                    "experiment_id": experiment_id,
                    "run_id": run.id,
                    "status": run.status,
                    "actor": actor,
                    "kind": run.kind,
                },
            )
        return _public_run(run)


@router.post("/runs/{run_id}/approve", response_model=ExperimentRun)
def approve_run(
    run_id: str,
    request: Request,
    body: ApproveRunIn | None = Body(default=None),
) -> ExperimentRun:
    fallback_actor: CreatedBy = body.actor if body is not None else "gui"
    actor = resolve_actor(request, fallback=fallback_actor)
    token = body.approval_token if body is not None else None
    comment = body.comment if body is not None else ""
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        run = _service(request, session).approve_run(
            run_id,
            actor=actor,
            approval_token=token,
            comment=comment,
        )
        snap = run.spec_snapshot or {}
        record_audit(
            session,
            actor=actor,
            tool="approve_run",
            request_payload={"run_id": run_id, "comment": comment},
            diff_summary={
                "project_id": snap.get("project_id"),
                "experiment_id": run.experiment_spec_id,
                "run_id": run.id,
                "status": run.status,
                "decision": "failed" if run.status == "failed" else "approved",
            },
            status="failed" if run.status == "failed" else "approved",
            event_bus=bus,
            request=request,
        )
        if bus is not None and run.status != "failed":
            bus.publish(
                "approval.approved",
                {
                    "project_id": snap.get("project_id"),
                    "experiment_id": run.experiment_spec_id,
                    "run_id": run.id,
                    "status": run.status,
                    "actor": actor,
                },
            )
        return _public_run(run)


@router.post("/runs/{run_id}/reject", response_model=ExperimentRun)
def reject_run(
    run_id: str,
    request: Request,
    body: RejectRunIn | None = Body(default=None),
) -> ExperimentRun:
    fallback_actor: CreatedBy = body.actor if body is not None else "gui"
    actor = resolve_actor(request, fallback=fallback_actor)
    reason = body.reason if body is not None else ""
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        run = _service(request, session).reject_run(
            run_id,
            actor=actor,
            reason=reason,
        )
        snap = run.spec_snapshot or {}
        record_audit(
            session,
            actor=actor,
            tool="reject_run",
            request_payload={"run_id": run_id, "reason": reason},
            diff_summary={
                "project_id": snap.get("project_id"),
                "experiment_id": run.experiment_spec_id,
                "run_id": run.id,
                "status": run.status,
                "decision": "rejected",
                "reason": reason,
            },
            status="rejected",
            event_bus=bus,
            request=request,
        )
        if bus is not None:
            bus.publish(
                "approval.rejected",
                {
                    "project_id": snap.get("project_id"),
                    "experiment_id": run.experiment_spec_id,
                    "run_id": run.id,
                    "status": run.status,
                    "actor": actor,
                    "reason": reason,
                },
            )
        return _public_run(run)


@router.post("/runs/{run_id}/pause", response_model=PauseOut)
def pause_run(run_id: str, request: Request) -> PauseOut:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        result = _service(request, session).pause_run(run_id)
        run = result["run"]
        record_audit(
            session,
            actor=actor,
            tool="pause_training",
            request_payload={"run_id": run_id},
            diff_summary={"run_id": run.id, "status": run.status},
            status="ok",
            event_bus=bus,
            request=request,
        )
        if bus is not None:
            bus.publish("run.status", {"run_id": run.id, "status": run.status, "actor": actor})
        return PauseOut(run=_public_run(run), warning=result["warning"])


@router.post("/runs/{run_id}/resume", response_model=ExperimentRun)
def resume_run(
    run_id: str,
    request: Request,
    body: ResumeRunIn | None = Body(default=None),
) -> ExperimentRun:
    fallback_actor: CreatedBy = body.created_by if body is not None else "gui"
    actor = resolve_actor(request, fallback=fallback_actor)
    checkpoint_id = body.checkpoint_id if body is not None else None
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        run = _service(request, session).resume_run(
            run_id,
            checkpoint_id=checkpoint_id,
            created_by=actor,
        )
        record_audit(
            session,
            actor=actor,
            tool="resume_training",
            request_payload={"run_id": run_id, "checkpoint_id": checkpoint_id},
            diff_summary={
                "source_run_id": run_id,
                "run_id": run.id,
                "status": run.status,
                "resume_checkpoint_id": run.resume_checkpoint_id,
            },
            status=run.status,
            event_bus=bus,
            request=request,
        )
        if bus is not None:
            bus.publish("run.status", {"run_id": run.id, "status": run.status, "actor": actor})
        return _public_run(run)


@router.post("/runs/{run_id}/stop", response_model=ExperimentRun)
def stop_run(run_id: str, request: Request) -> ExperimentRun:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        run = _service(request, session).stop_run(run_id)
        record_audit(
            session,
            actor=actor,
            tool="stop_training",
            request_payload={"run_id": run_id},
            diff_summary={"run_id": run.id, "status": run.status},
            status="ok",
            event_bus=bus,
            request=request,
        )
        if bus is not None:
            bus.publish("run.status", {"run_id": run.id, "status": run.status, "actor": actor})
        return _public_run(run)


@router.get("/runs/{run_id}")
def get_run(run_id: str, request: Request) -> ExperimentRun:
    with session_scope(request.app.state.session_factory) as session:
        return _public_run(_service(request, session).get_run(run_id))


@router.get("/runs/{run_id}/metrics")
def get_run_metrics(run_id: str, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        result = _service(request, session).run_metrics(run_id)
        return {**result, "run": _public_run(result["run"])}


@router.get("/runs/{run_id}/checkpoints", response_model=list[Checkpoint])
def list_checkpoints(run_id: str, request: Request) -> list[Checkpoint]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).list_checkpoints(run_id)


@router.post("/teachers/import", status_code=201)
def import_teacher(body: TeacherImportIn, request: Request) -> dict[str, Any]:
    actor = resolve_actor(request, fallback="gui")
    bus = getattr(request.app.state, "event_bus", None)
    with session_scope(request.app.state.session_factory) as session:
        record = _service(request, session).import_teacher(
            body.checkpoint_id,
            payload=body.model_dump(mode="json"),
        )
        record_audit(
            session,
            actor=actor,
            tool="import_teacher",
            request_payload=body.model_dump(mode="json"),
            diff_summary={
                "teacher_id": record["id"],
                "checkpoint_id": record.get("source_checkpoint_id"),
                "frozen": True,
            },
            status="ok",
            event_bus=bus,
            request=request,
        )
        return record


@router.post("/runs/compare")
def compare_runs(body: CompareIn, request: Request) -> dict[str, Any]:
    with session_scope(request.app.state.session_factory) as session:
        return _service(request, session).compare_runs(body.run_ids)


def training_error_handler(_request: Request, exc: Exception):
    from orbit_backend.security import error_response

    assert isinstance(exc, TrainingError)
    return error_response(exc.http_status, exc.code, str(exc))
