"""Experiment Manager: create specs, freeze snapshots, gate smoke → train."""

from __future__ import annotations

import json
import os
import platform
import secrets
import hashlib

from orbit_backend.storage.errors import InvalidArtifactPath, PathContainmentViolation
import sys
from hmac import compare_digest
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError
from sqlalchemy.orm import Session

from orbit_backend.config import Settings
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    AlgorithmProfile,
    Artifact,
    Checkpoint,
    CreatedBy,
    ExperimentRun,
    ExperimentSpec,
    ModelRevision,
    Project,
    RobotModel,
    RunKind,
    SimulationBackend,
    TaskDefinition,
    TaskRevision,
    utcnow,
)
from orbit_backend.envdiag.service import resolve_engine_root
from orbit_backend.mjcf.errors import InvalidMjcfPackage
from orbit_backend.mjcf.overrides import OverrideError
from orbit_backend.mjcf.service import ModelImportService, revision_assets_dir
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.tasks.binding import (
    TaskRoleBinding,
    binding_to_hash_dict,
    evaluate_role_binding,
)
from orbit_backend.tasks.registry import TASK_SECTIONS
from orbit_backend.tasks.scene import TaskScene, scene_to_hash_dict
from orbit_backend.tasks.validate import validate_task_against_model
from orbit_backend.training.algorithms import (
    DISTILLATION_ALGORITHM_KIND,
    list_registered_algorithms,
)
from orbit_backend.training.capabilities import (
    CapabilityRejection,
    check_algorithm_profile,
    check_backend_id,
    check_task_capabilities,
)
from orbit_backend.training.distillation import (
    algorithm_kind,
    check_distillation_start,
    copy_teacher_weights,
    distillation_resume_source,
)
from orbit_backend.training.errors import (
    ApprovalForbidden,
    CheckpointNotFound,
    ExperimentNotFound,
    InvalidApprovalToken,
    GpuLocked,
    InvalidRunTransition,
    RunNotFound,
    SmokeGateError,
    TrainingConfigError,
)
from orbit_backend.training.orchestrator import PAUSE_VRAM_WARNING_KEY, TrainingOrchestrator
from orbit_backend.training.ownership import engine_alive_message
from orbit_backend.training.teachers import TeacherStore
from orbit_backend.training.warm_start_compat import (
    WarmStartIncompatible,
    check_warm_start_task_compatibility,
)

SMOKE_NUM_ENVS = 64
SMOKE_MAX_ITERATIONS = 5
AGENT_ENV_THRESHOLD = 64
AGENT_ITER_THRESHOLD = 20
DEFAULT_ALGORITHM_ID = "ppo_default"


def _component_snapshot(item: Any) -> dict[str, Any]:
    """Dump a component keeping NaN/inf (``mode="json"`` would silently turn them into ``null``)."""
    return item.model_dump(mode="python")


def _contract_snapshot(item: Any) -> dict[str, Any]:
    payload = item.model_dump(mode="json")
    payload["fields"] = [_component_snapshot(field) for field in item.fields]
    return payload


def _action_contract_snapshot(item: Any) -> dict[str, Any]:
    """Keep optional action-transform fields out of legacy snapshots while unset."""
    exclude = {
        name
        for name in ("runtime_scale_range", "joint_target_limits")
        if getattr(item, name, None) is None
    }
    return item.model_dump(mode="json", exclude=exclude or None)


def task_revision_snapshot(revision: TaskRevision) -> dict[str, Any]:
    """Freeze task revision including scene (no separate env config)."""
    scene = revision.scene
    if not isinstance(scene, TaskScene):
        scene = TaskScene.model_validate(scene)
    binding = revision.role_binding
    if not isinstance(binding, TaskRoleBinding):
        binding = TaskRoleBinding.model_validate(binding)
    return {
        "id": revision.id,
        "task_id": revision.task_id,
        "revision_number": revision.revision_number,
        "control_dt": revision.control_dt,
        "decimation": revision.decimation,
        "commands": [_component_snapshot(item) for item in revision.commands],
        "observations": [_component_snapshot(item) for item in revision.observations],
        "observation_contracts": [_contract_snapshot(item) for item in revision.observation_contracts],
        "observation_mappings": [
            item.model_dump(mode="json") for item in revision.observation_mappings
        ],
        "action_contracts": [_action_contract_snapshot(item) for item in revision.action_contracts],
        "actions": [_component_snapshot(item) for item in revision.actions],
        "rewards": [_component_snapshot(item) for item in revision.rewards],
        "terminations": [_component_snapshot(item) for item in revision.terminations],
        "events": [_component_snapshot(item) for item in revision.events],
        "randomization": [_component_snapshot(item) for item in revision.randomization],
        "curriculum": [_component_snapshot(item) for item in revision.curriculum],
        "scene": scene_to_hash_dict(scene),
        "role_binding": binding_to_hash_dict(binding),
        "content_sha256": revision.content_sha256,
    }


class ExperimentService:
    def __init__(
        self,
        session: Session,
        *,
        settings: Settings,
        artifact_store: ArtifactStore,
        orchestrator: TrainingOrchestrator,
    ) -> None:
        self._session = session
        self._settings = settings
        self._store = artifact_store
        self._orchestrator = orchestrator
        self._teachers = TeacherStore(session)

    def list_experiments(self, project_id: str) -> list[ExperimentSpec]:
        self._require_project(project_id)
        return Repository(self._session, ExperimentSpec).find(project_id=project_id, limit=10_000)

    def get_experiment(self, experiment_id: str) -> ExperimentSpec:
        spec = Repository(self._session, ExperimentSpec).get(experiment_id)
        if spec is None:
            raise ExperimentNotFound(f"experiment not found: {experiment_id}")
        return spec

    def create_experiment(
        self,
        *,
        project_id: str,
        name: str,
        model_revision_id: str,
        task_revision_id: str,
        backend_id: Literal["mujoco_cpu", "mjlab_warp"] = "mjlab_warp",
        algorithm_profile_id: str = DEFAULT_ALGORITHM_ID,
        algorithm: str | None = None,
        num_envs: int = 512,
        max_iterations: int = 1000,
        save_interval: int = 50,
        seed: int = 42,
    ) -> ExperimentSpec:
        self._require_project(project_id)
        model_rev = Repository(self._session, ModelRevision).get(model_revision_id)
        if model_rev is None:
            raise TrainingConfigError(f"model revision not found: {model_revision_id}")
        task_rev = Repository(self._session, TaskRevision).get(task_revision_id)
        if task_rev is None:
            raise TrainingConfigError(f"task revision not found: {task_revision_id}")
        task = Repository(self._session, TaskDefinition).get(task_rev.task_id)
        if task is None or task.project_id != project_id:
            raise TrainingConfigError("task revision does not belong to project")
        backend = Repository(self._session, SimulationBackend).get(backend_id)
        if backend is None:
            raise TrainingConfigError(f"backend not found: {backend_id}")
        algo = Repository(self._session, AlgorithmProfile).get(algorithm_profile_id)
        if algo is None:
            raise TrainingConfigError(f"algorithm profile not found: {algorithm_profile_id}")
        if algorithm is not None and algorithm != algo.algorithm:
            raise TrainingConfigError(
                f"algorithm '{algorithm}' does not match profile '{algorithm_profile_id}'"
            )
        if model_rev.compiled_mjcf_artifact_id is None:
            raise TrainingConfigError("model revision has no compiled MJCF artifact")

        # Freeze a copy of the task scene into the create response path via name metadata;
        # the authoritative freeze happens at run start in spec_snapshot.
        _ = task_revision_snapshot(task_rev)

        spec = ExperimentSpec(
            project_id=project_id,
            name=name,
            model_revision_id=model_revision_id,
            task_revision_id=task_revision_id,
            backend_id=backend_id,
            algorithm_profile_id=algorithm_profile_id,
            num_envs=num_envs,
            max_iterations=max_iterations,
            save_interval=save_interval,
            seed=seed,
        )
        return Repository(self._session, ExperimentSpec).add(spec)

    def list_algorithm_profiles(self) -> list[dict[str, Any]]:
        profiles = Repository(self._session, AlgorithmProfile).find(limit=10_000)
        registry = {item["algorithm"]: item for item in list_registered_algorithms()}
        listed: list[dict[str, Any]] = []
        for profile in profiles:
            payload = profile.model_dump(mode="json")
            kind = registry.get(profile.algorithm)
            payload["implemented"] = bool(kind["implemented"]) if kind is not None else False
            listed.append(payload)
        return listed

    def list_runs(self, experiment_id: str) -> list[ExperimentRun]:
        self.get_experiment(experiment_id)
        return Repository(self._session, ExperimentRun).find(
            experiment_spec_id=experiment_id,
            limit=10_000,
        )

    def get_run(self, run_id: str) -> ExperimentRun:
        run = Repository(self._session, ExperimentRun).get(run_id)
        if run is None:
            raise RunNotFound(f"run not found: {run_id}")
        return run

    def _validate_resume_checkpoint(
        self, spec: ExperimentSpec, snapshot: dict[str, Any],
        checkpoint_id: str | None, parent_id: str | None,
        *, context: dict[str, Any] | None = None,
    ) -> bytes | None:
        runs = Repository(self._session, ExperimentRun)
        if parent_id is not None:
            parent = runs.get(parent_id)
            if not parent or self.get_experiment(parent.experiment_spec_id).project_id != spec.project_id:
                raise InvalidRunTransition("invalid parent run for project")
        if checkpoint_id is None:
            return None
        checkpoint = Repository(self._session, Checkpoint).get(checkpoint_id)
        if not checkpoint or (parent_id is not None and parent_id != checkpoint.run_id):
            raise InvalidRunTransition("invalid checkpoint lineage")
        source = runs.get(checkpoint.run_id)
        if not source:
            raise InvalidRunTransition("checkpoint source run missing")
        original = self.get_experiment(source.experiment_spec_id)
        prior = source.spec_snapshot
        alive = engine_alive_message(
            self._run_output_dir(original.project_id, original.id, source.id)
        )
        if alive is not None and snapshot.get("load_mode") == "resume":
            raise InvalidRunTransition(f"cannot resume run {source.id}: {alive}")
        is_warm_start = snapshot.get("load_mode") == "warm_start"
        identity_keys = (
            ("project_id", "model_revision_id")
            if is_warm_start
            else ("project_id", "model_revision_id", "task_revision_id")
        )
        for key in identity_keys:
            expected = getattr(spec, key)
            if getattr(original, key) != expected or prior.get(key) != expected or snapshot.get(key) != expected:
                raise InvalidRunTransition(f"incompatible checkpoint {key}")
        warm_start_transfer: dict[str, Any] | None = None
        if is_warm_start:
            warm_start_transfer = self._warm_start_transfer_record(
                spec=spec,
                snapshot=snapshot,
                prior=prior,
                source=source,
                checkpoint=checkpoint,
                original_task_revision_id=original.task_revision_id,
                context=context,
            )
        elif prior.get("task_revision") != snapshot["task_revision"]:
            # Legacy runs lack dimensions. Require identical frozen task inputs as well.
            raise InvalidRunTransition("checkpoint task snapshot changed")
        for key in ("observation_dim", "action_dim"):
            if prior.get(key, snapshot[key]) != snapshot[key]:
                raise InvalidRunTransition(f"incompatible checkpoint {key}")

        def architecture(profile: dict[str, Any]) -> tuple[Any, ...]:
            params = profile.get("hyperparameters", {})
            return (
                profile.get("algorithm"), params.get("actor_hidden_dims", [64, 64]),
                params.get("critic_hidden_dims", [64, 64]), params.get("activation", "elu"),
                params.get("obs_normalization", False),
            )

        prior_algorithm = prior.get("algorithm") or {}
        snapshot_algorithm = snapshot.get("algorithm") or {}
        if snapshot_algorithm.get("algorithm") == DISTILLATION_ALGORITHM_KIND:
            def network(profile: dict[str, Any]) -> tuple[Any, ...]:
                params = profile.get("hyperparameters", {}) if isinstance(profile, dict) else {}
                return (
                    params.get("actor_hidden_dims", [64, 64]),
                    params.get("critic_hidden_dims", [64, 64]),
                    params.get("activation", "elu"),
                    params.get("obs_normalization", False),
                )

            if not prior_algorithm or network(prior_algorithm) != network(snapshot_algorithm):
                raise InvalidRunTransition("incompatible checkpoint network")
        elif not prior_algorithm or architecture(prior_algorithm) != architecture(snapshot_algorithm):
            raise InvalidRunTransition("incompatible checkpoint network")
        artifact = Repository(self._session, Artifact).get(checkpoint.artifact_id)
        if not artifact or artifact.kind != "checkpoint_pt" or artifact.owner_id != source.id:
            raise InvalidRunTransition("invalid checkpoint artifact")
        try:
            data = self._store.resolve(artifact.relative_path).read_bytes()
        except (OSError, InvalidArtifactPath, PathContainmentViolation) as exc:
            raise InvalidRunTransition("checkpoint file unavailable") from exc
        digest = hashlib.sha256(data).hexdigest() if data else ""
        if not data or digest != artifact.sha256:
            raise InvalidRunTransition("checkpoint digest mismatch")
        if self._teachers.is_teacher(checkpoint_id=checkpoint.id, sha256=artifact.sha256):
            raise InvalidRunTransition("teacher artifacts cannot be resumed")
        if warm_start_transfer is not None:
            snapshot["warm_start_transfer"] = warm_start_transfer
        return data

    def _warm_start_transfer_record(
        self,
        *,
        spec: ExperimentSpec,
        snapshot: dict[str, Any],
        prior: dict[str, Any],
        source: ExperimentRun,
        checkpoint: Checkpoint,
        original_task_revision_id: str,
        context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Validate cross-task-revision warm start compatibility and build its snapshot record."""
        prior_task_snapshot = prior.get("task_revision")
        target_task_snapshot = snapshot.get("task_revision")
        transfer: dict[str, Any] = {
            "source_run_id": source.id,
            "checkpoint_id": checkpoint.id,
            "source_task_revision_id": original_task_revision_id,
            "target_task_revision_id": spec.task_revision_id,
            "task_revision_changed": (
                prior.get("task_revision_id") != spec.task_revision_id
                or prior_task_snapshot != target_task_snapshot
            ),
            "action_transform_differences": [],
        }
        if prior_task_snapshot == target_task_snapshot:
            return transfer
        try:
            prior_task = TaskRevision.model_validate(prior_task_snapshot or {})
            target_task = TaskRevision.model_validate(target_task_snapshot or {})
        except ValidationError as exc:
            raise InvalidRunTransition(f"incompatible checkpoint task snapshot: {exc}") from exc
        model_structure = (context or {}).get("model_structure")
        if not isinstance(model_structure, dict):
            model_rev = Repository(self._session, ModelRevision).get(spec.model_revision_id)
            if model_rev is None:
                raise InvalidRunTransition("incompatible checkpoint model_revision_id")
            importer = ModelImportService(self._session, self._store)
            try:
                validated_model = importer.validate_revision(
                    model_id=model_rev.model_id,
                    revision_id=model_rev.id,
                    backend_id=spec.backend_id,
                )
            except (LookupError, InvalidMjcfPackage, OverrideError, OSError, ValueError) as exc:
                raise InvalidRunTransition(f"cannot validate model for warm start: {exc}") from exc
            model_structure = validated_model.get("structure")
            if not isinstance(model_structure, dict):
                raise InvalidRunTransition("cannot validate model for warm start: missing structure")
        target_validation = (context or {}).get("task_validation")
        if target_validation is None:
            target_validation = validate_task_against_model(
                target_task,
                model_structure,
                plugins_root=self._settings.plugins_root,
            )
        prior_validation = validate_task_against_model(
            prior_task,
            model_structure,
            plugins_root=self._settings.plugins_root,
        )
        if prior_validation.status != "valid":
            first = next(
                (item for item in prior_validation.diagnostics if item.level == "ERROR"),
                None,
            )
            detail = f"{first.code}: {first.message}" if first is not None else "validation failed"
            raise InvalidRunTransition(
                f"warm start source task revision {original_task_revision_id} is invalid: {detail}"
            )
        if target_validation.status != "valid":
            raise InvalidRunTransition("warm start target task revision failed validation")
        try:
            compat = check_warm_start_task_compatibility(
                prior_snapshot=(
                    prior_task_snapshot if isinstance(prior_task_snapshot, dict) else {}
                ),
                target_snapshot=(
                    target_task_snapshot if isinstance(target_task_snapshot, dict) else {}
                ),
                prior_task=prior_task,
                target_task=target_task,
                prior_action_dim=prior_validation.action_dim,
                target_action_dim=target_validation.action_dim,
            )
        except WarmStartIncompatible as exc:
            raise InvalidRunTransition(str(exc)) from exc
        changed = bool(transfer["task_revision_changed"])
        transfer.update(compat)
        transfer["task_revision_changed"] = changed or bool(compat.get("task_revision_changed"))
        return transfer

    def import_teacher(self, checkpoint_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Teacher Import is owned by the Policy Artifact registry (PET-111)."""
        from orbit_backend.teachers.service import TeacherRegistryService

        body = dict(payload or {})
        body["checkpoint_id"] = checkpoint_id
        checkpoint = Repository(self._session, Checkpoint).get(checkpoint_id)
        if checkpoint is None:
            raise CheckpointNotFound(f"checkpoint not found: {checkpoint_id}")
        source = Repository(self._session, ExperimentRun).get(checkpoint.run_id)
        if source is None:
            raise InvalidRunTransition("checkpoint source run missing")
        experiment = self.get_experiment(source.experiment_spec_id)
        registry = TeacherRegistryService(
            self._session,
            settings=self._settings,
            artifact_store=self._store,
        )
        return registry.import_teacher(
            project_id=experiment.project_id,
            payload=body,
            created_by="gui",
        )

    def start_run(
        self,
        *,
        experiment_id: str,
        kind: RunKind,
        created_by: CreatedBy = "gui",
        resume_checkpoint_id: str | None = None,
        warm_start_checkpoint_id: str | None = None,
        parent_run_id: str | None = None,
        approve: bool = False,
        argv_override: list[str] | None = None,
        teachers: list[dict[str, Any]] | None = None,
        expert_rule_config: dict[str, Any] | None = None,
        warm_start_teacher_artifact_id: str | None = None,
    ) -> ExperimentRun:
        if resume_checkpoint_id and warm_start_checkpoint_id:
            raise TrainingConfigError("resume and warm start cannot be requested together")
        if warm_start_teacher_artifact_id and resume_checkpoint_id:
            raise TrainingConfigError("resume and frozen teacher warm start cannot be requested together")
        spec = self.get_experiment(experiment_id)
        if resume_checkpoint_id:
            # Distillation Resume inherits frozen teachers and rules from the source run.
            source = distillation_resume_source(self._session, resume_checkpoint_id)
            if source is not None and self.get_experiment(source.experiment_spec_id).project_id == spec.project_id:
                prior = source.spec_snapshot
                parent_run_id = parent_run_id or source.id
                if teachers is None:
                    teachers = [
                        {"expert_id": item["expert_id"], "policy_artifact_id": item["policy_artifact_id"]}
                        for item in prior.get("teachers") or []
                    ]
                if expert_rule_config is None:
                    expert_rule_config = prior.get("expert_rule_config")
        num_envs = SMOKE_NUM_ENVS if kind == "smoke" else spec.num_envs
        max_iterations = SMOKE_MAX_ITERATIONS if kind == "smoke" else spec.max_iterations

        model_rev = Repository(self._session, ModelRevision).get(spec.model_revision_id)
        task_rev = Repository(self._session, TaskRevision).get(spec.task_revision_id)
        algo = Repository(self._session, AlgorithmProfile).get(spec.algorithm_profile_id)
        if model_rev is None or task_rev is None or algo is None:
            raise TrainingConfigError("experiment references missing model/task/algorithm")

        compiled = (
            Repository(self._session, Artifact).get(model_rev.compiled_mjcf_artifact_id)
            if model_rev.compiled_mjcf_artifact_id is not None
            else None
        )
        model_assets_dir = self._resolve_model_assets_dir(model_rev)

        task_snap = task_revision_snapshot(task_rev)
        algo_snap = algo.model_dump(mode="json")
        snapshot: dict[str, Any] = {
            "project_id": spec.project_id,
            "experiment_spec_id": spec.id,
            "name": spec.name,
            "kind": kind,
            "model_revision_id": spec.model_revision_id,
            "task_revision_id": spec.task_revision_id,
            "backend_id": spec.backend_id,
            "algorithm_profile_id": spec.algorithm_profile_id,
            "algorithm": algo_snap,
            "num_envs": num_envs,
            "max_iterations": max_iterations,
            "save_interval": spec.save_interval,
            "seed": spec.seed,
            "load_mode": (
                "warm_start"
                if warm_start_checkpoint_id or warm_start_teacher_artifact_id
                else "resume" if resume_checkpoint_id else "train"
            ),
            "warm_start_checkpoint_id": warm_start_checkpoint_id,
            "task_revision": task_snap,
            "scene": task_snap["scene"],
            "compiled_mjcf_relative_path": compiled.relative_path if compiled is not None else None,
            "model_assets_dir": str(model_assets_dir) if model_assets_dir is not None else None,
        }
        if teachers is not None:
            snapshot["teachers"] = teachers
        if expert_rule_config is not None:
            snapshot["expert_rule_config"] = expert_rule_config
        if warm_start_teacher_artifact_id:
            snapshot["warm_start_teacher_artifact_id"] = warm_start_teacher_artifact_id

        preflight_context: dict[str, Any] = {}
        rejection = self._validate_run_preflight(
            dimensions=snapshot,
            spec=spec,
            model_rev=model_rev,
            task_rev=task_rev,
            task_snap=task_snap,
            algo_snap=algo_snap,
            save_interval=spec.save_interval,
            backend_id=spec.backend_id,
            teachers=teachers,
            expert_rule_config=expert_rule_config,
            resume_checkpoint_id=resume_checkpoint_id,
            warm_start_checkpoint_id=warm_start_checkpoint_id,
            warm_start_teacher_artifact_id=warm_start_teacher_artifact_id,
            context=preflight_context,
        )
        if (
            rejection is None
            and resume_checkpoint_id
            and algorithm_kind(algo_snap) == DISTILLATION_ALGORITHM_KIND
        ):
            checkpoint = Repository(self._session, Checkpoint).get(resume_checkpoint_id)
            digest = Repository(self._session, Artifact).get(checkpoint.artifact_id)
            snapshot["resume_lineage"] = {
                "parent_run_id": checkpoint.run_id,
                "checkpoint_id": checkpoint.id,
                "checkpoint_sha256": digest.sha256 if digest is not None else None,
                "checkpoint_iteration": checkpoint.iteration,
            }
        if rejection is not None:
            return self._create_rejected_run(
                spec=spec,
                kind=kind,
                created_by=created_by,
                parent_run_id=parent_run_id,
                resume_checkpoint_id=resume_checkpoint_id,
                snapshot=snapshot,
                rejection=rejection,
            )

        assert compiled is not None

        if kind == "train":
            self._assert_smoke_gate(experiment_id)

        is_high_cost = kind == "train" and (
            num_envs > AGENT_ENV_THRESHOLD or max_iterations > AGENT_ITER_THRESHOLD
        )
        # MCP agents can never bypass high-cost approval via request payload.
        if created_by == "mcp" and is_high_cost:
            needs_approval = True
        else:
            needs_approval = created_by == "cli" and is_high_cost and not approve

        load_checkpoint_id = resume_checkpoint_id or warm_start_checkpoint_id
        resume_data = self._validate_resume_checkpoint(
            spec, snapshot, load_checkpoint_id, parent_run_id, context=preflight_context
        )

        if needs_approval:
            approval_token = secrets.token_urlsafe(24)
            snapshot["_approval"] = {
                "status": "pending",
                "token": approval_token,
                "requested_by": created_by,
                "reason": (
                    f"high-cost training exceeds agent threshold "
                    f"(num_envs={num_envs}, max_iterations={max_iterations})"
                ),
                "diff_summary": {
                    "project_id": spec.project_id,
                    "experiment_id": spec.id,
                    "experiment_name": spec.name,
                    "model_revision_id": spec.model_revision_id,
                    "task_revision_id": spec.task_revision_id,
                    "backend_id": spec.backend_id,
                    "num_envs": num_envs,
                    "max_iterations": max_iterations,
                },
                "decided_by": None,
                "decided_at": None,
                "rejection_reason": None,
            }

        run = ExperimentRun(
            experiment_spec_id=spec.id,
            kind=kind,
            status="pending_approval" if needs_approval else "starting",
            parent_run_id=parent_run_id,
            resume_checkpoint_id=resume_checkpoint_id,
            spec_snapshot=snapshot,
            dependency_versions=_dependency_versions(),
            created_by=created_by,
        )
        Repository(self._session, ExperimentRun).add(run)
        self._session.flush()

        if needs_approval:
            # Persist pending row; caller must approve before launch.
            return run

        output_dir = self._run_output_dir(spec.project_id, spec.id, run.id)
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot["output_dir"] = str(output_dir)
        Repository(self._session, ExperimentRun).update(
            run.id,
            spec_snapshot=snapshot,
            updated_at=utcnow(),
        )

        # Engine requires resume/warm-start checkpoints inside output_dir.
        resume_in_output: Path | None = None
        warm_in_output: Path | None = None
        if resume_data is not None:
            if warm_start_checkpoint_id:
                warm_in_output = output_dir / "warm_start_checkpoint.pt"
                warm_in_output.write_bytes(resume_data)
                snapshot["warm_start_checkpoint_path"] = str(warm_in_output)
            else:
                resume_in_output = output_dir / "resume_checkpoint.pt"
                resume_in_output.write_bytes(resume_data)
                snapshot["resume_checkpoint_path"] = str(resume_in_output)
            Repository(self._session, ExperimentRun).update(
                run.id,
                spec_snapshot=snapshot,
                updated_at=utcnow(),
            )

        compiled_abs = self._store.resolve(compiled.relative_path)
        smoke_spec = self._build_smoke_spec(
            snapshot=snapshot,
            compiled_abs=compiled_abs,
            model_assets_dir=model_assets_dir,
            task_snap=task_snap,
            output_dir=output_dir,
            resume_checkpoint=str(resume_in_output) if resume_in_output else None,
            warm_start_checkpoint=str(warm_in_output) if warm_in_output else None,
            save_interval=spec.save_interval,
        )
        spec_path = output_dir / "smoke_spec.json"
        spec_path.write_text(json.dumps(smoke_spec, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        Repository(self._session, ExperimentRun).update(
            run.id,
            spec_snapshot=snapshot,
            updated_at=utcnow(),
        )

        if argv_override is not None:
            argv = list(argv_override)
        else:
            argv = self._build_engine_argv(spec_path=spec_path, output_dir=output_dir)

        env = self._engine_env()

        # Commit DB row before spawning so the watcher thread can update status.
        self._session.commit()

        try:
            self._orchestrator.start_process(
                run_id=run.id,
                kind=kind,
                argv=argv,
                output_dir=output_dir,
                env=env,
            )
        except Exception as exc:
            Repository(self._session, ExperimentRun).update(
                run.id,
                status="failed",
                updated_at=utcnow(),
                spec_snapshot={
                    **snapshot,
                    "_runtime": {"error": f"{type(exc).__name__}: {exc}"},
                },
            )
            self._session.commit()
            raise
        refreshed = Repository(self._session, ExperimentRun).get(run.id)
        assert refreshed is not None
        return refreshed

    def _decide_pending(self, run_id: str, status: str, snapshot: dict[str, Any]) -> ExperimentRun:
        table = Repository(self._session, ExperimentRun).table
        result = self._session.execute(
            table.update().where(table.c.id == run_id, table.c.status == "pending_approval")
            .values(status=status, spec_snapshot=snapshot, updated_at=utcnow())
        )
        if result.rowcount != 1:
            raise InvalidRunTransition("approval already decided")
        return self.get_run(run_id)

    def approve_run(
        self,
        run_id: str,
        *,
        actor: CreatedBy = "gui",
        approval_token: str | None = None,
        comment: str = "",
        argv_override: list[str] | None = None,
    ) -> ExperimentRun:
        if actor == "mcp":
            raise ApprovalForbidden("MCP agents cannot approve pending_approval runs")
        run = self.get_run(run_id)
        if run.status != "pending_approval":
            raise InvalidRunTransition(f"run is not pending_approval: {run.status}")
        spec = self.get_experiment(run.experiment_spec_id)
        snapshot = dict(run.spec_snapshot)
        approval = dict(snapshot.get("_approval") or {})
        expected_token = approval.get("token")
        if not approval_token or not expected_token or not compare_digest(
            approval_token.encode(), str(expected_token).encode()
        ):
            raise InvalidApprovalToken("approval token is invalid")

        output_dir = self._run_output_dir(spec.project_id, spec.id, run.id)
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot["output_dir"] = str(output_dir)

        model_rev = Repository(self._session, ModelRevision).get(spec.model_revision_id)
        task_rev = Repository(self._session, TaskRevision).get(spec.task_revision_id)
        task_snap = snapshot.get("task_revision")
        algo_snap = snapshot.get("algorithm")
        if algo_snap is None:
            algo = Repository(self._session, AlgorithmProfile).get(spec.algorithm_profile_id)
            if algo is not None:
                algo_snap = algo.model_dump(mode="json")
                snapshot["algorithm"] = algo_snap
        save_interval = snapshot.get("save_interval", spec.save_interval)
        preflight_context: dict[str, Any] = {}
        rejection = self._validate_run_preflight(
            dimensions=snapshot,
            spec=spec,
            model_rev=model_rev,
            task_rev=task_rev,
            task_snap=task_snap if isinstance(task_snap, dict) else {},
            algo_snap=algo_snap,
            save_interval=save_interval,
            backend_id=snapshot.get("backend_id", spec.backend_id),
            teachers=snapshot.get("teachers"),
            expert_rule_config=snapshot.get("expert_rule_config"),
            resume_checkpoint_id=run.resume_checkpoint_id,
            warm_start_checkpoint_id=snapshot.get("warm_start_checkpoint_id"),
            warm_start_teacher_artifact_id=snapshot.get("warm_start_teacher_artifact_id"),
            context=preflight_context,
        )
        if rejection is not None:
            snapshot["_approval"] = {**approval, "status": "preflight_failed"}
            self._decide_pending(run.id, "failed", snapshot)
            self._apply_rejection_payload(snapshot=snapshot, output_dir=output_dir, rejection=rejection)
            return Repository(self._session, ExperimentRun).update(run.id, spec_snapshot=snapshot)

        load_checkpoint_id = run.resume_checkpoint_id or snapshot.get("warm_start_checkpoint_id")
        resume_data = self._validate_resume_checkpoint(
            spec, snapshot, load_checkpoint_id, run.parent_run_id, context=preflight_context
        )
        approval.update(
            {
                "status": "approved",
                "decided_by": actor,
                "decided_at": utcnow().isoformat(),
                "comment": comment,
            }
        )
        snapshot["_approval"] = approval

        self._decide_pending(run.id, "starting", snapshot)
        resume_raw = None
        warm_raw = None
        if resume_data is not None:
            if snapshot.get("load_mode") == "warm_start":
                warm_in_output = output_dir / "warm_start_checkpoint.pt"
                warm_in_output.write_bytes(resume_data)
                warm_raw = str(warm_in_output)
                snapshot["warm_start_checkpoint_path"] = warm_raw
            else:
                resume_in_output = output_dir / "resume_checkpoint.pt"
                resume_in_output.write_bytes(resume_data)
                resume_raw = str(resume_in_output)
                snapshot["resume_checkpoint_path"] = resume_raw

        Repository(self._session, ExperimentRun).update(
            run.id,
            status="starting",
            spec_snapshot=snapshot,
            updated_at=utcnow(),
        )

        compiled_rel = snapshot["compiled_mjcf_relative_path"]
        compiled_abs = self._store.resolve(compiled_rel)
        smoke_spec = self._build_smoke_spec(
            snapshot=snapshot,
            compiled_abs=compiled_abs,
            model_assets_dir=Path(snapshot["model_assets_dir"]) if snapshot.get("model_assets_dir") else None,
            task_snap=task_snap if isinstance(task_snap, dict) else {},
            output_dir=output_dir,
            resume_checkpoint=resume_raw,
            warm_start_checkpoint=warm_raw,
            save_interval=int(save_interval),
        )
        spec_path = output_dir / "smoke_spec.json"
        spec_path.write_text(json.dumps(smoke_spec, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        Repository(self._session, ExperimentRun).update(
            run.id,
            spec_snapshot=snapshot,
            updated_at=utcnow(),
        )
        argv = argv_override if argv_override is not None else self._build_engine_argv(
            spec_path=spec_path, output_dir=output_dir
        )
        env = self._engine_env()
        self._session.commit()
        try:
            self._orchestrator.start_process(
                run_id=run.id,
                kind=run.kind,
                argv=argv,
                output_dir=output_dir,
                env=env,
            )
        except GpuLocked:
            Repository(self._session, ExperimentRun).update(
                run.id, status="pending_approval", spec_snapshot=run.spec_snapshot, updated_at=utcnow(),
            )
            self._session.commit()
            raise
        except Exception as exc:
            approval["status"] = "failed"
            Repository(self._session, ExperimentRun).update(
                run.id,
                status="failed",
                updated_at=utcnow(),
                spec_snapshot={
                    **snapshot,
                    "_runtime": {"error": f"{type(exc).__name__}: {exc}"},
                },
            )
            self._session.commit()
            raise
        refreshed = Repository(self._session, ExperimentRun).get(run.id)
        assert refreshed is not None
        return refreshed

    def reject_run(
        self,
        run_id: str,
        *,
        actor: CreatedBy = "gui",
        reason: str = "",
    ) -> ExperimentRun:
        if actor == "mcp":
            raise ApprovalForbidden("MCP agents cannot reject pending_approval runs")
        run = self.get_run(run_id)
        if run.status != "pending_approval":
            raise InvalidRunTransition(f"run is not pending_approval: {run.status}")
        snapshot = dict(run.spec_snapshot)
        approval = dict(snapshot.get("_approval") or {})
        approval.update(
            {
                "status": "rejected",
                "decided_by": actor,
                "decided_at": utcnow().isoformat(),
                "rejection_reason": reason,
            }
        )
        snapshot["_approval"] = approval
        return self._decide_pending(run.id, "stopped", snapshot)

    def pause_run(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        live = self._orchestrator.pause(run_id)
        return {
            "run": self.get_run(run_id),
            "live": live,
            "warning": PAUSE_VRAM_WARNING_KEY,
            "previous_status": run.status,
        }

    def resume_run(
        self,
        run_id: str,
        *,
        checkpoint_id: str | None = None,
        created_by: CreatedBy = "gui",
        argv_override: list[str] | None = None,
    ) -> ExperimentRun:
        run = self.get_run(run_id)
        spec = self.get_experiment(run.experiment_spec_id)
        alive = engine_alive_message(self._run_output_dir(spec.project_id, spec.id, run.id))
        # A paused run this backend supervises resumes in place; anything else alive is off limits.
        if alive is not None and not (run.status == "paused" and self._orchestrator.get_live_state(run_id)):
            raise InvalidRunTransition(f"cannot resume run {run_id}: {alive}")
        if run.status == "paused":
            if checkpoint_id is not None:
                raise InvalidRunTransition("paused runs resume in place")
            self._orchestrator.resume(run_id)
            return self.get_run(run_id)
        if run.status in {"stopped", "interrupted", "failed"}:
            target_ckpt = checkpoint_id
            if target_ckpt is None:
                ckpts = Repository(self._session, Checkpoint).find(run_id=run.id, limit=10_000)
                if not ckpts:
                    raise CheckpointNotFound(f"no checkpoints available to resume run: {run_id}")
                ckpts.sort(key=lambda item: (item.iteration, item.created_at), reverse=True)
                target_ckpt = ckpts[0].id
            return self.start_run(
                experiment_id=run.experiment_spec_id,
                kind=run.kind,
                created_by=created_by,
                resume_checkpoint_id=target_ckpt,
                parent_run_id=run.id,
                argv_override=argv_override,
            )
        raise InvalidRunTransition(f"cannot resume run in status {run.status}")

    def stop_run(self, run_id: str) -> ExperimentRun:
        self.get_run(run_id)
        self._orchestrator.stop(run_id)
        return self.get_run(run_id)

    def run_metrics(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        live = self._orchestrator.get_live_state(run_id)
        output_dir = Path(str((run.spec_snapshot or {}).get("output_dir") or ""))
        metrics: list[dict[str, Any]] = []
        log_tail: list[str] = []
        resources: dict[str, Any] = {}
        pause_warning = None
        if live is not None:
            metrics = live.metrics
            log_tail = live.log_tail
            resources = live.resources
            pause_warning = live.pause_warning
        elif output_dir.is_dir():
            from orbit_backend.training.orchestrator import _read_log_tail, _read_metrics_tail
            from orbit_backend.training.resources import sample_resources

            metrics = _read_metrics_tail(output_dir / "metrics.jsonl", limit=2000)
            log_tail = _read_log_tail(output_dir / "train.log", limit=400)
            resources = sample_resources()
        checkpoints = Repository(self._session, Checkpoint).find(run_id=run_id, limit=10_000)
        return {
            "run": run,
            "metrics": metrics,
            "log_tail": log_tail,
            "resources": resources,
            "pause_warning": pause_warning,
            "checkpoints": checkpoints,
        }

    def compare_runs(self, run_ids: list[str]) -> dict[str, Any]:
        if len(run_ids) < 2:
            raise TrainingConfigError("compare requires at least two run ids")
        runs: list[ExperimentRun] = []
        for run_id in run_ids:
            runs.append(self.get_run(run_id))
        configs = []
        curves = []
        for run in runs:
            snap = run.spec_snapshot or {}
            configs.append(
                {
                    "run_id": run.id,
                    "kind": run.kind,
                    "status": run.status,
                    "num_envs": snap.get("num_envs"),
                    "max_iterations": snap.get("max_iterations"),
                    "seed": snap.get("seed"),
                    "backend_id": snap.get("backend_id"),
                    "algorithm_profile_id": snap.get("algorithm_profile_id"),
                    "task_revision_id": snap.get("task_revision_id"),
                    "model_revision_id": snap.get("model_revision_id"),
                    "scene": snap.get("scene"),
                }
            )
            output_dir = Path(str(snap.get("output_dir") or ""))
            from orbit_backend.training.orchestrator import _read_metrics_tail

            curves.append(
                {
                    "run_id": run.id,
                    "metrics": _read_metrics_tail(output_dir / "metrics.jsonl", limit=2000)
                    if output_dir.is_dir()
                    else [],
                }
            )
        return {"runs": configs, "curves": curves}

    def list_checkpoints(self, run_id: str) -> list[Checkpoint]:
        self.get_run(run_id)
        return Repository(self._session, Checkpoint).find(run_id=run_id, limit=10_000)

    def _validate_run_preflight(
        self,
        *,
        spec: ExperimentSpec,
        model_rev: ModelRevision | None,
        task_rev: TaskRevision | None,
        task_snap: dict[str, Any],
        algo_snap: dict[str, Any] | None,
        save_interval: int | None,
        backend_id: str | None = None,
        dimensions: dict[str, Any] | None = None,
        teachers: list[dict[str, Any]] | None = None,
        expert_rule_config: dict[str, Any] | None = None,
        resume_checkpoint_id: str | None = None,
        warm_start_checkpoint_id: str | None = None,
        warm_start_teacher_artifact_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> CapabilityRejection | None:
        """Unified Model + Task + Role Binding + Capability + Algorithm + Backend gate."""
        effective_backend = backend_id if backend_id is not None else spec.backend_id
        backend_rej = check_backend_id(effective_backend)
        if backend_rej is None and effective_backend != spec.backend_id:
            backend_rej = check_backend_id(spec.backend_id)
        if backend_rej is not None:
            return backend_rej

        # 2. Model ownership, validation_status == "valid", compiled MJCF, and compile check.
        if model_rev is None:
            return CapabilityRejection(
                code="MODEL_INVALID",
                message=f"model revision not found: {spec.model_revision_id}",
                target="model_revision_id",
            )
        robot = Repository(self._session, RobotModel).get(model_rev.model_id)
        if robot is None or robot.project_id != spec.project_id:
            return CapabilityRejection(
                code="MODEL_INVALID",
                message="model revision does not belong to experiment project",
                target="model_revision_id",
            )
        if model_rev.validation_status != "valid":
            return CapabilityRejection(
                code="MODEL_INVALID",
                message=(
                    f"model revision validation_status must be 'valid' "
                    f"(got {model_rev.validation_status!r})"
                ),
                target="model_revision_id",
            )
        if model_rev.compiled_mjcf_artifact_id is None:
            return CapabilityRejection(
                code="MODEL_INVALID",
                message="model revision has no compiled MJCF artifact",
                target="model_revision_id",
            )
        compiled = Repository(self._session, Artifact).get(model_rev.compiled_mjcf_artifact_id)
        if compiled is None or not self._store.resolve(compiled.relative_path).is_file():
            return CapabilityRejection(
                code="MODEL_INVALID",
                message="compiled MJCF artifact is missing",
                target="model_revision_id",
            )

        importer = ModelImportService(self._session, self._store)
        try:
            validated_model = importer.validate_revision(
                model_id=model_rev.model_id,
                revision_id=model_rev.id,
                backend_id=effective_backend,
            )
        except (LookupError, InvalidMjcfPackage, OverrideError, OSError, ValueError) as exc:
            return CapabilityRejection(
                code="MODEL_INVALID",
                message=f"model revision failed to compile: {exc}",
                target="model_revision_id",
            )
        if validated_model["validation_status"] != "valid":
            model_errors = [
                item.get("message")
                for item in validated_model.get("diagnostics") or []
                if isinstance(item, dict) and item.get("level") == "ERROR" and item.get("message")
            ]
            detail = model_errors[0] if model_errors else "model revision compile validation failed"
            return CapabilityRejection(
                code="MODEL_INVALID",
                message=str(detail),
                target="model_revision_id",
            )
        structure = validated_model["structure"]
        if context is not None:
            context["model_structure"] = structure

        # 3. Task ownership, schema integrity, and Task <-> Model static validation.
        if task_rev is None:
            return CapabilityRejection(
                code="TASK_INVALID",
                message=f"task revision not found: {spec.task_revision_id}",
                target="task_revision_id",
            )
        task_def = Repository(self._session, TaskDefinition).get(task_rev.task_id)
        if task_def is None or task_def.project_id != spec.project_id:
            return CapabilityRejection(
                code="TASK_INVALID",
                message="task revision does not belong to experiment project",
                target="task_revision_id",
            )
        try:
            effective_task = TaskRevision.model_validate(task_snap)
        except ValidationError as exc:
            first = exc.errors()[0] if exc.errors() else {"loc": ("task_revision",), "msg": str(exc)}
            loc = ".".join(str(part) for part in first.get("loc", ("task_revision",)))
            return CapabilityRejection(
                code="TASK_INVALID",
                message=f"task snapshot invalid: {first.get('msg', str(exc))}",
                target=loc or "task_revision",
            )

        task_validation = validate_task_against_model(
            effective_task,
            structure,
            plugins_root=self._settings.plugins_root,
        )
        if context is not None:
            context["task_validation"] = task_validation
        if task_validation.status != "valid":
            errors = [item for item in task_validation.diagnostics if item.level == "ERROR"]
            first_err = errors[0] if errors else None
            if first_err is not None and first_err.code == "unknown_component_type":
                ctype = _component_type_for_target(effective_task, first_err.target) or first_err.target
                return CapabilityRejection(
                    code="UNKNOWN_COMPONENT",
                    message=first_err.message,
                    target=ctype,
                )
            if first_err is not None and first_err.code.startswith("plugin_"):
                cap_rej = check_task_capabilities(
                    task_snap,
                    engine_root=self._settings.engine_root,
                    model_structure=structure,
                )
                if cap_rej is not None:
                    return cap_rej
            return CapabilityRejection(
                code="TASK_INVALID",
                message=(
                    f"{first_err.code}: {first_err.message}"
                    if first_err is not None
                    else "task revision failed validation against model"
                ),
                target=first_err.target if first_err is not None else "task_revision",
            )

        if dimensions is not None:
            dimensions.update(observation_dim=task_validation.observation_dim, action_dim=task_validation.action_dim)

        # 4. Role binding evaluation (reject unbound and invalid).
        binding = effective_task.role_binding
        if not isinstance(binding, TaskRoleBinding):
            binding = TaskRoleBinding.model_validate(binding)
        binding_eval = evaluate_role_binding(
            binding,
            structure,
            task=effective_task,
            observation_dim=task_validation.observation_dim,
            action_dim=task_validation.action_dim,
        )
        if binding_eval.status != "valid":
            if binding_eval.status == "unbound":
                return CapabilityRejection(
                    code="ROLE_BINDING_UNBOUND",
                    message="task role_binding is unbound; bind robot roles before launching training",
                    target="role_binding",
                )
            binding_errors = [item for item in binding_eval.diagnostics if item.level == "ERROR"]
            first_b = binding_errors[0] if binding_errors else None
            return CapabilityRejection(
                code="ROLE_BINDING_INVALID",
                message=(
                    f"{first_b.code}: {first_b.message}"
                    if first_b is not None
                    else "task role_binding is invalid for bound model revision"
                ),
                target=first_b.target if first_b is not None else "role_binding",
            )

        # 5. Engine capability gate.
        cap_rejection = check_task_capabilities(
            task_snap,
            engine_root=self._settings.engine_root,
            model_structure=structure,
        )
        if cap_rejection is not None:
            return cap_rejection

        # 6. Algorithm profile validation.
        algo_rejection = check_algorithm_profile(
            algo_snap,
            save_interval=save_interval,
        )
        if algo_rejection is not None:
            return algo_rejection
        distill_rejection, frozen = check_distillation_start(
            session=self._session,
            store=self._store,
            spec=spec,
            task_snap=task_snap,
            algo_snap=algo_snap,
            teachers=teachers,
            expert_rule_config=expert_rule_config,
            resume_checkpoint_id=resume_checkpoint_id,
            warm_start_checkpoint_id=warm_start_checkpoint_id,
            action_dim=(dimensions or {}).get("action_dim") if dimensions is not None else None,
            warm_start_teacher_artifact_id=warm_start_teacher_artifact_id,
            max_iterations=(dimensions or {}).get("max_iterations"),
        )
        if frozen is not None and dimensions is not None:
            dimensions.update(frozen)
        return distill_rejection

    def _build_smoke_spec(
        self,
        *,
        snapshot: dict[str, Any],
        compiled_abs: Path,
        model_assets_dir: Path | None,
        task_snap: dict[str, Any],
        output_dir: Path,
        resume_checkpoint: str | None,
        warm_start_checkpoint: str | None,
        save_interval: int,
    ) -> dict[str, Any]:
        smoke_spec: dict[str, Any] = {
            "workspace_root": str(self._settings.workspace),
            "compiled_mjcf_path": str(compiled_abs),
            "model_assets_dir": str(model_assets_dir) if model_assets_dir is not None else None,
            "task_revision": task_snap,
            "algorithm": snapshot["algorithm"],
            "num_envs": snapshot["num_envs"],
            "max_iterations": snapshot["max_iterations"],
            "save_interval": save_interval,
            "seed": snapshot["seed"],
            "resume_checkpoint": resume_checkpoint,
            "warm_start_checkpoint": warm_start_checkpoint,
            "warm_start_checkpoint_id": snapshot.get("warm_start_checkpoint_id"),
            "load_mode": snapshot.get("load_mode") or ("resume" if resume_checkpoint else "train"),
            "output_dir": str(output_dir),
            "plugin_hashes": {},
        }
        if algorithm_kind(snapshot.get("algorithm") if isinstance(snapshot.get("algorithm"), dict) else None) == DISTILLATION_ALGORITHM_KIND:
            teachers = snapshot.get("teachers") or []
            try:
                copied = copy_teacher_weights(
                    store=self._store,
                    output_dir=output_dir,
                    teachers=list(teachers),
                )
            except (OSError, ValueError) as exc:
                raise TrainingConfigError(f"teacher weights changed before launch: {exc}") from exc
            lineage_path = output_dir / "distillation_lineage.json"
            snapshot["teachers"] = copied
            snapshot["distillation_lineage_path"] = str(lineage_path)
            smoke_spec["teachers"] = copied
            smoke_spec["expert_rule_config"] = snapshot.get("expert_rule_config")
            smoke_spec["teacher_student_mappings"] = snapshot.get("teacher_student_mappings")
            smoke_spec["observation_mappings"] = snapshot.get("observation_mappings")
            smoke_spec["student_observation_contract"] = snapshot.get("student_observation_contract")
            smoke_spec["distillation_lineage_path"] = str(lineage_path)
            if snapshot.get("resume_lineage"):
                smoke_spec["resume_lineage"] = snapshot["resume_lineage"]
            warm_teacher = snapshot.get("warm_start_teacher")
            if isinstance(warm_teacher, dict):
                try:
                    copied_warm = copy_teacher_weights(
                        store=self._store,
                        output_dir=output_dir,
                        teachers=[warm_teacher],
                        subdir="warm_start_teacher",
                    )[0]
                except (OSError, ValueError) as exc:
                    raise TrainingConfigError(f"warm start teacher weights changed before launch: {exc}") from exc
                snapshot["warm_start_teacher"] = copied_warm
                smoke_spec["warm_start_teacher"] = copied_warm
        return smoke_spec

    def _create_rejected_run(
        self,
        *,
        spec: ExperimentSpec,
        kind: RunKind,
        created_by: CreatedBy,
        parent_run_id: str | None,
        resume_checkpoint_id: str | None,
        snapshot: dict[str, Any],
        rejection: CapabilityRejection,
    ) -> ExperimentRun:
        run = ExperimentRun(
            experiment_spec_id=spec.id,
            kind=kind,
            status="failed",
            parent_run_id=parent_run_id,
            resume_checkpoint_id=resume_checkpoint_id,
            spec_snapshot=snapshot,
            dependency_versions=_dependency_versions(),
            created_by=created_by,
        )
        Repository(self._session, ExperimentRun).add(run)
        self._session.flush()

        output_dir = self._run_output_dir(spec.project_id, spec.id, run.id)
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot["output_dir"] = str(output_dir)
        self._apply_rejection_payload(snapshot=snapshot, output_dir=output_dir, rejection=rejection)
        Repository(self._session, ExperimentRun).update(
            run.id,
            status="failed",
            spec_snapshot=snapshot,
            updated_at=utcnow(),
        )
        self._session.commit()
        refreshed = Repository(self._session, ExperimentRun).get(run.id)
        assert refreshed is not None
        return refreshed

    @staticmethod
    def _apply_rejection_payload(
        *,
        snapshot: dict[str, Any],
        output_dir: Path,
        rejection: CapabilityRejection,
    ) -> None:
        error_payload = rejection.as_error()
        result_payload = {
            "status": "failed",
            "checkpoint_path": None,
            "checkpoint_sha256": None,
            "finite": False,
            "iterations": 0,
            "metrics_path": None,
            "error": error_payload,
        }
        result_path = output_dir / "result.json"
        result_path.write_text(
            json.dumps(result_payload, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        snapshot["error"] = error_payload
        snapshot["_runtime"] = {
            "error": f"{rejection.code}: {rejection.message}",
            "error_code": rejection.code,
            "error_target": rejection.target,
            "result": result_payload,
        }

    def _assert_smoke_gate(self, experiment_id: str) -> None:
        runs = Repository(self._session, ExperimentRun).find(
            experiment_spec_id=experiment_id,
            limit=10_000,
        )
        if not any(run.kind == "smoke" and run.status == "completed" for run in runs):
            raise SmokeGateError(
                "formal training requires a completed smoke run for this experiment"
            )

    def _require_project(self, project_id: str) -> Project:
        project = Repository(self._session, Project).get(project_id)
        if project is None:
            raise TrainingConfigError(f"project not found: {project_id}")
        return project

    def _resolve_model_assets_dir(self, model_rev: ModelRevision) -> Path | None:
        robot = Repository(self._session, RobotModel).get(model_rev.model_id)
        if robot is None:
            return None
        try:
            return revision_assets_dir(self._store, self._session, robot, model_rev)
        except InvalidMjcfPackage as exc:
            raise TrainingConfigError(str(exc)) from exc

    def _run_output_dir(self, project_id: str, experiment_id: str, run_id: str) -> Path:
        return (
            self._settings.artifacts_root
            / project_id
            / "experiments"
            / experiment_id
            / "runs"
            / run_id
        )

    def _engine_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["ORBIT_WORKSPACE"] = str(self._settings.workspace)
        # rsl_rl imports GitPython even on images without a git executable.
        env["GIT_PYTHON_REFRESH"] = "quiet"
        return env

    def _build_engine_argv(self, *, spec_path: Path, output_dir: Path) -> list[str]:
        if self._settings.engine_python is not None:
            return [
                str(self._settings.engine_python),
                "-m",
                "orbit_engine_mjlab.smoke",
                "--spec",
                str(spec_path),
                "--output-dir",
                str(output_dir),
            ]
        root = resolve_engine_root(configured=self._settings.engine_root)
        if root is None:
            raise TrainingConfigError(
                "engine-mjlab root not found; set ORBIT_ENGINE_PYTHON or ORBIT_ENGINE_ROOT"
            )
        return [
            "uv",
            "run",
            "--frozen",
            "--no-sync",
            "--offline",
            "--project",
            str(root),
            "python",
            "-m",
            "orbit_engine_mjlab.smoke",
            "--spec",
            str(spec_path),
            "--output-dir",
            str(output_dir),
        ]


def _component_type_for_target(task: TaskRevision, target: str) -> str | None:
    """Resolve ``component_type`` from a validation target such as ``rewards[0].mystery``."""
    bracket = target.find("[")
    close = target.find("]", bracket + 1) if bracket > 0 else -1
    if bracket <= 0 or close <= bracket + 1:
        return None
    section = target[:bracket]
    if section not in TASK_SECTIONS:
        return None
    index_raw = target[bracket + 1 : close]
    if not index_raw.isdigit():
        return None
    items = getattr(task, section, None)
    idx = int(index_raw)
    if isinstance(items, list) and 0 <= idx < len(items):
        return items[idx].component_type
    return None


def _dependency_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "platform": sys.platform,
    }
    for package in ("mjlab", "torch", "warp", "rsl_rl"):
        try:
            mod = __import__(package if package != "warp" else "warp")
            versions[package] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[package] = "unavailable"
    return versions
