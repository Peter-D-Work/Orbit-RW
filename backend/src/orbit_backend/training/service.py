"""Experiment Manager: create specs, freeze snapshots, gate smoke → train."""

from __future__ import annotations

import json
import os
import platform
import secrets
import shutil
import sys
from hmac import compare_digest
from pathlib import Path
from typing import Any, Literal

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
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.tasks.binding import TaskRoleBinding, binding_to_hash_dict
from orbit_backend.tasks.scene import TaskScene, scene_to_hash_dict
from orbit_backend.training.capabilities import (
    CapabilityRejection,
    check_algorithm_profile,
    check_task_capabilities,
)
from orbit_backend.training.errors import (
    ApprovalForbidden,
    CheckpointNotFound,
    ExperimentNotFound,
    InvalidApprovalToken,
    InvalidRunTransition,
    RunNotFound,
    SmokeGateError,
    TrainingConfigError,
)
from orbit_backend.training.orchestrator import PAUSE_VRAM_WARNING_KEY, TrainingOrchestrator

SMOKE_NUM_ENVS = 64
SMOKE_MAX_ITERATIONS = 5
AGENT_ENV_THRESHOLD = 64
AGENT_ITER_THRESHOLD = 20
DEFAULT_ALGORITHM_ID = "ppo_default"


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
        "commands": [item.model_dump(mode="json") for item in revision.commands],
        "observations": [item.model_dump(mode="json") for item in revision.observations],
        "actions": [item.model_dump(mode="json") for item in revision.actions],
        "rewards": [item.model_dump(mode="json") for item in revision.rewards],
        "terminations": [item.model_dump(mode="json") for item in revision.terminations],
        "events": [item.model_dump(mode="json") for item in revision.events],
        "randomization": [item.model_dump(mode="json") for item in revision.randomization],
        "curriculum": [item.model_dump(mode="json") for item in revision.curriculum],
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

    def start_run(
        self,
        *,
        experiment_id: str,
        kind: RunKind,
        created_by: CreatedBy = "gui",
        resume_checkpoint_id: str | None = None,
        parent_run_id: str | None = None,
        approve: bool = False,
        argv_override: list[str] | None = None,
    ) -> ExperimentRun:
        spec = self.get_experiment(experiment_id)
        num_envs = SMOKE_NUM_ENVS if kind == "smoke" else spec.num_envs
        max_iterations = SMOKE_MAX_ITERATIONS if kind == "smoke" else spec.max_iterations

        model_rev = Repository(self._session, ModelRevision).get(spec.model_revision_id)
        task_rev = Repository(self._session, TaskRevision).get(spec.task_revision_id)
        algo = Repository(self._session, AlgorithmProfile).get(spec.algorithm_profile_id)
        if model_rev is None or task_rev is None or algo is None:
            raise TrainingConfigError("experiment references missing model/task/algorithm")
        if model_rev.compiled_mjcf_artifact_id is None:
            raise TrainingConfigError("model revision has no compiled MJCF")

        compiled = Repository(self._session, Artifact).get(model_rev.compiled_mjcf_artifact_id)
        if compiled is None:
            raise TrainingConfigError("compiled MJCF artifact missing")
        model_assets_dir = self._resolve_model_assets_dir(model_rev)

        task_snap = task_revision_snapshot(task_rev)
        snapshot: dict[str, Any] = {
            "project_id": spec.project_id,
            "experiment_spec_id": spec.id,
            "name": spec.name,
            "kind": kind,
            "model_revision_id": spec.model_revision_id,
            "task_revision_id": spec.task_revision_id,
            "backend_id": spec.backend_id,
            "algorithm_profile_id": spec.algorithm_profile_id,
            "algorithm": algo.model_dump(mode="json"),
            "num_envs": num_envs,
            "max_iterations": max_iterations,
            "save_interval": spec.save_interval,
            "seed": spec.seed,
            "task_revision": task_snap,
            "scene": task_snap["scene"],
            "compiled_mjcf_relative_path": compiled.relative_path,
            "model_assets_dir": str(model_assets_dir) if model_assets_dir is not None else None,
        }

        rejection = check_task_capabilities(
            task_snap,
            engine_root=self._settings.engine_root,
        )
        if rejection is None:
            rejection = check_algorithm_profile(
                snapshot["algorithm"],
                save_interval=spec.save_interval,
            )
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

        resume_path: Path | None = None
        if resume_checkpoint_id is not None:
            ckpt = Repository(self._session, Checkpoint).get(resume_checkpoint_id)
            if ckpt is None:
                raise CheckpointNotFound(f"checkpoint not found: {resume_checkpoint_id}")
            art = Repository(self._session, Artifact).get(ckpt.artifact_id)
            if art is None:
                raise CheckpointNotFound("checkpoint artifact missing")
            resume_path = self._store.resolve(art.relative_path)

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

        # Engine requires resume_checkpoint inside output_dir.
        resume_in_output: Path | None = None
        if resume_path is not None:
            resume_in_output = output_dir / "resume_checkpoint.pt"
            shutil.copy2(resume_path, resume_in_output)
            snapshot["resume_checkpoint_path"] = str(resume_in_output)
            Repository(self._session, ExperimentRun).update(
                run.id,
                spec_snapshot=snapshot,
                updated_at=utcnow(),
            )

        compiled_abs = self._store.resolve(compiled.relative_path)
        smoke_spec = {
            "workspace_root": str(self._settings.workspace),
            "compiled_mjcf_path": str(compiled_abs),
            "model_assets_dir": str(model_assets_dir) if model_assets_dir is not None else None,
            "task_revision": task_snap,
            "algorithm": snapshot["algorithm"],
            "num_envs": num_envs,
            "max_iterations": max_iterations,
            "save_interval": spec.save_interval,
            "seed": spec.seed,
            "resume_checkpoint": str(resume_in_output) if resume_in_output else None,
            "output_dir": str(output_dir),
            "plugin_hashes": {},
        }
        spec_path = output_dir / "smoke_spec.json"
        spec_path.write_text(json.dumps(smoke_spec, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

        if argv_override is not None:
            argv = list(argv_override)
        else:
            argv = self._build_engine_argv(spec_path=spec_path, output_dir=output_dir)

        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["ORBIT_WORKSPACE"] = str(self._settings.workspace)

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
        if approval_token is not None:
            if not expected_token or not compare_digest(
                approval_token.encode("utf-8"), str(expected_token).encode("utf-8")
            ):
                raise InvalidApprovalToken("approval token is invalid")

        approval.update(
            {
                "status": "approved",
                "decided_by": actor,
                "decided_at": utcnow().isoformat(),
                "comment": comment,
            }
        )
        snapshot["_approval"] = approval

        output_dir = self._run_output_dir(spec.project_id, spec.id, run.id)
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot["output_dir"] = str(output_dir)

        task_snap = snapshot["task_revision"]
        algo_snap = snapshot.get("algorithm")
        if algo_snap is None:
            algo = Repository(self._session, AlgorithmProfile).get(spec.algorithm_profile_id)
            if algo is not None:
                algo_snap = algo.model_dump(mode="json")
                snapshot["algorithm"] = algo_snap
        save_interval = snapshot.get("save_interval", spec.save_interval)
        rejection = check_task_capabilities(
            task_snap,
            engine_root=self._settings.engine_root,
        )
        if rejection is None:
            rejection = check_algorithm_profile(
                algo_snap,
                save_interval=save_interval,
            )
        if rejection is not None:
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

        resume_raw = snapshot.get("resume_checkpoint_path")
        if resume_raw is None and run.resume_checkpoint_id is not None:
            ckpt = Repository(self._session, Checkpoint).get(run.resume_checkpoint_id)
            if ckpt is None:
                raise CheckpointNotFound(f"checkpoint not found: {run.resume_checkpoint_id}")
            art = Repository(self._session, Artifact).get(ckpt.artifact_id)
            if art is None:
                raise CheckpointNotFound("checkpoint artifact missing")
            resume_src = self._store.resolve(art.relative_path)
            resume_in_output = output_dir / "resume_checkpoint.pt"
            shutil.copy2(resume_src, resume_in_output)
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
        smoke_spec = {
            "workspace_root": str(self._settings.workspace),
            "compiled_mjcf_path": str(compiled_abs),
            "model_assets_dir": snapshot.get("model_assets_dir"),
            "task_revision": task_snap,
            "algorithm": algo_snap,
            "num_envs": snapshot["num_envs"],
            "max_iterations": snapshot["max_iterations"],
            "save_interval": int(save_interval),
            "seed": snapshot["seed"],
            "resume_checkpoint": resume_raw,
            "output_dir": str(output_dir),
            "plugin_hashes": {},
        }
        spec_path = output_dir / "smoke_spec.json"
        spec_path.write_text(json.dumps(smoke_spec, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        argv = argv_override if argv_override is not None else self._build_engine_argv(
            spec_path=spec_path, output_dir=output_dir
        )
        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["ORBIT_WORKSPACE"] = str(self._settings.workspace)
        self._session.commit()
        try:
            self._orchestrator.start_process(
                run_id=run.id,
                kind=run.kind,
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
        updated = Repository(self._session, ExperimentRun).update(
            run.id,
            status="stopped",
            spec_snapshot=snapshot,
            updated_at=utcnow(),
        )
        return updated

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
        if run.status == "paused":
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
        self._orchestrator.resume(run_id)
        return self.get_run(run_id)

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
        if robot is None or robot.base_asset_bundle_id is None:
            return None
        bundle = Repository(self._session, Artifact).get(robot.base_asset_bundle_id)
        if bundle is None:
            return None
        bundle_path = self._store.resolve(bundle.relative_path)
        return bundle_path.parent if bundle_path.parent.is_dir() else None

    def _run_output_dir(self, project_id: str, experiment_id: str, run_id: str) -> Path:
        return (
            self._settings.artifacts_root
            / project_id
            / "experiments"
            / experiment_id
            / "runs"
            / run_id
        )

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
