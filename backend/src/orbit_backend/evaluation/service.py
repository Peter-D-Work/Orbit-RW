"""Evaluation Lab service: checkpoint eval + policy export."""

from __future__ import annotations

import ctypes.util
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from orbit_backend.tasks.observation_params import export_contract
from orbit_backend.config import Settings
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    AlgorithmProfile,
    Artifact,
    Checkpoint,
    Evaluation,
    EvaluationProtocol,
    ExperimentRun,
    ExperimentSpec,
    ModelRevision,
    Project,
    RobotModel,
    TaskRevision,
)
from orbit_backend.envdiag.service import resolve_engine_root
from orbit_backend.evaluation.deployment_adapter import validate_deployment_adapter_config
from orbit_backend.evaluation.errors import (
    CheckpointNotFound,
    EvaluationConfigError,
    EvaluationConflict,
    EvaluationNotFound,
    EvaluationProtocolNotFound,
    ExportNotFound,
    PathContainmentError,
)
from orbit_backend.evaluation.orchestrator import EvaluationOrchestrator
from orbit_backend.evaluation.protocol import (
    compare_protocol_results,
    validate_protocol_payload,
)
from orbit_backend.evaluation.snapshots import (
    check_protocol_snapshots,
    resolve_checkpoint_target,
    resolve_policy_artifact_target,
)
from orbit_backend.evaluation.twist import validate_twist_override
from orbit_backend.ids import new_id
from orbit_backend.mjcf.errors import InvalidMjcfPackage
from orbit_backend.mjcf.overrides import OverrideError
from orbit_backend.mjcf.service import ModelImportService
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.training.algorithms import inference_algorithm_profile
from orbit_backend.training.capabilities import check_algorithm_profile
from orbit_backend.training.service import task_revision_snapshot


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _task_has_actuator_models(task: TaskRevision) -> bool:
    """Only model-structure-dependent backlash checks need the MJCF compile."""
    scene = task.scene
    if isinstance(scene, dict):
        return bool(scene.get("actuator_models"))
    return bool(getattr(scene, "actuator_models", None))


CPU_OSMESA_VIDEO_SKIP_REASON = (
    "CPU fallback has no working renderer for video: OSMesa (libOSMesa) is not "
    "available on this host, so the evaluation ran without video"
)


def osmesa_available() -> bool:
    """Whether the OSMesa software OpenGL library can be loaded on this host."""
    try:
        return ctypes.util.find_library("OSMesa") is not None
    except OSError:
        return False


def select_render_plan(
    *,
    use_gpu: bool,
    record_video: bool,
    osmesa_ok: bool,
) -> tuple[str, bool, str | None]:
    """Choose MUJOCO_GL and whether video can be recorded for an eval subprocess.

    Returns (mujoco_gl, effective_record_video, video_skipped_reason).

    GPU evals keep EGL rendering. CPU fallbacks never touch the GPU: they use
    OSMesa only when video was requested and OSMesa is available, otherwise
    MuJoCo runs with rendering disabled and the reason is recorded.
    """
    if use_gpu:
        return "egl", record_video, None
    if not record_video:
        return "disabled", False, None
    if osmesa_ok:
        return "osmesa", True, None
    return "disabled", False, CPU_OSMESA_VIDEO_SKIP_REASON


def build_engine_env(
    base: dict[str, str],
    *,
    gl: str,
    workspace: str,
) -> dict[str, str]:
    """Build a clean subprocess environment for engine jobs.

    A backend process that imported MuJoCo (for example with MUJOCO_GL=egl) has
    PYOPENGL_PLATFORM forced into os.environ; inheriting it into a child that
    selects another backend makes PyOpenGL reject the child's MUJOCO_GL. The
    child's own MuJoCo import sets PYOPENGL_PLATFORM from MUJOCO_GL.
    """
    env = dict(base)
    env.pop("PYOPENGL_PLATFORM", None)
    env["MUJOCO_GL"] = gl
    env["ORBIT_WORKSPACE"] = workspace
    return env


class EvaluationService:
    def __init__(
        self,
        session: Session,
        *,
        settings: Settings,
        artifact_store: ArtifactStore,
        orchestrator: EvaluationOrchestrator,
        training_gpu_lock: Any | None = None,
    ) -> None:
        self._session = session
        self._settings = settings
        self._store = artifact_store
        self._orchestrator = orchestrator
        self._training_gpu_lock = training_gpu_lock

    def list_evaluations(self, checkpoint_id: str) -> list[Evaluation]:
        self._require_checkpoint(checkpoint_id)
        return Repository(self._session, Evaluation).find(
            checkpoint_id=checkpoint_id,
            limit=10_000,
        )

    def get_evaluation(self, evaluation_id: str) -> Evaluation:
        evl = Repository(self._session, Evaluation).get(evaluation_id)
        if evl is None:
            raise EvaluationNotFound(f"evaluation not found: {evaluation_id}")
        return evl

    def create_protocol(self, project_id: str, payload: dict[str, Any]) -> EvaluationProtocol:
        project = Repository(self._session, Project).get(project_id)
        if project is None:
            raise EvaluationConfigError(f"project not found: {project_id}")
        task = Repository(self._session, TaskRevision).get(str(payload.get("task_revision_id") or ""))
        if task is None:
            raise EvaluationConfigError("task revision missing")
        model = Repository(self._session, ModelRevision).get(str(payload.get("model_revision_id") or ""))
        if model is None:
            raise EvaluationConfigError("model revision missing")
        model_structure = (
            self._load_model_structure(model) if _task_has_actuator_models(task) else None
        )
        body = validate_protocol_payload(payload, task=task, model_structure=model_structure)
        protocol = EvaluationProtocol(project_id=project_id, **body)
        Repository(self._session, EvaluationProtocol).add(protocol)
        return protocol

    def _load_model_structure(self, model: ModelRevision) -> dict[str, Any] | None:
        """Load the model structure the same way training preflight does.

        Returns None when the structure truly cannot be loaded (missing/invalid model
        revision or artifact), so protocol validation defers XML backlash command-field
        checks to the engine.
        """
        if model.validation_status != "valid" or model.compiled_mjcf_artifact_id is None:
            return None
        compiled = Repository(self._session, Artifact).get(model.compiled_mjcf_artifact_id)
        if compiled is None or not self._store.resolve(compiled.relative_path).is_file():
            return None
        try:
            validated = ModelImportService(self._session, self._store).validate_revision(
                model_id=model.model_id,
                revision_id=model.id,
                backend_id="mjlab_warp",
            )
        except (LookupError, InvalidMjcfPackage, OverrideError, OSError, ValueError):
            return None
        if validated.get("validation_status") != "valid":
            return None
        structure = validated.get("structure")
        return structure if isinstance(structure, dict) else None

    def get_protocol(self, protocol_id: str) -> EvaluationProtocol:
        protocol = Repository(self._session, EvaluationProtocol).get(protocol_id)
        if protocol is None:
            raise EvaluationProtocolNotFound(f"evaluation protocol not found: {protocol_id}")
        return protocol

    def resolve_protocol_target(
        self,
        *,
        checkpoint_id: str | None,
        policy_artifact_id: str | None,
    ) -> dict[str, Any]:
        if bool(checkpoint_id) == bool(policy_artifact_id):
            raise EvaluationConfigError("provide exactly one of checkpoint_id or policy_artifact_id")
        if checkpoint_id:
            return resolve_checkpoint_target(self._session, checkpoint_id)
        assert policy_artifact_id is not None
        return resolve_policy_artifact_target(self._session, policy_artifact_id)

    def compare_protocol_regression(
        self,
        protocol_id: str,
        *,
        left_evaluation_id: str,
        right_evaluation_id: str,
    ) -> dict[str, Any]:
        protocol = self.get_protocol(protocol_id)
        left = self.get_evaluation(left_evaluation_id)
        right = self.get_evaluation(right_evaluation_id)
        return compare_protocol_results(protocol=protocol, left=left, right=right)

    def start_evaluation(
        self,
        *,
        checkpoint_id: str,
        num_episodes: int = 1,
        record_video: bool = True,
        realtime: bool = False,
        seed: int = 42,
        max_steps: int = 250,
        prefer_gpu: bool = True,
        argv_override: list[str] | None = None,
        twist_override: Any = None,
    ) -> Evaluation:
        if num_episodes < 1:
            raise EvaluationConfigError("num_episodes must be >= 1")
        if max_steps < 1 or max_steps > 10_000:
            raise EvaluationConfigError("max_steps must be in 1..10000")

        ctx = self._checkpoint_context(checkpoint_id)
        try:
            normalized_twist = validate_twist_override(
                twist_override, task=ctx["task_revision"]
            )
        except ValueError as exc:
            raise EvaluationConfigError(str(exc)) from exc
        algorithm = inference_algorithm_profile(ctx.get("algorithm"))
        self._require_snapshot_algorithm(algorithm)
        evaluation = Evaluation(
            checkpoint_id=checkpoint_id,
            num_episodes=num_episodes,
            seed=seed,
            status="running",
            summary_metrics={},
        )
        Repository(self._session, Evaluation).add(evaluation)
        self._session.flush()

        output_dir = (
            self._settings.artifacts_root
            / ctx["project_id"]
            / "evaluations"
            / evaluation.id
            / "work"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        # Copy checkpoint into the work dir for path containment.
        ckpt_local = output_dir / "checkpoint.pt"
        shutil.copy2(ctx["checkpoint_path"], ckpt_local)

        use_gpu = prefer_gpu and self._gpu_available_for_eval()
        gl, effective_record_video, video_skipped_reason = select_render_plan(
            use_gpu=use_gpu,
            record_video=record_video,
            osmesa_ok=osmesa_available(),
        )
        device = "cuda:0" if use_gpu else "cpu"

        spec = {
            "workspace_root": str(self._settings.workspace),
            "compiled_mjcf_path": str(ctx["compiled_mjcf_path"]),
            "model_assets_dir": (
                str(ctx["model_assets_dir"]) if ctx["model_assets_dir"] is not None else None
            ),
            "task_revision": ctx["task_revision"],
            "policy_id": "student",
            "algorithm": algorithm,
            "checkpoint_path": str(ckpt_local),
            "output_dir": str(output_dir),
            "num_episodes": num_episodes,
            "seed": seed,
            "max_steps": max_steps,
            "realtime": realtime,
            "record_video": effective_record_video,
            "device": device,
            "mujoco_gl": gl,
        }
        if video_skipped_reason:
            spec["video_skipped_reason"] = video_skipped_reason
        if normalized_twist is not None:
            spec["twist_override"] = normalized_twist
        spec_path = output_dir / "eval_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

        argv = argv_override if argv_override is not None else self._build_engine_argv(
            module="orbit_engine_mjlab.evaluate",
            spec_path=spec_path,
            output_dir=output_dir,
        )
        env = build_engine_env(
            os.environ, gl=gl, workspace=str(self._settings.workspace)
        )

        self._session.commit()
        try:
            self._orchestrator.start_job(
                job_id=evaluation.id,
                kind="evaluation",
                argv=argv,
                output_dir=output_dir,
                env=env,
                use_gpu=use_gpu,
                meta={
                    "project_id": ctx["project_id"],
                    "num_episodes": num_episodes,
                    "record_video": effective_record_video,
                    "record_video_requested": record_video,
                    "video_skipped_reason": video_skipped_reason,
                    "checkpoint_id": checkpoint_id,
                    "twist_override": normalized_twist,
                },
            )
        except Exception as exc:
            Repository(self._session, Evaluation).update(
                evaluation.id,
                status="failed",
                summary_metrics={"error": f"{type(exc).__name__}: {exc}"},
            )
            self._session.commit()
            if "GPU locked" in str(exc):
                raise EvaluationConflict(str(exc)) from exc
            raise

        refreshed = Repository(self._session, Evaluation).get(evaluation.id)
        assert refreshed is not None
        return refreshed

    def start_protocol_evaluation(
        self,
        *,
        protocol_id: str,
        checkpoint_id: str | None = None,
        policy_artifact_id: str | None = None,
        prefer_gpu: bool = True,
        argv_override: list[str] | None = None,
        resumed_from_evaluation_id: str | None = None,
        cells_source_dir: Path | None = None,
    ) -> Evaluation:
        protocol = self.get_protocol(protocol_id)
        target = self.resolve_protocol_target(
            checkpoint_id=checkpoint_id,
            policy_artifact_id=policy_artifact_id,
        )
        checked = check_protocol_snapshots(self._session, protocol=protocol, target=target)
        algorithm = inference_algorithm_profile(checked.get("algorithm"))
        self._require_snapshot_algorithm(algorithm)

        ctx = self._target_runtime_context(protocol, target)
        try:
            normalized_twist = validate_twist_override(
                protocol.twist_override, task=checked["task_revision"]
            )
        except ValueError as exc:
            raise EvaluationConfigError(str(exc)) from exc
        weight_path = ctx["weight_path"]
        sha_before = hashlib.sha256(weight_path.read_bytes()).hexdigest()

        evaluation = Evaluation(
            checkpoint_id=checkpoint_id,
            policy_artifact_id=policy_artifact_id,
            protocol_id=protocol.id,
            resumed_from_evaluation_id=resumed_from_evaluation_id,
            num_episodes=protocol.num_episodes,
            seed=protocol.seeds[0],
            status="running",
            summary_metrics={},
        )
        try:
            Repository(self._session, Evaluation).add(evaluation)
        except IntegrityError as exc:
            self._session.rollback()
            if resumed_from_evaluation_id is not None:
                raise EvaluationConflict(
                    f"evaluation {resumed_from_evaluation_id} is already being resumed"
                ) from exc
            raise
        self._session.flush()

        output_dir = (
            self._settings.artifacts_root
            / ctx["project_id"]
            / "evaluations"
            / evaluation.id
            / "work"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        if cells_source_dir is not None and cells_source_dir.is_dir():
            shutil.copytree(cells_source_dir, output_dir / "cells", dirs_exist_ok=True)
        weight_local = output_dir / "checkpoint.pt"
        shutil.copy2(weight_path, weight_local)

        use_gpu = prefer_gpu and self._gpu_available_for_eval()
        gl, _, _ = select_render_plan(
            use_gpu=use_gpu,
            record_video=False,
            osmesa_ok=osmesa_available(),
        )
        device = "cuda:0" if use_gpu else "cpu"
        spec = {
            "workspace_root": str(self._settings.workspace),
            "compiled_mjcf_path": str(ctx["compiled_mjcf_path"]),
            "model_assets_dir": (
                str(ctx["model_assets_dir"]) if ctx["model_assets_dir"] is not None else None
            ),
            # Keep the ORIGINAL task scene: each protocol scene is applied per cell
            # by the engine against this base, so inherited sections never leak
            # between scenes.
            "task_revision": checked["task_revision"],
            "policy_id": target["policy_id"],
            "observation_contract": export_contract(checked["observation_contract"]),
            "observation_group": checked["observation_group"],
            "algorithm": algorithm,
            "checkpoint_path": str(weight_local),
            "output_dir": str(output_dir),
            "num_episodes": protocol.num_episodes,
            "seed": protocol.seeds[0],
            "max_steps": protocol.max_steps,
            "realtime": False,
            "record_video": False,
            "device": device,
            "mujoco_gl": gl,
            "protocol": {
                "id": protocol.id,
                "content_sha256": protocol.content_sha256,
                "seeds": protocol.seeds,
                # Scenes are stored already resolved against the task scene at
                # protocol creation; pass them as complete per-cell scenes so the
                # engine applies each one exactly once without re-inheriting.
                "scenes": [
                    {"scene_id": item.scene_id, "scene": item.scene}
                    for item in protocol.scenes
                ],
                "metrics": [item.model_dump(mode="json") for item in protocol.metrics],
                "pass_criteria": (
                    [item.model_dump(mode="json") for item in protocol.pass_criteria]
                    if protocol.pass_criteria
                    else None
                ),
                "num_episodes": protocol.num_episodes,
                "max_steps": protocol.max_steps,
            },
            "target": {"kind": target["kind"], "id": target["id"]},
        }
        if target["kind"] == "policy_artifact":
            spec["normalization"] = dict(
                target.get("normalization")
                or checked["observation_contract"].get("normalization")
                or {}
            )
            spec["network_architecture"] = dict(target.get("network_architecture") or {})
        if normalized_twist is not None:
            spec["twist_override"] = normalized_twist
        if resumed_from_evaluation_id is not None:
            spec["resumed_from_evaluation_id"] = resumed_from_evaluation_id
        spec_path = output_dir / "eval_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

        argv = argv_override if argv_override is not None else self._build_engine_argv(
            module="orbit_engine_mjlab.evaluate",
            spec_path=spec_path,
            output_dir=output_dir,
        )
        env = build_engine_env(
            os.environ, gl=gl, workspace=str(self._settings.workspace)
        )

        self._session.commit()
        try:
            self._orchestrator.start_job(
                job_id=evaluation.id,
                kind="evaluation",
                argv=argv,
                output_dir=output_dir,
                env=env,
                use_gpu=use_gpu,
                meta={
                    "project_id": ctx["project_id"],
                    "num_episodes": protocol.num_episodes,
                    "record_video": False,
                    "checkpoint_id": checkpoint_id,
                    "policy_artifact_id": policy_artifact_id,
                    "protocol_id": protocol.id,
                    "resumed_from_evaluation_id": resumed_from_evaluation_id,
                    "protocol_content_sha256": protocol.content_sha256,
                    "target": {"kind": target["kind"], "id": target["id"]},
                    "model_revision_id": protocol.model_revision_id,
                    "task_revision_id": protocol.task_revision_id,
                    "observation_contract": export_contract(checked["observation_contract"]),
                    "algorithm": algorithm,
                    "seeds": protocol.seeds,
                    "scenes": [item.model_dump(mode="json") for item in protocol.scenes],
                    "max_steps": protocol.max_steps,
                    "weight_path": str(weight_path),
                    "weight_sha256_before": sha_before,
                    "twist_override": normalized_twist,
                },
            )
        except Exception as exc:
            Repository(self._session, Evaluation).update(
                evaluation.id,
                status="failed",
                summary_metrics={"error": f"{type(exc).__name__}: {exc}"},
            )
            self._session.commit()
            if "GPU locked" in str(exc):
                raise EvaluationConflict(str(exc)) from exc
            raise

        refreshed = Repository(self._session, Evaluation).get(evaluation.id)
        assert refreshed is not None
        return refreshed

    def resume_protocol_evaluation(
        self,
        evaluation_id: str,
        *,
        prefer_gpu: bool = True,
        argv_override: list[str] | None = None,
    ) -> Evaluation:
        source = self.get_evaluation(evaluation_id)
        if source.protocol_id is None:
            raise EvaluationConfigError("only protocol evaluations can be resumed")
        if source.status == "completed":
            raise EvaluationConflict(f"evaluation already completed: {evaluation_id}")
        live = self._orchestrator.get_job(evaluation_id)
        if live is not None and live.status == "running":
            raise EvaluationConflict(f"evaluation is still running: {evaluation_id}")
        for candidate in Repository(self._session, Evaluation).find(
            resumed_from_evaluation_id=evaluation_id,
            limit=10_000,
        ):
            candidate_live = self._orchestrator.get_job(candidate.id)
            if candidate.status == "running" or (
                candidate_live is not None and candidate_live.status == "running"
            ):
                raise EvaluationConflict(
                    f"evaluation {evaluation_id} is already being resumed by {candidate.id}"
                )
        protocol = self.get_protocol(source.protocol_id)
        source_work = (
            self._settings.artifacts_root
            / protocol.project_id
            / "evaluations"
            / source.id
            / "work"
        )
        cells_source = source_work / "cells"
        return self.start_protocol_evaluation(
            protocol_id=protocol.id,
            checkpoint_id=source.checkpoint_id,
            policy_artifact_id=source.policy_artifact_id,
            prefer_gpu=prefer_gpu,
            argv_override=argv_override,
            resumed_from_evaluation_id=source.id,
            cells_source_dir=cells_source if cells_source.is_dir() else None,
        )

    def _target_runtime_context(
        self,
        protocol: EvaluationProtocol,
        target: dict[str, Any],
    ) -> dict[str, Any]:
        model_rev = Repository(self._session, ModelRevision).get(protocol.model_revision_id)
        if model_rev is None:
            raise EvaluationConfigError("model revision missing")
        if model_rev.compiled_mjcf_artifact_id is None:
            raise EvaluationConfigError("model revision has no compiled MJCF")
        compiled = Repository(self._session, Artifact).get(model_rev.compiled_mjcf_artifact_id)
        if compiled is None:
            raise EvaluationConfigError("compiled MJCF artifact missing")
        compiled_path = self._store.resolve(compiled.relative_path)
        model_assets_dir: Path | None = None
        robot = Repository(self._session, RobotModel).get(model_rev.model_id)
        if robot is not None and robot.base_asset_bundle_id is not None:
            bundle = Repository(self._session, Artifact).get(robot.base_asset_bundle_id)
            if bundle is not None:
                bundle_dir = self._store.resolve(bundle.relative_path).parent
                if bundle_dir.is_dir():
                    model_assets_dir = bundle_dir
        weight_artifact: Artifact = target["weight_artifact"]
        weight_path = self._store.resolve(weight_artifact.relative_path)
        return {
            "project_id": protocol.project_id,
            "compiled_mjcf_path": compiled_path,
            "model_assets_dir": model_assets_dir,
            "weight_path": weight_path,
        }

    def start_export(
        self,
        *,
        checkpoint_id: str,
        prefer_gpu: bool = False,
        deployment_adapter: Any = None,
        argv_override: list[str] | None = None,
    ) -> dict[str, Any]:
        normalized_adapter = validate_deployment_adapter_config(
            deployment_adapter,
            workspace_root=self._settings.workspace,
        )
        ctx = self._checkpoint_context(checkpoint_id)
        algorithm = inference_algorithm_profile(ctx.get("algorithm"))
        self._require_snapshot_algorithm(algorithm)
        export_id = new_id("xprt")
        created_at = _utcnow_iso()

        output_dir = (
            self._settings.artifacts_root / ctx["project_id"] / "exports" / export_id / "work"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        ckpt_local = output_dir / "checkpoint.pt"
        shutil.copy2(ctx["checkpoint_path"], ckpt_local)

        use_gpu = prefer_gpu and self._gpu_available_for_eval()
        device = "cuda:0" if use_gpu else "cpu"

        spec = {
            "workspace_root": str(self._settings.workspace),
            "compiled_mjcf_path": str(ctx["compiled_mjcf_path"]),
            "model_assets_dir": (
                str(ctx["model_assets_dir"]) if ctx["model_assets_dir"] is not None else None
            ),
            "task_revision": ctx["task_revision"],
            "policy_id": "student",
            "algorithm": algorithm,
            "checkpoint_path": str(ckpt_local),
            "checkpoint_id": checkpoint_id,
            "checkpoint_sha256": ctx["checkpoint_sha256"],
            "model_revision_id": ctx["model_revision_id"],
            "export_id": export_id,
            "output_dir": str(output_dir),
            "device": device,
            "seed": 0,
        }
        if normalized_adapter is not None:
            spec["deployment_adapter"] = normalized_adapter
        spec_path = output_dir / "export_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

        argv = argv_override if argv_override is not None else self._build_engine_argv(
            module="orbit_engine_mjlab.export_policy",
            spec_path=spec_path,
            output_dir=output_dir,
        )
        env = build_engine_env(
            os.environ, gl="disabled", workspace=str(self._settings.workspace)
        )

        pending = {
            "id": export_id,
            "checkpoint_id": checkpoint_id,
            "status": "running",
            "error": None,
            "max_abs_error": None,
            "bundle_artifact_id": None,
            "onnx_artifact_id": None,
            "created_at": created_at,
        }
        self._orchestrator._export_results[export_id] = pending  # noqa: SLF001

        try:
            self._orchestrator.start_job(
                job_id=export_id,
                kind="export",
                argv=argv,
                output_dir=output_dir,
                env=env,
                use_gpu=use_gpu,
                meta={
                    "project_id": ctx["project_id"],
                    "checkpoint_id": checkpoint_id,
                    "created_at": created_at,
                },
            )
        except Exception as exc:
            self._orchestrator._export_results[export_id] = {  # noqa: SLF001
                **pending,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            if "GPU locked" in str(exc):
                raise EvaluationConflict(str(exc)) from exc
            raise
        return pending

    def get_export(self, export_id: str) -> dict[str, Any]:
        result = self._orchestrator.get_export_result(export_id)
        if result is None:
            raise ExportNotFound(f"export not found: {export_id}")
        return result

    def evaluation_detail(self, evaluation_id: str) -> dict[str, Any]:
        evl = self.get_evaluation(evaluation_id)
        live = self._orchestrator.get_job(evaluation_id)
        frame = None
        if live and live.status == "running" and live.live_path:
            try:
                frame = json.loads(live.live_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass  # The first pose is published after engine initialization.
        trajectory_url = None
        video_url = None
        forensics_url = None
        if evl.trajectory_artifact_id:
            trajectory_url = f"/api/v1/artifacts/{evl.trajectory_artifact_id}/content"
        if evl.video_artifact_id:
            video_url = f"/api/v1/artifacts/{evl.video_artifact_id}/content"
        if evl.forensics_artifact_id:
            forensics_url = f"/api/v1/artifacts/{evl.forensics_artifact_id}/content"
        return {
            "evaluation": evl,
            "live_frame": frame,
            "live_status": None if live is None else live.status,
            "trajectory_url": trajectory_url,
            "video_url": video_url,
            "forensics_url": forensics_url,
            "trajectory_json_url": f"/api/v1/evaluations/{evaluation_id}/trajectory",
        }

    def evaluation_trajectory_json(self, evaluation_id: str) -> dict[str, Any]:
        """Decode trajectory.npz into JSON for 3D replay + charts."""
        import numpy as np

        evl = self.get_evaluation(evaluation_id)
        if evl.trajectory_artifact_id is None:
            raise EvaluationNotFound("evaluation has no trajectory yet")
        _art, path = self.resolve_artifact_content(evl.trajectory_artifact_id)
        data = np.load(path, allow_pickle=False)
        joint_pos = np.asarray(data["joint_pos"]).tolist()
        joint_vel = np.asarray(data["joint_vel"]).tolist()
        imu = np.asarray(data["imu"]).tolist()
        contact = np.asarray(data["contact"]).tolist() if "contact" in data.files else []
        reward_terms = np.asarray(data["reward_terms"]).tolist() if "reward_terms" in data.files else []
        body_pos = np.asarray(data["body_pos"]).tolist() if "body_pos" in data.files else []
        body_quat = np.asarray(data["body_quat"]).tolist() if "body_quat" in data.files else []
        body_names = [str(x) for x in np.asarray(data["body_names"]).tolist()] if "body_names" in data.files else []
        dt = float(np.asarray(data["dt"]).reshape(-1)[0]) if "dt" in data.files else 0.02
        command_arrays = {
            key: np.asarray(data[key]).tolist()
            for key in ("twist", "head_pose", "body_pose")
            if key in data.files and np.asarray(data[key]).size > 0
        }
        frames = []
        for index, jp in enumerate(joint_pos):
            terms = reward_terms[index] if index < len(reward_terms) else []
            if not isinstance(terms, list):
                terms = [float(terms)]
            else:
                terms = [float(x) for x in terms]
            reward = float(sum(terms)) if terms else 0.0
            frame = {
                "joint_pos": jp,
                "joint_vel": joint_vel[index] if index < len(joint_vel) else [],
                "imu": imu[index] if index < len(imu) else [],
                "contact": contact[index] if index < len(contact) else [],
                "reward": reward,
                "reward_terms": terms,
                "body_pos": body_pos[index] if index < len(body_pos) else [],
                "body_quat": body_quat[index] if index < len(body_quat) else [],
            }
            for key, values in command_arrays.items():
                frame[key] = values[index] if index < len(values) else []
            frames.append(frame)
        return {"dt": dt, "body_names": body_names, "frames": frames, "num_frames": len(frames)}

    def resolve_artifact_content(self, artifact_id: str) -> tuple[Artifact, Path]:
        art = Repository(self._session, Artifact).get(artifact_id)
        if art is None:
            raise EvaluationNotFound(f"artifact not found: {artifact_id}")
        try:
            path = self._store.resolve(art.relative_path)
        except Exception as exc:
            raise PathContainmentError(str(exc)) from exc
        if not path.is_file():
            raise EvaluationNotFound(f"artifact file missing: {artifact_id}")
        # Containment already enforced by ArtifactStore.resolve
        if not path.resolve().is_relative_to(self._store.root.resolve()):
            raise PathContainmentError("resolved artifact escapes store root")
        return art, path

    def list_project_checkpoints(self, project_id: str) -> list[dict[str, Any]]:
        specs = Repository(self._session, ExperimentSpec).find(project_id=project_id, limit=10_000)
        rows: list[dict[str, Any]] = []
        for spec in specs:
            revision = Repository(self._session, ModelRevision).get(spec.model_revision_id)
            runs = Repository(self._session, ExperimentRun).find(
                experiment_spec_id=spec.id, limit=10_000
            )
            for run in runs:
                ckpts = Repository(self._session, Checkpoint).find(run_id=run.id, limit=10_000)
                for ckpt in ckpts:
                    rows.append(
                        {
                            "checkpoint": ckpt,
                            "run_id": run.id,
                            "experiment_id": spec.id,
                            "experiment_name": spec.name,
                            "task_revision_id": spec.task_revision_id,
                            "model_revision_id": spec.model_revision_id,
                            "model_id": revision.model_id if revision else None,
                        }
                    )
        rows.sort(key=lambda item: item["checkpoint"].created_at, reverse=True)
        return rows

    def _require_checkpoint(self, checkpoint_id: str) -> Checkpoint:
        ckpt = Repository(self._session, Checkpoint).get(checkpoint_id)
        if ckpt is None:
            raise CheckpointNotFound(f"checkpoint not found: {checkpoint_id}")
        return ckpt

    def _checkpoint_context(self, checkpoint_id: str) -> dict[str, Any]:
        ckpt = self._require_checkpoint(checkpoint_id)
        art = Repository(self._session, Artifact).get(ckpt.artifact_id)
        if art is None:
            raise CheckpointNotFound("checkpoint artifact missing")
        run = Repository(self._session, ExperimentRun).get(ckpt.run_id)
        if run is None:
            raise EvaluationConfigError("checkpoint run missing")
        spec = Repository(self._session, ExperimentSpec).get(run.experiment_spec_id)
        if spec is None:
            raise EvaluationConfigError("experiment missing")
        model_rev = Repository(self._session, ModelRevision).get(spec.model_revision_id)
        task_rev = Repository(self._session, TaskRevision).get(spec.task_revision_id)
        if model_rev is None or task_rev is None:
            raise EvaluationConfigError("model/task revision missing")
        if model_rev.compiled_mjcf_artifact_id is None:
            raise EvaluationConfigError("model revision has no compiled MJCF")
        compiled = Repository(self._session, Artifact).get(model_rev.compiled_mjcf_artifact_id)
        if compiled is None:
            raise EvaluationConfigError("compiled MJCF artifact missing")

        checkpoint_path = self._store.resolve(art.relative_path)
        compiled_path = self._store.resolve(compiled.relative_path)
        model_assets_dir: Path | None = None
        robot = Repository(self._session, RobotModel).get(model_rev.model_id)
        if robot is not None and robot.base_asset_bundle_id is not None:
            bundle = Repository(self._session, Artifact).get(robot.base_asset_bundle_id)
            if bundle is not None:
                bundle_dir = self._store.resolve(bundle.relative_path).parent
                if bundle_dir.is_dir():
                    model_assets_dir = bundle_dir
        # Prefer the frozen run snapshot so eval/export rebuild the trained network.
        algorithm = run.spec_snapshot.get("algorithm")
        if algorithm is None:
            profile = Repository(self._session, AlgorithmProfile).get(spec.algorithm_profile_id)
            if profile is not None:
                algorithm = profile.model_dump(mode="json")
        return {
            "algorithm": algorithm,
            "checkpoint": ckpt,
            "checkpoint_path": checkpoint_path,
            "checkpoint_sha256": art.sha256,
            "project_id": spec.project_id,
            "model_revision_id": model_rev.id,
            "task_revision": task_revision_snapshot(task_rev),
            "compiled_mjcf_path": compiled_path,
            "model_assets_dir": model_assets_dir,
        }

    def _require_snapshot_algorithm(self, algorithm: Any) -> None:
        if algorithm is None:
            return
        rejection = check_algorithm_profile(algorithm if isinstance(algorithm, dict) else None)
        if rejection is not None:
            raise EvaluationConfigError(f"{rejection.code}: {rejection.message}")

    def _gpu_available_for_eval(self) -> bool:
        if self._training_gpu_lock is None:
            return False
        holder = self._training_gpu_lock.holder
        return holder is None

    def _build_engine_argv(
        self,
        *,
        module: str,
        spec_path: Path,
        output_dir: Path,
    ) -> list[str]:
        if self._settings.engine_python is not None:
            return [
                str(self._settings.engine_python),
                "-m",
                module,
                "--spec",
                str(spec_path),
                "--output-dir",
                str(output_dir),
            ]
        root = resolve_engine_root(configured=self._settings.engine_root)
        if root is None:
            raise EvaluationConfigError(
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
            module,
            "--spec",
            str(spec_path),
            "--output-dir",
            str(output_dir),
        ]
