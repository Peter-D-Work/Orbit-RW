"""Watch evaluation / export subprocesses and register artifacts."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from sqlalchemy.orm import Session, sessionmaker

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Artifact, Evaluation, utcnow
from orbit_backend.evaluation.manifest import (
    ONNX_MAX_ABS_ERROR_THRESHOLD,
    file_entry,
    validate_manifest,
)
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.training.process import ManagedProcess

JobKind = Literal["evaluation", "export"]


@dataclass
class LiveJob:
    job_id: str
    kind: JobKind
    status: str
    live_path: Path | None = None
    pid: int | None = None
    last_error: str | None = None
    result: dict[str, Any] = field(default_factory=dict)


class EvaluationOrchestrator:
    """Owns eval/export ManagedProcess map. OSMesa jobs skip the GPU lock."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        artifact_store: ArtifactStore,
        gpu_lock: Any | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._artifact_store = artifact_store
        self._gpu_lock = gpu_lock
        self._lock = threading.RLock()
        self._processes: dict[str, ManagedProcess] = {}
        self._jobs: dict[str, LiveJob] = {}
        self._watchers: dict[str, threading.Thread] = {}
        self._stop_flags: dict[str, threading.Event] = {}
        self._export_results: dict[str, dict[str, Any]] = {}

    def mark_interrupted_on_startup(self) -> int:
        count = 0
        with session_scope(self._session_factory) as session:
            repo = Repository(session, Evaluation)
            while pending := repo.find(status="running", limit=100):
                for item in pending:
                    repo.update(item.id, status="failed", summary_metrics={
                        **item.summary_metrics, "error": "interrupted by server restart",
                    })
                    count += 1
        return count

    def get_job(self, job_id: str) -> LiveJob | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return LiveJob(
                job_id=job.job_id,
                kind=job.kind,
                status=job.status,
                pid=job.pid,
                live_path=job.live_path,
                last_error=job.last_error,
                result=dict(job.result),
            )

    def get_export_result(self, export_id: str) -> dict[str, Any] | None:
        with self._lock:
            payload = self._export_results.get(export_id)
            return dict(payload) if payload is not None else None

    def start_job(
        self,
        *,
        job_id: str,
        kind: JobKind,
        argv: list[str],
        output_dir: Path,
        env: dict[str, str] | None,
        use_gpu: bool,
        meta: dict[str, Any],
    ) -> LiveJob:
        with self._lock:
            if job_id in self._processes:
                raise RuntimeError(f"job already active: {job_id}")
            acquired = False
            if use_gpu and self._gpu_lock is None:
                raise RuntimeError("GPU locked or unavailable")
            if use_gpu and self._gpu_lock is not None:
                acquired = self._gpu_lock.try_acquire(job_id, kind=kind)
                if not acquired:
                    raise RuntimeError("GPU locked by another job")

            log_path = output_dir / f"{kind}.log"
            proc = ManagedProcess(
                argv=argv,
                cwd=None,
                env=env,
                stdout_path=log_path,
                stderr_path=log_path,
            )
            try:
                pid = proc.start()
            except Exception:
                if acquired and self._gpu_lock is not None:
                    self._gpu_lock.release(job_id)
                raise

            job = LiveJob(
                job_id=job_id, kind=kind, status="running", pid=pid,
                live_path=output_dir / "live.json" if kind == "evaluation" else None,
            )
            self._processes[job_id] = proc
            self._jobs[job_id] = job
            stop_flag = threading.Event()
            self._stop_flags[job_id] = stop_flag
            watcher = threading.Thread(
                target=self._watch_job,
                args=(job_id, kind, output_dir, stop_flag, use_gpu, meta),
                name=f"orbit-{kind}-{job_id}",
                daemon=True,
            )
            self._watchers[job_id] = watcher
            watcher.start()
            return self.get_job(job_id)  # type: ignore[return-value]

    def _watch_job(
        self,
        job_id: str,
        kind: JobKind,
        output_dir: Path,
        stop_flag: threading.Event,
        use_gpu: bool,
        meta: dict[str, Any],
    ) -> None:
        while not stop_flag.is_set():
            with self._lock:
                proc = self._processes.get(job_id)
                job = self._jobs.get(job_id)
                if proc is None or job is None:
                    return
                code = proc.poll()
                job.pid = proc.pid
                if code is None:
                    pass
                else:
                    try:
                        if code == 0:
                            if kind == "evaluation":
                                self._finalize_evaluation(job_id, output_dir, meta)
                            else:
                                self._finalize_export(job_id, output_dir, meta)
                            job.status = "completed"
                        else:
                            job.status = "failed"
                            job.last_error = f"process exited with code {code}"
                            if kind == "evaluation":
                                self._fail_evaluation(job_id, job.last_error)
                            else:
                                self._fail_export(job_id, job.last_error, meta)
                    except Exception as exc:
                        job.status = "failed"
                        job.last_error = f"{type(exc).__name__}: {exc}"
                        if kind == "evaluation":
                            self._fail_evaluation(job_id, job.last_error)
                        else:
                            self._fail_export(job_id, job.last_error, meta)
                    self._cleanup(job_id, use_gpu=use_gpu)
                    return
            time.sleep(0.2)

    def _cleanup(self, job_id: str, *, use_gpu: bool) -> None:
        self._stop_flags.pop(job_id, None)
        self._processes.pop(job_id, None)
        self._watchers.pop(job_id, None)
        if use_gpu and self._gpu_lock is not None:
            self._gpu_lock.release(job_id)

    def _fail_evaluation(self, evaluation_id: str, message: str) -> None:
        with session_scope(self._session_factory) as session:
            evl = Repository(session, Evaluation).get(evaluation_id)
            if evl is None:
                return
            summary = dict(evl.summary_metrics)
            summary["error"] = message
            Repository(session, Evaluation).update(
                evaluation_id,
                status="failed",
                summary_metrics=summary,
            )

    def _fail_export(self, export_id: str, message: str, meta: dict[str, Any]) -> None:
        with self._lock:
            self._export_results[export_id] = {
                "id": export_id,
                "checkpoint_id": meta.get("checkpoint_id"),
                "status": "failed",
                "error": message,
                "max_abs_error": None,
                "bundle_artifact_id": None,
                "onnx_artifact_id": None,
                "created_at": meta.get("created_at"),
            }

    def _finalize_evaluation(
        self,
        evaluation_id: str,
        output_dir: Path,
        meta: dict[str, Any],
    ) -> None:
        project_id = str(meta["project_id"])
        trajectory_src = output_dir / "trajectory.npz"
        video_src = output_dir / "rollout.mp4"
        summary_path = output_dir / "summary.json"
        if not trajectory_src.is_file():
            raise RuntimeError("evaluation did not produce trajectory.npz")
        record_video = meta.get("record_video", True)
        if record_video and not video_src.is_file():
            raise RuntimeError("evaluation did not produce rollout.mp4")

        summary: dict[str, Any] = {}
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))

        traj_rel = f"{project_id}/evaluations/{evaluation_id}/trajectory.npz"
        video_rel = f"{project_id}/evaluations/{evaluation_id}/rollout.mp4"
        traj_stored = self._artifact_store.write_bytes_atomic(traj_rel, trajectory_src.read_bytes())
        video_stored = (
            self._artifact_store.write_bytes_atomic(video_rel, video_src.read_bytes())
            if record_video else None
        )

        protocol_id = meta.get("protocol_id")
        forensics_stored = None
        protocol_result = None
        if protocol_id:
            protocol_result = summary.get("protocol_result") or {
                "protocol_id": protocol_id,
                "target": meta.get("target"),
                "status": "completed",
                "cells": summary.get("cells") or [],
                "aggregates": summary.get("aggregates") or {},
                "pass": summary.get("pass"),
            }
            weight_path = Path(str(meta.get("weight_path") or ""))
            sha_after = None
            if weight_path.is_file():
                sha_after = hashlib.sha256(weight_path.read_bytes()).hexdigest()
            forensics = {
                "evaluation_id": evaluation_id,
                "protocol_id": protocol_id,
                "protocol_content_sha256": meta.get("protocol_content_sha256"),
                "target": meta.get("target"),
                "model_revision_id": meta.get("model_revision_id"),
                "task_revision_id": meta.get("task_revision_id"),
                "observation_contract": meta.get("observation_contract"),
                "algorithm_snapshot": meta.get("algorithm"),
                "seeds": meta.get("seeds"),
                "scenes": meta.get("scenes"),
                "max_steps": meta.get("max_steps"),
                "num_episodes": meta.get("num_episodes"),
                "results": protocol_result,
                "weight_sha256_before": meta.get("weight_sha256_before"),
                "weight_sha256_after": sha_after,
            }
            forensics_rel = f"{project_id}/evaluations/{evaluation_id}/forensics.json"
            forensics_stored = self._artifact_store.write_bytes_atomic(
                forensics_rel,
                (json.dumps(forensics, indent=2, ensure_ascii=True) + "\n").encode("utf-8"),
            )

        with session_scope(self._session_factory) as session:
            traj_art = Artifact(
                kind="trajectory",
                relative_path=traj_stored.relative_path,
                size_bytes=traj_stored.size_bytes,
                sha256=traj_stored.sha256,
                owner_type="evaluation",
                owner_id=evaluation_id,
            )
            video_art = None
            if video_stored:
                video_art = Artifact(
                    kind="eval_video",
                    relative_path=video_stored.relative_path,
                    size_bytes=video_stored.size_bytes,
                    sha256=video_stored.sha256,
                    owner_type="evaluation",
                    owner_id=evaluation_id,
                )
                Repository(session, Artifact).add(video_art)
            Repository(session, Artifact).add(traj_art)
            forensics_art = None
            if forensics_stored is not None:
                forensics_art = Artifact(
                    kind="eval_forensics",
                    relative_path=forensics_stored.relative_path,
                    size_bytes=forensics_stored.size_bytes,
                    sha256=forensics_stored.sha256,
                    owner_type="evaluation",
                    owner_id=evaluation_id,
                )
                Repository(session, Artifact).add(forensics_art)
            metrics = {
                "mean_reward": float(summary.get("mean_reward", 0.0)),
                "steps": float(summary.get("steps", 0)),
                "episodes": float(summary.get("episodes", meta.get("num_episodes", 1))),
            }
            if "terminated_episodes" in summary:
                metrics["terminated_episodes"] = float(summary["terminated_episodes"])
            if protocol_result and isinstance(protocol_result.get("aggregates"), dict):
                for key, value in protocol_result["aggregates"].items():
                    metrics[str(key)] = float(value)
            Repository(session, Evaluation).update(
                evaluation_id,
                status="completed",
                summary_metrics=metrics,
                protocol_result=protocol_result,
                trajectory_artifact_id=traj_art.id,
                video_artifact_id=video_art.id if video_art else None,
                forensics_artifact_id=forensics_art.id if forensics_art else None,
            )

    def _finalize_export(
        self,
        export_id: str,
        output_dir: Path,
        meta: dict[str, Any],
    ) -> None:
        project_id = str(meta["project_id"])
        onnx_src = output_dir / "policy.onnx"
        pt_src = output_dir / "policy.pt"
        manifest_src = output_dir / "manifest.json"
        for path in (onnx_src, pt_src, manifest_src):
            if not path.is_file():
                raise RuntimeError(f"export missing {path.name}")

        manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
        problems = validate_manifest(manifest)
        if problems:
            raise RuntimeError("manifest invalid: " + "; ".join(problems))

        max_err = float(manifest["consistency"]["max_abs_error"])
        if max_err >= ONNX_MAX_ABS_ERROR_THRESHOLD:
            raise RuntimeError(
                f"PT/ONNX max_abs_error {max_err} exceeds {ONNX_MAX_ABS_ERROR_THRESHOLD}"
            )

        # Path containment: all registered paths must stay under project/exports/<id>/
        prefix = f"{project_id}/exports/{export_id}/"
        onnx_rel = prefix + "policy.onnx"
        pt_rel = prefix + "policy.pt"
        manifest_rel = prefix + "manifest.json"
        bundle_rel = prefix + "bundle.zip"

        onnx_stored = self._artifact_store.write_bytes_atomic(onnx_rel, onnx_src.read_bytes())
        pt_stored = self._artifact_store.write_bytes_atomic(pt_rel, pt_src.read_bytes())
        manifest_stored = self._artifact_store.write_bytes_atomic(
            manifest_rel, manifest_src.read_bytes()
        )

        bundle_tmp = output_dir / "bundle.zip"
        with zipfile.ZipFile(bundle_tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(onnx_src, "policy.onnx")
            archive.write(pt_src, "policy.pt")
            archive.write(manifest_src, "manifest.json")
        bundle_stored = self._artifact_store.write_bytes_atomic(bundle_rel, bundle_tmp.read_bytes())

        with session_scope(self._session_factory) as session:
            onnx_art = Artifact(
                kind="policy_onnx",
                relative_path=onnx_stored.relative_path,
                size_bytes=onnx_stored.size_bytes,
                sha256=onnx_stored.sha256,
                owner_type="export",
                owner_id=export_id,
            )
            bundle_art = Artifact(
                kind="export_bundle",
                relative_path=bundle_stored.relative_path,
                size_bytes=bundle_stored.size_bytes,
                sha256=bundle_stored.sha256,
                owner_type="export",
                owner_id=export_id,
            )
            # Keep PT + manifest discoverable as generic artifacts via export_bundle zip;
            # also index the PT copy for download APIs.
            pt_art = Artifact(
                kind="checkpoint_pt",
                relative_path=pt_stored.relative_path,
                size_bytes=pt_stored.size_bytes,
                sha256=pt_stored.sha256,
                owner_type="export",
                owner_id=export_id,
            )
            Repository(session, Artifact).add(onnx_art)
            Repository(session, Artifact).add(bundle_art)
            Repository(session, Artifact).add(pt_art)
            # Touch manifest path so containment tests see it indexed indirectly via bundle.
            _ = manifest_stored
            result = {
                "id": export_id,
                "checkpoint_id": meta.get("checkpoint_id"),
                "status": "completed",
                "error": None,
                "max_abs_error": max_err,
                "bundle_artifact_id": bundle_art.id,
                "onnx_artifact_id": onnx_art.id,
                "pt_artifact_id": pt_art.id,
                "manifest_relative_path": manifest_stored.relative_path,
                "created_at": meta.get("created_at"),
                "files": {
                    "policy.onnx": file_entry(onnx_src),
                    "policy.pt": file_entry(pt_src),
                    "manifest.json": file_entry(manifest_src),
                },
            }
        with self._lock:
            self._export_results[export_id] = result
            job = self._jobs.get(export_id)
            if job is not None:
                job.result = result
