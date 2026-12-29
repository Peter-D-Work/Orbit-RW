"""Watch evaluation / export subprocesses and register artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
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
from orbit_backend.training.algorithms import inference_algorithm_profile
from orbit_backend.training.ownership import (
    ENGINE_LOCK,
    SUPERVISOR_LOCK,
    acquire,
    is_held,
    stop_engine,
)
from orbit_backend.training.process import ManagedProcess

JobKind = Literal["evaluation", "export"]


logger = logging.getLogger(__name__)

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
        self._supervisor_locks: dict[str, int] = {}
        if gpu_lock is not None:
            gpu_lock.on_busy = self.reap_orphans

    def reap_orphans(self) -> None:
        """Terminate evaluation/export engines whose supervising backend is gone.

        Nothing can collect their results and they have no stop route, yet they keep
        the GPU locked. Both kinds are cheap to rerun (protocol cells are kept), so
        they are stopped, after verifying the group holds the job's engine lock.
        """
        stopped: set[str] = set()
        for kind in ("evaluations", "exports"):
            for lock in self._artifact_store.root.glob(f"*/{kind}/*/work/{ENGINE_LOCK}"):
                work = lock.parent
                if work.resolve() != work or not is_held(lock):
                    continue
                try:
                    supervisor_fd = acquire(work / SUPERVISOR_LOCK)
                    if supervisor_fd is None:
                        continue  # another live backend owns this job
                    try:
                        reason = stop_engine(work, term_timeout_s=5.0)
                    finally:
                        os.close(supervisor_fd)
                except OSError:
                    logger.exception("could not reap orphaned job in %s", work)
                    continue
                if reason is None:
                    logger.warning("stopped orphaned %s job %s", kind, work.parent.name)
                    stopped.add(work.parent.name)
                else:
                    logger.warning("orphaned job %s left running: %s", work.parent.name, reason)
        if stopped:
            self._close_unowned(stopped)

    def _is_owned(self, evaluation_id: str) -> bool:
        return any(
            is_held(work / SUPERVISOR_LOCK) or is_held(work / ENGINE_LOCK)
            for work in self._artifact_store.root.glob(f"*/evaluations/{evaluation_id}/work")
        )

    def mark_interrupted_on_startup(self) -> int:
        self.reap_orphans()
        return self._close_unowned(None)

    def _close_unowned(self, only: set[str] | None) -> int:
        """Close running rows that no live backend or engine owns."""
        count = 0
        with session_scope(self._session_factory) as session:
            repo = Repository(session, Evaluation)
            for item in repo.find(status="running", limit=10_000):
                if (only is not None and item.id not in only) or self._is_owned(item.id):
                    continue
                if item.protocol_id is not None:
                    # Protocol cells persist to disk per (scene, seed); keep the
                    # evaluation resumable instead of marking it failed.
                    repo.update(item.id, status="interrupted", summary_metrics={
                        **item.summary_metrics,
                        "interrupted": True,
                        "resumable": True,
                        "error": "interrupted by server restart",
                    })
                else:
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

            stop_flag = threading.Event()
            proc: ManagedProcess | None = None
            engine_fd: int | None = None
            try:
                supervisor_fd = acquire(output_dir / SUPERVISOR_LOCK)
                if supervisor_fd is None:
                    raise RuntimeError(f"job already active: {job_id}")
                self._supervisor_locks[job_id] = supervisor_fd
                engine_fd = acquire(output_dir / ENGINE_LOCK)
                if engine_fd is None:
                    raise RuntimeError(f"job already active: {job_id}")
                log_path = output_dir / f"{kind}.log"
                proc = ManagedProcess(
                    argv=argv,
                    cwd=None,
                    env=env,
                    stdout_path=log_path,
                    stderr_path=log_path,
                    pass_fds=(engine_fd, *(self._gpu_lock.pass_fds(job_id) if acquired else ())),
                )
                pid = proc.start()
                os.pwrite(engine_fd, str(pid).encode(), 0)
                os.ftruncate(engine_fd, len(str(pid)))
                job = LiveJob(
                    job_id=job_id, kind=kind, status="running", pid=pid,
                    live_path=output_dir / "live.json" if kind == "evaluation" else None,
                )
                self._processes[job_id] = proc
                self._jobs[job_id] = job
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
            except BaseException:
                stop_flag.set()
                try:
                    if proc is not None:
                        proc.kill()
                finally:
                    self._jobs.pop(job_id, None)
                    self._cleanup(job_id, use_gpu=use_gpu)
                raise
            finally:
                if engine_fd is not None:
                    os.close(engine_fd)

    def _watch_job(
        self,
        job_id: str,
        kind: JobKind,
        output_dir: Path,
        stop_flag: threading.Event,
        use_gpu: bool,
        meta: dict[str, Any],
    ) -> None:
        try:
            self._watch_job_loop(job_id, kind, output_dir, stop_flag, use_gpu, meta)
        except Exception as exc:
            logger.exception("watcher failed for job %s", job_id)
            job = self._jobs.get(job_id)
            if job is not None:
                job.status = "failed"
                job.last_error = f"watcher failed: {exc}"
        finally:
            # A set flag means whoever set it owns the cleanup.
            with self._lock:
                if not stop_flag.is_set():
                    proc = self._processes.get(job_id)
                    try:
                        if proc is not None and proc.poll() is None:
                            proc.stop()
                    finally:
                        self._cleanup(job_id, use_gpu=use_gpu)

    def _watch_job_loop(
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
                                self._fail_evaluation(job_id, job.last_error, meta=meta)
                            else:
                                detail = _read_export_error_detail(output_dir, code)
                                if detail is not None:
                                    job.last_error = (
                                        f"{detail['code']}: {detail['message']}"
                                    )
                                self._fail_export(
                                    job_id,
                                    job.last_error,
                                    meta,
                                    error_detail=detail,
                                )
                    except Exception as exc:
                        job.status = "failed"
                        job.last_error = f"{type(exc).__name__}: {exc}"
                        if kind == "evaluation":
                            self._fail_evaluation(job_id, job.last_error, meta=meta)
                        else:
                            self._fail_export(job_id, job.last_error, meta)
                    self._cleanup(job_id, use_gpu=use_gpu)
                    return
            time.sleep(0.2)

    def _cleanup(self, job_id: str, *, use_gpu: bool) -> None:
        self._stop_flags.pop(job_id, None)
        self._processes.pop(job_id, None)
        self._watchers.pop(job_id, None)
        supervisor_fd = self._supervisor_locks.pop(job_id, None)
        if supervisor_fd is not None:
            os.close(supervisor_fd)
        if use_gpu and self._gpu_lock is not None:
            self._gpu_lock.release(job_id)

    def _fail_evaluation(
        self,
        evaluation_id: str,
        message: str,
        *,
        meta: dict[str, Any] | None = None,
    ) -> None:
        with session_scope(self._session_factory) as session:
            evl = Repository(session, Evaluation).get(evaluation_id)
            if evl is None:
                return
            summary = dict(evl.summary_metrics)
            summary["error"] = message
            if meta is not None and meta.get("protocol_id") is not None:
                summary["resumable"] = True
            Repository(session, Evaluation).update(
                evaluation_id,
                status="failed",
                summary_metrics=summary,
            )

    def _fail_export(
        self,
        export_id: str,
        message: str,
        meta: dict[str, Any],
        *,
        error_detail: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            result: dict[str, Any] = {
                "id": export_id,
                "checkpoint_id": meta.get("checkpoint_id"),
                "status": "failed",
                "error": message,
                "max_abs_error": None,
                "bundle_artifact_id": None,
                "onnx_artifact_id": None,
                "created_at": meta.get("created_at"),
            }
            if error_detail is not None:
                result["error_detail"] = error_detail
            self._export_results[export_id] = result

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

        summary: dict[str, Any] = {}
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        video_skipped_reason = summary.get("video_skipped_reason") or meta.get(
            "video_skipped_reason"
        )
        record_video = bool(meta.get("record_video", True)) and not video_skipped_reason
        if record_video and not video_src.is_file():
            raise RuntimeError("evaluation did not produce rollout.mp4")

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
            resumed_from = meta.get("resumed_from_evaluation_id")
            forensics: dict[str, Any] = {
                "evaluation_id": evaluation_id,
                "protocol_id": protocol_id,
                "protocol_content_sha256": meta.get("protocol_content_sha256"),
                "target": meta.get("target"),
                "model_revision_id": meta.get("model_revision_id"),
                "task_revision_id": meta.get("task_revision_id"),
                "observation_contract": meta.get("observation_contract"),
                "algorithm_snapshot": inference_algorithm_profile(meta.get("algorithm")),
                "seeds": meta.get("seeds"),
                "scenes": meta.get("scenes"),
                "max_steps": meta.get("max_steps"),
                "num_episodes": meta.get("num_episodes"),
                "results": protocol_result,
                "weight_sha256_before": meta.get("weight_sha256_before"),
                "weight_sha256_after": sha_after,
            }
            if meta.get("twist_override") is not None:
                forensics["twist_override"] = meta.get("twist_override")
            if resumed_from:
                forensics["resumed_from_evaluation_id"] = resumed_from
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
                "mean_reward": float(summary.get("mean_reward") or 0.0),
                "steps": float(summary.get("steps") or 0),
                "episodes": float(summary.get("episodes") or meta.get("num_episodes", 1)),
            }
            if summary.get("terminated_episodes") is not None:
                metrics["terminated_episodes"] = float(summary["terminated_episodes"])
            if video_skipped_reason:
                metrics["video_skipped_reason"] = str(video_skipped_reason)
            twist_override = summary.get("twist_override") or meta.get("twist_override")
            if twist_override is not None:
                metrics["twist_override"] = twist_override
            if protocol_result:
                resumed_from = meta.get("resumed_from_evaluation_id")
                if resumed_from:
                    protocol_result = {
                        **protocol_result,
                        "resumed_from_evaluation_id": resumed_from,
                    }
                if isinstance(protocol_result.get("aggregates"), dict):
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
            if not os.path.lexists(path):
                raise RuntimeError(f"export missing {path.name}")
            if path.is_symlink() or not path.is_file():
                raise RuntimeError(f"export file is not a regular file: {path.name}")

        manifest_bytes = manifest_src.read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        problems = validate_manifest(manifest)
        if problems:
            raise RuntimeError("manifest invalid: " + "; ".join(problems))

        max_err = float(manifest["consistency"]["max_abs_error"])
        if max_err >= ONNX_MAX_ABS_ERROR_THRESHOLD:
            raise RuntimeError(
                f"PT/ONNX max_abs_error {max_err} exceeds {ONNX_MAX_ABS_ERROR_THRESHOLD}"
            )

        onnx_bytes = onnx_src.read_bytes()
        pt_bytes = pt_src.read_bytes()
        for name, data in (("policy.onnx", onnx_bytes), ("policy.pt", pt_bytes)):
            recorded = manifest["files"][name].get("sha256")
            if hashlib.sha256(data).hexdigest() != recorded:
                raise RuntimeError(f"export file hash mismatch: {name}")

        # Path containment: all registered paths must stay under project/exports/<id>/
        prefix = f"{project_id}/exports/{export_id}/"
        onnx_rel = prefix + "policy.onnx"
        pt_rel = prefix + "policy.pt"
        manifest_rel = prefix + "manifest.json"
        bundle_rel = prefix + "bundle.zip"

        onnx_stored = self._artifact_store.write_bytes_atomic(onnx_rel, onnx_bytes)
        pt_stored = self._artifact_store.write_bytes_atomic(pt_rel, pt_bytes)
        manifest_stored = self._artifact_store.write_bytes_atomic(
            manifest_rel, manifest_bytes
        )

        deployment_extensions = manifest.get("deployment_extensions")
        deployment_stored: list[tuple[str, Any, bytes, Path]] = []
        if deployment_extensions is not None:
            if not isinstance(deployment_extensions, dict):
                raise RuntimeError("deployment_extensions must be an object")
            output_root = output_dir.resolve()
            for entry in deployment_extensions.get("generated_files") or []:
                rel = str(entry["name"])
                resolved = (output_dir / rel).resolve()
                try:
                    resolved.relative_to(output_root)
                except ValueError as exc:
                    raise RuntimeError(
                        f"deployment file escapes export output_dir: {rel}"
                    ) from exc
                if not resolved.is_file():
                    raise RuntimeError(f"deployment file missing: {rel}")
                data = resolved.read_bytes()
                if (
                    hashlib.sha256(data).hexdigest() != entry.get("sha256")
                    or len(data) != entry.get("size_bytes")
                ):
                    raise RuntimeError(f"deployment file hash mismatch: {rel}")
                stored = self._artifact_store.write_bytes_atomic(prefix + rel, data)
                deployment_stored.append((rel, stored, data, resolved))

        bundle_tmp = output_dir / f".bundle.zip.{secrets.token_hex(8)}.tmp"
        fd = os.open(
            bundle_tmp,
            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o666,
        )
        try:
            with os.fdopen(fd, "w+b") as handle:
                fd = -1
                with zipfile.ZipFile(
                    handle, "w", compression=zipfile.ZIP_DEFLATED
                ) as archive:
                    _write_verified_zip_member(
                        archive, "policy.onnx", onnx_src, onnx_bytes
                    )
                    _write_verified_zip_member(
                        archive, "policy.pt", pt_src, pt_bytes
                    )
                    _write_verified_zip_member(
                        archive, "manifest.json", manifest_src, manifest_bytes
                    )
                    for rel, _stored, data, resolved in deployment_stored:
                        _write_verified_zip_member(
                            archive, rel, resolved, data
                        )
                handle.flush()
                os.fsync(handle.fileno())
                handle.seek(0)
                bundle_bytes = handle.read()
            os.replace(bundle_tmp, output_dir / "bundle.zip")
        except BaseException:
            try:
                bundle_tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            if fd >= 0:
                os.close(fd)
        bundle_stored = self._artifact_store.write_bytes_atomic(bundle_rel, bundle_bytes)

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
            deployment_artifacts: dict[str, dict[str, Any]] = {}
            for rel, stored, _data, _resolved in deployment_stored:
                dep_art = Artifact(
                    kind="deployment_file",
                    relative_path=stored.relative_path,
                    size_bytes=stored.size_bytes,
                    sha256=stored.sha256,
                    owner_type="export",
                    owner_id=export_id,
                )
                Repository(session, Artifact).add(dep_art)
                deployment_artifacts[rel] = {
                    "name": rel,
                    "artifact_id": dep_art.id,
                    "relative_path": stored.relative_path,
                    "sha256": stored.sha256,
                    "size_bytes": stored.size_bytes,
                    "url": f"/api/v1/artifacts/{dep_art.id}/content",
                }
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
            if deployment_extensions is not None:
                result["deployment_extensions"] = deployment_extensions
                result["deployment_files"] = deployment_artifacts
        with self._lock:
            self._export_results[export_id] = result
            job = self._jobs.get(export_id)
            if job is not None:
                job.result = result


def _write_verified_zip_member(
    archive: zipfile.ZipFile,
    arcname: str,
    source_path: Path,
    data: bytes,
) -> None:
    """Write verified bytes with the metadata ``ZipFile.write`` would produce."""
    info = zipfile.ZipInfo.from_file(source_path, arcname=arcname)
    info.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(info, data)


def _read_export_error_detail(output_dir: Path, exit_code: int) -> dict[str, Any] | None:
    """Read structured error details written by the export worker, if any."""
    result_path = output_dir / "result.json"
    if not result_path.is_file():
        return None
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None
    code = error.get("code")
    message = error.get("message")
    if not isinstance(code, str) or not isinstance(message, str):
        return None
    detail: dict[str, Any] = {
        "code": code,
        "message": message,
        "exit_code": exit_code,
    }
    if isinstance(error.get("details"), dict):
        detail["details"] = error["details"]
    return detail
