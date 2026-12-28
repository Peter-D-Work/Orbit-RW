"""In-process Training Orchestrator: GPU lock + process group + live telemetry."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from sqlalchemy.orm import Session, sessionmaker

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Artifact, Checkpoint, ExperimentRun, utcnow
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.training.checkpoints import metrics_row_finite, verify_checkpoint
from orbit_backend.training.errors import GpuLocked, InvalidRunTransition, RunNotFound
from orbit_backend.training.gpu_lock import GpuLock
from orbit_backend.training.process import ManagedProcess
from orbit_backend.training.resources import sample_resources

logger = logging.getLogger(__name__)

ACTIVE_STATUSES = frozenset({"starting", "running", "paused", "stopping"})
INTERRUPTIBLE_STATUSES = frozenset({"starting", "running", "paused", "stopping"})
PAUSE_VRAM_WARNING = (
    "Pause keeps the process group frozen with SIGSTOP; GPU VRAM remains allocated."
)
PAUSE_VRAM_WARNING_KEY = "Pause keeps GPU VRAM allocated (SIGSTOP)."


@dataclass
class LiveRunState:
    run_id: str
    status: str
    pid: int | None = None
    pgid: int | None = None
    metrics: list[dict[str, Any]] = field(default_factory=list)
    log_tail: list[str] = field(default_factory=list)
    resources: dict[str, Any] = field(default_factory=dict)
    pause_warning: str | None = None
    last_error: str | None = None
    output_dir: Path | None = None
    scan_lock: threading.Lock = field(default_factory=threading.Lock)
    registered_checkpoint_iterations: set[int] = field(default_factory=set)


StatusWriter = Callable[[str, str, dict[str, Any] | None], None]


class TrainingOrchestrator:
    """Owns the single GPU lock and active ManagedProcess map."""

    def __init__(
        self,
        *,
        session_factory: sessionmaker[Session],
        artifact_store: ArtifactStore,
        gpu_lock: GpuLock | None = None,
        resource_interval_s: float = 2.5,
        stop_term_timeout_s: float = 5.0,
    ) -> None:
        self._session_factory = session_factory
        self._artifact_store = artifact_store
        self._gpu_lock = gpu_lock or GpuLock()
        self._resource_interval_s = resource_interval_s
        self._stop_term_timeout_s = stop_term_timeout_s
        self._lock = threading.RLock()
        self._processes: dict[str, ManagedProcess] = {}
        self._states: dict[str, LiveRunState] = {}
        self._watchers: dict[str, threading.Thread] = {}
        self._stop_flags: dict[str, threading.Event] = {}

    @property
    def gpu_lock(self) -> GpuLock:
        return self._gpu_lock

    def mark_interrupted_on_startup(self) -> int:
        """Mark unfinished runs interrupted. Never kill by historical PID."""
        unfinished: list[ExperimentRun] = []
        count = 0
        with session_scope(self._session_factory) as session:
            runs = Repository(session, ExperimentRun).find(limit=10_000)
            for run in runs:
                if run.status in INTERRUPTIBLE_STATUSES:
                    Repository(session, ExperimentRun).update(
                        run.id,
                        status="interrupted",
                        updated_at=utcnow(),
                    )
                    unfinished.append(run)
                    count += 1
        for run in unfinished:
            try:
                self._recover_checkpoints(run)
            except Exception:
                logger.exception("checkpoint recovery failed for run %s", run.id)
        self._gpu_lock.force_clear()
        return count

    def _recover_checkpoints(self, run: ExperimentRun) -> None:
        """Register periodic checkpoints saved after the watcher stopped looking.

        Only saves the engine published with a finite-check marker are accepted.
        """
        output = str((run.spec_snapshot or {}).get("output_dir") or "")
        if not output:
            return
        root = Path(output)
        # A copied workspace still records the original's paths; never write there.
        if not root.resolve().is_relative_to(self._artifact_store.root.resolve()):
            return
        with session_scope(self._session_factory) as session:
            known = {row.iteration for row in Repository(session, Checkpoint).find(run_id=run.id, limit=10_000)}
        state = LiveRunState(
            run_id=run.id,
            status="interrupted",
            output_dir=root,
            metrics=_read_metrics_tail(root / "metrics.jsonl", limit=2000),
            registered_checkpoint_iterations=known,
        )
        for path in (root / "rsl_rl").glob("model_*.pt"):
            if path.stem[6:].isdigit() and path.with_suffix(".finite.json").is_file():
                self._maybe_register_checkpoint(run.id, path, state)
        self._enrich_distillation_lineage(run.id, state)

    def get_live_state(self, run_id: str) -> LiveRunState | None:
        with self._lock:
            state = self._states.get(run_id)
            if state is None:
                return None
            return LiveRunState(
                run_id=state.run_id,
                status=state.status,
                pid=state.pid,
                pgid=state.pgid,
                metrics=list(state.metrics),
                log_tail=list(state.log_tail),
                resources=dict(state.resources),
                pause_warning=state.pause_warning,
                last_error=state.last_error,
                registered_checkpoint_iterations=set(state.registered_checkpoint_iterations),
            )

    def start_process(
        self,
        *,
        run_id: str,
        kind: str,
        argv: list[str],
        output_dir: Path,
        env: dict[str, str] | None = None,
        cwd: Path | None = None,
    ) -> LiveRunState:
        with self._lock:
            if run_id in self._processes:
                raise InvalidRunTransition(f"run already has an active process: {run_id}")
            if not self._gpu_lock.try_acquire(run_id, kind=kind):
                holder = self._gpu_lock.holder
                held_by = holder.run_id if holder else "unknown"
                raise GpuLocked(f"GPU locked by run {held_by}")

            log_path = output_dir / "train.log"
            proc = ManagedProcess(
                argv=argv,
                cwd=cwd,
                env=env,
                stdout_path=log_path,
                stderr_path=log_path,
            )
            try:
                pid = proc.start()
            except Exception:
                self._gpu_lock.release(run_id)
                raise

            state = LiveRunState(
                run_id=run_id,
                status="starting",
                output_dir=output_dir,
                pid=pid,
                pgid=proc.pgid,
            )
            self._processes[run_id] = proc
            self._states[run_id] = state
            stop_flag = threading.Event()
            self._stop_flags[run_id] = stop_flag
            watcher = threading.Thread(
                target=self._watch_run,
                args=(run_id, output_dir, stop_flag),
                name=f"orbit-run-{run_id}",
                daemon=True,
            )
            self._watchers[run_id] = watcher
            watcher.start()
            self._set_db_status(run_id, "running")
            state.status = "running"
            return self.get_live_state(run_id)  # type: ignore[return-value]

    def pause(self, run_id: str) -> LiveRunState:
        with self._lock:
            proc, state = self._require_active(run_id)
            if state.status != "running":
                raise InvalidRunTransition(f"cannot pause run in status {state.status}")
            proc.pause()
            state.status = "paused"
            state.pause_warning = PAUSE_VRAM_WARNING_KEY
            self._set_db_status(run_id, "paused")
            return self.get_live_state(run_id)  # type: ignore[return-value]

    def resume(self, run_id: str) -> LiveRunState:
        with self._lock:
            proc, state = self._require_active(run_id)
            if state.status != "paused":
                raise InvalidRunTransition(f"cannot resume run in status {state.status}")
            proc.resume()
            state.status = "running"
            state.pause_warning = None
            self._set_db_status(run_id, "running")
            return self.get_live_state(run_id)  # type: ignore[return-value]

    def stop(self, run_id: str) -> LiveRunState:
        with self._lock:
            proc, state = self._require_active(run_id)
            if state.status in {"stopping", "stopped", "completed", "failed", "interrupted"}:
                raise InvalidRunTransition(f"cannot stop run in status {state.status}")
            # Stop the watcher before killing so it cannot overwrite the terminal status.
            flag = self._stop_flags.get(run_id)
            if flag is not None:
                flag.set()
            state.status = "stopping"
            self._set_db_status(run_id, "stopping")
            # If paused, SIGCONT first so SIGTERM is delivered.
            if state.pause_warning:
                try:
                    proc.resume()
                except ProcessLookupError:
                    pass
            metrics = list(state.metrics)
            log_tail = list(state.log_tail)
            resources = dict(state.resources)
            last_error = state.last_error
        code = proc.stop(term_timeout_s=self._stop_term_timeout_s)
        self._scan_checkpoints(run_id, state, final=True)
        self._enrich_distillation_lineage(run_id, state)
        with self._lock:
            self._set_db_status(run_id, "stopped", extra={"returncode": code})
            self._cleanup_run(run_id)
            return LiveRunState(
                run_id=run_id,
                status="stopped",
                pid=None,
                pgid=None,
                metrics=metrics,
                log_tail=log_tail,
                resources=resources,
                last_error=last_error,
            )

    def _require_active(self, run_id: str) -> tuple[ManagedProcess, LiveRunState]:
        proc = self._processes.get(run_id)
        state = self._states.get(run_id)
        if proc is None or state is None:
            raise RunNotFound(f"no active process for run {run_id}")
        return proc, state

    def _cleanup_run(self, run_id: str) -> None:
        flag = self._stop_flags.pop(run_id, None)
        if flag is not None:
            flag.set()
        self._processes.pop(run_id, None)
        self._watchers.pop(run_id, None)
        self._states.pop(run_id, None)
        self._gpu_lock.release(run_id)

    def _set_db_status(
        self,
        run_id: str,
        status: str,
        *,
        extra: dict[str, Any] | None = None,
    ) -> None:
        with session_scope(self._session_factory) as session:
            run = Repository(session, ExperimentRun).get(run_id)
            if run is None:
                return
            changes: dict[str, Any] = {"status": status, "updated_at": utcnow()}
            if extra:
                snapshot = dict(run.spec_snapshot)
                runtime = dict(snapshot.get("_runtime") or {})
                runtime.update(extra)
                snapshot["_runtime"] = runtime
                changes["spec_snapshot"] = snapshot
            Repository(session, ExperimentRun).update(run_id, **changes)

    def _watch_run(self, run_id: str, output_dir: Path, stop_flag: threading.Event) -> None:
        metrics_path = output_dir / "metrics.jsonl"
        log_path = output_dir / "train.log"
        last_resource = 0.0
        while not stop_flag.is_set():
            with self._lock:
                proc = self._processes.get(run_id)
                state = self._states.get(run_id)
                if proc is None or state is None:
                    return
            code = proc.poll()
            metrics = _read_metrics_tail(metrics_path, limit=2000)
            log_tail = _read_log_tail(log_path, limit=400)
            resources = state.resources
            if code is None and time.monotonic() - last_resource >= self._resource_interval_s:
                resources = sample_resources()
                last_resource = time.monotonic()
            with self._lock:
                if stop_flag.is_set():
                    return
                state.metrics, state.log_tail, state.resources = metrics, log_tail, resources

            self._scan_checkpoints(run_id, state, final=code is not None)
            if code is not None:
                self._enrich_distillation_lineage(run_id, state)
            if not all(metrics_row_finite(row) for row in metrics):
                state.last_error = "non-finite metric detected"
            failed = state.last_error in {"non-finite metric detected", "checkpoint contains non-finite tensors"}
            if failed and code is None and not stop_flag.is_set():
                try:
                    proc.stop(term_timeout_s=self._stop_term_timeout_s)
                except ProcessLookupError:
                    pass
            with self._lock:
                if stop_flag.is_set():
                    return
                if failed:
                    state.status = "failed"
                    self._set_db_status(run_id, "failed", extra={"error": state.last_error})
                    self._cleanup_run(run_id)
                    return
                if code is not None:
                    result = _read_result_json(output_dir / "result.json")
                    if code == 0 and (result is None or result.get("ok", True)):
                        state.status = "completed"
                        self._set_db_status(run_id, "completed", extra={"returncode": code, "result": result})
                    elif code == 2 or (result and result.get("error", {}).get("code") == "NON_FINITE"):
                        state.status = "failed"
                        state.last_error = "non-finite metrics or checkpoint"
                        self._set_db_status(run_id, "failed", extra={"returncode": code, "result": result})
                    else:
                        state.status = "failed"
                        state.last_error = f"process exited with code {code}"
                        self._set_db_status(run_id, "failed", extra={"returncode": code, "result": result})
                    self._cleanup_run(run_id)
                    return
            time.sleep(0.2)

    def _scan_checkpoints(self, run_id: str, state: LiveRunState, *, final: bool) -> None:
        root = state.output_dir
        if root is None:
            return
        with state.scan_lock:
            paths = [p for p in (root / "rsl_rl").glob("model_*.pt") if p.stem[6:].isdigit()]
            if (root / "checkpoint.pt").is_file() and not paths:
                paths.append(root / "checkpoint.pt")
            for path in paths:
                for _ in range(3 if final else 1):
                    try:
                        if self._maybe_register_checkpoint(run_id, path, state) is not None:
                            break
                    except OSError:
                        pass
                    if final:
                        time.sleep(0.05)

    def _maybe_register_checkpoint(
        self,
        run_id: str,
        checkpoint_path: Path,
        state: LiveRunState,
    ) -> bool | None:
        """Return True if registered, False if rejected, None if not ready yet."""
        iteration = int(checkpoint_path.stem[6:]) if checkpoint_path.name.startswith("model_") else _infer_iteration(state.metrics)
        if iteration in state.registered_checkpoint_iterations:
            return True
        marker = _read_result_json(checkpoint_path.with_suffix(".finite.json"))
        if marker is not None:
            # The engine publishes checked saves atomically. Validate the exact
            # bytes we persist without sleeping for a second stability sample.
            data = checkpoint_path.read_bytes()
            if not data or marker.get("sha256") != hashlib.sha256(data).hexdigest():
                return None
            finite = True
        else:
            verified = verify_checkpoint(checkpoint_path, stable_window_s=0.1)
            if verified is None:
                return None
            if verified.finite_checked and not verified.verified_finite:
                state.last_error = "checkpoint contains non-finite tensors"
                return False
            data = checkpoint_path.read_bytes()
            if hashlib.sha256(data).hexdigest() != verified.sha256:
                return None
            finite = verified.verified_finite

        relative = self._checkpoint_relative_path(run_id, iteration)
        try:
            stored = self._artifact_store.write_bytes_atomic(relative, data)
        except Exception as exc:
            # Already registered path or write race — skip quietly.
            state.last_error = f"checkpoint artifact write failed: {exc}"
            return None

        with session_scope(self._session_factory) as session:
            artifact = Artifact(
                kind="checkpoint_pt",
                relative_path=stored.relative_path,
                size_bytes=stored.size_bytes,
                sha256=stored.sha256,
                owner_type="experiment_run",
                owner_id=run_id,
            )
            Repository(session, Artifact).add(artifact)
            metrics_snapshot = {}
            if state.metrics:
                last = state.metrics[-1]
                for key in ("reward", "episode_length", "fps"):
                    if key in last and isinstance(last[key], (int, float)):
                        metrics_snapshot[key] = float(last[key])
            Repository(session, Checkpoint).add(
                Checkpoint(
                    run_id=run_id,
                    iteration=iteration,
                    artifact_id=artifact.id,
                    metrics_snapshot=metrics_snapshot,
                    verified_finite=finite,
                )
            )
        state.registered_checkpoint_iterations.add(iteration)
        return True

    def _enrich_distillation_lineage(self, run_id: str, state: LiveRunState) -> None:
        root = state.output_dir
        if root is None:
            return
        path = root / "distillation_lineage.json"
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(payload, dict):
            return
        with session_scope(self._session_factory) as session:
            rows = Repository(session, Checkpoint).find(run_id=run_id, limit=10_000)
            if not rows:
                return
            latest = max(rows, key=lambda item: item.iteration)
            payload["student_checkpoint_id"] = latest.id
            artifact = Repository(session, Artifact).get(latest.artifact_id)
            if artifact is not None:
                payload["student_checkpoint_sha256"] = artifact.sha256
                payload["student_checkpoint_path"] = str(
                    self._artifact_store.resolve(artifact.relative_path)
                )
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
        tmp.replace(path)

    def _checkpoint_relative_path(self, run_id: str, iteration: int) -> str:
        with session_scope(self._session_factory) as session:
            run = Repository(session, ExperimentRun).get(run_id)
            project_id = "unknown"
            exp_id = "unknown"
            if run is not None:
                snap = run.spec_snapshot or {}
                project_id = str(snap.get("project_id") or "unknown")
                exp_id = str(run.experiment_spec_id)
            return (
                f"{project_id}/experiments/{exp_id}/runs/{run_id}/"
                f"checkpoints/model_{iteration}.pt"
            )


def _read_metrics_tail(path: Path, *, limit: int) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _read_log_tail(path: Path, *, limit: int) -> list[str]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return lines[-limit:]


def _read_result_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _infer_iteration(metrics: list[dict[str, Any]]) -> int:
    for row in reversed(metrics):
        if "iteration" in row:
            try:
                return int(row["iteration"])
            except (TypeError, ValueError):
                continue
    return 0
