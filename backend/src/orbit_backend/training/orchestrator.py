"""In-process Training Orchestrator: GPU lock + process group + live telemetry."""

from __future__ import annotations

import hashlib
import json
import logging
import os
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
from orbit_backend.training.checkpoints import (
    metrics_row_finite,
    published_checkpoint_ok,
    verify_checkpoint,
)
from orbit_backend.training.errors import GpuLocked, InvalidRunTransition, RunNotFound
from orbit_backend.training.gpu_lock import GpuLock
from orbit_backend.training.ownership import (
    ENGINE_LOCK,
    SUPERVISOR_LOCK,
    acquire,
    engine_alive_message,
    is_held,
    stop_engine,
)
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
        self._gpu_lock = gpu_lock or GpuLock(artifact_store.root / "locks" / "gpu.lock")
        self._resource_interval_s = resource_interval_s
        self._stop_term_timeout_s = stop_term_timeout_s
        self._lock = threading.RLock()
        self._processes: dict[str, ManagedProcess] = {}
        self._states: dict[str, LiveRunState] = {}
        self._watchers: dict[str, threading.Thread] = {}
        self._stop_flags: dict[str, threading.Event] = {}
        self._supervisor_locks: dict[str, int] = {}
        # Runs whose engine or supervising backend outlived this backend's startup.
        self._foreign: dict[str, Path] = {}

    @property
    def gpu_lock(self) -> GpuLock:
        return self._gpu_lock

    def mark_interrupted_on_startup(self) -> int:
        """Mark unfinished runs interrupted. Never kill by historical PID.

        A run whose engine or supervising backend is still alive is left alone
        and reconciled once both are gone. A live engine keeps the GPU locked
        through its inherited descriptor.
        """
        with session_scope(self._session_factory) as session:
            runs = [
                run for run in Repository(session, ExperimentRun).find(limit=10_000)
                if run.status in INTERRUPTIBLE_STATUSES
            ]
        count = 0
        for run in runs:
            try:
                root = self._own_output_dir(run)
                if not self._is_owned(root):
                    self._interrupt(run.id, "interrupted")
                    count += 1
                    continue
                with self._lock:
                    self._foreign[run.id] = root
                message = f"run {run.id} was left {run.status}: " + (
                    engine_alive_message(root) or "another backend is still supervising it."
                )
                logger.warning(message)
                if not is_held(root / SUPERVISOR_LOCK):
                    self._set_db_status(run.id, run.status, extra={"orphan": message})
                threading.Thread(
                    target=self._watch_foreign, args=(run.id, root),
                    name=f"orbit-orphan-{run.id}", daemon=True,
                ).start()
            except Exception:
                logger.exception("could not reconcile run %s", run.id)
        return count

    def _own_output_dir(self, run: ExperimentRun) -> Path:
        project_id = str((run.spec_snapshot or {}).get("project_id") or "unknown")
        return (
            self._artifact_store.root / project_id / "experiments" / run.experiment_spec_id
            / "runs" / run.id
        )

    @staticmethod
    def _is_owned(root: Path) -> bool:
        return is_held(root / SUPERVISOR_LOCK) or is_held(root / ENGINE_LOCK)

    def _watch_foreign(self, run_id: str, root: Path) -> None:
        try:
            while self._is_owned(root):
                time.sleep(0.2)
            result = _read_result_json(root / "result.json")
            done = bool(result) and result.get("status") == "completed"
            self._interrupt(run_id, "completed" if done else "interrupted")
        except Exception:
            logger.exception("could not reconcile run %s", run_id)
        finally:
            with self._lock:
                self._foreign.pop(run_id, None)

    def _stop_orphan(self, run_id: str) -> LiveRunState:
        """Stop a live engine that no backend supervises any more."""
        with session_scope(self._session_factory) as session:
            run = Repository(session, ExperimentRun).get(run_id)
        root = self._own_output_dir(run) if run is not None else None
        if root is None or not is_held(root / ENGINE_LOCK):
            if root is not None and is_held(root / SUPERVISOR_LOCK):
                raise InvalidRunTransition(f"another backend supervises run {run_id}; stop it there")
            raise RunNotFound(f"no active process for run {run_id}")
        # Holding the supervisor lock keeps watchers and other stop requests out.
        supervisor_fd = acquire(root / SUPERVISOR_LOCK)
        if supervisor_fd is None:
            raise InvalidRunTransition(f"another backend supervises run {run_id}; stop it there")
        try:
            reason = stop_engine(root, term_timeout_s=self._stop_term_timeout_s)
            if reason is not None:
                raise InvalidRunTransition(f"cannot stop run {run_id}: {reason}")
            self._interrupt(run_id, "stopped")
        finally:
            os.close(supervisor_fd)
        return LiveRunState(run_id=run_id, status="stopped")

    def _interrupt(self, run_id: str, status: str) -> None:
        """Close out a dead unfinished run and register what it saved."""
        with session_scope(self._session_factory) as session:
            run = Repository(session, ExperimentRun).get(run_id)
            # A supervising backend may already have recorded the real outcome.
            if run is None or run.status not in INTERRUPTIBLE_STATUSES:
                return
            Repository(session, ExperimentRun).update(run_id, status=status, updated_at=utcnow())
        try:
            self._recover_checkpoints(run)
        except Exception:
            logger.exception("checkpoint recovery failed for run %s", run_id)

    def _recover_checkpoints(self, run: ExperimentRun) -> None:
        """Register periodic checkpoints saved after the watcher stopped looking.

        Only the run's own directory is read, without following symlinks, and only
        saves whose finite-check marker matches a readable checkpoint are accepted.
        """
        root = self._own_output_dir(run)
        saves = root / "rsl_rl"
        # A copied or edited snapshot may record someone else's directory.
        if str((run.spec_snapshot or {}).get("output_dir") or "") != str(root):
            return
        if saves.resolve() != saves or not saves.is_dir():
            return
        with session_scope(self._session_factory) as session:
            known = {row.iteration for row in Repository(session, Checkpoint).find(run_id=run.id, limit=10_000)}
        metrics_path = root / "metrics.jsonl"
        state = LiveRunState(
            run_id=run.id,
            status="interrupted",
            output_dir=root,
            metrics=[] if metrics_path.is_symlink() else _read_metrics_tail(metrics_path, limit=2000),
            registered_checkpoint_iterations=known,
        )
        for path in saves.glob("model_*.pt"):
            if path.stem[6:].isdigit() and published_checkpoint_ok(path):
                self._maybe_register_checkpoint(run.id, path, state)
        if not (root / "distillation_lineage.json").is_symlink():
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
            try:
                acquired = self._gpu_lock.try_acquire(run_id, kind=kind)
            except OSError as exc:
                raise InvalidRunTransition(f"cannot use the GPU lock file: {exc}") from exc
            if not acquired:
                holder = self._gpu_lock.holder
                held_by = holder.run_id if holder else "unknown"
                raise GpuLocked(f"GPU locked by run {held_by}")

            supervisor_fd: int | None = None
            engine_fd: int | None = None
            proc: ManagedProcess | None = None
            stop_flag = threading.Event()
            try:
                try:
                    supervisor_fd = acquire(output_dir / SUPERVISOR_LOCK)
                    engine_fd = acquire(output_dir / ENGINE_LOCK)
                except OSError as exc:
                    raise InvalidRunTransition(f"cannot use the run lock files: {exc}") from exc
                if supervisor_fd is None or engine_fd is None:
                    raise InvalidRunTransition(f"run already has a live process: {run_id}")
                log_path = output_dir / "train.log"
                proc = ManagedProcess(
                    argv=argv,
                    cwd=cwd,
                    env=env,
                    stdout_path=log_path,
                    stderr_path=log_path,
                    pass_fds=(engine_fd, *self._gpu_lock.pass_fds(run_id)),
                )
                pid = proc.start()
                os.ftruncate(engine_fd, 0)
                os.pwrite(engine_fd, str(pid).encode(), 0)

                state = LiveRunState(
                    run_id=run_id,
                    status="starting",
                    output_dir=output_dir,
                    pid=pid,
                    pgid=proc.pgid,
                )
                self._processes[run_id] = proc
                self._states[run_id] = state
                self._stop_flags[run_id] = stop_flag
                self._supervisor_locks[run_id] = supervisor_fd
                self._start_watcher(run_id, output_dir, stop_flag)
                self._set_db_status(run_id, "running")
                state.status = "running"
                return self.get_live_state(run_id)  # type: ignore[return-value]
            except BaseException:
                # Never leave an engine nobody supervises: kill it before unlocking.
                stop_flag.set()
                try:
                    if proc is not None:
                        proc.kill()
                finally:
                    if supervisor_fd is not None:
                        self._supervisor_locks[run_id] = supervisor_fd
                    self._cleanup_run(run_id)
                raise
            finally:
                # The engine keeps its inherited copy; the lock lives as long as it does.
                if engine_fd is not None:
                    os.close(engine_fd)

    def _start_watcher(
        self, run_id: str, output_dir: Path, stop_flag: threading.Event | None = None
    ) -> None:
        stop_flag = stop_flag or threading.Event()
        self._stop_flags[run_id] = stop_flag
        watcher = threading.Thread(
            target=self._watch_run,
            args=(run_id, output_dir, stop_flag),
            name=f"orbit-run-{run_id}",
            daemon=True,
        )
        self._watchers[run_id] = watcher
        watcher.start()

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
            supervised = run_id in self._processes
        if not supervised:
            return self._stop_orphan(run_id)
        with self._lock:
            proc, state = self._require_active(run_id)
            if state.status in {"stopping", "stopped", "completed", "failed", "interrupted"}:
                raise InvalidRunTransition(f"cannot stop run in status {state.status}")
            # Stop the watcher before killing so it cannot overwrite the terminal status.
            flag = self._stop_flags.get(run_id)
            if flag is not None:
                flag.set()
            state.status = "stopping"
            metrics = list(state.metrics)
            log_tail = list(state.log_tail)
            resources = dict(state.resources)
            last_error = state.last_error
        # A database error here must not keep the engine from being signalled.
        self._best_effort(run_id, lambda: self._set_db_status(run_id, "stopping"))
        try:
            code = self._terminate(proc, state)
        except Exception as exc:
            # Still alive: keep the locks and go back to supervising it.
            with self._lock:
                state.status = "paused" if state.pause_warning else "running"
                self._start_watcher(run_id, state.output_dir)
            self._best_effort(run_id, lambda: self._set_db_status(run_id, state.status))
            raise InvalidRunTransition(f"could not stop run {run_id}: {exc}") from exc
        self._best_effort(run_id, lambda: self._scan_checkpoints(run_id, state, final=True))
        self._best_effort(run_id, lambda: self._enrich_distillation_lineage(run_id, state))
        with self._lock:
            try:
                self._set_db_status(run_id, "stopped", extra={"returncode": code})
            finally:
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

    def _terminate(self, proc: ManagedProcess, state: LiveRunState) -> int:
        """Stop the whole engine tree and return only once it is confirmed gone."""
        # If paused, SIGCONT first so SIGTERM is delivered.
        if state.pause_warning:
            try:
                proc.resume()
            except ProcessLookupError:
                pass
        code = proc.stop(term_timeout_s=self._stop_term_timeout_s)
        assert state.output_dir is not None
        lock = state.output_dir / ENGINE_LOCK
        if code is None or is_held(lock):
            # The leader or a child of it survived; every member inherited the lock.
            proc.kill()
            deadline = time.monotonic() + 2.0
            while is_held(lock) and time.monotonic() < deadline:
                time.sleep(0.05)
        code = proc.poll()
        if code is None or is_held(lock):
            raise RuntimeError("the engine process is still running")
        return code

    @staticmethod
    def _best_effort(run_id: str, step: Callable[[], None]) -> None:
        """Bookkeeping that must never decide a run's fate."""
        try:
            step()
        except Exception:
            logger.exception("run bookkeeping failed for %s", run_id)

    def _require_active(self, run_id: str) -> tuple[ManagedProcess, LiveRunState]:
        proc = self._processes.get(run_id)
        state = self._states.get(run_id)
        if proc is None or state is None:
            foreign = self._foreign.get(run_id)
            if foreign is not None:
                reason = engine_alive_message(foreign) or "another backend is supervising it."
                raise InvalidRunTransition(f"this backend does not control run {run_id}: {reason}")
            raise RunNotFound(f"no active process for run {run_id}")
        return proc, state

    def _cleanup_run(self, run_id: str) -> None:
        flag = self._stop_flags.pop(run_id, None)
        if flag is not None:
            flag.set()
        self._processes.pop(run_id, None)
        self._watchers.pop(run_id, None)
        self._states.pop(run_id, None)
        supervisor_fd = self._supervisor_locks.pop(run_id, None)
        if supervisor_fd is not None:
            os.close(supervisor_fd)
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
        try:
            self._watch_loop(run_id, output_dir, stop_flag)
        except Exception as exc:
            logger.exception("watcher failed for run %s", run_id)
            with self._lock:
                proc = self._processes.get(run_id)
                if stop_flag.is_set() or proc is None:
                    return  # ``stop`` owns the cleanup
            try:
                proc.stop(term_timeout_s=self._stop_term_timeout_s)
                self._set_db_status(run_id, "failed", extra={"error": f"watcher failed: {exc}"})
            finally:
                with self._lock:
                    self._cleanup_run(run_id)

    def _watch_loop(self, run_id: str, output_dir: Path, stop_flag: threading.Event) -> None:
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

            self._best_effort(run_id, lambda: self._scan_checkpoints(run_id, state, final=code is not None))
            if code is not None:
                self._best_effort(run_id, lambda: self._enrich_distillation_lineage(run_id, state))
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
        # The engine writes this file too and uses ``.json.tmp``; never share it.
        tmp = path.with_suffix(f".json.backend-{os.getpid()}.tmp")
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
