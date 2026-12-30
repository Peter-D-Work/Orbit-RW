"""In-process job manager backing the Environment diagnostics cloud panel.

Security invariants:
- The SSH password is only held in a private closure for the lifetime of one
  operation. It is never stored on the job record, emitted in events/errors or
  returned over HTTP (see also the audit middleware redaction).
- Host-key trust waits for an explicit confirmation bound to the exact
  fingerprint shown; the password cannot be sent before that confirmation.
- Destructive ``down`` steps wait for explicit confirmation before stopping
  active jobs and again before shutdown; once shutdown is confirmed the job can
  no longer be cancelled.
- Long operations run in worker threads one at a time. Cancellation terminates
  the local ssh/rsync process group and re-runs are idempotent.
"""

from __future__ import annotations

import hmac
import os
import secrets
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from orbit_backend.cloud import ops
from orbit_backend.cloud.errors import CloudError
from orbit_backend.cloud.frontend_build import inspect_frontend_build
from orbit_backend.cloud.platform import COMPSHARE, CompsharePlatform
from orbit_backend.cloud.ssh import CommandResult, Runner
from orbit_backend.cloud.state import (
    InstanceState,
    load_current,
    state_home,
    utcnow_iso,
)
from orbit_backend.cloud.target import parse_ssh_command
from orbit_backend.cloud.tunnel import pid_alive, tunnel_paths
from orbit_backend.config import Settings

CANCELLED_RC = 130
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
DEFAULT_OP_TIMEOUTS: dict[str, float] = {
    "up": 2 * 60 * 60.0,
    "status": 10 * 60.0,
    "pull": 2 * 60 * 60.0,
    "down": 2 * 60 * 60.0,
    "forget_host": 60.0,
}
DEFAULT_HOST_KEY_CONFIRM_TIMEOUT_S = 300.0
DEFAULT_CONFIRM_TIMEOUT_S = 600.0


class CloudRequestError(Exception):
    """HTTP-mappable cloud API failure that never includes secrets."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _secret_equals(left: str, right: str) -> bool:
    """Constant-time string comparison that also accepts non-ASCII input."""
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def _iso_after(seconds: float) -> str:
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (OSError, ProcessLookupError, PermissionError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


class CancellableRunner(Runner):
    """Runner that kills the spawned process group on cancellation and timeout."""

    def __init__(self, is_cancelled: Callable[[], bool], *, poll_interval: float = 0.2) -> None:
        self._is_cancelled = is_cancelled
        self._poll_interval = poll_interval

    def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> CommandResult:
        merged_env = {**os.environ, **env} if env is not None else None
        if self._is_cancelled():
            return CommandResult(tuple(argv), CANCELLED_RC, "", "operation cancelled")
        try:
            proc = subprocess.Popen(
                argv,
                env=merged_env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
        except OSError as exc:
            return CommandResult(tuple(argv), 127, "", str(exc))

        deadline = time.monotonic() + timeout if timeout and timeout > 0 else None
        out = ""
        err = ""
        try:
            while True:
                try:
                    out, err = proc.communicate(timeout=self._poll_interval)
                    break
                except subprocess.TimeoutExpired:
                    if self._is_cancelled():
                        _kill_process_group(proc)
                        try:
                            out, err = proc.communicate(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            out, err = "", ""
                        return CommandResult(tuple(argv), CANCELLED_RC, out or "", "operation cancelled")
                    if deadline is not None and time.monotonic() >= deadline:
                        _kill_process_group(proc)
                        try:
                            out, err = proc.communicate(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            out, err = "", ""
                        return CommandResult(
                            tuple(argv), 124, out or "", f"command timed out after {timeout}s"
                        )
        finally:
            if proc.poll() is None:
                _kill_process_group(proc)
        returncode = proc.returncode if proc.returncode is not None else 1
        return CommandResult(tuple(argv), returncode, out or "", err or "")


class CloudJob:
    def __init__(self, job_id: str, op: str) -> None:
        self.id = job_id
        self.op = op
        self.status = "running"
        self.created_at = utcnow_iso()
        self.started_at: str | None = None
        self.finished_at: str | None = None
        self.exit_code: int | None = None
        self.error: str | None = None
        self.events: list[dict[str, Any]] = []
        self.pending: dict[str, Any] | None = None
        self.irreversible = False
        self.timeout_reason: str | None = None
        self.seq = 0
        self.lock = threading.RLock()
        self.cancel_requested = threading.Event()
        self.prompt_event: threading.Event | None = None
        self.prompt_answer: bool | None = None

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "id": self.id,
                "op": self.op,
                "status": self.status,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "exit_code": self.exit_code,
                "error": self.error,
                "events": [dict(event) for event in self.events],
                "pending": dict(self.pending) if self.pending is not None else None,
                "can_cancel": not self.is_terminal and not self.irreversible,
            }


class CloudService:
    def __init__(
        self,
        settings: Settings,
        *,
        home: Path | None = None,
        repo_root: Path | None = None,
        ssh_dir: Path | None = None,
        runner_factory: Callable[[CloudJob], Runner] | None = None,
        tunnels_factory: Callable[[Path], Any] | None = None,
        sleep: Callable[[float], None] | None = None,
        platform: CompsharePlatform = COMPSHARE,
        op_timeouts: dict[str, float] | None = None,
        host_key_confirm_timeout_s: float = DEFAULT_HOST_KEY_CONFIRM_TIMEOUT_S,
        confirm_timeout_s: float = DEFAULT_CONFIRM_TIMEOUT_S,
        max_events: int = 1000,
    ) -> None:
        self._settings = settings
        self._home = home
        self._repo_root = repo_root
        self._ssh_dir = ssh_dir
        self._runner_factory = runner_factory
        self._tunnels_factory = tunnels_factory
        self._sleep = sleep
        self._platform = platform
        self._timeouts = {**DEFAULT_OP_TIMEOUTS, **(op_timeouts or {})}
        self._host_key_timeout = host_key_confirm_timeout_s
        self._confirm_timeout = confirm_timeout_s
        self._max_events = max_events
        self._lock = threading.RLock()
        self._jobs: dict[str, CloudJob] = {}
        self._job_order: list[str] = []
        self._active: CloudJob | None = None
        self._last: CloudJob | None = None

    # -- paths / read-only state -------------------------------------------------
    def home_path(self) -> Path:
        return self._home if self._home is not None else state_home()

    def repo_root_path(self) -> Path:
        return self._repo_root if self._repo_root is not None else ops.default_repo_root()

    def _make_runner(self, job: CloudJob) -> Runner:
        if self._runner_factory is not None:
            return self._runner_factory(job)
        return CancellableRunner(lambda: job.cancel_requested.is_set() and not job.irreversible)

    def _make_tunnels(self, home: Path) -> Any:
        if self._tunnels_factory is not None:
            return self._tunnels_factory(home)
        return ops.TunnelController(home)

    def _sleeper(self, job: CloudJob) -> Callable[[float], None]:
        if self._sleep is not None:
            return self._sleep

        def sleep(seconds: float) -> None:
            job.cancel_requested.wait(max(0.0, float(seconds)))

        return sleep

    def state_payload(self) -> dict[str, Any]:
        home = self.home_path()
        platform_info = {"name": self._platform.name, "display_name": self._platform.display_name}
        if self._settings.cloud_workbench:
            return {
                "is_cloud_workbench": True,
                "platform": platform_info,
                "instance": None,
                "frontend_build": {
                    "status": "unknown",
                    "detail": "running on the cloud workbench; build checks apply on the local host",
                    "built_at": None,
                    "newest_source_at": None,
                    "newest_source": None,
                },
                "job": self.latest_job_snapshot(),
                "recycle_notes": list(self._platform.recycle_notes),
            }
        instance_payload: dict[str, Any] | None = None
        try:
            state = load_current(home)
        except CloudError:
            state = None
        if state is not None:
            instance_payload = self._instance_payload(state, home)
        try:
            build = inspect_frontend_build(self.repo_root_path())
        except OSError as exc:
            build = {
                "status": "unknown",
                "detail": f"could not inspect frontend/dist: {type(exc).__name__}: {exc}",
                "built_at": None,
                "newest_source_at": None,
                "newest_source": None,
            }
        return {
            "is_cloud_workbench": False,
            "platform": platform_info,
            "instance": instance_payload,
            "frontend_build": build,
            "job": self.latest_job_snapshot(),
            "recycle_notes": list(self._platform.recycle_notes),
        }

    def _instance_payload(self, state: InstanceState, home: Path) -> dict[str, Any]:
        tunnel_pid = pid_alive(tunnel_paths(home, state.instance_id).pid)
        return {
            "instance_id": state.instance_id,
            "user": state.user,
            "host": state.host,
            "port": state.port,
            "data_disk": state.data_disk,
            "remote_root": state.remote_root,
            "workspace_dir": state.workspace_dir,
            "remote_port": state.remote_port,
            "local_port": state.local_port,
            "created_at": state.created_at,
            "updated_at": state.updated_at,
            "last_pull": state.last_pull,
            "last_shutdown": state.last_shutdown,
            "tunnel_running": tunnel_pid is not None,
            "tunnel_pid": tunnel_pid,
            "ssh_command": f"ssh -p {state.port} {state.user}@{state.host}",
            "workbench_url": f"http://localhost:{state.local_port}/",
        }

    def latest_job_snapshot(self) -> dict[str, Any] | None:
        with self._lock:
            job = self._active if self._active is not None and not self._active.is_terminal else self._last
        return job.snapshot() if job is not None else None

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._find_job(job_id).snapshot()

    def _find_job(self, job_id: str) -> CloudJob:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise CloudRequestError(404, "CLOUD_JOB_NOT_FOUND", "Cloud operation not found")
        return job

    # -- job lifecycle -----------------------------------------------------------
    def _start_job(self, op: str, handler: Callable[[CloudJob, Runner], int]) -> dict[str, Any]:
        with self._lock:
            if self._active is not None and not self._active.is_terminal:
                raise CloudRequestError(
                    409,
                    "CLOUD_OPERATION_IN_PROGRESS",
                    "Another cloud operation is already running; wait for it to finish or cancel it",
                )
            job = CloudJob(secrets.token_hex(8), op)
            job.started_at = utcnow_iso()
            self._jobs[job.id] = job
            self._job_order.append(job.id)
            while len(self._job_order) > 20:
                oldest = self._job_order[0]
                candidate = self._jobs.get(oldest)
                if candidate is not None and not candidate.is_terminal:
                    break
                self._job_order.pop(0)
                self._jobs.pop(oldest, None)
            self._active = job
            self._last = job
        runner = self._make_runner(job)
        timer = threading.Timer(self._timeouts.get(op, 3600.0), self._on_timeout, args=(job,))
        timer.daemon = True
        thread = threading.Thread(
            target=self._run_job,
            args=(job, handler, runner, timer),
            name=f"orbit-cloud-{op}-{job.id}",
            daemon=True,
        )
        thread.start()
        timer.start()
        return job.snapshot()

    def _on_timeout(self, job: CloudJob) -> None:
        with job.lock:
            if job.is_terminal or job.irreversible:
                return
            timeout = self._timeouts.get(job.op, 3600.0)
            job.timeout_reason = f"operation timed out after {timeout:g}s"
            job.cancel_requested.set()
            if job.status == "awaiting_confirmation" and job.prompt_event is not None:
                job.prompt_answer = False
                job.pending = None
                job.prompt_event.set()
            if not job.is_terminal:
                job.status = "cancelling"

    def _run_job(
        self,
        job: CloudJob,
        handler: Callable[[CloudJob, Runner], int],
        runner: Runner,
        timer: threading.Timer,
    ) -> None:
        rc = 1
        error: str | None = None
        try:
            rc = handler(job, runner)
        except CloudError as exc:
            error = str(exc)
        except Exception as exc:  # noqa: BLE001 — converted into a safe job error
            error = f"{type(exc).__name__}: {exc}"
        finally:
            timer.cancel()
        with job.lock:
            job.pending = None
            job.prompt_event = None
            job.finished_at = utcnow_iso()
            job.exit_code = rc
            if job.cancel_requested.is_set():
                if job.timeout_reason:
                    job.status = "failed"
                    job.error = job.timeout_reason
                    self._append_event_locked(job, "fail", "job", job.timeout_reason)
                else:
                    job.status = "cancelled"
                    job.error = None
                    self._append_event_locked(job, "cancelled", "job", "operation cancelled")
            elif rc == 0:
                job.status = "succeeded"
                job.error = None
            else:
                job.status = "failed"
                if error is None:
                    fail_events = [event for event in job.events if event["status"] == "fail"]
                    if fail_events:
                        error = str(fail_events[-1]["detail"])
                    elif job.events:
                        error = str(job.events[-1]["detail"])
                    else:
                        error = f"operation failed (exit code {rc})"
                job.error = error

    def _append_event_locked(self, job: CloudJob, status: str, step: str, detail: str) -> None:
        job.seq += 1
        job.events.append(
            {
                "seq": job.seq,
                "status": status,
                "step": step,
                "detail": detail,
                "at": utcnow_iso(),
            }
        )
        if len(job.events) > self._max_events:
            del job.events[: len(job.events) - self._max_events]

    def _reporter(self, job: CloudJob) -> ops.Reporter:
        def report(status: str, step: str, detail: str) -> None:
            with job.lock:
                self._append_event_locked(job, str(status), str(step), str(detail))

        return report

    def _ask(
        self,
        job: CloudJob,
        payload: dict[str, Any],
        timeout: float,
    ) -> bool | None:
        with job.lock:
            if job.cancel_requested.is_set():
                return None
            token = secrets.token_hex(8)
            event = threading.Event()
            pending = {
                **payload,
                "confirmation_id": token,
                "created_at": utcnow_iso(),
                "expires_at": _iso_after(timeout),
            }
            job.pending = pending
            job.prompt_event = event
            job.prompt_answer = None
            job.status = "awaiting_confirmation"
            deadline = time.monotonic() + timeout
        answered = False
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if event.wait(min(0.2, remaining)):
                answered = True
                break
            if job.cancel_requested.is_set():
                break
        with job.lock:
            answer = job.prompt_answer if answered else None
            job.pending = None
            job.prompt_event = None
            if job.cancel_requested.is_set():
                job.status = "cancelling" if not job.is_terminal else job.status
                return None
            job.status = "running" if not job.is_terminal else job.status
            return answer if isinstance(answer, bool) else None

    def confirm_job(
        self,
        job_id: str,
        *,
        confirmation_id: str,
        accept: bool,
        fingerprint: str | None = None,
    ) -> dict[str, Any]:
        job = self._find_job(job_id)
        with job.lock:
            pending = job.pending
            if pending is None or job.status != "awaiting_confirmation" or job.prompt_event is None:
                raise CloudRequestError(
                    409, "CLOUD_CONFIRMATION_NOT_PENDING", "No confirmation is pending for this cloud operation"
                )
            expected_id = str(pending.get("confirmation_id") or "")
            if not confirmation_id or not _secret_equals(str(confirmation_id), expected_id):
                raise CloudRequestError(
                    409, "CLOUD_CONFIRMATION_NOT_PENDING", "Confirmation does not match the pending request"
                )
            if pending.get("kind") == "host_key" and accept:
                shown = str(pending.get("fingerprint") or "")
                if not fingerprint or not _secret_equals(str(fingerprint), shown):
                    raise CloudRequestError(
                        409,
                        "CLOUD_FINGERPRINT_MISMATCH",
                        "Fingerprint does not match the host key shown; host was not trusted",
                    )
            job.prompt_answer = bool(accept)
            job.pending = None
            if pending.get("kind") == "shutdown" and accept:
                # Cancellation is refused from the moment shutdown is confirmed.
                job.irreversible = True
            if job.cancel_requested.is_set():
                job.status = "cancelling"
            elif not job.is_terminal:
                job.status = "running"
            job.prompt_event.set()
        return job.snapshot()

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        job = self._find_job(job_id)
        with job.lock:
            if job.is_terminal:
                raise CloudRequestError(409, "CLOUD_JOB_FINISHED", "Cloud operation has already finished")
            if job.irreversible:
                raise CloudRequestError(
                    409, "CLOUD_JOB_NOT_CANCELLABLE", "Shutdown was already confirmed; this operation cannot be cancelled"
                )
            job.cancel_requested.set()
            if job.status == "awaiting_confirmation" and job.prompt_event is not None:
                job.prompt_answer = False
                job.pending = None
                job.prompt_event.set()
            if not job.is_terminal:
                job.status = "cancelling"
        return job.snapshot()

    # -- operations --------------------------------------------------------------
    @staticmethod
    def _parse_target(ssh_command: str) -> None:
        if not isinstance(ssh_command, str):
            raise CloudRequestError(400, "CLOUD_INVALID_SSH_COMMAND", "SSH command must be a string")
        if len(ssh_command) > 512:
            raise CloudRequestError(400, "CLOUD_INVALID_SSH_COMMAND", "SSH command is too long")
        try:
            parse_ssh_command(ssh_command)
        except CloudError as exc:
            raise CloudRequestError(400, "CLOUD_INVALID_SSH_COMMAND", str(exc)) from exc

    def start_up(
        self,
        ssh_command: str,
        password: str | None = None,
        *,
        local_port: int = 8190,
        remote_port: int = 8090,
        use_system_disk: bool = False,
    ) -> dict[str, Any]:
        self._parse_target(ssh_command)
        if not 1 <= int(local_port) <= 65535 or not 1 <= int(remote_port) <= 65535:
            raise CloudRequestError(400, "CLOUD_INVALID_PORT", "Port must be between 1 and 65535")
        if password is not None:
            if not isinstance(password, str):
                raise CloudRequestError(400, "CLOUD_INVALID_PASSWORD", "SSH password must be a string")
            if len(password) > 4096:
                raise CloudRequestError(400, "CLOUD_INVALID_PASSWORD", "SSH password is too long")
        home = self.home_path()
        repo_root = self.repo_root_path()
        ssh_dir = self._ssh_dir
        commands = ssh_command
        secret = password

        def handler(job: CloudJob, runner: Runner) -> int:
            nonlocal secret
            try:
                reporter = self._reporter(job)
                build = inspect_frontend_build(repo_root)
                if build["status"] != "ok":
                    reporter("note", "frontend build", str(build["detail"]))

                def confirm_host_key(target: Any, fingerprints: list[tuple[str, str]]) -> bool:
                    if not fingerprints:
                        raise CloudError("no host key fingerprint to confirm")
                    key_type, fingerprint = fingerprints[0]
                    if fingerprints[1:]:
                        raise CloudError("unexpected multiple host key fingerprints")
                    answer = self._ask(
                        job,
                        {
                            "kind": "host_key",
                            "host": target.host,
                            "port": target.port,
                            "user": target.user,
                            "key_type": key_type,
                            "fingerprint": fingerprint,
                        },
                        self._host_key_timeout,
                    )
                    if answer is None:
                        if job.cancel_requested.is_set():
                            return False
                        raise CloudError("host key confirmation timed out; aborted before sending any password")
                    return bool(answer)

                def password_provider(_prompt: str) -> str:
                    if job.cancel_requested.is_set():
                        raise CloudError("operation cancelled")
                    return secret or ""

                return ops.cmd_up(
                    commands,
                    platform=self._platform,
                    home=home,
                    runner=runner,
                    reporter=reporter,
                    password_provider=password_provider,
                    confirm_host_key=confirm_host_key,
                    repo_root=repo_root,
                    ssh_dir=ssh_dir,
                    local_port=int(local_port),
                    remote_port=int(remote_port),
                    use_system_disk=bool(use_system_disk),
                    tunnels=self._make_tunnels(home),
                    sleep=self._sleeper(job),
                )
            except CloudError:
                raise
            except Exception as exc:  # noqa: BLE001 — never echo a password in an error
                message = f"{type(exc).__name__}: {exc}"
                if secret:
                    message = message.replace(secret, "***")
                raise CloudError(message) from None
            finally:
                # Release the password after redaction has had its chance to run.
                secret = ""

        return self._start_job("up", handler)

    def start_status(self) -> dict[str, Any]:
        home = self.home_path()

        def handler(job: CloudJob, runner: Runner) -> int:
            failed = False
            base_reporter = self._reporter(job)

            def reporter(status: str, step: str, detail: str) -> None:
                nonlocal failed
                if status == "fail":
                    failed = True
                base_reporter(status, step, detail)

            rc = ops.cmd_status(
                platform=self._platform,
                home=home,
                runner=runner,
                reporter=reporter,
                tunnels=self._make_tunnels(home),
            )
            # cmd_status returns 0 for diagnostics even when the host is unreachable;
            # surface an unreachable SSH host as a failed job in the UI.
            return 1 if rc != 0 or failed else 0

        return self._start_job("status", handler)

    def start_pull(self) -> dict[str, Any]:
        home = self.home_path()

        def handler(job: CloudJob, runner: Runner) -> int:
            return ops.cmd_pull(
                platform=self._platform,
                home=home,
                runner=runner,
                reporter=self._reporter(job),
                sleep=self._sleeper(job),
            )

        return self._start_job("pull", handler)

    def start_down(self) -> dict[str, Any]:
        home = self.home_path()

        def handler(job: CloudJob, runner: Runner) -> int:
            def confirm(prompt: str) -> str:
                if job.cancel_requested.is_set():
                    return ""
                lowered = prompt.lower()
                if prompt.startswith("Shut down"):
                    kind = "shutdown"
                elif "active" in lowered or "backend is not responding" in lowered:
                    kind = "stop_jobs"
                else:
                    kind = "confirm"
                answer = self._ask(
                    job,
                    {"kind": kind, "prompt": prompt},
                    self._confirm_timeout,
                )
                if answer is None:
                    if job.cancel_requested.is_set():
                        return ""
                    raise CloudError("confirmation timed out; nothing was shut down")
                if not answer:
                    return ""
                if kind == "shutdown":
                    with job.lock:
                        job.irreversible = True
                return "yes"

            return ops.cmd_down(
                platform=self._platform,
                home=home,
                runner=runner,
                reporter=self._reporter(job),
                confirm=confirm,
                tunnels=self._make_tunnels(home),
                sleep=self._sleeper(job),
            )

        return self._start_job("down", handler)

    def start_forget_host(self, ssh_command: str) -> dict[str, Any]:
        self._parse_target(ssh_command)
        home = self.home_path()
        commands = ssh_command

        def handler(job: CloudJob, _runner: Runner) -> int:
            return ops.cmd_forget_host(commands, home=home, reporter=self._reporter(job))

        return self._start_job("forget_host", handler)
