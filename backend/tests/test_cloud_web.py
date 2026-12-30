"""Tests for the HTTP cloud-management endpoints, guards and job manager."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from orbit_backend.cloud import ops
from orbit_backend.cloud.frontend_build import inspect_frontend_build
from orbit_backend.cloud.service import CANCELLED_RC, CancellableRunner, CloudService
from orbit_backend.cloud.ssh import CommandResult, Runner
from orbit_backend.cloud.state import InstanceState, save_instance
from orbit_backend.config import Settings
from orbit_backend.db.engine import session_scope
from orbit_backend.db import schema
from orbit_backend.main import create_app

ORIGIN = {"origin": "http://localhost:8090"}
PASSWORD = "S3cret-Passw0rd-203"
HOST_KEY_BYTES = b"pet-203-host-key"
HOST_KEY_BLOB = base64.b64encode(HOST_KEY_BYTES).decode()
HOST_KEY_FP = "SHA256:" + base64.b64encode(hashlib.sha256(HOST_KEY_BYTES).digest()).decode().rstrip("=")


def _make_repo(tmp_path: Path, *, dist: bool = True) -> Path:
    repo = tmp_path / "repo"
    files = {
        "backend/pyproject.toml": "[project]\nname='orbit-backend'\n",
        "backend/uv.lock": "version = 1\n",
        "engine-mjlab/pyproject.toml": "[project]\nname='orbit-engine-mjlab'\n",
        "engine-mjlab/uv.lock": "version = 1\n",
    }
    for rel, content in files.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (repo / "frontend").mkdir(parents=True, exist_ok=True)
    if dist:
        dist_dir = repo / "frontend" / "dist"
        dist_dir.mkdir(parents=True, exist_ok=True)
        (dist_dir / "index.html").write_text("<html>orbit</html>", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", *files.keys()], check=True)
    return repo


class FakeTunnels:
    def __init__(self) -> None:
        self.started: list[tuple[str, int, int]] = []
        self.stopped: list[tuple[str, int, int]] = []
        self.running: dict[str, tuple[int, int]] = {}

    def start(self, state: Any) -> tuple[str, str]:
        self.started.append((state.instance_id, state.local_port, state.remote_port))
        self.running[state.instance_id] = (state.local_port, state.remote_port)
        return "done", f"http://localhost:{state.local_port}/ (tunnel pid 999)"

    def stop(self, state: Any) -> tuple[str, str]:
        self.stopped.append((state.instance_id, state.local_port, state.remote_port))
        self.running.pop(state.instance_id, None)
        return "done", "stopped tunnel (pid 999)"

    def running_pid(self, state: Any) -> int | None:
        return 999 if state.instance_id in self.running else None


class FakeRunner:
    """In-process stand-in for ssh/rsync/keyscan used by the real ops flows."""

    def __init__(self, *, deploy: bool = False) -> None:
        self.deploy = deploy
        self.key_ok = False
        self.workbench_running = False
        self.password_installs = 0
        self.seen_passwords: list[str] = []
        self.argv_log: list[list[str]] = []
        self.shutdown_calls = 0
        self.stop_calls = 0
        self.stopped_runs = False
        self.active_runs: list[dict[str, str]] = []
        self.fingerprint = "fp-203"
        self.start_commands: list[str] = []
        self.mounted_disks: dict[str, str] = {"/cloud": "104857600"}
        self.missing_tools: list[str] = []
        self.apt_available = True
        self.remote_uid = "0"
        self.apt_installs: list[str] = []
        self.apt_fail = False
        self.nvidia_egl = "present"
        self.vendor_writes: list[str] = []
        self.mujoco_import_fail = False
        self.egl_fail = False
        self.ssh_down = False

    def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> CommandResult:
        self.argv_log.append(list(argv))
        if argv and argv[0] == "git":
            return Runner().run(argv, env=env, timeout=timeout)
        if argv and argv[0] == "rsync":
            return CommandResult(tuple(argv), 0, "", "")
        if argv and argv[0] == "ssh-keyscan":
            return CommandResult(tuple(argv), 0, f"[1.2.3.4]:23 ssh-ed25519 {HOST_KEY_BLOB}\n", "")
        if not argv or argv[0] != "ssh":
            return CommandResult(tuple(argv), 0, "", "")
        command_text = argv[-1]
        if self.ssh_down and env is None:
            return CommandResult(tuple(argv), 255, "", "ssh: connect to host 1.2.3.4 port 23: Connection timed out\n")
        if "ORBIT_TOOLS_MISSING" in command_text:
            missing = " ".join(self.missing_tools)
            nvidia = "present" if self.vendor_writes else self.nvidia_egl
            return CommandResult(
                tuple(argv),
                0,
                f"ORBIT_TOOLS_MISSING:{missing}\n"
                f"ORBIT_APT_GET:{'yes' if self.apt_available else 'no'}\n"
                f"ORBIT_UID:{self.remote_uid}\n"
                f"ORBIT_NVIDIA_EGL:{nvidia}\n",
                "",
            )
        if "ORBIT_NVIDIA_EGL_WRITTEN" in command_text:
            if self.remote_uid != "0":
                return CommandResult(tuple(argv), 126, "ORBIT_NOT_ROOT\n", "")
            self.vendor_writes.append(command_text)
            return CommandResult(tuple(argv), 0, "ORBIT_NVIDIA_EGL_WRITTEN\n", "")
        if "ORBIT_MUJOCO_IMPORT_OK" in command_text:
            if self.mujoco_import_fail:
                return CommandResult(tuple(argv), 1, "", "ImportError: libGL.so.1: cannot open shared object file\n")
            if self.egl_fail:
                return CommandResult(
                    tuple(argv),
                    1,
                    "ORBIT_MUJOCO_IMPORT_OK 3.2.0\n",
                    "ImportError: Cannot initialize a EGL device display.\n",
                )
            return CommandResult(tuple(argv), 0, "ORBIT_MUJOCO_IMPORT_OK 3.2.0\nORBIT_EGL_CONTEXT_OK\n", "")
        if "apt-get install" in command_text:
            if self.apt_fail:
                return CommandResult(tuple(argv), 100, "", "E: Unable to locate package\n")
            self.apt_installs.append(command_text)
            self.missing_tools = []
            return CommandResult(tuple(argv), 0, "", "")
        if env is not None and "SSH_ASKPASS" in env:
            assert all(PASSWORD not in value for value in env.values())
            secret = Path(env["SSH_ASKPASS"]).parent / "secret"
            supplied = secret.read_text(encoding="utf-8").rstrip("\n")
            self.seen_passwords.append(supplied)
            self.password_installs += 1
            if supplied != PASSWORD:
                return CommandResult(tuple(argv), 1, "", "wrong password")
            self.key_ok = True
            return CommandResult(tuple(argv), 0, "", "")
        command = argv[-1]
        batch = "BatchMode=yes" in argv
        if batch and command == "true":
            if self.deploy and not self.key_ok:
                return CommandResult(tuple(argv), 255, "", "")
            return CommandResult(tuple(argv), 0, "", "")
        if "nvidia-smi --query-gpu" in command:
            return CommandResult(tuple(argv), 0, "NVIDIA GeForce RTX 4090, 570.86.10, 24564 MiB\n", "")
        if "df -Pk" in command:
            match = re.search(r"df -Pk ('[^']+'|\S+)", command)
            candidate = match.group(1).strip("'") if match else "/cloud"
            avail = self.mounted_disks.get(candidate)
            if avail is None:
                return CommandResult(tuple(argv), 0, "", "")
            return CommandResult(
                tuple(argv), 0, f"{candidate} 100000000 1000 {avail} 1% {candidate}\n", ""
            )
        if command.startswith("mkdir -p "):
            return CommandResult(tuple(argv), 0, "", "")
        if "ORBIT_HEALTH_OK" in command:
            out = "ORBIT_HEALTH_OK\n" if self.workbench_running else ""
            return CommandResult(tuple(argv), 0, out, "")
        if "workbench.pid" in command and "BACKEND_PID_SCRIPT" not in command and "ORBIT_BACKEND_PID_ALIVE" in command:
            return CommandResult(tuple(argv), 0, "", "")
        if "gpu.lock" in command:
            return CommandResult(tuple(argv), 0, "ORBIT_NO_PYTHON\n", "")
        if "ORBIT_DEPS_OK" in command:
            return CommandResult(tuple(argv), 0, "", "")
        if "uv sync" in command:
            return CommandResult(tuple(argv), 0, "", "")
        if "removed" in command and "PRUNE" not in command:
            return CommandResult(tuple(argv), 0, '{"removed": []}\n', "")
        if "uvicorn orbit_backend.main:app" in command:
            self.workbench_running = True
            self.start_commands.append(command)
            return CommandResult(tuple(argv), 0, "", "")
        if "experiment_runs" in command and "SELECT status, COUNT(*)" in command:
            return CommandResult(
                tuple(argv),
                0,
                json.dumps({"exists": True, "runs": {}, "latest": None, "checkpoints": 0}) + "\n",
                "",
            )
        if "experiment_runs" in command and "active" in command:
            active = [] if self.stopped_runs else self.active_runs
            return CommandResult(tuple(argv), 0, json.dumps({"exists": True, "active": active}) + "\n", "")
        if "/api/v1/runs/" in command and "stop" in command:
            self.stop_calls += 1
            self.stopped_runs = True
            return CommandResult(tuple(argv), 0, json.dumps({"stopped": ["run_1"], "errors": []}) + "\n", "")
        if "stable_manifest_hash" in command:
            payload = {
                "fingerprint": self.fingerprint,
                "db_sha256": None,
                "snapshot_path": None,
                "unstable": [],
                "stable_files": 0,
                "stable_bytes": 0,
                "stable_manifest_hash": "",
                "volatile_files": 0,
                "volatile_bytes": 0,
            }
            return CommandResult(tuple(argv), 0, json.dumps(payload) + "\n", "")
        if "ORBIT_SHUTDOWN_STARTED" in command:
            self.shutdown_calls += 1
            return CommandResult(tuple(argv), 0, "ORBIT_SHUTDOWN_STARTED\nORBIT_SHUTDOWN_EXIT:0\n", "")
        return CommandResult(tuple(argv), 0, "", "")


def _wait_job(client: TestClient, job_id: str, predicate: Any, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        response = client.get(f"/api/v1/cloud/jobs/{job_id}")
        assert response.status_code == 200, response.text
        last = response.json()
        if predicate(last):
            return last
        time.sleep(0.02)
    raise AssertionError(f"job did not reach expected state: {last}")


def _make_cloud_client(
    settings: Settings,
    *,
    tmp_path: Path,
    repo: Path | None = None,
    runner: FakeRunner | None = None,
    client_host: str = "127.0.0.1",
    tunnels: FakeTunnels | None = None,
    service_kwargs: dict[str, Any] | None = None,
) -> tuple[TestClient, CloudService, FakeRunner, FakeTunnels]:
    app = create_app(settings)
    fake_runner = runner or FakeRunner(deploy=True)
    fake_tunnels = tunnels or FakeTunnels()
    service = CloudService(
        settings,
        home=tmp_path / "cloud-home",
        repo_root=repo or _make_repo(tmp_path),
        ssh_dir=tmp_path / "ssh",
        runner_factory=lambda _job: fake_runner,
        tunnels_factory=lambda _home: fake_tunnels,
        sleep=lambda _seconds: None,
        **(service_kwargs or {}),
    )
    app.state.cloud_service = service
    client = TestClient(app, base_url="http://localhost", client=(client_host, 50000))
    return client, service, fake_runner, fake_tunnels


def _audit_rows(app: Any) -> list[str]:
    with session_scope(app.state.session_factory) as session:
        rows = session.execute(select(schema.audit_logs)).mappings().all()
    return [
        json.dumps(
            {
                "tool": row["tool"],
                "request_hash": row["request_hash"],
                "diff_summary": row["diff_summary"],
                "status": row["status"],
            },
            sort_keys=True,
        )
        for row in rows
    ]


def test_cloud_guard_loopback_origin_and_proxy_headers(tmp_path: Path) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    client, _service, _runner, _tunnels = _make_cloud_client(settings, tmp_path=tmp_path)
    with client:
        assert client.get("/api/v1/cloud/state").status_code == 200

        # Mutations require an explicit loopback Origin header.
        missing = client.post("/api/v1/cloud/status")
        assert missing.status_code == 403
        assert missing.json()["error"]["code"] == "CLOUD_ORIGIN_REQUIRED"

        lan_origin = client.post(
            "/api/v1/cloud/status", headers={"origin": "http://192.168.1.20:5173"}
        )
        assert lan_origin.status_code == 403
        assert lan_origin.json()["error"]["code"] in {"ORIGIN_NOT_ALLOWED", "CLOUD_ORIGIN_NOT_ALLOWED"}

        for header in ("x-forwarded-for", "forwarded", "x-real-ip", "via"):
            proxied = client.get("/api/v1/cloud/state", headers={header: "192.168.1.20"})
            assert proxied.status_code == 403, header
            assert proxied.json()["error"]["code"] == "CLOUD_PROXY_NOT_ALLOWED"

        bad_origin_get = client.get(
            "/api/v1/cloud/state", headers={"origin": "http://192.168.1.20:5173"}
        )
        assert bad_origin_get.status_code == 403

        # Allowed origin passes the guard and reaches request validation.
        reached = client.post(
            "/api/v1/cloud/up",
            json={"ssh_command": "not-an-ssh-command", "password": PASSWORD},
            headers=ORIGIN,
        )
        assert reached.status_code == 400
        assert reached.json()["error"]["code"] == "CLOUD_INVALID_SSH_COMMAND"

    remote_client, _s2, _r2, _t2 = _make_cloud_client(settings, tmp_path=tmp_path, client_host="192.168.1.20")
    with remote_client:
        remote = remote_client.get("/api/v1/cloud/state")
        assert remote.status_code == 403
        assert remote.json()["error"]["code"] == "CLOUD_LOOPBACK_REQUIRED"

    token = "t" * 32
    exposed = Settings(workspace=(tmp_path / "ws").resolve(), bind_host="0.0.0.0", access_token=token)
    exposed_client, _s3, _r3, _t3 = _make_cloud_client(exposed, tmp_path=tmp_path)
    with exposed_client:
        response = exposed_client.get(
            "/api/v1/cloud/state", headers={"authorization": f"Bearer {token}"}
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "CLOUD_LOOPBACK_REQUIRED"


def test_cloud_workbench_refuses_self_management(tmp_path: Path) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve(), cloud_workbench=True)
    client, _service, _runner, _tunnels = _make_cloud_client(settings, tmp_path=tmp_path)
    with client:
        state = client.get("/api/v1/cloud/state")
        assert state.status_code == 200
        payload = state.json()
        assert payload["is_cloud_workbench"] is True
        assert payload["instance"] is None

        for path, body in (
            ("/api/v1/cloud/up", {"ssh_command": "ssh -p 23 root@1.2.3.4", "password": PASSWORD}),
            ("/api/v1/cloud/status", None),
            ("/api/v1/cloud/pull", None),
            ("/api/v1/cloud/down", None),
            ("/api/v1/cloud/forget-host", {"ssh_command": "ssh -p 23 root@1.2.3.4"}),
        ):
            response = client.post(path, json=body, headers=ORIGIN) if body is not None else client.post(path, headers=ORIGIN)
            assert response.status_code == 403, path
            assert response.json()["error"]["code"] == "CLOUD_SELF_MANAGEMENT_FORBIDDEN"


def test_up_waits_for_exact_host_key_confirmation_and_never_leaks_password(tmp_path: Path) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    repo = _make_repo(tmp_path)
    key = tmp_path / "ssh" / "id_test"
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text("dummy-private", encoding="utf-8")
    key.with_name("id_test.pub").write_text("ssh-ed25519 AAAAorbit-test\n", encoding="utf-8")
    ssh_command = f"ssh -i {key} -p 23 root@1.2.3.4"
    client, _service, runner, tunnels = _make_cloud_client(settings, tmp_path=tmp_path, repo=repo)
    body = {"ssh_command": ssh_command, "password": PASSWORD, "local_port": 8190, "remote_port": 8090}
    with client:
        response = client.post("/api/v1/cloud/up", json=body, headers=ORIGIN)
        assert response.status_code == 202, response.text
        job = response.json()
        assert PASSWORD not in json.dumps(job)
        job = _wait_job(client, job["id"], lambda item: item["status"] == "awaiting_confirmation")
        pending = job["pending"]
        assert pending["kind"] == "host_key"
        assert pending["fingerprint"] == HOST_KEY_FP
        assert pending["host"] == "1.2.3.4" and pending["port"] == 23
        assert runner.seen_passwords == []

        mismatch = client.post(
            f"/api/v1/cloud/jobs/{job['id']}/confirm",
            json={"confirmation_id": pending["confirmation_id"], "accept": True, "fingerprint": "SHA256:AAAAwrong"},
            headers=ORIGIN,
        )
        assert mismatch.status_code == 409
        assert mismatch.json()["error"]["code"] == "CLOUD_FINGERPRINT_MISMATCH"
        assert runner.seen_passwords == []
        non_ascii_id = client.post(
            f"/api/v1/cloud/jobs/{job['id']}/confirm",
            json={"confirmation_id": "确认", "accept": True, "fingerprint": pending["fingerprint"]},
            headers=ORIGIN,
        )
        assert non_ascii_id.status_code == 409
        assert non_ascii_id.json()["error"]["code"] == "CLOUD_CONFIRMATION_NOT_PENDING"
        non_ascii_fp = client.post(
            f"/api/v1/cloud/jobs/{job['id']}/confirm",
            json={"confirmation_id": pending["confirmation_id"], "accept": True, "fingerprint": "指纹"},
            headers=ORIGIN,
        )
        assert non_ascii_fp.status_code == 409
        assert non_ascii_fp.json()["error"]["code"] == "CLOUD_FINGERPRINT_MISMATCH"
        still_waiting = client.get(f"/api/v1/cloud/jobs/{job['id']}").json()
        assert still_waiting["status"] == "awaiting_confirmation"
        assert PASSWORD not in json.dumps(still_waiting)

        confirmed = client.post(
            f"/api/v1/cloud/jobs/{job['id']}/confirm",
            json={
                "confirmation_id": pending["confirmation_id"],
                "accept": True,
                "fingerprint": pending["fingerprint"],
            },
            headers=ORIGIN,
        )
        assert confirmed.status_code == 200, confirmed.text
        assert PASSWORD not in confirmed.text
        done = _wait_job(client, job["id"], lambda item: item["status"] in {"succeeded", "failed", "cancelled"})
        assert done["status"] == "succeeded", done
        assert done["exit_code"] == 0
        assert runner.seen_passwords == [PASSWORD]
        assert runner.password_installs == 1
        assert ("ssh key", "done") in {(event["step"], event["status"]) for event in done["events"]}
        assert ("upload code + frontend", "done") in {(event["step"], event["status"]) for event in done["events"]}
        assert ("tunnel", "done") in {(event["step"], event["status"]) for event in done["events"]}
        assert PASSWORD not in json.dumps(done)
        assert "ORBIT_CLOUD_WORKBENCH=1" in runner.start_commands[0]
        assert tunnels.started == [("root_1.2.3.4_23", 8190, 8090)]

        # Password never reached argv or environment of any spawned command.
        for argv in runner.argv_log:
            assert PASSWORD not in " ".join(argv)
        known_hosts = tmp_path / "cloud-home" / "known_hosts"
        assert f"[1.2.3.4]:23 ssh-ed25519 {HOST_KEY_BLOB}" in known_hosts.read_text(encoding="utf-8")

        state = client.get("/api/v1/cloud/state").json()
        assert PASSWORD not in json.dumps(state)
        assert state["instance"]["ssh_command"] == "ssh -p 23 root@1.2.3.4"

        # Audit rows hash only the redacted body and never contain the password.
        with session_scope(client.app.state.session_factory) as session:
            rows = session.execute(select(schema.audit_logs)).mappings().all()
        serialized = json.dumps(
            [{"tool": r["tool"], "request_hash": r["request_hash"], "diff": r["diff_summary"]} for r in rows]
        )
        assert PASSWORD not in serialized
        up_rows = [r for r in rows if r["tool"] == "post:/api/v1/cloud/up"]
        assert len(up_rows) == 1
        redacted = {**body, "password": "<redacted>"}
        expected_hash = hashlib.sha256(
            json.dumps(redacted, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        original_hash = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        assert up_rows[0]["request_hash"] == expected_hash
        assert up_rows[0]["request_hash"] != original_hash


def test_up_cancel_while_awaiting_host_key_sends_no_password(tmp_path: Path) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    repo = _make_repo(tmp_path)
    key = tmp_path / "ssh" / "id_test"
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text("dummy-private", encoding="utf-8")
    key.with_name("id_test.pub").write_text("ssh-ed25519 AAAAorbit-test\n", encoding="utf-8")
    client, _service, runner, tunnels = _make_cloud_client(settings, tmp_path=tmp_path, repo=repo)
    with client:
        response = client.post(
            "/api/v1/cloud/up",
            json={"ssh_command": f"ssh -i {key} -p 23 root@1.2.3.4", "password": PASSWORD},
            headers=ORIGIN,
        )
        job = _wait_job(client, response.json()["id"], lambda item: item["status"] == "awaiting_confirmation")

        concurrent = client.post("/api/v1/cloud/status", headers=ORIGIN)
        assert concurrent.status_code == 409
        assert concurrent.json()["error"]["code"] == "CLOUD_OPERATION_IN_PROGRESS"

        cancelled = client.post(f"/api/v1/cloud/jobs/{job['id']}/cancel", headers=ORIGIN)
        assert cancelled.status_code == 200
        done = _wait_job(client, job["id"], lambda item: item["status"] in {"succeeded", "failed", "cancelled"})
        assert done["status"] == "cancelled", done
        assert runner.seen_passwords == []
        assert not (tmp_path / "cloud-home" / "known_hosts").exists()
        assert tunnels.started == []


def test_down_requires_explicit_confirmation_before_stopping_and_shutdown(tmp_path: Path) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    home = tmp_path / "cloud-home"
    key = tmp_path / "ssh" / "id_test"
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text("dummy-private", encoding="utf-8")
    pull_dir = home / "pulls" / "existing"
    pull_dir.mkdir(parents=True)
    (pull_dir / "pull-info.json").write_text("{}", encoding="utf-8")
    state = InstanceState(
        instance_id="root_1.2.3.4_23",
        user="root",
        host="1.2.3.4",
        port=23,
        key_path=str(key),
        data_disk="/cloud",
        remote_root="/cloud/orbit-rw",
        code_dir="/cloud/orbit-rw/code",
        workspace_dir="/cloud/orbit-rw/workspace",
        run_dir="/cloud/orbit-rw/run",
        remote_port=8090,
        local_port=8190,
        created_at="2026-12-29T00:00:00+00:00",
        updated_at="2026-12-29T00:00:00+00:00",
        known_hosts_path=str(home / "known_hosts"),
        last_pull={"at": "2026-12-29T00:00:00+00:00", "local_dir": str(pull_dir), "fingerprint": "fp-203"},
    )
    save_instance(state, home)
    runner = FakeRunner()
    runner.workbench_running = True
    client, _service, _runner, tunnels = _make_cloud_client(settings, tmp_path=tmp_path, runner=runner)
    with client:
        started = client.post("/api/v1/cloud/down", headers=ORIGIN)
        assert started.status_code == 202, started.text
        job = _wait_job(client, started.json()["id"], lambda item: item["status"] == "awaiting_confirmation")
        pending = job["pending"]
        assert pending["kind"] == "shutdown"
        assert "Shut down" in pending["prompt"]
        assert runner.shutdown_calls == 0

        wrong_id = client.post(
            f"/api/v1/cloud/jobs/{job['id']}/confirm",
            json={"confirmation_id": "wrong", "accept": True},
            headers=ORIGIN,
        )
        assert wrong_id.status_code == 409
        assert runner.shutdown_calls == 0

        declined = client.post(
            f"/api/v1/cloud/jobs/{job['id']}/confirm",
            json={"confirmation_id": pending["confirmation_id"], "accept": False},
            headers=ORIGIN,
        )
        assert declined.status_code == 200
        done = _wait_job(client, job["id"], lambda item: item["status"] in {"succeeded", "failed", "cancelled"})
        assert done["status"] == "failed"
        assert runner.shutdown_calls == 0
        assert tunnels.stopped == []

        started2 = client.post("/api/v1/cloud/down", headers=ORIGIN)
        job2 = _wait_job(client, started2.json()["id"], lambda item: item["status"] == "awaiting_confirmation")
        pending2 = job2["pending"]
        confirmed = client.post(
            f"/api/v1/cloud/jobs/{job2['id']}/confirm",
            json={"confirmation_id": pending2["confirmation_id"], "accept": True},
            headers=ORIGIN,
        )
        assert confirmed.status_code == 200
        done2 = _wait_job(client, job2["id"], lambda item: item["status"] in {"succeeded", "failed", "cancelled"})
        assert done2["status"] == "succeeded", done2
        assert runner.shutdown_calls == 1
        assert tunnels.stopped == [("root_1.2.3.4_23", 8190, 8090)]
        final = json.loads((home / "instances" / "root_1.2.3.4_23.json").read_text(encoding="utf-8"))
        assert final["last_shutdown"] is not None

    # Active runs require a separate explicit confirmation before stopping them.
    state.last_pull = {"at": "2026-12-29T00:00:00+00:00", "local_dir": str(pull_dir), "fingerprint": "fp-203"}
    state.last_shutdown = None
    save_instance(state, home)
    stop_runner = FakeRunner()
    stop_runner.workbench_running = True
    stop_runner.active_runs = [{"id": "run_1", "status": "running", "kind": "run"}]
    client2, _s2, _r2, _t2 = _make_cloud_client(settings, tmp_path=tmp_path, runner=stop_runner)
    with client2:
        started3 = client2.post("/api/v1/cloud/down", headers=ORIGIN)
        job3 = _wait_job(client2, started3.json()["id"], lambda item: item["status"] == "awaiting_confirmation")
        assert job3["pending"]["kind"] == "stop_jobs"
        assert "run_1" in job3["pending"]["prompt"]
        declined3 = client2.post(
            f"/api/v1/cloud/jobs/{job3['id']}/confirm",
            json={"confirmation_id": job3["pending"]["confirmation_id"], "accept": False},
            headers=ORIGIN,
        )
        assert declined3.status_code == 200
        done3 = _wait_job(client2, job3["id"], lambda item: item["status"] in {"succeeded", "failed", "cancelled"})
        assert done3["status"] == "failed"
        assert stop_runner.stop_calls == 0
        assert stop_runner.shutdown_calls == 0


def test_validation_and_errors_never_echo_password(tmp_path: Path) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    client, _service, _runner, _tunnels = _make_cloud_client(settings, tmp_path=tmp_path)
    with client:
        bad_type = client.post(
            "/api/v1/cloud/up",
            json={"ssh_command": 123, "password": PASSWORD},
            headers=ORIGIN,
        )
        assert bad_type.status_code == 422
        assert PASSWORD not in bad_type.text

        bad_port = client.post(
            "/api/v1/cloud/up",
            json={"ssh_command": "ssh -p 23 root@1.2.3.4", "password": PASSWORD, "local_port": 70000},
            headers=ORIGIN,
        )
        assert bad_port.status_code == 422
        assert PASSWORD not in bad_port.text

        bad_ssh = client.post(
            "/api/v1/cloud/up",
            json={"ssh_command": "root@1.2.3.4", "password": PASSWORD},
            headers=ORIGIN,
        )
        assert bad_ssh.status_code == 400
        assert PASSWORD not in bad_ssh.text

        malformed = client.post(
            "/api/v1/cloud/up",
            content=f'{{"ssh_command": "ssh root@1.2.3.4", "password": "{PASSWORD}"'.encode(),
            headers={**ORIGIN, "content-type": "application/json"},
        )
        assert malformed.status_code == 422
        assert PASSWORD not in malformed.text

        serialized = "\n".join(_audit_rows(client.app))
        assert PASSWORD not in serialized


def test_frontend_build_staleness_is_reported_and_blocks_upload(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    assert inspect_frontend_build(repo)["status"] == "ok"
    src = repo / "frontend" / "src"
    src.mkdir()
    source = src / "main.tsx"
    source.write_text("export {};\n", encoding="utf-8")
    dist_index = repo / "frontend" / "dist" / "index.html"
    stale_time = dist_index.stat().st_mtime_ns - 1_000_000_000
    source.write_text("export {};\n", encoding="utf-8")
    import os

    os.utime(dist_index, ns=(stale_time, stale_time))
    info = inspect_frontend_build(repo)
    assert info["status"] == "stale"
    assert "frontend/src/main.tsx" in info["detail"]
    assert "npm run build" in info["detail"]

    missing = inspect_frontend_build(tmp_path / "empty-repo")
    assert missing["status"] == "missing"

    subprocess.run(["git", "-C", str(repo), "add", "frontend/src/main.tsx"], check=True)
    key = tmp_path / "ssh" / "id_test"
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text("dummy-private", encoding="utf-8")
    key.with_name("id_test.pub").write_text("ssh-ed25519 AAAAorbit-test\n", encoding="utf-8")
    runner = FakeRunner(deploy=True)
    steps: list[tuple[str, str, str]] = []
    rc = ops.cmd_up(
        f"ssh -i {key} -p 23 root@1.2.3.4",
        home=tmp_path / "cli-home",
        runner=runner,  # type: ignore[arg-type]
        reporter=lambda status, step, detail: steps.append((status, step, detail)),
        password_provider=lambda _prompt: PASSWORD,
        confirm_host_key=lambda _target, _fps: True,
        repo_root=repo,
        ssh_dir=tmp_path / "ssh",
        tunnels=FakeTunnels(),  # type: ignore[arg-type]
        sleep=lambda _seconds: None,
    )
    assert rc == 1
    assert any(status == "fail" and step == "upload code + frontend" and "older" in detail for status, step, detail in steps)
    assert not any(argv and argv[0] == "rsync" for argv in runner.argv_log)


def test_cancellable_runner_kills_process_group_and_honors_timeout() -> None:
    cancel = threading.Event()
    runner = CancellableRunner(cancel.is_set, poll_interval=0.05)

    def trigger() -> None:
        time.sleep(0.2)
        cancel.set()

    thread = threading.Thread(target=trigger)
    thread.start()
    started = time.monotonic()
    result = runner.run(
        ["python3", "-c", "import subprocess, time; subprocess.Popen(['sleep', '30']); time.sleep(30)"],
        timeout=30.0,
    )
    thread.join(timeout=1)
    elapsed = time.monotonic() - started
    assert result.returncode == CANCELLED_RC
    assert "cancelled" in result.stderr
    assert elapsed < 5.0

    started = time.monotonic()
    timeout_runner = CancellableRunner(threading.Event().is_set, poll_interval=0.05)
    timed_out = timeout_runner.run(["python3", "-c", "import time; time.sleep(30)"], timeout=0.3)
    assert timed_out.returncode == 124
    assert "timed out" in timed_out.stderr
    assert time.monotonic() - started < 5.0


def test_forget_host_job_runs_and_state_reports_build(tmp_path: Path) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    repo = _make_repo(tmp_path)
    client, _service, _runner, _tunnels = _make_cloud_client(settings, tmp_path=tmp_path, repo=repo)
    with client:
        state = client.get("/api/v1/cloud/state").json()
        assert state["frontend_build"]["status"] == "ok"
        started = client.post(
            "/api/v1/cloud/forget-host",
            json={"ssh_command": "ssh -p 23 root@1.2.3.4"},
            headers=ORIGIN,
        )
        assert started.status_code == 202
        done = _wait_job(client, started.json()["id"], lambda item: item["status"] in {"succeeded", "failed"})
        assert done["status"] == "succeeded"
        assert any(event["step"] == "forget host" for event in done["events"])


def test_up_system_disk_opt_in_through_api(tmp_path: Path) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    repo = _make_repo(tmp_path)
    key = tmp_path / "ssh" / "id_test"
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text("dummy-private", encoding="utf-8")
    key.with_name("id_test.pub").write_text("ssh-ed25519 AAAAorbit-test\n", encoding="utf-8")
    runner = FakeRunner(deploy=True)
    # /cloud is a placeholder mount with 0 GiB free (no data disk attached).
    runner.mounted_disks = {"/cloud": "0", "/": str(76 * 1024 * 1024)}
    runner.missing_tools = ["rsync", "libegl1"]
    runner.nvidia_egl = "missing"
    client, _service, _runner, _tunnels = _make_cloud_client(
        settings, tmp_path=tmp_path, repo=repo, runner=runner
    )
    with client:
        started = client.post(
            "/api/v1/cloud/up",
            json={
                "ssh_command": f"ssh -i {key} -p 23 root@1.2.3.4",
                "password": PASSWORD,
                "use_system_disk": True,
            },
            headers=ORIGIN,
        )
        assert started.status_code == 202, started.text
        job = _wait_job(client, started.json()["id"], lambda item: item["status"] == "awaiting_confirmation")
        pending = job["pending"]
        confirmed = client.post(
            f"/api/v1/cloud/jobs/{job['id']}/confirm",
            json={
                "confirmation_id": pending["confirmation_id"],
                "accept": True,
                "fingerprint": pending["fingerprint"],
            },
            headers=ORIGIN,
        )
        assert confirmed.status_code == 200
        done = _wait_job(client, job["id"], lambda item: item["status"] in {"succeeded", "failed", "cancelled"})
        assert done["status"] == "succeeded", done
        notes = [event["detail"] for event in done["events"] if event["status"] == "note" and event["step"] == "check disk"]
        assert any("system disk" in detail and "recycled" in detail for detail in notes)
        assert "ORBIT_WORKSPACE=/root/orbit-rw/workspace" in runner.start_commands[0]
        assert len(runner.apt_installs) == 1
        assert "apt-get install -y --no-install-recommends rsync libegl1" in runner.apt_installs[0]
        assert any(
            event["status"] == "done"
            and event["step"] == "check remote tools"
            and "installed remote tool(s) via apt-get: rsync, libegl1" in event["detail"]
            for event in done["events"]
        )
        assert len(runner.vendor_writes) == 1
        assert "/usr/share/glvnd/egl_vendor.d/10_nvidia.json" in runner.vendor_writes[0]
        assert any(
            event["status"] == "done"
            and event["step"] == "check remote tools"
            and "wrote NVIDIA EGL vendor file" in event["detail"]
            for event in done["events"]
        )
        state = client.get("/api/v1/cloud/state").json()
        assert state["instance"]["data_disk"] == "/"
        assert state["instance"]["workspace_dir"] == "/root/orbit-rw/workspace"
        assert PASSWORD not in json.dumps(state)


def test_status_job_cancel_and_timeout_terminate_running_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    home = tmp_path / "cloud-home"
    key = tmp_path / "ssh" / "id_test"
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text("dummy-private", encoding="utf-8")
    state = InstanceState(
        instance_id="root_1.2.3.4_23",
        user="root",
        host="1.2.3.4",
        port=23,
        key_path=str(key),
        data_disk="/",
        remote_root="/root/orbit-rw",
        code_dir="/root/orbit-rw/code",
        workspace_dir="/root/orbit-rw/workspace",
        run_dir="/root/orbit-rw/run",
        remote_port=8090,
        local_port=8190,
        created_at="2026-12-29T00:00:00+00:00",
        updated_at="2026-12-29T00:00:00+00:00",
        known_hosts_path=str(home / "known_hosts"),
    )
    save_instance(state, home)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pid_file = tmp_path / "ssh.pid"
    fake_ssh = bin_dir / "ssh"
    fake_ssh.write_text(
        "#!/bin/sh\necho $$ > " + str(pid_file) + "\nexec sleep 30\n",
        encoding="utf-8",
    )
    fake_ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    app = create_app(settings)
    service = CloudService(
        settings,
        home=home,
        repo_root=_make_repo(tmp_path),
        tunnels_factory=lambda _home: FakeTunnels(),
    )
    app.state.cloud_service = service
    with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        started = client.post("/api/v1/cloud/status", headers=ORIGIN)
        assert started.status_code == 202, started.text
        job_id = started.json()["id"]
        deadline = time.monotonic() + 3
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pid_file.exists()
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        cancelled = client.post(f"/api/v1/cloud/jobs/{job_id}/cancel", headers=ORIGIN)
        assert cancelled.status_code == 200
        done = _wait_job(client, job_id, lambda item: item["status"] in {"succeeded", "failed", "cancelled"})
        assert done["status"] == "cancelled", done
        deadline = time.monotonic() + 2
        alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                alive = False
                break
            time.sleep(0.05)
        assert not alive

    timeout_app = create_app(settings)
    timeout_service = CloudService(
        settings,
        home=home,
        repo_root=_make_repo(tmp_path),
        tunnels_factory=lambda _home: FakeTunnels(),
        op_timeouts={"status": 0.5},
    )
    timeout_app.state.cloud_service = timeout_service
    with TestClient(timeout_app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
        started = client.post("/api/v1/cloud/status", headers=ORIGIN)
        job_id = started.json()["id"]
        done = _wait_job(
            client,
            job_id,
            lambda item: item["status"] in {"succeeded", "failed", "cancelled"},
            timeout=4.0,
        )
        assert done["status"] == "failed", done
        assert "timed out after 0.5s" in (done["error"] or "")


def test_status_job_fails_when_ssh_cannot_reach_instance(tmp_path: Path) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    home = tmp_path / "cloud-home"
    key = tmp_path / "ssh" / "id_test"
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_text("dummy-private", encoding="utf-8")
    state = InstanceState(
        instance_id="root_1.2.3.4_23",
        user="root",
        host="1.2.3.4",
        port=23,
        key_path=str(key),
        data_disk="/",
        remote_root="/root/orbit-rw",
        code_dir="/root/orbit-rw/code",
        workspace_dir="/root/orbit-rw/workspace",
        run_dir="/root/orbit-rw/run",
        remote_port=8090,
        local_port=8190,
        created_at="2026-12-29T00:00:00+00:00",
        updated_at="2026-12-29T00:00:00+00:00",
        known_hosts_path=str(home / "known_hosts"),
    )
    save_instance(state, home)
    runner = FakeRunner()
    runner.ssh_down = True
    client, _service, _runner, _tunnels = _make_cloud_client(settings, tmp_path=tmp_path, runner=runner)
    with client:
        started = client.post("/api/v1/cloud/status", headers=ORIGIN)
        assert started.status_code == 202, started.text
        job = _wait_job(client, started.json()["id"], lambda item: item["status"] in {"succeeded", "failed", "cancelled"})
        assert job["status"] == "failed", job
        assert "cannot reach" in (job["error"] or "")
        assert any(event["status"] == "fail" and event["step"] == "ssh" for event in job["events"])


def test_unexpected_up_error_redacts_password(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(workspace=(tmp_path / "ws").resolve())
    client, service, _runner, _tunnels = _make_cloud_client(settings, tmp_path=tmp_path)

    def boom(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError(f"boom {PASSWORD}")

    monkeypatch.setattr(ops, "cmd_up", boom)
    with client:
        started = client.post(
            "/api/v1/cloud/up",
            json={"ssh_command": "ssh -p 23 root@1.2.3.4", "password": PASSWORD},
            headers=ORIGIN,
        )
        assert started.status_code == 202, started.text
        job = _wait_job(client, started.json()["id"], lambda item: item["status"] in {"succeeded", "failed", "cancelled"})
        assert job["status"] == "failed"
        assert job["error"] == "RuntimeError: boom ***"
        assert PASSWORD not in json.dumps(job)
        assert PASSWORD not in json.dumps(service.state_payload())
