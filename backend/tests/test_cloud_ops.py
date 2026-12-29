"""Integration tests for orbit-cloud up/status/pull/down with fake ssh and rsync."""

from __future__ import annotations

import json
import os
import stat
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.cloud import ops
from orbit_backend.cloud.ops import TunnelController
from orbit_backend.cloud.ssh import Runner
from orbit_backend.cloud.state import instance_file, load_current, save_instance

FAKE_SSH = textwrap.dedent(
    r'''
    #!/usr/bin/env python3
    import json, os, re, shlex, sys

    argv = sys.argv[1:]
    log_path = os.environ["FAKE_SSH_LOG"]
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")

    state_dir = os.environ["FAKE_SSH_STATE"]
    remote_root = os.environ["FAKE_REMOTE_ROOT"]
    os.makedirs(state_dir, exist_ok=True)

    def mapped(path):
        return os.path.join(remote_root, path.lstrip("/"))

    def ok_auth():
        return os.path.exists(os.path.join(state_dir, "key_ok"))

    batch = "BatchMode=yes" in argv
    command = argv[-1] if argv else ""
    if not batch:
        with open(os.environ["FAKE_SSH_SECRET_LOG"], "a", encoding="utf-8") as handle:
            handle.write(os.environ.get("ORBIT_CLOUD_SSH_PASSWORD", "<missing>") + "\n")
        if "authorized_keys" in command:
            with open(os.path.join(state_dir, "key_ok"), "w", encoding="utf-8") as handle:
                handle.write("1")
            sys.exit(0)
        sys.exit(1)

    if not ok_auth():
        sys.exit(255)

    if command == "true":
        sys.exit(0)
    if "nvidia-smi --query-gpu" in command:
        rc = int(os.environ.get("FAKE_GPU_RC", "0"))
        if rc != 0:
            sys.stderr.write("nvidia-smi: command not found\n")
            sys.exit(rc)
        print(os.environ.get("FAKE_GPU", "NVIDIA GeForce RTX 4090, 570.86.10, 24564 MiB"))
        sys.exit(0)
    if "df -Pk" in command:
        match = re.search(r"df -Pk ('[^']+'|\S+)", command)
        candidate = match.group(1).strip("'") if match else "/cloud"
        if candidate != os.environ.get("FAKE_DISK", "/cloud"):
            sys.exit(0)
        avail = int(os.environ.get("FAKE_AVAIL_KB", str(104857600)))
        print(f"{candidate} 100000000 1000 {avail} 1% {candidate}")
        sys.exit(0)
    if command.startswith("mkdir -p "):
        for path in shlex.split(command)[2:]:
            os.makedirs(mapped(path), exist_ok=True)
        sys.exit(0)
    if "deps.marker" in command and command.startswith("cat "):
        path = mapped(shlex.split(command)[1])
        if os.path.exists(path):
            sys.stdout.write(open(path, encoding="utf-8").read())
        sys.exit(0)
    if "uv sync" in command:
        match = re.search(r"printf '%s\\n' ([0-9a-f]{64}) > ('[^']+'|\S+)", command)
        if not match:
            sys.stderr.write("fake ssh could not parse deps marker\n")
            sys.exit(2)
        marker_path = match.group(2).strip("'")
        target = mapped(marker_path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(match.group(1) + "\n")
        sys.exit(0)
    if "ORBIT_HEALTH_OK" in command:
        if os.path.exists(os.path.join(state_dir, "started")):
            print("ORBIT_HEALTH_OK")
        sys.exit(0)
    if "uvicorn orbit_backend.main:app" in command:
        with open(os.path.join(state_dir, "started"), "w", encoding="utf-8") as handle:
            handle.write("1")
        match = re.search(r"echo \$\! > ('[^']+'|\S+)", command)
        if match:
            pid_path = mapped(match.group(1).strip("'"))
            os.makedirs(os.path.dirname(pid_path), exist_ok=True)
            with open(pid_path, "w", encoding="utf-8") as handle:
                handle.write("12345\n")
        sys.exit(0)
    if command.startswith("tail -n 20"):
        print("fake workbench log line")
        sys.exit(0)
    if "experiment_runs" in command:
        summary_path = os.path.join(state_dir, "summary.json")
        if os.path.exists(summary_path):
            print(open(summary_path, encoding="utf-8").read().strip())
        else:
            print(json.dumps({"exists": False}))
        sys.exit(0)
    if "artifact_files" in command:
        fp_path = os.path.join(state_dir, "fingerprint.json")
        if os.path.exists(fp_path):
            print(open(fp_path, encoding="utf-8").read().strip())
        else:
            print(json.dumps({"fingerprint": "fp-default", "artifact_files": 0, "artifact_bytes": 0}))
        sys.exit(0)
    if "wal_checkpoint" in command:
        with open(os.path.join(state_dir, "checkpoint.log"), "a", encoding="utf-8") as handle:
            handle.write("checkpoint\n")
        sys.exit(0)
    if "shutdown -h now" in command:
        with open(os.path.join(state_dir, "shutdown"), "w", encoding="utf-8") as handle:
            handle.write("1")
        sys.exit(0)
    sys.exit(0)
    '''
).lstrip()

FAKE_RSYNC = textwrap.dedent(
    r'''
    #!/usr/bin/env python3
    import json, os, shutil, sys

    argv = sys.argv[1:]
    with open(os.environ["FAKE_RSYNC_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")
    if os.environ.get("FAKE_RSYNC_FAIL") == "1":
        sys.stderr.write("simulated rsync failure\n")
        sys.exit(23)
    source, destination = argv[-2], argv[-1]
    if ":" in source:
        remote_path = source.split(":", 1)[1]
        mapped = os.path.join(os.environ["FAKE_REMOTE_ROOT"], remote_path.lstrip("/"))
        os.makedirs(destination, exist_ok=True)
        if os.path.isdir(mapped):
            shutil.copytree(mapped, destination, dirs_exist_ok=True)
        sys.exit(0)
    # upload: just succeed
    sys.exit(0)
    '''
).lstrip()


class FakeTunnels:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.stopped: list[str] = []
        self.running: str | None = None
        self.start_result = ("done", "http://localhost:8190/ (tunnel pid 999)")

    def start(self, state: Any) -> tuple[str, str]:
        self.started.append(state.instance_id)
        if self.running == state.instance_id:
            return "skip", f"tunnel already running on http://localhost:{state.local_port}/"
        self.running = state.instance_id
        return self.start_result

    def stop(self, state: Any) -> tuple[str, str]:
        self.stopped.append(state.instance_id)
        self.running = None
        return "done", "stopped tunnel (pid 999)"

    def running_pid(self, state: Any) -> int | None:
        return 999 if self.running == state.instance_id else None


@pytest.fixture
def fake_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, content in (("ssh", FAKE_SSH), ("rsync", FAKE_RSYNC)):
        path = bin_dir / name
        path.write_text(content, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    state = tmp_path / "fake-ssh-state"
    remote = tmp_path / "fake-remote"
    state.mkdir()
    remote.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SSH_LOG", str(tmp_path / "ssh.log"))
    monkeypatch.setenv("FAKE_SSH_SECRET_LOG", str(tmp_path / "secret.log"))
    monkeypatch.setenv("FAKE_SSH_STATE", str(state))
    monkeypatch.setenv("FAKE_REMOTE_ROOT", str(remote))
    monkeypatch.setenv("FAKE_RSYNC_LOG", str(tmp_path / "rsync.log"))
    monkeypatch.delenv("FAKE_RSYNC_FAIL", raising=False)
    monkeypatch.delenv("FAKE_GPU_RC", raising=False)
    monkeypatch.delenv("FAKE_GPU", raising=False)
    monkeypatch.delenv("FAKE_DISK", raising=False)
    monkeypatch.delenv("FAKE_AVAIL_KB", raising=False)
    return {"bin": bin_dir, "state": state, "remote": remote, "tmp": tmp_path}


def _make_repo(tmp_path: Path, *, with_dist: bool = True) -> Path:
    repo = tmp_path / "repo"
    for rel, content in (
        ("backend/pyproject.toml", "[project]\nname='orbit-backend'\n"),
        ("backend/uv.lock", "version = 1\n"),
        ("engine-mjlab/pyproject.toml", "[project]\nname='orbit-engine-mjlab'\n"),
        ("engine-mjlab/uv.lock", "version = 1\n"),
    ):
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (repo / "frontend").mkdir(parents=True, exist_ok=True)
    if with_dist:
        dist = repo / "frontend" / "dist"
        dist.mkdir(parents=True, exist_ok=True)
        (dist / "index.html").write_text("<html>orbit</html>", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / "local.db").write_text("db", encoding="utf-8")
    return repo


def _collect() -> tuple[list[tuple[str, str, str]], ops.Reporter]:
    steps: list[tuple[str, str, str]] = []

    def reporter(status: str, step: str, detail: str) -> None:
        steps.append((status, step, detail))

    return steps, reporter


def _ssh_calls(tmp_path: Path) -> list[list[str]]:
    log = tmp_path / "ssh.log"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rsync_calls(tmp_path: Path) -> list[list[str]]:
    log = tmp_path / "rsync.log"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_up(fake_env: dict[str, Path], *, password: str = "S3cret-Passw0rd", local_port: int = 8190, **overrides: Any) -> tuple[int, list[tuple[str, str, str]]]:
    tmp = fake_env["tmp"]
    repo = overrides.pop("repo_root", None) or _make_repo(tmp)
    steps, reporter = _collect()
    tunnels = overrides.pop("tunnels", None) or FakeTunnels()
    rc = ops.cmd_up(
        "ssh -p 23 root@1.2.3.4",
        home=tmp / "cloud-home",
        runner=Runner(),
        reporter=reporter,
        password_provider=lambda _prompt: password,
        repo_root=repo,
        ssh_dir=tmp / "ssh",
        local_port=local_port,
        tunnels=tunnels,
        sleep=lambda _seconds: None,
        health_attempts=2,
        health_delay=0.0,
        **overrides,
    )
    return rc, steps


def test_up_full_deploy_then_rerun_is_idempotent(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    home = tmp / "cloud-home"
    tunnels = FakeTunnels()
    rc, steps = _run_up(fake_env, tunnels=tunnels)
    assert rc == 0, steps
    statuses = {(step, status) for status, step, _ in steps}
    assert ("ssh key", "done") in statuses
    assert ("check gpu", "done") in statuses
    assert ("check disk", "done") in statuses
    assert ("upload code + frontend", "done") in statuses
    assert ("install dependencies", "done") in statuses
    assert ("start workbench", "done") in statuses
    assert ("tunnel", "done") in statuses
    assert tunnels.started == ["root_1.2.3.4_23"]

    # Password was used once via askpass env, never stored in state or argv.
    secret_log = tmp / "secret.log"
    assert secret_log.read_text(encoding="utf-8").strip() == "S3cret-Passw0rd"
    state_path = instance_file(home, "root_1.2.3.4_23")
    state_text = state_path.read_text(encoding="utf-8")
    assert "S3cret-Passw0rd" not in state_text
    assert "password" not in state_text.lower()
    for argv in _ssh_calls(tmp):
        assert "S3cret-Passw0rd" not in " ".join(argv)
        assert "StrictHostKeyChecking=accept-new" in argv
        assert "StrictHostKeyChecking=no" not in argv
    for argv in _rsync_calls(tmp):
        assert "S3cret-Passw0rd" not in " ".join(argv)

    state = json.loads(state_text)
    assert state["data_disk"] == "/cloud"
    assert state["workspace_dir"] == "/cloud/orbit-rw/workspace"
    assert state["remote_port"] == 8090
    assert state["local_port"] == 8190

    uploads = [argv for argv in _rsync_calls(tmp) if argv[-2].startswith("/")]
    assert len(uploads) == 1
    upload = uploads[0]
    assert "-s" in upload and "--delete" in upload
    assert "--exclude=.env" in upload
    assert "--exclude=*.db" in upload
    assert "--exclude=.claude/" in upload
    assert "--exclude=.claude/" in upload and "--exclude=*.db-shm" in upload
    rsh = upload[upload.index("-e") + 1]
    assert "StrictHostKeyChecking=accept-new" in rsh
    assert "StrictHostKeyChecking=no" not in rsh

    ssh_calls = _ssh_calls(tmp)
    start_commands = [argv[-1] for argv in ssh_calls if "uvicorn orbit_backend.main:app" in argv[-1]]
    assert len(start_commands) == 1
    assert "--host 127.0.0.1" in start_commands[0]
    assert "0.0.0.0" not in start_commands[0]
    assert "ORBIT_HOST=127.0.0.1" in start_commands[0]
    assert "ORBIT_FRONTEND_DIR=/cloud/orbit-rw/code/frontend/dist" in start_commands[0]
    install_commands = [argv[-1] for argv in ssh_calls if "uv sync" in argv[-1]]
    assert len(install_commands) == 1
    assert "UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple" in install_commands[0]
    assert "--frozen" in install_commands[0]

    # Second up: key already works, workbench running -> no upload/install/start.
    ssh_before = len(_ssh_calls(tmp))
    rsync_before = len(_rsync_calls(tmp))
    rc2, steps2 = _run_up(fake_env, tunnels=tunnels)
    assert rc2 == 0, steps2
    statuses2 = {(step, status) for status, step, _ in steps2}
    assert ("ssh key", "skip") in statuses2
    assert ("upload code + frontend", "skip") in statuses2
    assert ("install dependencies", "skip") in statuses2
    assert ("start workbench", "skip") in statuses2
    assert ("tunnel", "skip") in statuses2
    assert len(_rsync_calls(tmp)) == rsync_before
    new_ssh = _ssh_calls(tmp)[ssh_before:]
    assert not any("uvicorn orbit_backend.main:app" in argv[-1] for argv in new_ssh)
    assert not any("uv sync" in argv[-1] for argv in new_ssh)


def test_up_rejects_old_driver(fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_GPU", "NVIDIA RTX 4090, 550.54.15, 24564 MiB")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    assert any(status == "fail" and step == "check gpu" and "older than" in detail for status, step, detail in steps)
    assert not _rsync_calls(fake_env["tmp"])


def test_up_rejects_missing_nvidia_smi(fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_GPU_RC", "127")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    assert any(status == "fail" and step == "check gpu" for status, step, _ in steps)


def test_up_requires_data_disk(fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_DISK", "/not-mounted")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    assert any(status == "fail" and step == "check disk" and "data disk" in detail for status, step, detail in steps)


def test_up_rejects_small_data_disk(fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_AVAIL_KB", str(5 * 1024 * 1024))
    rc, steps = _run_up(fake_env)
    assert rc == 1
    assert any(status == "fail" and step == "check disk" and "too small" in detail for status, step, detail in steps)


def test_up_requires_built_frontend(fake_env: dict[str, Path]) -> None:
    repo = _make_repo(fake_env["tmp"], with_dist=False)
    rc, steps = _run_up(fake_env, repo_root=repo)
    assert rc == 1
    assert any(status == "fail" and "npm run build" in detail for status, _, detail in steps)
    assert not _rsync_calls(fake_env["tmp"])


def test_status_reports_training_disk_and_unpulled_results(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    tunnels = FakeTunnels()
    rc, _ = _run_up(fake_env, tunnels=tunnels)
    assert rc == 0
    home = tmp / "cloud-home"
    (fake_env["state"] / "summary.json").write_text(
        json.dumps(
            {
                "exists": True,
                "runs": {"running": 1, "completed": 2},
                "latest": ["run_1", "train", "running", "2026-12-29T00:00:00"],
                "checkpoints": 4,
            }
        ),
        encoding="utf-8",
    )
    steps, reporter = _collect()
    assert ops.cmd_status(home=home, runner=Runner(), reporter=reporter, tunnels=tunnels) == 0
    text = "\n".join(f"{status}|{step}|{detail}" for status, step, detail in steps)
    assert "running on remote 127.0.0.1:8090" in text
    assert "running" in text and "checkpoints 4" in text
    assert "GiB free" in text
    assert "unpulled results: yes (never pulled)" in text
    assert "day 7" in text and "compshare.cn" in text
    assert "tunnel|running" in text


def test_pull_copies_to_new_dir_and_never_overwrites(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    ws = fake_env["remote"] / "cloud" / "orbit-rw" / "workspace"
    (ws / "artifacts").mkdir(parents=True, exist_ok=True)
    (ws / "orbit.db").write_bytes(b"sqlite-bytes")
    (ws / "artifacts" / "ckpt.bin").write_bytes(b"weights")

    dest = tmp / "pull-out"
    steps, reporter = _collect()
    rc = ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter)
    assert rc == 0, steps
    assert (dest / "workspace" / "orbit.db").read_bytes() == b"sqlite-bytes"
    assert (dest / "workspace" / "artifacts" / "ckpt.bin").read_bytes() == b"weights"
    info = json.loads((dest / "pull-info.json").read_text(encoding="utf-8"))
    assert info["fingerprint"] == "fp-default"
    state = load_current(home)
    assert state.last_pull is not None and state.last_pull["local_dir"] == str(dest.resolve())
    assert (fake_env["state"] / "checkpoint.log").exists()

    pull_rsync = [argv for argv in _rsync_calls(tmp) if argv[-2].startswith("root@1.2.3.4:")][-1]
    assert "-s" in pull_rsync
    assert "--delete" not in pull_rsync

    steps2, reporter2 = _collect()
    rc2 = ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter2)
    assert rc2 == 1
    assert any("already exists" in detail for _, _, detail in steps2)
    assert (dest / "workspace" / "orbit.db").read_bytes() == b"sqlite-bytes"

    # Status now reports no unpulled results.
    status_steps, status_reporter = _collect()
    ops.cmd_status(home=home, runner=Runner(), reporter=status_reporter, tunnels=FakeTunnels())
    assert any("no unpulled results" in detail for _, _, detail in status_steps)


def test_pull_refuses_local_workspace_destination(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    local_ws = tmp / "local-workspace"
    monkeypatch.setenv("ORBIT_WORKSPACE", str(local_ws))
    steps, reporter = _collect()
    rc = ops.cmd_pull(dest=local_ws / "pulled", home=tmp / "cloud-home", runner=Runner(), reporter=reporter)
    assert rc == 1
    assert any("refusing to pull into the local workspace" in detail for _, _, detail in steps)


def test_down_pulls_then_requires_confirmation_then_shuts_down(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    tunnels = FakeTunnels()
    rc, _ = _run_up(fake_env, tunnels=tunnels)
    assert rc == 0
    home = tmp / "cloud-home"
    ws = fake_env["remote"] / "cloud" / "orbit-rw" / "workspace"
    (ws / "artifacts").mkdir(parents=True, exist_ok=True)
    (ws / "orbit.db").write_bytes(b"sqlite")

    # Answering "no" pulls results but does not shut down or stop the tunnel.
    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=home,
        runner=Runner(),
        reporter=reporter,
        confirm=lambda _prompt: "no",
        tunnels=tunnels,
    )
    assert rc == 1
    assert any(status == "skip" and step == "confirm" for status, step, _ in steps)
    assert not (fake_env["state"] / "shutdown").exists()
    assert tunnels.stopped == []
    assert load_current(home).last_pull is not None

    # Now results are pulled; confirming shuts down, keeps last_pull and stops tunnel.
    steps2, reporter2 = _collect()
    rc2 = ops.cmd_down(
        home=home,
        runner=Runner(),
        reporter=reporter2,
        confirm=lambda _prompt: "yes",
        tunnels=tunnels,
    )
    assert rc2 == 0, steps2
    assert any(step == "shutdown" and status == "done" for status, step, _ in steps2)
    assert (fake_env["state"] / "shutdown").exists()
    assert tunnels.stopped == ["root_1.2.3.4_23"]
    final = load_current(home)
    assert final.last_pull is not None
    assert final.last_shutdown is not None


def test_down_refuses_shutdown_when_pull_fails(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    monkeypatch.setenv("FAKE_RSYNC_FAIL", "1")
    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=tmp / "cloud-home",
        runner=Runner(),
        reporter=reporter,
        confirm=lambda _prompt: "yes",
        yes=True,
        tunnels=FakeTunnels(),
    )
    assert rc == 1
    assert not (fake_env["state"] / "shutdown").exists()
    assert any("refusing to shut down" in detail for _, _, detail in steps)


def test_cli_parser_rejects_bad_port_and_has_commands() -> None:
    from orbit_backend.cloud.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["up", "ssh -p 23 root@1.2.3.4", "--local-port", "8191"])
    assert args.command == "up" and args.local_port == 8191
    with pytest.raises(SystemExit):
        parser.parse_args(["up", "ssh -p 23 root@1.2.3.4", "--local-port", "99999"])
    assert parser.parse_args(["status"]).command == "status"
    assert parser.parse_args(["pull", "--dest", "/tmp/x"]).command == "pull"
    assert parser.parse_args(["down", "--yes"]).yes is True
