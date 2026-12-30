"""Integration tests for orbit-cloud up/status/pull/down with fake ssh and rsync."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import stat
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.cloud import ops
from orbit_backend.cloud.ssh import Runner
from orbit_backend.cloud.state import instance_file, load_current

FAKE_SSH = textwrap.dedent(
    r'''
    #!/usr/bin/env python3
    import json, os, re, shlex, subprocess, sys

    argv = sys.argv[1:]
    with open(os.environ["FAKE_SSH_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")

    state_dir = os.environ["FAKE_SSH_STATE"]
    remote_root = os.environ["FAKE_REMOTE_ROOT"]
    os.makedirs(state_dir, exist_ok=True)

    def mapped(path):
        return os.path.join(remote_root, path.lstrip("/"))

    def state_path(name):
        return os.path.join(state_dir, name)

    batch = "BatchMode=yes" in argv
    command = argv[-1] if argv else ""
    try:
        decoded = " ".join(shlex.split(command))
    except ValueError:
        decoded = command

    if not batch:
        with open(os.environ["FAKE_SSH_ENV_LOG"], "w", encoding="utf-8") as handle:
            json.dump(dict(os.environ), handle)
        askpass = os.environ.get("SSH_ASKPASS")
        pw = ""
        if askpass:
            proc = subprocess.run([askpass], capture_output=True, text=True, env=dict(os.environ))
            pw = proc.stdout.rstrip("\n")
        with open(os.environ["FAKE_SSH_SECRET_LOG"], "a", encoding="utf-8") as handle:
            handle.write(pw + "\n")
        if "authorized_keys" in command and pw:
            expected = os.environ.get("FAKE_EXPECT_PASSWORD")
            if expected and pw != expected:
                sys.exit(1)
            open(state_path("key_ok"), "w", encoding="utf-8").write("1")
            sys.exit(0)
        sys.exit(1)

    if not os.path.exists(state_path("key_ok")):
        sys.exit(255)
    if os.environ.get("FAKE_SSH_DOWN") == "1":
        sys.stderr.write("ssh: connect to host: Connection timed out\n")
        sys.exit(255)
    if os.path.exists(state_path("shutdown_dropped")):
        sys.stderr.write("ssh: connection closed by remote host\n")
        sys.exit(255)
    if os.path.exists(state_path("host_key_changed")) and command == "true":
        sys.stderr.write("REMOTE HOST IDENTIFICATION HAS CHANGED!\nHost key verification failed.\n")
        sys.exit(255)
    if command == "true":
        sys.exit(0)
    if "ORBIT_TOOLS_MISSING" in command:
        missing = os.environ.get("FAKE_MISSING_TOOLS", "")
        if os.path.exists(state_path("tools_installed")):
            missing = ""
        nvidia = os.environ.get("FAKE_NVIDIA_EGL", "present")
        if nvidia == "missing" and os.path.exists(state_path("vendor_written")):
            nvidia = "present"
        print("ORBIT_TOOLS_MISSING:" + (" " + missing if missing else ""))
        print("ORBIT_APT_GET:" + os.environ.get("FAKE_APT_GET", "yes"))
        print("ORBIT_UID:" + os.environ.get("FAKE_UID", "0"))
        print("ORBIT_NVIDIA_EGL:" + nvidia)
        sys.exit(0)
    if "ORBIT_NVIDIA_EGL_WRITTEN" in command:
        if os.environ.get("FAKE_NOT_ROOT") == "1":
            print("ORBIT_NOT_ROOT")
            sys.exit(126)
        with open(state_path("vendor_log"), "a", encoding="utf-8") as handle:
            handle.write(command + "\n")
        open(state_path("vendor_written"), "w", encoding="utf-8").write("1")
        print("ORBIT_NVIDIA_EGL_WRITTEN")
        sys.exit(0)
    if "ORBIT_MUJOCO_IMPORT_OK" in command:
        if not os.path.exists(state_path("venv_installed")) and not os.path.exists(state_path("mujoco_preinstalled")):
            sys.stderr.write("ModuleNotFoundError: No module named 'mujoco'\n")
            sys.exit(1)
        if os.environ.get("FAKE_MUJOCO_IMPORT_FAIL") == "1":
            sys.stderr.write("ImportError: libGL.so.1: cannot open shared object file: No such file or directory\n")
            sys.exit(1)
        print("ORBIT_MUJOCO_IMPORT_OK 3.2.0")
        if "ORBIT_EGL_CONTEXT_OK" in command:
            if os.environ.get("FAKE_EGL_CONTEXT_FAIL") == "1":
                sys.stderr.write("ImportError: Cannot initialize a EGL device display.\n")
                sys.exit(1)
            print("ORBIT_EGL_CONTEXT_OK")
        sys.exit(0)
    if "apt-get install" in command:
        if os.environ.get("FAKE_APT_MISSING") == "1":
            print("ORBIT_APT_MISSING")
            sys.exit(127)
        if os.environ.get("FAKE_NOT_ROOT") == "1":
            print("ORBIT_NOT_ROOT")
            sys.exit(126)
        if os.environ.get("FAKE_APT_INSTALL_FAIL") == "1":
            sys.stderr.write("E: Unable to locate package libegl1\n")
            sys.exit(100)
        with open(state_path("apt_log"), "a", encoding="utf-8") as handle:
            handle.write(command + "\n")
        open(state_path("tools_installed"), "w", encoding="utf-8").write("1")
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
    if command.startswith("rm -f "):
        for path in shlex.split(command)[2:]:
            try:
                os.remove(mapped(path))
            except OSError:
                pass
        sys.exit(0)
    if "deps.marker" in command and command.startswith("cat "):
        path = mapped(shlex.split(command)[1])
        if os.path.exists(path):
            sys.stdout.write(open(path, encoding="utf-8").read())
        sys.exit(0)
    if "ORBIT_DEPS_OK" in command:
        match = re.search(r"(/cloud/[^\s'\"]*deps\.marker)", command)
        marker_path = match.group(1) if match else None
        healthy = (
            marker_path is not None
            and os.path.exists(mapped(marker_path))
            and os.path.exists(state_path("venv_installed"))
            and (
                os.environ.get("FAKE_VENV_BROKEN") != "1"
                or os.path.exists(state_path("venv_repaired"))
            )
        )
        if healthy:
            print("ORBIT_DEPS_OK")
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
        open(state_path("venv_installed"), "w", encoding="utf-8").write("1")
        open(state_path("venv_repaired"), "w", encoding="utf-8").write("1")
        sys.exit(0)
    if "ORBIT_HEALTH_OK" in command:
        if os.environ.get("FAKE_SSH_HEALTH_DOWN") == "1":
            sys.stderr.write("ssh: connection reset by peer\n")
            sys.exit(255)
        if os.environ.get("FAKE_BACKEND_PY_MISSING") == "1" and not os.path.exists(state_path("venv_installed")):
            sys.exit(127)
        match = re.search(r"http://127\.0\.0\.1:(\d+)/health", command)
        port = match.group(1) if match else ""
        started = state_path("started")
        started_port = state_path("started_port")
        if (
            os.path.exists(started)
            and os.path.exists(started_port)
            and open(started_port, encoding="utf-8").read().strip() == port
        ):
            print("ORBIT_HEALTH_OK")
        sys.exit(0)
    if "ORBIT_BACKEND_STOPPED" in command:
        if os.environ.get("FAKE_STOP_FAIL"):
            sys.exit(1)
        os.unlink(state_path("started"))
        print("ORBIT_BACKEND_STOPPED")
        sys.exit(0)
    if "uvicorn orbit_backend.main:app" in command:
        assert "GIT_PYTHON_REFRESH=quiet" in command
        open(state_path("started"), "w", encoding="utf-8").write("1")
        match = re.search(r"--port (\d+)", command)
        if match:
            open(state_path("started_port"), "w", encoding="utf-8").write(match.group(1))
        match = re.search(r"echo \$\! > ('[^']+'|\S+)", command)
        if match:
            pid_path = mapped(match.group(1).strip("'"))
            os.makedirs(os.path.dirname(pid_path), exist_ok=True)
            with open(pid_path, "w", encoding="utf-8") as handle:
                handle.write("12345\n")
        sys.exit(0)
    if "ORBIT_BACKEND_PID_ALIVE" in command:
        if os.path.exists(state_path("backend_pid_alive")):
            print("ORBIT_BACKEND_PID_ALIVE")
        sys.exit(0)
    if "LOCK_EX" in decoded and "gpu_lock" in decoded and "experiment_runs" not in decoded:
        if os.environ.get("FAKE_NO_PYTHON3") == "1" and not os.path.exists(state_path("venv_installed")):
            print("ORBIT_NO_PYTHON")
            sys.exit(127)
        locks_file = state_path("engine_locks.json")
        if os.path.exists(locks_file):
            print(open(locks_file, encoding="utf-8").read().strip())
        else:
            print(json.dumps({"held": []}))
        sys.exit(0)
    if "/api/v1/runs/" in decoded and "method='POST'" in decoded:
        active_file = state_path("active_runs.json")
        run_ids, remaining = [], []
        if os.path.exists(active_file):
            try:
                for item in json.loads(open(active_file, encoding="utf-8").read()):
                    if item.get("kind", "run") == "run":
                        run_ids.append(item["id"])
                    else:
                        remaining.append(item)
            except Exception:
                pass
        with open(state_path("stop_log.json"), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(run_ids) + "\n")
        if os.environ.get("FAKE_STOP_LEAVES_ACTIVE") == "1":
            remaining = run_ids and [{"id": rid, "status": "running", "kind": "run"} for rid in run_ids] + remaining
        open(active_file, "w", encoding="utf-8").write(json.dumps(remaining))
        print(json.dumps({"stopped": run_ids, "errors": []}))
        sys.exit(0)
    if "SELECT id, status FROM evaluations WHERE status = 'running'" in decoded or "SELECT id, status FROM experiment_runs WHERE status IN" in decoded:
        active_file = state_path("active_runs.json")
        if os.path.exists(active_file):
            active = json.loads(open(active_file, encoding="utf-8").read())
            print(json.dumps({"exists": True, "active": active}))
        else:
            print(json.dumps({"exists": False, "active": []}))
        sys.exit(0)
    if "integrity_check" in decoded and "stable_files" in decoded:
        tokens = [tok[:-1] if tok.endswith(";") else tok for tok in shlex.split(command)]
        script_index = next(i for i, tok in enumerate(tokens) if "stable_files" in tok)
        ws_arg, snap_arg, stability = tokens[script_index + 1:script_index + 4]
        mapped_ws = mapped(ws_arg)
        mapped_snap = "-" if snap_arg == "-" else mapped(snap_arg)
        proc = subprocess.run(
            [sys.executable, "-c", tokens[script_index], mapped_ws, mapped_snap, stability],
            capture_output=True,
            text=True,
        )
        out = proc.stdout
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        if proc.returncode == 0 and snap_arg != "-":
            try:
                parsed = json.loads(out.strip().splitlines()[-1])
                if parsed.get("snapshot_path"):
                    parsed["snapshot_path"] = snap_arg
                out = json.dumps(parsed) + "\n"
            except Exception:
                pass
        sys.stdout.write(out)
        sys.exit(proc.returncode)
    if "protected = " in decoded and "expected = set" in decoded:
        if os.environ.get("FAKE_NO_PYTHON3") == "1" and not os.path.exists(state_path("venv_installed")):
            print("ORBIT_NO_PYTHON")
            sys.exit(127)
        tokens = [tok[:-1] if tok.endswith(";") else tok for tok in shlex.split(command)]
        script_index = next(i for i, tok in enumerate(tokens) if "expected = set" in tok)
        code_arg, manifest_arg = tokens[script_index + 1:script_index + 3]
        proc = subprocess.run(
            [sys.executable, "-c", tokens[script_index], mapped(code_arg), mapped(manifest_arg)],
            capture_output=True,
            text=True,
        )
        if proc.stderr:
            sys.stderr.write(proc.stderr)
        sys.stdout.write(proc.stdout)
        sys.exit(proc.returncode)
    if "experiment_runs GROUP BY" in decoded:
        summary_path = state_path("summary.json")
        if os.path.exists(summary_path):
            print(open(summary_path, encoding="utf-8").read().strip())
        else:
            print(json.dumps({"exists": False}))
        sys.exit(0)
    if command.startswith("tail -n 20"):
        print("fake workbench log line")
        sys.exit(0)
    if "shutdown -h now" in command:
        if os.environ.get("FAKE_NO_SYSTEMD"):
            assert command.index("ORBIT_NO_SYSTEMD") < command.index("shutdown -h now")
            print("ORBIT_NO_SYSTEMD")
            sys.exit(0)
        if os.environ.get("FAKE_SHUTDOWN_MISSING") == "1":
            print("ORBIT_SHUTDOWN_MISSING")
            sys.exit(127)
        if os.environ.get("FAKE_SHUTDOWN_DROPS") == "1":
            if os.environ.get("FAKE_SHUTDOWN_DROPS_AFTER_START") == "1":
                print("ORBIT_SHUTDOWN_STARTED", flush=True)
            if os.environ.get("FAKE_SHUTDOWN_STILL_UP") != "1":
                open(state_path("shutdown_dropped"), "w", encoding="utf-8").write("1")
            sys.stderr.write("Connection to host closed by remote host\n")
            sys.exit(255)
        if os.environ.get("FAKE_SHUTDOWN_FAIL") == "1":
            print("ORBIT_SHUTDOWN_STARTED")
            print("ORBIT_SHUTDOWN_EXIT:1")
            sys.exit(1)
        open(state_path("shutdown"), "w", encoding="utf-8").write("1")
        print("ORBIT_SHUTDOWN_STARTED")
        print("ORBIT_SHUTDOWN_EXIT:0")
        sys.exit(0)
    sys.exit(0)
    '''
).lstrip()

FAKE_KEYSCAN = textwrap.dedent(
    r'''
    #!/usr/bin/env python3
    import base64, json, os, sys

    argv = sys.argv[1:]
    with open(os.environ["FAKE_KEYSCAN_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")
    port = "22"
    if "-p" in argv:
        port = argv[argv.index("-p") + 1]
    host = argv[-1]
    blob = base64.b64encode(b"fake-compshare-host-key").decode()
    entry = host if port == "22" else f"[{host}]:{port}"
    print(f"{entry} ssh-ed25519 {blob}")
    '''
).lstrip()

FAKE_RSYNC = textwrap.dedent(
    r'''
    #!/usr/bin/env python3
    import fnmatch, json, os, shutil, sys

    argv = sys.argv[1:]
    with open(os.environ["FAKE_RSYNC_LOG"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(argv) + "\n")
    if os.environ.get("FAKE_RSYNC_FAIL") == "1":
        sys.stderr.write("simulated rsync failure\n")
        sys.exit(23)
    excludes, files_from = [], None
    for arg in argv:
        if arg.startswith("--exclude="):
            excludes.append(arg.split("=", 1)[1])
        elif arg.startswith("--files-from="):
            files_from = arg.split("=", 1)[1]
    source, destination = argv[-2], argv[-1]
    root = os.environ["FAKE_REMOTE_ROOT"]

    def mapped(path):
        return os.path.join(root, path.lstrip("/"))

    def excluded(rel):
        for pat in excludes:
            if pat.startswith("/"):
                p = pat[1:]
                if rel == p or rel.startswith(p.rstrip("/") + "/") or fnmatch.fnmatch(rel, p):
                    return True
            else:
                if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(os.path.basename(rel), pat):
                    return True
        return False

    if files_from:
        if os.environ.get("FAKE_UPLOAD_DROP") == "1":
            sys.exit(0)
        entries = [e.decode("utf-8") for e in open(files_from, "rb").read().split(b"\x00") if e]
        remote_path = destination.split(":", 1)[1]
        dest_root = mapped(remote_path)
        for rel in entries:
            src = os.path.join(source, rel)
            if not os.path.isfile(src):
                continue
            dst = os.path.join(dest_root, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
        sys.exit(0)
    if ":" in destination and ":" not in source and os.path.isfile(source):
        remote_path = destination.split(":", 1)[1]
        dest_file = mapped(remote_path)
        os.makedirs(os.path.dirname(dest_file), exist_ok=True)
        shutil.copy2(source, dest_file)
        sys.exit(0)
    if ":" in source:
        remote_path = source.split(":", 1)[1]
        src = mapped(remote_path.rstrip("/"))
        if os.path.isfile(src):
            os.makedirs(os.path.dirname(destination.rstrip("/")), exist_ok=True)
            shutil.copy2(src, destination)
            sys.exit(0)
        if os.path.isdir(src):
            for dirpath, dirnames, filenames in os.walk(src):
                dirnames.sort()
                filenames.sort()
                for name in filenames:
                    full = os.path.join(dirpath, name)
                    rel = os.path.relpath(full, src).replace(os.sep, "/")
                    if excluded(rel):
                        continue
                    if os.environ.get("FAKE_RSYNC_DROP_ARTIFACTS") == "1" and rel.startswith("artifacts/"):
                        continue
                    dst = os.path.join(destination, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(full, dst)
        else:
            os.makedirs(destination, exist_ok=True)
        if os.environ.get("FAKE_RSYNC_TRUNCATE_ARTIFACT") == "1":
            for dirpath, _dirnames, filenames in os.walk(os.path.join(destination, "artifacts")):
                for name in filenames:
                    if name.endswith(".bin"):
                        target = os.path.join(dirpath, name)
                        data = open(target, "rb").read()
                        open(target, "wb").write(data[: max(1, len(data) // 2)])
                        break
        if os.environ.get("FAKE_PULL_CHANGE_DURING") == "1":
            extra_dir = os.path.join(src, "artifacts", "run")
            os.makedirs(extra_dir, exist_ok=True)
            extra = os.path.join(extra_dir, "after.bin")
            with open(extra, "wb") as handle:
                handle.write(b"changed-during-pull")
            os.utime(extra, (1700000000, 1700000000))
        sys.exit(0)
    sys.exit(0)
    '''
).lstrip()


class FakeTunnels:
    def __init__(self) -> None:
        self.started: list[tuple[str, int, int]] = []
        self.stopped: list[tuple[str, int, int]] = []
        self.running: dict[str, tuple[int, int]] = {}

    def start(self, state: Any) -> tuple[str, str]:
        self.started.append((state.instance_id, state.local_port, state.remote_port))
        current = self.running.get(state.instance_id)
        if current == (state.local_port, state.remote_port):
            return "skip", f"tunnel already running on http://localhost:{state.local_port}/"
        self.running[state.instance_id] = (state.local_port, state.remote_port)
        return "done", f"http://localhost:{state.local_port}/ (tunnel pid 999)"

    def stop(self, state: Any) -> tuple[str, str]:
        self.stopped.append((state.instance_id, state.local_port, state.remote_port))
        self.running.pop(state.instance_id, None)
        return "done", "stopped tunnel (pid 999)"

    def running_pid(self, state: Any) -> int | None:
        return 999 if state.instance_id in self.running else None


@pytest.fixture
def fake_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, content in (("ssh", FAKE_SSH), ("ssh-keyscan", FAKE_KEYSCAN), ("rsync", FAKE_RSYNC)):
        path = bin_dir / name
        path.write_text(content, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    state = tmp_path / "fake-ssh-state"
    remote = tmp_path / "fake-remote"
    state.mkdir()
    remote.mkdir()
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    monkeypatch.setenv("ORBIT_WORKSPACE", str(tmp_path / "local-workspace"))
    monkeypatch.setenv("FAKE_SSH_LOG", str(tmp_path / "ssh.log"))
    monkeypatch.setenv("FAKE_SSH_ENV_LOG", str(tmp_path / "ssh-env.json"))
    monkeypatch.setenv("FAKE_SSH_SECRET_LOG", str(tmp_path / "secret.log"))
    monkeypatch.setenv("FAKE_SSH_STATE", str(state))
    monkeypatch.setenv("FAKE_REMOTE_ROOT", str(remote))
    monkeypatch.setenv("FAKE_RSYNC_LOG", str(tmp_path / "rsync.log"))
    monkeypatch.setenv("FAKE_KEYSCAN_LOG", str(tmp_path / "keyscan.log"))
    for name in (
        "FAKE_RSYNC_FAIL",
        "FAKE_RSYNC_DROP_ARTIFACTS",
        "FAKE_PULL_CHANGE_DURING",
        "FAKE_GPU_RC",
        "FAKE_GPU",
        "FAKE_DISK",
        "FAKE_AVAIL_KB",
        "FAKE_SSH_DOWN",
        "FAKE_SSH_HEALTH_DOWN",
        "FAKE_SHUTDOWN_MISSING",
        "FAKE_SHUTDOWN_FAIL",
        "FAKE_STOP_LEAVES_ACTIVE",
        "FAKE_EXPECT_PASSWORD",
        "FAKE_UPLOAD_DROP",
        "FAKE_SHUTDOWN_DROPS",
        "FAKE_SHUTDOWN_DROPS_AFTER_START",
        "FAKE_SHUTDOWN_STILL_UP",
        "FAKE_BACKEND_PY_MISSING",
        "FAKE_NO_PYTHON3",
        "FAKE_RSYNC_TRUNCATE_ARTIFACT",
        "FAKE_VENV_BROKEN",
        "FAKE_MISSING_TOOLS",
        "FAKE_APT_GET",
        "FAKE_UID",
        "FAKE_APT_MISSING",
        "FAKE_NOT_ROOT",
        "FAKE_APT_INSTALL_FAIL",
        "FAKE_NVIDIA_EGL",
        "FAKE_MUJOCO_IMPORT_FAIL",
        "FAKE_EGL_CONTEXT_FAIL",
    ):
        monkeypatch.delenv(name, raising=False)
    return {"bin": bin_dir, "state": state, "remote": remote, "tmp": tmp_path}


def _make_repo(tmp_path: Path, *, with_dist: bool = True, git: bool = True) -> Path:
    repo = tmp_path / "repo"
    files = {
        "backend/pyproject.toml": "[project]\nname='orbit-backend'\n",
        "backend/uv.lock": "version = 1\n",
        "engine-mjlab/pyproject.toml": "[project]\nname='orbit-engine-mjlab'\n",
        "engine-mjlab/uv.lock": "version = 1\n",
        "README.md": "repo\n",
        "extra.txt": "extra\n",
    }
    for rel, content in files.items():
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
    (repo / "untracked.txt").write_text("not tracked\n", encoding="utf-8")
    if git:
        subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(repo), "add", *files.keys()], check=True)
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


def _run_up(
    fake_env: dict[str, Path],
    *,
    password: str = "S3cret-Passw0rd",
    local_port: int = 8190,
    remote_port: int = 8090,
    confirm_host_key: Any = None,
    **overrides: Any,
) -> tuple[int, list[tuple[str, str, str]]]:
    tmp = fake_env["tmp"]
    repo = overrides.pop("repo_root", None) or _make_repo(tmp)
    steps, reporter = _collect()
    tunnels = overrides.pop("tunnels", None) or FakeTunnels()
    password_calls: list[str] = overrides.pop("password_calls", [])

    def default_confirm(_target: Any, fingerprints: list[tuple[str, str]]) -> bool:
        return True

    rc = ops.cmd_up(
        "ssh -p 23 root@1.2.3.4",
        home=tmp / "cloud-home",
        runner=Runner(),
        reporter=reporter,
        password_provider=lambda prompt: (password_calls.append(prompt), password)[1],
        confirm_host_key=confirm_host_key if confirm_host_key is not None else default_confirm,
        repo_root=repo,
        ssh_dir=tmp / "ssh",
        local_port=local_port,
        remote_port=remote_port,
        tunnels=tunnels,
        sleep=lambda _seconds: None,
        health_attempts=2,
        health_delay=0.0,
        **overrides,
    )
    return rc, steps


def _remote_workspace(fake_env: dict[str, Path]) -> Path:
    return fake_env["remote"] / "cloud" / "orbit-rw" / "workspace"


def _populate_workspace(fake_env: dict[str, Path], *, with_unstable: bool = False) -> Path:
    ws = _remote_workspace(fake_env)
    (ws / "artifacts" / "run").mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(ws / "orbit.db"))
    con.execute("CREATE TABLE IF NOT EXISTS t (v INTEGER)")
    con.execute("INSERT INTO t VALUES (42)")
    con.commit()
    con.close()
    ckpt = ws / "artifacts" / "run" / "ckpt.bin"
    ckpt.write_bytes(b"weights-data")
    os.utime(ckpt, (1700000000, 1700000000))
    (ws / "orbit.db-wal").write_bytes(b"wal-should-not-be-copied")
    (ws / "orbit.db-shm").write_bytes(b"shm-should-not-be-copied")
    (ws / "artifacts" / "run" / ".orbit-temp123.tmp").write_bytes(b"temp")
    if with_unstable:
        fresh = ws / "artifacts" / "run" / "partial.bin"
        fresh.write_bytes(b"still-writing")
    return ws


def test_up_full_deploy_then_rerun_is_idempotent(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    home = tmp / "cloud-home"
    tunnels = FakeTunnels()
    confirmations: list[list[tuple[str, str]]] = []

    def confirm(_target: Any, fps: list[tuple[str, str]]) -> bool:
        confirmations.append(list(fps))
        return True

    rc, steps = _run_up(fake_env, tunnels=tunnels, confirm_host_key=confirm)
    assert rc == 0, steps
    statuses = {(step, status) for status, step, _ in steps}
    assert ("ssh key", "done") in statuses
    assert ("check gpu", "done") in statuses
    assert ("check disk", "done") in statuses
    assert ("upload code + frontend", "done") in statuses
    assert ("install dependencies", "done") in statuses
    assert ("start workbench", "done") in statuses
    assert ("tunnel", "done") in statuses
    assert tunnels.started == [("root_1.2.3.4_23", 8190, 8090)]

    # Host key pinned in orbit-cloud-owned known_hosts with confirmed SHA256 fingerprint.
    expected_fp = "SHA256:" + base64.b64encode(
        hashlib.sha256(b"fake-compshare-host-key").digest()
    ).decode().rstrip("=")
    assert confirmations == [[("ssh-ed25519", expected_fp)]]
    known_hosts = home / "known_hosts"
    known_content = known_hosts.read_text(encoding="utf-8")
    assert known_content.startswith("[1.2.3.4]:23 ssh-ed25519 ")
    assert stat.S_IMODE(known_hosts.stat().st_mode) == 0o600
    keyscan_log = tmp / "keyscan.log"
    assert len(keyscan_log.read_text(encoding="utf-8").splitlines()) == 1

    # Password reached askpass only: not in ssh env, argv, state, or logs.
    ssh_env = json.loads((tmp / "ssh-env.json").read_text(encoding="utf-8"))
    assert all("S3cret-Passw0rd" not in str(value) for value in ssh_env.values())
    assert "ORBIT_CLOUD_SSH_PASSWORD" not in ssh_env
    assert (tmp / "secret.log").read_text(encoding="utf-8").strip() == "S3cret-Passw0rd"
    state_path = instance_file(home, "root_1.2.3.4_23")
    state_text = state_path.read_text(encoding="utf-8")
    assert "S3cret-Passw0rd" not in state_text
    for argv in _ssh_calls(tmp):
        assert "S3cret-Passw0rd" not in " ".join(argv)
        assert "StrictHostKeyChecking=yes" in argv
        assert not any("StrictHostKeyChecking=no" in arg for arg in argv)
        assert f"UserKnownHostsFile={known_hosts}" in argv
        assert "GlobalKnownHostsFile=/dev/null" in argv
    for argv in _rsync_calls(tmp):
        assert "S3cret-Passw0rd" not in " ".join(argv)

    state = json.loads(state_text)
    assert state["data_disk"] == "/cloud"
    assert state["workspace_dir"] == "/cloud/orbit-rw/workspace"
    assert state["remote_port"] == 8090 and state["local_port"] == 8190
    assert state["known_hosts_path"] == str(known_hosts)

    # Upload used git-tracked files + frontend/dist only.
    uploads = [argv for argv in _rsync_calls(tmp) if any(a.startswith("--files-from=") for a in argv)]
    assert len(uploads) == 1
    upload = uploads[0]
    assert "-s" in upload and "--delete" not in upload
    assert not any(a == "--delete" for a in upload)
    ws_exclude = f"--exclude={tmp / 'local-workspace'}"
    assert ws_exclude in upload
    assert "--exclude=/.venv/" in upload
    rsh = upload[upload.index("-e") + 1]
    assert "StrictHostKeyChecking=yes" in rsh and "StrictHostKeyChecking=no" not in rsh
    code_dir = fake_env["remote"] / "cloud" / "orbit-rw" / "code"
    assert (code_dir / "backend" / "uv.lock").is_file()
    assert (code_dir / "frontend" / "dist" / "index.html").is_file()
    assert not (code_dir / ".env").exists()
    assert not (code_dir / "local.db").exists()
    assert not (code_dir / "untracked.txt").exists()
    assert not (code_dir / ".git").exists()

    ssh_calls = _ssh_calls(tmp)
    start_commands = [argv[-1] for argv in ssh_calls if "uvicorn orbit_backend.main:app" in argv[-1]]
    assert len(start_commands) == 1
    assert "--host 127.0.0.1" in start_commands[0] and "0.0.0.0" not in start_commands[0]
    assert "ORBIT_HOST=127.0.0.1" in start_commands[0]
    assert "ORBIT_FRONTEND_DIR=/cloud/orbit-rw/code/frontend/dist" in start_commands[0]
    install_commands = [argv[-1] for argv in ssh_calls if "uv sync" in argv[-1]]
    assert len(install_commands) == 1
    assert "UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple" in install_commands[0]
    assert "--frozen" in install_commands[0]

    # Second up: key works, host already pinned, workbench running -> no changes.
    ssh_before = len(_ssh_calls(tmp))
    rsync_before = len(_rsync_calls(tmp))
    rc2, steps2 = _run_up(fake_env, tunnels=tunnels, confirm_host_key=confirm)
    assert rc2 == 0, steps2
    statuses2 = {(step, status) for status, step, _ in steps2}
    assert ("ssh key", "skip") in statuses2
    assert ("upload code + frontend", "skip") in statuses2
    assert ("install dependencies", "skip") in statuses2
    assert ("start workbench", "skip") in statuses2
    assert ("tunnel", "skip") in statuses2
    assert len(confirmations) == 1  # host already pinned, no re-prompt
    assert len((tmp / "keyscan.log").read_text(encoding="utf-8").splitlines()) == 1
    assert len(_rsync_calls(tmp)) == rsync_before
    new_ssh = _ssh_calls(tmp)[ssh_before:]
    assert not any("uvicorn orbit_backend.main:app" in argv[-1] for argv in new_ssh)
    assert not any("uv sync" in argv[-1] for argv in new_ssh)


def test_up_rejects_unconfirmed_host_key(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    calls: list[str] = []
    rc, steps = _run_up(
        fake_env, confirm_host_key=lambda _t, _fps: False, password_calls=calls
    )
    assert rc == 1
    assert any(status == "fail" and step == "ssh key" and "not confirmed" in detail for status, step, detail in steps)
    assert calls == []
    assert not (tmp / "secret.log").exists()
    assert not (tmp / "cloud-home" / "known_hosts").exists()
    assert _ssh_calls(tmp) == []


def test_up_host_key_change_refuses_before_password(fake_env: dict[str, Path]) -> None:
    rc, _ = _run_up(fake_env)
    assert rc == 0
    (fake_env["state"] / "host_key_changed").write_text("1", encoding="utf-8")
    password_calls: list[str] = []
    rc2, steps2 = _run_up(fake_env, password_calls=password_calls)
    assert rc2 == 1
    assert any(status == "fail" and "host key verification failed" in detail for status, _step, detail in steps2)
    assert password_calls == []


def test_forget_host_allows_reconfirming_a_changed_key(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    home = tmp / "cloud-home"
    confirmations: list[list[tuple[str, str]]] = []

    def confirm(_target: Any, fps: list[tuple[str, str]]) -> bool:
        confirmations.append(list(fps))
        return True

    rc, _ = _run_up(fake_env, confirm_host_key=confirm)
    assert rc == 0
    (fake_env["state"] / "host_key_changed").write_text("1", encoding="utf-8")
    rc2, _ = _run_up(fake_env, confirm_host_key=confirm)
    assert rc2 == 1
    assert len(confirmations) == 1

    from orbit_backend.cloud import ops

    steps, reporter = _collect()
    rc3 = ops.cmd_forget_host("ssh -p 23 root@1.2.3.4", home=home, reporter=reporter)
    assert rc3 == 0
    assert any(status == "done" and "removed pinned host key" in detail for status, _, detail in steps)
    assert known_hosts_empty(home / "known_hosts")

    (fake_env["state"] / "host_key_changed").unlink(missing_ok=True)
    rc4, steps4 = _run_up(fake_env, confirm_host_key=confirm)
    assert rc4 == 0, steps4
    assert len(confirmations) == 2
    assert (home / "known_hosts").read_text(encoding="utf-8").startswith("[1.2.3.4]:23 ssh-ed25519 ")


def known_hosts_empty(path: Path) -> bool:
    return not path.exists() or path.read_text(encoding="utf-8").strip() == ""


def test_up_reinstalls_when_marker_survives_but_venv_is_broken(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    marker_file = fake_env["remote"] / "cloud" / "orbit-rw" / "run" / "deps.marker"
    assert marker_file.is_file()
    (fake_env["state"] / "started").unlink(missing_ok=True)
    (fake_env["state"] / "started_port").unlink(missing_ok=True)
    (fake_env["state"] / "venv_repaired").unlink(missing_ok=True)
    monkeypatch.setenv("FAKE_VENV_BROKEN", "1")
    uv_before = len([c for c in _ssh_calls(tmp) if "uv sync" in c[-1]])

    rc2, steps2 = _run_up(fake_env)
    assert rc2 == 0, steps2
    uv_after = [c[-1] for c in _ssh_calls(tmp) if "uv sync" in c[-1]]
    assert len(uv_after) == uv_before + 1
    install_cmd = uv_after[-1]
    assert "command -v uv" in install_cmd
    assert "uv python install 3.12" in install_cmd
    assert "rm -rf /cloud/orbit-rw/code/backend/.venv" in install_cmd
    assert "rm -rf /cloud/orbit-rw/code/engine-mjlab/.venv" in install_cmd
    assert any(step == "install dependencies" and status == "done" for status, step, _ in steps2)

    # Once both venvs run again, the surviving marker skips reinstall.
    (fake_env["state"] / "started").unlink(missing_ok=True)
    (fake_env["state"] / "started_port").unlink(missing_ok=True)
    rc3, steps3 = _run_up(fake_env)
    assert rc3 == 0, steps3
    assert any(step == "install dependencies" and status == "skip" for status, step, _ in steps3)
    assert len([c for c in _ssh_calls(tmp) if "uv sync" in c[-1]]) == uv_before + 1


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


def test_up_excludes_resolved_workspace_even_if_tracked(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    repo = _make_repo(tmp)
    workspace = repo / "local-ws"
    workspace.mkdir()
    (workspace / "secret.ckpt").write_bytes(b"local only")
    subprocess.run(["git", "-C", str(repo), "add", "-f", "local-ws/secret.ckpt"], check=True)
    fake_env_ws = workspace
    os.environ["ORBIT_WORKSPACE"] = str(fake_env_ws)
    try:
        rc, steps = _run_up(fake_env, repo_root=repo)
    finally:
        os.environ["ORBIT_WORKSPACE"] = str(tmp / "local-workspace")
    assert rc == 0, steps
    code_dir = fake_env["remote"] / "cloud" / "orbit-rw" / "code"
    assert not (code_dir / "local-ws" / "secret.ckpt").exists()
    latest_upload = [argv for argv in _rsync_calls(tmp) if any(a.startswith("--files-from=") for a in argv)][-1]
    assert f"--exclude={fake_env_ws.resolve()}" in latest_upload
    assert "--exclude=/local-ws/" in latest_upload
    assert f"--exclude={repo.resolve()}" not in latest_upload


def test_up_prunes_deleted_and_renamed_files_but_protects_venvs(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    repo = _make_repo(tmp)
    rc, _ = _run_up(fake_env, repo_root=repo)
    assert rc == 0
    code_dir = fake_env["remote"] / "cloud" / "orbit-rw" / "code"
    venv_file = code_dir / "backend" / ".venv" / "lib" / "keep.txt"
    venv_file.parent.mkdir(parents=True, exist_ok=True)
    venv_file.write_text("venv", encoding="utf-8")
    stale = code_dir / "README.md"
    stale_extra = code_dir / "old_only.py"
    stale_extra.write_text("old", encoding="utf-8")

    # Locally: delete README.md, rename extra.txt -> renamed.txt.
    (repo / "README.md").unlink()
    subprocess.run(["git", "-C", str(repo), "rm", "-q", "README.md"], check=True)
    (repo / "extra.txt").rename(repo / "renamed.txt")
    subprocess.run(["git", "-C", str(repo), "rm", "-q", "extra.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "renamed.txt"], check=True)

    (fake_env["state"] / "started").unlink(missing_ok=True)
    (fake_env["state"] / "started_port").unlink(missing_ok=True)
    rc2, steps2 = _run_up(fake_env, repo_root=repo)
    assert rc2 == 0, steps2
    assert not stale.exists()
    assert not stale_extra.exists()
    assert not (code_dir / "extra.txt").exists()
    assert (code_dir / "renamed.txt").is_file()
    assert venv_file.read_text(encoding="utf-8") == "venv"
    assert any(status == "done" and step == "prune remote code" and "pruned" in detail for status, step, detail in steps2)


def test_up_distinguishes_ssh_failure_from_health_failure(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SSH_HEALTH_DOWN", "1")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    assert any(
        status == "fail" and step == "check workbench" and "ssh connection failed" in detail
        for status, step, detail in steps
    )
    assert not _rsync_calls(fake_env["tmp"])


def test_up_refuses_when_backend_process_alive_but_unhealthy(fake_env: dict[str, Path]) -> None:
    (fake_env["state"] / "backend_pid_alive").write_text("1", encoding="utf-8")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    assert any(
        status == "fail" and step == "check workbench" and "backend process is running" in detail
        for status, step, detail in steps
    )
    assert not _rsync_calls(fake_env["tmp"])


def test_up_starts_backend_over_stale_running_rows(fake_env: dict[str, Path]) -> None:
    # After a crash/reboot the DB still has 'running' rows but no backend is alive.
    (fake_env["state"] / "active_runs.json").write_text(
        json.dumps([
            {"id": "run_a", "status": "running", "kind": "run"},
            {"id": "evl_b", "status": "running", "kind": "evaluation"},
        ]),
        encoding="utf-8",
    )
    rc, steps = _run_up(fake_env)
    assert rc == 0, steps
    assert any(step == "start workbench" and status == "done" for status, step, _ in steps)
    assert any("uvicorn orbit_backend.main:app" in argv[-1] for argv in _ssh_calls(fake_env["tmp"]))
    assert (fake_env["state"] / "started").exists()


def test_up_recovers_with_missing_venv(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_BACKEND_PY_MISSING", "1")
    rc, steps = _run_up(fake_env)
    assert rc == 0, steps
    statuses = {(step, status) for status, step, _ in steps}
    assert ("install dependencies", "done") in statuses
    assert ("start workbench", "done") in statuses


def test_up_handles_changed_local_port_against_existing_tunnel(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    tunnels = FakeTunnels()
    rc, _ = _run_up(fake_env, tunnels=tunnels)
    assert rc == 0
    assert tunnels.started == [("root_1.2.3.4_23", 8190, 8090)]
    rc2, steps2 = _run_up(fake_env, tunnels=tunnels, local_port=8191)
    assert rc2 == 0, steps2
    assert tunnels.stopped == [("root_1.2.3.4_23", 8190, 8090)]
    assert tunnels.started[-1] == ("root_1.2.3.4_23", 8191, 8090)
    assert any("stopped previous tunnel" in detail for _, _, detail in steps2)
    assert load_current(tmp / "cloud-home").local_port == 8191


def test_up_refuses_changed_remote_port_while_backend_running(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    tunnels = FakeTunnels()
    rc, _ = _run_up(fake_env, tunnels=tunnels)
    assert rc == 0
    (fake_env["state"] / "backend_pid_alive").write_text("1", encoding="utf-8")
    rc2, steps2 = _run_up(fake_env, tunnels=tunnels, remote_port=8091)
    assert rc2 == 1
    assert any("backend process is running" in detail for _, _, detail in steps2)
    assert tunnels.stopped == []
    assert load_current(tmp / "cloud-home").remote_port == 8090


def test_up_changes_ports_safely_when_backend_is_not_running(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    tunnels = FakeTunnels()
    rc, _ = _run_up(fake_env, tunnels=tunnels)
    assert rc == 0
    # Simulate the instance having been restarted: no backend running, no active runs.
    (fake_env["state"] / "started").unlink(missing_ok=True)
    (fake_env["state"] / "started_port").unlink(missing_ok=True)
    rc2, steps2 = _run_up(fake_env, tunnels=tunnels, local_port=8191, remote_port=8091)
    assert rc2 == 0, steps2
    assert tunnels.stopped == [("root_1.2.3.4_23", 8190, 8090)]
    assert tunnels.started[-1] == ("root_1.2.3.4_23", 8191, 8091)
    state = load_current(tmp / "cloud-home")
    assert (state.local_port, state.remote_port) == (8191, 8091)
    start_commands = [
        argv[-1] for argv in _ssh_calls(tmp) if "uvicorn orbit_backend.main:app" in argv[-1]
    ]
    assert "--port 8091" in start_commands[-1]
    # All ssh calls verify host keys against the orbit-cloud known_hosts file.
    known_hosts = tmp / "cloud-home" / "known_hosts"
    for argv in _ssh_calls(tmp):
        assert "StrictHostKeyChecking=yes" in argv
        assert f"UserKnownHostsFile={known_hosts}" in argv
        assert "GlobalKnownHostsFile=/dev/null" in argv


def test_status_reports_training_disk_and_unpulled_results(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    tunnels = FakeTunnels()
    rc, _ = _run_up(fake_env, tunnels=tunnels)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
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


def test_pull_snapshots_db_verifies_and_never_copies_wal_or_temp(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)

    dest = tmp / "pull-out"
    steps, reporter = _collect()
    rc = ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter)
    assert rc == 0, steps
    assert (dest / "workspace" / "orbit.db").is_file()
    assert (dest / "workspace" / "artifacts" / "run" / "ckpt.bin").read_bytes() == b"weights-data"
    assert not (dest / "workspace" / "orbit.db-wal").exists()
    assert not (dest / "workspace" / "orbit.db-shm").exists()
    assert (dest / "workspace" / "artifacts" / "run" / ".orbit-temp123.tmp").exists()
    con = sqlite3.connect(str(dest / "workspace" / "orbit.db"))
    assert con.execute("SELECT v FROM t").fetchone() == (42,)
    con.close()
    info = json.loads((dest / "pull-info.json").read_text(encoding="utf-8"))
    assert info["fingerprint"]
    assert info["unstable_excluded"] == []
    state = load_current(home)
    assert state.last_pull is not None
    assert state.last_pull["local_dir"] == str(dest.resolve())
    assert state.last_pull["fingerprint"] == info["fingerprint"]

    pull_calls = [argv for argv in _rsync_calls(tmp) if argv[-2].startswith("root@1.2.3.4:/cloud/orbit-rw/workspace")]
    assert len(pull_calls) == 1
    pull_argv = pull_calls[0]
    assert "-s" in pull_argv and "--delete" not in pull_argv
    for pattern in ("--exclude=/orbit.db", "--exclude=/orbit.db-wal", "--exclude=/orbit.db-shm"):
        assert pattern in pull_argv
    assert "--exclude=.orbit-*.tmp" not in pull_argv
    snapshot_calls = [argv for argv in _rsync_calls(tmp) if argv[-2].endswith(".db")]
    assert len(snapshot_calls) == 1
    assert snapshot_calls[0][-1].endswith("/workspace/orbit.db")
    known_hosts = home / "known_hosts"
    for argv in _ssh_calls(tmp):
        assert "StrictHostKeyChecking=yes" in argv
        assert f"UserKnownHostsFile={known_hosts}" in argv
    # Remote snapshot cleaned up after pull.
    snaps = list((fake_env["remote"] / "cloud" / "orbit-rw" / "run").rglob("*.db"))
    assert snaps == []

    # Pull followed by status must not say unpulled.
    status_steps, status_reporter = _collect()
    ops.cmd_status(home=home, runner=Runner(), reporter=status_reporter, tunnels=FakeTunnels())
    assert any("no unpulled results" in detail for _, _, detail in status_steps)

    # Next pull refuses to overwrite the existing destination.
    steps2, reporter2 = _collect()
    rc2 = ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter2)
    assert rc2 == 1
    assert any("already exists" in detail for _, _, detail in steps2)


def test_pull_waits_until_unstable_files_stabilize_and_includes_them(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    ws = _populate_workspace(fake_env, with_unstable=True)
    partial = ws / "artifacts" / "run" / "partial.bin"
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        os.utime(partial, (1700000000, 1700000000))

    dest = tmp / "pull-wait"
    steps, reporter = _collect()
    rc = ops.cmd_pull(
        dest=dest,
        home=home,
        runner=Runner(),
        reporter=reporter,
        stability_wait_attempts=3,
        stability_wait_delay=0.25,
        sleep=sleep,
    )
    assert rc == 0, steps
    assert sleeps == [0.25]
    assert (dest / "workspace" / "artifacts" / "run" / "partial.bin").read_bytes() == b"still-writing"
    assert load_current(home).last_pull is not None


def test_pull_fails_loudly_if_files_never_stabilize(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env, with_unstable=True)
    snapshots_before = len(_rsync_calls(tmp))
    dest = tmp / "pull-unstable"
    steps, reporter = _collect()
    rc = ops.cmd_pull(
        dest=dest,
        home=home,
        runner=Runner(),
        reporter=reporter,
        stability_wait_attempts=2,
        stability_wait_delay=0.0,
        sleep=lambda _s: None,
    )
    assert rc == 1
    assert any(status == "fail" and "still being written" in detail for status, _, detail in steps)
    assert not dest.exists()
    assert load_current(home).last_pull is None
    assert len(_rsync_calls(tmp)) == snapshots_before
    snaps = list((fake_env["remote"] / "cloud" / "orbit-rw" / "run").rglob("*.db"))
    assert snaps == []


def test_pull_records_fingerprint_when_remote_changes_during_pull(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
    monkeypatch.setenv("FAKE_PULL_CHANGE_DURING", "1")
    dest = tmp / "pull-changed"
    steps, reporter = _collect()
    rc = ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter)
    assert rc == 0, steps
    assert any(status == "note" and "changed during pull" in detail for status, _, detail in steps)
    info = json.loads((dest / "pull-info.json").read_text(encoding="utf-8"))
    assert info["changed_during_pull"] is True
    # Status compares current remote (now includes after.bin) to recorded fingerprint -> unpulled.
    status_steps, status_reporter = _collect()
    ops.cmd_status(home=home, runner=Runner(), reporter=status_reporter, tunnels=FakeTunnels())
    assert any("unpulled results: yes" in detail for _, _, detail in status_steps)


def test_pull_rejects_partial_copy_and_integrity_errors(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    ws = _populate_workspace(fake_env)

    monkeypatch.setenv("FAKE_RSYNC_DROP_ARTIFACTS", "1")
    dest = tmp / "pull-partial"
    steps, reporter = _collect()
    rc = ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter)
    assert rc == 1
    assert any("partial pull" in detail for _, _, detail in steps)
    assert not dest.exists()
    assert load_current(home).last_pull is None
    monkeypatch.delenv("FAKE_RSYNC_DROP_ARTIFACTS")

    # Corrupt remote DB -> backup/integrity failure, no destination recorded.
    (ws / "orbit.db").write_bytes(b"not a sqlite database")
    dest2 = tmp / "pull-corrupt"
    steps2, reporter2 = _collect()
    rc2 = ops.cmd_pull(dest=dest2, home=home, runner=Runner(), reporter=reporter2)
    assert rc2 == 1
    assert any("could not snapshot remote database" in detail for _, _, detail in steps2)
    assert not dest2.exists()
    assert load_current(home).last_pull is None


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
    _populate_workspace(fake_env)

    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=home, runner=Runner(), reporter=reporter, confirm=lambda _prompt: "no", tunnels=tunnels
    )
    assert rc == 1
    assert any(status == "skip" and step == "confirm" for status, step, _ in steps)
    assert not (fake_env["state"] / "shutdown").exists()
    assert tunnels.stopped == []
    assert load_current(home).last_pull is not None

    steps2, reporter2 = _collect()
    rc2 = ops.cmd_down(
        home=home, runner=Runner(), reporter=reporter2, confirm=lambda _prompt: "yes", tunnels=tunnels
    )
    assert rc2 == 0, steps2
    assert any(step == "shutdown" and status == "done" for status, step, _ in steps2)
    assert (fake_env["state"] / "shutdown").exists()
    assert tunnels.stopped == [("root_1.2.3.4_23", 8190, 8090)]
    final = load_current(home)
    assert final.last_pull is not None and final.last_shutdown is not None
    shutdown_detail = [detail for _, step, detail in steps2 if step == "shutdown"][0]
    assert "已关机" in shutdown_detail


def test_down_refuses_active_runs_without_explicit_stop_confirmation(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    _populate_workspace(fake_env)
    (fake_env["state"] / "active_runs.json").write_text(
        json.dumps([{"id": "run_active", "status": "running"}]), encoding="utf-8"
    )
    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=tmp / "cloud-home",
        runner=Runner(),
        reporter=reporter,
        confirm=lambda _prompt: "no",
        tunnels=FakeTunnels(),
    )
    assert rc == 1
    assert any(step == "stop active jobs" and status == "skip" for status, step, _ in steps)
    assert not (fake_env["state"] / "stop_log.json").exists()
    assert not (fake_env["state"] / "shutdown").exists()
    assert not (tmp / "cloud-home" / "pulls").exists()


def test_down_stops_active_runs_via_api_and_waits(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    tunnels = FakeTunnels()
    rc, _ = _run_up(fake_env, tunnels=tunnels)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
    (fake_env["state"] / "active_runs.json").write_text(
        json.dumps([{"id": "run_active", "status": "running"}]), encoding="utf-8"
    )
    answers = iter(["yes", "yes"])
    prompts: list[str] = []

    def confirm(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    steps, reporter = _collect()
    rc = ops.cmd_down(home=home, runner=Runner(), reporter=reporter, confirm=confirm, tunnels=tunnels)
    assert rc == 0, steps
    assert any("Active job(s)" in prompt for prompt in prompts)
    assert any("Shut down" in prompt for prompt in prompts)
    stop_log = (fake_env["state"] / "stop_log.json").read_text(encoding="utf-8").splitlines()
    assert any(json.loads(line) == ["run_active"] for line in stop_log)
    assert (fake_env["state"] / "shutdown").exists()
    assert any("all active training runs stopped" in detail for _, _, detail in steps)
    # Stop happened before pull and shutdown.
    assert any(step == "stop active jobs" and status == "done" for status, step, _ in steps)
    assert any(step == "pull" for _, step, _ in steps)


def test_down_refuses_when_active_runs_do_not_stop(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    _populate_workspace(fake_env)
    (fake_env["state"] / "active_runs.json").write_text(
        json.dumps([{"id": "run_active", "status": "running"}]), encoding="utf-8"
    )
    monkeypatch.setenv("FAKE_STOP_LEAVES_ACTIVE", "1")
    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=tmp / "cloud-home",
        runner=Runner(),
        reporter=reporter,
        yes=True,
        tunnels=FakeTunnels(),
        stop_wait_attempts=2,
        stop_wait_delay=0.0,
        sleep=lambda _s: None,
    )
    assert rc == 1
    assert any("still active" in detail for _, _, detail in steps)
    assert not (fake_env["state"] / "shutdown").exists()


def test_down_repulls_when_previous_pull_directory_missing(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
    dest = tmp / "first-pull"
    steps_pull, reporter_pull = _collect()
    assert ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter_pull) == 0
    first_dir = load_current(home).last_pull["local_dir"]

    import shutil

    shutil.rmtree(first_dir)
    status_steps, status_reporter = _collect()
    ops.cmd_status(home=home, runner=Runner(), reporter=status_reporter, tunnels=FakeTunnels())
    assert any("previous pull directory is missing" in detail for _, _, detail in status_steps)

    steps, reporter = _collect()
    rc = ops.cmd_down(home=home, runner=Runner(), reporter=reporter, yes=True, tunnels=FakeTunnels())
    assert rc == 0, steps
    final = load_current(home)
    assert final.last_pull is not None
    new_dir = Path(final.last_pull["local_dir"])
    assert new_dir != Path(first_dir)
    assert new_dir.is_dir()
    assert (fake_env["state"] / "shutdown").exists()


def test_down_rechecks_fingerprint_after_confirmation(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    ws = _populate_workspace(fake_env)
    dest = tmp / "pull-before-change"
    steps_pull, reporter_pull = _collect()
    assert ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter_pull) == 0

    def confirm_after_change(_prompt: str) -> str:
        extra = ws / "artifacts" / "run" / "late.bin"
        extra.write_bytes(b"changed-after-pull")
        os.utime(extra, (1700000000, 1700000000))
        return "yes"

    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=home, runner=Runner(), reporter=reporter, confirm=confirm_after_change, tunnels=FakeTunnels()
    )
    assert rc == 1
    assert any("changed after results were pulled" in detail for _, _, detail in steps)
    assert not (fake_env["state"] / "shutdown").exists()


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="Linux remote process control")
def test_stop_backend_checks_process_identity(tmp_path: Path) -> None:
    pid_file = tmp_path / "backend.pid"
    command = [sys.executable, "-c", ops.STOP_BACKEND_SCRIPT, str(pid_file), str(tmp_path)]
    (tmp_path / "uvicorn.py").write_text("import time; time.sleep(60)")
    with subprocess.Popen([sys.executable, "-m", "uvicorn", "orbit_backend.main:app"], cwd=tmp_path) as proc:
        try:
            pid_file.write_text(str(proc.pid))
            wrong_dir = subprocess.run([*command[:-1], str(tmp_path.parent)], capture_output=True)
            assert wrong_dir.returncode != 0 and b"unrelated process" in wrong_dir.stderr
            assert proc.poll() is None
            subprocess.run(command, check=True, timeout=20)
            assert proc.wait(timeout=2) == -15
            subprocess.run(command, check=True, timeout=2)  # already exited
        finally:
            if proc.poll() is None:
                proc.kill()


@pytest.mark.parametrize("stop_failed", [False, True])
def test_down_without_systemd_requires_console_shutdown(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch, stop_failed: bool,
) -> None:
    tunnels = FakeTunnels()
    assert _run_up(fake_env, tunnels=tunnels)[0] == 0
    home = fake_env["tmp"] / "cloud-home"
    _populate_workspace(fake_env)
    monkeypatch.setenv("FAKE_NO_SYSTEMD", "1")
    if stop_failed:
        monkeypatch.setenv("FAKE_STOP_FAIL", "1")
    steps, reporter = _collect()
    rc = ops.cmd_down(home=home, runner=Runner(), reporter=reporter, yes=True, tunnels=tunnels)
    assert rc == (1 if stop_failed else 3), steps
    assert not tunnels.running
    assert (fake_env["state"] / "started").exists() == stop_failed
    assert not (fake_env["state"] / "shutdown").exists()
    state = load_current(home)
    assert state.last_pull and state.last_shutdown is None
    assert any(status == "warn" and "手动关机" in detail and "计费" in detail for status, _, detail in steps)


def test_down_shutdown_missing_or_failing_is_reported(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)

    monkeypatch.setenv("FAKE_SHUTDOWN_MISSING", "1")
    steps, reporter = _collect()
    rc = ops.cmd_down(home=home, runner=Runner(), reporter=reporter, yes=True, tunnels=FakeTunnels())
    assert rc == 1
    assert any(
        status == "fail" and step == "shutdown" and "not available" in detail and "console" in detail
        for status, step, detail in steps
    )
    assert not any(status == "done" and step == "shutdown" for status, step, _ in steps)
    assert load_current(home).last_shutdown is None

    monkeypatch.delenv("FAKE_SHUTDOWN_MISSING")
    monkeypatch.setenv("FAKE_SHUTDOWN_FAIL", "1")
    steps2, reporter2 = _collect()
    rc2 = ops.cmd_down(home=home, runner=Runner(), reporter=reporter2, yes=True, tunnels=FakeTunnels())
    assert rc2 == 1
    assert any(
        status == "fail" and step == "shutdown" and "shutdown failed" in detail and "code 1" in detail
        for status, step, detail in steps2
    )
    assert load_current(home).last_shutdown is None


def test_down_shutdown_dropped_before_start_is_unverified(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
    monkeypatch.setenv("FAKE_SHUTDOWN_DROPS", "1")
    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=home, runner=Runner(), reporter=reporter, yes=True, tunnels=FakeTunnels(),
        shutdown_wait_attempts=2, shutdown_wait_delay=0.0, sleep=lambda _s: None,
    )
    assert rc == 1
    assert any(
        status == "fail" and step == "shutdown" and "unverified" in detail and "console" in detail
        for status, step, detail in steps
    )
    assert not any(status == "done" and step == "shutdown" for status, step, _ in steps)
    assert load_current(home).last_shutdown is None


def test_down_verifies_host_gone_when_shutdown_drops_after_start(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
    monkeypatch.setenv("FAKE_SHUTDOWN_DROPS", "1")
    monkeypatch.setenv("FAKE_SHUTDOWN_DROPS_AFTER_START", "1")
    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=home, runner=Runner(), reporter=reporter, yes=True, tunnels=FakeTunnels(),
        shutdown_wait_attempts=2, shutdown_wait_delay=0.0, sleep=lambda _s: None,
    )
    assert rc == 0, steps
    assert any(status == "done" and step == "shutdown" and "acknowledged" in detail for status, step, detail in steps)
    assert load_current(home).last_shutdown is not None

    monkeypatch.setenv("FAKE_SHUTDOWN_STILL_UP", "1")
    (fake_env["state"] / "shutdown").unlink(missing_ok=True)
    (fake_env["state"] / "shutdown_dropped").unlink(missing_ok=True)
    steps2, reporter2 = _collect()
    rc2 = ops.cmd_down(
        home=home, runner=Runner(), reporter=reporter2, yes=True, tunnels=FakeTunnels(),
        shutdown_wait_attempts=2, shutdown_wait_delay=0.0, sleep=lambda _s: None,
    )
    assert rc2 == 1
    assert any(status == "fail" and step == "shutdown" and "still reachable" in detail for status, step, detail in steps2)


def test_down_refuses_shutdown_with_unpulled_unstable_files(fake_env: dict[str, Path]) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    _populate_workspace(fake_env, with_unstable=True)
    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=tmp / "cloud-home",
        runner=Runner(),
        reporter=reporter,
        yes=True,
        tunnels=FakeTunnels(),
        stability_wait_attempts=1,
        stability_wait_delay=0.0,
        sleep=lambda _s: None,
    )
    assert rc == 1
    assert any("still being written" in detail for _, _, detail in steps)
    assert not (fake_env["state"] / "shutdown").exists()


def test_down_counts_active_evaluations_as_active_jobs(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
    (fake_env["state"] / "active_runs.json").write_text(
        json.dumps([{"id": "evl_active", "status": "running", "kind": "evaluation"}]),
        encoding="utf-8",
    )
    prompts: list[str] = []

    def confirm_no(prompt: str) -> str:
        prompts.append(prompt)
        return "no"

    steps, reporter = _collect()
    rc = ops.cmd_down(home=home, runner=Runner(), reporter=reporter, confirm=confirm_no, tunnels=FakeTunnels())
    assert rc == 1
    assert any(status == "skip" and step == "stop active jobs" for status, step, _ in steps)
    assert any("cannot be stopped through the API" in prompt and "LOSE" in prompt for prompt in prompts)
    assert not (fake_env["state"] / "shutdown").exists()

    steps2, reporter2 = _collect()
    rc2 = ops.cmd_down(
        home=home, runner=Runner(), reporter=reporter2, yes=True, tunnels=FakeTunnels(),
        stability_wait_attempts=2, stability_wait_delay=0.0, sleep=lambda _s: None,
    )
    assert rc2 == 0, steps2
    assert any(step == "active evaluations" and "LOST" in detail for _, step, detail in steps2)
    assert (fake_env["state"] / "shutdown").exists()
    assert not (fake_env["state"] / "stop_log.json").exists()


def test_down_pulls_final_results_during_live_evaluation_and_warns_lost(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    ws = _populate_workspace(fake_env)
    (ws / "artifacts" / "run" / "live.json").write_text('{"step": 1}')
    (ws / "artifacts" / "run" / "metrics.jsonl").write_text('{"reward": 1}\n')
    (fake_env["state"] / "active_runs.json").write_text(
        json.dumps([{"id": "evl_live", "status": "running", "kind": "evaluation"}]),
        encoding="utf-8",
    )
    steps, reporter = _collect()
    rc = ops.cmd_down(
        home=home,
        runner=Runner(),
        reporter=reporter,
        yes=True,
        tunnels=FakeTunnels(),
        stability_wait_attempts=1,
        stability_wait_delay=0.0,
        sleep=lambda _s: None,
    )
    assert rc == 0, steps
    assert any(step == "active evaluations" and "LOST" in detail for _, step, detail in steps)
    assert (fake_env["state"] / "shutdown").exists()
    state = load_current(home)
    assert state.last_pull is not None
    pulled = Path(state.last_pull["local_dir"]) / "workspace"
    assert (pulled / "artifacts" / "run" / "ckpt.bin").read_bytes() == b"weights-data"
    assert (pulled / "artifacts" / "run" / "live.json").exists()


def test_down_counts_active_exports_as_active_jobs(
    fake_env: dict[str, Path],
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
    (fake_env["state"] / "active_runs.json").write_text(
        json.dumps([{"id": "xprt_active", "status": "running", "kind": "export"}]),
        encoding="utf-8",
    )
    prompts: list[str] = []

    def confirm_no(prompt: str) -> str:
        prompts.append(prompt)
        return "no"

    steps, reporter = _collect()
    rc = ops.cmd_down(home=home, runner=Runner(), reporter=reporter, confirm=confirm_no, tunnels=FakeTunnels())
    assert rc == 1
    assert any("xprt_active" in prompt and "LOSE" in prompt for prompt in prompts)
    assert not (fake_env["state"] / "shutdown").exists()

    steps2, reporter2 = _collect()
    rc2 = ops.cmd_down(
        home=home, runner=Runner(), reporter=reporter2, yes=True, tunnels=FakeTunnels(),
        stability_wait_attempts=2, stability_wait_delay=0.0, sleep=lambda _s: None,
    )
    assert rc2 == 0, steps2
    assert any(step == "active exports" and "LOST" in detail and "xprt_active" in detail for _, step, detail in steps2)
    assert (fake_env["state"] / "shutdown").exists()


def test_pull_works_during_training_copying_volatile_files_best_effort(
    fake_env: dict[str, Path],
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    ws = _populate_workspace(fake_env)
    for name, content in (
        ("live.json", '{"step": 1}'),
        ("metrics.jsonl", '{"iter": 1}\n'),
        ("train.log", "iter 1\n"),
        ("export.log", "exporting\n"),
        ("engine.log", "engine\n"),
        ("events.out.tfevents.1", "tensorboard"),
    ):
        path = ws / "artifacts" / "run" / name
        path.write_text(content)
    dest = tmp / "pull-training"
    steps, reporter = _collect()
    rc = ops.cmd_pull(
        dest=dest, home=home, runner=Runner(), reporter=reporter,
        stability_wait_attempts=1, stability_wait_delay=0.0, sleep=lambda _s: None,
    )
    assert rc == 0, steps
    for name in ("live.json", "metrics.jsonl", "train.log", "export.log", "engine.log", "events.out.tfevents.1"):
        assert (dest / "workspace" / "artifacts" / "run" / name).exists()
    assert (dest / "workspace" / "artifacts" / "run" / "ckpt.bin").read_bytes() == b"weights-data"

    # Volatile progress changes afterwards must not mark results as unpulled.
    status_steps, status_reporter = _collect()
    ops.cmd_status(home=home, runner=Runner(), reporter=status_reporter, tunnels=FakeTunnels())
    assert any("no unpulled results" in detail for _, _, detail in status_steps)
    (ws / "artifacts" / "run" / "live.json").write_text('{"step": 2}')
    (ws / "artifacts" / "run" / "metrics.jsonl").write_text('{"iter": 2}\n')
    status_steps2, status_reporter2 = _collect()
    ops.cmd_status(home=home, runner=Runner(), reporter=status_reporter2, tunnels=FakeTunnels())
    assert any("no unpulled results" in detail for _, _, detail in status_steps2)


def test_pull_rejects_truncated_final_artifact(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
    monkeypatch.setenv("FAKE_RSYNC_TRUNCATE_ARTIFACT", "1")
    dest = tmp / "pull-truncated"
    steps, reporter = _collect()
    rc = ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter)
    assert rc == 1
    assert any("partial pull" in detail for _, _, detail in steps)
    assert not dest.exists()
    assert load_current(home).last_pull is None


def test_up_skips_prune_and_uv_sync_under_live_orphan_engine(
    fake_env: dict[str, Path],
) -> None:
    tmp = fake_env["tmp"]
    lock_path = "/cloud/orbit-rw/workspace/artifacts/prj/experiments/exp/runs/run/engine.lock"
    (fake_env["state"] / "engine_locks.json").write_text(
        json.dumps({"held": [lock_path]}), encoding="utf-8"
    )
    rc, steps = _run_up(fake_env)
    assert rc == 0, steps
    commands = [argv[-1] for argv in _ssh_calls(tmp)]
    assert not any("uv sync" in command for command in commands)
    assert not any("expected = set" in command for command in commands)
    assert not any("manifest" in " ".join(argv) for argv in _rsync_calls(tmp))
    assert any("uvicorn orbit_backend.main:app" in command for command in commands)
    assert any(step == "install dependencies" and status == "skip" and "live engine" in detail for status, step, detail in steps)
    assert any(step == "prune remote code" and status == "skip" and "live engine" in detail for status, step, detail in steps)


def test_up_on_fresh_image_without_python3_does_not_fail_at_prune(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NO_PYTHON3", "1")
    rc, steps = _run_up(fake_env)
    assert rc == 0, steps
    assert any(step == "install dependencies" and status == "done" for status, step, _ in steps)
    assert any(step == "prune remote code" and status == "done" for status, step, _ in steps)
    commands = [argv[-1] for argv in _ssh_calls(fake_env["tmp"])]
    uv_indices = [i for i, command in enumerate(commands) if "uv sync" in command]
    prune_indices = [i for i, command in enumerate(commands) if "expected = set" in command]
    assert uv_indices and prune_indices
    assert uv_indices[0] < prune_indices[0]


def test_down_not_blocked_by_unreachable_backend_or_missing_venv(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    home = tmp / "cloud-home"
    _populate_workspace(fake_env)
    monkeypatch.setenv("FAKE_BACKEND_PY_MISSING", "1")
    (fake_env["state"] / "started").unlink(missing_ok=True)
    (fake_env["state"] / "started_port").unlink(missing_ok=True)
    (fake_env["state"] / "active_runs.json").write_text(
        json.dumps([{"id": "run_stale", "status": "running", "kind": "run"}]),
        encoding="utf-8",
    )
    prompts: list[str] = []

    def confirm(prompt: str) -> str:
        prompts.append(prompt)
        return "yes"

    steps, reporter = _collect()
    rc = ops.cmd_down(home=home, runner=Runner(), reporter=reporter, confirm=confirm, tunnels=FakeTunnels())
    assert rc == 0, steps
    assert any("backend is not responding" in prompt for prompt in prompts)
    assert not (fake_env["state"] / "stop_log.json").exists()
    assert (fake_env["state"] / "shutdown").exists()
    commands = [argv[-1] for argv in _ssh_calls(tmp)]
    assert any("elif command -v python3" in command for command in commands)


def test_down_refuses_shutdown_when_pull_fails(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    rc, _ = _run_up(fake_env)
    assert rc == 0
    _populate_workspace(fake_env)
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
    assert parser.parse_args(["forget-host", "ssh -p 23 root@1.2.3.4"]).command == "forget-host"


def test_up_without_data_disk_requires_explicit_system_disk_opt_in(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Placeholder /cloud mount with 0 GiB free (no data disk attached).
    monkeypatch.setenv("FAKE_DISK", "/cloud")
    monkeypatch.setenv("FAKE_AVAIL_KB", "0")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    failures = [detail for status, step, detail in steps if status == "fail" and step == "check disk"]
    assert failures
    detail = failures[0]
    assert "too small" in detail
    assert "no data disk is attached" in detail
    assert "--use-system-disk" in detail
    assert "recycled" in detail and "lost" in detail
    assert not _rsync_calls(fake_env["tmp"])

    # Completely unmounted data disk candidates.
    monkeypatch.setenv("FAKE_DISK", "/")
    rc2, steps2 = _run_up(fake_env)
    assert rc2 == 1
    detail2 = next(detail for status, step, detail in steps2 if status == "fail" and step == "check disk")
    assert "no data disk attached" in detail2
    assert "--use-system-disk" in detail2
    assert not _rsync_calls(fake_env["tmp"])


def _populate_system_workspace(fake_env: dict[str, Path]) -> Path:
    ws = fake_env["remote"] / "root" / "orbit-rw" / "workspace"
    (ws / "artifacts" / "run").mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(ws / "orbit.db"))
    con.execute("CREATE TABLE IF NOT EXISTS t (v INTEGER)")
    con.execute("INSERT INTO t VALUES (42)")
    con.commit()
    con.close()
    ckpt = ws / "artifacts" / "run" / "ckpt.bin"
    ckpt.write_bytes(b"system-disk-weights")
    os.utime(ckpt, (1700000000, 1700000000))
    return ws


def test_up_with_system_disk_opt_in_and_status_pull_down(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp = fake_env["tmp"]
    monkeypatch.setenv("FAKE_DISK", "/")
    monkeypatch.setenv("FAKE_AVAIL_KB", str(76 * 1024 * 1024))
    rc, steps = _run_up(fake_env, use_system_disk=True)
    assert rc == 0, steps
    notes = [detail for status, step, detail in steps if status == "note" and step == "check disk"]
    assert any("system disk" in detail and "recycled" in detail and "pull results" in detail for detail in notes)
    assert ("check disk", "done") in {(step, status) for status, step, _ in steps}
    home = tmp / "cloud-home"
    state = load_current(home)
    assert state.data_disk == "/"
    assert state.remote_root == "/root/orbit-rw"
    assert state.workspace_dir == "/root/orbit-rw/workspace"
    assert (fake_env["remote"] / "root" / "orbit-rw" / "code" / "frontend" / "dist" / "index.html").is_file()
    ssh_calls = _ssh_calls(tmp)
    start_commands = [argv[-1] for argv in ssh_calls if "uvicorn orbit_backend.main:app" in argv[-1]]
    assert start_commands
    assert "ORBIT_WORKSPACE=/root/orbit-rw/workspace" in start_commands[0]
    assert "ORBIT_FRONTEND_DIR=/root/orbit-rw/code/frontend/dist" in start_commands[0]

    _populate_system_workspace(fake_env)
    steps_status, reporter_status = _collect()
    rc_status = ops.cmd_status(
        home=home, runner=Runner(), reporter=reporter_status, tunnels=FakeTunnels()
    )
    assert rc_status == 0, steps_status
    assert any(step == "disk" and detail.startswith("/:") for _, step, detail in steps_status)
    assert any(step == "results" and "never pulled" in detail for _, step, detail in steps_status)

    dest = tmp / "system-pull"
    steps_pull, reporter_pull = _collect()
    rc_pull = ops.cmd_pull(dest=dest, home=home, runner=Runner(), reporter=reporter_pull)
    assert rc_pull == 0, steps_pull
    info = json.loads((dest / "pull-info.json").read_text(encoding="utf-8"))
    assert info["remote_workspace"] == "/root/orbit-rw/workspace"
    assert (dest / "workspace" / "artifacts" / "run" / "ckpt.bin").read_bytes() == b"system-disk-weights"

    steps_down, reporter_down = _collect()
    rc_down = ops.cmd_down(
        home=home, runner=Runner(), reporter=reporter_down, confirm=lambda _prompt: "yes", tunnels=FakeTunnels()
    )
    assert rc_down == 0, steps_down
    assert (fake_env["state"] / "shutdown").exists()
    assert any(step == "shutdown" and status == "done" for status, step, _ in steps_down)


def test_cli_up_has_system_disk_flag() -> None:
    from orbit_backend.cloud.cli import build_parser

    args = build_parser().parse_args(["up", "ssh -p 23 root@1.2.3.4", "--use-system-disk"])
    assert args.use_system_disk is True
    assert build_parser().parse_args(["up", "ssh -p 23 root@1.2.3.4"]).use_system_disk is False


def test_up_installs_missing_remote_tools_via_apt(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MISSING_TOOLS", "rsync libegl1")
    rc, steps = _run_up(fake_env)
    assert rc == 0, steps
    notes = [d for s, st, d in steps if s == "note" and st == "check remote tools"]
    assert notes and "rsync" in notes[0] and "libegl1" in notes[0] and "apt-get" in notes[0]
    dones = [d for s, st, d in steps if s == "done" and st == "check remote tools"]
    assert dones and "installed" in dones[0] and "rsync" in dones[0] and "libegl1" in dones[0]
    apt_log = (fake_env["state"] / "apt_log").read_text(encoding="utf-8").splitlines()
    assert len(apt_log) == 1
    assert "apt-get install -y --no-install-recommends rsync libegl1" in apt_log[0]
    assert "DEBIAN_FRONTEND=noninteractive" in apt_log[0]
    assert (fake_env["remote"] / "cloud" / "orbit-rw" / "code" / "frontend" / "dist" / "index.html").is_file()

    rc2, steps2 = _run_up(fake_env)
    assert rc2 == 0, steps2
    assert any(
        s == "done" and st == "check remote tools" and "available" in d for s, st, d in steps2
    )
    assert len((fake_env["state"] / "apt_log").read_text(encoding="utf-8").splitlines()) == 1


def test_up_reports_remote_tools_available(fake_env: dict[str, Path]) -> None:
    rc, steps = _run_up(fake_env)
    assert rc == 0, steps
    assert any(
        s == "done"
        and st == "check remote tools"
        and "rsync, libEGL.so.1, libGL.so.1 and libOpenGL.so.0 are available" in d
        and "NVIDIA EGL vendor file present" in d
        for s, st, d in steps
    )
    assert any(
        s == "done" and st == "verify mujoco" and "import mujoco and EGL context creation succeeded" in d for s, st, d in steps
    )
    assert not (fake_env["state"] / "apt_log").exists()
    assert not (fake_env["state"] / "vendor_log").exists()


def test_up_fails_clearly_when_missing_tools_need_root(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MISSING_TOOLS", "libegl1")
    monkeypatch.setenv("FAKE_UID", "1000")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    failures = [d for s, st, d in steps if s == "fail" and st == "check remote tools"]
    assert failures
    assert "libegl1" in failures[0] and "requires root" in failures[0] and "not root" in failures[0]
    assert not (fake_env["state"] / "apt_log").exists()
    assert not _rsync_calls(fake_env["tmp"])


def test_up_fails_clearly_when_apt_unavailable(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MISSING_TOOLS", "rsync")
    monkeypatch.setenv("FAKE_APT_GET", "no")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    failures = [d for s, st, d in steps if s == "fail" and st == "check remote tools"]
    assert failures
    assert "rsync" in failures[0] and "apt-get is not available" in failures[0]
    assert not _rsync_calls(fake_env["tmp"])


def test_up_fails_clearly_when_apt_install_fails(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MISSING_TOOLS", "libegl1")
    monkeypatch.setenv("FAKE_APT_INSTALL_FAIL", "1")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    failures = [d for s, st, d in steps if s == "fail" and st == "check remote tools"]
    assert failures
    assert "apt-get install failed" in failures[0] and "libegl1" in failures[0]
    assert "Unable to locate package" in failures[0]
    assert not _rsync_calls(fake_env["tmp"])


def test_up_fails_clearly_when_apt_missing_sentinel(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MISSING_TOOLS", "rsync")
    monkeypatch.setenv("FAKE_APT_MISSING", "1")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    failures = [d for s, st, d in steps if s == "fail" and st == "check remote tools"]
    assert failures and "apt-get is not available" in failures[0]


def test_up_installs_libgl1_and_libopengl0_via_apt(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MISSING_TOOLS", "libgl1 libopengl0")
    rc, steps = _run_up(fake_env)
    assert rc == 0, steps
    apt_log = (fake_env["state"] / "apt_log").read_text(encoding="utf-8").splitlines()
    assert len(apt_log) == 1
    assert "apt-get install -y --no-install-recommends libgl1 libopengl0" in apt_log[0]
    assert any(
        s == "done" and st == "check remote tools" and "libgl1" in d and "libopengl0" in d
        for s, st, d in steps
    )


def test_up_writes_nvidia_egl_vendor_file_when_missing(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NVIDIA_EGL", "missing")
    rc, steps = _run_up(fake_env)
    assert rc == 0, steps
    notes = [d for s, st, d in steps if s == "note" and st == "check remote tools"]
    assert any("NVIDIA EGL vendor file missing" in d and "10_nvidia.json" in d for d in notes)
    dones = [d for s, st, d in steps if s == "done" and st == "check remote tools"]
    assert any("wrote NVIDIA EGL vendor file" in d and "10_nvidia.json" in d for d in dones)
    vendor_log = (fake_env["state"] / "vendor_log").read_text(encoding="utf-8").splitlines()
    assert len(vendor_log) == 1
    assert "/usr/share/glvnd/egl_vendor.d/10_nvidia.json" in vendor_log[0]
    assert '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' in vendor_log[0]
    assert any(
        s == "done" and st == "verify mujoco" and "import mujoco and EGL context creation succeeded" in d for s, st, d in steps
    )

    rc2, steps2 = _run_up(fake_env)
    assert rc2 == 0, steps2
    assert len((fake_env["state"] / "vendor_log").read_text(encoding="utf-8").splitlines()) == 1
    assert any(
        s == "done" and st == "check remote tools" and "NVIDIA EGL vendor file present" in d
        for s, st, d in steps2
    )


def test_up_fails_clearly_when_nvidia_egl_vendor_file_needs_root(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NVIDIA_EGL", "missing")
    monkeypatch.setenv("FAKE_UID", "1000")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    failures = [d for s, st, d in steps if s == "fail" and st == "check remote tools"]
    assert failures
    assert "NVIDIA EGL vendor file" in failures[0]
    assert "requires root" in failures[0] and "not root" in failures[0]
    assert not (fake_env["state"] / "vendor_log").exists()
    assert not _rsync_calls(fake_env["tmp"])


def test_up_verifies_mujoco_import_and_fails_if_libraries_still_broken(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MUJOCO_IMPORT_FAIL", "1")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    # Before dependency install mujoco is absent, so preflight defers verification.
    assert any(
        s == "skip" and st == "verify mujoco" and "after dependency install" in d
        for s, st, d in steps
    )
    failures = [d for s, st, d in steps if s == "fail" and st == "verify mujoco"]
    assert failures
    assert "import mujoco failed after installing dependencies" in failures[0]
    assert "libGL.so.1" in failures[0]
    start_commands = [
        argv[-1] for argv in _ssh_calls(fake_env["tmp"]) if "uvicorn orbit_backend.main:app" in argv[-1]
    ]
    assert start_commands == []


def test_remote_tools_probe_falls_back_without_ldconfig(tmp_path: Path) -> None:
    import os
    import stat
    import subprocess

    from orbit_backend.cloud.ops import REMOTE_TOOLS_PROBE_COMMAND, _parse_remote_tools_probe

    import shutil

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    scripts = {
        # Mimic real ls: print existing entries to stdout, error on missing ones and exit 2.
        "ls": (
            "#!/bin/sh\n"
            "missing=0\n"
            "for arg in \"$@\"; do\n"
            "  case \"$arg\" in\n"
            "    */libEGL.so.1|libEGL.so.1|*/libGL.so.1|libGL.so.1|*/libOpenGL.so.0|libOpenGL.so.0)\n"
            "      printf '%s\\n' \"$arg\" ;;\n"
            "    *) missing=1 ;;\n"
            "  esac\n"
            "done\n"
            "[ \"$missing\" = 1 ] && exit 2\n"
            "exit 0\n"
        ),
        "id": "#!/bin/sh\necho 0\n",
        "rsync": "#!/bin/sh\nexit 0\n",
        "apt-get": "#!/bin/sh\nexit 0\n",
    }
    for name, content in scripts.items():
        path = bin_dir / name
        path.write_text(content, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    grep_path = shutil.which("grep")
    assert grep_path is not None
    (bin_dir / "grep").symlink_to(grep_path)
    result = subprocess.run(
        ["/bin/sh", "-c", REMOTE_TOOLS_PROBE_COMMAND],
        env={"PATH": str(bin_dir)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    parsed = _parse_remote_tools_probe(result.stdout)
    assert parsed is not None
    missing, apt, uid, nvidia_egl = parsed
    assert missing == []
    assert apt == "yes" and uid == "0" and nvidia_egl == "no-driver"


def test_up_verifies_egl_context_and_reports_egl_failure(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_EGL_CONTEXT_FAIL", "1")
    rc, steps = _run_up(fake_env)
    assert rc == 1
    failures = [d for s, st, d in steps if s == "fail" and st == "verify mujoco"]
    assert failures
    assert "EGL context creation failed after installing dependencies" in failures[0]
    assert "Cannot initialize a EGL device display" in failures[0]
    assert "10_nvidia.json" in failures[0]
    start_commands = [
        argv[-1] for argv in _ssh_calls(fake_env["tmp"]) if "uvicorn orbit_backend.main:app" in argv[-1]
    ]
    assert start_commands == []


def test_running_workbench_reconnect_not_blocked_by_early_egl_failure(
    fake_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    rc, steps = _run_up(fake_env)
    assert rc == 0, steps
    monkeypatch.setenv("FAKE_EGL_CONTEXT_FAIL", "1")
    tunnels = FakeTunnels()
    rc2, steps2 = _run_up(fake_env, tunnels=tunnels)
    assert rc2 == 0, steps2
    assert any(
        s == "note" and st == "verify mujoco" and "not blocking reconnect" in d
        for s, st, d in steps2
    )
    assert any(step == "start workbench" and s == "skip" for s, step, _ in steps2)
    assert tunnels.started
