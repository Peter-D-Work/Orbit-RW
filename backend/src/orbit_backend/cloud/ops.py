"""Implementation of ``orbit-cloud up|status|pull|down``."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from orbit_backend.cloud.errors import CloudError
from orbit_backend.cloud.platform import COMPSHARE, CompsharePlatform
from orbit_backend.cloud.ssh import (
    CommandResult,
    Runner,
    build_rsync_argv,
    q,
    run_remote,
    setup_key_auth,
)
from orbit_backend.cloud.state import (
    InstanceState,
    instance_file,
    load_current,
    load_instance,
    save_instance,
    state_home,
    utcnow_iso,
)
from orbit_backend.cloud.target import SshTarget, parse_ssh_command
from orbit_backend.cloud.tunnel import pid_alive, start_tunnel, stop_tunnel, tunnel_paths

Reporter = Callable[[str, str, str], None]  # (status, step, detail)


def print_reporter(status: str, step: str, detail: str) -> None:
    print(f"[{status}] {step}: {detail}", flush=True)


UPLOAD_EXCLUDES: tuple[str, ...] = (
    ".git/",
    ".claude/",
    ".venv/",
    ".venv-*/",
    "node_modules/",
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    ".ruff_cache/",
    ".mypy_cache/",
    ".env",
    ".env.*",
    "*.db",
    "*.db-wal",
    "*.db-shm",
    "*.sqlite",
    "*.sqlite3",
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_ed25519*",
    ".ssh/",
    "orbit-workspace/",
    "frontend/test-results/",
    "frontend/playwright-report/",
    "frontend/blob-report/",
    "frontend/.vite/",
    "*.log",
)

HEALTH_SCRIPT = (
    "import sys, urllib.request\n"
    "try:\n"
    "    with urllib.request.urlopen(sys.argv[1], timeout=3) as r:\n"
    "        print('ORBIT_HEALTH_OK' if r.status == 200 else 'ORBIT_HEALTH_BAD')\n"
    "except Exception:\n"
    "    pass\n"
)

SUMMARY_SCRIPT = (
    "import json, os, sqlite3, sys\n"
    "path = sys.argv[1]\n"
    "if not os.path.exists(path):\n"
    "    print(json.dumps({'exists': False}))\n"
    "else:\n"
    "    con = sqlite3.connect('file:' + path + '?mode=ro', uri=True)\n"
    "    runs = dict(con.execute('SELECT status, COUNT(*) FROM experiment_runs GROUP BY status').fetchall())\n"
    "    latest = con.execute('SELECT id, kind, status, updated_at FROM experiment_runs ORDER BY updated_at DESC LIMIT 1').fetchone()\n"
    "    checkpoints = con.execute('SELECT COUNT(*) FROM checkpoints').fetchone()[0]\n"
    "    print(json.dumps({'exists': True, 'runs': runs, 'latest': latest, 'checkpoints': checkpoints}))\n"
)

CHECKPOINT_SCRIPT = (
    "import os, sqlite3, sys\n"
    "p = sys.argv[1]\n"
    "if os.path.exists(p):\n"
    "    con = sqlite3.connect(p, timeout=30)\n"
    "    con.execute('PRAGMA wal_checkpoint(TRUNCATE)')\n"
    "    con.close()\n"
)

FINGERPRINT_SCRIPT = (
    "import hashlib, json, os, sys\n"
    "root = sys.argv[1]\n"
    "h = hashlib.sha256()\n"
    "for name in ('orbit.db', 'orbit.db-wal', 'orbit.db-shm'):\n"
    "    p = os.path.join(root, name)\n"
    "    if os.path.isfile(p):\n"
    "        st = os.stat(p)\n"
    "        h.update(f'{name}:{st.st_size}:{st.st_mtime_ns}\\n'.encode())\n"
    "art = os.path.join(root, 'artifacts')\n"
    "count = 0\n"
    "total = 0\n"
    "newest = 0\n"
    "if os.path.isdir(art):\n"
    "    for dirpath, _dirs, files in os.walk(art):\n"
    "        for f in files:\n"
    "            p = os.path.join(dirpath, f)\n"
    "            try:\n"
    "                st = os.stat(p)\n"
    "            except OSError:\n"
    "                continue\n"
    "            count += 1\n"
    "            total += st.st_size\n"
    "            newest = max(newest, st.st_mtime_ns)\n"
    "h.update(f'artifacts:{count}:{total}:{newest}'.encode())\n"
    "print(json.dumps({'fingerprint': h.hexdigest(), 'artifact_files': count, 'artifact_bytes': total}))\n"
)


@dataclass
class TunnelController:
    home: Path

    def start(self, state: InstanceState) -> tuple[str, str]:
        return start_tunnel(state, self.home)

    def stop(self, state: InstanceState) -> tuple[str, str]:
        return stop_tunnel(state, self.home)

    def running_pid(self, state: InstanceState) -> int | None:
        return pid_alive(tunnel_paths(self.home, state.instance_id).pid)


def default_repo_root() -> Path:
    env = (os.environ.get("ORBIT_CLOUD_REPO_ROOT") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    candidates = [Path.cwd().resolve(), *Path.cwd().resolve().parents, *Path(__file__).resolve().parents]
    for candidate in candidates:
        if (candidate / "backend" / "uv.lock").is_file() and (candidate / "frontend").is_dir():
            return candidate
    return Path.cwd().resolve()


def compute_deps_hash(repo_root: Path, platform: CompsharePlatform) -> str:
    digest = hashlib.sha256()
    digest.update(platform.name.encode())
    digest.update(platform.python_version.encode())
    digest.update(platform.cuda_requirement.encode())
    for key, value in sorted(platform.mirror_env().items()):
        digest.update(f"{key}={value}".encode())
    for rel in (
        "backend/pyproject.toml",
        "backend/uv.lock",
        "engine-mjlab/pyproject.toml",
        "engine-mjlab/uv.lock",
    ):
        path = repo_root / rel
        if not path.is_file():
            raise CloudError(f"required lockfile missing: {rel}")
        digest.update(rel.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _health_probe_command(state: InstanceState, remote_port: int) -> str:
    url = f"http://127.0.0.1:{int(remote_port)}/health"
    return f"{q(state.backend_python)} -c {q(HEALTH_SCRIPT)} {q(url)}"


def _build_start_command(state: InstanceState, remote_port: int) -> str:
    env_vars = {
        "ORBIT_WORKSPACE": state.workspace_dir,
        "ORBIT_HOST": "127.0.0.1",
        "ORBIT_FRONTEND_DIR": state.frontend_dist,
        "ORBIT_ENGINE_ROOT": state.engine_dir,
        "ORBIT_ENGINE_PYTHON": state.engine_python,
        "MUJOCO_GL": "egl",
    }
    env_prefix = " ".join(f"{name}={q(value)}" for name, value in env_vars.items())
    return (
        f"cd {q(state.backend_dir)} || exit 1; "
        f"nohup setsid env {env_prefix} {q(state.backend_python)} -m uvicorn "
        f"orbit_backend.main:app --host 127.0.0.1 --port {int(remote_port)} "
        f">> {q(state.log_file)} 2>&1 < /dev/null & echo $! > {q(state.pid_file)}"
    )


def _build_deps_install_command(
    state: InstanceState,
    platform: CompsharePlatform,
    deps_hash: str,
) -> str:
    mirror = " ".join(f"{name}={q(value)}" for name, value in platform.mirror_env().items())
    python = q(platform.python_version)
    return (
        "set -e; "
        'export PATH="$HOME/.local/bin:$PATH"; '
        f"if ! command -v uv >/dev/null 2>&1; then {platform.uv_install_command}; fi; "
        f"uv python install {python}; "
        f"cd {q(state.backend_dir)} && {mirror} uv sync --frozen --no-dev --python {python}; "
        f"cd {q(state.engine_dir)} && {mirror} uv sync --frozen --python {python}; "
        f"printf '%s\\n' {q(deps_hash)} > {q(state.deps_marker_file)}"
    )


def _remote_python(
    runner: Runner, target: SshTarget, key: Path, state: InstanceState, script: str, arg: str
) -> CommandResult:
    command = f"{q(state.backend_python)} -c {q(script)} {q(arg)}"
    return run_remote(runner, target, key, command, timeout=60.0)


def _parse_last_json(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
            except ValueError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def _remote_fingerprint(
    runner: Runner, target: SshTarget, key: Path, state: InstanceState
) -> dict[str, Any] | None:
    result = _remote_python(runner, target, key, state, FINGERPRINT_SCRIPT, state.workspace_dir)
    if result.returncode != 0:
        return None
    return _parse_last_json(result.stdout)


def _tail(text: str, limit: int = 300) -> str:
    text = " ".join(text.strip().split())
    return text[-limit:]


def cmd_up(
    ssh_command: str,
    *,
    platform: CompsharePlatform = COMPSHARE,
    home: Path | None = None,
    runner: Runner | None = None,
    reporter: Reporter = print_reporter,
    password_provider: Callable[[str], str] | None = None,
    repo_root: Path | None = None,
    ssh_dir: Path | None = None,
    local_port: int = 8190,
    remote_port: int = 8090,
    use_tunnel: bool = True,
    tunnels: TunnelController | None = None,
    sleep: Callable[[float], None] = time.sleep,
    health_attempts: int = 15,
    health_delay: float = 1.0,
) -> int:
    home = home if home is not None else state_home()
    runner = runner if runner is not None else Runner()
    repo_root = repo_root if repo_root is not None else default_repo_root()
    ssh_dir = ssh_dir if ssh_dir is not None else Path.home() / ".ssh"
    tunnels = tunnels if tunnels is not None else TunnelController(home)
    heartbeat = (platform.ssh_heartbeat_interval, platform.ssh_heartbeat_count)

    try:
        target = parse_ssh_command(ssh_command)
    except CloudError as exc:
        reporter("fail", "parse ssh command", str(exc))
        return 1

    prompt = f"SSH password for {target.destination} (used once to install the local key, not saved): "
    password_provider = password_provider if password_provider is not None else (lambda _prompt: getpass.getpass(_prompt))

    # 1. SSH key setup (password never stored or logged).
    try:
        key, already = setup_key_auth(
            runner,
            target,
            ssh_dir=ssh_dir,
            password_provider=lambda: password_provider(prompt),
            heartbeat=heartbeat,
        )
    except CloudError as exc:
        reporter("fail", "ssh key", str(exc))
        return 1
    reporter(
        "skip" if already else "done",
        "ssh key",
        f"key login works ({key})" if already else f"installed public key for key-only login ({key})",
    )

    # 2. GPU + driver check.
    gpu_result = run_remote(runner, target, key, platform.gpu_probe_command(), timeout=30.0, heartbeat=heartbeat)
    if gpu_result.returncode != 0:
        reporter("fail", "check gpu", f"nvidia-smi failed: {_tail(gpu_result.stderr or gpu_result.stdout) or 'no output'}")
        return 1
    try:
        gpu = platform.parse_gpu_probe(gpu_result.stdout)
    except ValueError as exc:
        reporter("fail", "check gpu", str(exc))
        return 1
    if not platform.driver_supports_required_cuda(gpu):
        required = ".".join(str(part) for part in platform.min_driver_version)
        reporter(
            "fail",
            "check gpu",
            f"{gpu.name} driver {gpu.driver_version} is older than {required} required for CUDA {platform.cuda_requirement}",
        )
        return 1
    reporter(
        "done",
        "check gpu",
        f"{gpu.name}, {gpu.memory}, driver {gpu.driver_version} (supports CUDA {platform.cuda_requirement})",
    )

    # 3. Data disk check + remote directory layout.
    selected_disk: str | None = None
    selected_free_gb = 0
    disk_lines: list[str] = []
    for candidate in platform.disk_candidates():
        probe = f"if [ -d {q(candidate)} ]; then df -Pk {q(candidate)} | tail -n 1; fi"
        res = run_remote(runner, target, key, probe, timeout=30.0, heartbeat=heartbeat)
        line = next((ln.strip() for ln in reversed(res.stdout.splitlines()) if ln.strip()), "")
        fields = line.split()
        if res.returncode != 0 or len(fields) < 4 or not fields[3].isdigit():
            continue
        available_kb = int(fields[3])
        available_gb = available_kb // (1024 * 1024)
        disk_lines.append(f"{candidate}: {available_gb} GiB free")
        if available_kb >= platform.min_free_gb * 1024 * 1024:
            selected_disk = candidate
            selected_free_gb = available_gb
            break
    if selected_disk is None:
        if disk_lines:
            reason = (
                f"data disk too small (need {platform.min_free_gb} GiB): " + "; ".join(disk_lines)
            )
        else:
            reason = (
                "no mounted data disk found at "
                + " or ".join(platform.disk_candidates())
                + " (Compshare data disks are only available in 华北二A / 上海二B; attach one in the console)"
            )
        reporter("fail", "check disk", reason)
        return 1

    remote_root = f"{selected_disk.rstrip('/')}/{platform.remote_root_name}"
    code_dir = f"{remote_root}/code"
    workspace_dir = f"{remote_root}/workspace"
    run_dir = f"{remote_root}/run"
    existing: InstanceState | None = None
    if instance_file(home, target.instance_id).is_file():
        try:
            existing = load_instance(target.instance_id, home)
        except CloudError:
            existing = None
    now = utcnow_iso()
    state = InstanceState(
        instance_id=target.instance_id,
        user=target.user,
        host=target.host,
        port=target.port,
        key_path=str(key),
        data_disk=selected_disk,
        remote_root=remote_root,
        code_dir=code_dir,
        workspace_dir=workspace_dir,
        run_dir=run_dir,
        remote_port=remote_port,
        local_port=local_port,
        created_at=existing.created_at if existing is not None else now,
        updated_at=now,
        last_pull=existing.last_pull if existing is not None else None,
        last_shutdown=existing.last_shutdown if existing is not None else None,
    )
    mkdir_result = run_remote(
        runner,
        target,
        key,
        f"mkdir -p {q(code_dir)} {q(workspace_dir)} {q(run_dir)}",
        timeout=30.0,
        heartbeat=heartbeat,
    )
    if mkdir_result.returncode != 0:
        reporter("fail", "check disk", f"cannot create remote directories: {_tail(mkdir_result.stderr)}")
        return 1
    reporter("done", "check disk", f"{selected_disk} ({selected_free_gb} GiB free), workspace at {workspace_dir}")
    save_instance(state, home)

    # 4. Workbench status: never re-upload or restart over a running deployment.
    health_cmd = _health_probe_command(state, remote_port)
    health = run_remote(runner, target, key, health_cmd, timeout=30.0, heartbeat=heartbeat)
    running = "ORBIT_HEALTH_OK" in health.stdout
    if running:
        reporter("skip", "upload code + frontend", "workbench already running; code left untouched")
        reporter("skip", "install dependencies", "workbench already running; dependencies left untouched")
        reporter("skip", "start workbench", f"already healthy on 127.0.0.1:{remote_port}")
    else:
        # 4a. Upload code + built frontend (never secrets or local workspace).
        if not (repo_root / "frontend" / "dist" / "index.html").is_file():
            reporter(
                "fail",
                "upload code + frontend",
                "frontend/dist/index.html is missing; build it first with: cd frontend && npm run build",
            )
            return 1
        rsync_args = build_rsync_argv(
            target,
            key,
            source=str(repo_root.resolve()) + "/",
            destination=f"{target.destination}:{code_dir}/",
            excludes=UPLOAD_EXCLUDES,
            delete=True,
            heartbeat=heartbeat,
        )
        upload = runner.run(rsync_args, timeout=1800.0)
        if upload.returncode != 0:
            reporter("fail", "upload code + frontend", f"rsync failed: {_tail(upload.stderr)}")
            return 1
        reporter("done", "upload code + frontend", f"{repo_root} -> {code_dir}")

        # 4b. Install dependencies with the mainland mirror, keyed on lockfiles.
        try:
            deps_hash = compute_deps_hash(repo_root, platform)
        except CloudError as exc:
            reporter("fail", "install dependencies", str(exc))
            return 1
        marker = run_remote(
            runner,
            target,
            key,
            f"cat {q(state.deps_marker_file)} 2>/dev/null || true",
            timeout=30.0,
            heartbeat=heartbeat,
        )
        if marker.stdout.strip() == deps_hash:
            reporter("skip", "install dependencies", "lockfiles unchanged; dependencies already installed")
        else:
            install_cmd = _build_deps_install_command(state, platform, deps_hash)
            install = run_remote(runner, target, key, install_cmd, timeout=3600.0, heartbeat=heartbeat)
            if install.returncode != 0:
                reporter(
                    "fail",
                    "install dependencies",
                    f"uv sync failed: {_tail(install.stderr or install.stdout)}",
                )
                return 1
            reporter(
                "done",
                "install dependencies",
                f"installed backend + engine-mjlab with {platform.pypi_mirror}",
            )

        # 4c. Start the backend in the background, bound to 127.0.0.1 only.
        start = run_remote(runner, target, key, _build_start_command(state, remote_port), timeout=30.0, heartbeat=heartbeat)
        if start.returncode != 0:
            reporter("fail", "start workbench", f"start command failed: {_tail(start.stderr or start.stdout)}")
            return 1
        healthy = False
        for attempt in range(health_attempts):
            probe = run_remote(runner, target, key, health_cmd, timeout=30.0, heartbeat=heartbeat)
            if "ORBIT_HEALTH_OK" in probe.stdout:
                healthy = True
                break
            if attempt + 1 < health_attempts:
                sleep(health_delay)
        if not healthy:
            tail_res = run_remote(
                runner, target, key, f"tail -n 20 {q(state.log_file)} 2>/dev/null || true", timeout=20.0
            )
            extra = f"; log tail: {_tail(tail_res.stdout)}" if tail_res.stdout.strip() else ""
            reporter(
                "fail",
                "start workbench",
                f"backend did not become healthy on 127.0.0.1:{remote_port}{extra}",
            )
            return 1
        reporter("done", "start workbench", f"listening on 127.0.0.1:{remote_port} (log {state.log_file})")

    # 5. Local auto-reconnecting tunnel.
    save_instance(state, home)
    if use_tunnel:
        try:
            status, detail = tunnels.start(state)
        except CloudError as exc:
            reporter("fail", "tunnel", str(exc))
            return 1
        reporter(status, "tunnel", detail)
        url = f"http://localhost:{local_port}/"
    else:
        reporter("skip", "tunnel", "disabled by --no-tunnel")
        url = f"http://localhost:{local_port}/ (not forwarded; run with a tunnel to open it)"
    reporter("done", "ready", f"open {url} — training keeps running if this machine disconnects")
    return 0


def cmd_status(
    *,
    instance_id: str | None = None,
    platform: CompsharePlatform = COMPSHARE,
    home: Path | None = None,
    runner: Runner | None = None,
    reporter: Reporter = print_reporter,
    tunnels: TunnelController | None = None,
) -> int:
    home = home if home is not None else state_home()
    runner = runner if runner is not None else Runner()
    tunnels = tunnels if tunnels is not None else TunnelController(home)
    try:
        state = load_instance(instance_id, home) if instance_id else load_current(home)
    except CloudError as exc:
        reporter("fail", "state", str(exc))
        return 1
    target = state.target()
    key = Path(state.key_path)
    heartbeat = (platform.ssh_heartbeat_interval, platform.ssh_heartbeat_count)

    tunnel_pid = tunnels.running_pid(state)
    if tunnel_pid is not None:
        reporter("done", "tunnel", f"running (pid {tunnel_pid}) -> http://localhost:{state.local_port}/")
    else:
        reporter("skip", "tunnel", "not running (run `orbit-cloud up` to reconnect)")

    health = run_remote(runner, target, key, _health_probe_command(state, state.remote_port), timeout=20.0, heartbeat=heartbeat)
    unreachable = health.returncode == 255 or health.returncode == 124
    if unreachable:
        reporter("fail", "ssh", f"cannot reach {target.destination} (instance may be stopped or the network is down)")
        for note in platform.recycle_notes:
            reporter("note", "recycle", note)
        return 0
    if "ORBIT_HEALTH_OK" in health.stdout:
        reporter("done", "workbench", f"running on remote 127.0.0.1:{state.remote_port} (instance is billed while running)")
    else:
        reporter("skip", "workbench", "not responding on 127.0.0.1:%d" % state.remote_port)

    summary = _remote_python(runner, target, key, state, SUMMARY_SCRIPT, f"{state.workspace_dir}/orbit.db")
    parsed = _parse_last_json(summary.stdout) if summary.returncode == 0 else None
    if parsed is None:
        reporter("skip", "training", "workspace database not initialized yet")
    elif not parsed.get("exists"):
        reporter("skip", "training", "no workspace database yet")
    else:
        runs = parsed.get("runs") or {}
        latest = parsed.get("latest")
        latest_text = f"{latest[0]} ({latest[1]}/{latest[2]})" if isinstance(latest, list) else "none"
        reporter(
            "done",
            "training",
            f"runs by status {runs}; latest {latest_text}; checkpoints {parsed.get('checkpoints', 0)}",
        )

    disk = run_remote(
        runner, target, key, f"df -Pk {q(state.data_disk)} | tail -n 1", timeout=20.0, heartbeat=heartbeat
    )
    fields = disk.stdout.strip().split()
    if disk.returncode == 0 and len(fields) >= 4 and fields[3].isdigit():
        reporter("done", "disk", f"{state.data_disk}: {int(fields[3]) // (1024 * 1024)} GiB free")
    else:
        reporter("skip", "disk", f"could not read free space for {state.data_disk}")

    fp = _remote_fingerprint(runner, target, key, state)
    if fp is None:
        reporter("skip", "results", "could not fingerprint remote workspace")
    else:
        last_pull = state.last_pull
        if not last_pull:
            reporter("done", "results", "unpulled results: yes (never pulled)")
        elif last_pull.get("fingerprint") != fp.get("fingerprint"):
            reporter(
                "done",
                "results",
                f"unpulled results: yes (remote changed since last pull at {last_pull.get('at')})",
            )
        else:
            reporter("skip", "results", f"no unpulled results (last pull {last_pull.get('local_dir')})")

    for note in platform.recycle_notes:
        reporter("note", "recycle", note)
    return 0


def _pull_destination(state: InstanceState, home: Path, dest: Path | None) -> Path:
    if dest is None:
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        return home / "pulls" / f"{state.instance_id}-{stamp}"
    return dest.expanduser()


def cmd_pull(
    *,
    instance_id: str | None = None,
    dest: Path | None = None,
    platform: CompsharePlatform = COMPSHARE,
    home: Path | None = None,
    runner: Runner | None = None,
    reporter: Reporter = print_reporter,
) -> int:
    home = home if home is not None else state_home()
    runner = runner if runner is not None else Runner()
    try:
        state = load_instance(instance_id, home) if instance_id else load_current(home)
    except CloudError as exc:
        reporter("fail", "state", str(exc))
        return 1
    target = state.target()
    key = Path(state.key_path)
    heartbeat = (platform.ssh_heartbeat_interval, platform.ssh_heartbeat_count)

    destination = _pull_destination(state, home, dest)
    try:
        destination = destination.resolve()
    except OSError as exc:
        reporter("fail", "pull", f"invalid destination: {exc}")
        return 1
    local_workspace = Path(
        os.environ.get("ORBIT_WORKSPACE") or (Path.home() / "orbit-workspace")
    ).expanduser().resolve()
    if destination.exists():
        reporter("fail", "pull", f"destination already exists and will not be overwritten: {destination}")
        return 1
    if destination == local_workspace or destination.is_relative_to(local_workspace):
        reporter("fail", "pull", f"refusing to pull into the local workspace: {local_workspace}")
        return 1

    fp = _remote_fingerprint(runner, target, key, state)
    if fp is None:
        reporter("fail", "pull", f"cannot read remote workspace fingerprint on {target.destination}")
        return 1

    try:
        destination.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        reporter("fail", "pull", f"cannot create {destination}: {exc}")
        return 1
    try:
        checkpoint = _remote_python(runner, target, key, state, CHECKPOINT_SCRIPT, f"{state.workspace_dir}/orbit.db")
        if checkpoint.returncode == 0:
            reporter("done", "checkpoint sqlite", "WAL checkpointed before copying")
        else:
            reporter("skip", "checkpoint sqlite", "could not checkpoint; copying db + wal/shm together")

        rsync_args = build_rsync_argv(
            target,
            key,
            source=f"{target.destination}:{state.workspace_dir}/",
            destination=str(destination / "workspace") + "/",
            excludes=("locks",),
            delete=False,
            heartbeat=heartbeat,
        )
        result = runner.run(rsync_args, timeout=3600.0)
        if result.returncode != 0:
            raise CloudError(f"rsync failed: {_tail(result.stderr or result.stdout)}")
        info = {
            "instance": target.instance_id,
            "host": target.host,
            "user": target.user,
            "port": target.port,
            "pulled_at": utcnow_iso(),
            "remote_workspace": state.workspace_dir,
            "fingerprint": fp.get("fingerprint"),
        }
        (destination / "pull-info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        state.last_pull = {
            "at": info["pulled_at"],
            "local_dir": str(destination),
            "fingerprint": fp.get("fingerprint"),
        }
        save_instance(state, home)
    except (CloudError, OSError) as exc:
        shutil.rmtree(destination, ignore_errors=True)
        reporter("fail", "pull", str(exc))
        return 1
    reporter("done", "pull", f"pulled workspace to {destination}")
    return 0


def cmd_down(
    *,
    instance_id: str | None = None,
    yes: bool = False,
    platform: CompsharePlatform = COMPSHARE,
    home: Path | None = None,
    runner: Runner | None = None,
    reporter: Reporter = print_reporter,
    confirm: Callable[[str], str] | None = None,
    tunnels: TunnelController | None = None,
) -> int:
    home = home if home is not None else state_home()
    runner = runner if runner is not None else Runner()
    tunnels = tunnels if tunnels is not None else TunnelController(home)
    confirm = confirm if confirm is not None else input
    try:
        state = load_instance(instance_id, home) if instance_id else load_current(home)
    except CloudError as exc:
        reporter("fail", "state", str(exc))
        return 1
    target = state.target()
    key = Path(state.key_path)

    fp = _remote_fingerprint(runner, target, key, state)
    if fp is None:
        reporter("fail", "down", f"cannot reach {target.destination}; nothing was shut down")
        return 1
    last_pull = state.last_pull
    if last_pull is None or last_pull.get("fingerprint") != fp.get("fingerprint"):
        reporter("done", "down", "pulling results before shutdown")
        rc = cmd_pull(
            instance_id=state.instance_id,
            platform=platform,
            home=home,
            runner=runner,
            reporter=reporter,
        )
        if rc != 0:
            reporter("fail", "down", "results were not pulled; refusing to shut down")
            return 1
        state = load_instance(state.instance_id, home)
    else:
        reporter("skip", "pull", f"results already pulled to {last_pull.get('local_dir')}")

    if yes:
        reporter("skip", "confirm", "--yes given")
    else:
        answer = confirm(
            f"Shut down {platform.display_name} instance {target.destination}? Results are pulled. "
            "Type 'yes' to continue: "
        )
        if answer.strip().lower() != "yes":
            reporter("skip", "confirm", "cancelled; nothing was shut down")
            return 1
        reporter("done", "confirm", "confirmed")

    status, detail = tunnels.stop(state)
    reporter(status, "tunnel", detail)

    shutdown = run_remote(
        runner,
        target,
        key,
        platform.shutdown_remote_command,
        timeout=20.0,
        heartbeat=(platform.ssh_heartbeat_interval, platform.ssh_heartbeat_count),
    )
    if shutdown.returncode != 0:
        reporter(
            "fail",
            "shutdown",
            f"remote shutdown request failed ({_tail(shutdown.stderr or shutdown.stdout)}); "
            f"use the {platform.display_name} console to shut the instance down",
        )
        return 1
    state.last_shutdown = {"at": utcnow_iso()}
    save_instance(state, home)
    reporter(
        "done",
        "shutdown",
        f"shutdown requested; verify the instance is stopped (已关机) in the {platform.display_name} console",
    )
    return 0
