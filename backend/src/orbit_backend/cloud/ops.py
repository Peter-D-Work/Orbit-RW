"""Implementation of ``orbit-cloud up|status|pull|down``."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import secrets
import shutil
import sqlite3
import tempfile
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
    HostKeyConfirmer,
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

PULL_STABILITY_SECONDS = 2.0


def print_reporter(status: str, step: str, detail: str) -> None:
    print(f"[{status}] {step}: {detail}", flush=True)


HEALTH_SCRIPT = (
    "import sys, urllib.request\n"
    "try:\n"
    "    with urllib.request.urlopen(sys.argv[1], timeout=3) as r:\n"
    "        print('ORBIT_HEALTH_OK' if r.status == 200 else 'ORBIT_HEALTH_BAD')\n"
    "except Exception:\n"
    "    pass\n"
)

ACTIVE_RUNS_SCRIPT = (
    "import json, os, sqlite3, sys\n"
    "path = sys.argv[1]\n"
    "if not os.path.exists(path):\n"
    "    print(json.dumps({'exists': False, 'active': []}))\n"
    "else:\n"
    "    con = sqlite3.connect(path, timeout=30)\n"
    "    rows = con.execute(\"SELECT id, status FROM experiment_runs WHERE status IN ('starting','running','paused','stopping')\").fetchall()\n"
    "    print(json.dumps({'exists': True, 'active': [{'id': r[0], 'status': r[1]} for r in rows]}))\n"
)

STOP_RUNS_SCRIPT = (
    "import json, os, sqlite3, sys, urllib.request\n"
    "db_path, port = sys.argv[1], sys.argv[2]\n"
    "if not os.path.exists(db_path):\n"
    "    print(json.dumps({'stopped': [], 'errors': []}))\n"
    "    sys.exit(0)\n"
    "con = sqlite3.connect(db_path, timeout=30)\n"
    "rows = con.execute(\"SELECT id FROM experiment_runs WHERE status IN ('starting','running','paused','stopping')\").fetchall()\n"
    "stopped, errors = [], []\n"
    "for (run_id,) in rows:\n"
    "    req = urllib.request.Request(f'http://127.0.0.1:{port}/api/v1/runs/{run_id}/stop', data=b'', method='POST', headers={'Content-Type': 'application/json'})\n"
    "    try:\n"
    "        with urllib.request.urlopen(req, timeout=10) as resp:\n"
    "            if 200 <= resp.status < 300:\n"
    "                stopped.append(run_id)\n"
    "            else:\n"
    "                errors.append(f'{run_id}: HTTP {resp.status}')\n"
    "    except Exception as exc:\n"
    "        errors.append(f'{run_id}: {exc}')\n"
    "print(json.dumps({'stopped': stopped, 'errors': errors}))\n"
    "sys.exit(0 if not errors else 1)\n"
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

# Snapshots a live SQLite database with the online backup API, checks
# integrity, hashes the snapshot, and fingerprints stable artifact files.
# Unstable (recently modified) files and artifact-store temp files are excluded
# so files being written during training are never reported as final.
PULL_PREP_SCRIPT = (
    "import hashlib, json, os, sqlite3, sys, tempfile, time\n"
    "ws, snap_arg, stability = sys.argv[1], sys.argv[2], float(sys.argv[3])\n"
    "db_path = os.path.join(ws, 'orbit.db')\n"
    "want_snapshot = snap_arg != '-'\n"
    "db_sha = None\n"
    "snapshot_path = None\n"
    "if os.path.exists(db_path):\n"
    "    if want_snapshot:\n"
    "        os.makedirs(os.path.dirname(snap_arg), exist_ok=True)\n"
    "        work_tmp = snap_arg + '.tmp'\n"
    "    else:\n"
    "        work_tmp = os.path.join(tempfile.gettempdir(), f'orbit-cloud-fp-{os.getpid()}.db')\n"
    "    try:\n"
    "        os.remove(work_tmp)\n"
    "    except OSError:\n"
    "        pass\n"
    "    src = sqlite3.connect(db_path, timeout=30)\n"
    "    dst = sqlite3.connect(work_tmp)\n"
    "    src.backup(dst)\n"
    "    row = dst.execute('PRAGMA integrity_check').fetchone()\n"
    "    dst.close()\n"
    "    src.close()\n"
    "    if not row or row[0] != 'ok':\n"
    "        try:\n"
    "            os.remove(work_tmp)\n"
    "        except OSError:\n"
    "            pass\n"
    "        print(json.dumps({'error': 'integrity_check failed: ' + str(row)}))\n"
    "        sys.exit(1)\n"
    "    h = hashlib.sha256()\n"
    "    with open(work_tmp, 'rb') as handle:\n"
    "        for chunk in iter(lambda: handle.read(1024 * 1024), b''):\n"
    "            h.update(chunk)\n"
    "    db_sha = h.hexdigest()\n"
    "    if want_snapshot:\n"
    "        os.replace(work_tmp, snap_arg)\n"
    "        snapshot_path = snap_arg\n"
    "    else:\n"
    "        try:\n"
    "            os.remove(work_tmp)\n"
    "        except OSError:\n"
    "            pass\n"
    "art_root = os.path.join(ws, 'artifacts')\n"
    "entries, unstable = [], []\n"
    "stable_files, stable_bytes = 0, 0\n"
    "now = time.time()\n"
    "if os.path.isdir(art_root):\n"
    "    for dirpath, dirnames, filenames in os.walk(art_root):\n"
    "        dirnames.sort()\n"
    "        filenames.sort()\n"
    "        for name in filenames:\n"
    "            full = os.path.join(dirpath, name)\n"
    "            if os.path.islink(full) or not os.path.isfile(full):\n"
    "                continue\n"
    "            if name.startswith('.orbit-') and name.endswith('.tmp'):\n"
    "                continue\n"
    "            rel = os.path.relpath(full, ws).replace(os.sep, '/')\n"
    "            try:\n"
    "                st = os.stat(full)\n"
    "            except OSError:\n"
    "                continue\n"
    "            if stability > 0 and (now - st.st_mtime) < stability:\n"
    "                unstable.append(rel)\n"
    "                continue\n"
    "            entries.append(f'{rel}:{st.st_size}:{st.st_mtime_ns}')\n"
    "            stable_files += 1\n"
    "            stable_bytes += st.st_size\n"
    "art_hash = hashlib.sha256('\\n'.join(entries).encode()).hexdigest()\n"
    "fp = hashlib.sha256(f'db:{db_sha or \"none\"};artifacts:{art_hash}'.encode()).hexdigest()\n"
    "print(json.dumps({'fingerprint': fp, 'db_sha256': db_sha, 'snapshot_path': snapshot_path, 'unstable': unstable, 'stable_files': stable_files, 'stable_bytes': stable_bytes}))\n"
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


def _is_ssh_failure(result: CommandResult) -> bool:
    return result.returncode in (255, 124)


def _remote_python_command(state: InstanceState, script: str, *args: str) -> str:
    parts = [q(state.backend_python), "-c", q(script)]
    parts.extend(q(arg) for arg in args)
    return " ".join(parts)


def _health_probe_command(state: InstanceState, remote_port: int) -> str:
    url = f"http://127.0.0.1:{int(remote_port)}/health"
    return _remote_python_command(state, HEALTH_SCRIPT, url)


def _backend_pid_probe_command(state: InstanceState) -> str:
    return (
        f"if [ -s {q(state.pid_file)} ] && kill -0 \"$(cat {q(state.pid_file)})\" 2>/dev/null; "
        "then echo ORBIT_BACKEND_PID_ALIVE; fi"
    )


def _active_runs_probe_command(state: InstanceState) -> str:
    db_path = f"{state.workspace_dir}/orbit.db"
    inner = _remote_python_command(state, ACTIVE_RUNS_SCRIPT, db_path)
    return (
        f"if [ -f {q(db_path)} ]; then "
        f"if [ -x {q(state.backend_python)} ]; then {inner}; else echo ORBIT_DB_UNINSPECTABLE; fi; "
        "fi"
    )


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
    runner: Runner,
    target: SshTarget,
    key: Path,
    state: InstanceState,
    home: Path,
    *,
    stability_seconds: float,
) -> dict[str, Any] | None:
    command = _remote_python_command(state, PULL_PREP_SCRIPT, state.workspace_dir, "-", f"{stability_seconds}")
    result = run_remote(runner, target, key, command, known_hosts=state.known_hosts(home), timeout=120.0)
    if result.returncode != 0:
        return None
    parsed = _parse_last_json(result.stdout)
    if parsed is None or "error" in parsed:
        return None
    return parsed


def _remote_active_runs(
    runner: Runner,
    target: SshTarget,
    key: Path,
    state: InstanceState,
    home: Path,
) -> list[dict[str, Any]] | None:
    db_path = f"{state.workspace_dir}/orbit.db"
    command = _remote_python_command(state, ACTIVE_RUNS_SCRIPT, db_path)
    result = run_remote(runner, target, key, command, known_hosts=state.known_hosts(home), timeout=60.0)
    if result.returncode != 0:
        return None
    parsed = _parse_last_json(result.stdout)
    if parsed is None:
        return None
    active = parsed.get("active")
    return active if isinstance(active, list) else []


def _tail(text: str, limit: int = 300) -> str:
    text = " ".join(text.strip().split())
    return text[-limit:]


def _valid_last_pull(state: InstanceState) -> dict[str, Any] | None:
    """Return last_pull only when its fingerprint and local directory still exist."""
    last_pull = state.last_pull
    if not isinstance(last_pull, dict):
        return None
    local_dir = last_pull.get("local_dir")
    fingerprint = last_pull.get("fingerprint")
    if not local_dir or not fingerprint:
        return None
    path = Path(str(local_dir))
    if not path.is_dir():
        return None
    if not (path / "pull-info.json").is_file():
        return None
    return last_pull


UPLOAD_DEFENSE_PATTERNS: tuple[str, ...] = (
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
    ".ssh/*",
    "*.log",
)
UPLOAD_DIR_EXCLUDES: tuple[str, ...] = (
    "/.venv/",
    "/.venv-*/",
    "/node_modules/",
    "/__pycache__/",
    "/.pytest_cache/",
    "/.claude/",
    "/.git/",
)


def _path_matches_upload_defense(rel: str) -> bool:
    import fnmatch

    name = rel.rsplit("/", 1)[-1]
    for pattern in UPLOAD_DEFENSE_PATTERNS:
        if "/" in pattern:
            if fnmatch.fnmatch(rel, pattern):
                return True
        elif fnmatch.fnmatch(name, pattern):
            return True
    for segment in rel.split("/"):
        if segment in (".git", ".claude", ".venv", "node_modules", "__pycache__", ".pytest_cache"):
            return True
        if segment.startswith(".venv-"):
            return True
    return False


def collect_upload_entries(
    repo_root: Path,
    runner: Runner,
    *,
    workspace: Path,
    dist_dir: Path,
) -> tuple[list[str], tuple[str, ...]]:
    """Return (files to upload, extra rsync excludes).

    Only git-tracked files plus files under frontend/dist are uploaded. The
    resolved local workspace is explicitly excluded even if it lives inside
    the repository or contains tracked files.
    """
    repo_root = repo_root.resolve()
    workspace = workspace.expanduser().resolve()
    if workspace == repo_root:
        raise CloudError("the local workspace must not be the repository root")
    exclude_patterns: list[str] = list(UPLOAD_DIR_EXCLUDES)
    exclude_patterns.append(str(workspace))
    workspace_rel: str | None = None
    if workspace.is_relative_to(repo_root):
        workspace_rel = workspace.relative_to(repo_root).as_posix()
        exclude_patterns.append(f"/{workspace_rel}/")

    result = runner.run(["git", "-C", str(repo_root), "ls-files", "-z"], timeout=30.0)
    if result.returncode != 0:
        raise CloudError(
            "cannot list git-tracked files (is the checkout a git repository?): "
            f"{_tail(result.stderr)}"
        )
    tracked = [entry for entry in result.stdout.split("\x00") if entry]
    entries: set[str] = set()
    for rel in tracked:
        if rel.startswith("/") or "\\" in rel or rel.startswith("../") or "/../" in rel:
            continue
        if workspace_rel is not None and (rel == workspace_rel or rel.startswith(workspace_rel + "/")):
            continue
        if _path_matches_upload_defense(rel):
            continue
        path = repo_root / rel
        if path.is_file() and not path.is_symlink():
            entries.add(rel)

    dist_dir = dist_dir.resolve()
    if dist_dir.is_relative_to(repo_root) and dist_dir.is_dir():
        dist_rel = dist_dir.relative_to(repo_root).as_posix()
        for path in sorted(dist_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel = f"{dist_rel}/{path.relative_to(dist_dir).as_posix()}"
            if workspace_rel is not None and (rel == workspace_rel or rel.startswith(workspace_rel + "/")):
                continue
            if _path_matches_upload_defense(rel):
                continue
            entries.add(rel)
    return sorted(entries), tuple(exclude_patterns)


def _write_upload_list(entries: list[str]) -> Path:
    fd, name = tempfile.mkstemp(prefix="orbit-cloud-upload-", suffix=".list")
    try:
        with os.fdopen(fd, "wb") as handle:
            for entry in entries:
                handle.write(entry.encode("utf-8") + b"\x00")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(name, 0o600)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
    return Path(name)


def _default_host_key_confirmer(input_fn: Callable[[str], str]) -> HostKeyConfirmer:
    def confirm(target: SshTarget, fingerprints: list[tuple[str, str]]) -> bool:
        print(f"First contact with {target.host}:{target.port}. SSH host key fingerprints:", flush=True)
        for key_type, fingerprint in fingerprints:
            print(f"  {key_type} {fingerprint}", flush=True)
        answer = input_fn("Type 'yes' to trust this host key: ")
        return answer.strip().lower() == "yes"

    return confirm


def cmd_up(
    ssh_command: str,
    *,
    platform: CompsharePlatform = COMPSHARE,
    home: Path | None = None,
    runner: Runner | None = None,
    reporter: Reporter = print_reporter,
    password_provider: Callable[[str], str] | None = None,
    confirm_host_key: HostKeyConfirmer | None = None,
    input_fn: Callable[[str], str] = input,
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
    known_hosts = home / "known_hosts"
    confirm_host_key = (
        confirm_host_key if confirm_host_key is not None else _default_host_key_confirmer(input_fn)
    )

    try:
        target = parse_ssh_command(ssh_command)
    except CloudError as exc:
        reporter("fail", "parse ssh command", str(exc))
        return 1

    prompt = f"SSH password for {target.destination} (used once to install the local key, not saved): "
    password_provider = password_provider if password_provider is not None else (lambda _prompt: getpass.getpass(_prompt))

    # 1. Host key trust + SSH key setup (password never stored or logged).
    try:
        key, already = setup_key_auth(
            runner,
            target,
            ssh_dir=ssh_dir,
            known_hosts=known_hosts,
            password_provider=lambda: password_provider(prompt),
            confirm_host_key=confirm_host_key,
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
    gpu_result = run_remote(
        runner, target, key, platform.gpu_probe_command(), known_hosts=known_hosts, timeout=30.0, heartbeat=heartbeat
    )
    if _is_ssh_failure(gpu_result):
        reporter("fail", "check gpu", f"ssh connection failed: {_tail(gpu_result.stderr) or 'connection error'}")
        return 1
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
        res = run_remote(runner, target, key, probe, known_hosts=known_hosts, timeout=30.0, heartbeat=heartbeat)
        if _is_ssh_failure(res):
            reporter("fail", "check disk", f"ssh connection failed: {_tail(res.stderr) or 'connection error'}")
            return 1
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
            reason = f"data disk too small (need {platform.min_free_gb} GiB): " + "; ".join(disk_lines)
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
        known_hosts_path=str(known_hosts),
        last_pull=existing.last_pull if existing is not None else None,
        last_shutdown=existing.last_shutdown if existing is not None else None,
    )
    mkdir_result = run_remote(
        runner,
        target,
        key,
        f"mkdir -p {q(code_dir)} {q(workspace_dir)} {q(run_dir)}",
        known_hosts=known_hosts,
        timeout=30.0,
        heartbeat=heartbeat,
    )
    if _is_ssh_failure(mkdir_result):
        reporter("fail", "check disk", f"ssh connection failed: {_tail(mkdir_result.stderr)}")
        return 1
    if mkdir_result.returncode != 0:
        reporter("fail", "check disk", f"cannot create remote directories: {_tail(mkdir_result.stderr)}")
        return 1
    reporter("done", "check disk", f"{selected_disk} ({selected_free_gb} GiB free), workspace at {workspace_dir}")

    # 4. Workbench status: distinguish ssh failure from health failure, and
    # never replace code/deps or start a second backend while one exists.
    health_cmd = _health_probe_command(state, remote_port)
    health = run_remote(runner, target, key, health_cmd, known_hosts=known_hosts, timeout=30.0, heartbeat=heartbeat)
    if _is_ssh_failure(health):
        reporter("fail", "check workbench", f"ssh connection failed: {_tail(health.stderr) or 'connection error'}")
        return 1
    running = "ORBIT_HEALTH_OK" in health.stdout
    if running:
        reporter("skip", "upload code + frontend", "workbench already running; code left untouched")
        reporter("skip", "install dependencies", "workbench already running; dependencies left untouched")
        reporter("skip", "start workbench", f"already healthy on 127.0.0.1:{remote_port}")
    else:
        pid_probe = run_remote(
            runner, target, key, _backend_pid_probe_command(state), known_hosts=known_hosts, timeout=20.0, heartbeat=heartbeat
        )
        if _is_ssh_failure(pid_probe):
            reporter("fail", "check workbench", f"ssh connection failed: {_tail(pid_probe.stderr) or 'connection error'}")
            return 1
        if "ORBIT_BACKEND_PID_ALIVE" in pid_probe.stdout:
            reporter(
                "fail",
                "check workbench",
                f"backend process is running (pid file {state.pid_file}) but health check failed on "
                f"127.0.0.1:{remote_port}; refusing to replace code or start a second backend "
                f"(inspect {state.log_file} or stop it first)",
            )
            return 1
        active_probe = run_remote(
            runner, target, key, _active_runs_probe_command(state), known_hosts=known_hosts, timeout=30.0, heartbeat=heartbeat
        )
        if _is_ssh_failure(active_probe):
            reporter("fail", "check workbench", f"ssh connection failed: {_tail(active_probe.stderr) or 'connection error'}")
            return 1
        if "ORBIT_DB_UNINSPECTABLE" in active_probe.stdout:
            reporter(
                "fail",
                "check workbench",
                "existing workspace database cannot be inspected (backend venv missing); refusing to overwrite",
            )
            return 1
        active_info = _parse_last_json(active_probe.stdout)
        active_runs = active_info.get("active") if isinstance(active_info, dict) else []
        if active_runs:
            ids = ", ".join(f"{item.get('id')} ({item.get('status')})" for item in active_runs if isinstance(item, dict))
            reporter(
                "fail",
                "check workbench",
                f"active training run(s) exist ({ids}); refusing to replace code, sync deps or start another backend",
            )
            return 1

        # 4a. Upload only git-tracked files plus frontend/dist.
        if not (repo_root / "frontend" / "dist" / "index.html").is_file():
            reporter(
                "fail",
                "upload code + frontend",
                "frontend/dist/index.html is missing; build it first with: cd frontend && npm run build",
            )
            return 1
        workspace_path = Path(
            os.environ.get("ORBIT_WORKSPACE") or (Path.home() / "orbit-workspace")
        ).expanduser()
        try:
            entries, exclude_patterns = collect_upload_entries(
                repo_root, runner, workspace=workspace_path, dist_dir=repo_root / "frontend" / "dist"
            )
        except CloudError as exc:
            reporter("fail", "upload code + frontend", str(exc))
            return 1
        list_path = _write_upload_list(entries)
        try:
            rsync_args = build_rsync_argv(
                target,
                key,
                known_hosts=known_hosts,
                source=str(repo_root.resolve()) + "/",
                destination=f"{target.destination}:{code_dir}/",
                excludes=exclude_patterns,
                files_from=list_path,
                heartbeat=heartbeat,
            )
            upload = runner.run(rsync_args, timeout=1800.0)
        finally:
            list_path.unlink(missing_ok=True)
        if upload.returncode != 0:
            reporter("fail", "upload code + frontend", f"rsync failed: {_tail(upload.stderr)}")
            return 1
        reporter("done", "upload code + frontend", f"{len(entries)} tracked/built files -> {code_dir}")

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
            known_hosts=known_hosts,
            timeout=30.0,
            heartbeat=heartbeat,
        )
        if _is_ssh_failure(marker):
            reporter("fail", "install dependencies", f"ssh connection failed: {_tail(marker.stderr)}")
            return 1
        if marker.stdout.strip() == deps_hash:
            reporter("skip", "install dependencies", "lockfiles unchanged; dependencies already installed")
        else:
            install_cmd = _build_deps_install_command(state, platform, deps_hash)
            install = run_remote(
                runner, target, key, install_cmd, known_hosts=known_hosts, timeout=3600.0, heartbeat=heartbeat
            )
            if _is_ssh_failure(install):
                reporter("fail", "install dependencies", f"ssh connection failed: {_tail(install.stderr)}")
                return 1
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
        start = run_remote(
            runner, target, key, _build_start_command(state, remote_port),
            known_hosts=known_hosts, timeout=30.0, heartbeat=heartbeat,
        )
        if _is_ssh_failure(start):
            reporter("fail", "start workbench", f"ssh connection failed: {_tail(start.stderr)}")
            return 1
        if start.returncode != 0:
            reporter("fail", "start workbench", f"start command failed: {_tail(start.stderr or start.stdout)}")
            return 1
        healthy = False
        for attempt in range(health_attempts):
            probe = run_remote(
                runner, target, key, health_cmd, known_hosts=known_hosts, timeout=30.0, heartbeat=heartbeat
            )
            if _is_ssh_failure(probe):
                reporter("fail", "start workbench", f"ssh connection failed: {_tail(probe.stderr)}")
                return 1
            if "ORBIT_HEALTH_OK" in probe.stdout:
                healthy = True
                break
            if attempt + 1 < health_attempts:
                sleep(health_delay)
        if not healthy:
            tail_res = run_remote(
                runner, target, key, f"tail -n 20 {q(state.log_file)} 2>/dev/null || true",
                known_hosts=known_hosts, timeout=20.0,
            )
            extra = f"; log tail: {_tail(tail_res.stdout)}" if tail_res.stdout.strip() else ""
            reporter(
                "fail",
                "start workbench",
                f"backend did not become healthy on 127.0.0.1:{remote_port}{extra}",
            )
            return 1
        reporter("done", "start workbench", f"listening on 127.0.0.1:{remote_port} (log {state.log_file})")

    # 5. Local auto-reconnecting tunnel, handling changed ports.
    save_instance(state, home)
    if use_tunnel:
        if (
            existing is not None
            and existing.instance_id == state.instance_id
            and (existing.local_port != state.local_port or existing.remote_port != state.remote_port)
        ):
            if tunnels.running_pid(existing) is not None:
                status, detail = tunnels.stop(existing)
                reporter(status, "tunnel", f"stopped previous tunnel to apply new ports: {detail}")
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
    stability_seconds: float = PULL_STABILITY_SECONDS,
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
    known_hosts = state.known_hosts(home)
    heartbeat = (platform.ssh_heartbeat_interval, platform.ssh_heartbeat_count)

    tunnel_pid = tunnels.running_pid(state)
    if tunnel_pid is not None:
        reporter("done", "tunnel", f"running (pid {tunnel_pid}) -> http://localhost:{state.local_port}/")
    else:
        reporter("skip", "tunnel", "not running (run `orbit-cloud up` to reconnect)")

    health = run_remote(
        runner, target, key, _health_probe_command(state, state.remote_port),
        known_hosts=known_hosts, timeout=20.0, heartbeat=heartbeat,
    )
    if _is_ssh_failure(health):
        reporter("fail", "ssh", f"cannot reach {target.destination} (instance may be stopped or the network is down)")
        for note in platform.recycle_notes:
            reporter("note", "recycle", note)
        return 0
    if "ORBIT_HEALTH_OK" in health.stdout:
        reporter("done", "workbench", f"running on remote 127.0.0.1:{state.remote_port} (instance is billed while running)")
    else:
        reporter("skip", "workbench", "not responding on 127.0.0.1:%d" % state.remote_port)

    summary_cmd = _remote_python_command(state, SUMMARY_SCRIPT, f"{state.workspace_dir}/orbit.db")
    summary = run_remote(runner, target, key, summary_cmd, known_hosts=known_hosts, timeout=60.0, heartbeat=heartbeat)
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
        runner, target, key, f"df -Pk {q(state.data_disk)} | tail -n 1",
        known_hosts=known_hosts, timeout=20.0, heartbeat=heartbeat,
    )
    fields = disk.stdout.strip().split()
    if disk.returncode == 0 and len(fields) >= 4 and fields[3].isdigit():
        reporter("done", "disk", f"{state.data_disk}: {int(fields[3]) // (1024 * 1024)} GiB free")
    else:
        reporter("skip", "disk", f"could not read free space for {state.data_disk}")

    fp = _remote_fingerprint(runner, target, key, state, home, stability_seconds=stability_seconds)
    if fp is None:
        reporter("skip", "results", "could not fingerprint remote workspace")
    else:
        last_pull = _valid_last_pull(state)
        if last_pull is None:
            if state.last_pull:
                reporter("done", "results", "unpulled results: yes (previous pull directory is missing)")
            else:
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
        base = home / "pulls" / f"{state.instance_id}-{stamp}"
        if not base.exists():
            return base
        suffix = 2
        while (candidate := base.with_name(f"{base.name}-{suffix}")).exists():
            suffix += 1
        return candidate
    return dest.expanduser()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _local_artifact_stats(workspace: Path) -> tuple[int, int]:
    root = workspace / "artifacts"
    if not root.is_dir():
        return 0, 0
    count = 0
    total = 0
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            count += 1
            total += path.stat().st_size
    return count, total


def _verify_local_db(path: Path, expected_sha: str) -> None:
    if not path.is_file():
        raise CloudError("pulled database snapshot is missing")
    if _sha256_file(path) != expected_sha:
        raise CloudError("pulled database snapshot failed sha256 verification")
    con = sqlite3.connect(str(path))
    try:
        row = con.execute("PRAGMA integrity_check").fetchone()
    finally:
        con.close()
    if not row or row[0] != "ok":
        raise CloudError(f"pulled database failed integrity_check: {row}")


def cmd_pull(
    *,
    instance_id: str | None = None,
    dest: Path | None = None,
    platform: CompsharePlatform = COMPSHARE,
    home: Path | None = None,
    runner: Runner | None = None,
    reporter: Reporter = print_reporter,
    stability_seconds: float = PULL_STABILITY_SECONDS,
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
    known_hosts = state.known_hosts(home)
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

    snapshot_path = f"{state.run_dir}/pull-snapshots/orbit-{secrets.token_hex(8)}.db"
    prep_cmd = _remote_python_command(
        state, PULL_PREP_SCRIPT, state.workspace_dir, snapshot_path, f"{stability_seconds}"
    )
    prep = run_remote(runner, target, key, prep_cmd, known_hosts=known_hosts, timeout=180.0, heartbeat=heartbeat)
    if prep.returncode != 0:
        parsed_err = _parse_last_json(prep.stdout)
        reason = (
            parsed_err.get("error")
            if isinstance(parsed_err, dict) and parsed_err.get("error")
            else (_tail(prep.stderr or prep.stdout) or "remote snapshot failed")
        )
        reporter("fail", "pull", f"could not snapshot remote database: {reason}")
        return 1
    parsed = _parse_last_json(prep.stdout)
    if parsed is None or "fingerprint" not in parsed:
        reporter("fail", "pull", "remote snapshot returned no fingerprint")
        return 1
    fingerprint = parsed["fingerprint"]
    db_sha = parsed.get("db_sha256")
    unstable = [str(item) for item in (parsed.get("unstable") or [])]
    stable_files = int(parsed.get("stable_files") or 0)
    stable_bytes = int(parsed.get("stable_bytes") or 0)
    remote_snapshot = parsed.get("snapshot_path")

    try:
        destination.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        reporter("fail", "pull", f"cannot create {destination}: {exc}")
        return 1

    pull_excludes = (
        "/orbit.db",
        "/orbit.db-wal",
        "/orbit.db-shm",
        "*.db-wal",
        "*.db-shm",
        "/locks",
        ".orbit-*.tmp",
    ) + tuple(f"/{rel}" for rel in unstable)
    try:
        if unstable:
            reporter("note", "pull", f"excluding {len(unstable)} file(s) still being written")
        rsync_args = build_rsync_argv(
            target,
            key,
            known_hosts=known_hosts,
            source=f"{target.destination}:{state.workspace_dir}/",
            destination=str(destination / "workspace") + "/",
            excludes=pull_excludes,
            delete=False,
            heartbeat=heartbeat,
        )
        result = runner.run(rsync_args, timeout=3600.0)
        if result.returncode != 0:
            raise CloudError(f"rsync failed: {_tail(result.stderr or result.stdout)}")

        if db_sha:
            if not remote_snapshot:
                raise CloudError("remote snapshot path missing from prepare result")
            (destination / "workspace").mkdir(parents=True, exist_ok=True)
            snap_args = build_rsync_argv(
                target,
                key,
                known_hosts=known_hosts,
                source=f"{target.destination}:{remote_snapshot}",
                destination=str(destination / "workspace" / "orbit.db"),
                delete=False,
                heartbeat=heartbeat,
            )
            snap_result = runner.run(snap_args, timeout=1800.0)
            if snap_result.returncode != 0:
                raise CloudError(f"database snapshot rsync failed: {_tail(snap_result.stderr or snap_result.stdout)}")
            _verify_local_db(destination / "workspace" / "orbit.db", str(db_sha))
            reporter("done", "database snapshot", "online backup verified (integrity_check ok)")
        else:
            reporter("skip", "database snapshot", "no remote orbit.db yet")

        for suffix in ("-wal", "-shm"):
            stray = destination / "workspace" / f"orbit.db{suffix}"
            if stray.exists():
                raise CloudError(f"unexpected SQLite sidecar copied: {stray.name}")
        local_files, local_bytes = _local_artifact_stats(destination / "workspace")
        if (local_files, local_bytes) != (stable_files, stable_bytes):
            raise CloudError(
                "partial pull: artifact files do not match the remote snapshot "
                f"({local_files} files/{local_bytes} bytes vs expected {stable_files}/{stable_bytes})"
            )

        post_fp = _remote_fingerprint(
            runner, target, key, state, home, stability_seconds=stability_seconds
        )
        changed_during_pull = bool(
            post_fp is not None and post_fp.get("fingerprint") != fingerprint
        )
        info = {
            "instance": target.instance_id,
            "host": target.host,
            "user": target.user,
            "port": target.port,
            "pulled_at": utcnow_iso(),
            "remote_workspace": state.workspace_dir,
            "fingerprint": fingerprint,
            "db_sha256": db_sha,
            "unstable_excluded": unstable,
            "changed_during_pull": changed_during_pull,
        }
        (destination / "pull-info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        state.last_pull = {
            "at": info["pulled_at"],
            "local_dir": str(destination),
            "fingerprint": fingerprint,
        }
        save_instance(state, home)
        if changed_during_pull:
            reporter("note", "pull", "remote workspace changed during pull; run pull again for the newer state")
    except (CloudError, OSError, sqlite3.Error) as exc:
        shutil.rmtree(destination, ignore_errors=True)
        reporter("fail", "pull", str(exc))
        return 1
    finally:
        if remote_snapshot:
            run_remote(
                runner, target, key, f"rm -f {q(str(remote_snapshot))}",
                known_hosts=known_hosts, timeout=20.0, heartbeat=heartbeat,
            )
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
    sleep: Callable[[float], None] = time.sleep,
    stop_wait_attempts: int = 30,
    stop_wait_delay: float = 1.0,
    stability_seconds: float = PULL_STABILITY_SECONDS,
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
    known_hosts = state.known_hosts(home)
    heartbeat = (platform.ssh_heartbeat_interval, platform.ssh_heartbeat_count)

    active = _remote_active_runs(runner, target, key, state, home)
    if active is None:
        reporter("fail", "down", f"cannot reach or inspect {target.destination}; nothing was shut down")
        return 1
    if active:
        ids = ", ".join(f"{item.get('id')} ({item.get('status')})" for item in active if isinstance(item, dict))
        if yes:
            reporter("skip", "stop active runs", f"--yes given; stopping active runs: {ids}")
        else:
            answer = confirm(
                f"Active training run(s): {ids}. Type 'yes' to stop them through the API, pull results and continue: "
            )
            if answer.strip().lower() != "yes":
                reporter("skip", "stop active runs", "cancelled; active runs were not stopped and nothing was shut down")
                return 1
            reporter("done", "stop active runs", "confirmed stopping active runs")
        stop_cmd = _remote_python_command(
            state, STOP_RUNS_SCRIPT, f"{state.workspace_dir}/orbit.db", str(state.remote_port)
        )
        stop_res = run_remote(runner, target, key, stop_cmd, known_hosts=known_hosts, timeout=120.0, heartbeat=heartbeat)
        stop_parsed = _parse_last_json(stop_res.stdout)
        if stop_res.returncode != 0 or stop_parsed is None or stop_parsed.get("errors"):
            errors = (
                "; ".join(str(item) for item in stop_parsed.get("errors", []))
                if isinstance(stop_parsed, dict)
                else (_tail(stop_res.stderr or stop_res.stdout) or "stop request failed")
            )
            reporter("fail", "stop active runs", f"could not stop active runs through the API: {errors}")
            return 1
        reporter(
            "done",
            "stop active runs",
            f"stop requested for {', '.join(stop_parsed.get('stopped') or []) or 'no runs'}; waiting",
        )
        still_active: list[dict[str, Any]] = active
        for attempt in range(stop_wait_attempts):
            current = _remote_active_runs(runner, target, key, state, home)
            if current is None:
                reporter("fail", "stop active runs", "lost contact while waiting for runs to stop; refusing to shut down")
                return 1
            still_active = current
            if not still_active:
                break
            if attempt + 1 < stop_wait_attempts:
                sleep(stop_wait_delay)
        if still_active:
            remaining = ", ".join(
                f"{item.get('id')} ({item.get('status')})" for item in still_active if isinstance(item, dict)
            )
            reporter("fail", "stop active runs", f"runs still active after wait: {remaining}; refusing to shut down")
            return 1
        reporter("done", "stop active runs", "all active runs stopped")

    fp = _remote_fingerprint(runner, target, key, state, home, stability_seconds=stability_seconds)
    if fp is None:
        reporter("fail", "down", f"cannot fingerprint {target.destination}; nothing was shut down")
        return 1
    previous = _valid_last_pull(state)
    if previous is not None and previous.get("fingerprint") == fp.get("fingerprint"):
        reporter("skip", "pull", f"results already pulled to {previous.get('local_dir')}")
    else:
        if state.last_pull is not None and previous is None:
            reporter("note", "pull", "previous pull directory is missing; pulling results again")
        reporter("done", "down", "pulling results before shutdown")
        rc = cmd_pull(
            instance_id=state.instance_id,
            platform=platform,
            home=home,
            runner=runner,
            reporter=reporter,
            stability_seconds=stability_seconds,
        )
        if rc != 0:
            reporter("fail", "down", "results were not pulled; refusing to shut down")
            return 1
        state = load_instance(state.instance_id, home)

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

    # Re-check after confirmation: trust only an existing pull directory whose
    # fingerprint still matches the remote workspace.
    verified_pull = _valid_last_pull(state)
    if verified_pull is None:
        reporter("fail", "down", "previous pull directory is missing or invalid; refusing to shut down")
        return 1
    recheck = _remote_fingerprint(runner, target, key, state, home, stability_seconds=stability_seconds)
    if recheck is None:
        reporter("fail", "down", "cannot re-check remote fingerprint; refusing to shut down")
        return 1
    if recheck.get("fingerprint") != verified_pull.get("fingerprint"):
        reporter(
            "fail",
            "down",
            "remote workspace changed after results were pulled; refusing to shut down "
            "(run `orbit-cloud pull` and retry)",
        )
        return 1
    reporter("done", "verify pull", f"results pulled and up to date at {verified_pull.get('local_dir')}")

    status, detail = tunnels.stop(state)
    reporter(status, "tunnel", detail)

    shutdown = run_remote(
        runner,
        target,
        key,
        platform.shutdown_remote_command,
        known_hosts=known_hosts,
        timeout=20.0,
        heartbeat=heartbeat,
    )
    if shutdown.returncode != 0 or "ORBIT_SHUTDOWN_REQUESTED" not in shutdown.stdout:
        reason = _tail(shutdown.stderr or shutdown.stdout) or f"exit code {shutdown.returncode}"
        if "ORBIT_SHUTDOWN_MISSING" in shutdown.stdout:
            reason = "`shutdown` command is not available on the instance"
        reporter(
            "fail",
            "shutdown",
            f"shutdown was not started ({reason}); use the {platform.display_name} console to shut it down "
            "and verify the instance shows 已关机 (stopped)",
        )
        return 1
    state.last_shutdown = {"at": utcnow_iso()}
    save_instance(state, home)
    reporter(
        "done",
        "shutdown",
        "shutdown requested; verify in the Compshare console that the instance shows 已关机 (stopped) — "
        "if it is still running, use the console 关机 button (billing continues while running)",
    )
    return 0
