"""Implementation of ``orbit-cloud up|status|pull|down``."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import re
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
from orbit_backend.cloud.frontend_build import inspect_frontend_build
from orbit_backend.cloud.platform import COMPSHARE, CompsharePlatform
from orbit_backend.cloud.ssh import (
    CommandResult,
    HostKeyConfirmer,
    Runner,
    build_rsync_argv,
    forget_host_key,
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

ACTIVE_JOBS_SCRIPT = (
    "import fcntl, glob, json, os, sqlite3, sys\n"
    "path = sys.argv[1]\n"
    "ws = os.path.dirname(path)\n"
    "active = []\n"
    "exists = os.path.exists(path)\n"
    "if exists:\n"
    "    con = sqlite3.connect(path, timeout=30)\n"
    "    runs = con.execute(\"SELECT id, status FROM experiment_runs WHERE status IN ('starting','running','paused','stopping')\").fetchall()\n"
    "    evals = con.execute(\"SELECT id, status FROM evaluations WHERE status = 'running'\").fetchall()\n"
    "    active += [{'id': r[0], 'status': r[1], 'kind': 'run'} for r in runs]\n"
    "    active += [{'id': e[0], 'status': e[1], 'kind': 'evaluation'} for e in evals]\n"
    "for lock in sorted(glob.glob(os.path.join(ws, 'artifacts', '*/exports/*/work/engine.lock'))):\n"
    "    try:\n"
    "        handle = open(lock, 'r+', encoding='utf-8')\n"
    "    except OSError:\n"
    "        continue\n"
    "    try:\n"
    "        try:\n"
    "            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
    "        except BlockingIOError:\n"
    "            export_id = os.path.basename(os.path.dirname(os.path.dirname(lock)))\n"
    "            active.append({'id': export_id, 'status': 'running', 'kind': 'export'})\n"
    "        else:\n"
    "            fcntl.flock(handle, fcntl.LOCK_UN)\n"
    "    finally:\n"
    "        handle.close()\n"
    "print(json.dumps({'exists': exists, 'active': active}))\n"
)

BACKEND_PID_SCRIPT = (
    "import os, subprocess, sys\n"
    "MARKER = 'orbit_backend.main:app'\n"
    "try:\n"
    "    pid = int(open(sys.argv[1], encoding='utf-8').read().strip())\n"
    "except Exception:\n"
    "    sys.exit(0)\n"
    "if pid <= 1:\n"
    "    sys.exit(0)\n"
    "try:\n"
    "    os.kill(pid, 0)\n"
    "except OSError:\n"
    "    sys.exit(0)\n"
    "cmdline = b''\n"
    "try:\n"
    "    with open(f'/proc/{pid}/cmdline', 'rb') as handle:\n"
    "        cmdline = handle.read()\n"
    "except OSError:\n"
    "    cmdline = b''\n"
    "if cmdline:\n"
    "    if MARKER.encode() in cmdline:\n"
    "        print('ORBIT_BACKEND_PID_ALIVE')\n"
    "    sys.exit(0)\n"
    "try:\n"
    "    out = subprocess.run(['ps', '-p', str(pid), '-o', 'args='], capture_output=True, text=True, timeout=5).stdout\n"
    "except Exception:\n"
    "    out = ''\n"
    "if out and MARKER in out:\n"
    "    print('ORBIT_BACKEND_PID_ALIVE')\n"
)

PRUNE_SCRIPT = (
    "import json, os, sys\n"
    "code_dir, manifest = sys.argv[1], sys.argv[2]\n"
    "with open(manifest, encoding='utf-8') as handle:\n"
    "    expected = set(line.strip() for line in handle if line.strip())\n"
    "protected = {'.venv', 'node_modules', '__pycache__'}\n"
    "removed = []\n"
    "for dirpath, dirnames, filenames in os.walk(code_dir, topdown=True):\n"
    "    dirnames[:] = [d for d in dirnames if d not in protected and not d.startswith('.venv-')]\n"
    "    for name in filenames:\n"
    "        full = os.path.join(dirpath, name)\n"
    "        rel = os.path.relpath(full, code_dir).replace(os.sep, '/')\n"
    "        if rel not in expected:\n"
    "            try:\n"
    "                os.remove(full)\n"
    "                removed.append(rel)\n"
    "            except OSError:\n"
    "                pass\n"
    "for dirpath, dirnames, filenames in os.walk(code_dir, topdown=False):\n"
    "    base = os.path.basename(dirpath)\n"
    "    if base in protected or base.startswith('.venv-'):\n"
    "        continue\n"
    "    try:\n"
    "        if not os.listdir(dirpath):\n"
    "            os.rmdir(dirpath)\n"
    "    except OSError:\n"
    "        pass\n"
    "try:\n"
    "    os.remove(manifest)\n"
    "except OSError:\n"
    "    pass\n"
    "print(json.dumps({'removed': removed}))\n"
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
    "entries, unstable, stable_manifest = [], [], []\n"
    "stable_files, stable_bytes = 0, 0\n"
    "volatile_files, volatile_bytes = 0, 0\n"
    "now = time.time()\n"
    "def is_volatile(name):\n"
    "    return (\n"
    "        name == 'live.json'\n"
    "        or name.endswith('.tmp')\n"
    "        or name.endswith('.log')\n"
    "        or name == 'metrics.jsonl'\n"
    "        or 'tfevents' in name\n"
    "        or name.startswith('events.out.tfevents')\n"
    "    )\n"
    "if os.path.isdir(art_root):\n"
    "    for dirpath, dirnames, filenames in os.walk(art_root):\n"
    "        dirnames.sort()\n"
    "        filenames.sort()\n"
    "        for name in filenames:\n"
    "            full = os.path.join(dirpath, name)\n"
    "            if os.path.islink(full) or not os.path.isfile(full):\n"
    "                continue\n"
    "            rel = os.path.relpath(full, ws).replace(os.sep, '/')\n"
    "            try:\n"
    "                st = os.stat(full)\n"
    "            except OSError:\n"
    "                continue\n"
    "            if is_volatile(name):\n"
    "                volatile_files += 1\n"
    "                volatile_bytes += st.st_size\n"
    "                continue\n"
    "            if stability > 0 and (now - st.st_mtime) < stability:\n"
    "                unstable.append(rel)\n"
    "            else:\n"
    "                stable_files += 1\n"
    "                stable_bytes += st.st_size\n"
    "                stable_manifest.append(f'{rel}:{st.st_size}')\n"
    "            entries.append(f'{rel}:{st.st_size}:{st.st_mtime_ns}')\n"
    "art_hash = hashlib.sha256('\\n'.join(entries).encode()).hexdigest()\n"
    "manifest_hash = hashlib.sha256('\\n'.join(sorted(stable_manifest)).encode()).hexdigest()\n"
    "fp = hashlib.sha256(f'db:{db_sha or \"none\"};artifacts:{art_hash}'.encode()).hexdigest()\n"
    "print(json.dumps({'fingerprint': fp, 'db_sha256': db_sha, 'snapshot_path': snapshot_path, 'unstable': unstable, 'stable_files': stable_files, 'stable_bytes': stable_bytes, 'stable_manifest_hash': manifest_hash, 'volatile_files': volatile_files, 'volatile_bytes': volatile_bytes}))\n"
)

ENGINE_LOCK_SCRIPT = (
    "import fcntl, glob, json, os, sys\n"
    "workspace = sys.argv[1]\n"
    "paths = []\n"
    "gpu_lock = os.path.join(workspace, 'locks', 'gpu.lock')\n"
    "if os.path.isfile(gpu_lock):\n"
    "    paths.append(gpu_lock)\n"
    "for pattern in ('*/experiments/*/runs/*/engine.lock', '*/evaluations/*/work/engine.lock', '*/exports/*/work/engine.lock'):\n"
    "    paths.extend(sorted(glob.glob(os.path.join(workspace, 'artifacts', pattern))))\n"
    "held = []\n"
    "for path in paths:\n"
    "    try:\n"
    "        handle = open(path, 'r+', encoding='utf-8')\n"
    "    except OSError:\n"
    "        continue\n"
    "    try:\n"
    "        try:\n"
    "            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
    "        except BlockingIOError:\n"
    "            held.append(path)\n"
    "        else:\n"
    "            fcntl.flock(handle, fcntl.LOCK_UN)\n"
    "    finally:\n"
    "        handle.close()\n"
    "print(json.dumps({'held': held}))\n"
)


REMOTE_TOOLS_PROBE_COMMAND = (
    'has_lib() { if command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -Fq "$1"; then return 0; fi; '
    'ls /usr/lib/*/"$1" /usr/lib/"$1" /lib/*/"$1" /lib64/"$1" /usr/lib64/"$1" 2>/dev/null | grep -Fq "$1"; }; '
    'missing=""; '
    'if ! command -v rsync >/dev/null 2>&1; then missing="$missing rsync"; fi; '
    'has_lib libEGL.so.1 || missing="$missing libegl1"; '
    'has_lib libGL.so.1 || missing="$missing libgl1"; '
    'has_lib libOpenGL.so.0 || missing="$missing libopengl0"; '
    'if has_lib libEGL_nvidia.so.0; then '
    'if ls /usr/share/glvnd/egl_vendor.d/*nvidia* >/dev/null 2>&1 || '
    'grep -Fq libEGL_nvidia.so.0 /usr/share/glvnd/egl_vendor.d/*.json >/dev/null 2>&1; '
    'then nvidia_egl=present; else nvidia_egl=missing; fi; '
    'else nvidia_egl=no-driver; fi; '
    'if command -v apt-get >/dev/null 2>&1; then apt=yes; else apt=no; fi; '
    'echo "ORBIT_TOOLS_MISSING:$missing"; '
    'echo "ORBIT_APT_GET:$apt"; '
    'echo "ORBIT_UID:$(id -u 2>/dev/null || echo unknown)"; '
    'echo "ORBIT_NVIDIA_EGL:$nvidia_egl"'
)
REMOTE_TOOL_PACKAGES: dict[str, str] = {
    "rsync": "rsync",
    "libegl1": "libegl1",
    "libgl1": "libgl1",
    "libopengl0": "libopengl0",
}
NVIDIA_EGL_VENDOR_PATH = "/usr/share/glvnd/egl_vendor.d/10_nvidia.json"
NVIDIA_EGL_VENDOR_JSON = '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}'


def _parse_remote_tools_probe(stdout: str) -> tuple[list[str], str, str, str] | None:
    missing_line: str | None = None
    apt_line: str | None = None
    uid_line: str | None = None
    nvidia_line: str | None = None
    for raw in stdout.splitlines():
        line = raw.strip()
        if line.startswith("ORBIT_TOOLS_MISSING:"):
            missing_line = line.split(":", 1)[1]
        elif line.startswith("ORBIT_APT_GET:"):
            apt_line = line.split(":", 1)[1].strip()
        elif line.startswith("ORBIT_UID:"):
            uid_line = line.split(":", 1)[1].strip()
        elif line.startswith("ORBIT_NVIDIA_EGL:"):
            nvidia_line = line.split(":", 1)[1].strip()
    if missing_line is None or apt_line is None or uid_line is None or nvidia_line is None:
        return None
    missing = [token for token in missing_line.split() if token]
    if any(token not in REMOTE_TOOL_PACKAGES for token in missing):
        return None
    if nvidia_line not in ("present", "missing", "no-driver"):
        return None
    return missing, apt_line, uid_line, nvidia_line


def _remote_tools_install_command(missing: list[str]) -> str:
    packages = " ".join(REMOTE_TOOL_PACKAGES[name] for name in missing)
    return (
        "set -e; export DEBIAN_FRONTEND=noninteractive; "
        "if ! command -v apt-get >/dev/null 2>&1; then echo ORBIT_APT_MISSING; exit 127; fi; "
        'if [ "$(id -u)" != "0" ]; then echo ORBIT_NOT_ROOT; exit 126; fi; '
        f"apt-get update; apt-get install -y --no-install-recommends {packages}"
    )


def _nvidia_egl_vendor_write_command() -> str:
    tmp = q(f"{NVIDIA_EGL_VENDOR_PATH}.tmp")
    dest = q(NVIDIA_EGL_VENDOR_PATH)
    return (
        "set -e; "
        'if [ "$(id -u)" != "0" ]; then echo ORBIT_NOT_ROOT; exit 126; fi; '
        f"mkdir -p {q('/usr/share/glvnd/egl_vendor.d')}; "
        f"printf '%s\\n' {q(NVIDIA_EGL_VENDOR_JSON)} > {tmp}; "
        f"mv {tmp} {dest}; "
        "echo ORBIT_NVIDIA_EGL_WRITTEN"
    )


MUJOCO_EGL_CHECK_SCRIPT = (
    "import mujoco\n"
    "print('ORBIT_MUJOCO_IMPORT_OK', getattr(mujoco, '__version__', '?'), flush=True)\n"
    "ctx = mujoco.GLContext(16, 16)\n"
    "try:\n"
    "    ctx.make_current()\n"
    "    print('ORBIT_EGL_CONTEXT_OK', flush=True)\n"
    "finally:\n"
    "    ctx.free()\n"
)


def _mujoco_egl_check_command(state: InstanceState) -> str:
    backend_python = q(state.backend_python)
    script = q(MUJOCO_EGL_CHECK_SCRIPT)
    return (
        f"if [ -x {backend_python} ]; then PY={backend_python}; "
        "elif command -v python3 >/dev/null 2>&1; then PY=python3; "
        "else echo ORBIT_NO_PYTHON; exit 127; fi; "
        f'MUJOCO_GL=egl "$PY" -c {script}; '
        "code=$?; echo ORBIT_MUJOCO_IMPORT_RC:$code; exit $code"
    )


def _mujoco_egl_outcome(result: CommandResult) -> tuple[str, str]:
    stdout = result.stdout or ""
    combined = stdout + "\n" + (result.stderr or "")
    version = ""
    for line in stdout.splitlines():
        if "ORBIT_MUJOCO_IMPORT_OK" in line:
            parts = line.split()
            if len(parts) > 1:
                version = parts[1]
    imported = "ORBIT_MUJOCO_IMPORT_OK" in stdout
    egl_ok = "ORBIT_EGL_CONTEXT_OK" in stdout
    if result.returncode == 0 and imported and egl_ok:
        detail = (
            f"import mujoco and EGL context creation succeeded (version {version})"
            if version
            else "import mujoco and EGL context creation succeeded"
        )
        return "ok", detail
    if "ORBIT_NO_PYTHON" in stdout:
        return "no_python", "no Python interpreter on the instance"
    if not imported and ("ModuleNotFoundError" in combined or "No module named" in combined):
        return "missing", "mujoco module is not installed in the remote Python yet"
    detail = _tail(result.stderr or result.stdout) or f"exit code {result.returncode}"
    if imported and not egl_ok:
        return "egl_failed", detail
    return "failed", detail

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
    return result.returncode in (255, 124, 130)


def _remote_python_command(state: InstanceState, script: str, *args: str) -> str:
    joined_args = (" " + " ".join(q(arg) for arg in args)) if args else ""
    primary = f"{q(state.backend_python)} -c {q(script)}{joined_args}"
    fallback = f"python3 -c {q(script)}{joined_args}"
    return (
        f"if [ -x {q(state.backend_python)} ]; then {primary}; "
        f"elif command -v python3 >/dev/null 2>&1; then {fallback}; "
        "else echo ORBIT_NO_PYTHON; exit 127; fi"
    )


def _health_probe_command(state: InstanceState, remote_port: int) -> str:
    url = f"http://127.0.0.1:{int(remote_port)}/health"
    return _remote_python_command(state, HEALTH_SCRIPT, url)


def _backend_pid_probe_command(state: InstanceState) -> str:
    inner = _remote_python_command(state, BACKEND_PID_SCRIPT, state.pid_file)
    return f"if [ -s {q(state.pid_file)} ]; then {inner}; fi"


def _build_start_command(state: InstanceState, remote_port: int) -> str:
    env_vars = {
        "ORBIT_WORKSPACE": state.workspace_dir,
        "ORBIT_HOST": "127.0.0.1",
        "ORBIT_FRONTEND_DIR": state.frontend_dist,
        "ORBIT_ENGINE_ROOT": state.engine_dir,
        "ORBIT_ENGINE_PYTHON": state.engine_python,
        "ORBIT_CLOUD_WORKBENCH": "1",
        "MUJOCO_GL": "egl",
        "GIT_PYTHON_REFRESH": "quiet",
    }
    env_prefix = " ".join(f"{name}={q(value)}" for name, value in env_vars.items())
    return (
        f"cd {q(state.backend_dir)} || exit 1; "
        f"nohup setsid env {env_prefix} {q(state.backend_python)} -m uvicorn "
        f"orbit_backend.main:app --host 127.0.0.1 --port {int(remote_port)} "
        f">> {q(state.log_file)} 2>&1 < /dev/null & echo $! > {q(state.pid_file)}"
    )


def _deps_check_command(state: InstanceState, deps_hash: str) -> str:
    return (
        f"if [ \"$(cat {q(state.deps_marker_file)} 2>/dev/null)\" = {q(deps_hash)} ] && "
        f"{q(state.backend_python)} -c 'import sqlite3' >/dev/null 2>&1 && "
        f"{q(state.engine_python)} -c 'import sqlite3' >/dev/null 2>&1; "
        "then echo ORBIT_DEPS_OK; fi"
    )


def _build_deps_install_command(
    state: InstanceState,
    platform: CompsharePlatform,
    deps_hash: str,
) -> str:
    mirror = " ".join(f"{name}={q(value)}" for name, value in platform.mirror_env().items())
    python = q(platform.python_version)
    backend_venv = q(f"{state.backend_dir}/.venv")
    engine_venv = q(f"{state.engine_dir}/.venv")
    return (
        "set -e; "
        'export PATH="$HOME/.local/bin:$PATH"; '
        f"if ! command -v uv >/dev/null 2>&1; then {platform.uv_install_command}; fi; "
        f"uv python install {python}; "
        f"if ! {q(state.backend_python)} -c 'import sqlite3' >/dev/null 2>&1; then rm -rf {backend_venv}; fi; "
        f"cd {q(state.backend_dir)} && {mirror} uv sync --frozen --no-dev --python {python}; "
        f"if ! {q(state.engine_python)} -c 'import sqlite3' >/dev/null 2>&1; then rm -rf {engine_venv}; fi; "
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


def _remote_active_jobs(
    runner: Runner,
    target: SshTarget,
    key: Path,
    state: InstanceState,
    home: Path,
) -> tuple[list[dict[str, Any]] | None, str]:
    db_path = f"{state.workspace_dir}/orbit.db"
    command = _remote_python_command(state, ACTIVE_JOBS_SCRIPT, db_path)
    result = run_remote(runner, target, key, command, known_hosts=state.known_hosts(home), timeout=60.0)
    if _is_ssh_failure(result):
        return None, "ssh connection failed"
    if result.returncode != 0:
        if "ORBIT_NO_PYTHON" in result.stdout:
            return None, "no python interpreter on the instance"
        return None, _tail(result.stderr or result.stdout) or f"exit code {result.returncode}"
    parsed = _parse_last_json(result.stdout)
    if parsed is None:
        return None, "unrecognized response"
    active = parsed.get("active")
    return (active if isinstance(active, list) else []), ""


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


def _write_manifest(entries: list[str]) -> Path:
    fd, name = tempfile.mkstemp(prefix="orbit-cloud-manifest-", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(entry + "\n")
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


def cmd_forget_host(
    ssh_command: str,
    *,
    home: Path | None = None,
    reporter: Reporter = print_reporter,
) -> int:
    home = home if home is not None else state_home()
    try:
        target = parse_ssh_command(ssh_command)
    except CloudError as exc:
        reporter("fail", "forget host", str(exc))
        return 1
    known_hosts = home / "known_hosts"
    try:
        removed = forget_host_key(known_hosts, target)
    except OSError as exc:
        reporter("fail", "forget host", f"could not update {known_hosts}: {exc}")
        return 1
    if removed:
        reporter(
            "done",
            "forget host",
            f"removed pinned host key for {target.host}:{target.port}; the next `orbit-cloud up` will ask to confirm the new key",
        )
    else:
        reporter("skip", "forget host", f"no pinned host key for {target.host}:{target.port}")
    return 0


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
    use_system_disk: bool = False,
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

    # 3. Data disk check + remote directory layout. A system-disk fallback
    # (/root/orbit-rw) is only used with the explicit --use-system-disk opt-in
    # and never silently: data there is lost on recycle or release.
    min_free_kb = platform.min_free_gb * 1024 * 1024

    def _probe_free_kb(mount: str) -> tuple[int | None, str | None]:
        probe = f"if [ -d {q(mount)} ]; then df -Pk {q(mount)} | tail -n 1; fi"
        res = run_remote(runner, target, key, probe, known_hosts=known_hosts, timeout=30.0, heartbeat=heartbeat)
        if _is_ssh_failure(res):
            return None, f"ssh connection failed: {_tail(res.stderr) or 'connection error'}"
        line = next((ln.strip() for ln in reversed(res.stdout.splitlines()) if ln.strip()), "")
        fields = line.split()
        if res.returncode != 0 or len(fields) < 4 or not fields[3].isdigit():
            return None, None
        return int(fields[3]), None

    selected_disk: str | None = None
    selected_free_gb = 0
    disk_lines: list[str] = []
    mounted_data_disk = False
    for candidate in platform.disk_candidates():
        available_kb, ssh_error = _probe_free_kb(candidate)
        if ssh_error is not None:
            reporter("fail", "check disk", ssh_error)
            return 1
        if available_kb is None:
            continue
        mounted_data_disk = True
        available_gb = available_kb // (1024 * 1024)
        if available_kb >= min_free_kb:
            selected_disk = candidate
            selected_free_gb = available_gb
            break
        disk_lines.append(f"{candidate}: {available_gb} GiB free (too small)")
    if selected_disk is None and not use_system_disk:
        recycle_warning = (
            "system disk data is lost when the instance is recycled (7 days after shutdown) or released; "
            "pull results before shutting down"
        )
        if mounted_data_disk:
            reason = (
                f"data disk is mounted but too small (need {platform.min_free_gb} GiB): "
                + "; ".join(disk_lines)
                + ". A /cloud mount with 0 GiB free usually means no data disk is attached. "
                "Attach a data disk in the Compshare console (华北二A / 上海二B), or explicitly opt in to use "
                f"the system disk with --use-system-disk or the Environment diagnostics checkbox ({recycle_warning})"
            )
        else:
            reason = (
                "no data disk attached (checked "
                + " / ".join(platform.disk_candidates())
                + "); attach one in the Compshare console (华北二A / 上海二B), or explicitly opt in to use "
                f"the system disk with --use-system-disk or the Environment diagnostics checkbox ({recycle_warning})"
            )
        reporter("fail", "check disk", reason)
        return 1
    system_disk_used = False
    if selected_disk is None:
        # Explicit opt-in fallback to the instance system disk (never /model).
        root_kb, ssh_error = _probe_free_kb("/")
        if ssh_error is not None:
            reporter("fail", "check disk", ssh_error)
            return 1
        if root_kb is None:
            reporter("fail", "check disk", "system disk / is not readable on the instance; cannot opt in to the system disk")
            return 1
        root_gb = root_kb // (1024 * 1024)
        if root_kb < min_free_kb:
            reporter(
                "fail",
                "check disk",
                f"system disk / is too small (need {platform.min_free_gb} GiB): {root_gb} GiB free",
            )
            return 1
        selected_disk = "/"
        selected_free_gb = root_gb
        system_disk_used = True

    if system_disk_used:
        home_base = "/root" if target.user == "root" else f"/home/{target.user}"
        remote_root = f"{home_base}/{platform.remote_root_name}"
    else:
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
    if system_disk_used:
        reporter(
            "note",
            "check disk",
            f"using the system disk at {remote_root} because no usable data disk is attached: data there is lost "
            "when the instance is recycled (7 days after shutdown) or released — pull results before shutting down",
        )
        reporter(
            "done",
            "check disk",
            f"system disk / ({selected_free_gb} GiB free), workspace at {workspace_dir}",
        )
    else:
        reporter("done", "check disk", f"{selected_disk} ({selected_free_gb} GiB free), workspace at {workspace_dir}")

    # 3b. Preflight remote tools needed by upload (rsync) and MuJoCo (libEGL/libGL/
    # libOpenGL + NVIDIA EGL vendor file), then verify `import mujoco` when possible.
    def _probe_remote_tools() -> tuple[list[str], str, str, str] | None:
        probe = run_remote(
            runner, target, key, REMOTE_TOOLS_PROBE_COMMAND,
            known_hosts=known_hosts, timeout=30.0, heartbeat=heartbeat,
        )
        if _is_ssh_failure(probe):
            reporter("fail", "check remote tools", f"ssh connection failed: {_tail(probe.stderr) or 'connection error'}")
            return None
        if probe.returncode != 0:
            reporter(
                "fail",
                "check remote tools",
                f"could not inspect remote tools: {_tail(probe.stderr or probe.stdout) or f'exit code {probe.returncode}'}",
            )
            return None
        parsed = _parse_remote_tools_probe(probe.stdout)
        if parsed is None:
            reporter(
                "fail",
                "check remote tools",
                f"could not inspect remote tools: {_tail(probe.stdout) or 'unrecognized response'}",
            )
            return None
        return parsed

    tools = _probe_remote_tools()
    if tools is None:
        return 1
    missing_tools, apt_available, remote_uid, nvidia_egl = tools
    described_tools = ", ".join(missing_tools)
    vendor_missing = nvidia_egl == "missing"
    if (missing_tools or vendor_missing) and remote_uid != "0":
        if missing_tools and vendor_missing:
            message = (
                f"missing remote tool(s): {described_tools} and NVIDIA EGL vendor file {NVIDIA_EGL_VENDOR_PATH}; "
                f"installing/configuring them requires root, but the remote user is not root (uid {remote_uid}) — "
                "use a root image or fix manually"
            )
        elif missing_tools:
            message = (
                f"missing remote tool(s): {described_tools}; installing them with apt requires root, but the "
                f"remote user is not root (uid {remote_uid}) — use a root image or install them manually"
            )
        else:
            message = (
                f"missing NVIDIA EGL vendor file {NVIDIA_EGL_VENDOR_PATH}; writing it requires root, but the "
                f"remote user is not root (uid {remote_uid}) — use a root image or configure it manually"
            )
        reporter("fail", "check remote tools", message)
        return 1
    if missing_tools:
        if apt_available != "yes":
            reporter(
                "fail",
                "check remote tools",
                f"missing remote tool(s): {described_tools}; apt-get is not available on the remote — "
                "install rsync/libegl1/libgl1/libopengl0 manually or use an image that provides apt",
            )
            return 1
        reporter(
            "note",
            "check remote tools",
            f"missing remote tool(s): {described_tools}; installing with apt-get",
        )
        tools_install = run_remote(
            runner, target, key, _remote_tools_install_command(missing_tools),
            known_hosts=known_hosts, timeout=600.0, heartbeat=heartbeat,
        )
        if _is_ssh_failure(tools_install):
            reporter(
                "fail",
                "check remote tools",
                f"ssh connection failed while installing {described_tools}: {_tail(tools_install.stderr) or 'connection error'}",
            )
            return 1
        if tools_install.returncode != 0:
            if "ORBIT_APT_MISSING" in tools_install.stdout:
                reason = "apt-get is not available on the remote"
            elif "ORBIT_NOT_ROOT" in tools_install.stdout:
                reason = "the remote user is not root"
            else:
                reason = _tail(tools_install.stderr or tools_install.stdout) or f"exit code {tools_install.returncode}"
            reporter("fail", "check remote tools", f"apt-get install failed for {described_tools}: {reason}")
            return 1
        reporter("done", "check remote tools", f"installed remote tool(s) via apt-get: {described_tools}")
    if vendor_missing:
        reporter(
            "note",
            "check remote tools",
            f"NVIDIA EGL vendor file missing; writing {NVIDIA_EGL_VENDOR_PATH} (library_path=libEGL_nvidia.so.0)",
        )
        vendor_write = run_remote(
            runner, target, key, _nvidia_egl_vendor_write_command(),
            known_hosts=known_hosts, timeout=30.0, heartbeat=heartbeat,
        )
        if _is_ssh_failure(vendor_write):
            reporter(
                "fail",
                "check remote tools",
                f"ssh connection failed while writing {NVIDIA_EGL_VENDOR_PATH}: {_tail(vendor_write.stderr) or 'connection error'}",
            )
            return 1
        if vendor_write.returncode != 0 or "ORBIT_NVIDIA_EGL_WRITTEN" not in vendor_write.stdout:
            if "ORBIT_NOT_ROOT" in vendor_write.stdout:
                reason = "the remote user is not root"
            else:
                reason = _tail(vendor_write.stderr or vendor_write.stdout) or f"exit code {vendor_write.returncode}"
            reporter("fail", "check remote tools", f"could not write {NVIDIA_EGL_VENDOR_PATH}: {reason}")
            return 1
        reporter(
            "done",
            "check remote tools",
            f"wrote NVIDIA EGL vendor file {NVIDIA_EGL_VENDOR_PATH} (library_path=libEGL_nvidia.so.0)",
        )
    if missing_tools or vendor_missing:
        rechecked = _probe_remote_tools()
        if rechecked is None:
            return 1
        if rechecked[0]:
            reporter(
                "fail",
                "check remote tools",
                f"remote tools are still missing after install: {', '.join(rechecked[0])}",
            )
            return 1
        if vendor_missing and rechecked[3] == "missing":
            reporter("fail", "check remote tools", f"{NVIDIA_EGL_VENDOR_PATH} is still missing after writing")
            return 1
    else:
        nvidia_detail = (
            "NVIDIA EGL vendor file present"
            if nvidia_egl == "present"
            else "no NVIDIA EGL driver (vendor file not needed)"
        )
        reporter(
            "done",
            "check remote tools",
            f"rsync, libEGL.so.1, libGL.so.1 and libOpenGL.so.0 are available; {nvidia_detail}",
        )

    # Early mujoco/EGL check is informative only: it must never block reconnecting to
    # an already running healthy workbench. A deploy verifies again with the backend
    # environment after dependencies are installed.
    mujoco_probe = run_remote(
        runner, target, key, _mujoco_egl_check_command(state),
        known_hosts=known_hosts, timeout=60.0, heartbeat=heartbeat,
    )
    if _is_ssh_failure(mujoco_probe):
        reporter(
            "note",
            "verify mujoco",
            f"early mujoco/EGL check could not run ({_tail(mujoco_probe.stderr) or 'ssh connection failed'}); "
            "continuing without blocking",
        )
    else:
        mujoco_outcome, mujoco_detail = _mujoco_egl_outcome(mujoco_probe)
        if mujoco_outcome == "ok":
            reporter("done", "verify mujoco", mujoco_detail)
        elif mujoco_outcome in ("missing", "no_python"):
            reporter("skip", "verify mujoco", f"{mujoco_detail}; will verify again after dependency install")
        elif mujoco_outcome == "egl_failed":
            reporter(
                "note",
                "verify mujoco",
                f"early EGL context check failed ({mujoco_detail}); not blocking reconnect — "
                "deploy verifies again with the backend environment before starting",
            )
        else:
            reporter(
                "note",
                "verify mujoco",
                f"early mujoco/EGL check failed ({mujoco_detail}); not blocking reconnect — "
                "deploy verifies again with the backend environment before starting",
            )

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
        reporter("skip", "prune remote code", "workbench already running; code left untouched")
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
        # No backend process is alive (verified by pid + cmdline above) and the
        # health endpoint is down. Stale 'running' rows in the DB (e.g. after a
        # crash/reboot) must not deadlock deployment: start the backend and let
        # its startup recovery reconcile them.

        # 4a. Upload only git-tracked files plus frontend/dist.
        build_info = inspect_frontend_build(repo_root)
        if build_info["status"] != "ok":
            reporter("fail", "upload code + frontend", str(build_info["detail"]))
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

        # Check engine/GPU lock files before changing dependencies or pruning code.
        lock_cmd = _remote_python_command(state, ENGINE_LOCK_SCRIPT, state.workspace_dir)
        lock_res = run_remote(
            runner, target, key, lock_cmd, known_hosts=known_hosts, timeout=60.0, heartbeat=heartbeat
        )
        engine_held: list[str] = []
        if _is_ssh_failure(lock_res):
            reporter("fail", "check engine lock", f"ssh connection failed: {_tail(lock_res.stderr)}")
            return 1
        if "ORBIT_NO_PYTHON" in lock_res.stdout:
            # Fresh image before install: no prior workspace/engine can exist.
            reporter("skip", "check engine lock", "no python available before install; assuming no orphan engine")
        elif lock_res.returncode != 0:
            reporter("fail", "check engine lock", f"error: {_tail(lock_res.stderr or lock_res.stdout)}")
            return 1
        else:
            lock_info = _parse_last_json(lock_res.stdout)
            if isinstance(lock_info, dict) and isinstance(lock_info.get("held"), list):
                engine_held = [str(item) for item in lock_info["held"]]
            if engine_held:
                reporter(
                    "note",
                    "check engine lock",
                    f"live orphan engine holds lock(s): {', '.join(engine_held)}; skipping uv sync and prune",
                )
            else:
                reporter("skip", "check engine lock", "no live engine/GPU lock held")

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
            _deps_check_command(state, deps_hash),
            known_hosts=known_hosts,
            timeout=30.0,
            heartbeat=heartbeat,
        )
        if _is_ssh_failure(marker):
            reporter("fail", "install dependencies", f"ssh connection failed: {_tail(marker.stderr)}")
            return 1
        if engine_held:
            reporter("skip", "install dependencies", "live engine holds engine/GPU lock; skipping uv sync")
        elif "ORBIT_DEPS_OK" in marker.stdout:
            reporter("skip", "install dependencies", "lockfiles unchanged and both venvs run; dependencies already installed")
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

        # 4b-verify. Actually import mujoco in the remote backend Python so missing
        # libGL/libOpenGL/EGL or NVIDIA vendor files fail before starting the backend.
        post_import = run_remote(
            runner, target, key, _mujoco_egl_check_command(state),
            known_hosts=known_hosts, timeout=60.0, heartbeat=heartbeat,
        )
        if _is_ssh_failure(post_import):
            reporter(
                "fail",
                "verify mujoco",
                f"ssh connection failed while verifying mujoco/EGL: {_tail(post_import.stderr) or 'connection error'}",
            )
            return 1
        post_outcome, post_detail = _mujoco_egl_outcome(post_import)
        if post_outcome == "ok":
            reporter("done", "verify mujoco", post_detail)
        elif post_outcome in ("missing", "no_python") and engine_held:
            reporter("skip", "verify mujoco", f"{post_detail} (dependency install skipped under live engine lock)")
        elif post_outcome == "egl_failed":
            reporter(
                "fail",
                "verify mujoco",
                f"mujoco imported but EGL context creation failed after installing dependencies: {post_detail} "
                f"(check libEGL.so.1, the NVIDIA EGL vendor file {NVIDIA_EGL_VENDOR_PATH} and GPU access)",
            )
            return 1
        else:
            reporter(
                "fail",
                "verify mujoco",
                f"import mujoco failed after installing dependencies: {post_detail} "
                "(check libGL.so.1/libOpenGL.so.0/libEGL.so.1 and the NVIDIA EGL vendor file)",
            )
            return 1

        # Prune files removed/renamed locally inside the code dir (never venvs).
        if engine_held:
            reporter("skip", "prune remote code", "live engine holds engine/GPU lock; skipping prune")
        else:
            manifest_remote = f"{state.run_dir}/upload-manifest"
            manifest_path = _write_manifest(entries)
            try:
                manifest_args = build_rsync_argv(
                    target,
                    key,
                    known_hosts=known_hosts,
                    source=str(manifest_path),
                    destination=f"{target.destination}:{manifest_remote}",
                    heartbeat=heartbeat,
                )
                manifest_upload = runner.run(manifest_args, timeout=120.0)
            finally:
                manifest_path.unlink(missing_ok=True)
            if manifest_upload.returncode != 0:
                reporter("fail", "prune remote code", f"manifest rsync failed: {_tail(manifest_upload.stderr)}")
                return 1
            prune_cmd = _remote_python_command(state, PRUNE_SCRIPT, state.code_dir, manifest_remote)
            prune = run_remote(
                runner, target, key, prune_cmd, known_hosts=known_hosts, timeout=120.0, heartbeat=heartbeat
            )
            if _is_ssh_failure(prune):
                reporter("fail", "prune remote code", f"ssh connection failed: {_tail(prune.stderr)}")
                return 1
            if prune.returncode != 0:
                reporter("fail", "prune remote code", f"prune failed: {_tail(prune.stderr or prune.stdout)}")
                return 1
            prune_info = _parse_last_json(prune.stdout)
            removed = len(prune_info.get("removed") or []) if isinstance(prune_info, dict) else 0
            reporter("done", "prune remote code", f"pruned {removed} file(s) removed locally")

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

    active_jobs, active_err = _remote_active_jobs(runner, target, key, state, home)
    if active_jobs is None:
        reporter("skip", "active jobs", f"could not inspect active jobs ({active_err})")
    elif active_jobs:
        described = ", ".join(
            f"{item.get('kind', 'run')} {item.get('id')} ({item.get('status')})"
            for item in active_jobs
            if isinstance(item, dict)
        )
        reporter("done", "active jobs", described)
    else:
        reporter("skip", "active jobs", "none")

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


def _is_volatile_artifact_name(name: str) -> bool:
    return (
        name == "live.json"
        or name.endswith(".tmp")
        or name.endswith(".log")
        or name == "metrics.jsonl"
        or "tfevents" in name
        or name.startswith("events.out.tfevents")
    )


def _local_final_stats(workspace: Path) -> tuple[int, int, str]:
    """Final (non-volatile) artifact file count, bytes and rel:size manifest hash."""
    root = workspace / "artifacts"
    entries: list[str] = []
    count = 0
    total = 0
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if _is_volatile_artifact_name(path.name):
                continue
            size = path.stat().st_size
            rel = path.relative_to(workspace).as_posix()
            entries.append(f"{rel}:{size}")
            count += 1
            total += size
    manifest_hash = hashlib.sha256("\n".join(sorted(entries)).encode()).hexdigest()
    return count, total, manifest_hash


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
    stability_wait_attempts: int = 30,
    stability_wait_delay: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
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
    parsed: dict[str, Any] | None = None
    for attempt in range(max(1, stability_wait_attempts)):
        prep = run_remote(
            runner, target, key, prep_cmd, known_hosts=known_hosts, timeout=180.0, heartbeat=heartbeat
        )
        if prep.returncode != 0:
            parsed_err = _parse_last_json(prep.stdout)
            reason = (
                parsed_err.get("error")
                if isinstance(parsed_err, dict) and parsed_err.get("error")
                else (_tail(prep.stderr or prep.stdout) or "remote snapshot failed")
            )
            run_remote(
                runner, target, key, f"rm -f {q(snapshot_path)}",
                known_hosts=known_hosts, timeout=20.0, heartbeat=heartbeat,
            )
            reporter("fail", "pull", f"could not snapshot remote database: {reason}")
            return 1
        parsed = _parse_last_json(prep.stdout)
        if parsed is None or "fingerprint" not in parsed:
            reporter("fail", "pull", "remote snapshot returned no fingerprint")
            return 1
        unstable_now = [str(item) for item in (parsed.get("unstable") or [])]
        if not unstable_now:
            break
        if attempt + 1 < max(1, stability_wait_attempts):
            sleep(stability_wait_delay)
            continue
        examples = ", ".join(unstable_now[:3])
        run_remote(
            runner, target, key, f"rm -f {q(snapshot_path)}",
            known_hosts=known_hosts, timeout=20.0, heartbeat=heartbeat,
        )
        reporter(
            "fail",
            "pull",
            f"{len(unstable_now)} file(s) are still being written ({examples}); nothing was pulled",
        )
        return 1
    assert parsed is not None
    fingerprint = parsed["fingerprint"]
    db_sha = parsed.get("db_sha256")
    stable_files = int(parsed.get("stable_files") or 0)
    stable_bytes = int(parsed.get("stable_bytes") or 0)
    stable_manifest_hash = str(parsed.get("stable_manifest_hash") or "")
    volatile_files = int(parsed.get("volatile_files") or 0)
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
    )
    try:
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
        if result.returncode == 24:
            reporter("note", "pull", "some volatile progress files vanished during copy (best-effort)")
        elif result.returncode != 0:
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
        local_files, local_bytes, local_manifest_hash = _local_final_stats(destination / "workspace")
        if (
            (local_files, local_bytes) != (stable_files, stable_bytes)
            or (stable_manifest_hash and local_manifest_hash != stable_manifest_hash)
        ):
            raise CloudError(
                "partial pull: final artifact files do not match the remote snapshot "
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
            "unstable_excluded": [],
            "volatile_files_best_effort": volatile_files,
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


MANUAL_SHUTDOWN_REQUIRED = 3

# Pin the process before checking its identity so a recycled PID cannot receive SIGTERM.
STOP_BACKEND_SCRIPT = r"""
import os, select, signal, sys
from pathlib import Path

pid_file, backend_dir = map(Path, sys.argv[1:])
try:
    pid = int(pid_file.read_text().strip())
    if pid <= 1:
        sys.exit("invalid backend PID")
    fd = os.pidfd_open(pid)
    proc = Path("/proc") / str(pid)
    argv = (proc / "cmdline").read_bytes().split(b"\0")
    if argv[1:4] != [b"-m", b"uvicorn", b"orbit_backend.main:app"] or not (proc / "cwd").samefile(backend_dir):
        sys.exit("refusing to stop an unrelated process")
    signal.pidfd_send_signal(fd, signal.SIGTERM)
    poll = select.poll()
    poll.register(fd, select.POLLIN)
    if not poll.poll(15000):
        sys.exit("backend did not exit after SIGTERM")
except ProcessLookupError:
    pass
print("ORBIT_BACKEND_STOPPED")
"""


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
    stability_wait_attempts: int = 30,
    stability_wait_delay: float = 1.0,
    shutdown_wait_attempts: int = 20,
    shutdown_wait_delay: float = 1.0,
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

    health = run_remote(
        runner, target, key, _health_probe_command(state, state.remote_port),
        known_hosts=known_hosts, timeout=20.0, heartbeat=heartbeat,
    )
    if _is_ssh_failure(health):
        reporter("fail", "down", f"cannot reach {target.destination} over ssh; nothing was shut down")
        return 1
    backend_healthy = "ORBIT_HEALTH_OK" in health.stdout

    active_jobs, active_err = _remote_active_jobs(runner, target, key, state, home)
    if active_jobs is None:
        if "ssh connection failed" in active_err:
            reporter("fail", "down", f"cannot reach {target.destination} over ssh; nothing was shut down")
            return 1
        reporter("note", "active jobs", f"could not inspect active jobs ({active_err})")
        if not yes:
            answer = confirm(
                "Could not inspect active jobs. Type 'yes' to continue without stopping them, "
                "pull results and shut down: "
            )
            if answer.strip().lower() != "yes":
                reporter("skip", "confirm", "cancelled; nothing was shut down")
                return 1
            reporter("done", "confirm", "confirmed")
        active_jobs = []

    if active_jobs:
        described = ", ".join(
            f"{item.get('kind', 'run')} {item.get('id')} ({item.get('status')})"
            for item in active_jobs
            if isinstance(item, dict)
        )
        active_runs = [item for item in active_jobs if item.get("kind", "run") == "run"]
        active_evals = [item for item in active_jobs if item.get("kind") == "evaluation"]
        active_exports = [item for item in active_jobs if item.get("kind") == "export"]
        eval_ids_text = ", ".join(str(item.get("id")) for item in active_evals if isinstance(item, dict))
        export_ids_text = ", ".join(str(item.get("id")) for item in active_exports if isinstance(item, dict))
        if backend_healthy:
            if yes:
                reporter("skip", "stop active jobs", f"--yes given; stopping active job(s): {described}")
            else:
                if active_evals or active_exports:
                    unstoppable_ids = ", ".join(part for part in (eval_ids_text, export_ids_text) if part)
                    prompt_text = (
                        f"Active job(s): {described}. Active evaluation/export(s) {unstoppable_ids} cannot be "
                        "stopped through the API; pulling final results and shutting down will LOSE "
                        "them. Type 'yes' to stop active runs, pull final results and continue: "
                    )
                else:
                    prompt_text = (
                        f"Active job(s): {described}. Type 'yes' to stop them through the API, "
                        "pull results and continue: "
                    )
                answer = confirm(prompt_text)
                if answer.strip().lower() != "yes":
                    reporter(
                        "skip",
                        "stop active jobs",
                        "cancelled; active jobs were not stopped and nothing was shut down",
                    )
                    return 1
                reporter("done", "stop active jobs", "confirmed stopping active jobs")
            if active_runs:
                stop_cmd = _remote_python_command(
                    state, STOP_RUNS_SCRIPT, f"{state.workspace_dir}/orbit.db", str(state.remote_port)
                )
                stop_res = run_remote(
                    runner, target, key, stop_cmd, known_hosts=known_hosts, timeout=120.0, heartbeat=heartbeat
                )
                stop_parsed = _parse_last_json(stop_res.stdout)
                if stop_res.returncode != 0 or stop_parsed is None or stop_parsed.get("errors"):
                    errors = (
                        "; ".join(str(item) for item in stop_parsed.get("errors", []))
                        if isinstance(stop_parsed, dict)
                        else (_tail(stop_res.stderr or stop_res.stdout) or "stop request failed")
                    )
                    reporter("fail", "stop active jobs", f"could not stop active runs through the API: {errors}")
                    return 1
                reporter(
                    "done",
                    "stop active jobs",
                    f"stop requested for {', '.join(stop_parsed.get('stopped') or []) or 'no runs'}; waiting",
                )
                still_running: list[dict[str, Any]] = active_runs
                for attempt in range(max(1, stop_wait_attempts)):
                    current, current_err = _remote_active_jobs(runner, target, key, state, home)
                    if current is None:
                        reporter(
                            "fail",
                            "stop active jobs",
                            f"lost contact while waiting for runs to stop ({current_err}); refusing to shut down",
                        )
                        return 1
                    still_running = [item for item in current if item.get("kind", "run") == "run"]
                    if not still_running:
                        break
                    if attempt + 1 < max(1, stop_wait_attempts):
                        sleep(stop_wait_delay)
                if still_running:
                    remaining = ", ".join(
                        f"{item.get('id')} ({item.get('status')})"
                        for item in still_running
                        if isinstance(item, dict)
                    )
                    reporter(
                        "fail",
                        "stop active jobs",
                        f"runs still active after wait: {remaining}; refusing to shut down",
                    )
                    return 1
                reporter("done", "stop active jobs", "all active training runs stopped")
            if active_evals:
                reporter(
                    "note",
                    "active evaluations",
                    f"active evaluation(s) {eval_ids_text} have no stop API; they will be LOST when the "
                    "instance shuts down (final results are pulled first; volatile progress files are best-effort)",
                )
            if active_exports:
                reporter(
                    "note",
                    "active exports",
                    f"active export(s) {export_ids_text} have no stop API; they will be LOST when the "
                    "instance shuts down (final results are pulled first; volatile log files are best-effort)",
                )
        else:
            if yes:
                reporter(
                    "skip",
                    "active jobs",
                    f"--yes given; backend is not responding, continuing without API stop for: {described}",
                )
            else:
                answer = confirm(
                    f"Active job row(s) found: {described}, but the backend is not responding so they "
                    "cannot be stopped through the API. Type 'yes' to pull results and shut down anyway: "
                )
                if answer.strip().lower() != "yes":
                    reporter("skip", "confirm", "cancelled; nothing was shut down")
                    return 1
                reporter("done", "confirm", "confirmed")
            reporter(
                "note",
                "active jobs",
                "backend is not responding; stale active rows will be reconciled by startup recovery",
            )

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
            stability_wait_attempts=stability_wait_attempts,
            stability_wait_delay=stability_wait_delay,
            sleep=sleep,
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
    # fingerprint still matches the remote workspace (including unstable files).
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
        timeout=30.0,
        heartbeat=heartbeat,
    )
    if "ORBIT_NO_SYSTEMD" in shutdown.stdout:
        stop = run_remote(
            runner, target, key,
            _remote_python_command(state, STOP_BACKEND_SCRIPT, state.pid_file, state.backend_dir),
            known_hosts=known_hosts, timeout=25.0, heartbeat=heartbeat,
        )
        stopped = stop.returncode == 0 and "ORBIT_BACKEND_STOPPED" in stop.stdout
        if stopped:
            reporter("done", "stop workbench", "remote backend stopped or already exited")
        else:
            reporter("fail", "stop workbench", _tail(stop.stderr or stop.stdout) or "backend stop unverified")
        reporter(
            "warn", "shutdown",
            f"MANUAL SHUTDOWN REQUIRED: no systemd on {target.destination}. "
            f"实例尚未关机，可能仍在计费！请立即前往 {platform.display_name} 控制台手动关机并确认已关机。",
        )
        return MANUAL_SHUTDOWN_REQUIRED if stopped else 1

    exit_match = re.search(r"ORBIT_SHUTDOWN_EXIT:(\d+)", shutdown.stdout)
    shutdown_started = "ORBIT_SHUTDOWN_STARTED" in shutdown.stdout
    shutdown_ok = False
    shutdown_detail = ""
    if "ORBIT_SHUTDOWN_MISSING" in shutdown.stdout:
        reporter(
            "fail",
            "shutdown",
            f"shutdown was not started (`shutdown` command is not available on the instance); use the "
            f"{platform.display_name} console to shut it down and verify the instance shows 已关机 (stopped)",
        )
        return 1
    if exit_match is not None:
        code = int(exit_match.group(1))
        if code == 0 and shutdown.returncode == 0:
            shutdown_ok = True
            shutdown_detail = (
                "shutdown command exited 0; verify in the Compshare console that the instance shows "
                "已关机 (stopped) — if it is still running, use the console 关机 button"
            )
        else:
            reason = f"shutdown exited with code {code}"
            reporter(
                "fail",
                "shutdown",
                f"shutdown failed ({reason}); use the {platform.display_name} console to shut it down "
                "and verify the instance shows 已关机 (stopped)",
            )
            return 1
    elif _is_ssh_failure(shutdown):
        if not shutdown_started:
            reporter(
                "fail",
                "shutdown",
                "shutdown unverified: the ssh connection dropped before the shutdown command started; "
                f"check the {platform.display_name} console and shut the instance down manually if needed",
            )
            return 1
        went_away = False
        for attempt in range(max(1, shutdown_wait_attempts)):
            probe = run_remote(
                runner, target, key, "true", known_hosts=known_hosts, timeout=5.0, heartbeat=heartbeat
            )
            if _is_ssh_failure(probe):
                went_away = True
                break
            if attempt + 1 < max(1, shutdown_wait_attempts):
                sleep(shutdown_wait_delay)
        if went_away:
            shutdown_ok = True
            shutdown_detail = (
                "shutdown command started (acknowledged), connection dropped and the host became "
                "unreachable; verify in the console that the instance shows 已关机 (stopped)"
            )
        else:
            reporter(
                "fail",
                "shutdown",
                f"shutdown command started but lost its connection while the instance is still reachable; "
                f"check the {platform.display_name} console and shut it down manually if needed",
            )
            return 1
    else:
        reason = _tail(shutdown.stderr or shutdown.stdout) or f"exit code {shutdown.returncode}"
        reporter(
            "fail",
            "shutdown",
            f"shutdown failed ({reason}); use the {platform.display_name} console to shut it down "
            "and verify the instance shows 已关机 (stopped)",
        )
        return 1
    if not shutdown_ok:
        return 1
    state.last_shutdown = {"at": utcnow_iso()}
    save_instance(state, home)
    reporter("done", "shutdown", shutdown_detail)
    return 0
