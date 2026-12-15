"""Assemble environment diagnostics without importing torch/mjlab into the backend."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from sqlalchemy.orm import Session

from orbit_backend.db.repository import Repository
from orbit_backend.domain import ExperimentRun

ACTIVE_RUN_STATUSES = frozenset({"running", "paused", "starting", "stopping"})
DEFAULT_ENGINE_TIMEOUT_S = 90.0
_MINIMAL_MJCF = """
<mujoco model="backend_cpu_check">
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body pos="0 0 0.5">
      <freejoint/>
      <geom type="sphere" size="0.1" mass="1.0"/>
    </body>
  </worldbody>
</mujoco>
""".strip()

RunEngineCheck = Callable[[list[str], float], dict[str, Any]]


def repo_root_from_package() -> Path:
    """``.../backend/src/orbit_backend/envdiag/service.py`` → repository root."""
    return Path(__file__).resolve().parents[4]


def resolve_engine_root(*, configured: Path | None = None) -> Path | None:
    if configured is not None:
        return configured.resolve() if configured.exists() else None
    candidate = repo_root_from_package() / "engine-mjlab"
    return candidate if candidate.is_dir() else None


def build_engine_check_command(
    *,
    engine_python: Path | None = None,
    engine_root: Path | None = None,
    uv_bin: str = "uv",
) -> list[str]:
    """Build an argv list for ``python -m orbit_engine_mjlab.env_check`` (never shell)."""
    if engine_python is not None:
        return [str(engine_python), "-m", "orbit_engine_mjlab.env_check"]
    root = resolve_engine_root(configured=engine_root)
    if root is None:
        raise FileNotFoundError(
            "engine-mjlab root not found; set ORBIT_ENGINE_PYTHON or ORBIT_ENGINE_ROOT"
        )
    return [
        uv_bin,
        "run",
        "--frozen",
        "--directory",
        str(root),
        "python",
        "-m",
        "orbit_engine_mjlab.env_check",
    ]


def run_engine_env_check(
    command: list[str],
    *,
    timeout_s: float = DEFAULT_ENGINE_TIMEOUT_S,
) -> dict[str, Any]:
    """Execute the engine env_check module and parse its JSON stdout."""
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "timed_out": True,
            "error": f"TimeoutExpired after {timeout_s}s",
            "report": None,
            "command": command,
            "returncode": None,
        }
    except OSError as exc:
        return {
            "ok": False,
            "timed_out": False,
            "error": f"{type(exc).__name__}: {exc}",
            "report": None,
            "command": command,
            "returncode": None,
        }

    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    report: dict[str, Any] | None = None
    if stdout:
        try:
            report = json.loads(stdout)
        except json.JSONDecodeError:
            # Prefer the last JSON object if the process printed extra lines.
            for line in reversed(stdout.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    report = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue

    if report is None:
        return {
            "ok": False,
            "timed_out": False,
            "error": stderr or f"Subprocess exited with code {completed.returncode}",
            "report": None,
            "command": command,
            "returncode": completed.returncode,
        }

    return {
        "ok": True,
        "timed_out": False,
        "error": None,
        "report": report,
        "command": command,
        "returncode": completed.returncode,
    }


def check_backend_mujoco_cpu() -> dict[str, Any]:
    """Probe MuJoCo in the backend process (CPU path); never touches GPU stacks."""
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_string(_MINIMAL_MJCF)
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data)
        return {
            "ok": True,
            "version": mujoco.__version__,
            "source": "backend",
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 — surface any probe failure as diagnostics
        return {
            "ok": False,
            "version": None,
            "source": "backend",
            "error": f"{type(exc).__name__}: {exc}",
        }


def check_platform() -> dict[str, Any]:
    system = platform.system()
    release = platform.release()
    version = platform.version()
    is_wsl = False
    if system == "Linux":
        try:
            proc_version = Path("/proc/version").read_text(encoding="utf-8", errors="replace")
            is_wsl = "microsoft" in proc_version.lower() or "wsl" in proc_version.lower()
        except OSError:
            is_wsl = "microsoft" in release.lower() or "wsl" in release.lower()
    return {
        "system": system,
        "release": release,
        "version": version,
        "is_linux": system == "Linux",
        "is_wsl": is_wsl,
    }


def check_host_resources() -> dict[str, Any]:
    cpu_count = os.cpu_count()
    memory = _read_memory()
    try:
        disk = shutil.disk_usage(Path.home())
        disk_info: dict[str, Any] = {
            "path": str(Path.home()),
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
            "error": None,
        }
    except OSError as exc:
        disk_info = {
            "path": str(Path.home()),
            "total_bytes": None,
            "used_bytes": None,
            "free_bytes": None,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return {
        "cpu_count": cpu_count,
        "memory": memory,
        "disk": disk_info,
    }


def _read_memory() -> dict[str, Any]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return {
            "total_kib": None,
            "available_kib": None,
            "error": "meminfo unavailable on this platform",
        }
    try:
        totals: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in line:
                continue
            key, raw = line.split(":", 1)
            parts = raw.strip().split()
            if not parts:
                continue
            try:
                totals[key] = int(parts[0])
            except ValueError:
                continue
        return {
            "total_kib": totals.get("MemTotal"),
            "available_kib": totals.get("MemAvailable"),
            "error": None,
        }
    except OSError as exc:
        return {
            "total_kib": None,
            "available_kib": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def count_active_compute_tasks(session: Session) -> int:
    """Read-only count of experiment runs that still hold compute capacity."""
    runs = Repository(session, ExperimentRun).find(limit=10_000)
    return sum(1 for run in runs if run.status in ACTIVE_RUN_STATUSES)


def collect_environment_report(
    session: Session,
    *,
    engine_python: Path | None = None,
    engine_root: Path | None = None,
    timeout_s: float = DEFAULT_ENGINE_TIMEOUT_S,
    run_engine_check: RunEngineCheck | None = None,
) -> dict[str, Any]:
    """Build the diagnostics payload. Always safe to return over HTTP 200."""
    platform_info = check_platform()
    host = check_host_resources()
    mujoco_cpu = check_backend_mujoco_cpu()
    active_tasks = count_active_compute_tasks(session)

    engine_meta: dict[str, Any]
    engine_report: dict[str, Any] | None = None
    try:
        command = build_engine_check_command(
            engine_python=engine_python,
            engine_root=engine_root,
        )
    except FileNotFoundError as exc:
        engine_meta = {
            "ok": False,
            "timed_out": False,
            "error": str(exc),
            "command": None,
            "returncode": None,
        }
    else:
        runner = run_engine_check or (
            lambda cmd, timeout: run_engine_env_check(cmd, timeout_s=timeout)
        )
        engine_meta = runner(command, timeout_s)
        engine_report = engine_meta.get("report")

    packages = _packages_from_engine(engine_report)
    cuda = _cuda_from_engine(engine_report, engine_meta)
    graphics = _graphics_from_engine(engine_report, engine_meta)
    overall_ok = bool(engine_report.get("overall_ok")) if isinstance(engine_report, dict) else False
    gpu_training_available = bool(cuda.get("available"))
    cpu_workspace_available = bool(mujoco_cpu.get("ok"))

    return {
        "checked_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "platform": platform_info,
        "backend_python": {
            "version": platform.python_version(),
            "executable": sys.executable,
        },
        "mujoco_cpu": mujoco_cpu,
        "packages": packages,
        "cuda": cuda,
        "graphics": graphics,
        "host": host,
        "active_compute_tasks": active_tasks,
        "gpu_training_available": gpu_training_available,
        "cpu_workspace_available": cpu_workspace_available,
        "overall_ok": overall_ok,
        "engine_check": {
            "ok": bool(engine_meta.get("ok")),
            "timed_out": bool(engine_meta.get("timed_out")),
            "error": engine_meta.get("error"),
            "command": engine_meta.get("command"),
            "returncode": engine_meta.get("returncode"),
        },
    }


def _packages_from_engine(report: dict[str, Any] | None) -> dict[str, Any]:
    empty = {
        "torch": {"available": False, "version": None, "error": "engine check unavailable"},
        "warp": {"available": False, "version": None, "error": "engine check unavailable"},
        "mjlab": {"available": False, "version": None, "error": "engine check unavailable"},
    }
    if not isinstance(report, dict):
        return empty
    packages = report.get("packages")
    if not isinstance(packages, dict):
        return empty
    out: dict[str, Any] = {}
    for name in ("torch", "warp", "mjlab"):
        item = packages.get(name)
        if isinstance(item, dict):
            out[name] = {
                "available": bool(item.get("available")),
                "version": item.get("version"),
                "error": item.get("error"),
            }
        else:
            out[name] = empty[name]
    return out


def _cuda_from_engine(report: dict[str, Any] | None, engine_meta: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(report, dict):
        return {
            "available": False,
            "torch_version": None,
            "torch_cuda_version": None,
            "device_count": 0,
            "devices": [],
            "error": engine_meta.get("error") or "engine check unavailable",
        }
    cuda = report.get("cuda")
    if not isinstance(cuda, dict):
        return {
            "available": False,
            "torch_version": None,
            "torch_cuda_version": None,
            "device_count": 0,
            "devices": [],
            "error": "cuda section missing from engine check",
        }
    devices = cuda.get("devices") if isinstance(cuda.get("devices"), list) else []
    return {
        "available": bool(cuda.get("available")),
        "torch_version": cuda.get("torch_version"),
        "torch_cuda_version": cuda.get("torch_cuda_version"),
        "device_count": int(cuda.get("device_count") or 0),
        "devices": devices,
        "error": cuda.get("error"),
    }


def _graphics_from_engine(report: dict[str, Any] | None, engine_meta: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(report, dict):
        return {
            "recommended_mode": "unavailable",
            "active_mode": "unavailable",
            "requested_mujoco_gl": None,
            "error": engine_meta.get("error") or "engine check unavailable",
        }
    graphics = report.get("graphics")
    if not isinstance(graphics, dict):
        return {
            "recommended_mode": "unavailable",
            "active_mode": "unavailable",
            "requested_mujoco_gl": None,
            "error": "graphics section missing from engine check",
        }
    return {
        "recommended_mode": graphics.get("recommended_mode") or "unavailable",
        "active_mode": graphics.get("active_mode") or "unavailable",
        "requested_mujoco_gl": graphics.get("requested_mujoco_gl"),
        "cpu_headless_fallback": bool(graphics.get("cpu_headless_fallback")),
        "error": None,
    }
