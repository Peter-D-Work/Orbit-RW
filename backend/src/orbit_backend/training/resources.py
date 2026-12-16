"""Host resource sampling via /proc and timed nvidia-smi."""

from __future__ import annotations

import os
import subprocess
from typing import Any


DEFAULT_NVIDIA_SMI_TIMEOUT_S = 2.0


def sample_resources(*, nvidia_smi_timeout_s: float = DEFAULT_NVIDIA_SMI_TIMEOUT_S) -> dict[str, Any]:
    """Collect CPU/memory (/proc) and optional GPU (nvidia-smi) readings."""
    return {
        "cpu": _sample_cpu(),
        "memory": _sample_memory(),
        "gpu": _sample_gpu(timeout_s=nvidia_smi_timeout_s),
    }


def _sample_cpu() -> dict[str, Any]:
    try:
        load1, load5, load15 = os.getloadavg()
        cores = os.cpu_count()
        return {
            "load1": load1,
            "load5": load5,
            "load15": load15,
            "cores": cores,
            "error": None,
        }
    except OSError as exc:
        return {
            "load1": None,
            "load5": None,
            "load15": None,
            "cores": os.cpu_count(),
            "error": f"{type(exc).__name__}: {exc}",
        }


def _sample_memory() -> dict[str, Any]:
    try:
        totals: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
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


def _sample_gpu(*, timeout_s: float) -> dict[str, Any]:
    """Query nvidia-smi with a hard timeout; degrade to nulls on failure."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            shell=False,
        )
    except FileNotFoundError:
        return {"devices": [], "error": "nvidia-smi not found"}
    except subprocess.TimeoutExpired:
        return {"devices": [], "error": f"nvidia-smi timed out after {timeout_s}s"}
    except OSError as exc:
        return {"devices": [], "error": f"{type(exc).__name__}: {exc}"}

    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        return {
            "devices": [],
            "error": stderr or f"nvidia-smi exited {completed.returncode}",
        }

    devices: list[dict[str, Any]] = []
    for line in (completed.stdout or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 6:
            continue
        devices.append(
            {
                "index": _int_or_none(parts[0]),
                "name": parts[1] or None,
                "utilization_pct": _float_or_none(parts[2]),
                "memory_used_mib": _float_or_none(parts[3]),
                "memory_total_mib": _float_or_none(parts[4]),
                "temperature_c": _float_or_none(parts[5]),
            }
        )
    return {"devices": devices, "error": None}


def _int_or_none(value: str) -> int | None:
    try:
        return int(value)
    except ValueError:
        return None


def _float_or_none(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None
