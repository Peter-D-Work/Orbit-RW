"""Environment diagnostics API — GPU unavailable and timeout covered via fakes."""

from __future__ import annotations

import subprocess
from typing import Any

from fastapi.testclient import TestClient

from orbit_backend.envdiag import service


def _gpu_unavailable_report() -> dict[str, Any]:
    return {
        "overall_ok": False,
        "python": {"version": "3.12.0", "executable": "/fake/python", "is_py312": True},
        "filesystem": {"cwd": "/home/orbit", "is_wsl_linux_fs": True},
        "packages": {
            "mujoco": {"available": True, "version": "3.2.0", "error": None},
            "torch": {"available": True, "version": "2.9.1", "error": None},
            "warp": {"available": False, "version": None, "error": "ModuleNotFoundError: warp"},
            "mjlab": {"available": False, "version": None, "error": "ModuleNotFoundError: mjlab"},
        },
        "mujoco_cpu": {"ok": True, "version": "3.2.0", "time_after_step": 0.002, "error": None},
        "cuda": {
            "available": False,
            "torch_version": "2.9.1",
            "torch_cuda_version": None,
            "device_count": 0,
            "devices": [],
            "error": "CUDA driver not available",
        },
        "graphics": {
            "requested_mujoco_gl": None,
            "egl": {"ok": False, "backend": "egl", "frame_shape": None, "error": "no EGL"},
            "osmesa": {"ok": True, "backend": "osmesa", "frame_shape": [64, 64, 3], "error": None},
            "cpu_headless_fallback": True,
            "recommended_mode": "osmesa",
            "active_mode": "osmesa",
        },
    }


def test_environment_reports_mujoco_cpu_and_cuda_failure_as_200(
    client: TestClient,
    monkeypatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_engine(command: list[str], timeout_s: float) -> dict[str, Any]:
        captured["command"] = command
        captured["timeout_s"] = timeout_s
        assert isinstance(command, list)
        assert all(isinstance(part, str) for part in command)
        assert "shell" not in command
        return {
            "ok": True,
            "timed_out": False,
            "error": None,
            "report": _gpu_unavailable_report(),
            "command": command,
            "returncode": 1,
        }

    monkeypatch.setattr(service, "run_engine_env_check", fake_engine)

    response = client.get("/api/v1/environment")
    assert response.status_code == 200
    body = response.json()

    assert body["mujoco_cpu"]["ok"] is True
    assert body["mujoco_cpu"]["source"] == "backend"
    assert body["cuda"]["available"] is False
    assert body["cuda"]["error"]
    assert body["gpu_training_available"] is False
    assert body["cpu_workspace_available"] is True
    assert body["overall_ok"] is False
    assert body["platform"]["is_linux"] is True or body["platform"]["system"] == "Linux"
    assert body["backend_python"]["version"]
    assert body["packages"]["torch"]["available"] is True
    assert body["packages"]["mjlab"]["available"] is False
    assert body["graphics"]["recommended_mode"] == "osmesa"
    assert body["active_compute_tasks"] == 0
    assert body["host"]["cpu_count"]
    assert body["engine_check"]["ok"] is True
    assert captured["command"][-2:] == ["-m", "orbit_engine_mjlab.env_check"]


def test_environment_timeout_still_returns_200(client: TestClient, monkeypatch) -> None:
    def fake_timeout(command: list[str], timeout_s: float) -> dict[str, Any]:
        return {
            "ok": False,
            "timed_out": True,
            "error": f"TimeoutExpired after {timeout_s}s",
            "report": None,
            "command": command,
            "returncode": None,
        }

    monkeypatch.setattr(service, "run_engine_env_check", fake_timeout)

    response = client.get("/api/v1/environment")
    assert response.status_code == 200
    body = response.json()
    assert body["engine_check"]["timed_out"] is True
    assert "TimeoutExpired" in body["engine_check"]["error"]
    assert body["cuda"]["available"] is False
    assert body["gpu_training_available"] is False
    # Backend MuJoCo CPU path is independent of the engine subprocess.
    assert "ok" in body["mujoco_cpu"]


def test_build_engine_check_command_is_argv_list_not_shell() -> None:
    cmd = service.build_engine_check_command(engine_python=__import__("pathlib").Path("/opt/engine/bin/python"))
    assert cmd == ["/opt/engine/bin/python", "-m", "orbit_engine_mjlab.env_check"]
    assert not any("&&" in part or ";" in part for part in cmd)


def test_run_engine_env_check_uses_subprocess_list(monkeypatch) -> None:
    observed: dict[str, Any] = {}

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        observed["args"] = args
        observed["kwargs"] = kwargs
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout='{"overall_ok": false, "cuda": {"available": false, "devices": [], "error": "no gpu"},'
            ' "packages": {}, "graphics": {"recommended_mode": "cpu_headless", "active_mode": "cpu_headless"}}',
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = service.run_engine_env_check(["/bin/python", "-m", "orbit_engine_mjlab.env_check"], timeout_s=5)
    assert observed["args"][0] == ["/bin/python", "-m", "orbit_engine_mjlab.env_check"]
    assert observed["kwargs"].get("shell") is False
    assert result["ok"] is True
    assert result["report"]["cuda"]["available"] is False


def test_run_engine_env_check_timeout(monkeypatch) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(cmd=["python"], timeout=1)

    monkeypatch.setattr(subprocess, "run", boom)
    result = service.run_engine_env_check(["python", "-m", "orbit_engine_mjlab.env_check"], timeout_s=1)
    assert result["ok"] is False
    assert result["timed_out"] is True
    assert "TimeoutExpired" in result["error"]
