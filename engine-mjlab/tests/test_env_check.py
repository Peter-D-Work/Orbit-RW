"""Unit tests for ORBIT engine-mjlab environment self-check.

Tests marked as CPU-only run in GitHub Actions (ubuntu-latest, no GPU).
The graphics fallback tests never start MuJoCo, EGL or OSMesa: every probe is
replaced by a stub and subprocess.run is forbidden for the duration of the test.
"""

from typing import Any

import pytest

from orbit_engine_mjlab import env_check
from orbit_engine_mjlab.env_check import (
    check_filesystem,
    check_mujoco_cpu,
    check_python,
    select_graphics_mode,
)

# (requested_gl, egl_ok, osmesa_ok, cpu_ok, recommended_mode, active_mode)
FALLBACK_CASES = [
    pytest.param(None, True, True, True, "egl", "egl", id="egl-available"),
    pytest.param(None, False, True, True, "osmesa", "osmesa", id="egl-missing-osmesa-available"),
    pytest.param(None, False, False, True, "cpu_headless", "cpu_headless", id="gl-missing-cpu-only"),
    pytest.param(None, False, False, False, "unavailable", "unavailable", id="all-missing"),
    pytest.param(
        "egl", False, True, True, "osmesa", "cpu_headless",
        id="explicit-egl-fails-no-silent-osmesa",
    ),
    pytest.param(
        "osmesa", True, False, True, "egl", "cpu_headless",
        id="explicit-osmesa-fails-no-silent-egl",
    ),
]

CASE_ARGNAMES = "requested_gl,egl_ok,osmesa_ok,cpu_ok,recommended_mode,active_mode"


def test_python_is_312() -> None:
    info = check_python()
    assert info["is_py312"] is True
    assert info["version"].startswith("3.12.")


def test_filesystem_is_wsl_linux() -> None:
    info = check_filesystem()
    assert info["is_wsl_linux_fs"] is True


def test_mujoco_cpu_steps() -> None:
    info = check_mujoco_cpu()
    assert info["ok"] is True
    assert info["time_after_step"] > 0.0


@pytest.mark.parametrize(CASE_ARGNAMES, FALLBACK_CASES)
def test_select_graphics_mode(
    requested_gl: str | None,
    egl_ok: bool,
    osmesa_ok: bool,
    cpu_ok: bool,
    recommended_mode: str,
    active_mode: str,
) -> None:
    modes = select_graphics_mode(
        requested_gl=requested_gl,
        egl_ok=egl_ok,
        osmesa_ok=osmesa_ok,
        cpu_ok=cpu_ok,
    )
    assert modes.recommended_mode == recommended_mode
    assert modes.active_mode == active_mode


def _stub_environment(
    monkeypatch: pytest.MonkeyPatch,
    *,
    egl_ok: bool,
    osmesa_ok: bool,
    cpu_ok: bool,
) -> None:
    """Replace every probe used by run_env_check with a deterministic stub."""
    gl_results = {"egl": egl_ok, "osmesa": osmesa_ok}

    def fake_probe_mujoco_gl(backend: str, timeout_s: float = 20.0) -> dict[str, Any]:
        ok = gl_results[backend]
        return {
            "ok": ok,
            "backend": backend,
            "frame_shape": [64, 64, 3] if ok else None,
            "error": None if ok else f"stubbed {backend} unavailable",
        }

    def fake_check_mujoco_cpu(timeout_s: float = 20.0) -> dict[str, Any]:
        return {
            "ok": cpu_ok,
            "version": "stub" if cpu_ok else None,
            "time_after_step": 0.002 if cpu_ok else None,
            "error": None if cpu_ok else "stubbed cpu unavailable",
        }

    def fake_check_package(import_name: str) -> dict[str, Any]:
        return {"available": False, "version": None, "error": "stubbed"}

    def fake_check_cuda() -> dict[str, Any]:
        return {
            "available": False,
            "torch_version": None,
            "torch_cuda_version": None,
            "device_count": 0,
            "devices": [],
            "error": "stubbed",
        }

    def forbidden_subprocess_run(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("graphics fallback test must not start a subprocess")

    monkeypatch.setattr(env_check, "probe_mujoco_gl", fake_probe_mujoco_gl)
    monkeypatch.setattr(env_check, "check_mujoco_cpu", fake_check_mujoco_cpu)
    monkeypatch.setattr(env_check, "_check_package", fake_check_package)
    monkeypatch.setattr(env_check, "check_cuda", fake_check_cuda)
    monkeypatch.setattr(env_check.subprocess, "run", forbidden_subprocess_run)


@pytest.mark.parametrize(CASE_ARGNAMES, FALLBACK_CASES)
def test_run_env_check_writes_selected_modes(
    monkeypatch: pytest.MonkeyPatch,
    requested_gl: str | None,
    egl_ok: bool,
    osmesa_ok: bool,
    cpu_ok: bool,
    recommended_mode: str,
    active_mode: str,
) -> None:
    if requested_gl is None:
        monkeypatch.delenv("MUJOCO_GL", raising=False)
    else:
        monkeypatch.setenv("MUJOCO_GL", requested_gl)
    _stub_environment(monkeypatch, egl_ok=egl_ok, osmesa_ok=osmesa_ok, cpu_ok=cpu_ok)

    graphics = env_check.run_env_check()["graphics"]

    assert graphics["requested_mujoco_gl"] == requested_gl
    assert graphics["egl"]["ok"] is egl_ok
    assert graphics["osmesa"]["ok"] is osmesa_ok
    assert graphics["cpu_headless_fallback"] is cpu_ok
    assert graphics["recommended_mode"] == recommended_mode
    assert graphics["active_mode"] == active_mode
