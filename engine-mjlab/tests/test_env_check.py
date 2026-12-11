"""Unit tests for ORBIT engine-mjlab environment self-check."""

from orbit_engine_mjlab.env_check import check_filesystem, check_mujoco_cpu, check_python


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
