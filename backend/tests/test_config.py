"""Configuration tests for Settings.from_env and engine Python path handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from orbit_backend.config import Settings
from orbit_backend.envdiag.service import build_engine_check_command


def _make_venv_python_symlink(tmp_path: Path) -> tuple[Path, Path]:
    real_python = tmp_path / "base" / "python3.12"
    real_python.parent.mkdir(parents=True, exist_ok=True)
    real_python.write_text("#!/bin/sh\n", encoding="utf-8")

    venv_python = tmp_path / "venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True, exist_ok=True)
    venv_python.symlink_to(real_python)
    return venv_python, real_python


def test_engine_python_preserves_venv_symlink(tmp_path: Path) -> None:
    venv_python, real_python = _make_venv_python_symlink(tmp_path)

    loaded = Settings.from_env(
        {
            "ORBIT_WORKSPACE": str(tmp_path / "ws"),
            "ORBIT_ENGINE_PYTHON": str(venv_python),
        }
    )

    assert loaded.engine_python == venv_python
    assert loaded.engine_python is not None
    assert loaded.engine_python.is_absolute()
    assert loaded.engine_python.is_symlink()
    assert loaded.engine_python != real_python.resolve()
    assert build_engine_check_command(engine_python=loaded.engine_python) == [
        str(venv_python),
        "-m",
        "orbit_engine_mjlab.env_check",
    ]


def test_engine_python_relative_and_tilde_symlinks_become_absolute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    venv_python, real_python = _make_venv_python_symlink(tmp_path)

    monkeypatch.chdir(tmp_path)
    rel_loaded = Settings.from_env(
        {
            "ORBIT_WORKSPACE": str(tmp_path / "ws"),
            "ORBIT_ENGINE_PYTHON": "venv/bin/python",
        }
    )
    assert rel_loaded.engine_python == venv_python
    assert rel_loaded.engine_python is not None
    assert rel_loaded.engine_python.is_absolute()
    assert rel_loaded.engine_python.is_symlink()
    assert rel_loaded.engine_python != real_python.resolve()

    monkeypatch.setenv("HOME", str(tmp_path))
    tilde_loaded = Settings.from_env(
        {
            "ORBIT_WORKSPACE": str(tmp_path / "ws"),
            "ORBIT_ENGINE_PYTHON": "~/venv/bin/python",
        }
    )
    assert tilde_loaded.engine_python == venv_python
    assert tilde_loaded.engine_python is not None
    assert tilde_loaded.engine_python.is_absolute()
    assert tilde_loaded.engine_python.is_symlink()
    assert tilde_loaded.engine_python != real_python.resolve()


def test_engine_python_unset_defaults_to_uv_run_frozen(tmp_path: Path) -> None:
    engine_root = tmp_path / "engine-mjlab"
    engine_root.mkdir()

    loaded = Settings.from_env(
        {
            "ORBIT_WORKSPACE": str(tmp_path / "ws"),
            "ORBIT_ENGINE_ROOT": str(engine_root),
        }
    )

    assert loaded.engine_python is None
    cmd = build_engine_check_command(
        engine_python=loaded.engine_python,
        engine_root=loaded.engine_root,
    )
    assert cmd == [
        "uv",
        "run",
        "--frozen",
        "--directory",
        str(engine_root.resolve()),
        "python",
        "-m",
        "orbit_engine_mjlab.env_check",
    ]
