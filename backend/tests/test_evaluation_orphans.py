"""Orphaned evaluation/export engines must not keep the GPU locked (ORW-79)."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Evaluation
from orbit_backend.training.gpu_lock import GpuLock
from orbit_backend.training.ownership import ENGINE_LOCK, SUPERVISOR_LOCK, acquire
from test_evaluation_api import _seed_checkpoint


def _orphan(settings, job_id: str, kind: str = "evaluations", *, supervised: bool = False):  # type: ignore[no-untyped-def]
    """A live engine holding its job and GPU locks, optionally with a live supervisor."""
    work = settings.artifacts_root / "prj" / kind / job_id / "work"
    work.mkdir(parents=True, exist_ok=True)
    gpu = GpuLock(settings.workspace / "locks" / "gpu.lock")
    assert gpu.try_acquire(job_id, kind="evaluation")
    fd = acquire(work / ENGINE_LOCK)
    engine = subprocess.Popen(["sleep", "60"], pass_fds=(fd, *gpu.pass_fds(job_id)), start_new_session=True)
    os.pwrite(fd, str(engine.pid).encode(), 0)
    os.close(fd)
    gpu.release(job_id)
    return engine, acquire(work / SUPERVISOR_LOCK) if supervised else None


def _row(client, settings, monkeypatch) -> str:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, settings.workspace)
    monkeypatch.setattr(client.app.state.evaluation_orchestrator, "start_job", lambda **kwargs: None)
    response = client.post(
        f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
        json={"num_episodes": 1, "seed": 1, "max_steps": 1, "record_video": False},
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _status(client, evaluation_id: str) -> str:  # type: ignore[no-untyped-def]
    with session_scope(client.app.state.session_factory) as session:
        return Repository(session, Evaluation).get(evaluation_id).status


def _end(engine: subprocess.Popen) -> None:
    if engine.poll() is None:
        os.killpg(engine.pid, signal.SIGKILL)
    engine.wait()


@pytest.mark.parametrize("kind", ["evaluations", "exports"])
def test_startup_stops_orphaned_engines_and_frees_the_gpu(client, settings, kind: str) -> None:  # type: ignore[no-untyped-def]
    engine, _ = _orphan(settings, "job", kind)
    try:
        client.app.state.evaluation_orchestrator.mark_interrupted_on_startup()
        assert engine.wait(timeout=5) != 0
        assert client.app.state.training_orchestrator.gpu_lock.holder is None
    finally:
        _end(engine)


def test_supervised_evaluation_is_neither_stopped_nor_marked_dead(client, settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    evaluation_id = _row(client, settings, monkeypatch)
    engine, supervisor_fd = _orphan(settings, evaluation_id, supervised=True)
    orchestrator = client.app.state.evaluation_orchestrator
    lock = client.app.state.training_orchestrator.gpu_lock
    try:
        assert orchestrator.mark_interrupted_on_startup() == 0
        assert not lock.try_acquire("new", kind="train")
        assert engine.poll() is None and _status(client, evaluation_id) == "running"
        # The supervisor dies while this backend is already up: the next request reaps.
        os.close(supervisor_fd)
        assert lock.try_acquire("new", kind="train")
        lock.release("new")
        assert engine.wait(timeout=5) != 0
        assert _status(client, evaluation_id) == "failed"
    finally:
        _end(engine)


def test_started_job_holds_its_locks_until_it_ends(client, settings, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    orchestrator = client.app.state.evaluation_orchestrator
    job = orchestrator.start_job(
        job_id="job", kind="export", argv=["sleep", "60"], output_dir=tmp_path, env=None, use_gpu=True, meta={},
    )
    try:
        assert (tmp_path / ENGINE_LOCK).read_text() == str(job.pid)
        assert acquire(tmp_path / ENGINE_LOCK) is None and acquire(tmp_path / SUPERVISOR_LOCK) is None
    finally:
        os.killpg(job.pid, signal.SIGKILL)
