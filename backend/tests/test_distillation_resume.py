"""CPU tests for distillation Resume through the control-plane service paths (ORW-79).

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Checkpoint, ExperimentRun
from orbit_backend.main import create_app
from orbit_backend.training.errors import InvalidRunTransition
from orbit_backend.training.gpu_lock import GpuLock
from orbit_backend.training.ownership import ENGINE_LOCK, SUPERVISOR_LOCK, acquire, is_held
from orbit_backend.training.service import ExperimentService
from conftest import BASE_URL
from test_distillation import (
    _contract,
    _import_teacher,
    _rules,
    _seed_checkpoint,
    _seed_distillation,
    _start,
)

# Stands in for the engine: publishes one checked periodic save, then SIGKILLs itself.
FAKE_ENGINE = """
import hashlib, io, json, os, signal, sys, time, zipfile
from pathlib import Path
out = Path(sys.argv[1])
(out / "rsl_rl").mkdir(exist_ok=True)
with (out / "metrics.jsonl").open("w") as handle:
    for i in range(2):
        handle.write(json.dumps({"iteration": i, "reward": 1.0, "episode_length": 2.0, "fps": 3.0}) + "\\n")
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w") as archive:
    archive.writestr("model_1/data.pkl", b"periodic-save")
data = buffer.getvalue()
(out / "rsl_rl" / "model_1.pt").write_bytes(data)
(out / "rsl_rl" / "model_1.finite.json").write_text(json.dumps({"sha256": hashlib.sha256(data).hexdigest()}))
while (out / "keep_running").exists():
    time.sleep(0.05)
os.kill(os.getpid(), signal.SIGKILL)
"""


def _save_bytes(iteration: int) -> bytes:
    """A minimal torch-shaped zip with deterministic bytes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(zipfile.ZipInfo(f"model_{iteration}/data.pkl"), f"periodic-save-{iteration}")
    return buffer.getvalue()


def _publish(output_dir: Path, iteration: int, data: bytes | None = None) -> None:
    data = _save_bytes(iteration) if data is None else data
    (output_dir / "rsl_rl").mkdir(exist_ok=True)
    (output_dir / "rsl_rl" / f"model_{iteration}.pt").write_bytes(data)
    (output_dir / "rsl_rl" / f"model_{iteration}.finite.json").write_text(
        json.dumps({"sha256": hashlib.sha256(data).hexdigest()}), encoding="utf-8"
    )


def _parent(client, ids, monkeypatch, **extra: Any) -> dict[str, Any]:
    run, _ = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules(), **extra},
    )
    assert run["status"] != "failed", run["spec_snapshot"]
    return run


def _checkpoints(client, run_id: str) -> list[Checkpoint]:
    with session_scope(client.app.state.session_factory) as session:
        return Repository(session, Checkpoint).find(run_id=run_id, limit=100)


def _interrupted_parent(client, ids, monkeypatch, iteration: int = 1, **extra: Any) -> dict[str, Any]:
    """A run whose backend and engine died after a periodic save nobody registered."""
    run = _parent(client, ids, monkeypatch, **extra)
    _publish(Path(run["spec_snapshot"]["output_dir"]), iteration)
    assert _checkpoints(client, run["id"]) == []
    client.app.state.training_orchestrator.mark_interrupted_on_startup()
    return run


def test_restart_registers_periodic_checkpoint_and_resume_inherits_teachers(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    warm = _seed_checkpoint(client, ids, b"student-weights", 2)
    parent = _interrupted_parent(client, ids, monkeypatch, warm_start_checkpoint_id=warm)
    [checkpoint] = _checkpoints(client, parent["id"])
    assert checkpoint.iteration == 1

    response = client.post(f"/api/v1/runs/{parent['id']}/resume", json={"created_by": "gui"})
    assert response.status_code == 200, response.text
    child = response.json()
    snapshot = child["spec_snapshot"]
    assert child["status"] != "failed", snapshot
    assert child["parent_run_id"] == parent["id"]
    assert child["resume_checkpoint_id"] == checkpoint.id
    assert snapshot["resume_lineage"]["parent_run_id"] == parent["id"]
    assert snapshot["resume_lineage"]["checkpoint_id"] == checkpoint.id
    spec = json.loads((Path(snapshot["output_dir"]) / "smoke_spec.json").read_text(encoding="utf-8"))
    assert spec["load_mode"] == "resume"
    assert Path(spec["resume_checkpoint"]).read_bytes() == _save_bytes(1)
    assert spec["warm_start_checkpoint"] is None
    assert spec["warm_start_checkpoint_id"] is None
    assert "warm_start_teacher" not in spec
    assert spec["resume_lineage"] == snapshot["resume_lineage"]
    assert [item["file_hash"] for item in spec["teachers"]] == [
        item["file_hash"] for item in parent["spec_snapshot"]["teachers"]
    ]


def test_killed_engine_process_leaves_a_resumable_failed_run(client, monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    script = tmp_path / "fake_engine.py"
    script.write_text(FAKE_ENGINE, encoding="utf-8")
    monkeypatch.setattr(
        ExperimentService,
        "_build_engine_argv",
        lambda self, *, spec_path, output_dir: [sys.executable, str(script), str(output_dir)],
    )
    url = f"/api/v1/experiments/{ids['experiment_id']}/runs"
    body = {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()}
    response = client.post(url, json=body)
    assert response.status_code == 201, response.text
    run_id = response.json()["id"]
    deadline = time.monotonic() + 20
    while (status := client.get(f"/api/v1/runs/{run_id}").json()["status"]) == "running":
        assert time.monotonic() < deadline
        time.sleep(0.1)
    assert status == "failed"
    assert [row.iteration for row in _checkpoints(client, run_id)] == [1]

    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator, "start_process", lambda **kwargs: started.append(kwargs)
    )
    child = client.post(f"/api/v1/runs/{run_id}/resume", json={"created_by": "gui"}).json()
    assert started and child["parent_run_id"] == run_id


def test_resume_rejects_changed_inputs_without_launching(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    parent = _interrupted_parent(client, ids, monkeypatch)
    [checkpoint] = _checkpoints(client, parent["id"])

    def rejected(**overrides: Any) -> str:
        run, started = _start(
            client,
            ids,
            monkeypatch,
            {"kind": "smoke", "created_by": "gui", "resume_checkpoint_id": checkpoint.id, **overrides},
        )
        assert started == []
        assert run["status"] == "failed"
        assert run["spec_snapshot"]["error"]["code"] == "INVALID_CHECKPOINT", run["spec_snapshot"]["error"]
        return run["spec_snapshot"]["error"]["target"]

    def other_teacher(weights: bytes, mean: float) -> list[dict[str, str]]:
        contract = _contract(
            contract_id="walk_teacher",
            role="teacher",
            policy_id="walk_teacher",
            fields=[{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}],
            dimension=1,
            mean=mean,
        )
        teacher = _import_teacher(
            client,
            ids,
            checkpoint_id=_seed_checkpoint(client, ids, weights, 7),
            policy_id="walk_teacher",
            contract=contract,
        )
        return [{"expert_id": "walk_teacher", "policy_artifact_id": teacher["id"]}, ids["teachers"][1]]

    assert rejected(teachers=other_teacher(b"new-weights", 0.1)) == "teachers.walk_teacher.file_hash"
    changed = _rules()
    changed["experts"][0]["priority"] = 30
    assert rejected(expert_rule_config=changed) == "expert_rule_config"


def test_resume_rejects_finished_checkpoint_and_warm_start(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    parent = _interrupted_parent(client, ids, monkeypatch, iteration=4)  # smoke declares 5 iterations
    child = client.post(f"/api/v1/runs/{parent['id']}/resume", json={"created_by": "gui"}).json()
    assert child["status"] == "failed"
    assert "nothing to resume" in child["spec_snapshot"]["error"]["message"]

    [checkpoint] = _checkpoints(client, parent["id"])
    response = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={
            "kind": "smoke",
            "resume_checkpoint_id": checkpoint.id,
            "warm_start_checkpoint_id": checkpoint.id,
        },
    )
    assert response.status_code >= 400


def _wait(predicate, timeout: float = 20.0) -> None:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(0.05)


def _status(client, run_id: str) -> str:
    return client.get(f"/api/v1/runs/{run_id}").json()["status"]


def _launch_fake_engine(client, ids, monkeypatch, tmp_path: Path) -> tuple[str, Path]:
    """Start a run whose engine publishes a save and stays alive until ``keep_running`` goes."""
    script = tmp_path / "fake_engine.py"
    script.write_text(FAKE_ENGINE, encoding="utf-8")

    def argv(self, *, spec_path, output_dir):  # type: ignore[no-untyped-def]
        (output_dir / "keep_running").touch()
        return [sys.executable, str(script), str(output_dir)]

    monkeypatch.setattr(ExperimentService, "_build_engine_argv", argv)
    response = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()},
    )
    assert response.status_code == 201, response.text
    output_dir = Path(response.json()["spec_snapshot"]["output_dir"])
    _wait((output_dir / "rsl_rl" / "model_1.finite.json").is_file)
    return response.json()["id"], output_dir


def test_second_backend_leaves_a_supervised_run_alone(client, settings, monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    run_id, output_dir = _launch_fake_engine(client, ids, monkeypatch, tmp_path)
    try:
        with TestClient(create_app(settings), base_url=BASE_URL) as other:
            assert _status(other, run_id) == "running"
            assert other.app.state.training_orchestrator.gpu_lock.holder.run_id == run_id
            response = other.post(f"/api/v1/runs/{run_id}/resume", json={"created_by": "gui"})
            assert response.status_code == 409
            assert "still running" in response.json()["error"]["message"]
            assert other.post(f"/api/v1/runs/{run_id}/stop").status_code == 409
            (output_dir / "keep_running").unlink()
            _wait(lambda: other.app.state.training_orchestrator.gpu_lock.holder is None)
            # The supervising backend's verdict stands.
            assert _status(other, run_id) == "failed"
    finally:
        (output_dir / "keep_running").unlink(missing_ok=True)


def test_orphaned_engine_is_reconciled_only_after_it_exits(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    run = _parent(client, ids, monkeypatch)
    output_dir = Path(run["spec_snapshot"]["output_dir"])
    _publish(output_dir, 1)
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, ExperimentRun).update(run["id"], status="running")
    orchestrator = client.app.state.training_orchestrator
    engine = _orphan_engine(client, run["id"], output_dir)
    try:
        assert orchestrator.mark_interrupted_on_startup() == 0
        current = client.get(f"/api/v1/runs/{run['id']}").json()
        assert current["status"] == "running"
        assert str(engine.pid) in current["spec_snapshot"]["_runtime"]["orphan"]
        assert _checkpoints(client, run["id"]) == []
        assert orchestrator.gpu_lock.holder.run_id == run["id"]
        monkeypatch.undo()  # use the real start_process: the orphan's GPU lock must refuse it
        refused = client.post(
            f"/api/v1/experiments/{ids['experiment_id']}/runs",
            json={"kind": "smoke", "teachers": ids["teachers"], "expert_rule_config": _rules()},
        )
        assert refused.status_code == 409, refused.text
        assert refused.json()["error"]["code"] == "GPU_LOCKED"
    finally:
        os.killpg(engine.pid, signal.SIGKILL)
        engine.wait()
    _wait(lambda: _status(client, run["id"]) == "interrupted" and orchestrator.gpu_lock.holder is None)
    _wait(lambda: [row.iteration for row in _checkpoints(client, run["id"])] == [1])


def test_recovery_only_registers_intact_saves_from_the_runs_own_directory(client, monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    first, borrowed, linked = (_parent(client, ids, monkeypatch) for _ in range(3))
    out = Path(first["spec_snapshot"]["output_dir"])
    saves = out / "rsl_rl"
    for iteration in (1, 2, 3, 5):
        _publish(out, iteration)
    (saves / "model_2.finite.json").write_text(json.dumps({"sha256": "0" * 64}), encoding="utf-8")
    (saves / "model_3.finite.json").write_text("{broken", encoding="utf-8")
    _publish(out, 4, b"not-a-torch-file")
    (saves / "model_5.finite.json").unlink()
    (tmp_path / "outside").mkdir()
    _publish(tmp_path / "outside", 7)
    (saves / "model_7.pt").symlink_to(tmp_path / "outside" / "rsl_rl" / "model_7.pt")
    (saves / "model_7.finite.json").symlink_to(tmp_path / "outside" / "rsl_rl" / "model_7.finite.json")
    linked_saves = Path(linked["spec_snapshot"]["output_dir"]) / "rsl_rl"
    linked_saves.symlink_to(tmp_path / "outside" / "rsl_rl")
    with session_scope(client.app.state.session_factory) as session:
        repo = Repository(session, ExperimentRun)
        snapshot = dict(repo.get(borrowed["id"]).spec_snapshot)
        repo.update(borrowed["id"], spec_snapshot={**snapshot, "output_dir": str(out)})

    client.app.state.training_orchestrator.mark_interrupted_on_startup()

    assert [row.iteration for row in _checkpoints(client, first["id"])] == [1]
    assert _checkpoints(client, borrowed["id"]) == []
    assert _checkpoints(client, linked["id"]) == []


def test_lineage_enrichment_does_not_share_the_engine_temp_file(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    run = _parent(client, ids, monkeypatch)
    out = Path(run["spec_snapshot"]["output_dir"])
    _publish(out, 1)
    (out / "distillation_lineage.json").write_text("{}", encoding="utf-8")
    (out / "distillation_lineage.json.tmp").write_text("engine is writing", encoding="utf-8")
    client.app.state.training_orchestrator.mark_interrupted_on_startup()
    assert (out / "distillation_lineage.json.tmp").read_text(encoding="utf-8") == "engine is writing"
    assert "student_checkpoint_id" in json.loads((out / "distillation_lineage.json").read_text(encoding="utf-8"))


def test_resume_accepts_the_same_teachers_listed_in_another_order(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    parent = _interrupted_parent(client, ids, monkeypatch)
    [checkpoint] = _checkpoints(client, parent["id"])
    child, started = _start(
        client,
        ids,
        monkeypatch,
        {"kind": "smoke", "resume_checkpoint_id": checkpoint.id, "teachers": ids["teachers"][::-1]},
    )
    assert child["status"] != "failed", child["spec_snapshot"].get("error")
    assert started


def _orphan_engine(client, run_id: str, output_dir: Path) -> subprocess.Popen:
    """A live process holding what a real engine inherits from a backend that died."""
    workspace = client.app.state.settings.workspace
    gpu = GpuLock(workspace / "locks" / "gpu.lock")
    assert gpu.try_acquire(run_id, kind="train")
    fd = acquire(output_dir / ENGINE_LOCK)
    engine = subprocess.Popen(["sleep", "60"], pass_fds=(fd, *gpu.pass_fds(run_id)), start_new_session=True)
    os.pwrite(fd, str(engine.pid).encode(), 0)
    os.close(fd)
    gpu.release(run_id)
    return engine


def _body(ids) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    return {"kind": "smoke", "created_by": "gui", "teachers": ids["teachers"], "expert_rule_config": _rules()}


def _idle_engine(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(
        ExperimentService,
        "_build_engine_argv",
        lambda self, *, spec_path, output_dir: [sys.executable, "-c", "import time; time.sleep(60)"],
    )


def _latest_run(client) -> ExperimentRun:  # type: ignore[no-untyped-def]
    with session_scope(client.app.state.session_factory) as session:
        return max(Repository(session, ExperimentRun).find(limit=100), key=lambda row: row.created_at)


def test_two_running_backends_share_one_gpu_lock(client, settings, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    _idle_engine(monkeypatch)
    url = f"/api/v1/experiments/{ids['experiment_id']}/runs"
    with TestClient(create_app(settings), base_url=BASE_URL) as other:
        first = client.post(url, json=_body(ids)).json()
        try:
            refused = other.post(url, json=_body(ids))
            assert refused.status_code == 409, refused.text
            assert refused.json()["error"]["code"] == "GPU_LOCKED"
            assert first["id"] in refused.json()["error"]["message"]
            # Evaluation uses the same lock object, so it is refused across processes too.
            assert not other.app.state.evaluation_orchestrator._gpu_lock.try_acquire("evl", kind="evaluation")
        finally:
            client.post(f"/api/v1/runs/{first['id']}/stop")
        assert other.app.state.training_orchestrator.gpu_lock.try_acquire("evl", kind="evaluation")
        other.app.state.training_orchestrator.gpu_lock.release("evl")


@pytest.mark.parametrize("paused", [False, True])
def test_stop_ends_an_orphaned_engine(client, monkeypatch, paused: bool) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    run = _parent(client, ids, monkeypatch)
    output_dir = Path(run["spec_snapshot"]["output_dir"])
    _publish(output_dir, 1)
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, ExperimentRun).update(run["id"], status="paused" if paused else "running")
    engine = _orphan_engine(client, run["id"], output_dir)
    orchestrator = client.app.state.training_orchestrator
    try:
        if paused:
            os.killpg(engine.pid, signal.SIGSTOP)
        orchestrator.mark_interrupted_on_startup()
        response = client.post(f"/api/v1/runs/{run['id']}/stop")
        assert response.status_code == 200, response.text
        assert engine.wait(timeout=5) != 0
    finally:
        if engine.poll() is None:
            os.killpg(engine.pid, signal.SIGKILL)
            engine.wait()
    assert _status(client, run["id"]) == "stopped"
    assert [row.iteration for row in _checkpoints(client, run["id"])] == [1]
    assert orchestrator.gpu_lock.holder is None


def test_stop_never_signals_a_group_that_does_not_hold_the_engine_lock(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    run = _parent(client, ids, monkeypatch)
    output_dir = Path(run["spec_snapshot"]["output_dir"])
    engine = _orphan_engine(client, run["id"], output_dir)
    bystander = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        (output_dir / ENGINE_LOCK).write_text(str(bystander.pid), encoding="utf-8")
        response = client.post(f"/api/v1/runs/{run['id']}/stop")
        assert response.status_code == 409, response.text
        assert "does not own" in response.json()["error"]["message"]
        assert bystander.poll() is None and engine.poll() is None
    finally:
        for process in (engine, bystander):
            process.kill()
            process.wait()


def test_failure_after_launch_kills_the_engine_before_unlocking(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    _idle_engine(monkeypatch)
    orchestrator = client.app.state.training_orchestrator
    real_set = orchestrator._set_db_status
    launched = []

    def failing(run_id, status, **kwargs):  # type: ignore[no-untyped-def]
        if status == "running":
            launched.append(orchestrator._processes[run_id])
            raise OSError(28, "No space left on device")
        real_set(run_id, status, **kwargs)

    monkeypatch.setattr(orchestrator, "_set_db_status", failing)
    with pytest.raises(OSError):
        client.post(f"/api/v1/experiments/{ids['experiment_id']}/runs", json=_body(ids))
    assert launched[0].returncode == -signal.SIGKILL
    assert orchestrator.gpu_lock.holder is None
    assert orchestrator._processes == {} and orchestrator._supervisor_locks == {}
    assert _latest_run(client).status == "failed"


@pytest.mark.parametrize("name", [ENGINE_LOCK, SUPERVISOR_LOCK])
def test_unusable_run_lock_file_releases_the_gpu_and_does_not_abort_startup(client, monkeypatch, tmp_path: Path, name: str) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    run = _parent(client, ids, monkeypatch)
    output_dir = Path(run["spec_snapshot"]["output_dir"])
    monkeypatch.undo()  # ``_parent`` stubbed start_process
    orchestrator = client.app.state.training_orchestrator
    for obstacle in ("directory", "symlink"):
        target = tmp_path / obstacle
        target.mkdir()
        if obstacle == "directory":
            (target / name).mkdir()
        else:
            (target / name).symlink_to(tmp_path / "elsewhere")
        with pytest.raises(InvalidRunTransition):
            orchestrator.start_process(run_id=obstacle, kind="smoke", argv=["true"], output_dir=target)
        assert orchestrator.gpu_lock.holder is None
        assert not is_held(target / SUPERVISOR_LOCK)
    (output_dir / name).symlink_to(tmp_path / "elsewhere")
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, ExperimentRun).update(run["id"], status="running")
    assert orchestrator.mark_interrupted_on_startup() == 1


@pytest.mark.parametrize("broken", ["_enrich_distillation_lineage", "_scan_checkpoints", "metrics"])
def test_watcher_errors_never_leave_the_gpu_locked(client, monkeypatch, broken: str) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    monkeypatch.setattr(
        ExperimentService,
        "_build_engine_argv",
        lambda self, *, spec_path, output_dir: [sys.executable, "-c", "pass"],
    )
    orchestrator = client.app.state.training_orchestrator

    def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise OSError("boom")

    if broken == "metrics":
        monkeypatch.setattr("orbit_backend.training.orchestrator._read_metrics_tail", boom)
    else:
        monkeypatch.setattr(orchestrator, broken, boom)
    run = client.post(f"/api/v1/experiments/{ids['experiment_id']}/runs", json=_body(ids)).json()
    _wait(lambda: orchestrator.gpu_lock.holder is None and not orchestrator._processes)
    assert orchestrator._supervisor_locks == {}
    # Failing bookkeeping does not turn a finished run into a failed one.
    assert _status(client, run["id"]) == ("failed" if broken == "metrics" else "completed")


def test_stop_cleans_up_when_bookkeeping_fails(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    _idle_engine(monkeypatch)
    orchestrator = client.app.state.training_orchestrator
    run = client.post(f"/api/v1/experiments/{ids['experiment_id']}/runs", json=_body(ids)).json()

    def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise OSError("boom")

    monkeypatch.setattr(orchestrator, "_scan_checkpoints", boom)
    response = client.post(f"/api/v1/runs/{run['id']}/stop")
    assert response.status_code == 200, response.text
    assert orchestrator.gpu_lock.holder is None and orchestrator._processes == {}


def test_stop_signals_the_engine_even_when_the_database_write_fails(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    _idle_engine(monkeypatch)
    orchestrator = client.app.state.training_orchestrator
    run = client.post(f"/api/v1/experiments/{ids['experiment_id']}/runs", json=_body(ids)).json()
    process = orchestrator._processes[run["id"]]
    real_set = orchestrator._set_db_status

    def flaky(run_id, status, **kwargs):  # type: ignore[no-untyped-def]
        if status == "stopping":
            raise OSError(5, "database unavailable")
        real_set(run_id, status, **kwargs)

    monkeypatch.setattr(orchestrator, "_set_db_status", flaky)
    response = client.post(f"/api/v1/runs/{run['id']}/stop")
    assert response.status_code == 200, response.text
    assert process.returncode is not None
    assert _status(client, run["id"]) == "stopped"
    assert orchestrator.gpu_lock.holder is None


def test_stop_keeps_the_run_and_lock_until_the_engine_is_dead(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_distillation(client)
    _idle_engine(monkeypatch)
    orchestrator = client.app.state.training_orchestrator
    run = client.post(f"/api/v1/experiments/{ids['experiment_id']}/runs", json=_body(ids)).json()
    process = orchestrator._processes[run["id"]]

    def refuse(**kwargs):  # type: ignore[no-untyped-def]
        raise PermissionError("cannot signal")

    with monkeypatch.context() as patched:
        patched.setattr(process, "stop", refuse)
        response = client.post(f"/api/v1/runs/{run['id']}/stop")
    assert response.status_code == 409, response.text
    assert process.poll() is None
    assert _status(client, run["id"]) == "running"
    assert orchestrator.gpu_lock.holder.run_id == run["id"]
    assert client.post(f"/api/v1/runs/{run['id']}/stop").status_code == 200
    assert process.returncode is not None and orchestrator.gpu_lock.holder is None
