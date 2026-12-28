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

from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Checkpoint, ExperimentRun
from orbit_backend.main import create_app
from orbit_backend.training.ownership import ENGINE_LOCK, acquire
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
    fd = acquire(output_dir / ENGINE_LOCK)
    engine = subprocess.Popen(["sleep", "60"], pass_fds=(fd,), start_new_session=True)
    os.write(fd, str(engine.pid).encode())
    os.close(fd)
    orchestrator = client.app.state.training_orchestrator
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
