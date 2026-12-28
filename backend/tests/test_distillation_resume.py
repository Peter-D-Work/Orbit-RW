"""CPU tests for distillation Resume through the control-plane service paths (ORW-79).

Must never import torch, mjlab, warp, or orbit_engine_mjlab.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Checkpoint
from orbit_backend.training.service import ExperimentService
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
import hashlib, json, os, signal, sys
from pathlib import Path
out = Path(sys.argv[1])
(out / "rsl_rl").mkdir(exist_ok=True)
with (out / "metrics.jsonl").open("w") as handle:
    for i in range(2):
        handle.write(json.dumps({"iteration": i, "reward": 1.0, "episode_length": 2.0, "fps": 3.0}) + "\\n")
data = b"periodic-save"
(out / "rsl_rl" / "model_1.pt").write_bytes(data)
(out / "rsl_rl" / "model_1.finite.json").write_text(json.dumps({"sha256": hashlib.sha256(data).hexdigest()}))
os.kill(os.getpid(), signal.SIGKILL)
"""


def _publish(output_dir: Path, iteration: int) -> None:
    data = f"periodic-save-{iteration}".encode()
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
    assert Path(spec["resume_checkpoint"]).read_bytes() == b"periodic-save-1"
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
