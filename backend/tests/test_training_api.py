"""HTTP tests for Experiment Manager (fake worker argv, no GPU)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    Artifact,
    ModelRevision,
    RobotModel,
    TaskDefinition,
    TaskRevision,
)

SHA = "c" * 64

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")


def _seed_model_and_task(client, workspace: Path) -> dict[str, str]:  # type: ignore[no-untyped-def]
    project = client.post("/api/v1/projects", json={"name": "train-proj"}).json()
    project_id = project["id"]
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store
    rel = f"{project_id}/models/m1/compiled.xml"
    abs_path = store.root / rel
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    # Minimal MJCF with body/actuator names for role_binding validation if engine ran;
    # fake worker never loads it.
    abs_path.write_text(
        """
<mujoco>
  <worldbody>
    <body name="base"><freejoint/><geom size="0.1" mass="1"/></body>
  </worldbody>
  <actuator><motor name="m1" joint="base"/></actuator>
</mujoco>
""".strip(),
        encoding="utf-8",
    )
    with session_scope(factory) as session:
        bundle = Repository(session, Artifact).add(
            Artifact(kind="mjcf_bundle", relative_path=f"{project_id}/robot.xml", size_bytes=1, sha256=SHA)
        )
        compiled = Repository(session, Artifact).add(
            Artifact(kind="compiled_mjcf", relative_path=rel, size_bytes=10, sha256=SHA)
        )
        robot = Repository(session, RobotModel).add(
            RobotModel(project_id=project_id, name="bot", base_asset_bundle_id=bundle.id)
        )
        mrev = Repository(session, ModelRevision).add(
            ModelRevision(
                model_id=robot.id,
                revision_number=1,
                compiled_mjcf_artifact_id=compiled.id,
                content_sha256=SHA,
                created_by="gui",
            )
        )
        task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=project_id, name="walk")
        )
        trev = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                content_sha256=SHA,
                role_binding={
                    "base_body": "base",
                    "controlled_joints": [],
                    "actuators": ["m1"],
                    "contact_bodies": [],
                    "pose_sensors": [],
                    "target_sites": [],
                },
            )
        )
        return {
            "project_id": project_id,
            "model_revision_id": mrev.id,
            "task_revision_id": trev.id,
        }


def _install_fake_worker(tmp_path: Path, *, hold: bool = False):  # type: ignore[no-untyped-def]
    script = tmp_path / ("fake_train_hold.py" if hold else "fake_train.py")
    if hold:
        body = """
import json, sys, time
from pathlib import Path
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
metrics = out / "metrics.jsonl"
log = out / "train.log"
progress = 0
while True:
    progress += 1
    with metrics.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "iteration": progress,
            "reward": float(progress),
            "episode_length": 10.0,
            "fps": 100.0 + progress,
        }) + "\\n")
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"iter {progress}\\n")
    time.sleep(0.05)
"""
    else:
        body = """
import json, sys, time
from pathlib import Path
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
spec_path = out / "smoke_spec.json"
max_iters = 3
if spec_path.is_file():
    max_iters = int(json.loads(spec_path.read_text(encoding="utf-8")).get("max_iterations", 3))
metrics = out / "metrics.jsonl"
log = out / "train.log"
for progress in range(1, max_iters + 1):
    with metrics.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "iteration": progress,
            "reward": float(progress),
            "episode_length": 10.0,
            "fps": 100.0 + progress,
        }) + "\\n")
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"iter {progress}\\n")
    time.sleep(0.05)
(out / "result.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
"""
    script.write_text(body, encoding="utf-8")
    from orbit_backend.training import service as training_service

    original = training_service.ExperimentService._build_engine_argv

    def _fake_build(self, *, spec_path, output_dir):  # type: ignore[no-untyped-def]
        return [sys.executable, str(script), str(output_dir)]

    training_service.ExperimentService._build_engine_argv = _fake_build  # type: ignore[method-assign]
    return original


def test_create_experiment_and_smoke_run_with_pause_resume_stop(client, tmp_path, settings):  # type: ignore[no-untyped-def]
    ids = _seed_model_and_task(client, settings.workspace)
    created = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "exp-1",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "num_envs": 64,
            "max_iterations": 5,
        },
    )
    assert created.status_code == 201, created.text
    exp = created.json()
    assert exp["task_revision_id"] == ids["task_revision_id"]

    from orbit_backend.training import service as training_service

    original = _install_fake_worker(tmp_path, hold=True)
    try:
        run_resp = client.post(
            f"/api/v1/experiments/{exp['id']}/runs",
            json={"kind": "smoke", "created_by": "gui"},
        )
        assert run_resp.status_code == 201, run_resp.text
        run = run_resp.json()
        assert run["status"] in {"starting", "running"}
        assert run["spec_snapshot"]["scene"] is not None

        metrics = {"metrics": []}
        for _ in range(100):
            metrics = client.get(f"/api/v1/runs/{run['id']}/metrics").json()
            if metrics["metrics"]:
                break
            time.sleep(0.05)
        assert metrics["metrics"], "expected live metrics"

        paused = client.post(f"/api/v1/runs/{run['id']}/pause")
        assert paused.status_code == 200, paused.text
        body = paused.json()
        assert body["run"]["status"] == "paused"
        assert "SIGSTOP" in body["warning"] or "VRAM" in body["warning"]

        resumed = client.post(f"/api/v1/runs/{run['id']}/resume")
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "running"

        stopped = client.post(f"/api/v1/runs/{run['id']}/stop")
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]


def test_smoke_then_train_pause_resume_stop_compare(client, tmp_path, settings):  # type: ignore[no-untyped-def]
    ids = _seed_model_and_task(client, settings.workspace)
    exp = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "exp-flow",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "num_envs": 8,
            "max_iterations": 4,
        },
    ).json()
    from orbit_backend.training import service as training_service

    original = _install_fake_worker(tmp_path, hold=False)
    try:
        smoke = client.post(
            f"/api/v1/experiments/{exp['id']}/runs",
            json={"kind": "smoke", "created_by": "gui"},
        )
        assert smoke.status_code == 201, smoke.text
        smoke_run = smoke.json()
        status = "starting"
        for _ in range(100):
            status = client.get(f"/api/v1/runs/{smoke_run['id']}").json()["status"]
            if status == "completed":
                break
            time.sleep(0.05)
        assert status == "completed"

        _install_fake_worker(tmp_path, hold=True)
        train = client.post(
            f"/api/v1/experiments/{exp['id']}/runs",
            json={"kind": "train", "created_by": "gui"},
        )
        assert train.status_code == 201, train.text
        train_run = train.json()

        for _ in range(100):
            metrics = client.get(f"/api/v1/runs/{train_run['id']}/metrics").json()
            if metrics["metrics"]:
                break
            time.sleep(0.05)
        assert metrics["metrics"]
        assert "fps" in metrics["metrics"][0]

        paused = client.post(f"/api/v1/runs/{train_run['id']}/pause")
        assert paused.status_code == 200
        assert paused.json()["run"]["status"] == "paused"
        assert "VRAM" in paused.json()["warning"] or "SIGSTOP" in paused.json()["warning"]

        resumed = client.post(f"/api/v1/runs/{train_run['id']}/resume")
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "running"

        stopped = client.post(f"/api/v1/runs/{train_run['id']}/stop")
        assert stopped.status_code == 200
        assert stopped.json()["status"] == "stopped"

        compared = client.post(
            "/api/v1/runs/compare",
            json={"run_ids": [smoke_run["id"], train_run["id"]]},
        )
        assert compared.status_code == 200
        payload = compared.json()
        assert len(payload["runs"]) == 2
        assert len(payload["curves"]) == 2
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]


def test_train_requires_completed_smoke(client, settings):  # type: ignore[no-untyped-def]
    ids = _seed_model_and_task(client, settings.workspace)
    exp = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "exp-gate",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
        },
    ).json()
    blocked = client.post(
        f"/api/v1/experiments/{exp['id']}/runs",
        json={"kind": "train", "created_by": "gui"},
    )
    assert blocked.status_code == 409
    assert blocked.json()["error"]["code"] == "SMOKE_GATE"


def test_compare_runs_endpoint(client, settings):  # type: ignore[no-untyped-def]
    ids = _seed_model_and_task(client, settings.workspace)
    exp = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "exp-cmp",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
        },
    ).json()
    # Insert two completed smoke runs directly.
    factory = client.app.state.session_factory
    from orbit_backend.domain import ExperimentRun

    with session_scope(factory) as session:
        r1 = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=exp["id"],
                kind="smoke",
                status="completed",
                spec_snapshot={"num_envs": 64, "project_id": ids["project_id"]},
                dependency_versions={},
                created_by="gui",
            )
        )
        r2 = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=exp["id"],
                kind="smoke",
                status="completed",
                spec_snapshot={"num_envs": 64, "project_id": ids["project_id"]},
                dependency_versions={},
                created_by="gui",
            )
        )
        ids_runs = [r1.id, r2.id]
    compared = client.post("/api/v1/runs/compare", json={"run_ids": ids_runs})
    assert compared.status_code == 200
    payload = compared.json()
    assert len(payload["runs"]) == 2
