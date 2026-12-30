"""HTTP tests for Experiment Manager (fake worker argv, no GPU)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    TaskComponentRef,
    TaskDefinition,
    TaskRevision,
)

SHA = "c" * 64

MINIMAL_VALID_MJCF = """<mujoco model="train_bot">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      <freejoint name="root"/>
      <geom name="torso" type="box" size="0.1 0.1 0.05"/>
      <body name="leg" pos="0 0 -0.2">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip" type="hinge" axis="0 1 0" damping="0.5"/>
        <geom name="leg_geom" type="capsule" size="0.03 0.15"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip_motor" joint="hip" gear="20"/>
  </actuator>
</mujoco>
"""

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")


def _seed_model_and_task(client, workspace: Path) -> dict[str, str]:  # type: ignore[no-untyped-def]
    project = client.post("/api/v1/projects", json={"name": "train-proj"}).json()
    project_id = project["id"]
    model_resp = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "bot"},
        files={"file": ("robot.xml", MINIMAL_VALID_MJCF.encode("utf-8"), "application/xml")},
    )
    assert model_resp.status_code == 201, model_resp.text
    model_body = model_resp.json()
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=project_id, name="walk")
        )
        trev = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=0.02,
                decimation=4,
                observations=[
                    TaskComponentRef(name="q", component_type="joint_pos", params={"joint_names": ["hip"]})
                ],
                actions=[
                    TaskComponentRef(
                        name="a",
                        component_type="joint_position",
                        params={"actuator_names": ["hip_motor"]},
                    )
                ],
                rewards=[
                    TaskComponentRef(
                        name="alive",
                        component_type="constant_reward",
                        params={"value": 1.0},
                        weight=1.0,
                    )
                ],
                terminations=[
                    TaskComponentRef(
                        name="timeout",
                        component_type="time_out",
                        params={"max_episode_steps": 100},
                    )
                ],
                content_sha256=SHA,
                role_binding={
                    "base_body": "base",
                    "controlled_joints": ["hip"],
                    "actuators": ["hip_motor"],
                    "contact_bodies": [],
                    "pose_sensors": [],
                    "target_sites": [],
                },
            )
        )
        return {
            "project_id": project_id,
            "model_id": model_body["model_id"],
            "model_revision_id": model_body["revision_id"],
            "task_id": task.id,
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
import hashlib
model = out / "rsl_rl" / "model_7.pt"
model.parent.mkdir(exist_ok=True)
model.write_bytes(b"finite")
model.with_suffix(".finite.json").write_text(json.dumps({"sha256": hashlib.sha256(b"finite").hexdigest()}))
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
    body = 'import os\nassert os.environ["GIT_PYTHON_REFRESH"] == "quiet"\n' + body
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

        ckpt = client.get(f"/api/v1/runs/{train_run['id']}/checkpoints").json()[0]
        assert ckpt["iteration"] == 7 and ckpt["verified_finite"]
        assert client.post(f"/api/v1/runs/{smoke_run['id']}/resume").status_code == 409
        endpoint = f"/api/v1/experiments/{exp['id']}/runs"
        payload = {"kind": "train", "resume_checkpoint_id": ckpt["id"]}
        assert client.post(endpoint, json={**payload, "parent_run_id": smoke_run["id"]}).status_code == 409
        _install_fake_worker(tmp_path, hold=False)
        restarted = client.post(f"/api/v1/runs/{train_run['id']}/resume")
        assert restarted.status_code == 200, restarted.text
        assert restarted.json()["resume_checkpoint_id"] == ckpt["id"]
        for _ in range(100):
            if client.get(f"/api/v1/runs/{restarted.json()['id']}").json()["status"] == "completed":
                break
            time.sleep(0.05)
        artifact = next((settings.workspace / "artifacts").rglob(f"{train_run['id']}/checkpoints/model_7.pt"))
        other = client.post(f"/api/v1/projects/{ids['project_id']}/experiments", json={
            "name": "compatible", "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"], "num_envs": 128, "max_iterations": 50,
        }).json()
        runs = f"/api/v1/experiments/{other['id']}/runs"
        smoke_id = client.post(runs, json={"kind": "smoke"}).json()["id"]
        for _ in range(100):
            if client.get(f"/api/v1/runs/{smoke_id}").json()["status"] == "completed":
                break
            time.sleep(0.05)
        pending = client.post(runs, json={**payload, "created_by": "mcp"}).json()
        assert pending["status"] == "pending_approval"
        token = client.get("/api/v1/approvals").json()[0]["approval_token"]
        artifact.write_bytes(b"tampered")
        approval = client.post(f"/api/v1/runs/{pending['id']}/approve", json={"approval_token": token})
        assert approval.status_code == 409
        assert client.get(f"/api/v1/runs/{pending['id']}").json()["status"] == "pending_approval"
        assert client.post(endpoint, json=payload).status_code == 409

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


def test_training_api_rejects_mujoco_cpu_backend_and_unbound_role_binding(
    client, monkeypatch, settings
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_model_and_task(client, settings.workspace)
    started: list[object] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    # 1. Experiment created with mujoco_cpu backend must be rejected at start_run.
    cpu_exp = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "exp-cpu-backend",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "backend_id": "mujoco_cpu",
        },
    )
    assert cpu_exp.status_code == 201, cpu_exp.text
    cpu_run = client.post(
        f"/api/v1/experiments/{cpu_exp.json()['id']}/runs",
        headers={"X-Orbit-Actor": "cli"},
        json={"kind": "smoke", "created_by": "cli"},
    )
    assert cpu_run.status_code == 201, cpu_run.text
    assert cpu_run.json()["status"] == "failed"
    assert cpu_run.json()["spec_snapshot"]["error"]["code"] == "UNSUPPORTED_BY_ENGINE"
    assert cpu_run.json()["spec_snapshot"]["error"]["target"] == "backend_id"

    # 2. Task with empty (unbound) role_binding must be rejected at start_run.
    unbound_task = client.post(
        f"/api/v1/projects/{ids['project_id']}/tasks",
        json={
            "name": "unbound-walk",
            "control_dt": 0.02,
            "decimation": 4,
            "observations": [
                {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}
            ],
            "actions": [
                {"name": "a", "component_type": "joint_position", "params": {"actuator_names": ["hip_motor"]}}
            ],
            "rewards": [
                {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
            ],
            "terminations": [
                {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 100}}
            ],
        },
    )
    assert unbound_task.status_code == 201, unbound_task.text
    unbound_exp = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "exp-unbound",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": unbound_task.json()["revision_id"],
            "num_envs": 512,
            "max_iterations": 100,
        },
    )
    assert unbound_exp.status_code == 201, unbound_exp.text
    unbound_run = client.post(
        f"/api/v1/experiments/{unbound_exp.json()['id']}/runs",
        headers={"X-Orbit-Actor": "mcp"},
        json={"kind": "smoke", "created_by": "mcp"},
    )
    assert unbound_run.status_code == 201, unbound_run.text
    assert unbound_run.json()["status"] == "failed"
    assert unbound_run.json()["spec_snapshot"]["error"]["code"] == "ROLE_BINDING_UNBOUND"
    assert started == []
