"""Tests for read-only Activity feed & Approval Center API contracts (PET-59 / ORW-24)."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")

MINIMAL_MJCF = """<mujoco model="activity_bot">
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


def _install_fast_worker(tmp_path: Path):  # type: ignore[no-untyped-def]
    script = tmp_path / "fast_worker.py"
    script.write_text(
        """
import json, sys, time
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
(out / "metrics.jsonl").write_text(
    json.dumps({"iteration": 1, "reward": 1.0, "episode_length": 10.0, "fps": 100.0}) + "\\n",
    encoding="utf-8",
)
(out / "result.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
""",
        encoding="utf-8",
    )
    from orbit_backend.training import service as training_service

    original = training_service.ExperimentService._build_engine_argv

    def _fake_build(self, *, spec_path, output_dir):  # type: ignore[no-untyped-def]
        return [sys.executable, str(script), str(output_dir)]

    training_service.ExperimentService._build_engine_argv = _fake_build  # type: ignore[method-assign]
    return original


def _wait_terminal(client, run_id: str, timeout: float = 10.0) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/api/v1/runs/{run_id}").json()
        if body["status"] in {"completed", "failed", "stopped"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} did not finish within {timeout}s")


def _seed_project_model_task_experiment(client, tmp_path: Path) -> dict[str, str]:  # type: ignore[no-untyped-def]
    project = client.post(
        "/api/v1/projects",
        headers={"X-Orbit-Actor": "gui"},
        json={"name": "activity-proj"},
    ).json()
    project_id = project["id"]

    # GUI imports model
    model_resp = client.post(
        f"/api/v1/projects/{project_id}/models",
        headers={"X-Orbit-Actor": "gui"},
        data={"name": "walker", "created_by": "gui"},
        files={"file": ("walker.xml", MINIMAL_MJCF.encode("utf-8"), "application/xml")},
    )
    assert model_resp.status_code == 201, model_resp.text
    model = model_resp.json()

    # CLI updates model parameters
    override_resp = client.post(
        f"/api/v1/models/{model['model_id']}/revisions",
        headers={"X-Orbit-Actor": "cli"},
        json={
            "parent_revision_id": model["revision_id"],
            "overrides": [
                {"target_type": "body", "target_name": "base", "attribute": "mass", "value": 3.0}
            ],
            "dry_run": False,
            "created_by": "cli",
        },
    )
    assert override_resp.status_code == 200, override_resp.text
    rev2 = override_resp.json()

    # MCP creates task & experiment
    task_resp = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        headers={"X-Orbit-Actor": "mcp"},
        json={
            "name": "walk_task",
            "control_dt": 0.02,
            "decimation": 4,
            "observations": [{"name": "jp", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}],
            "actions": [{"name": "act", "component_type": "joint_position", "params": {"actuator_names": ["hip_motor"]}}],
            "rewards": [{"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}],
            "role_binding": {
                "base_body": "base",
                "controlled_joints": ["hip"],
                "actuators": ["hip_motor"],
                "contact_bodies": [],
                "pose_sensors": [],
                "target_sites": [],
            },
        },
    )
    assert task_resp.status_code == 201, task_resp.text
    task = task_resp.json()

    exp_resp = client.post(
        f"/api/v1/projects/{project_id}/experiments",
        headers={"X-Orbit-Actor": "mcp"},
        json={
            "name": "high-cost-exp",
            "model_revision_id": rev2["revision_id"],
            "task_revision_id": task["revision_id"],
            "num_envs": 512,
            "max_iterations": 100,
        },
    )
    assert exp_resp.status_code == 201, exp_resp.text
    exp = exp_resp.json()

    return {
        "project_id": project_id,
        "model_id": model["model_id"],
        "rev1_id": model["revision_id"],
        "rev2_id": rev2["revision_id"],
        "task_id": task["task_id"],
        "task_rev_id": task["revision_id"],
        "experiment_id": exp["id"],
    }


def test_activity_distinguishes_gui_cli_mcp_from_same_audit_log_and_resolves_links(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    seeded = _seed_project_model_task_experiment(client, tmp_path)

    # All activity entries come from the same audit_logs table.
    raw_ids = [row["id"] for row in client.get("/api/v1/audit-logs", params={"limit": 200}).json()]
    activity = client.get("/api/v1/activity", params={"limit": 200}).json()
    assert [item["id"] for item in activity] == raw_ids

    actors_seen = {item["actor"] for item in activity}
    assert {"gui", "cli", "mcp"}.issubset(actors_seen)

    for actor in ("gui", "cli", "mcp"):
        filtered = client.get("/api/v1/activity", params={"actor": actor}).json()
        assert filtered
        assert all(item["actor"] == actor for item in filtered)

    # Project-filtered activity resolves project, model, task, experiment links.
    proj_activity = client.get("/api/v1/activity", params={"project_id": seeded["project_id"]}).json()
    by_tool = {item["tool"]: item for item in proj_activity}

    assert by_tool["import_model"]["actor"] == "gui"
    assert by_tool["import_model"]["target"]["href"] == f"/models/{seeded['model_id']}/revisions/{seeded['rev1_id']}"
    assert by_tool["import_model"]["target"]["model_name"] == "walker"

    assert by_tool["update_model_parameters"]["actor"] == "cli"
    assert by_tool["update_model_parameters"]["target"]["project_id"] == seeded["project_id"]
    assert by_tool["update_model_parameters"]["target"]["href"] == f"/models/{seeded['model_id']}/revisions/{seeded['rev2_id']}"

    assert by_tool["create_task"]["actor"] == "mcp"
    assert (
        by_tool["create_task"]["target"]["href"]
        == f"/projects/{seeded['project_id']}/tasks/{seeded['task_id']}/revisions/{seeded['task_rev_id']}"
    )

    assert by_tool["create_experiment"]["actor"] == "mcp"
    assert (
        by_tool["create_experiment"]["target"]["href"]
        == f"/projects/{seeded['project_id']}/tasks/{seeded['task_id']}/revisions/{seeded['task_rev_id']}/training"
    )


def test_approval_center_approve_reject_and_failure_reasons(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from orbit_backend.training import service as training_service

    seeded = _seed_project_model_task_experiment(client, tmp_path)
    original = _install_fast_worker(tmp_path)
    try:
        # Smoke run first to satisfy smoke gate.
        smoke = client.post(
            f"/api/v1/experiments/{seeded['experiment_id']}/runs",
            headers={"X-Orbit-Actor": "mcp"},
            json={"kind": "smoke", "created_by": "mcp"},
        ).json()
        assert _wait_terminal(client, smoke["id"])["status"] == "completed"

        # 1. Request high-cost training -> pending_approval with enriched approval item.
        pending_a = client.post(
            f"/api/v1/experiments/{seeded['experiment_id']}/runs",
            headers={"X-Orbit-Actor": "mcp"},
            json={"kind": "train", "created_by": "mcp"},
        ).json()
        assert pending_a["status"] == "pending_approval"

        approvals = client.get("/api/v1/approvals", params={"status": "pending"}).json()
        item_a = next(row for row in approvals if row["run_id"] == pending_a["id"])
        assert item_a["project_name"] == "activity-proj"
        assert item_a["model_id"] == seeded["model_id"]
        assert item_a["task_id"] == seeded["task_id"]
        assert item_a["href"] == (
            f"/projects/{seeded['project_id']}/tasks/{seeded['task_id']}/revisions/{seeded['task_rev_id']}/training"
        )
        assert item_a["diff_summary"]["num_envs"] == 512

        # Server rejection keeps status as pending_approval and records failed audit with failure_reason.
        bad_approve = client.post(
            f"/api/v1/runs/{pending_a['id']}/approve",
            headers={"X-Orbit-Actor": "gui"},
            json={"actor": "gui", "approval_token": "bad-token"},
        )
        assert bad_approve.status_code == 403
        assert client.get(f"/api/v1/runs/{pending_a['id']}").json()["status"] == "pending_approval"

        failed_entries = [
            row
            for row in client.get("/api/v1/activity", params={"project_id": seeded["project_id"]}).json()
            if row["status"] == "error_403"
        ]
        assert failed_entries
        assert failed_entries[0]["failure_reason"] == "HTTP 403"
        assert failed_entries[0]["target"]["run_id"] == pending_a["id"]

        # Valid GUI approval transitions out of pending_approval and runs to completion.
        from concurrent.futures import ThreadPoolExecutor

        url = f"/api/v1/runs/{pending_a['id']}"
        token = item_a["approval_token"]
        for path in [url, url + "/metrics", f"/api/v1/experiments/{seeded['experiment_id']}/runs"]:
            assert token not in client.get(path).text
        assert token not in client.get("/api/v1/approvals", headers={"X-Orbit-Actor": "mcp"}).text
        for payload in [{}, {"approval_token": None}, {"approval_token": ""}]:
            assert client.post(url + "/approve", json=payload).status_code == 403

        def approve(_):
            return client.post(url + "/approve", json={"approval_token": token, "comment": "approved in UI"})

        lock = client.app.state.training_orchestrator.gpu_lock
        assert lock.try_acquire("other", kind="train")
        try:
            assert approve(0).status_code == 409
            assert client.get(url).json()["status"] == "pending_approval"
        finally:
            lock.release("other")
        with ThreadPoolExecutor(2) as pool:
            assert sorted(r.status_code for r in pool.map(approve, range(2))) == [200, 409]
        assert _wait_terminal(client, pending_a["id"])["status"] == "completed"

        # 2. Second pending_approval rejected -> run is NOT running, reason shown in activity.
        pending_b = client.post(
            f"/api/v1/experiments/{seeded['experiment_id']}/runs",
            headers={"X-Orbit-Actor": "cli"},
            json={"kind": "train", "created_by": "cli"},
        ).json()
        assert pending_b["status"] == "pending_approval"

        rejected = client.post(
            f"/api/v1/runs/{pending_b['id']}/reject",
            headers={"X-Orbit-Actor": "gui"},
            json={"actor": "gui", "reason": "budget exceeded"},
        )
        assert rejected.status_code == 200
        assert rejected.json()["status"] != "running"
        assert rejected.json()["status"] == "stopped"

        reject_audits = [
            row
            for row in client.get("/api/v1/activity", params={"tool": "reject_run"}).json()
            if row["target"]["run_id"] == pending_b["id"]
        ]
        assert reject_audits
        assert reject_audits[0]["failure_reason"] == "budget exceeded"
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]



def test_mcp_credential_forces_high_cost_approval(tmp_path):
    from fastapi.testclient import TestClient
    from orbit_backend.config import Settings
    from orbit_backend.main import create_app
    from orbit_backend.training import service

    settings = Settings(workspace=tmp_path, access_token="h" * 32, mcp_access_token="m" * 32)
    with TestClient(create_app(settings), base_url="http://localhost") as client:
        client.headers["authorization"] = "Bearer " + "h" * 32
        seeded = _seed_project_model_task_experiment(client, tmp_path)
        original = _install_fast_worker(tmp_path)
        runs = f"/api/v1/experiments/{seeded['experiment_id']}/runs"
        try:
            smoke = client.post(runs, json={"kind": "smoke"}).json()
            assert _wait_terminal(client, smoke["id"])["status"] == "completed"
            spoof = {"authorization": "Bearer " + "m" * 32, "X-Orbit-Actor": "gui"}
            pending = client.post(runs, headers=spoof, json={
                "kind": "train", "created_by": "gui", "approve": True,
            }).json()
            assert pending["created_by"] == "mcp"
            assert pending["status"] == "pending_approval"
            token = client.get("/api/v1/approvals").json()[0]["approval_token"]
            assert token not in client.get("/api/v1/approvals", headers=spoof).text
            for action in ("approve", "reject"):
                response = client.post(f"/api/v1/runs/{pending['id']}/{action}", headers=spoof,
                                       json={"actor": "gui"})
                assert response.status_code == 403
        finally:
            service.ExperimentService._build_engine_argv = original
