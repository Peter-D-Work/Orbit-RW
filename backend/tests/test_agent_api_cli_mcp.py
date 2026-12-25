"""End-to-end integration tests for Agent API, orw CLI, and orw-mcp Server (PET-45 / ORW-13)."""

from __future__ import annotations

import ast
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.agent_client import OrbitApiClient
from orbit_backend.cli import run_cli
from orbit_backend.mcp_server import McpServer, TOOL_NAMES

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")

MINIMAL_MJCF = """<mujoco model="demo_bot">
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
    script = tmp_path / "fast_train_worker.py"
    script.write_text(
        """
import json, sys, time
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
metrics = out / "metrics.jsonl"
log = out / "train.log"
ckpt_dir = out / "checkpoints"
ckpt_dir.mkdir(parents=True, exist_ok=True)
for i in range(1, 4):
    with metrics.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "iteration": i,
            "reward": float(i) * 1.5,
            "episode_length": 20.0,
            "fps": 120.0,
        }) + "\\n")
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"iter {i}\\n")
    time.sleep(0.03)
(ckpt_dir / "model_3.pt").write_bytes(b"fake-pt-checkpoint")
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


def _wait_run_terminal(client, run_id: str, timeout: float = 10.0) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/api/v1/runs/{run_id}").json()
        if body["status"] in {"completed", "failed", "stopped"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} did not finish within {timeout}s")


def _mcp_call(server: McpServer, req_id: int, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    reply = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        }
    )
    assert reply is not None
    assert "result" in reply, reply
    assert reply["result"]["isError"] is False, reply
    return reply["result"]["structuredContent"]


def test_adr006_thin_clients_never_import_db_or_services() -> None:
    """ADR-006: orw CLI and orw-mcp must be stateless HTTP thin clients."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "orbit_backend"
    forbidden_prefixes = (
        "sqlalchemy",
        "orbit_backend.db",
        "orbit_backend.training",
        "orbit_backend.mjcf",
        "orbit_backend.tasks",
        "orbit_backend.evaluation",
        "orbit_backend.policy",
    )
    for filename in ("agent_client.py", "cli.py", "mcp_server.py"):
        tree = ast.parse((src_root / filename).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(forbidden_prefixes), (filename, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(forbidden_prefixes), (filename, node.module)


def test_mcp_exposes_whitelisted_tools_and_blocks_shell_or_self_approve(client) -> None:  # type: ignore[no-untyped-def]
    mcp_client = OrbitApiClient(actor="mcp", http_client=client)
    server = McpServer(mcp_client)

    init = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and init["result"]["serverInfo"]["name"] == "orw-mcp"

    listed = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert listed is not None
    names = {tool["name"] for tool in listed["result"]["tools"]}
    expected = {
        "import_model",
        "inspect_model",
        "validate_model",
        "update_model_parameters",
        "compare_model_versions",
        "create_task",
        "validate_task",
        "run_smoke_test",
        "list_algorithm_profiles",
        "get_algorithm_profile",
        "create_algorithm_profile",
        "create_experiment",
        "start_training",
        "pause_training",
        "resume_training",
        "stop_training",
        "get_training_metrics",
        "compare_experiments",
        "evaluate_checkpoint",
        "export_policy",
        "create_evaluation_protocol",
        "get_evaluation_protocol",
        "evaluate_protocol",
        "get_evaluation",
        "resume_evaluation",
        "compare_protocol_regression",
        "import_teacher",
        "list_teachers",
        "get_teacher",
        "freeze_teacher",
        "map_teacher_student",
        "record_student_initialization",
    }
    assert names == expected
    assert TOOL_NAMES == expected

    # Forbidden tools rejected via JSON-RPC.
    for forbidden in ("run_shell", "exec_command", "write_file", "approve_run", "reject_run"):
        reply = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": forbidden, "arguments": {}},
            }
        )
        assert reply is not None
        assert "error" in reply
        assert reply["error"]["code"] == -32601

    # Verify stdio transport works line-by-line.
    stdin = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}) + "\n"
    )
    stdout = io.StringIO()
    server.serve_stdio(stdin=stdin, stdout=stdout)
    out_msg = json.loads(stdout.getvalue().strip())
    assert out_msg == {"jsonrpc": "2.0", "id": 10, "result": {}}


def test_mcp_e2e_workflow_approval_metrics_audit_and_events(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """Acceptance Criteria E2E:
    inspect_model -> update_model_parameters(dry_run=true) -> commit -> validate_task
    -> start_training (pending_approval) -> GUI approve -> training launches
    -> get_training_metrics + AuditLog + SSE/WebSocket events.
    """
    from orbit_backend.training import service as training_service

    project = client.post("/api/v1/projects", json={"name": "agent-e2e"}).json()
    project_id = project["id"]

    mjcf_file = tmp_path / "demo_bot.xml"
    mjcf_file.write_text(MINIMAL_MJCF, encoding="utf-8")

    mcp_client = OrbitApiClient(actor="mcp", http_client=client)
    server = McpServer(mcp_client)

    # 1. import_model & inspect_model & validate_model
    imported = _mcp_call(
        server, 1, "import_model", {"project_id": project_id, "file_path": str(mjcf_file), "name": "demo_bot"}
    )
    model_id = imported["model_id"]
    rev1_id = imported["revision_id"]

    inspected = _mcp_call(server, 2, "inspect_model", {"model_id": model_id, "revision_id": rev1_id})
    assert inspected["revision_id"] == rev1_id
    assert inspected["validation_status"] == "valid"

    validated_model = _mcp_call(
        server, 3, "validate_model", {"model_id": model_id, "revision_id": rev1_id, "backend_id": "mujoco_cpu"}
    )
    assert validated_model["validation_status"] == "valid"

    # 2. update_model_parameters(dry_run=True) -> structured diff without creating revision
    preview = _mcp_call(
        server,
        4,
        "update_model_parameters",
        {
            "model_id": model_id,
            "parent_revision_id": rev1_id,
            "overrides": [
                {"target_type": "body", "target_name": "base", "attribute": "mass", "value": 3.5}
            ],
            "dry_run": True,
        },
    )
    assert preview["dry_run"] is True
    assert preview["revision_id"] == rev1_id
    assert preview["diff"]["added"]
    revs_after_dry = client.get(f"/api/v1/models/{model_id}/revisions").json()
    assert len(revs_after_dry) == 1

    # 3. Commit parameter modification & compare_model_versions (?from=&to=)
    committed = _mcp_call(
        server,
        5,
        "update_model_parameters",
        {
            "model_id": model_id,
            "parent_revision_id": rev1_id,
            "overrides": [
                {"target_type": "body", "target_name": "base", "attribute": "mass", "value": 3.5}
            ],
            "dry_run": False,
        },
    )
    rev2_id = committed["revision_id"]
    assert rev2_id != rev1_id
    assert committed["dry_run"] is False
    assert committed["diff"]["added"]

    compared = _mcp_call(
        server,
        6,
        "compare_model_versions",
        {"model_id": model_id, "from_revision_id": rev1_id, "to_revision_id": rev2_id},
    )
    assert compared["from_revision_id"] == rev1_id
    assert compared["to_revision_id"] == rev2_id
    assert len(compared["added"]) == 1

    # 4. create_task(dry_run=True) then commit, then validate_task
    task_spec = {
        "project_id": project_id,
        "name": "walk_bot",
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
    }
    task_preview = _mcp_call(server, 7, "create_task", {**task_spec, "dry_run": True})
    assert task_preview["dry_run"] is True
    assert client.get(f"/api/v1/projects/{project_id}/tasks").json() == []

    created_task = _mcp_call(server, 8, "create_task", {**task_spec, "dry_run": False})
    task_id = created_task["task_id"]
    task_rev_id = created_task["revision_id"]

    validated_task = _mcp_call(
        server,
        9,
        "validate_task",
        {"task_id": task_id, "revision_id": task_rev_id, "model_revision_id": rev2_id},
    )
    assert validated_task["status"] == "valid", validated_task

    # 5. create_experiment + run_smoke_test + start_training (pending_approval)
    exp = _mcp_call(
        server,
        10,
        "create_experiment",
        {
            "project_id": project_id,
            "name": "exp-high-cost",
            "model_revision_id": rev2_id,
            "task_revision_id": task_rev_id,
            "num_envs": 512,
            "max_iterations": 100,
        },
    )
    exp_id = exp["id"]

    original = _install_fast_worker(tmp_path)
    try:
        smoke = _mcp_call(server, 11, "run_smoke_test", {"experiment_id": exp_id})
        smoke_done = _wait_run_terminal(client, smoke["id"])
        assert smoke_done["status"] == "completed"

        # Agent requests formal high-cost training -> MUST enter pending_approval.
        pending = _mcp_call(server, 12, "start_training", {"experiment_id": exp_id})
        run_id = pending["id"]
        assert pending["status"] == "pending_approval"
        assert pending["created_by"] == "mcp"
        approval_meta = pending["spec_snapshot"]["_approval"]
        assert approval_meta["status"] == "pending"
        assert "token" not in approval_meta
        token = client.get("/api/v1/approvals").json()[0]["approval_token"]
        assert isinstance(token, str) and len(token) >= 16

        # Approvals queue exposes the pending run.
        approvals = client.get("/api/v1/approvals", params={"status": "pending"}).json()
        assert any(item["run_id"] == run_id for item in approvals)

        # MCP cannot self-approve (403 APPROVAL_FORBIDDEN), and wrong token is rejected (403).
        mcp_self = client.post(
            f"/api/v1/runs/{run_id}/approve",
            headers={"X-Orbit-Actor": "mcp"},
            json={"actor": "mcp", "approval_token": token},
        )
        assert mcp_self.status_code == 403
        assert mcp_self.json()["error"]["code"] == "APPROVAL_FORBIDDEN"

        bad_token = client.post(
            f"/api/v1/runs/{run_id}/approve",
            headers={"X-Orbit-Actor": "gui"},
            json={"actor": "gui", "approval_token": "wrong-token"},
        )
        assert bad_token.status_code == 403
        assert bad_token.json()["error"]["code"] == "INVALID_APPROVAL_TOKEN"
        assert client.get(f"/api/v1/runs/{run_id}").json()["status"] == "pending_approval"

        # Human approves in GUI -> training starts and produces metrics.
        approved = client.post(
            f"/api/v1/runs/{run_id}/approve",
            headers={"X-Orbit-Actor": "gui"},
            json={"actor": "gui", "approval_token": token, "comment": "LGTM"},
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["status"] in {"starting", "running", "completed"}

        finished = _wait_run_terminal(client, run_id)
        assert finished["status"] == "completed"

        # Agent retrieves training metrics via orw-mcp.
        metrics_payload = _mcp_call(server, 13, "get_training_metrics", {"run_id": run_id})
        assert metrics_payload["run"]["id"] == run_id
        assert len(metrics_payload["metrics"]) >= 1
        assert metrics_payload["metrics"][-1]["iteration"] == 3

        # compare_experiments across smoke + train runs.
        cmp_payload = _mcp_call(
            server, 14, "compare_experiments", {"run_ids": [smoke["id"], run_id]}
        )
        assert len(cmp_payload["runs"]) == 2
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]

    # 6. AuditLog verifies full traceability for writes with actor, diff_summary, status.
    audits = client.get("/api/v1/audit-logs", params={"limit": 200}).json()
    tools_seen = {(row["actor"], row["tool"], row["status"]) for row in audits}
    assert ("mcp", "import_model", "ok") in tools_seen
    assert ("mcp", "update_model_parameters", "dry_run") in tools_seen
    assert ("mcp", "update_model_parameters", "ok") in tools_seen
    assert ("mcp", "create_task", "dry_run") in tools_seen
    assert ("mcp", "create_task", "ok") in tools_seen
    assert ("mcp", "create_experiment", "ok") in tools_seen
    assert ("mcp", "start_training", "pending_approval") in tools_seen
    assert ("gui", "approve_run", "approved") in tools_seen
    # Read-only operations should not pollute write audit logs.
    assert not any(row["tool"] in {"inspect_model", "validate_task", "get_training_metrics"} for row in audits)

    # Confirm parameter diff is recorded in AuditLog.
    override_audits = [row for row in audits if row["tool"] == "update_model_parameters" and row["status"] == "ok"]
    assert override_audits
    assert override_audits[0]["diff_summary"]["diff"]["added"]

    # 7. Real-time events: snapshot + SSE stream + WebSocket.
    events = client.get("/api/v1/events", params={"after_seq": 0, "limit": 50}).json()
    event_types = {item["type"] for item in events}
    assert "model.updated" in event_types
    assert "approval.requested" in event_types
    assert "approval.approved" in event_types

    sse_resp = client.get("/api/v1/events/stream", params={"after_seq": 0, "max_events": 2})
    assert sse_resp.status_code == 200
    assert sse_resp.headers["content-type"].startswith("text/event-stream")
    assert "event:" in sse_resp.text and "data:" in sse_resp.text

    with client.websocket_connect("ws://localhost/api/v1/events/ws?after_seq=0") as ws:
        frame = ws.receive_json()
        assert "seq" in frame and "type" in frame and "payload" in frame


def test_cli_approval_reject_and_audit_flow(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """Verify orw CLI thin client, rejection state machine, and audit listing."""
    from orbit_backend.training import service as training_service

    project = client.post("/api/v1/projects", json={"name": "cli-proj"}).json()
    project_id = project["id"]
    mjcf_file = tmp_path / "bot.xml"
    mjcf_file.write_text(MINIMAL_MJCF, encoding="utf-8")

    cli_client = OrbitApiClient(actor="cli", http_client=client)

    def _run_json(argv: list[str]) -> Any:
        out = io.StringIO()
        err = io.StringIO()
        code = run_cli(argv, client=cli_client, stdout=out, stderr=err)
        assert code == 0, err.getvalue()
        return json.loads(out.getvalue())

    imported = _run_json(["import-model", "--project-id", project_id, "--file", str(mjcf_file), "--name", "cli_bot"])
    model_id = imported["model_id"]
    rev1_id = imported["revision_id"]

    task_spec = {
        "name": "cli_walk",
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
    }
    created_task = _run_json(["create-task", "--project-id", project_id, "--spec-json", json.dumps(task_spec)])
    exp = _run_json(
        [
            "create-experiment",
            "--project-id",
            project_id,
            "--name",
            "cli-exp",
            "--model-revision-id",
            rev1_id,
            "--task-revision-id",
            created_task["revision_id"],
            "--num-envs",
            "256",
            "--max-iterations",
            "50",
        ]
    )

    original = _install_fast_worker(tmp_path)
    try:
        smoke = _run_json(["run-smoke-test", "--experiment-id", exp["id"]])
        assert _wait_run_terminal(client, smoke["id"])["status"] == "completed"

        # CLI without --approve enters pending_approval.
        pending = _run_json(["start-training", "--experiment-id", exp["id"]])
        run_id = pending["id"]
        assert pending["status"] == "pending_approval"

        approvals = _run_json(["approvals", "list", "--status", "pending"])
        assert any(item["run_id"] == run_id for item in approvals)

        # Reject via CLI -> status becomes stopped (never running), subsequent approve fails.
        rejected = _run_json(["approvals", "reject", run_id, "--reason", "too expensive"])
        assert rejected["status"] == "stopped"
        assert rejected["spec_snapshot"]["_approval"]["status"] == "rejected"

        retry_approve = client.post(f"/api/v1/runs/{run_id}/approve", json={"actor": "gui"})
        assert retry_approve.status_code == 409
        assert retry_approve.json()["error"]["code"] == "INVALID_TRANSITION"

        # Audit list via CLI sees cli actor entries.
        cli_audits = _run_json(["audit", "list", "--actor", "cli"])
        assert any(row["tool"] == "reject_run" for row in cli_audits)
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]


def test_openapi_3_1_exposes_agent_contracts(client) -> None:  # type: ignore[no-untyped-def]
    spec = client.get("/openapi.json").json()
    assert spec["openapi"].startswith("3.1")
    paths = spec["paths"]
    for required in (
        "/api/v1/models/{model_id}/revisions/{revision_id}/validate",
        "/api/v1/models/{model_id}/diff",
        "/api/v1/runs/{run_id}/approve",
        "/api/v1/runs/{run_id}/reject",
        "/api/v1/approvals",
        "/api/v1/audit-logs",
        "/api/v1/events/stream",
        "/api/v1/algorithm-profiles",
        "/api/v1/algorithm-profiles/{profile_id}",
        "/api/v1/evaluations/{evaluation_id}/resume",
    ):
        assert required in paths, required


def test_algorithm_profile_cli_and_mcp_create_get_list(client) -> None:  # type: ignore[no-untyped-def]
    payload = {
        "id": "distill_orw68_cli",
        "algorithm": "distillation",
        "hyperparameters": {"learning_rate": 1e-3, "distill_coef": 1.0, "bc_coef": 1.0},
    }
    mcp_client = OrbitApiClient(actor="mcp", http_client=client)
    server = McpServer(mcp_client)
    created = _mcp_call(server, 1, "create_algorithm_profile", payload)
    assert created["id"] == "distill_orw68_cli"
    assert created["version"] == 1
    assert len(created["content_sha256"]) == 64
    fetched_mcp = _mcp_call(server, 2, "get_algorithm_profile", {"profile_id": "distill_orw68_cli"})
    assert fetched_mcp["content_sha256"] == created["content_sha256"]
    listed_mcp = _mcp_call(server, 3, "list_algorithm_profiles", {})
    assert any(item["id"] == "distill_orw68_cli" for item in listed_mcp["profiles"])

    cli_client = OrbitApiClient(actor="cli", http_client=client)

    def _run_json(argv: list[str]) -> Any:
        out = io.StringIO()
        err = io.StringIO()
        code = run_cli(argv, client=cli_client, stdout=out, stderr=err)
        assert code == 0, err.getvalue()
        return json.loads(out.getvalue())

    cli_created = _run_json(
        [
            "create-algorithm-profile",
            "--payload-json",
            json.dumps(
                {
                    "id": "ppo_orw68_cli",
                    "algorithm": "rsl_rl_ppo",
                    "hyperparameters": {"learning_rate": 1e-4, "clip_param": 0.2},
                }
            ),
        ]
    )
    assert cli_created["id"] == "ppo_orw68_cli"
    assert _run_json(["get-algorithm-profile", "--profile-id", "ppo_orw68_cli"])["algorithm"] == "rsl_rl_ppo"
    listed_cli = _run_json(["list-algorithm-profiles"])
    assert any(item["id"] == "ppo_orw68_cli" for item in listed_cli["profiles"])

    from orbit_backend.db.engine import session_scope
    from orbit_backend.db.repository import Repository
    from orbit_backend.domain import AuditLog

    with session_scope(client.app.state.session_factory) as session:
        audits = Repository(session, AuditLog).find(tool="create_algorithm_profile")
        actors = {row.actor for row in audits}
        assert {"mcp", "cli"} <= actors
