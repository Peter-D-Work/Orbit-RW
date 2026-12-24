"""Backend control-plane tests for deployment export adapters (ORW-62)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.agent_client import OrbitApiClient
from orbit_backend.cli import run_cli
from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    Artifact,
    Checkpoint,
    ExperimentRun,
    ExperimentSpec,
    ModelRevision,
    RobotModel,
    TaskDefinition,
    TaskRevision,
)
from orbit_backend.evaluation.deployment_adapter import validate_deployment_adapter_config
from orbit_backend.evaluation.errors import DeploymentAdapterConfigError
from orbit_backend.evaluation.manifest import (
    ONNX_MAX_ABS_ERROR_THRESHOLD,
    build_manifest,
    validate_manifest,
)

SHA = "e" * 64

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")

CUSTOM_PROFILE = {
    "id": "ppo_custom",
    "algorithm": "rsl_rl_ppo",
    "hyperparameters": {"actor_hidden_dims": [128, 64], "activation": "relu"},
}


def _task_revision(task_rev_id: str) -> dict[str, Any]:
    return {
        "id": task_rev_id,
        "task_id": "tsk_x",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": SHA,
        "observations": [{"name": "jp", "component_type": "joint_pos", "params": {}}],
        "observation_contracts": [],
        "observation_mappings": [],
        "action_contracts": [],
        "actions": [{"name": "act", "component_type": "joint_position", "params": {}}],
        "rewards": [],
        "scene": {},
        "role_binding": {"base_body": "base"},
    }


def _seed_checkpoint(client) -> dict[str, str]:  # type: ignore[no-untyped-def]
    project = client.post("/api/v1/projects", json={"name": "adapter-proj"}).json()
    project_id = project["id"]
    factory = client.app.state.session_factory
    store = client.app.state.artifact_store

    compiled_rel = f"{project_id}/models/m1/compiled.xml"
    abs_path = store.root / compiled_rel
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_text(
        "<mujoco><worldbody><body name='base'><freejoint/></body></worldbody></mujoco>",
        encoding="utf-8",
    )
    ckpt_rel = f"{project_id}/experiments/exp/runs/run/checkpoints/model_1.pt"
    ckpt_abs = store.root / ckpt_rel
    ckpt_abs.parent.mkdir(parents=True, exist_ok=True)
    ckpt_bytes = b"fake-checkpoint-bytes"
    ckpt_abs.write_bytes(ckpt_bytes)
    ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()

    with session_scope(factory) as session:
        bundle = Repository(session, Artifact).add(
            Artifact(kind="mjcf_bundle", relative_path=f"{project_id}/robot.xml", size_bytes=1, sha256=SHA)
        )
        compiled = Repository(session, Artifact).add(
            Artifact(kind="compiled_mjcf", relative_path=compiled_rel, size_bytes=10, sha256=SHA)
        )
        ckpt_art = Repository(session, Artifact).add(
            Artifact(kind="checkpoint_pt", relative_path=ckpt_rel, size_bytes=len(ckpt_bytes), sha256=ckpt_sha)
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
                observations=[{"name": "jp", "component_type": "joint_pos", "params": {}}],
                actions=[{"name": "act", "component_type": "joint_position", "params": {}}],
                rewards=[{"name": "r", "component_type": "constant_reward", "params": {"value": 1.0}}],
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
        spec = Repository(session, ExperimentSpec).add(
            ExperimentSpec(
                project_id=project_id,
                name="exp",
                model_revision_id=mrev.id,
                task_revision_id=trev.id,
                backend_id="mjlab_warp",
                algorithm_profile_id="ppo_default",
                num_envs=64,
                max_iterations=5,
                save_interval=5,
            )
        )
        run = Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=spec.id,
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": project_id, "algorithm": CUSTOM_PROFILE},
                dependency_versions={},
                created_by="gui",
            )
        )
        ckpt = Repository(session, Checkpoint).add(
            Checkpoint(
                run_id=run.id,
                iteration=1,
                artifact_id=ckpt_art.id,
                metrics_snapshot={"reward": 1.0},
                verified_finite=True,
            )
        )
        return {
            "project_id": project_id,
            "checkpoint_id": ckpt.id,
            "task_revision_id": trev.id,
            "model_revision_id": mrev.id,
        }


def _wait_status(fetch, *, want: str, timeout_s: float = 10.0) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = fetch()
        status = last.get("status") or (last.get("evaluation") or {}).get("status")
        if status == want:
            return last
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {want}; last={last}")


def _base_manifest(task_revision: dict[str, Any]) -> dict[str, Any]:
    return build_manifest(
        checkpoint_id="ckpt_placeholder",
        checkpoint_sha256=SHA,
        model_revision_id="mrev_placeholder",
        task_revision=task_revision,
        observation_dim=2,
        action_dim=2,
        files={
            "policy.onnx": {"sha256": "a" * 64, "size_bytes": 4},
            "policy.pt": {"sha256": "b" * 64, "size_bytes": 4},
        },
        consistency={
            "max_abs_error": 1e-6,
            "threshold": ONNX_MAX_ABS_ERROR_THRESHOLD,
            "passed": True,
            "num_samples": 4,
        },
        export_id="xprt_placeholder",
    )


def _nested_config(depth: int) -> dict[str, Any]:
    cfg: Any = "leaf"
    for _ in range(depth):
        cfg = {"n": cfg}
    return cfg


REQUEST_SIDE_COMMAND_PAYLOADS: list[Any] = [
    {"kind": "subprocess", "command": ["/bin/sh", "-c", "id"]},
    {"command": ["/usr/bin/python3", "-c", "print(1)"]},
    {"command": ["/bin/cat", "/etc/passwd"]},
    {"kind": "registered", "name": "mock-adapter"},
    {"name": "mock-adapter", "timeout_seconds": 5},
    {"name": "mock-adapter", "entry_point": "mock-adapter"},
]


def test_validate_deployment_adapter_config_normalizes_and_rejects(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    assert validate_deployment_adapter_config(None, workspace_root=workspace) is None
    assert validate_deployment_adapter_config("mock-adapter", workspace_root=workspace) == {
        "name": "mock-adapter"
    }
    assert validate_deployment_adapter_config(
        {"name": "mock.v1", "config": {"k": 1}}, workspace_root=workspace
    ) == {"name": "mock.v1", "config": {"k": 1}}
    assert validate_deployment_adapter_config(
        {"name": "mock.v1"}, workspace_root=workspace
    ) == {"name": "mock.v1"}
    deep_allowed = validate_deployment_adapter_config(
        {"name": "mock.v1", "config": _nested_config(16)}, workspace_root=workspace
    )
    assert deep_allowed is not None and deep_allowed["name"] == "mock.v1"

    assert validate_deployment_adapter_config("a" * 64, workspace_root=workspace) == {
        "name": "a" * 64
    }

    invalid_payloads: list[Any] = [
        "../escape",
        "a/b",
        "a\\b",
        "x..y",
        "-bad",
        "bad name",
        "foo\n",
        "foo\r\n",
        "foo\nbar",
        "a\n",
        "a" * 65,
        {"name": "mock", "config": _nested_config(17)},
        {"name": "mock", "config": {"blob": "x" * (64 * 1024)}},
        {"name": "../evil"},
        {"name": "ok", "unknown": True},
        {"name": "ok", "config": ["bad"]},
        {"name": "ok", "config": {"bad": float("nan")}},
        {"name": "ok", "timeout_seconds": 5},
        123,
    ]
    for payload in invalid_payloads:
        with pytest.raises(DeploymentAdapterConfigError) as excinfo:
            validate_deployment_adapter_config(payload, workspace_root=workspace)
        assert excinfo.value.code == "EXPORT_ADAPTER_INVALID_CONFIG", payload

    # Parity with engine parser: request-supplied argv is never accepted.
    for payload in REQUEST_SIDE_COMMAND_PAYLOADS:
        with pytest.raises(DeploymentAdapterConfigError) as excinfo:
            validate_deployment_adapter_config(payload, workspace_root=workspace)
        assert excinfo.value.code == "EXPORT_ADAPTER_INVALID_CONFIG", payload
        if isinstance(payload, dict) and "command" in payload:
            assert "allowlist" in str(excinfo.value)


def test_validate_deployment_adapter_config_checks_allowlist_file(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    script = workspace / "adapters" / "mock_adapter.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('{}')\n", encoding="utf-8")
    allowlist = workspace / "deployment_adapters.json"
    allowlist.write_text(
        json.dumps(
            {
                "named-subprocess": {
                    "command": [sys.executable, "adapters/mock_adapter.py"],
                    "timeout_seconds": 12,
                    "env_allow": ["MOCK_FLAG"],
                }
            }
        ),
        encoding="utf-8",
    )
    assert validate_deployment_adapter_config(
        {"name": "named-subprocess", "config": {"k": 1}}, workspace_root=workspace
    ) == {"name": "named-subprocess", "config": {"k": 1}}

    outside = tmp_path / "outside.py"
    outside.write_text("print('{}')\n", encoding="utf-8")
    invalid_allowlists: list[Any] = [
        "{not json",
        "[]",
        {"bad/name": {"command": [sys.executable]}},
        {"x": "not-an-object"},
        {"x": {"command": [sys.executable, "adapters/missing.py"]}},
        {"x": {"command": ["definitely-not-a-real-binary-xyz"]}},
        {"x": {"command": [sys.executable, str(outside)]}},
        {"x": {"command": [sys.executable], "extra": 1}},
        {"x": {"command": [sys.executable], "timeout_seconds": 0}},
        {"x": {"command": [sys.executable], "env_allow": ["bad-name"]}},
        {"x": {"command": [sys.executable], "env_allow": "PATH"}},
        {"x": {"command": [sys.executable], "env_allow": ["PATH", "PATH"]}},
        '{"x": {"command": ["/bin/sh"]}, "x": {"command": ["/bin/sh"]}}',
        "[" * 100000 + "]" * 100000,
    ]
    for content in invalid_allowlists:
        if isinstance(content, str):
            allowlist.write_text(content, encoding="utf-8")
        else:
            allowlist.write_text(json.dumps(content), encoding="utf-8")
        with pytest.raises(DeploymentAdapterConfigError) as excinfo:
            validate_deployment_adapter_config("any-name", workspace_root=workspace)
        assert excinfo.value.code == "EXPORT_ADAPTER_INVALID_CONFIG", content


def _manifest_with_extension(**overrides: Any) -> dict[str, Any]:
    task = _task_revision("trev_manifest")
    extension: dict[str, Any] = {
        "adapter_id": "mock-deployment",
        "adapter_version": "1.0.0",
        "generated_files": [
            {
                "name": "deployment/contract.json",
                "sha256": "c" * 64,
                "size_bytes": 12,
            }
        ],
        "preflight": {"passed": True, "checks": [{"name": "schema", "ok": True}], "errors": []},
        "metadata": {"runtime": "mock"},
    }
    extension.update(overrides)
    return build_manifest(
        checkpoint_id="ckpt_manifest",
        checkpoint_sha256=SHA,
        model_revision_id="mrev_manifest",
        task_revision=task,
        observation_dim=8,
        action_dim=4,
        files={
            "policy.onnx": {"sha256": "a" * 64, "size_bytes": 10},
            "policy.pt": {"sha256": "b" * 64, "size_bytes": 20},
        },
        consistency={
            "max_abs_error": 1e-6,
            "threshold": ONNX_MAX_ABS_ERROR_THRESHOLD,
            "passed": True,
            "num_samples": 8,
        },
        export_id="xprt_manifest",
        deployment_extensions=extension,
    )


def test_manifest_deployment_extensions_validation() -> None:
    legacy = build_manifest(
        checkpoint_id="ckpt_legacy",
        checkpoint_sha256=SHA,
        model_revision_id="mrev_legacy",
        task_revision=_task_revision("trev_legacy"),
        observation_dim=8,
        action_dim=4,
        files={
            "policy.onnx": {"sha256": "a" * 64, "size_bytes": 10},
            "policy.pt": {"sha256": "b" * 64, "size_bytes": 20},
        },
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 8},
        export_id="xprt_legacy",
    )
    assert "deployment_extensions" not in legacy
    assert validate_manifest(legacy) == []

    manifest = _manifest_with_extension()
    assert validate_manifest(manifest) == []
    assert manifest["deployment_extensions"]["generated_files"][0]["name"] == "deployment/contract.json"

    assert validate_manifest(
        _manifest_with_extension(preflight={"passed": False, "checks": [], "errors": ["bad"]})
    )
    assert validate_manifest(
        _manifest_with_extension(
            generated_files=[{"name": "../escape.json", "sha256": "c" * 64, "size_bytes": 1}]
        )
    )
    for protected in ("policy.onnx", "bundle.zip", "export_spec.json"):
        assert validate_manifest(
            _manifest_with_extension(
                generated_files=[{"name": protected, "sha256": "c" * 64, "size_bytes": 1}]
            )
        )
    assert validate_manifest(
        _manifest_with_extension(
            generated_files=[
                {"name": "x" * 513, "sha256": "c" * 64, "size_bytes": 1}
            ]
        )
    )
    assert validate_manifest(
        _manifest_with_extension(
            generated_files=[
                {"name": "x" * 256 + ".txt", "sha256": "c" * 64, "size_bytes": 1}
            ]
        )
    )
    assert validate_manifest(
        _manifest_with_extension(
            generated_files=[{"name": "deployment/a.json", "sha256": "not-a-sha", "size_bytes": 1}]
        )
    )
    assert validate_manifest(
        _manifest_with_extension(
            generated_files=[{"name": "deployment/a.json", "sha256": "c" * 64, "size_bytes": -1}]
        )
    )
    assert validate_manifest(
        _manifest_with_extension(
            generated_files=[
                {"name": "deployment/a.json", "sha256": "c" * 64, "size_bytes": 1},
                {"name": "deployment/a.json", "sha256": "c" * 64, "size_bytes": 1},
            ]
        )
    )


def _write_fake_export_worker(
    workspace: Path,
    task_revision: dict[str, Any],
    *,
    corrupt_hash: str | None = None,
    reservation_symlink: tuple[str, Path] | None = None,
    include_deployment: bool = True,
) -> Path:
    script = workspace / "adapters" / "fake_export.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    base_manifest = json.dumps(_base_manifest(_task_revision("trev_placeholder")))
    deployment_block = (
        """
content = json.dumps({
    "task_id": spec["task_revision"]["task_id"],
    "adapter_config": (spec.get("deployment_adapter") or {}).get("config"),
}).encode("utf-8")
target = out / "deployment" / "contract.json"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_bytes(content)
manifest["deployment_extensions"] = {
    "adapter_id": "subprocess-mock",
    "adapter_version": "0.1.0",
    "generated_files": [{
        "name": "deployment/contract.json",
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
    }],
    "preflight": {"passed": True, "checks": [{"name": "contract", "ok": True}], "errors": []},
    "metadata": {"runtime": "mock"},
}
"""
        if include_deployment
        else ""
    )
    script.write_text(
        f"""
import hashlib, json, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text(encoding="utf-8"))
manifest = json.loads({base_manifest!r})
manifest["export_id"] = spec["export_id"]
manifest["checkpoint_id"] = spec["checkpoint_id"]
manifest["model_revision_id"] = spec["model_revision_id"]
manifest["task_revision_id"] = spec["task_revision"]["id"]
manifest["task_revision"] = spec["task_revision"]
{deployment_block}
onnx_bytes = b"onnx"
pt_bytes = Path(spec["checkpoint_path"]).read_bytes()
(out / "policy.onnx").write_bytes(onnx_bytes)
(out / "policy.pt").write_bytes(pt_bytes)
manifest["files"] = {{
    "policy.onnx": {{"name": "policy.onnx", "sha256": hashlib.sha256(onnx_bytes).hexdigest(), "size_bytes": len(onnx_bytes)}},
    "policy.pt": {{"name": "policy.pt", "sha256": hashlib.sha256(pt_bytes).hexdigest(), "size_bytes": len(pt_bytes)}},
}}
CORRUPT = {corrupt_hash!r}
if CORRUPT:
    manifest["files"][CORRUPT]["sha256"] = "0" * 64
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")
RESERVED = {reservation_symlink[0] if reservation_symlink else None!r}
VICTIM = {str(reservation_symlink[1]) if reservation_symlink else None!r}
if RESERVED and VICTIM:
    (out / RESERVED).unlink(missing_ok=True)
    (out / RESERVED).symlink_to(VICTIM)
(out / "result.json").write_text(json.dumps({{"ok": True, "max_abs_error": 1e-6}}), encoding="utf-8")
print(json.dumps({{"ok": True}}))
""",
        encoding="utf-8",
    )
    return script


def test_export_api_with_deployment_adapter_persists_and_returns_outputs(client) -> None:  # type: ignore[no-untyped-def]
    import zipfile

    from orbit_backend.evaluation import service as service_mod

    workspace = client.app.state.settings.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    ids = _seed_checkpoint(client)
    task = _task_revision(ids["task_revision_id"])
    script = _write_fake_export_worker(workspace, task)
    (workspace / "deployment_adapters.json").write_text(
        json.dumps(
            {
                "named-subprocess": {
                    "command": [sys.executable, "adapters/fake_export.py"],
                    "timeout_seconds": 20,
                }
            }
        ),
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured["spec"] = json.loads(spec_path.read_text(encoding="utf-8"))
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
            json={
                "prefer_gpu": False,
                "deployment_adapter": {
                    "name": "named-subprocess",
                    "config": {"flavor": "test"},
                },
            },
        )
        assert response.status_code == 201, response.text
        export_id = response.json()["id"]
        assert captured["spec"]["deployment_adapter"] == {
            "name": "named-subprocess",
            "config": {"flavor": "test"},
        }

        result = _wait_status(
            lambda: client.get(f"/api/v1/exports/{export_id}").json(),
            want="completed",
        )
        assert result["status"] == "completed"
        extension = result["deployment_extensions"]
        assert extension["adapter_id"] == "subprocess-mock"
        assert extension["preflight"]["passed"] is True
        entry = extension["generated_files"][0]
        assert entry["name"] == "deployment/contract.json"

        dep_info = result["deployment_files"]["deployment/contract.json"]
        assert dep_info["sha256"] == entry["sha256"]
        assert dep_info["size_bytes"] == entry["size_bytes"]
        downloaded = client.get(dep_info["url"])
        assert downloaded.status_code == 200
        contract = downloaded.content
        assert entry["sha256"] == hashlib.sha256(contract).hexdigest()
        assert entry["size_bytes"] == len(contract)
        assert json.loads(contract)["adapter_config"] == {"flavor": "test"}

        bundle = client.get(f"/api/v1/artifacts/{result['bundle_artifact_id']}/content")
        zpath = workspace / "bundle_check.zip"
        zpath.write_bytes(bundle.content)
        with zipfile.ZipFile(zpath) as archive:
            assert "deployment/contract.json" in set(archive.namelist())
            manifest = json.loads(archive.read("manifest.json"))
            assert manifest["deployment_extensions"]["generated_files"][0]["name"] == (
                "deployment/contract.json"
            )

        policy = client.post(
            f"/api/v1/projects/{ids['project_id']}/policies",
            json={"name": "adapter-policy", "checkpoint_id": ids["checkpoint_id"]},
        ).json()
        assert policy["deployment_files"][0]["name"] == "deployment/contract.json"
        assert policy["deployment_files"][0]["url"].startswith("/api/v1/artifacts/")

        cli_client = OrbitApiClient(actor="cli", http_client=client)
        out = io.StringIO()
        err = io.StringIO()
        assert run_cli(["get-export", "--export-id", export_id], client=cli_client, stdout=out, stderr=err) == 0
        cli_result = json.loads(out.getvalue())
        assert cli_result["deployment_extensions"]["preflight"]["passed"] is True
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]


@pytest.mark.parametrize("payload", REQUEST_SIDE_COMMAND_PAYLOADS)
def test_export_api_rejects_request_supplied_command(client, payload: Any) -> None:  # type: ignore[no-untyped-def]
    workspace = client.app.state.settings.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    ids = _seed_checkpoint(client)
    response = client.post(
        f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
        json={"prefer_gpu": False, "deployment_adapter": payload},
    )
    assert response.status_code == 400, response.text
    body = response.json()
    assert body["error"]["code"] == "EXPORT_ADAPTER_INVALID_CONFIG"
    if isinstance(payload, dict) and "command" in payload:
        assert "allowlist" in body["error"]["message"]


def test_export_api_rejects_deep_or_huge_adapter_config(client) -> None:  # type: ignore[no-untyped-def]
    workspace = client.app.state.settings.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    ids = _seed_checkpoint(client)
    for config in (_nested_config(20), {"blob": "x" * (64 * 1024)}):
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
            json={
                "prefer_gpu": False,
                "deployment_adapter": {"name": "mock-adapter", "config": config},
            },
        )
        assert response.status_code == 400, response.text
        body = response.json()
        assert body["error"]["code"] == "EXPORT_ADAPTER_INVALID_CONFIG"


def test_export_api_maps_adapter_preflight_failure_to_structured_error(client) -> None:  # type: ignore[no-untyped-def]
    from orbit_backend.evaluation import service as service_mod

    workspace = client.app.state.settings.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    ids = _seed_checkpoint(client)
    script = workspace / "adapters" / "failing_export.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        """
import json, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "result.json").write_text(json.dumps({
    "ok": False,
    "error": {
        "code": "EXPORT_ADAPTER_PREFLIGHT_FAILED",
        "message": "deployment adapter preflight failed: missing calibration",
        "details": {
            "adapter_id": "subprocess-mock",
            "preflight": {"passed": False, "checks": [], "errors": ["missing calibration"]},
        },
    },
}), encoding="utf-8")
print(json.dumps({"ok": False}))
sys.exit(6)
""",
        encoding="utf-8",
    )

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
            json={
                "prefer_gpu": False,
                "deployment_adapter": "failing-adapter",
            },
        )
        assert response.status_code == 201, response.text
        export_id = response.json()["id"]
        result = _wait_status(
            lambda: client.get(f"/api/v1/exports/{export_id}").json(),
            want="failed",
        )
        assert result["status"] == "failed"
        assert "EXPORT_ADAPTER_PREFLIGHT_FAILED" in result["error"]
        detail = result["error_detail"]
        assert detail["code"] == "EXPORT_ADAPTER_PREFLIGHT_FAILED"
        assert detail["exit_code"] == 6
        assert detail["details"]["preflight"]["passed"] is False
        assert detail["details"]["preflight"]["errors"] == ["missing calibration"]
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]


@pytest.mark.parametrize("reserved", ["bundle.zip", "manifest.json"])
def test_finalize_does_not_follow_worker_planted_symlink(client, reserved: str) -> None:  # type: ignore[no-untyped-def]
    from orbit_backend.evaluation import service as service_mod

    workspace = client.app.state.settings.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    ids = _seed_checkpoint(client)
    victim = workspace / "victim.bin"
    victim.write_bytes(b"VICTIM ORIGINAL BYTES")
    script = _write_fake_export_worker(
        workspace,
        _task_revision(ids["task_revision_id"]),
        reservation_symlink=(reserved, victim),
    )
    captured_out: list[Path] = []

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured_out.append(output_dir)
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
            json={"prefer_gpu": False},
        )
        assert response.status_code == 201, response.text
        export_id = response.json()["id"]
        if reserved == "manifest.json":
            result = _wait_status(
                lambda: client.get(f"/api/v1/exports/{export_id}").json(),
                want="failed",
            )
            assert "not a regular file" in result["error"]
            assert victim.read_bytes() == b"VICTIM ORIGINAL BYTES"
        else:
            result = _wait_status(
                lambda: client.get(f"/api/v1/exports/{export_id}").json(),
                want="completed",
            )
            assert victim.read_bytes() == b"VICTIM ORIGINAL BYTES"
            bundle_path = captured_out[0] / "bundle.zip"
            assert bundle_path.is_file() and not bundle_path.is_symlink()
            import zipfile

            with zipfile.ZipFile(bundle_path) as archive:
                assert {"policy.onnx", "policy.pt", "manifest.json"} <= set(archive.namelist())
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]


@pytest.mark.parametrize("corrupt", ["policy.onnx", "policy.pt"])
def test_finalize_rejects_core_artifact_hash_mismatch(client, corrupt: str) -> None:  # type: ignore[no-untyped-def]
    from orbit_backend.evaluation import service as service_mod

    workspace = client.app.state.settings.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    ids = _seed_checkpoint(client)
    script = _write_fake_export_worker(
        workspace, _task_revision(ids["task_revision_id"]), corrupt_hash=corrupt
    )

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
            json={"prefer_gpu": False},
        )
        assert response.status_code == 201, response.text
        export_id = response.json()["id"]
        result = _wait_status(
            lambda: client.get(f"/api/v1/exports/{export_id}").json(),
            want="failed",
        )
        assert f"export file hash mismatch: {corrupt}" in result["error"]
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]


def _run_simple_export(client, *, umask: int | None = None) -> tuple[dict[str, Any], Path]:
    from orbit_backend.evaluation import service as service_mod

    workspace = client.app.state.settings.workspace
    workspace.mkdir(parents=True, exist_ok=True)
    ids = _seed_checkpoint(client)
    script = _write_fake_export_worker(
        workspace, _task_revision(ids["task_revision_id"]), include_deployment=False
    )
    captured_out: list[Path] = []

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured_out.append(output_dir)
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    previous_umask = os.umask(umask) if umask is not None else None
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/exports",
            json={"prefer_gpu": False},
        )
        assert response.status_code == 201, response.text
        export_id = response.json()["id"]
        result = _wait_status(
            lambda: client.get(f"/api/v1/exports/{export_id}").json(),
            want="completed",
        )
    finally:
        if previous_umask is not None:
            os.umask(previous_umask)
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]
    return result, captured_out[0]


def test_legacy_bundle_zip_metadata_matches_archive_write(client) -> None:  # type: ignore[no-untyped-def]
    import zipfile

    result, output_dir = _run_simple_export(client)
    assert "deployment_extensions" not in result
    bundle = client.get(f"/api/v1/artifacts/{result['bundle_artifact_id']}/content")
    assert bundle.status_code == 200
    reference = io.BytesIO()
    with zipfile.ZipFile(reference, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(output_dir / "policy.onnx", "policy.onnx")
        archive.write(output_dir / "policy.pt", "policy.pt")
        archive.write(output_dir / "manifest.json", "manifest.json")
    actual_zip = zipfile.ZipFile(io.BytesIO(bundle.content))
    reference_zip = zipfile.ZipFile(io.BytesIO(reference.getvalue()))
    assert actual_zip.namelist() == reference_zip.namelist() == [
        "policy.onnx",
        "policy.pt",
        "manifest.json",
    ]
    for name in reference_zip.namelist():
        actual_info = actual_zip.getinfo(name)
        ref_info = reference_zip.getinfo(name)
        assert actual_zip.read(name) == reference_zip.read(name)
        assert actual_info.date_time == ref_info.date_time
        assert actual_info.external_attr == ref_info.external_attr
        assert actual_info.compress_type == ref_info.compress_type
    assert bundle.content == reference.getvalue()


@pytest.mark.parametrize(
    ("umask", "expected"),
    [(0o002, 0o664), (0o022, 0o644)],
)
def test_export_bundle_mode_respects_umask(
    client, umask: int, expected: int
) -> None:  # type: ignore[no-untyped-def]
    import stat

    _result, output_dir = _run_simple_export(client, umask=umask)
    mode = stat.S_IMODE((output_dir / "bundle.zip").stat().st_mode)
    assert mode == expected


def test_cli_deployment_adapter_arg_handles_huge_number_and_deep_json() -> None:
    from orbit_backend.cli import _load_deployment_adapter_arg

    huge = "9" * 10000
    assert _load_deployment_adapter_arg(huge) == huge
    deep = "[" * 100000 + "]" * 100000
    assert _load_deployment_adapter_arg(deep) == deep

    captured: dict[str, Any] = {}

    class _RecorderClient:
        def export_policy(self, **kwargs: Any) -> dict[str, Any]:
            captured["export"] = kwargs
            return {"id": "xprt_cli", "status": "running"}

    out = io.StringIO()
    assert (
        run_cli(
            [
                "export-policy",
                "--checkpoint-id",
                "ckpt_1",
                "--deployment-adapter",
                huge,
            ],
            client=_RecorderClient(),  # type: ignore[arg-type]
            stdout=out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert captured["export"]["deployment_adapter"] == huge


def test_cli_export_policy_forwards_deployment_adapter(tmp_path: Path) -> None:
    captured: dict[str, Any] = {}

    class _RecorderClient:
        def export_policy(self, **kwargs: Any) -> dict[str, Any]:
            captured["export"] = kwargs
            return {"id": "xprt_cli", "status": "running"}

        def get_export(self, **kwargs: Any) -> dict[str, Any]:
            captured["get"] = kwargs
            return {"id": "xprt_cli", "status": "completed"}

    client = _RecorderClient()
    out = io.StringIO()
    adapter_cfg = {"name": "mock-adapter", "config": {"k": 1}}
    assert (
        run_cli(
            [
                "export-policy",
                "--checkpoint-id",
                "ckpt_1",
                "--deployment-adapter",
                json.dumps(adapter_cfg),
            ],
            client=client,  # type: ignore[arg-type]
            stdout=out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert captured["export"] == {
        "checkpoint_id": "ckpt_1",
        "prefer_gpu": False,
        "deployment_adapter": adapter_cfg,
    }
    assert run_cli(["get-export", "--export-id", "xprt_cli"], client=client, stdout=out, stderr=io.StringIO()) == 0  # type: ignore[arg-type]
    assert captured["get"] == {"export_id": "xprt_cli"}

    for raw, expected in (
        ("my-adapter", "my-adapter"),
        ("123", "123"),
        (json.dumps({"name": "obj-adapter", "config": {"k": 2}}), {"name": "obj-adapter", "config": {"k": 2}}),
    ):
        out = io.StringIO()
        assert (
            run_cli(
                [
                    "export-policy",
                    "--checkpoint-id",
                    "ckpt_1",
                    "--deployment-adapter",
                    raw,
                ],
                client=client,  # type: ignore[arg-type]
                stdout=out,
                stderr=io.StringIO(),
            )
            == 0
        )
        assert captured["export"]["deployment_adapter"] == expected

    adapter_file = tmp_path / "adapter.json"
    adapter_file.write_text(json.dumps({"name": "file-adapter"}), encoding="utf-8")
    assert (
        run_cli(
            [
                "export-policy",
                "--checkpoint-id",
                "ckpt_1",
                "--deployment-adapter",
                f"@{adapter_file}",
            ],
            client=client,  # type: ignore[arg-type]
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    assert captured["export"]["deployment_adapter"] == {"name": "file-adapter"}


def test_backend_adapter_modules_do_not_import_gpu_libraries() -> None:
    import subprocess

    code = (
        "import sys; "
        "import orbit_backend.evaluation.deployment_adapter; "
        "import orbit_backend.evaluation.manifest; "
        "assert 'torch' not in sys.modules and 'mjlab' not in sys.modules and 'warp' not in sys.modules"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr