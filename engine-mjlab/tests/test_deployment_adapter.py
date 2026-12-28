"""CPU-only tests for the deployment export adapter boundary (ORW-62)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import orbit_engine_mjlab.deployment_adapter as da
from orbit_engine_mjlab.deployment_adapter import (
    DEPLOYMENT_ADAPTER_ALLOWLIST_ENV,
    DEPLOYMENT_EXTENSIONS_KEY,
    EXPORT_ADAPTER_FAILED,
    EXPORT_ADAPTER_INVALID_CONFIG,
    EXPORT_ADAPTER_INVALID_RESULT,
    EXPORT_ADAPTER_NOT_FOUND,
    EXPORT_ADAPTER_PATH_ESCAPE,
    EXPORT_ADAPTER_PREFLIGHT_FAILED,
    EXPORT_ADAPTER_PROTECTED_FILE,
    MAX_OUTPUT_BYTES,
    MAX_PATH_LENGTH,
    MAX_SEGMENT_BYTES,
    DeploymentAdapterError,
    DeploymentExportContext,
    load_subprocess_allowlist,
    parse_deployment_adapter_spec,
    register_deployment_adapter,
    registered_deployment_adapters,
    run_configured_deployment_adapter,
    run_deployment_adapter,
    unregister_deployment_adapter,
)

FIXTURE_ARM = (
    Path(__file__).resolve().parents[2]
    / "backend"
    / "tests"
    / "fixtures"
    / "mjcf"
    / "arm"
    / "robot.xml"
)

# Request payloads that must be rejected identically by the engine parser and
# the backend request validator (request-supplied argv is never allowed).
REQUEST_SIDE_COMMAND_PAYLOADS: list[Any] = [
    {"kind": "subprocess", "command": ["/bin/sh", "-c", "id"]},
    {"command": ["/usr/bin/python3", "-c", "print(1)"]},
    {"command": ["/bin/cat", "/etc/passwd"]},
    {"kind": "registered", "name": "mock-adapter"},
    {"name": "mock-adapter", "timeout_seconds": 5},
    {"name": "mock-adapter", "entry_point": "mock-adapter"},
]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _MockAdapter:
    adapter_id = "mock-deployment"
    adapter_version = "1.2.3"

    def __init__(
        self,
        *,
        files: dict[str, bytes] | None = None,
        generated: list[str] | None = None,
        preflight: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        hook_result: dict[str, Any] | None = None,
        on_export: Any = None,
        result_override: dict[str, Any] | None = None,
    ) -> None:
        self.files = files if files is not None else {"deployment/contract.json": b'{"ok": true}\n'}
        self.generated = generated
        self.preflight_result = preflight if preflight is not None else {"passed": True, "checks": ["contract"], "errors": []}
        self.metadata = metadata if metadata is not None else {"runtime": "mock"}
        self.hook_result = hook_result
        self.on_export = on_export
        self.result_override = result_override
        self.seen_context: DeploymentExportContext | None = None

    def export(self, context: DeploymentExportContext) -> dict[str, Any]:
        self.seen_context = context
        if self.on_export is not None:
            self.on_export(context)
        for rel, content in self.files.items():
            target = context.output_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        if self.result_override is not None:
            return self.result_override
        return {
            "adapter_id": self.adapter_id,
            "adapter_version": self.adapter_version,
            "generated_files": self.generated if self.generated is not None else list(self.files),
            "preflight": self.preflight_result,
            "metadata": self.metadata,
        }

    def preflight(self, context: DeploymentExportContext) -> dict[str, Any] | None:
        return self.hook_result


def _make_export_dir(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    workspace = tmp_path / "workspace"
    out = workspace / "out"
    out.mkdir(parents=True)
    (out / "policy.onnx").write_bytes(b"onnx-bytes")
    (out / "policy.pt").write_bytes(b"pt-bytes")
    manifest = {
        "schema_version": 1,
        "export_id": "xprt_test",
        "task_revision": {
            "id": "trev_test",
            "task_id": "tsk_test",
            "control_dt": 0.02,
        },
        "action_clip": {"act": {"joint_a": [-0.5, 0.5]}},
        "files": {
            "policy.onnx": {"sha256": _sha256(b"onnx-bytes"), "size_bytes": 10, "name": "policy.onnx"},
            "policy.pt": {"sha256": _sha256(b"pt-bytes"), "size_bytes": 8, "name": "policy.pt"},
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return workspace, out, manifest


def _context(out: Path, manifest: dict[str, Any], config: dict[str, Any] | None = None) -> DeploymentExportContext:
    return DeploymentExportContext(
        output_dir=out,
        manifest=manifest,
        onnx_path=out / "policy.onnx",
        task_revision={"id": "trev_test", "task_id": "tsk_test", "control_dt": 0.02},
        adapter_config=config or {},
    )


def _write_script(workspace: Path, body: str, name: str = "mock_adapter.py") -> Path:
    script = workspace / "adapters" / name
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(body, encoding="utf-8")
    return script


def _write_allowlist(workspace: Path, entries: dict[str, Any] | str, *, name: str = "deployment_adapters.json") -> Path:
    path = workspace / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(entries, str):
        path.write_text(entries, encoding="utf-8")
    else:
        path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return path


def _run_with_adapter(
    context: DeploymentExportContext,
    factory: Any,
    name: str,
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    register_deployment_adapter(name, factory)
    try:
        return run_deployment_adapter(
            parse_deployment_adapter_spec(name),
            context,
            workspace_root=workspace_root or context.output_dir.parent,
        )
    finally:
        unregister_deployment_adapter(name)


def _run_configured(
    spec_raw: Any,
    *,
    workspace: Path,
    out: Path,
    manifest: dict[str, Any],
) -> dict[str, Any] | None:
    return run_configured_deployment_adapter(
        spec_raw=spec_raw,
        workspace_root=workspace,
        output_dir=out,
        manifest=manifest,
        onnx_path=out / "policy.onnx",
        task_revision=manifest["task_revision"],
    )


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    before = dict(da._REGISTERED_ADAPTERS)  # noqa: SLF001
    yield
    da._REGISTERED_ADAPTERS.clear()  # noqa: SLF001
    da._REGISTERED_ADAPTERS.update(before)  # noqa: SLF001


def test_parse_request_accepts_name_and_config_only() -> None:
    assert parse_deployment_adapter_spec(None) is None
    spec = parse_deployment_adapter_spec("mock-adapter")
    assert spec is not None and spec.name == "mock-adapter" and spec.config == {}

    with_config = parse_deployment_adapter_spec({"name": "mock-adapter", "config": {"k": 1}})
    assert with_config is not None
    assert with_config.name == "mock-adapter"
    assert with_config.config == {"k": 1}

    plain = parse_deployment_adapter_spec({"name": "mock-adapter"})
    assert plain is not None and plain.config == {}


@pytest.mark.parametrize("payload", REQUEST_SIDE_COMMAND_PAYLOADS)
def test_parse_request_rejects_commands_and_unsupported_fields(payload: Any) -> None:
    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec(payload)
    assert excinfo.value.code == EXPORT_ADAPTER_INVALID_CONFIG
    if isinstance(payload, dict) and "command" in payload:
        assert "allowlist" in excinfo.value.message


@pytest.mark.parametrize(
    "payload",
    [
        "../evil",
        "a/b",
        "a\\b",
        "x..y",
        "",
        "  ",
        "-bad",
        "bad name",
        "bad\x00name",
        {"name": "../evil"},
        {"name": "mock", "config": ["not", "object"]},
        {"name": "mock", "config": {"bad": float("nan")}},
        {"name": "mock", "timeout_seconds": 5},
        {"name": "mock", "unknown": True},
        123,
    ],
)
def test_parse_request_rejects_invalid_names_and_shapes(payload: Any) -> None:
    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec(payload)
    assert excinfo.value.code == EXPORT_ADAPTER_INVALID_CONFIG


def test_registered_adapter_success_records_hashes_and_preflight(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    payload = b'{"contract": "deployment"}\n'
    adapter = _MockAdapter(files={"deployment/contract.json": payload}, metadata={"flavor": "x"})
    register_deployment_adapter("mock-deployment", lambda: adapter)
    assert "mock-deployment" in registered_deployment_adapters()

    extension = _run_configured(
        {"name": "mock-deployment", "config": {"alpha": 1}},
        workspace=workspace,
        out=out,
        manifest=manifest,
    )
    assert extension is not None
    assert extension["adapter_id"] == "mock-deployment"
    assert extension["adapter_version"] == "1.2.3"
    assert extension["generated_files"] == [
        {"name": "deployment/contract.json", "sha256": _sha256(payload), "size_bytes": len(payload)}
    ]
    assert extension["preflight"] == {"passed": True, "checks": ["contract"], "errors": []}
    assert extension["metadata"] == {"flavor": "x"}
    assert adapter.seen_context is not None
    assert adapter.seen_context.adapter_config == {"alpha": 1}
    assert adapter.seen_context.manifest["action_clip"] == {"act": {"joint_a": [-0.5, 0.5]}}
    assert adapter.seen_context.task_revision["control_dt"] == 0.02
    assert adapter.seen_context.onnx_path == out / "policy.onnx"

    unregister_deployment_adapter("mock-deployment")
    assert "mock-deployment" not in registered_deployment_adapters()


def test_unset_adapter_is_noop_and_unknown_adapter_rejected(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    assert _run_configured(None, workspace=workspace, out=out, manifest=manifest) is None
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("missing-adapter", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_NOT_FOUND


def test_preflight_can_detect_joint_pos_semantics_mismatch(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    expected = {
        "q": {
            "mode": "relative",
            "relative_to": "default",
            "joint_names": ["hip", "knee"],
            "home": [0.25, 0.0],
        }
    }
    manifest["joint_pos_semantics"] = expected
    manifest["observation_contract"] = {
        "contract_id": "student",
        "role": "student",
        "joint_pos_semantics": expected,
    }
    seen: dict[str, Any] = {}

    class _SemanticsAdapter(_MockAdapter):
        def preflight(self, context: DeploymentExportContext) -> dict[str, Any]:
            seen["context_semantics"] = context.joint_pos_semantics
            seen["payload_semantics"] = context.to_payload()["joint_pos_semantics"]
            runtime_home = {"q": {**expected["q"], "home": [0.0, 0.0]}}
            passed = context.joint_pos_semantics == runtime_home
            return {
                "passed": passed,
                "checks": [{"name": "joint_pos_semantics", "passed": passed}],
                "errors": [] if passed else ["joint_pos_semantics: home mismatch"],
            }

    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_with_adapter(
            _context(out, manifest),
            lambda: _SemanticsAdapter(),
            "semantics-mismatch",
        )
    assert excinfo.value.code == EXPORT_ADAPTER_PREFLIGHT_FAILED
    assert "joint_pos_semantics: home mismatch" in excinfo.value.message
    assert seen["context_semantics"] == expected
    assert seen["payload_semantics"] == expected


def test_preflight_false_and_hook_failure_block_export(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    context = _context(out, manifest)

    failing = _MockAdapter(
        preflight={"passed": False, "checks": ["shape"], "errors": ["joint order mismatch"]}
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_with_adapter(context, lambda: failing, "fail")
    assert excinfo.value.code == EXPORT_ADAPTER_PREFLIGHT_FAILED
    assert "joint order mismatch" in excinfo.value.message
    assert excinfo.value.details["preflight"]["passed"] is False
    assert excinfo.value.details["generated_files"] == ["deployment/contract.json"]

    hook_failing = _MockAdapter(
        hook_result={"passed": False, "checks": ["hook"], "errors": ["limit exceeded"]}
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_with_adapter(context, lambda: hook_failing, "hook-fail")
    assert excinfo.value.code == EXPORT_ADAPTER_PREFLIGHT_FAILED
    preflight = excinfo.value.details["preflight"]
    assert preflight["passed"] is False
    assert preflight["checks"] == ["contract", "hook"]
    assert preflight["errors"] == ["limit exceeded"]


@pytest.mark.parametrize(
    ("rel", "code"),
    [
        ("../escape.txt", EXPORT_ADAPTER_PATH_ESCAPE),
        ("/tmp/abs.txt", EXPORT_ADAPTER_PATH_ESCAPE),
        ("sub/../../escape.txt", EXPORT_ADAPTER_PATH_ESCAPE),
        ("a\\b.txt", EXPORT_ADAPTER_PATH_ESCAPE),
        ("policy.onnx", EXPORT_ADAPTER_PROTECTED_FILE),
        ("policy.pt", EXPORT_ADAPTER_PROTECTED_FILE),
        ("manifest.json", EXPORT_ADAPTER_PROTECTED_FILE),
        ("result.json", EXPORT_ADAPTER_PROTECTED_FILE),
        ("bundle.zip", EXPORT_ADAPTER_PROTECTED_FILE),
        ("export_spec.json", EXPORT_ADAPTER_PROTECTED_FILE),
        ("", EXPORT_ADAPTER_INVALID_RESULT),
        ("a//b.txt", EXPORT_ADAPTER_INVALID_RESULT),
        ("x" * (MAX_PATH_LENGTH + 1), EXPORT_ADAPTER_INVALID_RESULT),
        ("x" * (MAX_SEGMENT_BYTES + 1) + ".txt", EXPORT_ADAPTER_INVALID_RESULT),
    ],
)
def test_generated_file_safety_boundary(tmp_path: Path, rel: str, code: str) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    context = _context(out, manifest)
    adapter = _MockAdapter(files={}, generated=[rel])
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_with_adapter(context, lambda: adapter, "unsafe")
    assert excinfo.value.code == code


def test_generated_symlink_escape_and_protected_alias_rejected(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    outside = workspace / "outside.txt"
    outside.write_bytes(b"secret")
    (out / "link.json").symlink_to(outside)
    (out / "alias.json").symlink_to(out / "policy.onnx")

    context = _context(out, manifest)
    for name, expected in (
        ("link.json", EXPORT_ADAPTER_PATH_ESCAPE),
        ("alias.json", EXPORT_ADAPTER_PROTECTED_FILE),
    ):
        adapter = _MockAdapter(files={}, generated=[name])
        with pytest.raises(DeploymentAdapterError) as excinfo:
            _run_with_adapter(context, lambda adapter=adapter: adapter, f"symlink-{name}")
        assert excinfo.value.code == expected


def test_missing_generated_file_rejected(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    context = _context(out, manifest)
    adapter = _MockAdapter(files={}, generated=["deployment/missing.json"])
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_with_adapter(context, lambda: adapter, "missing-file")
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED


def test_invalid_adapter_result_shapes_rejected(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    context = _context(out, manifest)
    bad_results = [
        "not-an-object",
        {"adapter_version": "1", "generated_files": [], "preflight": {"passed": True}},
        {"adapter_id": "x", "generated_files": [], "preflight": {"passed": True}},
        {"adapter_id": "x", "adapter_version": "1", "generated_files": "nope", "preflight": {"passed": True}},
        {"adapter_id": "x", "adapter_version": "1", "generated_files": [], "preflight": {"passed": "yes"}},
        {"adapter_id": "x", "adapter_version": "1", "generated_files": [], "preflight": {"passed": True, "checks": "no"}},
        {"adapter_id": "x", "adapter_version": "1", "generated_files": [], "preflight": {"passed": True}, "metadata": []},
        {"adapter_id": "x", "adapter_version": "1", "generated_files": [], "preflight": {"passed": True}, "metadata": {"bad": float("inf")}},
    ]
    for payload in bad_results:
        adapter = _MockAdapter(files={}, generated=[], result_override=payload)
        with pytest.raises(DeploymentAdapterError) as excinfo:
            _run_with_adapter(context, lambda adapter=adapter: adapter, "bad-result")
        assert excinfo.value.code == EXPORT_ADAPTER_INVALID_RESULT, payload


@pytest.mark.parametrize("core_name", ["policy.onnx", "policy.pt", "manifest.json"])
def test_core_artifact_modification_detected(tmp_path: Path, core_name: str) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    originals = {name: (out / name).read_bytes() for name in ("policy.onnx", "policy.pt", "manifest.json")}

    def _tamper(context: DeploymentExportContext) -> None:
        (context.output_dir / core_name).write_bytes(b"tampered!")

    adapter = _MockAdapter(on_export=_tamper)
    register_deployment_adapter("tamper", lambda: adapter)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("tamper", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert core_name in excinfo.value.message
    modified = excinfo.value.details["modified_files"]
    assert set(modified) == {core_name}
    assert modified[core_name]["before_sha256"] == _sha256(originals[core_name])
    assert modified[core_name]["after_sha256"] == _sha256(b"tampered!")
    # Only the tampered core file changed; untouched core files stay intact.
    for name, original in originals.items():
        if name != core_name:
            assert (out / name).read_bytes() == original


def test_core_modification_detected_even_when_adapter_fails(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)

    def _tamper(context: DeploymentExportContext) -> None:
        (context.output_dir / "policy.onnx").write_bytes(b"tampered!")

    adapter = _MockAdapter(
        on_export=_tamper,
        preflight={"passed": False, "checks": [], "errors": ["bad"]},
    )
    register_deployment_adapter("tamper-fail", lambda: adapter)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("tamper-fail", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert "modified_files" in excinfo.value.details
    assert excinfo.value.details["adapter_error"]["code"] == EXPORT_ADAPTER_PREFLIGHT_FAILED


def test_subprocess_allowlist_success_and_json_context(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(
        workspace,
        """
import json, sys
from pathlib import Path
request = json.loads(sys.stdin.read())
ctx = request["context"]
out = Path(ctx["output_dir"])
target = out / "deployment" / "execution.json"
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps({
    "task_id": ctx["task_revision"]["task_id"],
    "control_dt": ctx["manifest"]["task_revision"]["control_dt"],
    "action_clip": ctx["manifest"]["action_clip"],
    "config": ctx["adapter_config"],
    "onnx": ctx["onnx_path"],
}), encoding="utf-8")
print(json.dumps({
    "adapter_id": "subprocess-mock",
    "adapter_version": "0.1.0",
    "generated_files": ["deployment/execution.json"],
    "preflight": {"passed": True, "checks": [{"name": "schema", "ok": True}], "errors": []},
    "metadata": {"runtime": "mock"},
}))
""",
    )
    _write_allowlist(
        workspace,
        {
            "mock-subprocess": {
                "command": [sys.executable, "adapters/mock_adapter.py"],
                "timeout_seconds": 15,
            }
        },
    )
    extension = _run_configured(
        {"name": "mock-subprocess", "config": {"flavor": "subprocess"}},
        workspace=workspace,
        out=out,
        manifest=manifest,
    )
    assert extension is not None
    assert extension["adapter_id"] == "subprocess-mock"
    target = out / "deployment" / "execution.json"
    assert extension["generated_files"] == [
        {
            "name": "deployment/execution.json",
            "sha256": _sha256(target.read_bytes()),
            "size_bytes": target.stat().st_size,
        }
    ]
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["task_id"] == "tsk_test"
    assert data["control_dt"] == 0.02
    assert data["action_clip"] == {"act": {"joint_a": [-0.5, 0.5]}}
    assert data["config"] == {"flavor": "subprocess"}
    assert data["onnx"] == str(out / "policy.onnx")
    assert extension["preflight"] == {
        "passed": True,
        "checks": [{"name": "schema", "ok": True}],
        "errors": [],
    }


def test_subprocess_allowlist_env_var_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(
        workspace,
        """
import json, sys
from pathlib import Path
ctx = json.loads(sys.stdin.read())["context"]
out = Path(ctx["output_dir"])
(out / "deployment").mkdir(parents=True, exist_ok=True)
(out / "deployment" / "x.json").write_text("{}", encoding="utf-8")
print(json.dumps({
    "adapter_id": "env-path-mock",
    "adapter_version": "1",
    "generated_files": ["deployment/x.json"],
    "preflight": {"passed": True, "checks": [], "errors": []},
    "metadata": {},
}))
""",
        name="ok.py",
    )
    _write_allowlist(
        workspace,
        {"env-path-adapter": {"command": [sys.executable, "adapters/ok.py"]}},
        name="custom/allowlist.json",
    )
    monkeypatch.setenv(DEPLOYMENT_ADAPTER_ALLOWLIST_ENV, "custom/allowlist.json")
    extension = _run_configured("env-path-adapter", workspace=workspace, out=out, manifest=manifest)
    assert extension is not None and extension["adapter_id"] == "env-path-mock"


def test_subprocess_unknown_allowlist_name_rejected(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_allowlist(workspace, {})
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("no-such-adapter", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_NOT_FOUND


@pytest.mark.parametrize(
    ("content", "expected_code"),
    [
        ("{not json", EXPORT_ADAPTER_INVALID_CONFIG),
        ("[]", EXPORT_ADAPTER_INVALID_CONFIG),
        ({"bad/name": {"command": [sys.executable]}}, EXPORT_ADAPTER_INVALID_CONFIG),
        ({"x": "not-an-object"}, EXPORT_ADAPTER_INVALID_CONFIG),
        ({"x": {"command": [sys.executable, "adapters/missing.py"]}}, EXPORT_ADAPTER_INVALID_CONFIG),
        ({"x": {"command": ["definitely-not-a-real-binary-xyz"]}}, EXPORT_ADAPTER_INVALID_CONFIG),
        ({"x": {"command": ["/nonexistent/bin"]}}, EXPORT_ADAPTER_INVALID_CONFIG),
        ({"x": {"command": [sys.executable, "../outside.py"]}}, EXPORT_ADAPTER_PATH_ESCAPE),
        ({"x": {"command": [sys.executable], "extra": 1}}, EXPORT_ADAPTER_INVALID_CONFIG),
        ({"x": {"command": [sys.executable], "timeout_seconds": 0}}, EXPORT_ADAPTER_INVALID_CONFIG),
        ({"x": {"command": [sys.executable], "env_allow": ["bad-name"]}}, EXPORT_ADAPTER_INVALID_CONFIG),
        ({"x": {"command": [sys.executable], "env_allow": "PATH"}}, EXPORT_ADAPTER_INVALID_CONFIG),
        ({"x": {"command": [sys.executable], "env_allow": ["PATH", "PATH"]}}, EXPORT_ADAPTER_INVALID_CONFIG),
        ('{"x": {"command": ["/bin/sh"]}, "x": {"command": ["/bin/sh"]}}', EXPORT_ADAPTER_INVALID_CONFIG),
    ],
)
def test_allowlist_file_strict_validation(
    tmp_path: Path, content: Any, expected_code: str
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("print('{}')\n", encoding="utf-8")
    if isinstance(content, dict):
        for entry in content.values():
            if isinstance(entry, dict) and entry.get("command"):
                entry["command"] = [
                    str(outside) if item == "../outside.py" else item for item in entry["command"]
                ]
    _write_allowlist(workspace, content)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        load_subprocess_allowlist(workspace)
    assert excinfo.value.code == expected_code


def test_allowlist_rejects_script_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("print('{}')\n", encoding="utf-8")
    _write_allowlist(
        workspace,
        {"escape": {"command": [sys.executable, str(outside)]}},
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        load_subprocess_allowlist(workspace)
    assert excinfo.value.code == EXPORT_ADAPTER_PATH_ESCAPE


def test_subprocess_env_is_minimal_and_env_allow_respected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    monkeypatch.setenv("ORBIT_SECRET_TOKEN", "top-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("ALLOWED_FLAG", "yes")
    _write_script(
        workspace,
        """
import json, os, sys
from pathlib import Path
ctx = json.loads(sys.stdin.read())["context"]
out = Path(ctx["output_dir"])
(out / "deployment").mkdir(parents=True, exist_ok=True)
(out / "deployment" / "env.json").write_text(json.dumps(dict(os.environ)), encoding="utf-8")
print(json.dumps({
    "adapter_id": "env-mock",
    "adapter_version": "1",
    "generated_files": ["deployment/env.json"],
    "preflight": {"passed": True, "checks": [], "errors": []},
    "metadata": {},
}))
""",
    )
    _write_allowlist(
        workspace,
        {
            "env-adapter": {
                "command": [sys.executable, "adapters/mock_adapter.py"],
                "env_allow": ["ALLOWED_FLAG"],
            }
        },
    )
    extension = _run_configured("env-adapter", workspace=workspace, out=out, manifest=manifest)
    assert extension is not None
    child_env = json.loads((out / "deployment" / "env.json").read_text(encoding="utf-8"))
    assert "ORBIT_SECRET_TOKEN" not in child_env
    assert "OPENAI_API_KEY" not in child_env
    assert DEPLOYMENT_ADAPTER_ALLOWLIST_ENV not in child_env
    assert child_env.get("ALLOWED_FLAG") == "yes"
    assert "PATH" in child_env


def test_subprocess_nonzero_exit_maps_to_preflight_failed(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(
        workspace,
        "import sys\nsys.stderr.write('contract rejected by runtime\\n')\nsys.exit(3)\n",
    )
    _write_allowlist(
        workspace,
        {"exit-adapter": {"command": [sys.executable, "adapters/mock_adapter.py"]}},
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("exit-adapter", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_PREFLIGHT_FAILED
    assert excinfo.value.details["returncode"] == 3
    assert "contract rejected by runtime" in excinfo.value.details["stderr"]


def test_subprocess_reported_preflight_false_blocks_export(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(
        workspace,
        """
import json, sys
from pathlib import Path
request = json.loads(sys.stdin.read())
out = Path(request["context"]["output_dir"])
(out / "deployment").mkdir(parents=True, exist_ok=True)
(out / "deployment" / "contract.json").write_text("{}", encoding="utf-8")
print(json.dumps({
    "adapter_id": "subprocess-mock",
    "adapter_version": "0.1.0",
    "generated_files": ["deployment/contract.json"],
    "preflight": {"passed": False, "checks": [], "errors": ["missing calibration"]},
    "metadata": {},
}))
""",
    )
    _write_allowlist(
        workspace,
        {"preflight-false": {"command": [sys.executable, "adapters/mock_adapter.py"]}},
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("preflight-false", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_PREFLIGHT_FAILED
    assert excinfo.value.details["preflight"]["errors"] == ["missing calibration"]


def _process_alive(pid: int) -> bool:
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.exists():
        return False
    try:
        after_comm = stat_path.read_text(encoding="utf-8").rsplit(")", 1)[1].split()
        state = after_comm[0]
    except (OSError, IndexError):
        return False
    return state not in {"Z", "X"}


def test_subprocess_timeout_kills_whole_process_group(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    pid_file = workspace / "child.pid"
    _write_script(
        workspace,
        f"""
import subprocess, sys, time
from pathlib import Path
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
Path({str(pid_file)!r}).write_text(str(child.pid), encoding="utf-8")
time.sleep(30)
""",
    )
    _write_allowlist(
        workspace,
        {
            "timeout-adapter": {
                "command": [sys.executable, "adapters/mock_adapter.py"],
                "timeout_seconds": 0.6,
            }
        },
    )
    started = time.monotonic()
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("timeout-adapter", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert excinfo.value.details["reason"] == "timeout"
    assert time.monotonic() - started < 4.0
    assert pid_file.is_file()
    child_pid = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and _process_alive(child_pid):
        time.sleep(0.05)
    assert not _process_alive(child_pid)


def test_subprocess_output_is_capped(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(
        workspace,
        """
import sys
sys.stdout.buffer.write(b"o" * (2 * 1024 * 1024))
sys.stdout.buffer.flush()
sys.stderr.buffer.write(b"e" * (2 * 1024 * 1024))
sys.stderr.buffer.flush()
sys.exit(3)
""",
    )
    _write_allowlist(
        workspace,
        {"loud-adapter": {"command": [sys.executable, "adapters/mock_adapter.py"]}},
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("loud-adapter", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_PREFLIGHT_FAILED
    details = excinfo.value.details
    assert len(details["stdout"]) == MAX_OUTPUT_BYTES
    assert len(details["stderr"]) == MAX_OUTPUT_BYTES
    assert details["stdout_truncated"] is True
    assert details["stderr_truncated"] is True


def test_subprocess_non_utf8_output_becomes_structured_failure(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(
        workspace,
        """
import sys
sys.stdout.buffer.write(b"\\xff\\xfe")
sys.stdout.buffer.flush()
""",
    )
    _write_allowlist(
        workspace,
        {"nonutf8-adapter": {"command": [sys.executable, "adapters/mock_adapter.py"]}},
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("nonutf8-adapter", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert "\ufffd" in excinfo.value.details["stdout"]

    _write_script(
        workspace,
        """
import sys
sys.stderr.buffer.write(b"\\xff\\xfe")
sys.stderr.buffer.flush()
sys.exit(2)
""",
        name="nonutf8_err.py",
    )
    _write_allowlist(
        workspace,
        {"nonutf8-exit-adapter": {"command": [sys.executable, "adapters/nonutf8_err.py"]}},
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured(
            "nonutf8-exit-adapter", workspace=workspace, out=out, manifest=manifest
        )
    assert excinfo.value.code == EXPORT_ADAPTER_PREFLIGHT_FAILED
    assert "\ufffd" in excinfo.value.details["stderr"]
    assert excinfo.value.details["returncode"] == 2


def test_subprocess_timeout_invalid_stdout_and_json_failure(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(workspace, "print('not json')\n", name="bad_stdout.py")
    _write_allowlist(
        workspace,
        {
            "bad-stdout": {"command": [sys.executable, "adapters/bad_stdout.py"]},
            "empty-stdout": {
                "command": [sys.executable, "-c", "import sys; sys.exit(0)"]
            },
        },
    )
    for name in ("bad-stdout", "empty-stdout"):
        with pytest.raises(DeploymentAdapterError) as excinfo:
            _run_configured(name, workspace=workspace, out=out, manifest=manifest)
        assert excinfo.value.code == EXPORT_ADAPTER_FAILED


class _FakeEntryPoints:
    def __init__(self, entries: list[Any]) -> None:
        self._entries = entries

    def select(self, *, group: str, name: str) -> list[Any]:
        return [
            entry
            for entry in self._entries
            if entry.group == group and entry.name == name
        ]


class _FakeEntryPoint:
    def __init__(self, name: str, loader: Any) -> None:
        self.group = da.DEPLOYMENT_ADAPTER_ENTRY_POINT_GROUP
        self.name = name
        self._loader = loader

    def load(self) -> Any:
        return self._loader()


def test_entry_point_discovery_and_registry_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    monkeypatch.setattr(
        da.importlib.metadata,
        "entry_points",
        lambda: _FakeEntryPoints(
            [
                _FakeEntryPoint(
                    "ep-mock",
                    lambda: type(
                        "EpAdapter", (_MockAdapter,), {"adapter_id": "entry-point-mock"}
                    ),
                )
            ]
        ),
    )
    context = _context(out, manifest)
    assert isinstance(context, DeploymentExportContext)
    outcome = run_deployment_adapter(
        parse_deployment_adapter_spec("ep-mock"), context, workspace_root=workspace
    )
    assert outcome["result"]["adapter_id"] == "entry-point-mock"

    registered_adapter = _MockAdapter()
    registered_adapter.adapter_id = "registered-mock"
    register_deployment_adapter("ep-mock", lambda: registered_adapter)
    outcome = run_deployment_adapter(
        parse_deployment_adapter_spec("ep-mock"), context, workspace_root=workspace
    )
    assert outcome["result"]["adapter_id"] == "registered-mock"


def test_apply_deployment_adapter_success_and_backcompat(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _apply_deployment_adapter

    workspace, out, manifest = _make_export_dir(tmp_path)
    manifest_path = out / "manifest.json"
    before = manifest_path.read_bytes()

    def _explode(_context: DeploymentExportContext) -> None:
        raise AssertionError("adapter must not run when unset")

    register_deployment_adapter("never-run", lambda: _MockAdapter(on_export=_explode))
    result = _apply_deployment_adapter(
        raw={},
        output_dir=out,
        manifest=manifest,
        manifest_path=manifest_path,
        onnx_path=out / "policy.onnx",
        task_revision=manifest["task_revision"],
        workspace_root=workspace,
    )
    assert result is None
    assert manifest_path.read_bytes() == before
    assert json.loads(before.decode("utf-8")).get(DEPLOYMENT_EXTENSIONS_KEY) is None

    adapter = _MockAdapter(files={"deployment/contract.json": b'{"contract":1}\n'})
    register_deployment_adapter("mock-deployment", lambda: adapter)
    extension = _apply_deployment_adapter(
        raw={"deployment_adapter": "mock-deployment"},
        output_dir=out,
        manifest=manifest,
        manifest_path=manifest_path,
        onnx_path=out / "policy.onnx",
        task_revision=manifest["task_revision"],
        workspace_root=workspace,
    )
    assert extension is not None
    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert written[DEPLOYMENT_EXTENSIONS_KEY] == extension
    for key, value in manifest.items():
        assert written[key] == value
    assert set(written) == set(manifest) | {DEPLOYMENT_EXTENSIONS_KEY}
    assert not list(out.glob("*.tmp"))
    target = out / "deployment" / "contract.json"
    assert extension["generated_files"][0]["sha256"] == _sha256(target.read_bytes())
    assert extension["generated_files"][0]["size_bytes"] == target.stat().st_size


def test_apply_deployment_adapter_failure_cleans_generated_files_and_manifest(
    tmp_path: Path,
) -> None:
    from orbit_engine_mjlab.export_policy import _apply_deployment_adapter

    workspace, out, manifest = _make_export_dir(tmp_path)
    manifest_path = out / "manifest.json"
    onnx_before = (out / "policy.onnx").read_bytes()
    pt_before = (out / "policy.pt").read_bytes()

    def _write_partial(context: DeploymentExportContext) -> None:
        (context.output_dir / "partial.tmp").write_bytes(b"partial")

    failing = _MockAdapter(
        files={"deployment/contract.json": b"{}"},
        preflight={"passed": False, "checks": [], "errors": ["bad"]},
        on_export=_write_partial,
    )
    register_deployment_adapter("failing", lambda: failing)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _apply_deployment_adapter(
            raw={"deployment_adapter": "failing"},
            output_dir=out,
            manifest=manifest,
            manifest_path=manifest_path,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
            workspace_root=workspace,
        )
    assert excinfo.value.code == EXPORT_ADAPTER_PREFLIGHT_FAILED
    assert not manifest_path.exists()
    assert not (out / "deployment" / "contract.json").exists()
    assert not (out / "deployment").exists()
    assert not (out / "partial.tmp").exists()
    assert (out / "policy.onnx").read_bytes() == onnx_before
    assert (out / "policy.pt").read_bytes() == pt_before


@pytest.mark.parametrize("name", ["foo\n", "foo\r\n", "foo\nbar", "a\n", "a" * 65])
def test_parse_request_rejects_newline_and_overlong_names(name: str) -> None:
    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec({"name": name})
    assert excinfo.value.code == EXPORT_ADAPTER_INVALID_CONFIG


def test_parse_request_accepts_max_length_name() -> None:
    spec = parse_deployment_adapter_spec("a" * 64)
    assert spec is not None and spec.name == "a" * 64


def _nested_config(depth: int) -> dict[str, Any]:
    cfg: Any = "leaf"
    for _ in range(depth):
        cfg = {"n": cfg}
    return cfg


def test_config_depth_and_size_guards() -> None:
    allowed = parse_deployment_adapter_spec({"name": "mock", "config": _nested_config(16)})
    assert allowed is not None

    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec({"name": "mock", "config": _nested_config(17)})
    assert excinfo.value.code == EXPORT_ADAPTER_INVALID_CONFIG

    deep_list: Any = []
    cursor = deep_list
    for _ in range(20):
        nxt: list[Any] = []
        cursor.append(nxt)
        cursor = nxt
    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec({"name": "mock", "config": {"deep": deep_list}})
    assert excinfo.value.code == EXPORT_ADAPTER_INVALID_CONFIG

    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec(
            {"name": "mock", "config": {"blob": "x" * (64 * 1024)}}
        )
    assert excinfo.value.code == EXPORT_ADAPTER_INVALID_CONFIG


def test_subprocess_detached_grandchild_holding_pipes_does_not_deadlock(
    tmp_path: Path,
) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    ready_file = workspace / "grandchild.ready"
    _write_script(
        workspace,
        f"""
import json, subprocess, sys, time
from pathlib import Path
ready = Path({str(ready_file)!r})
code = "import os,sys,time; os.setsid(); open(sys.argv[1],'w').write(str(os.getpid())); time.sleep(15)"
subprocess.Popen([sys.executable, "-c", code, str(ready)])
for _ in range(200):
    if ready.exists() and ready.read_text():
        break
    time.sleep(0.01)
print(json.dumps({{
    "adapter_id": "grandchild-mock",
    "adapter_version": "1",
    "generated_files": [],
    "preflight": {{"passed": True, "checks": [], "errors": []}},
    "metadata": {{}},
}}))
""",
    )
    _write_allowlist(
        workspace,
        {"grandchild-adapter": {"command": [sys.executable, "adapters/mock_adapter.py"], "timeout_seconds": 6}},
    )
    started = time.monotonic()
    try:
        extension = _run_configured(
            "grandchild-adapter", workspace=workspace, out=out, manifest=manifest
        )
        assert extension is not None
        assert extension["adapter_id"] == "grandchild-mock"
        assert time.monotonic() - started < 5.0
    finally:
        if ready_file.is_file() and ready_file.read_text().strip():
            try:
                os.kill(int(ready_file.read_text().strip()), 9)
            except OSError:
                pass


def test_subprocess_detached_grandchild_without_output_fails_structured(
    tmp_path: Path,
) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    ready_file = workspace / "grandchild2.ready"
    _write_script(
        workspace,
        f"""
import subprocess, sys, time
from pathlib import Path
ready = Path({str(ready_file)!r})
code = "import os,sys,time; os.setsid(); open(sys.argv[1],'w').write(str(os.getpid())); time.sleep(15)"
subprocess.Popen([sys.executable, "-c", code, str(ready)])
for _ in range(200):
    if ready.exists() and ready.read_text():
        break
    time.sleep(0.01)
""",
    )
    _write_allowlist(
        workspace,
        {"grandchild-silent": {"command": [sys.executable, "adapters/mock_adapter.py"], "timeout_seconds": 6}},
    )
    started = time.monotonic()
    try:
        with pytest.raises(DeploymentAdapterError) as excinfo:
            _run_configured(
                "grandchild-silent", workspace=workspace, out=out, manifest=manifest
            )
        assert excinfo.value.code == EXPORT_ADAPTER_FAILED
        assert time.monotonic() - started < 5.0
    finally:
        if ready_file.is_file() and ready_file.read_text().strip():
            try:
                os.kill(int(ready_file.read_text().strip()), 9)
            except OSError:
                pass


def test_generated_fifo_rejected_without_blocking(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(
        workspace,
        """
import json, os
os.mkfifo("pipe")
print(json.dumps({
    "adapter_id": "fifo-mock",
    "adapter_version": "1",
    "generated_files": ["pipe"],
    "preflight": {"passed": True, "checks": [], "errors": []},
    "metadata": {},
}))
""",
    )
    _write_allowlist(
        workspace,
        {"fifo-adapter": {"command": [sys.executable, "adapters/mock_adapter.py"], "timeout_seconds": 5}},
    )
    started = time.monotonic()
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_configured("fifo-adapter", workspace=workspace, out=out, manifest=manifest)
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert "not a regular file" in excinfo.value.message
    assert time.monotonic() - started < 3.0


@pytest.mark.parametrize(
    "reserved",
    ["manifest.json.tmp", "result.json.tmp", "bundle.zip", "export_spec.json", "result.json"],
)
def test_planted_reserved_symlink_rejected_without_touching_victim(
    tmp_path: Path, reserved: str
) -> None:
    from orbit_engine_mjlab.export_policy import _apply_deployment_adapter

    workspace, out, manifest = _make_export_dir(tmp_path)
    manifest_path = out / "manifest.json"
    victim = tmp_path / "victim.txt"
    victim.write_text("VICTIM ORIGINAL", encoding="utf-8")

    def _plant(context: DeploymentExportContext) -> None:
        target = context.output_dir / reserved
        if target.exists() or target.is_symlink():
            target.unlink()
        os.symlink(victim, target)

    adapter = _MockAdapter(files={}, generated=[], on_export=_plant)
    register_deployment_adapter("symlink-planter", lambda: adapter)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _apply_deployment_adapter(
            raw={"deployment_adapter": "symlink-planter"},
            output_dir=out,
            manifest=manifest,
            manifest_path=manifest_path,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
            workspace_root=workspace,
        )
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert victim.read_text(encoding="utf-8") == "VICTIM ORIGINAL"
    assert not manifest_path.exists()
    assert not (out / reserved).exists() and not (out / reserved).is_symlink()
    assert (out / "policy.onnx").is_file() and (out / "policy.pt").is_file()


def test_planted_symlink_escaping_output_dir_rejected_on_success_path(
    tmp_path: Path,
) -> None:
    from orbit_engine_mjlab.export_policy import _apply_deployment_adapter

    workspace, out, manifest = _make_export_dir(tmp_path)
    manifest_path = out / "manifest.json"
    victim = tmp_path / "outside_victim.txt"
    victim.write_text("OUTSIDE", encoding="utf-8")

    def _plant(context: DeploymentExportContext) -> None:
        (context.output_dir / "deployment").mkdir(parents=True, exist_ok=True)
        os.symlink(victim, context.output_dir / "deployment" / "escape")

    adapter = _MockAdapter(files={}, generated=[], on_export=_plant)
    register_deployment_adapter("escape-planter", lambda: adapter)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _apply_deployment_adapter(
            raw={"deployment_adapter": "escape-planter"},
            output_dir=out,
            manifest=manifest,
            manifest_path=manifest_path,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
            workspace_root=workspace,
        )
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert victim.read_text(encoding="utf-8") == "OUTSIDE"
    assert not manifest_path.exists()
    assert not (out / "deployment").exists()


def test_adapter_cannot_replace_core_with_symlink(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _apply_deployment_adapter

    workspace, out, manifest = _make_export_dir(tmp_path)
    manifest_path = out / "manifest.json"
    victim = tmp_path / "victim.txt"
    victim.write_text("VICTIM", encoding="utf-8")

    def _replace(context: DeploymentExportContext) -> None:
        (context.output_dir / "policy.onnx").unlink()
        os.symlink(victim, context.output_dir / "policy.onnx")

    adapter = _MockAdapter(files={}, generated=[], on_export=_replace)
    register_deployment_adapter("core-symlink", lambda: adapter)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _apply_deployment_adapter(
            raw={"deployment_adapter": "core-symlink"},
            output_dir=out,
            manifest=manifest,
            manifest_path=manifest_path,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
            workspace_root=workspace,
        )
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert victim.read_text(encoding="utf-8") == "VICTIM"
    assert not manifest_path.exists()
    assert not (out / "policy.onnx").is_symlink()
    assert (out / "policy.pt").is_file()


def test_atomic_write_json_does_not_follow_planted_tmp_symlink(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _atomic_write_json

    victim = tmp_path / "victim.txt"
    victim.write_text("ORIGINAL", encoding="utf-8")
    target = tmp_path / "manifest.json"
    os.symlink(victim, tmp_path / "manifest.json.tmp")
    _atomic_write_json(target, {"ok": True})
    assert victim.read_text(encoding="utf-8") == "ORIGINAL"
    assert target.is_file() and not target.is_symlink()
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}


def test_subprocess_deeply_nested_json_fails_with_cleanup(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _apply_deployment_adapter

    workspace, out, manifest = _make_export_dir(tmp_path)
    manifest_path = out / "manifest.json"
    _write_script(
        workspace,
        """
import sys
sys.stdout.write("[" * 100000 + "]" * 100000)
""",
    )
    _write_allowlist(
        workspace,
        {"deep-json": {"command": [sys.executable, "adapters/mock_adapter.py"], "timeout_seconds": 5}},
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _apply_deployment_adapter(
            raw={"deployment_adapter": "deep-json"},
            output_dir=out,
            manifest=manifest,
            manifest_path=manifest_path,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
            workspace_root=workspace,
        )
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert not manifest_path.exists()
    assert (out / "policy.onnx").is_file()


@pytest.mark.parametrize("swap_kind", ["symlink", "directory"])
def test_output_dir_root_swap_rejected_without_touching_target(
    tmp_path: Path, swap_kind: str
) -> None:
    from orbit_engine_mjlab.export_policy import _apply_deployment_adapter

    workspace, out, manifest = _make_export_dir(tmp_path)
    manifest_path = out / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    target = tmp_path / f"swap_target_{swap_kind}"
    target.mkdir()
    shutil.copy2(out / "policy.onnx", target / "policy.onnx")
    shutil.copy2(out / "policy.pt", target / "policy.pt")
    shutil.copy2(out / "manifest.json", target / "manifest.json")
    held = workspace / "out.held"

    def _swap(context: DeploymentExportContext) -> None:
        os.rename(out, held)
        if swap_kind == "symlink":
            os.symlink(target, out)
        else:
            os.rename(target, out)

    adapter = _MockAdapter(files={}, generated=[], on_export=_swap)
    register_deployment_adapter("root-swap", lambda: adapter)
    try:
        with pytest.raises(DeploymentAdapterError) as excinfo:
            _apply_deployment_adapter(
                raw={"deployment_adapter": "root-swap"},
                output_dir=out,
                manifest=manifest,
                manifest_path=manifest_path,
                onnx_path=out / "policy.onnx",
                task_revision=manifest["task_revision"],
                workspace_root=workspace,
            )
        assert excinfo.value.code == EXPORT_ADAPTER_FAILED
        assert "output_dir" in excinfo.value.message
        untouched = target if swap_kind == "symlink" else out
        assert (untouched / "manifest.json").read_bytes() == manifest_bytes
        # The swapped target must not receive manifest.json/result.json writes.
        assert list(untouched.glob(".*.tmp")) == []
        assert not (untouched / "result.json").exists()
    finally:
        if out.is_symlink():
            out.unlink()
        elif out.is_dir():
            shutil.rmtree(out)
        if held.exists():
            held.rename(out)


def test_leftover_symlink_loop_rejected_with_cleanup(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _apply_deployment_adapter

    workspace, out, manifest = _make_export_dir(tmp_path)
    manifest_path = out / "manifest.json"

    def _plant_loop(context: DeploymentExportContext) -> None:
        os.symlink("loop", context.output_dir / "loop")
        (context.output_dir / "created.txt").write_text("junk", encoding="utf-8")

    adapter = _MockAdapter(files={}, generated=[], on_export=_plant_loop)
    register_deployment_adapter("loop-planter", lambda: adapter)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _apply_deployment_adapter(
            raw={"deployment_adapter": "loop-planter"},
            output_dir=out,
            manifest=manifest,
            manifest_path=manifest_path,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
            workspace_root=workspace,
        )
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert sorted(p.name for p in out.iterdir()) == ["policy.onnx", "policy.pt"]


def test_generated_symlink_loop_entry_rejected(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)

    def _plant_loop(context: DeploymentExportContext) -> None:
        os.symlink("self", context.output_dir / "self")

    adapter = _MockAdapter(files={}, generated=["self"], on_export=_plant_loop)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_with_adapter(_context(out, manifest), lambda: adapter, "self-loop")
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert "cannot be resolved safely" in excinfo.value.message


def test_internal_symlink_generated_file_rejected(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    (out / "real.json").write_text("{}", encoding="utf-8")

    def _link(context: DeploymentExportContext) -> None:
        os.symlink(context.output_dir / "real.json", context.output_dir / "link.json")

    adapter = _MockAdapter(files={}, generated=["link.json"], on_export=_link)
    with pytest.raises(DeploymentAdapterError) as excinfo:
        _run_with_adapter(_context(out, manifest), lambda: adapter, "internal-link")
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert "not a regular file" in excinfo.value.message


def test_atomic_write_json_cleans_temp_on_fsync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orbit_engine_mjlab import export_policy

    def _boom(fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(export_policy.os, "fsync", _boom)
    target = tmp_path / "boom.json"
    with pytest.raises(OSError):
        export_policy._atomic_write_json(target, {"a": 1})
    assert not target.exists()
    assert not list(tmp_path.glob(".boom.json.*"))


def test_atomic_write_json_respects_umask(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _atomic_write_json

    for umask, expected in ((0o002, 0o664), (0o022, 0o644)):
        previous = os.umask(umask)
        try:
            target = tmp_path / f"mode_{umask:o}.json"
            _atomic_write_json(target, {"a": 1})
        finally:
            os.umask(previous)
        assert stat.S_IMODE(target.stat().st_mode) == expected


def test_atomic_write_json_refuses_symlinked_parent_dir(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _atomic_write_json

    victim_dir = tmp_path / "victim_dir"
    victim_dir.mkdir()
    link = tmp_path / "out"
    os.symlink(victim_dir, link)
    with pytest.raises(OSError):
        _atomic_write_json(link / "result.json", {"ok": False})
    assert list(victim_dir.iterdir()) == []


def _arm_task_revision() -> dict[str, Any]:
    return {
        "id": "trev_test",
        "task_id": "tsk_test",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "a" * 64,
        "scene": {
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {},
            },
            "obstacles": [],
            "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
            "reset": {"fall_height": -0.5, "max_episode_steps": 64},
        },
        "role_binding": {
            "base_body": "base",
            "controlled_joints": ["shoulder", "elbow"],
            "actuators": ["shoulder_motor", "elbow_motor"],
            "contact_bodies": [],
            "pose_sensors": [],
            "target_sites": [],
        },
        "commands": [],
        "observations": [
            {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}, "weight": 1.0}
        ],
        "actions": [
            {
                "name": "a",
                "component_type": "joint_position",
                "params": {"actuator_names": ["shoulder_motor", "elbow_motor"], "scale": 0.5},
                "weight": 1.0,
            }
        ],
        "rewards": [{"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}],
        "terminations": [{"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 64}, "weight": 1.0}],
        "events": [],
        "randomization": [],
        "curriculum": [],
    }


def _write_export_spec(tmp_path: Path, deployment_adapter: Any) -> tuple[Path, Path]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    payload = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(compiled.resolve()),
        "task_revision": _arm_task_revision(),
        "checkpoint_path": str(out / "checkpoint.pt"),
        "output_dir": str(out.resolve()),
        "deployment_adapter": deployment_adapter,
    }
    (out / "checkpoint.pt").write_bytes(b"checkpoint")
    spec_path = out / "export_spec.json"
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    return spec_path, out


def test_export_policy_main_maps_adapter_failures_to_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from orbit_engine_mjlab import export_policy
    from orbit_engine_mjlab.algorithms import registry as algorithm_registry

    class _FailingAdapter:
        kind = "rsl_rl_ppo"

        def export(self, *, smoke: Any, raw: dict[str, Any], output_dir: Path) -> dict[str, Any]:
            parse_deployment_adapter_spec(
                raw.get("deployment_adapter"), workspace_root=smoke.workspace_root
            )
            raise DeploymentAdapterError(
                EXPORT_ADAPTER_PREFLIGHT_FAILED,
                "deployment adapter preflight failed: bad contract",
                details={"adapter_id": "failing-adapter", "preflight": {"passed": False, "errors": ["bad contract"]}},
            )

    monkeypatch.setattr(
        algorithm_registry, "get_adapter_for_payload", lambda _payload: _FailingAdapter()
    )

    spec_path, out = _write_export_spec(tmp_path / "preflight", "failing-adapter")
    assert export_policy.main(["--spec", str(spec_path), "--output-dir", str(out)]) == export_policy.EXIT_ADAPTER
    payload = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["error"]["code"] == EXPORT_ADAPTER_PREFLIGHT_FAILED
    assert payload["error"]["details"]["preflight"]["passed"] is False
    assert EXPORT_ADAPTER_PREFLIGHT_FAILED in capsys.readouterr().out

    bad_spec, bad_out = _write_export_spec(tmp_path / "bad-config", {"command": ["/bin/sh", "-c", "id"]})
    assert export_policy.main(["--spec", str(bad_spec), "--output-dir", str(bad_out)]) == export_policy.EXIT_ADAPTER
    bad_payload = json.loads((bad_out / "result.json").read_text(encoding="utf-8"))
    assert bad_payload["error"]["code"] == EXPORT_ADAPTER_INVALID_CONFIG
    assert "allowlist" in bad_payload["error"]["message"]


def test_export_policy_main_failure_cleanup_leaves_result_json_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from orbit_engine_mjlab import export_policy
    from orbit_engine_mjlab.algorithms import registry as algorithm_registry

    class _SimulatedExportAdapter:
        kind = "rsl_rl_ppo"

        def export(self, *, smoke: Any, raw: dict[str, Any], output_dir: Path) -> dict[str, Any]:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "policy.onnx").write_bytes(b"onnx")
            (output_dir / "policy.pt").write_bytes(b"pt")
            manifest = {
                "schema_version": 1,
                "export_id": "xprt_sim",
                "task_revision": smoke.task_revision,
                "files": {
                    "policy.onnx": {"sha256": _sha256(b"onnx"), "size_bytes": 4, "name": "policy.onnx"},
                    "policy.pt": {"sha256": _sha256(b"pt"), "size_bytes": 2, "name": "policy.pt"},
                },
            }
            manifest_path = output_dir / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            export_policy._apply_deployment_adapter(
                raw=raw,
                output_dir=output_dir,
                manifest=manifest,
                manifest_path=manifest_path,
                onnx_path=output_dir / "policy.onnx",
                task_revision=smoke.task_revision,
                workspace_root=smoke.workspace_root,
            )
            return {"ok": True}

    def _write_partial(context: DeploymentExportContext) -> None:
        (context.output_dir / "partial.tmp").write_bytes(b"partial")

    failing = _MockAdapter(
        files={"deployment/contract.json": b"{}"},
        preflight={"passed": False, "checks": [], "errors": ["bad"]},
        on_export=_write_partial,
    )
    register_deployment_adapter("failing-main", lambda: failing)
    monkeypatch.setattr(
        algorithm_registry,
        "get_adapter_for_payload",
        lambda _payload: _SimulatedExportAdapter(),
    )
    spec_path, out = _write_export_spec(tmp_path / "main-cleanup", "failing-main")
    assert (
        export_policy.main(["--spec", str(spec_path), "--output-dir", str(out)])
        == export_policy.EXIT_ADAPTER
    )
    payload = json.loads((out / "result.json").read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert payload["error"]["code"] == EXPORT_ADAPTER_PREFLIGHT_FAILED
    assert not (out / "manifest.json").exists()
    assert not (out / "deployment").exists()
    assert not (out / "partial.tmp").exists()
    assert (out / "policy.onnx").is_file()
    assert (out / "policy.pt").is_file()


def test_export_spec_accepts_deployment_adapter_field(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _load_export_as_smoke

    spec_path, _out = _write_export_spec(
        tmp_path, {"name": "mock-adapter", "config": {"flavor": "x"}}
    )
    smoke, raw = _load_export_as_smoke(spec_path)
    assert raw["deployment_adapter"] == {"name": "mock-adapter", "config": {"flavor": "x"}}
    assert smoke.task_revision["id"] == "trev_test"


def test_deployment_adapter_module_imports_without_gpu_libraries() -> None:
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else str(src_dir)
    code = (
        "import sys, orbit_engine_mjlab.deployment_adapter as da; "
        "assert 'torch' not in sys.modules and 'mjlab' not in sys.modules and 'warp' not in sys.modules; "
        "assert da.DEPLOYMENT_EXTENSIONS_KEY == 'deployment_extensions'"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
