"""CPU-only tests for the deployment export adapter boundary (ORW-62)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import orbit_engine_mjlab.deployment_adapter as da
from orbit_engine_mjlab.deployment_adapter import (
    DEPLOYMENT_EXTENSIONS_KEY,
    EXPORT_ADAPTER_FAILED,
    EXPORT_ADAPTER_INVALID_CONFIG,
    EXPORT_ADAPTER_INVALID_RESULT,
    EXPORT_ADAPTER_NOT_FOUND,
    EXPORT_ADAPTER_PATH_ESCAPE,
    EXPORT_ADAPTER_PREFLIGHT_FAILED,
    EXPORT_ADAPTER_PROTECTED_FILE,
    DeploymentAdapterError,
    DeploymentExportContext,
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


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    before = dict(da._REGISTERED_ADAPTERS)  # noqa: SLF001
    yield
    da._REGISTERED_ADAPTERS.clear()  # noqa: SLF001
    da._REGISTERED_ADAPTERS.update(before)  # noqa: SLF001


def test_parse_config_accepts_supported_forms(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    script = workspace / "adapters" / "mock.py"
    script.parent.mkdir(parents=True)
    script.write_text("print('{}')\n", encoding="utf-8")

    assert parse_deployment_adapter_spec(None) is None
    assert parse_deployment_adapter_spec("mock-adapter").name == "mock-adapter"
    assert parse_deployment_adapter_spec("mock-adapter").kind == "auto"

    registered = parse_deployment_adapter_spec(
        {"kind": "registered", "name": "mock.v1", "config": {"k": 1}}, workspace_root=workspace
    )
    assert registered is not None
    assert (registered.kind, registered.name, registered.config) == ("registered", "mock.v1", {"k": 1})

    entry = parse_deployment_adapter_spec(
        {"kind": "entry_point", "entry_point": "mock-ep"}, workspace_root=workspace
    )
    assert entry is not None and entry.kind == "entry_point" and entry.name == "mock-ep"

    subprocess_spec = parse_deployment_adapter_spec(
        {
            "kind": "subprocess",
            "command": [sys.executable, "adapters/mock.py", "--flag"],
            "timeout_seconds": 5,
            "config": {"flavor": "x"},
        },
        workspace_root=workspace,
    )
    assert subprocess_spec is not None
    assert subprocess_spec.kind == "subprocess"
    assert subprocess_spec.command == (sys.executable, str(script.resolve()), "--flag")
    assert subprocess_spec.timeout_seconds == 5.0
    assert subprocess_spec.config == {"flavor": "x"}

    default_subprocess = parse_deployment_adapter_spec(
        {"command": [sys.executable, "adapters/mock.py"]}, workspace_root=workspace
    )
    assert default_subprocess is not None and default_subprocess.kind == "subprocess"


@pytest.mark.parametrize(
    "name",
    ["../evil", "a/b", "a\\b", "x..y", "", "  ", "-bad", "bad name", "bad\x00name"],
)
def test_parse_config_rejects_unsafe_names(name: str) -> None:
    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec(name)
    assert excinfo.value.code == EXPORT_ADAPTER_INVALID_CONFIG


def test_parse_config_rejects_traversal_and_bad_shapes(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_script = outside / "escape.py"
    outside_script.write_text("print('{}')\n", encoding="utf-8")

    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec(
            {"command": [sys.executable, "../outside/escape.py"]}, workspace_root=workspace
        )
    assert excinfo.value.code == EXPORT_ADAPTER_PATH_ESCAPE

    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec(
            {"command": [sys.executable, str(outside_script)]}, workspace_root=workspace
        )
    assert excinfo.value.code == EXPORT_ADAPTER_PATH_ESCAPE

    with pytest.raises(DeploymentAdapterError) as excinfo:
        parse_deployment_adapter_spec(
            {"command": [sys.executable, "adapters/missing.py"]}, workspace_root=workspace
        )
    assert excinfo.value.code == EXPORT_ADAPTER_INVALID_CONFIG

    for bad in (
        {"kind": "bogus", "name": "a"},
        {"name": "ok", "unexpected": True},
        {"kind": "subprocess"},
        {"kind": "subprocess", "command": [],},
        {"kind": "subprocess", "command": "not-a-list"},
        {"kind": "subprocess", "name": "x", "command": [sys.executable]},
        {"kind": "registered"},
        {"kind": "registered", "name": "ok", "command": [sys.executable]},
        {"name": "ok", "timeout_seconds": 0},
        {"name": "ok", "timeout_seconds": -1},
        {"name": "ok", "timeout_seconds": True},
        {"name": "ok", "timeout_seconds": 10_000},
        {"name": "ok", "config": ["not", "object"]},
        {"name": "ok", "config": {"bad": float("nan")}},
        {"name": "ok", "entry_point": "other"},
        123,
    ):
        with pytest.raises(DeploymentAdapterError) as excinfo:
            parse_deployment_adapter_spec(bad, workspace_root=workspace)
        assert excinfo.value.code == EXPORT_ADAPTER_INVALID_CONFIG, bad


def test_registered_adapter_success_records_hashes_and_preflight(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    payload = b'{"contract": "deployment"}\n'
    adapter = _MockAdapter(files={"deployment/contract.json": payload}, metadata={"flavor": "x"})
    register_deployment_adapter("mock-deployment", lambda: adapter)
    assert "mock-deployment" in registered_deployment_adapters()

    extension = run_configured_deployment_adapter(
        spec_raw={"kind": "registered", "name": "mock-deployment", "config": {"alpha": 1}},
        workspace_root=workspace,
        output_dir=out,
        manifest=manifest,
        onnx_path=out / "policy.onnx",
        task_revision=manifest["task_revision"],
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
    assert (
        run_configured_deployment_adapter(
            spec_raw=None,
            workspace_root=workspace,
            output_dir=out,
            manifest=manifest,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
        )
        is None
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        run_configured_deployment_adapter(
            spec_raw="missing-adapter",
            workspace_root=workspace,
            output_dir=out,
            manifest=manifest,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
        )
    assert excinfo.value.code == EXPORT_ADAPTER_NOT_FOUND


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


def _run_with_adapter(
    context: DeploymentExportContext,
    factory: Any,
    name: str,
) -> dict[str, Any]:
    register_deployment_adapter(name, factory)
    try:
        return run_deployment_adapter(
            parse_deployment_adapter_spec({"kind": "registered", "name": name}), context
        )
    finally:
        unregister_deployment_adapter(name)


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
        ("", EXPORT_ADAPTER_INVALID_RESULT),
        ("a//b.txt", EXPORT_ADAPTER_INVALID_RESULT),
    ],
)
def test_generated_file_safety_boundary(tmp_path: Path, rel: str, code: str) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    context = _context(out, manifest)
    adapter = _MockAdapter(files={}, generated=[rel])
    adapter.adapter_id = "mock-deployment"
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
    for name, expected in (("link.json", EXPORT_ADAPTER_PATH_ESCAPE), ("alias.json", EXPORT_ADAPTER_PROTECTED_FILE)):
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


def _write_script(workspace: Path, body: str, name: str = "mock_adapter.py") -> Path:
    script = workspace / "adapters" / name
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(body, encoding="utf-8")
    return script


def test_subprocess_adapter_success_and_json_context(tmp_path: Path) -> None:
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
    extension = run_configured_deployment_adapter(
        spec_raw={
            "kind": "subprocess",
            "command": [sys.executable, "adapters/mock_adapter.py"],
            "timeout_seconds": 15,
            "config": {"flavor": "subprocess"},
        },
        workspace_root=workspace,
        output_dir=out,
        manifest=manifest,
        onnx_path=out / "policy.onnx",
        task_revision=manifest["task_revision"],
    )
    assert extension is not None
    assert extension["adapter_id"] == "subprocess-mock"
    generated = extension["generated_files"]
    assert len(generated) == 1
    target = out / "deployment" / "execution.json"
    assert generated[0] == {
        "name": "deployment/execution.json",
        "sha256": _sha256(target.read_bytes()),
        "size_bytes": target.stat().st_size,
    }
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


def test_subprocess_nonzero_exit_maps_to_preflight_failed(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(
        workspace,
        "import sys\nsys.stderr.write('contract rejected by runtime\\n')\nsys.exit(3)\n",
    )
    with pytest.raises(DeploymentAdapterError) as excinfo:
        run_configured_deployment_adapter(
            spec_raw={"command": [sys.executable, str(workspace / "adapters" / "mock_adapter.py")]},
            workspace_root=workspace,
            output_dir=out,
            manifest=manifest,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
        )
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
    with pytest.raises(DeploymentAdapterError) as excinfo:
        run_configured_deployment_adapter(
            spec_raw={"command": [sys.executable, str(workspace / "adapters" / "mock_adapter.py")]},
            workspace_root=workspace,
            output_dir=out,
            manifest=manifest,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
        )
    assert excinfo.value.code == EXPORT_ADAPTER_PREFLIGHT_FAILED
    assert excinfo.value.details["preflight"]["errors"] == ["missing calibration"]


def test_subprocess_timeout_and_invalid_stdout_are_failures(tmp_path: Path) -> None:
    workspace, out, manifest = _make_export_dir(tmp_path)
    _write_script(workspace, "import time\ntime.sleep(5)\n")
    started = time.monotonic()
    with pytest.raises(DeploymentAdapterError) as excinfo:
        run_configured_deployment_adapter(
            spec_raw={
                "command": [sys.executable, str(workspace / "adapters" / "mock_adapter.py")],
                "timeout_seconds": 0.3,
            },
            workspace_root=workspace,
            output_dir=out,
            manifest=manifest,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
        )
    assert excinfo.value.code == EXPORT_ADAPTER_FAILED
    assert excinfo.value.details["reason"] == "timeout"
    assert time.monotonic() - started < 4.0

    _write_script(workspace, "print('not json')\n", name="bad_stdout.py")
    with pytest.raises(DeploymentAdapterError) as excinfo:
        run_configured_deployment_adapter(
            spec_raw={
                "command": [sys.executable, str(workspace / "adapters" / "bad_stdout.py")],
                "timeout_seconds": 10,
            },
            workspace_root=workspace,
            output_dir=out,
            manifest=manifest,
            onnx_path=out / "policy.onnx",
            task_revision=manifest["task_revision"],
        )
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
    ep_adapter = _MockAdapter()
    ep_adapter.adapter_id = "entry-point-mock"
    monkeypatch.setattr(
        da.importlib.metadata,
        "entry_points",
        lambda: _FakeEntryPoints([_FakeEntryPoint("ep-mock", lambda: type("EpAdapter", (_MockAdapter,), {"adapter_id": "entry-point-mock"}))]),
    )
    context = _context(out, manifest)
    outcome = run_deployment_adapter(
        parse_deployment_adapter_spec({"kind": "entry_point", "name": "ep-mock"}), context
    )
    assert outcome["result"]["adapter_id"] == "entry-point-mock"

    registered_adapter = _MockAdapter()
    registered_adapter.adapter_id = "registered-mock"
    register_deployment_adapter("ep-mock", lambda: registered_adapter)
    outcome = run_deployment_adapter(parse_deployment_adapter_spec("ep-mock"), context)
    assert outcome["result"]["adapter_id"] == "registered-mock"


def test_apply_deployment_adapter_extends_manifest_and_backcompat(tmp_path: Path) -> None:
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


def test_apply_deployment_adapter_failure_does_not_extend_manifest(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _apply_deployment_adapter

    workspace, out, manifest = _make_export_dir(tmp_path)
    manifest_path = out / "manifest.json"
    before = manifest_path.read_bytes()
    failing = _MockAdapter(preflight={"passed": False, "checks": [], "errors": ["bad"]})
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
    assert manifest_path.read_bytes() == before
    assert DEPLOYMENT_EXTENSIONS_KEY not in json.loads(manifest_path.read_text(encoding="utf-8"))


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

    bad_spec, bad_out = _write_export_spec(tmp_path / "bad-config", {"name": "../escape"})
    assert export_policy.main(["--spec", str(bad_spec), "--output-dir", str(bad_out)]) == export_policy.EXIT_ADAPTER
    bad_payload = json.loads((bad_out / "result.json").read_text(encoding="utf-8"))
    assert bad_payload["error"]["code"] == EXPORT_ADAPTER_INVALID_CONFIG


def test_export_spec_accepts_deployment_adapter_field(tmp_path: Path) -> None:
    from orbit_engine_mjlab.export_policy import _load_export_as_smoke

    spec_path, _out = _write_export_spec(tmp_path, {"kind": "registered", "name": "mock-adapter"})
    smoke, raw = _load_export_as_smoke(spec_path)
    assert raw["deployment_adapter"] == {"kind": "registered", "name": "mock-adapter"}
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
