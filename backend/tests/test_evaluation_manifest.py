"""Manifest integrity and HD1910 / balance_config rejection."""

from __future__ import annotations

from orbit_backend.evaluation.manifest import (
    ONNX_MAX_ABS_ERROR_THRESHOLD,
    build_manifest,
    task_revision_contract,
    validate_manifest,
)


def _task() -> dict:
    return {
        "id": "trev_01JFTESTTESTMANIFEST00000001",
        "task_id": "tsk_01JFTESTTASK0000000000001",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "a" * 64,
        "observations": [{"name": "jp", "component_type": "joint_pos", "params": {}}],
        "actions": [{"name": "act", "component_type": "joint_position", "params": {}}],
        "rewards": [{"name": "r", "component_type": "constant_reward", "params": {"value": 1.0}}],
        "scene": {},
        "role_binding": {"base_body": "base", "actuators": ["m1"]},
    }


def test_task_revision_contract_omits_balance_fields() -> None:
    contract = task_revision_contract(_task())
    assert "balance_config" not in contract
    assert "BALANCE_TASK_ID" not in contract
    assert contract["observations"][0]["component_type"] == "joint_pos"


def test_build_manifest_rejects_balance_config() -> None:
    task = _task()
    task["balance_config"] = "/tmp/skill.json"
    try:
        build_manifest(
            checkpoint_id="ckpt_x",
            checkpoint_sha256="b" * 64,
            model_revision_id="mrev_x",
            task_revision=task,
            observation_dim=4,
            action_dim=2,
            files={"policy.onnx": {"sha256": "c" * 64, "size_bytes": 1}, "policy.pt": {"sha256": "d" * 64, "size_bytes": 1}},
            consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 4},
            export_id="xprt_x",
        )
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_validate_manifest_passes_for_consistent_export() -> None:
    manifest = build_manifest(
        checkpoint_id="ckpt_01JFTESTCHECKPOINT0000001",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_01JFMODELREV0000000001",
        task_revision=_task(),
        observation_dim=8,
        action_dim=4,
        files={
            "policy.onnx": {"sha256": "c" * 64, "size_bytes": 10},
            "policy.pt": {"sha256": "d" * 64, "size_bytes": 20},
        },
        consistency={
            "max_abs_error": 1e-6,
            "threshold": ONNX_MAX_ABS_ERROR_THRESHOLD,
            "passed": True,
            "num_samples": 8,
        },
        export_id="xprt_01JFEXPORT0000000000001",
    )
    assert validate_manifest(manifest) == []


def test_validate_manifest_fails_when_error_too_large() -> None:
    manifest = build_manifest(
        checkpoint_id="ckpt_01JFCHECKPOINT0000000002",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_01JFMODELREV0000000002",
        task_revision=_task(),
        observation_dim=8,
        action_dim=4,
        files={
            "policy.onnx": {"sha256": "c" * 64, "size_bytes": 10},
            "policy.pt": {"sha256": "d" * 64, "size_bytes": 20},
        },
        consistency={
            "max_abs_error": 1e-3,
            "threshold": ONNX_MAX_ABS_ERROR_THRESHOLD,
            "passed": False,
            "num_samples": 8,
        },
        export_id="xprt_01JFEXPORT0000000000002",
    )
    problems = validate_manifest(manifest)
    assert any("max_abs_error" in item for item in problems)
