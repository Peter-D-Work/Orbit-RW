"""Control-plane tests for relative joint_pos observations (PET-176 / ORW-71).

The shared boundary table ``fixtures/joint_pos_relative_cases.json`` is also
consumed by ``engine-mjlab/tests/test_joint_pos_relative.py``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import pytest

import test_ppo_profile
from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ActionContract,
    AlgorithmProfile,
    ExperimentSpec,
    ObservationContract,
    ObservationMapping,
    ObservationNormalization,
    TaskComponentRef,
    TaskRevision,
)
from orbit_backend.evaluation.errors import EvaluationConfigError, EvaluationSnapshotMismatch
from orbit_backend.evaluation.manifest import validate_manifest
from orbit_backend.evaluation.protocol import validate_protocol_payload
from orbit_backend.evaluation.snapshots import (
    check_protocol_snapshots,
    resolve_policy_artifact_target,
)
from orbit_backend.ids import new_id
from orbit_backend.mjcf.structure import extract_structure
from orbit_backend.tasks.binding import TaskRoleBinding
from orbit_backend.tasks.debug import TaskDebugRejected, TaskDebugSession
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.joint_pos import resolve_joint_pos_home
from orbit_backend.tasks.registry import get_component
from orbit_backend.tasks.scene import SceneRobotInit, TaskScene
from orbit_backend.tasks.validate import (
    bind_walking_template,
    validate_task_against_model,
    walking_task_template,
)
from orbit_backend.training.capabilities import check_task_capabilities
from orbit_backend.training.distillation import check_distillation_start
from orbit_backend.training.service import task_revision_snapshot
from test_distillation import _action, _contract, _mapping, _rules, _seed_checkpoint
from test_ppo_profile import _seed_experiment

FIXTURES = Path(__file__).parent / "fixtures"
CASES: list[dict[str, Any]] = json.loads(
    (FIXTURES / "joint_pos_relative_cases.json").read_text(encoding="utf-8")
)
PLACEHOLDER_SHA = "0" * 64
DEFAULT_JOINT_NAMES = ["hip", "knee"]
MODEL_STRUCTURE: dict[str, Any] = {
    "bodies": [{"name": "world"}, {"name": "base"}],
    "joints": [
        {"name": "root", "type": "free"},
        {"name": "hip", "type": "hinge"},
        {"name": "knee", "type": "hinge"},
    ],
    "actuators": [],
    "sensors": [],
    "geoms": [],
    "sites": [],
}


def _task_for_case(case: dict[str, Any]) -> TaskRevision:
    return TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        observations=[
            TaskComponentRef(name="q", component_type="joint_pos", params=dict(case["params"]))
        ],
        scene=TaskScene(
            robot_init=SceneRobotInit(
                joint_positions=dict(case["robot_init_joint_positions"])
            )
        ),
        role_binding=TaskRoleBinding(
            base_body="base",
            controlled_joints=list(DEFAULT_JOINT_NAMES),
        ),
        content_sha256=PLACEHOLDER_SHA,
    )


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_validator_matches_shared_expectation(case: dict[str, Any]) -> None:
    task = _task_for_case(case)
    result = validate_task_against_model(task, MODEL_STRUCTURE)
    errors = [item for item in result.diagnostics if item.level == "ERROR"]
    if case["valid"]:
        assert errors == [], [item.as_dict() for item in errors]
    else:
        assert errors, "expected a structured validation error"
        assert all(item.code and item.target for item in errors)


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_capability_gate_matches_shared_expectation(case: dict[str, Any]) -> None:
    task = _task_for_case(case)
    snapshot = task_revision_snapshot(task)
    rejection = check_task_capabilities(snapshot, model_structure=MODEL_STRUCTURE)
    if case["valid"]:
        assert rejection is None, rejection
    else:
        assert rejection is not None
        assert rejection.code == "UNSUPPORTED_BY_ENGINE"


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if "expected_home" in case],
    ids=[case["id"] for case in CASES if "expected_home" in case],
)
def test_resolved_home_values(case: dict[str, Any]) -> None:
    params = case["params"]
    names = params["joint_names"]
    home = resolve_joint_pos_home(names, case["robot_init_joint_positions"])
    expected = case["expected_home"]
    assert dict(zip(names, home, strict=True)) == expected


def test_registry_declares_relative_to_unset_by_default() -> None:
    component = get_component("joint_pos")
    assert component is not None
    spec = component.params_schema["relative_to"]
    assert spec.type == "string"
    assert spec.required is False
    assert spec.default is None


def test_legacy_payload_and_pinned_hashes_unchanged() -> None:
    observations = [
        TaskComponentRef(
            name="q",
            component_type="joint_pos",
            params={"joint_names": ["hip", "knee"]},
        )
    ]
    kwargs: dict[str, Any] = dict(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=observations,
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
    )
    assert observations[0].model_dump(mode="json")["params"] == {"joint_names": ["hip", "knee"]}
    assert task_content_sha256(**kwargs) == (
        "fa75c02d02a2aad4e471969c5d24442ecb279ce93173b0608fab6051c8ecc409"
    )

    template = bind_walking_template(
        walking_task_template(task_id=new_id("tsk"), content_sha256=PLACEHOLDER_SHA),
        base_body="trunk",
    )
    assert task_content_sha256(
        control_dt=template.control_dt,
        decimation=template.decimation,
        commands=list(template.commands),
        observations=list(template.observations),
        actions=list(template.actions),
        rewards=list(template.rewards),
        terminations=list(template.terminations),
        events=list(template.events),
        randomization=list(template.randomization),
        curriculum=list(template.curriculum),
        scene=template.scene,
        role_binding=template.role_binding,
    ) == "4169efb6e2468c9af6675206cbf2db8e5508d6eaaad889caf970e2c808b5a0a2"

    contract = ObservationContract(
        contract_id="student",
        role="student",
        policy_id="student",
        fields=observations,
        source="robot_state",
        timestep="control_step",
        units={"q": "rad"},
        frames={"q": "joint"},
        normalization=ObservationNormalization(),
    )
    dumped = contract.model_dump(mode="json")
    assert "eps" not in dumped["normalization"]
    assert dumped == {
        "contract_id": "student",
        "role": "student",
        "policy_id": "student",
        "fields": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip", "knee"]},
                "weight": None,
            }
        ],
        "source": "robot_state",
        "timestep": "control_step",
        "units": {"q": "rad"},
        "frames": {"q": "joint"},
        "normalization": {"mode": "none", "mean": [], "std": [], "count": 0},
        "declared_dimension": None,
    }
    assert task_content_sha256(**kwargs, observation_contracts=[contract]) == (
        "d8bb26f20e7bf103ab4e89c9f92283d03d92d368fff081f74855b820f01ea710"
    )

    relative = [
        TaskComponentRef(
            name="q",
            component_type="joint_pos",
            params={"joint_names": ["hip", "knee"], "relative_to": "default"},
        )
    ]
    assert task_content_sha256(**{**kwargs, "observations": relative}) != task_content_sha256(
        **kwargs
    )
    with_eps = ObservationNormalization(
        mode="independent", mean=[0.0], std=[1.0], count=1, eps=0.01
    )
    assert with_eps.model_dump(mode="json")["eps"] == 0.01


def test_normalization_eps_is_optional_and_omitted_when_unset() -> None:
    from pydantic import ValidationError

    legacy = ObservationNormalization(mode="independent", mean=[0.0], std=[1.0], count=1)
    assert "eps" not in legacy.model_dump(mode="json")
    with_eps = ObservationNormalization(
        mode="independent", mean=[0.0], std=[1.0], count=1, eps=0.01
    )
    assert with_eps.model_dump(mode="json")["eps"] == 0.01
    for bad in (-0.001, float("inf"), float("nan"), True):
        with pytest.raises(ValidationError):
            ObservationNormalization(mode="independent", mean=[0.0], std=[1.0], eps=bad)


def test_manifest_records_semantics_and_rejects_mismatch() -> None:
    from orbit_backend.evaluation.manifest import build_manifest, validate_manifest

    task = {
        "id": "trev_test",
        "task_id": "tsk_test",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": PLACEHOLDER_SHA,
        "scene": {"robot_init": {"joint_positions": {"hip": 0.25}}},
        "role_binding": {"base_body": "base", "controlled_joints": ["hip", "knee"]},
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip", "knee"], "relative_to": "default"},
            }
        ],
        "actions": [{"name": "act", "component_type": "joint_position", "params": {}}],
    }
    kwargs: dict[str, Any] = dict(
        checkpoint_id="ckpt_test",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_test",
        task_revision=task,
        observation_dim=2,
        action_dim=2,
        files={
            "policy.onnx": {"sha256": "c" * 64, "size_bytes": 1},
            "policy.pt": {"sha256": "d" * 64, "size_bytes": 1},
        },
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 2},
        export_id="xprt_test",
    )
    manifest = build_manifest(**kwargs)
    expected = {
        "q": {
            "mode": "relative",
            "relative_to": "default",
            "joint_names": ["hip", "knee"],
            "home": [0.25, 0.0],
        }
    }
    assert manifest["joint_pos_semantics"] == expected
    assert manifest["observation_contract"]["joint_pos_semantics"] == expected
    assert validate_manifest(manifest) == []

    tampered = json.loads(json.dumps(manifest))
    tampered["observation_contract"]["joint_pos_semantics"]["q"]["home"] = [0.0, 0.0]
    problems = validate_manifest(tampered)
    assert any("joint_pos_semantics mismatch" in item for item in problems)

    tampered_top = json.loads(json.dumps(manifest))
    tampered_top["joint_pos_semantics"]["q"]["mode"] = "absolute"
    problems = validate_manifest(tampered_top)
    assert any("joint_pos_semantics mismatch" in item for item in problems)


def test_debug_observation_subtracts_home_in_relative_mode() -> None:
    arm = FIXTURES / "mjcf" / "arm" / "robot.xml"
    spec = mujoco.MjSpec.from_file(str(arm))
    model = spec.compile()
    scene = TaskScene(
        robot_init=SceneRobotInit(joint_positions={"shoulder": 0.2, "elbow": -0.3})
    )
    binding = TaskRoleBinding(
        base_body="base",
        controlled_joints=["shoulder", "elbow"],
        actuators=["shoulder_motor", "elbow_motor"],
    )

    def _debug(relative: bool) -> dict[str, Any]:
        params: dict[str, Any] = {"joint_names": ["shoulder", "elbow"]}
        if relative:
            params["relative_to"] = "default"
        task = TaskRevision(
            task_id=new_id("tsk"),
            revision_number=1,
            control_dt=0.02,
            decimation=4,
            observations=[
                TaskComponentRef(name="q", component_type="joint_pos", params=params)
            ],
            actions=[
                TaskComponentRef(
                    name="act",
                    component_type="joint_position",
                    params={"actuator_names": ["shoulder_motor", "elbow_motor"]},
                )
            ],
            scene=scene,
            role_binding=binding,
            content_sha256=PLACEHOLDER_SHA,
        )
        session = TaskDebugSession(
            model_id="mdl_test",
            model_revision_id="mrev_test",
            task_id=task.task_id,
            task_revision_id=task.id,
            task=task,
            scene=scene,
            binding=binding,
            model=model,
        )
        return session.snapshot()

    absolute = _debug(False)
    relative = _debug(True)
    abs_q = dict(zip(["shoulder", "elbow"], absolute["observation_vector"], strict=True))
    rel_q = dict(zip(["shoulder", "elbow"], relative["observation_vector"], strict=True))
    assert abs_q == pytest.approx({"shoulder": 0.2, "elbow": -0.3})
    assert rel_q == pytest.approx({"shoulder": 0.0, "elbow": 0.0})


def test_debug_observation_supports_regex_home_and_out_of_order_names() -> None:
    arm = FIXTURES / "mjcf" / "arm" / "robot.xml"
    spec = mujoco.MjSpec.from_file(str(arm))
    model = spec.compile()
    scene = TaskScene(
        robot_init=SceneRobotInit(joint_positions={"sh.*": 0.2, "elb.*": -0.3})
    )
    binding = TaskRoleBinding(
        base_body="base",
        controlled_joints=["shoulder", "elbow"],
        actuators=["shoulder_motor", "elbow_motor"],
    )

    def _observe(relative: bool, names: list[str]) -> list[float]:
        params: dict[str, Any] = {"joint_names": names}
        if relative:
            params["relative_to"] = "default"
        task = TaskRevision(
            task_id=new_id("tsk"),
            revision_number=1,
            control_dt=0.02,
            decimation=4,
            observations=[
                TaskComponentRef(name="q", component_type="joint_pos", params=params)
            ],
            actions=[
                TaskComponentRef(
                    name="act",
                    component_type="joint_position",
                    params={"actuator_names": ["shoulder_motor", "elbow_motor"]},
                )
            ],
            scene=scene,
            role_binding=binding,
            content_sha256=PLACEHOLDER_SHA,
        )
        session = TaskDebugSession(
            model_id="mdl_test",
            model_revision_id="mrev_test",
            task_id=task.task_id,
            task_revision_id=task.id,
            task=task,
            scene=scene,
            binding=binding,
            model=model,
        )
        return list(session.snapshot()["observation_vector"])

    assert _observe(True, ["elbow", "shoulder"]) == pytest.approx([0.0, 0.0])
    # Absolute tasks keep the legacy initial qpos: only exact HOME keys apply.
    assert _observe(False, ["elbow", "shoulder"]) == pytest.approx([0.0, 0.0])
    with pytest.raises(TaskDebugRejected, match="explicit"):
        _observe(True, ["el.*"])


def test_manifest_requires_semantics_keys_for_relative_tasks() -> None:
    from orbit_backend.evaluation.manifest import build_manifest, validate_manifest

    task = {
        "id": "trev_test",
        "task_id": "tsk_test",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": PLACEHOLDER_SHA,
        "scene": {"robot_init": {"joint_positions": {"hip": 0.25}}},
        "role_binding": {"base_body": "base", "controlled_joints": ["hip", "knee"]},
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip", "knee"], "relative_to": "default"},
            }
        ],
        "actions": [{"name": "act", "component_type": "joint_position", "params": {}}],
    }
    manifest = build_manifest(
        checkpoint_id="ckpt_test",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_test",
        task_revision=task,
        observation_dim=2,
        action_dim=2,
        files={
            "policy.onnx": {"sha256": "c" * 64, "size_bytes": 1},
            "policy.pt": {"sha256": "d" * 64, "size_bytes": 1},
        },
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 2},
        export_id="xprt_test",
    )
    missing_top = json.loads(json.dumps(manifest))
    del missing_top["joint_pos_semantics"]
    assert any("joint_pos_semantics is missing" == item for item in validate_manifest(missing_top))

    missing_contract = json.loads(json.dumps(manifest))
    del missing_contract["observation_contract"]["joint_pos_semantics"]
    assert any(
        "observation_contract.joint_pos_semantics is missing" in item
        for item in validate_manifest(missing_contract)
    )

    extra_field = json.loads(json.dumps(manifest))
    extra_field["joint_pos_semantics"]["q"]["extra"] = 1
    assert any("joint_pos_semantics mismatch" in item for item in validate_manifest(extra_field))


def test_legacy_absolute_manifest_omits_semantics_and_rejects_stray_fields() -> None:
    from orbit_backend.evaluation.manifest import build_manifest, validate_manifest

    task = {
        "id": "trev_test",
        "task_id": "tsk_test",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": PLACEHOLDER_SHA,
        "scene": {"robot_init": {"joint_positions": {}}},
        "role_binding": {"base_body": "base", "controlled_joints": ["hip", "knee"]},
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip", "knee"]},
            }
        ],
        "actions": [{"name": "act", "component_type": "joint_position", "params": {}}],
    }
    manifest = build_manifest(
        checkpoint_id="ckpt_test",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_test",
        task_revision=task,
        observation_dim=2,
        action_dim=2,
        files={
            "policy.onnx": {"sha256": "c" * 64, "size_bytes": 1},
            "policy.pt": {"sha256": "d" * 64, "size_bytes": 1},
        },
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 2},
        export_id="xprt_test",
    )
    assert "joint_pos_semantics" not in manifest
    assert "joint_pos_semantics" not in manifest["observation_contract"]
    assert validate_manifest(manifest) == []

    stray = json.loads(json.dumps(manifest))
    stray["joint_pos_semantics"] = {"q": {"mode": "absolute", "relative_to": "default"}}
    problems = validate_manifest(stray)
    assert any("joint_pos_semantics mismatch" in item for item in problems)


def test_protocol_scene_cannot_change_relative_home() -> None:
    from orbit_backend.evaluation.errors import EvaluationConfigError
    from orbit_backend.evaluation.protocol import validate_protocol_payload

    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        observations=[
            TaskComponentRef(
                name="q",
                component_type="joint_pos",
                params={"joint_names": ["hip"], "relative_to": "default"},
            )
        ],
        scene=TaskScene(robot_init=SceneRobotInit(joint_positions={"hip": 0.25})),
        role_binding=TaskRoleBinding(base_body="base", controlled_joints=["hip"]),
        content_sha256=PLACEHOLDER_SHA,
    )
    base_scene = task.scene.model_dump(mode="json")
    changed_scene = {
        **base_scene,
        "robot_init": {**base_scene["robot_init"], "joint_positions": {"hip": 0.5}},
    }
    payload = {
        "name": "rel-protocol",
        "model_revision_id": "mrev_test",
        "task_revision_id": task.id,
        "seeds": [1],
        "scenes": [{"scene_id": "changed", "scene": changed_scene}],
        "num_episodes": 1,
        "max_steps": 4,
        "metrics": [
            {"metric_id": "locomotion", "group": "locomotion", "kind": "mean_reward"},
            {"metric_id": "recovery", "group": "recovery", "kind": "survival_rate"},
        ],
        "regression_thresholds": {"locomotion": 0.1, "recovery": 0.05},
    }
    with pytest.raises(EvaluationConfigError, match="HOME pose"):
        validate_protocol_payload(payload, task=task)


def test_normalization_eps_zero_matches_unset_and_contract_validation_accepts_relative() -> None:
    from orbit_backend.evaluation.snapshots import _canonical_normalization, contracts_match
    from orbit_backend.tasks.observations import policy_input_contract

    assert _canonical_normalization(
        {"mode": "independent", "mean": [0.0], "std": [1.0], "count": 1, "eps": 0.0}
    ) == _canonical_normalization({"mode": "independent", "mean": [0.0], "std": [1.0], "count": 1})
    base = ObservationContract(
        contract_id="student",
        role="student",
        policy_id="student",
        fields=[TaskComponentRef(name="q", component_type="joint_pos", params={"joint_names": ["hip"]})],
        source="robot_state",
        timestep="control_step",
        units={"q": "rad"},
        frames={"q": "joint"},
    )
    with_stray = base.model_copy(update={"joint_pos_semantics": {"q": {"mode": "absolute"}}})
    assert contracts_match(base.model_dump(mode="json"), with_stray.model_dump(mode="json"))
    relative = base.model_copy(
        update={
            "fields": [
                TaskComponentRef(
                    name="q",
                    component_type="joint_pos",
                    params={"joint_names": ["hip"], "relative_to": "default"},
                )
            ],
            "joint_pos_semantics": {
                "q": {
                    "mode": "relative",
                    "relative_to": "default",
                    "joint_names": ["hip"],
                    "home": [0.25],
                }
            },
        }
    )
    assert not contracts_match(base.model_dump(mode="json"), relative.model_dump(mode="json"))

    task = {
        "scene": {"robot_init": {"joint_positions": {"hip": 0.25}}},
        "role_binding": {"controlled_joints": ["hip"]},
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip"], "relative_to": "default"},
            }
        ],
    }
    payload = policy_input_contract(task, policy_id="student")
    parsed = ObservationContract.model_validate(payload)
    assert parsed.joint_pos_semantics == payload["joint_pos_semantics"]


def test_distillation_payload_alignment_compares_joint_pos_semantics() -> None:
    from orbit_backend.training.distillation import _payloads_align

    absolute = {
        "fields": [{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}],
        "declared_dimension": 1,
        "timestep": "control_step",
    }
    relative = {
        "fields": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip"], "relative_to": "default"},
            }
        ],
        "declared_dimension": 1,
        "timestep": "control_step",
        "joint_pos_semantics": {
            "q": {
                "mode": "relative",
                "relative_to": "default",
                "joint_names": ["hip"],
                "home": [0.25],
            }
        },
    }
    assert _payloads_align(absolute, relative) == "joint_pos_semantics"


def test_home_rounding_is_shared_float32_canonical() -> None:
    import math

    from orbit_backend.evaluation.manifest import build_manifest, validate_manifest
    from orbit_backend.tasks.joint_pos import canonical_home_value

    assert canonical_home_value(math.pi / 2) == 1.5707964
    assert canonical_home_value(0.34906585) == 0.3490658
    task = {
        "id": "trev_test",
        "task_id": "tsk_test",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": PLACEHOLDER_SHA,
        "scene": {"robot_init": {"joint_positions": {"hip": math.pi / 2, "knee": 0.34906585}}},
        "role_binding": {"base_body": "base", "controlled_joints": ["hip", "knee"]},
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip", "knee"], "relative_to": "default"},
            }
        ],
        "actions": [{"name": "act", "component_type": "joint_position", "params": {}}],
    }
    manifest = build_manifest(
        checkpoint_id="ckpt_test",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_test",
        task_revision=task,
        observation_dim=2,
        action_dim=2,
        files={
            "policy.onnx": {"sha256": "c" * 64, "size_bytes": 1},
            "policy.pt": {"sha256": "d" * 64, "size_bytes": 1},
        },
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 2},
        export_id="xprt_test",
    )
    assert manifest["joint_pos_semantics"]["q"]["home"] == [1.5707964, 0.3490658]
    # Simulate the engine export writing its float32-derived canonical values.
    engine_manifest = json.loads(json.dumps(manifest))
    assert validate_manifest(engine_manifest) == []


def _relative_manifest_task() -> dict[str, Any]:
    return {
        "id": "trev_test",
        "task_id": "tsk_test",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": PLACEHOLDER_SHA,
        "scene": {"robot_init": {"joint_positions": {"hip": 0.25}}},
        "role_binding": {"base_body": "base", "controlled_joints": ["hip", "knee"]},
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip", "knee"], "relative_to": "default"},
            }
        ],
        "actions": [{"name": "act", "component_type": "joint_position", "params": {}}],
    }


def test_manifest_requires_task_copy_and_catches_all_copies_mutation() -> None:
    from orbit_backend.evaluation.manifest import build_manifest, validate_manifest

    manifest = build_manifest(
        checkpoint_id="ckpt_test",
        checkpoint_sha256="b" * 64,
        model_revision_id="mrev_test",
        task_revision=_relative_manifest_task(),
        observation_dim=2,
        action_dim=2,
        files={
            "policy.onnx": {"sha256": "c" * 64, "size_bytes": 1},
            "policy.pt": {"sha256": "d" * 64, "size_bytes": 1},
        },
        consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 2},
        export_id="xprt_test",
    )
    deleted_task = json.loads(json.dumps(manifest))
    del deleted_task["task_revision"]["observation_input"]["joint_pos_semantics"]
    problems = validate_manifest(deleted_task)
    assert any("task_revision.observation_input.joint_pos_semantics is missing" in item for item in problems)

    mutated = json.loads(json.dumps(manifest))
    forged = {
        "mode": "relative",
        "relative_to": "default",
        "joint_names": ["knee"],
        "home": [0.0],
    }
    mutated["joint_pos_semantics"] = {"q": forged}
    mutated["observation_contract"]["joint_pos_semantics"] = {"q": forged}
    mutated["task_revision"]["observation_input"]["joint_pos_semantics"] = {"q": forged}
    problems = validate_manifest(mutated)
    assert len([item for item in problems if "joint_pos_semantics mismatch" in item]) == 3


def test_contract_semantics_comparison_requires_complete_relative_semantics() -> None:
    from orbit_backend.evaluation.snapshots import contracts_match
    from orbit_backend.training.distillation import _payloads_align

    fields_relative = [
        {
            "name": "q",
            "component_type": "joint_pos",
            "params": {"joint_names": ["hip"], "relative_to": "default"},
        }
    ]
    full = {
        "contract_id": "student",
        "role": "student",
        "policy_id": "student",
        "declared_dimension": 1,
        "timestep": "control_step",
        "fields": fields_relative,
        "joint_pos_semantics": {
            "q": {
                "mode": "relative",
                "relative_to": "default",
                "joint_names": ["hip"],
                "home": [0.25],
            }
        },
    }
    no_semantics = {key: value for key, value in full.items() if key != "joint_pos_semantics"}
    other_home = json.loads(json.dumps(full))
    other_home["joint_pos_semantics"]["q"]["home"] = [0.5]
    assert contracts_match(full, full) is True
    assert contracts_match(full, other_home) is False
    assert contracts_match(no_semantics, no_semantics) is False
    assert contracts_match(full, no_semantics) is False
    assert _payloads_align(no_semantics, no_semantics) == "joint_pos_semantics"
    assert _payloads_align(full, other_home) == "joint_pos_semantics"


def test_explicit_eps_zero_is_normalized_to_unset_and_debug_does_not_round() -> None:
    from orbit_backend.tasks.debug import TaskDebugRejected as DebugRejected
    from orbit_backend.tasks.hashing import task_content_sha256

    zero = ObservationNormalization(mode="independent", mean=[0.0], std=[1.0], count=1, eps=0.0)
    assert zero.eps is None
    assert "eps" not in zero.model_dump(mode="json")
    unset = ObservationNormalization(mode="independent", mean=[0.0], std=[1.0], count=1)
    assert zero == unset
    contract_a = ObservationContract(
        contract_id="student",
        role="student",
        policy_id="student",
        fields=[],
        normalization=zero,
    )
    contract_b = ObservationContract(
        contract_id="student",
        role="student",
        policy_id="student",
        fields=[],
        normalization=unset,
    )
    kwargs: dict[str, Any] = dict(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=[],
        events=[],
        randomization=[],
        curriculum=[],
        observation_contracts=[contract_a],
    )
    assert task_content_sha256(**kwargs) == task_content_sha256(
        **{**kwargs, "observation_contracts": [contract_b]}
    )

    arm = FIXTURES / "mjcf" / "arm" / "robot.xml"
    spec = mujoco.MjSpec.from_file(str(arm))
    model = spec.compile()
    scene = TaskScene(
        robot_init=SceneRobotInit(
            joint_positions={"shoulder": 0.123456789, "elbow": -0.3}
        )
    )
    binding = TaskRoleBinding(
        base_body="base",
        controlled_joints=["shoulder", "elbow"],
        actuators=["shoulder_motor", "elbow_motor"],
    )
    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        observations=[
            TaskComponentRef(
                name="q",
                component_type="joint_pos",
                params={"joint_names": ["shoulder"]},
            )
        ],
        scene=scene,
        role_binding=binding,
        content_sha256=PLACEHOLDER_SHA,
    )
    session = TaskDebugSession(
        model_id="mdl_test",
        model_revision_id="mrev_test",
        task_id=task.task_id,
        task_revision_id=task.id,
        task=task,
        scene=scene,
        binding=binding,
        model=model,
    )
    assert session.snapshot()["observation_vector"][0] == pytest.approx(0.123456789, abs=1e-12)

    bad_scene = TaskScene(robot_init=SceneRobotInit(joint_positions={"[bad": 0.1}))
    bad_task = task.model_copy(
        update={
            "scene": bad_scene,
            "observations": [
                TaskComponentRef(
                    name="q",
                    component_type="joint_pos",
                    params={"joint_names": ["shoulder"], "relative_to": "default"},
                )
            ],
        }
    )
    with pytest.raises(DebugRejected):
        TaskDebugSession(
            model_id="mdl_test",
            model_revision_id="mrev_test",
            task_id=bad_task.task_id,
            task_revision_id=bad_task.id,
            task=bad_task,
            scene=bad_scene,
            binding=binding,
            model=model,
        )


def test_validation_diagnostics_are_deduplicated() -> None:
    task = _task_for_case(
        {
            "id": "missing_home",
            "params": {"joint_names": ["hip"], "relative_to": "default"},
            "robot_init_joint_positions": {},
            "valid": False,
        }
    )
    result = validate_task_against_model(task, MODEL_STRUCTURE)
    matches = [item for item in result.diagnostics if item.code == "relative_joint_pos_home_missing"]
    assert len(matches) == 1
    keys = [(item.level, item.code, item.message) for item in result.diagnostics]
    assert len(keys) == len(set(keys))


def test_legacy_validation_payload_and_diagnostics_are_unchanged() -> None:
    def _result(names: list[str]):
        task = _task_for_case(
            {"id": "legacy", "params": {"joint_names": names}, "robot_init_joint_positions": {}}
        )
        return validate_task_against_model(task, MODEL_STRUCTURE)

    for names in (["knee", "hip"], ["*"]):
        summary = next(
            item for item in _result(names).observation_contracts or [] if item["role"] == "student"
        )
        assert summary["fields"][0]["params"] == {"joint_names": names}
        assert "joint_pos_semantics" not in summary
    # Regex stays rejected, and each checked copy of the field keeps its own diagnostic.
    unknown = [item for item in _result(["k.*"]).diagnostics if item.code == "unknown_joint"]
    assert len(unknown) > 1


# ---------------------------------------------------------------- end to end

E2E_MJCF = """<mujoco model="rel_bot">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      <freejoint name="root"/>
      <geom name="torso" type="box" size="0.1 0.1 0.05"/>
      <body name="thigh" pos="0 0 -0.1">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip" type="hinge" axis="0 1 0"/>
        <geom name="thigh_geom" type="capsule" size="0.03 0.1"/>
        <body name="shin" pos="0 0 -0.2">
          <inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>
          <joint name="knee" type="hinge" axis="0 1 0"/>
          <geom name="shin_geom" type="capsule" size="0.02 0.1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip_motor" joint="hip"/>
    <motor name="knee_motor" joint="knee"/>
  </actuator>
</mujoco>
"""

# Runs the engine's manifest assembly in its own process: backend tests must not
# import orbit_engine_mjlab. Only the live mjlab env is replaced, by the values
# it exposes (model-order joints, float32 default_joint_pos, term joint ids).
_ENGINE_EXPORT = """
import json, struct, sys
from types import SimpleNamespace as NS
from orbit_engine_mjlab.export_policy import _export_manifest

task = json.load(sys.stdin)
names = ["hip", "knee"]
home = task["scene"]["robot_init"]["joint_positions"]

class Tensor(list):
    def __getitem__(self, key):
        return Tensor(list.__getitem__(self, i) for i in key[1])
    def detach(self):
        return self
    cpu = detach
    def tolist(self):
        return list(self)

def term(group, field):
    params = next(f["params"] for f in task["observations"] if f["name"] == field)
    ids = [names.index(n) for n in params["joint_names"]]
    return NS(params={"asset_cfg": NS(name="robot", joint_ids=ids)})

default = Tensor(struct.unpack("<f", struct.pack("<f", home[n]))[0] for n in names)
env = NS(
    observation_manager=NS(get_term_cfg=term),
    scene={"robot": NS(joint_names=names, data=NS(default_joint_pos=default))},
)
print(json.dumps(_export_manifest(
    env, task_revision=task, raw={"export_id": "xprt_e2e", "model_revision_id": "mrev"},
    checkpoint_sha256="b" * 64, observation_dim=3, action_dim=1, action_clip={},
    files={n: {"sha256": "c" * 64, "size_bytes": 1} for n in ("policy.onnx", "policy.pt")},
    consistency={"max_abs_error": 1e-6, "passed": True, "num_samples": 2},
)))
"""


def _engine_manifest(task_snapshot: dict[str, Any]) -> dict[str, Any]:
    engine_src = Path(__file__).resolve().parents[2] / "engine-mjlab" / "src"
    done = subprocess.run(
        [sys.executable, "-B", "-c", _ENGINE_EXPORT],
        input=json.dumps(task_snapshot),
        env={**os.environ, "PYTHONPATH": str(engine_src)},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_relative_teacher_from_export_to_distillation_and_evaluation(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(test_ppo_profile, "MINIMAL_MJCF", E2E_MJCF)
    ids = _seed_experiment(
        client,
        algorithm_profile=AlgorithmProfile(
            id="distill_rel",
            algorithm="distillation",
            hyperparameters={"distill_coef": 1.0, "bc_coef": 1.0, "learning_rate": 3e-4},
        ),
    )
    structure = extract_structure(mujoco.MjSpec.from_string(E2E_MJCF))
    factory = client.app.state.session_factory
    home = {"hip": math.pi / 2, "knee": -0.34906585}
    fields = [
        {
            "name": "q",
            "component_type": "joint_pos",
            "params": {"joint_names": ["knee", "hip"], "relative_to": "default"},
        },
        {"name": "qd", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
    ]

    def _obs_contract(contract_id: str, role: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        return _contract(
            contract_id=contract_id, role=role, policy_id=contract_id, fields=items, dimension=3
        )

    def _set_task(items: list[dict[str, Any]], positions: dict[str, float]) -> TaskRevision:
        """The task revision distillation runs on; stored contracts carry no semantics."""
        with session_scope(factory) as session:
            repo = Repository(session, TaskRevision)
            scene = TaskScene.model_validate(repo.get(ids["task_revision_id"]).scene).model_dump(mode="json")
            scene["robot_init"] = {**scene["robot_init"], "joint_positions": positions}
            contracts = [
                _obs_contract("student", "student", items),
                _obs_contract("critic", "critic", items),
                _obs_contract("walk_teacher", "teacher", items),
                _obs_contract("recovery_teacher", "teacher", items),
            ]
            mappings = []
            for teacher in ("walk_teacher", "recovery_teacher"):
                mapping = _mapping(f"map_{teacher}", teacher)
                mapping["field_map"] = [
                    {"source_field": name, "target_field": name} for name in ("q", "qd")
                ]
                mappings.append(ObservationMapping.model_validate(mapping).model_dump(mode="json"))
            return repo.update(
                ids["task_revision_id"],
                scene=scene,
                observations=items,
                observation_contracts=[
                    ObservationContract.model_validate(item).model_dump(mode="json")
                    for item in contracts
                ],
                observation_mappings=mappings,
                action_contracts=[
                    ActionContract.model_validate(_action(policy)).model_dump(mode="json")
                    for policy in ("student", "walk_teacher", "recovery_teacher")
                ],
            )

    task = _set_task(fields, home)

    # 1. Task validation, out-of-model-order names.
    result = validate_task_against_model(task, structure)
    assert result.status == "valid", result.diagnostics
    assert all(
        item["joint_pos_semantics"]["q"]["joint_names"] == ["knee", "hip"]
        for item in result.observation_contracts
    )

    # 2. Engine export manifest and 3. backend manifest validation.
    manifest = _engine_manifest(task_revision_snapshot(task))
    assert manifest["joint_pos_semantics"]["q"] == {
        "mode": "relative",
        "relative_to": "default",
        "joint_names": ["knee", "hip"],
        "home": [-0.3490658, 1.5707964],
    }
    assert validate_manifest(manifest) == []

    # 4. Import the exported contract as the teacher artifacts.
    teachers = []
    for index, teacher in enumerate(("walk_teacher", "recovery_teacher")):
        payload = {
            **manifest["observation_contract"],
            "contract_id": teacher,
            "role": "teacher",
            "policy_id": teacher,
        }
        imported = client.post(
            f"/api/v1/projects/{ids['project_id']}/teachers/import",
            json={
                "checkpoint_id": _seed_checkpoint(client, ids, f"weights-{index}".encode(), index),
                "name": teacher,
                "observation_contract": payload,
                "action_contract": _action(teacher),
                "normalization": payload["normalization"],
                "network_architecture": {
                    "actor_hidden_dims": [32, 32],
                    "critic_hidden_dims": [32, 32],
                    "activation": "elu",
                },
            },
        )
        assert imported.status_code == 201, imported.text
        mapped = client.post(
            "/api/v1/teachers/mappings",
            json={
                "project_id": ids["project_id"],
                "teacher_artifact_id": imported.json()["id"],
                "student_observation_contract": _obs_contract("student", "student", fields),
                "student_action_contract": _action("student"),
            },
        )
        assert mapped.status_code == 201, mapped.text
        teachers.append({"expert_id": teacher, "policy_artifact_id": imported.json()["id"]})

    # 5. Distillation preflight through the run API.
    rules = _rules()
    for expert in rules["experts"]:
        expert["selection"]["field"] = expert["mask"]["field"] = "qd"
    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )
    run = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": "smoke", "created_by": "gui", "teachers": teachers, "expert_rule_config": rules},
    ).json()
    assert run["status"] != "failed", run["spec_snapshot"]
    assert started

    def _preflight() -> str | None:
        with session_scope(factory) as session:
            rejection, _ = check_distillation_start(
                session=session,
                store=client.app.state.artifact_store,
                spec=Repository(session, ExperimentSpec).get(ids["experiment_id"]),
                task_snap=task_revision_snapshot(
                    Repository(session, TaskRevision).get(ids["task_revision_id"])
                ),
                algo_snap={"algorithm": "distillation", "hyperparameters": {}},
                teachers=teachers,
                expert_rule_config=rules,
                resume_checkpoint_id=None,
                warm_start_checkpoint_id=None,
            )
        return rejection.target if rejection is not None else None

    # 6. Evaluation snapshot check of the imported teacher against the task contract.
    def _snapshot_check() -> None:
        with session_scope(factory) as session:
            check_protocol_snapshots(
                session,
                protocol=SimpleNamespace(
                    model_revision_id=ids["model_revision_id"],
                    task_revision_id=ids["task_revision_id"],
                ),
                target=resolve_policy_artifact_target(session, teachers[0]["policy_artifact_id"]),
            )

    assert _preflight() is None
    _snapshot_check()

    # 7. Evaluation protocol.
    def _protocol(scene: dict[str, Any]) -> None:
        validate_protocol_payload(
            {
                "name": "rel",
                "model_revision_id": ids["model_revision_id"],
                "task_revision_id": task.id,
                "seeds": [1],
                "scenes": [{"scene_id": "s", "scene": scene}],
                "num_episodes": 1,
                "max_steps": 4,
                "metrics": [
                    {"metric_id": "locomotion", "group": "locomotion", "kind": "mean_reward"},
                    {"metric_id": "recovery", "group": "recovery", "kind": "survival_rate"},
                ],
                "regression_thresholds": {"locomotion": 0.1, "recovery": 0.05},
            },
            task=task,
            model_structure=structure,
        )

    base_scene = TaskScene.model_validate(task.scene).model_dump(mode="json")
    _protocol(base_scene)

    # The same chain rejects a changed HOME and a changed joint order.
    changed_home = {**home, "knee": -0.5}
    robot_init = {**base_scene["robot_init"], "joint_positions": changed_home}
    with pytest.raises(EvaluationConfigError, match="HOME pose"):
        _protocol({**base_scene, "robot_init": robot_init})

    reordered = json.loads(json.dumps(fields))
    reordered[0]["params"]["joint_names"] = ["hip", "knee"]
    for items, positions in ((fields, changed_home), (reordered, home)):
        changed = _set_task(items, positions)
        tampered = json.loads(json.dumps(manifest))
        tampered["task_revision"]["scene"] = changed.model_dump(mode="json")["scene"]
        tampered["task_revision"]["observation_input"]["fields"] = items
        assert any("mismatch" in item for item in validate_manifest(tampered))
        assert _preflight() == "teachers[0].observation_contract.joint_pos_semantics"
        with pytest.raises(EvaluationSnapshotMismatch):
            _snapshot_check()
