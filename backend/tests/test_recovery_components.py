"""Control-plane tests for multi-pose recovery components (ORW-59).

Covers ``reset_pose_mixture``, ``push_root_velocity``, ``event_param_curriculum`` and the
recovery rewards: registry, static validation, capability gate, and parity with the engine
validator via ``fixtures/recovery_component_cases.json`` (engine-mjlab/tests/test_recovery_checks.py
asserts the same table against the translator).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.domain import TaskComponentRef, TaskRevision
from orbit_backend.tasks.binding import TaskRoleBinding
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.recovery_params import RECOVERY_COMPONENT_TYPES
from orbit_backend.tasks.registry import BUILTIN_COMPONENTS, get_component
from orbit_backend.tasks.scene import TaskScene, default_task_scene, scene_to_hash_dict
from orbit_backend.tasks.validate import validate_task_against_model
from orbit_backend.training.capabilities import check_task_capabilities
from orbit_backend.training.service import task_revision_snapshot

SHA = "a" * 64
REPO_ROOT = Path(__file__).resolve().parents[2]
CASES: list[dict[str, Any]] = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "recovery_component_cases.json").read_text(encoding="utf-8")
)

MODEL_STRUCTURE: dict[str, Any] = {
    "bodies": [{"name": "world"}, {"name": "base"}, {"name": "upper"}, {"name": "lower"}],
    "joints": [
        {"name": "root", "type": "free"},
        {"name": "hip", "type": "hinge"},
        {"name": "knee", "type": "hinge"},
        {"name": "ball", "type": "ball"},
    ],
    "actuators": [{"name": "a_hip"}, {"name": "a_knee"}],
    "sensors": [],
    "geoms": [],
    "sites": [],
}

_SECTION = {
    "reset_pose_mixture": "events",
    "push_root_velocity": "events",
    "event_param_curriculum": "curriculum",
    "orientation_progress": "rewards",
    "height_progress": "rewards",
    "upward_velocity": "rewards",
    "state_condition_penalty": "rewards",
    "recovery_success_bonus": "rewards",
}


def _component(name: str, ctype: str, params: dict[str, Any]) -> TaskComponentRef:
    return TaskComponentRef(
        name=name,
        component_type=ctype,
        params=params,
        weight=1.0 if _SECTION[ctype] == "rewards" else None,
    )


def _task(
    *,
    events: list[TaskComponentRef] | None = None,
    rewards: list[TaskComponentRef] | None = None,
    curriculum: list[TaskComponentRef] | None = None,
    scene: TaskScene | None = None,
    base_body: str | None = "base",
) -> TaskRevision:
    return TaskRevision(
        task_id="tsk_" + "0" * 26,
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        events=events or [],
        rewards=rewards or [],
        curriculum=curriculum or [],
        scene=scene or default_task_scene(),
        role_binding=TaskRoleBinding(base_body=base_body),
        content_sha256=SHA,
    )


def _task_for_case(case: dict[str, Any]) -> TaskRevision:
    ctype = case["component_type"]
    section = _SECTION[ctype]
    component = _component("subject", ctype, case["params"])
    events = [_component(e["name"], e["component_type"], e["params"]) for e in case.get("events", [])]
    if section == "events":
        return _task(events=[component])
    if section == "rewards":
        return _task(rewards=[component])
    return _task(events=events, curriculum=[component])


def _errors(task: TaskRevision) -> list[Any]:
    result = validate_task_against_model(task, MODEL_STRUCTURE)
    return [item for item in result.diagnostics if item.level == "ERROR"]


def test_cases_cover_every_recovery_component() -> None:
    assert {case["component_type"] for case in CASES} == set(RECOVERY_COMPONENT_TYPES)
    assert len({case["id"] for case in CASES}) == len(CASES)
    assert any(case["valid"] for case in CASES) and any(not case["valid"] for case in CASES)
    for ctype in RECOVERY_COMPONENT_TYPES:
        assert any(c["component_type"] == ctype and c["valid"] for c in CASES), ctype
        assert any(c["component_type"] == ctype and not c["valid"] for c in CASES), ctype


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_validate_task_matches_shared_expectation(case: dict[str, Any]) -> None:
    errors = _errors(_task_for_case(case))
    if case["valid"]:
        assert errors == [], [item.as_dict() for item in errors]
    else:
        assert errors, "expected a structured validation error"
        assert all(item.target and item.code for item in errors)


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_capability_gate_matches_shared_expectation(case: dict[str, Any]) -> None:
    # NaN / inf must reach the gate as-is (a JSON dump would turn them into null, i.e. "unset").
    task = _task_for_case(case)
    snapshot = task_revision_snapshot(task)
    for section in ("events", "rewards", "curriculum"):
        snapshot[section] = [item.model_dump(mode="python") for item in getattr(task, section)]
    rejection = check_task_capabilities(snapshot, model_structure=MODEL_STRUCTURE)
    if case["valid"]:
        assert rejection is None, rejection
    else:
        assert rejection is not None
        assert rejection.code == "UNSUPPORTED_BY_ENGINE"


def test_registry_declares_all_components_with_stable_sections() -> None:
    for ctype in RECOVERY_COMPONENT_TYPES:
        component = get_component(ctype)
        assert component is not None, ctype
        assert component.section == _SECTION[ctype]
    assert len(BUILTIN_COMPONENTS) == 40
    for reward in ("orientation_progress", "height_progress", "upward_velocity", "state_condition_penalty"):
        assert get_component(reward).ref_params == {"body_name": "body"}  # type: ignore[union-attr]
    assert get_component("recovery_success_bonus").params_schema["mode"].default == "once"  # type: ignore[union-attr]
    assert get_component("state_condition_penalty").params_schema["hold_steps"].default == 1  # type: ignore[union-attr]


def test_recovery_params_module_has_no_gpu_imports() -> None:
    banned = {"torch", "mjlab", "warp", "mujoco"}
    path = REPO_ROOT / "backend" / "src" / "orbit_backend" / "tasks" / "recovery_params.py"
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module.split(".")[0]]
        assert not (set(names) & banned), names


def _shared_block(path: Path) -> str:
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    start = text.index("# BEGIN SHARED RULES")
    end = text.index("# END SHARED RULES")
    return text[text.index("\n", start) + 1 : end]


def test_backend_and_engine_share_one_rule_implementation() -> None:
    backend = _shared_block(REPO_ROOT / "backend" / "src" / "orbit_backend" / "tasks" / "recovery_params.py")
    engine = _shared_block(REPO_ROOT / "engine-mjlab" / "src" / "orbit_engine_mjlab" / "recovery_checks.py")
    assert backend == engine


# --------------------------------------------------------------------------- task-level rules


def _mixture(name: str = "poses") -> TaskComponentRef:
    return _component(name, "reset_pose_mixture", {"modes": [{"name": "up", "weight": 1.0}]})


def _plain(name: str, ctype: str, params: dict[str, Any] | None = None) -> TaskComponentRef:
    return TaskComponentRef(name=name, component_type=ctype, params=params or {})


def test_mixture_conflicts_with_reset_root_state_and_reset_joints_are_rejected_not_overridden() -> None:
    for other in (
        _plain("root", "reset_root_state", {"body_name": "base"}),
        _plain("joints", "reset_joints", {"joint_names": ["hip"], "position_range": [-0.1, 0.1]}),
    ):
        errors = _errors(_task(events=[_mixture(), other]))
        assert [item.code for item in errors] == ["reset_conflict"], [item.as_dict() for item in errors]
        assert errors[0].target.endswith(other.name)
    assert _errors(_task(events=[_plain("root", "reset_root_state", {"body_name": "base"})])) == []


def test_two_mixtures_and_duplicate_event_names_are_rejected() -> None:
    errors = _errors(_task(events=[_mixture("a"), _mixture("b")]))
    assert [item.code for item in errors] == ["reset_conflict"]
    push = {"interval_range_s": [1, 2], "velocity_range": {"x": [0, 1]}}
    errors = _errors(
        _task(
            events=[
                _component("same", "push_root_velocity", push),
                _component("same", "push_root_velocity", push),
            ]
        )
    )
    assert {item.code for item in errors} == {"duplicate_event_name"}


def test_mixture_conflicts_with_scene_robot_xy_range() -> None:
    scene = default_task_scene()
    scene = scene.model_copy(update={"randomization": scene.randomization.model_copy(update={"robot_xy_range": [-0.1, 0.1]})})
    errors = _errors(_task(events=[_mixture()], scene=scene))
    assert [item.code for item in errors] == ["reset_conflict"]
    rejection = check_task_capabilities(
        task_revision_snapshot(_task(events=[_mixture()], scene=scene)), model_structure=MODEL_STRUCTURE
    )
    assert rejection is not None and "robot_xy_range" in rejection.message


def test_mixture_joint_offsets_must_be_known_scalar_joints() -> None:
    def mixture(joint: str) -> TaskRevision:
        return _task(
            events=[
                _component(
                    "poses",
                    "reset_pose_mixture",
                    {"modes": [{"name": "up", "weight": 1.0, "joint_position_offset": {joint: 0.2}}]},
                )
            ]
        )

    assert _errors(mixture("hip")) == []
    for bad in ("nope", "ball", "root"):
        errors = _errors(mixture(bad))
        assert [item.code for item in errors] == ["unknown_joint"], (bad, [e.as_dict() for e in errors])


def test_body_binding_is_required_and_resolved() -> None:
    reward = _component("up", "orientation_progress", {})
    assert _errors(_task(rewards=[reward])) == []
    assert [item.code for item in _errors(_task(rewards=[reward], base_body=None))] == ["binding_incomplete"]
    missing = _component("up", "orientation_progress", {"body_name": "ghost"})
    assert "unknown_body" in {item.code for item in _errors(_task(rewards=[missing]))}
    rejection = check_task_capabilities(
        task_revision_snapshot(_task(rewards=[reward], base_body=None)), model_structure=MODEL_STRUCTURE
    )
    assert rejection is not None and "base_body" in rejection.message


def test_curriculum_target_must_exist_in_events() -> None:
    cur = _component(
        "cur",
        "event_param_curriculum",
        {"target_event": "shove", "parameter": "velocity_scale", "stages": [{"iteration": 0, "value": 1.0}]},
    )
    errors = _errors(_task(curriculum=[cur]))
    assert [item.code for item in errors] == ["unknown_event_target"]
    assert errors[0].target == "curriculum[0].cur.params.target_event"


def test_mode_weights_curriculum_must_name_exactly_the_target_modes() -> None:
    cur = _component(
        "cur",
        "event_param_curriculum",
        {
            "target_event": "poses",
            "parameter": "mode_weights",
            "stages": [{"iteration": 0, "value": {"up": 1.0}}, {"iteration": 5, "value": {"up": 1.0, "other": 1.0}}],
        },
    )
    errors = _errors(_task(events=[_mixture()], curriculum=[cur]))
    assert {item.code for item in errors} == {"invalid_mode_weights"}
    assert [item.target for item in errors] == ["curriculum[0].cur.params.stages[1].value"]


# ------------------------------------------------------------------- legacy hash compatibility

_LEGACY_COMPONENTS = dict(
    control_dt=0.02,
    decimation=4,
    commands=[
        TaskComponentRef(name="velocity", component_type="uniform_velocity", params={"lin_vel_x": [-1.0, 1.0]})
    ],
    observations=[TaskComponentRef(name="gravity", component_type="projected_gravity", params={"body_name": "base"})],
    actions=[TaskComponentRef(name="act", component_type="joint_position", params={"actuator_names": ["*"]})],
    rewards=[
        TaskComponentRef(
            name="upright", component_type="flat_orientation_l2", params={"body_name": "base"}, weight=-1.0
        )
    ],
    terminations=[TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 100})],
    events=[TaskComponentRef(name="reset", component_type="reset_root_state", params={"body_name": "base"})],
    randomization=[],
    curriculum=[],
)

# Digest of the task above computed on origin/main before ORW-59. Adding the new components must
# neither change this value nor leak any new key into legacy payloads.
_LEGACY_TASK_SHA256 = "afc1d5e841cca080e7f181191c98048494d0f5e574901f9ce4041b09d53af7a9"


def test_legacy_task_content_hash_and_payload_are_unchanged() -> None:
    assert task_content_sha256(**_LEGACY_COMPONENTS) == _LEGACY_TASK_SHA256
    assert set(scene_to_hash_dict(default_task_scene())) == {
        "ground",
        "robot_init",
        "obstacles",
        "target",
        "reset",
        "physics",
        "randomization",
    }
    task = _task(rewards=[_component("up", "orientation_progress", {})])
    dumped = json.dumps(task.model_dump(mode="json"))
    assert '"null"' not in dumped
    assert "recovery" not in json.dumps(task_revision_snapshot(_task())["scene"])
