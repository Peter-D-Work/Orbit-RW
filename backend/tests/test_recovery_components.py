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
    component = get_component(ctype)
    return TaskComponentRef(
        name=name,
        component_type=ctype,
        params=params,
        weight=1.0 if component is not None and component.section == "rewards" else None,
    )


def _task(
    *,
    events: list[TaskComponentRef] | None = None,
    rewards: list[TaskComponentRef] | None = None,
    curriculum: list[TaskComponentRef] | None = None,
    randomization: list[TaskComponentRef] | None = None,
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
        randomization=randomization or [],
        scene=scene or default_task_scene(),
        role_binding=TaskRoleBinding(base_body=base_body),
        content_sha256=SHA,
    )


def _dr_scene() -> TaskScene:
    return TaskScene(
        actuator_models=[
            {
                "name": "motor_dr",
                "target_names_expr": ["hip", "knee"],
                "kind": "parametric_servo",
                "stiffness": 25.0,
                "damping": 1.2,
                "effort_limit": 8.0,
                "velocity_limit": 10.0,
                "nominal_voltage": 12.0,
                "back_emf_gain": 0.4,
                "friction_viscous": 0.05,
                "friction_coulomb": 0.1,
            }
        ]
    )


def _task_for_case(case: dict[str, Any]) -> TaskRevision:
    ctype = case["component_type"]
    section = _SECTION[ctype]
    component = _component("subject", ctype, case["params"])
    events = [_component(e["name"], e["component_type"], e["params"]) for e in case.get("events", [])]
    randomization = [
        _component(e["name"], e["component_type"], e["params"]) for e in case.get("randomization", [])
    ]
    scene = _dr_scene() if randomization else None
    if section == "events":
        return _task(events=[component], randomization=randomization, scene=scene)
    if section == "rewards":
        return _task(rewards=[component], randomization=randomization, scene=scene)
    return _task(events=events, curriculum=[component], randomization=randomization, scene=scene)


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
    # The REAL snapshot used by training preflight: NaN / inf must survive it (model_dump(mode="json")
    # would silently turn them into null, i.e. "unset").
    snapshot = task_revision_snapshot(_task_for_case(case))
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
    assert len(BUILTIN_COMPONENTS) == 77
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


# ----------------------------------------------------------- NaN / inf never become null (item 4)

_NAN_CASES = [c for c in CASES if "NaN" in json.dumps(c["params"]) or "Infinity" in json.dumps(c["params"])]


def test_fixture_contains_non_finite_cases() -> None:
    assert len(_NAN_CASES) >= 12


@pytest.mark.parametrize("case", _NAN_CASES, ids=[c["id"] for c in _NAN_CASES])
def test_snapshot_preserves_non_finite_and_gate_rejects(case: dict[str, Any]) -> None:
    snapshot = task_revision_snapshot(_task_for_case(case))
    dumped = json.dumps(snapshot, allow_nan=True)
    assert "NaN" in dumped or "Infinity" in dumped, "non-finite value was silently dropped by the snapshot"
    rejection = check_task_capabilities(snapshot, model_structure=MODEL_STRUCTURE)
    assert rejection is not None and rejection.code == "UNSUPPORTED_BY_ENGINE"


def test_gate_backstop_rejects_non_finite_in_any_component() -> None:
    snapshot = task_revision_snapshot(_task(rewards=[_plain("c", "constant_reward", {"value": 1.0})]))
    snapshot["rewards"][0]["params"] = {"value": 1.0, "unknown_but_nested": {"deep": [1.0, float("nan")]}}
    rejection = check_task_capabilities(snapshot, model_structure=MODEL_STRUCTURE)
    assert rejection is not None and "finite" in rejection.message


def _project_id(client: Any) -> str:
    from orbit_backend.db.engine import session_scope
    from orbit_backend.db.repository import Repository
    from orbit_backend.domain import Project

    with session_scope(client.app.state.session_factory) as session:
        return Repository(session, Project).add(Project(name="finite")).id


def _nan_body(name: str = "nan-task") -> str:
    return (
        '{"name": "%s", "control_dt": 0.02, "decimation": 4, "rewards": [{"name": "o", '
        '"component_type": "orientation_progress", "params": {"active_below_upright": NaN}, "weight": 1.0}]}'
        % name
    )


def test_api_rejects_non_finite_params_at_ingestion(client: Any) -> None:
    project_id = _project_id(client)
    headers = {"content-type": "application/json"}
    response = client.post(f"/api/v1/projects/{project_id}/tasks", content=_nan_body(), headers=headers)
    assert response.status_code == 422, response.text
    assert "finite" in json.dumps(response.json())
    ok = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={"name": "fine", "control_dt": 0.02, "decimation": 4, "rewards": [
            {"name": "o", "component_type": "orientation_progress", "params": {"active_below_upright": 0.5}, "weight": 1.0}
        ]},
    )
    assert ok.status_code == 201, ok.text
    task = ok.json()
    bad_revision = (
        '{"parent_revision_id": "%s", "rewards": [{"name": "o", "component_type": "orientation_progress", '
        '"params": {"max_delta": Infinity}, "weight": 1.0}]}' % task["revision_id"]
    )
    response = client.post(f"/api/v1/tasks/{task['task_id']}/revisions", content=bad_revision, headers=headers)
    assert response.status_code == 422, response.text


def test_service_rejects_non_finite_in_observation_contract_fields() -> None:
    from orbit_backend.tasks.finite import NonFiniteParamError, reject_non_finite_components

    field = TaskComponentRef(name="q", component_type="joint_pos", params={"joint_names": ["hip"], "scale": float("inf")})
    with pytest.raises(NonFiniteParamError, match="finite"):
        reject_non_finite_components({"observation_contracts[0].fields": [field]})
    reject_non_finite_components({"x": [TaskComponentRef(name="a", component_type="joint_pos", params={"scale": 1.0})]})


# ------------------------------------------------------------- fixed base (item 5, backend side)


def _fixed_structure() -> dict[str, Any]:
    return {**MODEL_STRUCTURE, "joints": [{"name": "hip", "type": "hinge"}, {"name": "knee", "type": "hinge"}]}


@pytest.mark.parametrize(
    "event",
    [
        _component("poses", "reset_pose_mixture", {"modes": [{"name": "up", "weight": 1.0}]}),
        _component("shove", "push_root_velocity", {"interval_range_s": [1, 2], "velocity_range": {"x": [0, 1]}}),
    ],
    ids=["mixture", "push"],
)
def test_fixed_base_model_is_rejected_by_validator_and_gate(event: TaskComponentRef) -> None:
    task = _task(events=[event])
    assert _errors(task) == []
    result = validate_task_against_model(task, _fixed_structure())
    codes = [item.code for item in result.diagnostics if item.level == "ERROR"]
    assert codes == ["fixed_base_unsupported"]
    snapshot = task_revision_snapshot(task)
    assert check_task_capabilities(snapshot, model_structure=MODEL_STRUCTURE) is None
    rejection = check_task_capabilities(snapshot, model_structure=_fixed_structure())
    assert rejection is not None and "floating-base" in rejection.message
    assert check_task_capabilities(snapshot) is None  # without structure the engine decides


# ---------------------------------------------------- legacy payload / hash unchanged (item 4)


def test_snapshot_of_legacy_task_is_identical_to_json_dump() -> None:
    task = _task(
        rewards=[_plain("alive", "constant_reward", {"value": 1.0})],
        events=[_plain("root", "reset_root_state", {"body_name": "base"})],
    )
    snapshot = task_revision_snapshot(task)
    for section in ("rewards", "events", "commands", "observations", "actions", "curriculum"):
        assert snapshot[section] == [item.model_dump(mode="json") for item in getattr(task, section)]
    assert json.loads(json.dumps(snapshot)) == snapshot


# ----------------------------------------- exactly one free joint (item 2, backend side)


def _structure_with_free(count: int, *, prop: bool = False) -> dict[str, Any]:
    joints = [{"name": "hip", "type": "hinge"}, {"name": "knee", "type": "hinge"}]
    joints += [{"name": f"free{i}", "type": "free"} for i in range(count)]
    return {**MODEL_STRUCTURE, "joints": joints}


@pytest.mark.parametrize("ctype", ["reset_pose_mixture", "push_root_velocity"])
def test_root_events_require_exactly_one_free_joint(ctype: str) -> None:
    params = (
        {"modes": [{"name": "up", "weight": 1.0}]}
        if ctype == "reset_pose_mixture"
        else {"interval_range_s": [1, 2], "velocity_range": {"x": [0, 1]}}
    )
    task = _task(events=[_component("e", ctype, params)])
    snapshot = task_revision_snapshot(task)
    expectations = {
        0: ("fixed_base_unsupported", "floating-base"),
        1: (None, None),
        2: ("multi_free_joint_unsupported", "exactly one free joint"),
        3: ("multi_free_joint_unsupported", "exactly one free joint"),
    }
    for count, (code, fragment) in expectations.items():
        structure = _structure_with_free(count)
        codes = [d.code for d in validate_task_against_model(task, structure).diagnostics if d.level == "ERROR"]
        rejection = check_task_capabilities(snapshot, model_structure=structure)
        if code is None:
            assert codes == [] and rejection is None, (count, codes, rejection)
        else:
            assert codes == [code], (count, codes)
            assert rejection is not None and fragment in rejection.message, (count, rejection)


def test_free_prop_next_to_fixed_base_robot_counts_as_a_second_free_joint() -> None:
    """A fixed-base robot plus a free prop body has one free joint, which is NOT the robot root.

    The backend structure has no joint parentage, so that case is only detected by the engine; a robot
    with its own free joint plus a free prop (two free joints) is rejected here.
    """
    task = _task(events=[_mixture()])
    assert [
        d.code for d in validate_task_against_model(task, _structure_with_free(2)).diagnostics if d.level == "ERROR"
    ] == ["multi_free_joint_unsupported"]


def test_free_joint_rule_does_not_apply_to_other_components() -> None:
    task = _task(rewards=[_component("up", "orientation_progress", {})])
    assert _errors(task) == []
    codes = [d.code for d in validate_task_against_model(task, _fixed_structure()).diagnostics if d.level == "ERROR"]
    assert codes == []
    assert check_task_capabilities(task_revision_snapshot(task), model_structure=_fixed_structure()) is None


# ------------------------------------- huge ints never crash the control plane (item 3, 7)

_HUGE = 10**400


def test_every_component_param_and_algorithm_hyperparameter_survives_huge_ints() -> None:
    from orbit_backend.training.capabilities import check_algorithm_profile

    for ctype, component in BUILTIN_COMPONENTS.items():
        for key in component.params_schema:
            for value in (_HUGE, [_HUGE, _HUGE], {"x": [_HUGE, _HUGE], "hip": _HUGE}):
                section = component.section
                try:
                    task = TaskRevision(
                        task_id="tsk_" + "0" * 26,
                        revision_number=1,
                        control_dt=0.02,
                        decimation=4,
                        content_sha256=SHA,
                        **{
                            section: [
                                TaskComponentRef(
                                    name="c",
                                    component_type=ctype,
                                    params={key: value},
                                    weight=1.0 if section == "rewards" else None,
                                )
                            ]
                        },
                    )
                except ValueError:
                    continue
                validate_task_against_model(task, MODEL_STRUCTURE)
                rejection = check_task_capabilities(task_revision_snapshot(task), model_structure=MODEL_STRUCTURE)
                assert rejection is not None, (ctype, key)
    for algorithm in ("rsl_rl_ppo", "distillation"):
        for key in ("clip_param", "learning_rate", "gamma", "entropy_coef", "distill_coef", "bc_coef"):
            check_algorithm_profile({"id": "x", "algorithm": algorithm, "hyperparameters": {key: _HUGE}})


def test_huge_int_clip_is_rejected_at_ingestion_and_in_validation(client: Any) -> None:
    project_id = _project_id(client)
    body = {
        "name": "huge-clip",
        "control_dt": 0.02,
        "decimation": 4,
        "actions": [
            {
                "name": "a",
                "component_type": "joint_position",
                "params": {"actuator_names": ["a_hip"], "clip": _HUGE},
            }
        ],
    }
    response = client.post(f"/api/v1/projects/{project_id}/tasks", content=json.dumps(body), headers={"content-type": "application/json"})
    assert response.status_code == 422, response.text
    assert "bits" in response.text or "finite" in response.text
    # the validator itself is also crash-free for stored legacy data
    task = _task()
    task = task.model_copy(
        update={"actions": [_plain("a", "joint_position", {"actuator_names": ["a_hip"], "clip": _HUGE})]}
    )
    assert any(d.level == "ERROR" for d in validate_task_against_model(task, MODEL_STRUCTURE).diagnostics)
    from orbit_backend.tasks.action_clip import ActionClipError, parse_action_clip

    for bad in (_HUGE, [-_HUGE, _HUGE], {"hip": [0, _HUGE]}):
        with pytest.raises(ActionClipError):
            parse_action_clip(bad)


def test_first_non_finite_reports_huge_ints_and_over_deep_nesting() -> None:
    from orbit_backend.tasks.finite import NonFiniteParamError, first_non_finite, reject_non_finite_components

    assert first_non_finite({"a": [1, 2.5, {"b": 10**300}]}) is None
    found = first_non_finite({"a": [{"b": _HUGE}]})
    assert found is not None and found[0] == "a[0].b"
    deep: Any = 1.0
    for _ in range(40):
        deep = {"k": deep}
    found = first_non_finite(deep)
    assert found is not None and "deep" in found[1]
    shallow: Any = 1.0
    for _ in range(10):
        shallow = [shallow]
    assert first_non_finite(shallow) is None
    with pytest.raises(NonFiniteParamError, match="nesting too deep"):
        reject_non_finite_components({"rewards": [_plain("c", "constant_reward", {"value": deep})]})
    snapshot = task_revision_snapshot(_task(rewards=[_plain("c", "action_rate_l2", {})]))
    snapshot["rewards"][0]["params"] = {"unchecked_option": deep}
    rejection = check_task_capabilities(snapshot, model_structure=MODEL_STRUCTURE)
    assert rejection is not None and "nesting too deep" in rejection.message


def test_velocity_caps_and_rate_rule_are_in_the_shared_rules() -> None:
    from orbit_backend.tasks import recovery_params as rp

    assert (rp.MAX_RESET_VELOCITY, rp.MAX_PUSH_VELOCITY, rp.MAX_PUSH_RATE, rp.MAX_VELOCITY_SCALE) == (
        10.0,
        3.0,
        20.0,
        1.0,
    )
