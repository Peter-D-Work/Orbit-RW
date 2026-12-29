"""ORW-80 observation rules: shared boundary table and the pinned teacher-run values (CPU only)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from orbit_engine_mjlab import observation_params
from orbit_engine_mjlab.dr_params import nominal_evaluation_task
from orbit_engine_mjlab.export_policy import _task_contract
from orbit_engine_mjlab.observation_contracts import validate_observation_bundle
from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import parse_scene_randomization

_REPO = Path(__file__).resolve().parents[2]
_JOINTS = [f"j{index}" for index in range(14)]
_FIXTURE = json.loads(
    (_REPO / "backend/tests/fixtures/observation_param_cases.json")
    .read_text()
    .replace('"$JOINTS"', json.dumps(_JOINTS))
)


@pytest.mark.parametrize("case", _FIXTURE["cases"], ids=lambda c: c["id"])
def test_shared_cases(case) -> None:
    problem = observation_params.check_observation_contracts(case["contracts"], sensors=case["sensors"])
    assert (problem is None) == case["valid"], problem


def test_backend_copy_is_identical() -> None:
    backend = _REPO / "backend/src/orbit_backend/tasks/observation_params.py"
    assert backend.read_text() == Path(observation_params.__file__).read_text()


def test_fixture_pins_the_effective_teacher_runs() -> None:
    # params/env.yaml observations of microduck_hd1910_velocity and _standup_v2.
    teacher = _FIXTURE["teacher"]
    lag01 = {"min_lag": 0, "max_lag": 1, "update_period": 64, "per_env": True, "hold_prob": 0.0}
    actor = [
        (f["name"], f["params"].get("noise"), f["params"].get("delay")) for f in teacher["actor"]
    ]
    assert actor == [
        ("base_ang_vel", [-0.03, 0.03], lag01),
        ("projected_gravity", [-0.01, 0.01], lag01),
        ("joint_pos", [-0.001, 0.001], None),
        ("joint_vel", [-0.25, 0.25], {"min_lag": 1, "max_lag": 1}),
        ("actions", None, None),
        ("command", None, None),
        ("head_command", None, None),
        ("body_command", None, None),
    ]
    assert observation_params.IMU_DEFAULT_MAX_MISALIGNMENT_DEG == 6.0
    velocity = [f["name"] for f in teacher["velocity_critic"]]
    assert velocity == [
        "base_lin_vel", "base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "command",
        "foot_height", "foot_air_time", "foot_contact", "foot_contact_forces", "head_command", "body_command",
    ]
    assert [f["name"] for f in teacher["standup_critic"]] == [n for n in velocity if n != "foot_height"]
    critics = teacher["velocity_critic"] + teacher["standup_critic"]
    assert not any({"noise", "delay", "biased"} & set(f["params"]) for f in critics)


def _mapping(source: str, field: str) -> dict:
    return {
        "mapping_id": f"{source}_to_student",
        "source_contract_id": source,
        "target_contract_id": "student",
        "source": "robot_state",
        "unit": "per_field",
        "frame": "per_field",
        "timestep": "control_step",
        "missing": "reject",
        "field_map": [{"source_field": field, "target_field": field}],
    }


def _task(randomization: dict | None = None) -> dict:
    teacher = _FIXTURE["teacher"]

    def contract(contract_id: str, role: str, fields: list) -> dict:
        names = [f["name"] for f in fields]
        return {
            "contract_id": contract_id,
            "role": role,
            "policy_id": contract_id,
            "fields": copy.deepcopy(fields),
            "source": "robot_state",
            "timestep": "control_step",
            "units": {n: "1" for n in names},
            "frames": {n: "body" for n in names},
        }

    return {
        "commands": [
            {"name": name, "component_type": "uniform_vector", "params": {"dimension": dim}}
            for name, dim in (("head_pose", 4), ("body_pose", 6))
        ],
        "observations": [],
        "observation_contracts": [
            contract("student", "student", teacher["actor"]),
            contract("critic", "critic", teacher["velocity_critic"]),
            contract("walk", "teacher", teacher["actor"]),
        ],
        "observation_mappings": [_mapping("critic", "joint_vel"), _mapping("walk", "joint_vel")],
        "scene": {
            "sensors": _FIXTURE["sensors"],
            "randomization": randomization,
            "robot_init": {"joint_positions": {name: 0.0 for name in _JOINTS}},
        },
    }


def test_bundle_rejects_critic_noise() -> None:
    task = _task()
    task["observation_contracts"][1]["fields"][0]["params"]["noise"] = [-0.2, 0.2]
    with pytest.raises(SpecRejected, match="student and teacher"):
        validate_observation_bundle(task)


def _student(task: dict) -> dict:
    return {f["name"]: f for f in task["observation_contracts"][0]["fields"]}


@pytest.mark.parametrize("randomization", [None, {}, {"domain_randomization": True}])
def test_evaluation_observations_are_clean_by_default(randomization) -> None:
    task = _task(randomization)
    original = json.dumps(task)
    fields = _student(nominal_evaluation_task(task))
    assert json.dumps(task) == original
    for field in fields.values():
        assert "noise" not in field["params"]
    # Encoder bias stays with the ORW-83 ``domain_randomization`` flag.
    assert fields["joint_pos"]["params"]["biased"] is True
    # A random lag collapses to zero; the constant joint velocity lag is sensor latency.
    assert "delay" not in fields["base_ang_vel"]["params"]
    assert fields["joint_vel"]["params"]["delay"] == {"min_lag": 1, "max_lag": 1}
    assert fields["base_ang_vel"]["params"]["max_misalignment_deg"] == 0.0
    assert fields["base_ang_vel"]["component_type"] == "imu_ang_vel"


def test_evaluation_opt_in_and_legacy_tasks_are_untouched() -> None:
    opted_in = _task({"observation_corruption": True})
    assert nominal_evaluation_task(opted_in) == opted_in
    legacy = {"observations": [{"name": "v", "component_type": "joint_vel", "params": {}}], "scene": {}}
    assert nominal_evaluation_task(legacy) == legacy


def test_teacher_reads_the_student_tensor_only_when_opted_in() -> None:
    teacher = _FIXTURE["teacher"]
    student, critic = teacher["actor"], teacher["velocity_critic"]
    on = {"scene": {"randomization": {"teacher_observation_corruption": True}}}
    # A teacher contract declared without the corruption params still matches.
    plain = [observation_params.export_field(f) for f in student]
    assert observation_params.teacher_reads_student_group(on, plain, student)
    assert not observation_params.teacher_reads_student_group({"scene": {}}, plain, student)
    assert not observation_params.teacher_reads_student_group(on, critic, student)
    assert not observation_params.teacher_reads_student_group(on, plain[::-1], student)


def test_scene_flags_must_be_booleans() -> None:
    for flag in observation_params.CORRUPTION_FLAGS:
        parse_scene_randomization({"randomization": {flag: True}})
        with pytest.raises(SpecRejected):
            parse_scene_randomization({"randomization": {flag: 1}})


def test_export_contract_has_no_privileged_or_training_only_terms() -> None:
    contract = _task_contract(_task())
    assert [c["contract_id"] for c in contract["observation_contracts"]] == ["student", "walk"]
    assert [m["source_contract_id"] for m in contract["observation_mappings"]] == ["walk"]
    names = [f["name"] for f in contract["observations"]]
    assert names == [f["name"] for f in _FIXTURE["teacher"]["actor"]]
    text = json.dumps([contract[k] for k in ("observations", "observation_input", "observation_contracts")])
    for word in ("noise", "delay", "max_misalignment_deg", "foot_", "base_lin_vel"):
        assert word not in text


def test_warm_start_ignores_training_only_params_and_imu_types() -> None:
    from orbit_engine_mjlab.warm_start import _check_artifact_field_params

    noisy = {"fields": _FIXTURE["teacher"]["actor"]}
    plain = {
        "fields": [
            {
                **observation_params.export_field(field),
                "component_type": observation_params.semantic_type(field["component_type"]),
            }
            for field in noisy["fields"]
        ]
    }
    _check_artifact_field_params(plain, noisy)


def test_privileged_fields_read_true_state() -> None:
    # Finding: an implicit critic must not inherit the actor's encoder bias or constant delay.
    fields = observation_params.privileged_fields(_FIXTURE["teacher"]["actor"])
    for field in fields:
        assert not {"noise", "delay", "biased"} & set(field["params"])
        if field["component_type"] in observation_params.IMU_COMPONENTS:
            assert field["params"]["max_misalignment_deg"] == 0.0
    clean = _FIXTURE["teacher"]["velocity_critic"]
    assert observation_params.privileged_fields(clean) == clean


def test_clean_teacher_keeps_explicit_bias() -> None:
    fields = {f["name"]: f for f in observation_params.nominal_fields(_FIXTURE["teacher"]["actor"])}
    assert fields["joint_pos"]["params"]["biased"] is True
    assert "noise" not in fields["joint_pos"]["params"]


def test_manifest_observation_contract_has_no_training_only_params() -> None:
    from orbit_engine_mjlab.export_policy import _export_manifest

    task = _task()
    # Absolute joint_pos, so that no live env is needed.
    for contract in task["observation_contracts"]:
        for field in contract["fields"]:
            field["params"].pop("relative_to", None)
    manifest = _export_manifest(
        None, task_revision=task, raw={}, checkpoint_sha256="0", observation_dim=61, action_dim=14,
        action_clip={}, files={}, consistency={},
    )
    text = json.dumps([manifest["observation_contract"], manifest["task_revision"]["observation_contracts"]])
    assert manifest["observation_contract"]["fields"]
    for word in ('"noise"', '"delay"', '"max_misalignment_deg"'):
        assert word not in text


def test_eval_contract_has_no_training_only_params() -> None:
    from types import SimpleNamespace

    from orbit_engine_mjlab.evaluate import _resolve_eval_contract

    for raw in ({}, {"observation_contract": _task()["observation_contracts"][0]}):
        _, contract, _ = _resolve_eval_contract(SimpleNamespace(task_revision=_task()), raw)
        assert not any(set(observation_params.TRAINING_ONLY_PARAMS) & set(f["params"]) for f in contract["fields"])


def _field(ctype: str, **params) -> dict:
    return {"name": "x", "component_type": ctype, "params": {"joint_names": ["j"], **params}}


# (teacher field, student field, accepted). The first block is the HD1910 case.
_WARM_PAIRS = [
    (_field("joint_vel"), _field("joint_vel", noise=[-0.25, 0.25], delay={"min_lag": 1, "max_lag": 1}), True),
    (_field("base_ang_vel"), _field("imu_ang_vel", noise=[-0.03, 0.03], delay={"max_lag": 1},
                                    max_misalignment_deg=6.0), True),
    (_field("joint_pos"), _field("joint_pos", biased=True, noise=[-0.001, 0.001]), True),
    (_field("imu_ang_vel", delay={"max_lag": 1}), _field("imu_ang_vel", delay={"max_lag": 1},
                                                         noise=[-0.03, 0.03]), True),
    (_field("joint_vel", delay={"min_lag": 1, "max_lag": 1}), _field("joint_vel"), False),
    (_field("joint_vel", delay={"min_lag": 1, "max_lag": 1}),
     _field("joint_vel", delay={"min_lag": 3, "max_lag": 3}), False),
    (_field("imu_ang_vel", max_misalignment_deg=6.0), _field("base_ang_vel"), False),
    (_field("imu_ang_vel", max_misalignment_deg=6.0), _field("imu_ang_vel", max_misalignment_deg=30.0), False),
    (_field("joint_pos", biased=True), _field("joint_pos"), False),
]


@pytest.mark.parametrize("teacher,student,accepted", _WARM_PAIRS)
def test_warm_start_sensor_error_rule(teacher, student, accepted) -> None:
    from orbit_engine_mjlab.warm_start import _check_artifact_field_params, _check_mapped_field_semantics

    def contract(field: dict) -> dict:
        return {"fields": [field]}

    def mapped() -> None:
        _check_mapped_field_semantics(
            student_contract=contract(student), teacher_contract=contract(teacher),
            student_field="x", teacher_field="x", target="t",
        )

    for check in (mapped, lambda: _check_artifact_field_params(contract(teacher), contract(student))):
        if accepted:
            check()
        else:
            with pytest.raises(SpecRejected) as info:
                check()
            assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
