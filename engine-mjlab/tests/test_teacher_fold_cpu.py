"""CPU-only tests for ORW-67 teacher-fold warm start planning (no torch)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from test_smoke_spec import _write_spec

from orbit_engine_mjlab.distillation_config import (
    student_ppo_algorithm,
    validate_distillation_config,
)
from orbit_engine_mjlab.smoke_spec import SpecRejected, load_smoke_spec
from orbit_engine_mjlab import warm_start as warm_start_module
from orbit_engine_mjlab.warm_start import (
    check_teacher_input_transforms,
    plan_teacher_fold,
    warm_start_normalization_eps,
)

# HD1910 shapes: 6 shared fields = 51 dims, teacher adds aux_cmd_a (4) + aux_cmd_b (6) = 61.
SHARED_FIELDS = [
    ("base_ang_vel", 3, "base_ang_vel", {}),
    ("projected_gravity", 3, "projected_gravity", {}),
    ("joint_pos", 14, "joint_pos", {"joint_names": [f"joint_{i}" for i in range(14)]}),
    ("joint_vel", 14, "joint_vel", {"joint_names": [f"joint_{i}" for i in range(14)]}),
    ("last_action", 14, "last_action", {}),
    ("velocity_commands", 3, "velocity_commands", {}),
]
AUX_FIELDS = [
    ("aux_cmd_a", 4, "vector_commands", {"command_name": "aux_cmd_a"}),
    ("aux_cmd_b", 6, "vector_commands", {"command_name": "aux_cmd_b"}),
]


def _field(name: str, width: int, component_type: str, params: dict[str, Any]) -> dict[str, Any]:
    del width
    return {"name": name, "component_type": component_type, "params": dict(params)}


def _contract(
    contract_id: str,
    role: str,
    policy_id: str,
    fields: list[dict[str, Any]],
    dimension: int,
    normalization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    names = [field["name"] for field in fields]
    return {
        "contract_id": contract_id,
        "role": role,
        "policy_id": policy_id,
        "fields": fields,
        "source": "robot_state",
        "timestep": "control_step",
        "units": {name: "1" for name in names},
        "frames": {name: "body" for name in names},
        "normalization": normalization
        or {"mode": "none", "mean": [], "std": [], "count": 0},
        "declared_dimension": dimension,
    }


def default_teacher_normalization(dimension: int = 61) -> dict[str, Any]:
    return {
        "mode": "independent",
        "mean": [round(index * 0.01 - 0.3, 4) for index in range(dimension)],
        "std": [round(0.5 + (index % 7) * 0.1, 4) for index in range(dimension)],
        "count": 1000,
    }


def make_case(**overrides: Any) -> dict[str, Any]:
    student_specs = overrides.pop("student_fields", SHARED_FIELDS)
    teacher_specs = overrides.pop("teacher_fields", SHARED_FIELDS + AUX_FIELDS)
    student_normalization = overrides.pop(
        "student_normalization", {"mode": "none", "mean": [], "std": [], "count": 0}
    )
    teacher_normalization = overrides.pop("teacher_normalization", default_teacher_normalization())
    commands = overrides.pop(
        "commands",
        [
            {
                "name": "aux_cmd_a",
                "component_type": "uniform_vector",
                "params": {"dimension": 4, "low": [0, 0, 0, 0], "high": [0, 0, 0, 0]},
            },
            {
                "name": "aux_cmd_b",
                "component_type": "uniform_vector",
                "params": {"dimension": 6, "low": [0] * 6, "high": [0] * 6},
            },
        ],
    )
    mapping_source = overrides.pop("mapping_source", "teacher")
    mapping_override = overrides.pop("observation_mapping", "default")
    student_fields = [_field(*spec) for spec in student_specs]
    teacher_fields = [_field(*spec) for spec in teacher_specs]
    student_dim = sum(spec[1] for spec in student_specs)
    teacher_dim = sum(spec[1] for spec in teacher_specs)
    student_contract = _contract(
        "student",
        "student",
        "student",
        student_fields,
        student_dim,
        student_normalization,
    )
    teacher_contract = _contract(
        "walk_teacher",
        "teacher",
        "walk_teacher",
        teacher_fields,
        teacher_dim,
        teacher_normalization,
    )
    shared_names = [spec[0] for spec in student_specs]
    if mapping_source == "teacher":
        field_map = [{"source_field": name, "target_field": name} for name in shared_names]
        source_id, target_id = "walk_teacher", "student"
    else:
        field_map = [{"source_field": name, "target_field": name} for name in shared_names]
        source_id, target_id = "student", "walk_teacher"
    mapping: dict[str, Any] = {
        "mapping_id": "map_walk_to_student",
        "source_contract_id": source_id,
        "target_contract_id": target_id,
        "source": "robot_state",
        "timestep": "control_step",
        "unit": "per_field",
        "frame": "per_field",
        "field_map": field_map,
        "normalization": "independent",
        "missing": "reject",
    }
    if mapping_override != "default":
        if mapping_override is None:
            mapping = None
        else:
            mapping = mapping_override(mapping)
    case = {
        "student_contract": student_contract,
        "teacher_contract": teacher_contract,
        "student_layout": [(spec[0], spec[1]) for spec in student_specs],
        "teacher_layout": [(spec[0], spec[1]) for spec in teacher_specs],
        "observation_mapping": mapping,
        "teacher_normalization": teacher_normalization,
        "task_revision": {
            "commands": commands,
            "observation_contracts": [student_contract, teacher_contract],
            "observation_mappings": [mapping] if mapping is not None else [],
        },
    }
    case.update(overrides)
    return case


def plan_kwargs(case: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "student_contract": case["student_contract"],
        "teacher_contract": case["teacher_contract"],
        "student_layout": case["student_layout"],
        "teacher_layout": case["teacher_layout"],
        "observation_mapping": case["observation_mapping"],
        "task_revision": case["task_revision"],
        "teacher_normalization": case["teacher_normalization"],
        "has_internal_normalizer": False,
        "student_obs_normalization": False,
    }
    kwargs.update(overrides)
    return kwargs


def test_plan_maps_shared_fields_and_drops_aux_columns() -> None:
    case = make_case()
    plan = plan_teacher_fold(**plan_kwargs(case))
    assert plan["teacher_dim"] == 61
    assert plan["student_dim"] == 51
    assert plan["copied_teacher_columns"] == list(range(51))
    assert plan["copied_student_columns"] == list(range(51))
    assert plan["dropped_teacher_columns"] == list(range(51, 61))
    assert [item["field"] for item in plan["dropped_fields"]] == ["aux_cmd_a", "aux_cmd_b"]
    assert plan["dropped_fields"][0]["teacher_offset"] == 51
    assert plan["dropped_fields"][0]["width"] == 4
    assert plan["dropped_fields"][1]["teacher_offset"] == 55
    assert plan["dropped_fields"][1]["width"] == 6
    assert [item["student_field"] for item in plan["copied_fields"]] == [
        "base_ang_vel",
        "projected_gravity",
        "joint_pos",
        "joint_vel",
        "last_action",
        "velocity_commands",
    ]
    assert plan["normalization_mode"] == "independent"
    assert plan["eps"] == 0.0
    assert plan["mean"] == case["teacher_normalization"]["mean"]
    assert plan["denominator"] == case["teacher_normalization"]["std"]


def test_plan_handles_reordered_layouts_and_inverted_mapping() -> None:
    student_order = [
        SHARED_FIELDS[4],
        SHARED_FIELDS[0],
        SHARED_FIELDS[1],
        SHARED_FIELDS[2],
        SHARED_FIELDS[3],
        SHARED_FIELDS[5],
    ]
    teacher_order = [
        AUX_FIELDS[0],
        SHARED_FIELDS[2],
        SHARED_FIELDS[0],
        SHARED_FIELDS[4],
        AUX_FIELDS[1],
        SHARED_FIELDS[1],
        SHARED_FIELDS[3],
        SHARED_FIELDS[5],
    ]
    case = make_case(
        student_fields=student_order,
        teacher_fields=teacher_order,
        mapping_source="student",
    )
    plan = plan_teacher_fold(**plan_kwargs(case))
    assert plan["student_dim"] == 51
    assert plan["teacher_dim"] == 61
    # Student columns follow the student layout order: last_action first (teacher offset 17).
    assert plan["copied_fields"][0] == {
        "student_field": "last_action",
        "teacher_field": "last_action",
        "student_offset": 0,
        "teacher_offset": 21,
        "width": 14,
    }
    assert plan["copied_fields"][1] == {
        "student_field": "base_ang_vel",
        "teacher_field": "base_ang_vel",
        "student_offset": 14,
        "teacher_offset": 18,
        "width": 3,
    }
    copied = plan["copied_teacher_columns"]
    assert len(copied) == 51 and len(set(copied)) == 51
    assert copied[:14] == list(range(21, 35))
    assert copied[14:17] == list(range(18, 21))
    assert copied[17:20] == list(range(41, 44))
    assert copied[20:34] == list(range(4, 18))
    assert copied[34:48] == list(range(44, 58))
    assert copied[48:51] == list(range(58, 61))
    assert plan["dropped_teacher_columns"] == list(range(0, 4)) + list(range(35, 41))


def test_plan_is_identical_whichever_contract_is_the_mapping_source() -> None:
    forward = plan_teacher_fold(**plan_kwargs(make_case(mapping_source="teacher")))
    reverse = plan_teacher_fold(**plan_kwargs(make_case(mapping_source="student")))
    for key in ("copied_fields", "copied_teacher_columns", "dropped_teacher_columns", "dropped_fields"):
        assert forward[key] == reverse[key]


@pytest.mark.parametrize(
    "eps, expected",
    [(None, 0.0), ("absent", 0.0), (0, 0.0), (1e-3, 1e-3)],
)
def test_eps_hook_defaults_to_legacy_and_requires_honoring_loader(
    monkeypatch: pytest.MonkeyPatch, eps: Any, expected: float
) -> None:
    normalization = {"mode": "independent", "mean": [0.0], "std": [1.0]}
    if eps != "absent":
        normalization["eps"] = eps
    assert warm_start_normalization_eps(normalization) == expected
    case = make_case()
    teacher_normalization = dict(case["teacher_normalization"])
    if eps != "absent":
        teacher_normalization["eps"] = eps
    if expected != 0.0:
        # Base loader ignores eps: folding it would be inconsistent.
        with pytest.raises(SpecRejected) as info:
            plan_teacher_fold(**plan_kwargs(case, teacher_normalization=teacher_normalization))
        assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"
        assert info.value.target == "warm_start_teacher.normalization.eps"
        monkeypatch.setattr(warm_start_module, "TEACHER_LOADER_HONORS_EPS", True)
    plan = plan_teacher_fold(**plan_kwargs(case, teacher_normalization=teacher_normalization))
    assert plan["eps"] == expected
    assert plan["denominator"] == [float(std) + expected for std in teacher_normalization["std"]]


def test_nonzero_eps_rejected_on_base_loader_even_with_mode_none() -> None:
    case = make_case(teacher_normalization={"mode": "none", "mean": [], "std": [], "count": 0, "eps": 0.01})
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(case))
    assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"
    assert info.value.target == "warm_start_teacher.normalization.eps"


@pytest.mark.parametrize("bad_eps", [-0.1, float("nan"), float("inf"), True, "0.1"])
def test_invalid_eps_rejected(bad_eps: Any) -> None:
    with pytest.raises(SpecRejected) as info:
        warm_start_normalization_eps({"mode": "independent", "mean": [0.0], "std": [1.0], "eps": bad_eps})
    assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"
    assert info.value.target == "warm_start_teacher.normalization.eps"


def test_teacher_mode_none_folds_identity_and_rejects_internal_normalizer() -> None:
    case = make_case(teacher_normalization={"mode": "none", "mean": [], "std": [], "count": 0})
    plan = plan_teacher_fold(**plan_kwargs(case))
    assert plan["normalization_mode"] == "none"
    assert plan["mean"] == [0.0] * 61
    assert plan["denominator"] == [1.0] * 61
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(case, has_internal_normalizer=True))
    assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"


def test_rejects_active_student_normalization_and_obs_normalization() -> None:
    active = {"mode": "independent", "mean": [0.0] * 51, "std": [1.0] * 51, "count": 10}
    case = make_case(student_normalization=active)
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(case))
    assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"
    assert info.value.target == "observation_contracts.student.normalization.mode"

    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(), student_obs_normalization=True))
    assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"
    assert info.value.target == "algorithm.hyperparameters.obs_normalization"


def test_rejects_missing_and_incomplete_mapping() -> None:
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(observation_mapping=None)))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert info.value.target == "observation_mappings"

    def drop_last(mapping: dict[str, Any]) -> dict[str, Any]:
        changed = deepcopy(mapping)
        changed["field_map"] = changed["field_map"][:-1]
        return changed

    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(observation_mapping=drop_last)))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "velocity_commands" in info.value.message


def test_rejects_field_width_mismatch_and_bad_mapping_shape() -> None:
    def width_clash(mapping: dict[str, Any]) -> dict[str, Any]:
        changed = deepcopy(mapping)
        changed["field_map"][0] = {"source_field": "aux_cmd_a", "target_field": "base_ang_vel"}
        return changed

    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(observation_mapping=width_clash)))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "width mismatch" in info.value.message

    def non_reject_missing(mapping: dict[str, Any]) -> dict[str, Any]:
        changed = deepcopy(mapping)
        changed["missing"] = "zero"
        return changed

    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(observation_mapping=non_reject_missing)))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"

    def wrong_contracts(mapping: dict[str, Any]) -> dict[str, Any]:
        changed = deepcopy(mapping)
        changed["target_contract_id"] = "critic"
        return changed

    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(observation_mapping=wrong_contracts)))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"


def test_rejects_mismatched_field_component_type_and_params() -> None:
    case = make_case()
    wrong_type = deepcopy(case)
    for field in wrong_type["teacher_contract"]["fields"]:
        if field["name"] == "joint_pos":
            field["component_type"] = "joint_vel"
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(wrong_type))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "component_type" in info.value.message

    # Different joint order changes physical meaning even with equal width.
    swapped = deepcopy(case)
    for field in swapped["teacher_contract"]["fields"]:
        if field["name"] == "joint_pos":
            field["params"]["joint_names"] = list(reversed(field["params"]["joint_names"]))
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(swapped))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "incompatible params" in info.value.message

    # Different body_name or scale on a single-body sensor changes meaning.
    for key, value in (("body_name", "other_body"), ("scale", 2.0)):
        changed = deepcopy(case)
        for field in changed["teacher_contract"]["fields"]:
            if field["name"] == "base_ang_vel":
                field["params"][key] = value
        with pytest.raises(SpecRejected) as info:
            plan_teacher_fold(**plan_kwargs(changed))
        assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
        assert "incompatible params" in info.value.message

    # Canonicalization: int vs float and dropped None params are equal.
    equivalent = deepcopy(case)
    for side in ("student_contract", "teacher_contract"):
        for field in equivalent[side]["fields"]:
            if field["name"] == "joint_pos":
                field["params"]["scale"] = 1 if side == "teacher_contract" else 1.0
                if side == "teacher_contract":
                    field["params"]["unused"] = None
    plan_teacher_fold(**plan_kwargs(equivalent))


def test_rejects_mismatched_joint_pos_semantics() -> None:
    case = make_case(student_fields=SHARED_FIELDS, teacher_fields=SHARED_FIELDS + AUX_FIELDS)
    relative_entry = {
        "mode": "relative",
        "relative_to": "default",
        "joint_names": [f"joint_{i}" for i in range(14)],
        "home": {f"joint_{i}": 0.0 for i in range(14)},
    }
    both = deepcopy(case)
    for side in ("student_contract", "teacher_contract"):
        for field in both[side]["fields"]:
            if field["name"] == "joint_pos":
                field["params"]["relative_to"] = "default"
    both["student_contract"]["joint_pos_semantics"] = {"joint_pos": deepcopy(relative_entry)}
    both["teacher_contract"]["joint_pos_semantics"] = {"joint_pos": deepcopy(relative_entry)}
    plan_teacher_fold(**plan_kwargs(both))

    mismatched = deepcopy(both)
    mismatched["teacher_contract"]["joint_pos_semantics"]["joint_pos"]["home"]["joint_0"] = 0.5
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(mismatched))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "semantics" in info.value.message

    absolute_vs_relative = deepcopy(both)
    absolute_vs_relative["teacher_contract"].pop("joint_pos_semantics")
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(absolute_vs_relative))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "semantics" in info.value.message


def test_teacher_input_transforms_on_warm_start_expert() -> None:
    dropped = {"aux_cmd_a", "aux_cmd_b"}
    aux_zero = {
        "expert_id": "walk_teacher",
        "when": {"type": "threshold", "field": "q", "op": "gt", "value": 0.5},
        "fields": ["aux_cmd_a"],
        "op": "zero",
        "stage": "pre_norm",
    }
    active, status = check_teacher_input_transforms(
        {"teacher_input_transforms": [aux_zero]},
        expert_ids={"walk_teacher"},
        dropped_field_names=dropped,
    )
    assert active == [aux_zero]
    assert status == "equivalent_noop_pre_norm_zero_on_dropped_aux"
    assert check_teacher_input_transforms(
        {"teacher_input_transforms": [aux_zero]},
        expert_ids={"recovery_teacher"},
        dropped_field_names=dropped,
    ) == ([], "none")
    assert check_teacher_input_transforms(None, expert_ids={"walk_teacher"}, dropped_field_names=dropped) == (
        [],
        "none",
    )

    for bad in (
        {**aux_zero, "fields": ["joint_pos"]},
        {**aux_zero, "fields": ["aux_cmd_a", "joint_pos"]},
        {**aux_zero, "stage": "post_norm"},
        {**aux_zero, "op": "constant", "value": 0.0},
        {**aux_zero, "fields": []},
    ):
        with pytest.raises(SpecRejected) as info:
            check_teacher_input_transforms(
                {"teacher_input_transforms": [bad]},
                expert_ids={"walk_teacher"},
                dropped_field_names=dropped,
            )
        assert info.value.code == "WARM_START_TRANSFORMS_UNSUPPORTED"
        assert info.value.target == "expert_rule_config.teacher_input_transforms[0]"


def test_rejects_teacher_smaller_than_student() -> None:
    case = make_case()
    shrunk = deepcopy(case)
    # Drop fields from the teacher side so its layout is smaller than the student's.
    shrunk["teacher_layout"] = list(case["teacher_layout"])[:5]
    dropped_names = {name for name, _ in case["teacher_layout"][5:]}
    shrunk["teacher_contract"]["fields"] = [
        field for field in shrunk["teacher_contract"]["fields"] if field["name"] not in dropped_names
    ]
    # Keep mapping targeting student fields only; teacher layout is smaller than student.
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(shrunk))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "smaller than student" in info.value.message


def test_rejects_non_constant_zero_aux_fields() -> None:
    commands = [
        {
            "name": "aux_cmd_a",
            "component_type": "uniform_vector",
            "params": {"dimension": 4, "low": [0, 0, 0, 0], "high": [0.5, 0, 0, 0]},
        },
        {
            "name": "aux_cmd_b",
            "component_type": "uniform_vector",
            "params": {"dimension": 6, "low": [0] * 6, "high": [0] * 6},
        },
    ]
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(commands=commands)))
    assert info.value.code == "WARM_START_AUX_NOT_CONSTANT"
    assert "aux_cmd_a" in info.value.message

    non_vector = SHARED_FIELDS + [
        ("aux_cmd_a", 4, "joint_vel", {"joint_names": [f"joint_{i}" for i in range(4)]}),
        AUX_FIELDS[1],
    ]
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(teacher_fields=non_vector)))
    assert info.value.code == "WARM_START_AUX_NOT_CONSTANT"

    unknown_command = SHARED_FIELDS + [
        ("aux_cmd_a", 4, "vector_commands", {"command_name": "ghost"}),
        AUX_FIELDS[1],
    ]
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(teacher_fields=unknown_command)))
    assert info.value.code == "WARM_START_AUX_NOT_CONSTANT"

    wrong_aux_width = SHARED_FIELDS + [
        ("aux_cmd_a", 5, "vector_commands", {"command_name": "aux_cmd_a"}),
        AUX_FIELDS[1],
    ]
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(make_case(teacher_fields=wrong_aux_width)))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"


def test_rejects_teacher_normalization_dimension_mismatch() -> None:
    case = make_case()
    bad = dict(case["teacher_normalization"])
    bad["mean"] = bad["mean"][:51]
    bad["std"] = bad["std"][:51]
    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(case, teacher_normalization=bad))
    assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"

    with pytest.raises(SpecRejected) as info:
        plan_teacher_fold(**plan_kwargs(case, teacher_normalization=None))
    assert info.value.code in {"WARM_START_TEACHER_INCOMPATIBLE", "WARM_START_NORMALIZATION_UNSUPPORTED"}


def test_warm_start_algorithm_flag_is_opt_in_and_legacy_payload_is_unchanged() -> None:
    base = {"id": "distill", "algorithm": "distillation", "hyperparameters": {"distill_coef": 1.0, "bc_coef": 1.0}}
    resolved = validate_distillation_config(base)
    assert "warm_start" not in resolved["hyperparameters"]
    assert resolved == {
        "id": "distill",
        "algorithm": "distillation",
        "hyperparameters": {"distill_coef": 1.0, "bc_coef": 1.0},
    }

    with_flag = deepcopy(base)
    with_flag["hyperparameters"]["warm_start"] = "teacher_fold"
    resolved_flag = validate_distillation_config(with_flag)
    assert resolved_flag["hyperparameters"]["warm_start"] == "teacher_fold"
    assert "warm_start" not in student_ppo_algorithm(resolved_flag)["hyperparameters"]

    for bad in ("copy", "teacher_fold ", None, 1, True):
        payload = deepcopy(base)
        payload["hyperparameters"]["warm_start"] = bad
        with pytest.raises(SpecRejected) as info:
            validate_distillation_config(payload)
        assert info.value.code == "UNSUPPORTED_BY_ENGINE"
        assert info.value.target == "algorithm.hyperparameters.warm_start"


def test_smoke_spec_requires_warm_start_teacher_for_teacher_fold(tmp_path) -> None:
    algorithm = {
        "id": "d",
        "algorithm": "distillation",
        "hyperparameters": {"distill_coef": 1.0, "bc_coef": 1.0, "warm_start": "teacher_fold"},
    }
    teacher = {"policy_artifact_id": "par_x", "file_hash": "a" * 64, "checkpoint_path": "/tmp/x.pt"}
    sub_a = tmp_path / "a"
    sub_a.mkdir()
    with pytest.raises(SpecRejected) as info:
        load_smoke_spec(_write_spec(sub_a, algorithm=algorithm))
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert info.value.target == "warm_start_teacher"

    sub_b = tmp_path / "b"
    sub_b.mkdir()
    spec = load_smoke_spec(
        _write_spec(sub_b, algorithm=algorithm, load_mode="warm_start", warm_start_teacher=teacher)
    )
    assert spec.algorithm["hyperparameters"]["warm_start"] == "teacher_fold"
