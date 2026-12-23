"""CPU-only tests for uniform_vector and vector_commands engine translation checks (PET-143)."""

from __future__ import annotations

import pytest

from orbit_engine_mjlab.observation_contracts import (
    migrate_legacy_observation_contracts,
    validate_observation_bundle,
)
from orbit_engine_mjlab.smoke_spec import BUILTIN_COMPONENT_TYPES, SpecRejected
from orbit_engine_mjlab.translate_checks import (
    UniformVectorCommandParams,
    parse_uniform_vector_params,
    resolve_vector_command_name,
)


def test_builtin_types_include_uniform_vector_and_vector_commands() -> None:
    assert "uniform_vector" in BUILTIN_COMPONENT_TYPES
    assert "vector_commands" in BUILTIN_COMPONENT_TYPES


def test_parse_uniform_vector_params_valid_cases() -> None:
    defaulted = parse_uniform_vector_params({"dimension": 4})
    assert defaulted == UniformVectorCommandParams(
        dimension=4,
        low=(0.0, 0.0, 0.0, 0.0),
        high=(0.0, 0.0, 0.0, 0.0),
        resampling_time_range=(10.0, 10.0),
    )

    explicit = parse_uniform_vector_params(
        {
            "dimension": 3,
            "low": [-1.0, 0.0, 2.5],
            "high": [1.0, 0.0, 5.0],
            "resampling_time_range": [1.5, 4.0],
        },
        field_prefix="commands.aux_cmd",
    )
    assert explicit == UniformVectorCommandParams(
        dimension=3,
        low=(-1.0, 0.0, 2.5),
        high=(1.0, 0.0, 5.0),
        resampling_time_range=(1.5, 4.0),
    )

    with_nones = parse_uniform_vector_params(
        {"dimension": 2, "low": None, "high": [1.0, 2.0], "resampling_time_range": None}
    )
    assert with_nones == UniformVectorCommandParams(
        dimension=2,
        low=(0.0, 0.0),
        high=(1.0, 2.0),
        resampling_time_range=(10.0, 10.0),
    )


@pytest.mark.parametrize(
    ("bad_params", "target_suffix"),
    [
        ({}, ".dimension"),
        ({"dimension": 0}, ".dimension"),
        ({"dimension": -1}, ".dimension"),
        ({"dimension": 65}, ".dimension"),
        ({"dimension": True}, ".dimension"),
        ({"dimension": 3.5}, ".dimension"),
        ({"dimension": 3, "low": [0.0, 0.0]}, ".low"),
        ({"dimension": 3, "high": [1.0]}, ".high"),
        ({"dimension": 2, "low": [float("nan"), 0.0]}, ".low"),
        ({"dimension": 2, "high": [0.0, float("inf")]}, ".high"),
        ({"dimension": 2, "low": [1.0, 0.0], "high": [0.5, 1.0]}, ".high"),
        ({"dimension": 2, "low": [0.5, 0.0]}, ".low"),
        ({"dimension": 2, "high": [-0.5, 0.0]}, ".high"),
        ({"dimension": 2, "resampling_time_range": [1.0]}, ".resampling_time_range"),
        ({"dimension": 2, "resampling_time_range": [0.0, 1.0]}, ".resampling_time_range"),
        ({"dimension": 2, "resampling_time_range": [-2.0, 1.0]}, ".resampling_time_range"),
        ({"dimension": 2, "resampling_time_range": [5.0, 1.0]}, ".resampling_time_range"),
    ],
)
def test_parse_uniform_vector_params_rejects_invalid(
    bad_params: dict[str, object],
    target_suffix: str,
) -> None:
    with pytest.raises(SpecRejected) as excinfo:
        parse_uniform_vector_params(bad_params, field_prefix="commands.aux")
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target is not None
    assert excinfo.value.target.endswith(target_suffix)


def test_resolve_vector_command_name_checks_type_and_existence() -> None:
    cmd_types = {"velocity": "uniform_velocity", "aux_a": "uniform_vector"}
    assert resolve_vector_command_name({"command_name": "aux_a"}, command_types=cmd_types) == "aux_a"

    for bad_params in (
        {},
        {"command_name": ""},
        {"command_name": "unknown"},
        {"command_name": "velocity"},
    ):
        with pytest.raises(SpecRejected) as excinfo:
            resolve_vector_command_name(bad_params, command_types=cmd_types)
        assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
        assert excinfo.value.target == "vector_commands.command_name"


def test_observation_contracts_defaults_and_mapping_dim_check() -> None:
    migrated = migrate_legacy_observation_contracts(
        {
            "observations": [
                {
                    "name": "aux_obs",
                    "component_type": "vector_commands",
                    "params": {"command_name": "aux_cmd"},
                }
            ]
        }
    )
    student = next(item for item in migrated if item["role"] == "student")
    assert student["units"]["aux_obs"] == "1"
    assert student["frames"]["aux_obs"] == "command"

    task_bad_ref = {
        "commands": [{"name": "velocity", "component_type": "uniform_velocity", "params": {}}],
        "observations": [
            {
                "name": "aux_obs",
                "component_type": "vector_commands",
                "params": {"command_name": "velocity"},
            }
        ],
    }
    with pytest.raises(SpecRejected) as exc_ref:
        validate_observation_bundle(task_bad_ref)
    assert exc_ref.value.code == "UNSUPPORTED_BY_ENGINE"

    task_dim_mismatch = {
        "commands": [
            {"name": "aux_4", "component_type": "uniform_vector", "params": {"dimension": 4}},
            {"name": "aux_6", "component_type": "uniform_vector", "params": {"dimension": 6}},
        ],
        "observation_contracts": [
            {
                "contract_id": "student",
                "role": "student",
                "policy_id": "student",
                "source": "robot_state",
                "timestep": "control_step",
                "fields": [
                    {
                        "name": "vec_a",
                        "component_type": "vector_commands",
                        "params": {"command_name": "aux_4"},
                    }
                ],
                "units": {"vec_a": "1"},
                "frames": {"vec_a": "command"},
            },
            {
                "contract_id": "teacher_a",
                "role": "teacher",
                "policy_id": "teacher_a",
                "source": "robot_state",
                "timestep": "control_step",
                "fields": [
                    {
                        "name": "vec_b",
                        "component_type": "vector_commands",
                        "params": {"command_name": "aux_6"},
                    }
                ],
                "units": {"vec_b": "1"},
                "frames": {"vec_b": "command"},
            },
        ],
        "observation_mappings": [
            {
                "mapping_id": "bad_dim_map",
                "source_contract_id": "teacher_a",
                "target_contract_id": "student",
                "source": "robot_state",
                "timestep": "control_step",
                "unit": "1",
                "frame": "command",
                "field_map": [{"source_field": "vec_b", "target_field": "vec_a"}],
            }
        ],
    }
    with pytest.raises(SpecRejected) as exc_dim:
        validate_observation_bundle(task_dim_mismatch)
    assert exc_dim.value.code == "OBS_MAPPING_INCOMPATIBLE"
