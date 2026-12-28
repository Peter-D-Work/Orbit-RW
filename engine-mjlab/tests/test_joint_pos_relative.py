"""CPU-only tests for relative joint_pos observations (PET-176 / ORW-71).

Consumes the shared boundary table ``backend/tests/fixtures/joint_pos_relative_cases.json``
that ``backend/tests/test_joint_pos_relative.py`` also asserts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from orbit_engine_mjlab.observation_contracts import (
    student_input_contract,
    validate_observation_bundle,
)
from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import (
    relative_joint_pos_values,
    resolve_joint_patterns,
    resolve_joint_pos_home,
    validate_joint_pos_params,
)

CASES: list[dict[str, Any]] = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "backend"
        / "tests"
        / "fixtures"
        / "joint_pos_relative_cases.json"
    ).read_text(encoding="utf-8")
)
DEFAULT_JOINT_NAMES = ["hip", "knee"]


@pytest.mark.parametrize("case", CASES, ids=[case["id"] for case in CASES])
def test_engine_validator_matches_shared_expectation(case: dict[str, Any]) -> None:
    if case["valid"]:
        validate_joint_pos_params(
            case["params"],
            robot_init_joint_positions=case["robot_init_joint_positions"],
            field_prefix="observations.q",
            available_joint_names=DEFAULT_JOINT_NAMES,
        )
    else:
        with pytest.raises(SpecRejected) as excinfo:
            validate_joint_pos_params(
                case["params"],
                robot_init_joint_positions=case["robot_init_joint_positions"],
                field_prefix="observations.q",
                available_joint_names=DEFAULT_JOINT_NAMES,
            )
        assert excinfo.value.code in {"UNSUPPORTED_BY_ENGINE", "BINDING_INCOMPLETE"}
        assert excinfo.value.target


@pytest.mark.parametrize(
    "case",
    [case for case in CASES if "expected_home" in case],
    ids=[case["id"] for case in CASES if "expected_home" in case],
)
def test_engine_resolved_home_values(case: dict[str, Any]) -> None:
    params = case["params"]
    names = params["joint_names"]
    if names == ["*"]:
        names = list(DEFAULT_JOINT_NAMES)
    else:
        names = resolve_joint_patterns(names, DEFAULT_JOINT_NAMES, preserve_order=True)
    home = resolve_joint_pos_home(names, case["robot_init_joint_positions"])
    assert dict(zip(names, home, strict=True)) == case["expected_home"]


def test_relative_computation_subtracts_default_joint_pos() -> None:
    class _FakeData:
        joint_pos = np.array([[0.2, -0.3, 0.5], [0.4, 0.1, -0.2]], dtype=np.float32)
        default_joint_pos = np.array([[0.1, -0.1, 0.0], [0.1, -0.1, 0.0]], dtype=np.float32)

    class _FakeAsset:
        data = _FakeData()

    class _FakeScene(dict):
        def __getitem__(self, key: str) -> _FakeAsset:
            assert key == "robot"
            return _FakeAsset()

    class _FakeEnv:
        scene = _FakeScene()

    asset = _FakeEnv().scene["robot"]
    out = relative_joint_pos_values(asset.data, [0, 2])
    np.testing.assert_allclose(out, np.array([[0.1, 0.5], [0.3, -0.2]], dtype=np.float32))
    # Unset / absolute mode is the legacy absolute read; the helper never mutates inputs.
    assert asset.data.joint_pos[0, 0] == pytest.approx(0.2)


def _relative_task() -> dict[str, Any]:
    return {
        "scene": {"robot_init": {"joint_positions": {"hip": 0.25}}},
        "role_binding": {"controlled_joints": ["hip", "knee"]},
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["*"], "relative_to": "default"},
            }
        ],
    }


def test_observation_contract_records_relative_semantics_and_home_vector() -> None:
    task = _relative_task()
    contracts = validate_observation_bundle(task)
    assert contracts
    student = student_input_contract(task)
    assert student["joint_pos_semantics"] == {
        "q": {
            "mode": "relative",
            "relative_to": "default",
            "joint_names": ["hip", "knee"],
            "home": [0.25, 0.0],
        }
    }


def test_observation_contract_omits_semantics_for_legacy_absolute() -> None:
    task = {
        "scene": {"robot_init": {"joint_positions": {}}},
        "role_binding": {"controlled_joints": ["hip", "knee"]},
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip", "knee"]},
            }
        ],
    }
    student = student_input_contract(task)
    assert "joint_pos_semantics" not in student


def test_observation_bundle_rejects_relative_without_home() -> None:
    task = _relative_task()
    task["scene"] = {"robot_init": {"joint_positions": {}}}
    with pytest.raises(SpecRejected) as excinfo:
        validate_observation_bundle(task)
    assert excinfo.value.code == "BINDING_INCOMPLETE"


def test_export_task_contract_carries_joint_pos_semantics() -> None:
    from orbit_engine_mjlab.export_policy import _task_contract

    task = {
        **_relative_task(),
        "id": "trev_test",
        "task_id": "tsk_test",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "a" * 64,
    }
    contract = _task_contract(task)
    expected = {
        "q": {
            "mode": "relative",
            "relative_to": "default",
            "joint_names": ["hip", "knee"],
            "home": [0.25, 0.0],
        }
    }
    assert contract["observation_input"]["joint_pos_semantics"] == expected
    assert contract["observations"][0]["params"]["relative_to"] == "default"


def test_joint_pos_semantics_expands_regex_and_preserves_order() -> None:
    from orbit_engine_mjlab.translate_checks import joint_pos_semantics

    task = {
        "scene": {"robot_init": {"joint_positions": {"hip": 0.2}}},
        "role_binding": {"controlled_joints": ["hip", "knee"]},
        "observations": [
            {
                "name": "out_of_order",
                "component_type": "joint_pos",
                "params": {"joint_names": ["knee", "hip"], "relative_to": "default"},
            },
            {
                "name": "regex",
                "component_type": "joint_pos",
                "params": {"joint_names": ["k.*"], "relative_to": "default"},
            },
        ],
    }
    semantics = joint_pos_semantics(
        task["observations"],
        robot_init_joint_positions={"hip": 0.2},
        default_joint_names=["hip", "knee"],
        available_joint_names=["hip", "knee"],
    )
    assert semantics["out_of_order"] == {
        "mode": "relative",
        "relative_to": "default",
        "joint_names": ["knee", "hip"],
        "home": [0.0, 0.2],
    }
    assert semantics["regex"] == {
        "mode": "relative",
        "relative_to": "default",
        "joint_names": ["knee"],
        "home": [0.0],
    }


def test_overlay_scene_rejects_changed_relative_home() -> None:
    from orbit_engine_mjlab.evaluate import _overlay_scene

    base_scene = {
        "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
        "robot_init": {
            "position": {"x": 0.0, "y": 0.0, "z": 0.4},
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
            "joint_positions": {"hip": 0.25},
        },
        "obstacles": [],
        "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
        "reset": {"fall_height": -0.5, "max_episode_steps": 10},
        "randomization": {"friction_range": None, "gravity_z_range": None, "robot_xy_range": None},
        "target": None,
    }
    task = {
        "scene": base_scene,
        "role_binding": {"controlled_joints": ["hip"]},
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["hip"], "relative_to": "default"},
            }
        ],
    }
    same = _overlay_scene(task, json.loads(json.dumps(base_scene)))
    assert same["scene"]["robot_init"]["joint_positions"] == {"hip": 0.25}
    changed = json.loads(json.dumps(base_scene))
    changed["robot_init"]["joint_positions"] = {"hip": 0.5}
    with pytest.raises(SpecRejected) as excinfo:
        _overlay_scene(task, changed)
    assert excinfo.value.code == "OBS_MAPPING_INCOMPATIBLE"


def test_contract_builder_uses_action_contract_joint_fallback_for_wildcard() -> None:
    task = {
        "scene": {"robot_init": {"joint_positions": {"shoulder": 0.2}}},
        "role_binding": {
            "base_body": "base",
            "controlled_joints": [],
            "actuators": ["shoulder_motor"],
        },
        "actions": [
            {
                "name": "a",
                "component_type": "joint_position",
                "params": {"actuator_names": ["shoulder_motor"]},
            }
        ],
        "action_contracts": [
            {
                "policy_id": "student",
                "dimension": 1,
                "semantic": "joint_position",
                "joint_actuator_mapping": [
                    {"joint": "shoulder", "actuator": "shoulder_motor"}
                ],
            }
        ],
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["*"], "relative_to": "default"},
            }
        ],
    }
    student = student_input_contract(task)
    assert student["joint_pos_semantics"] == {
        "q": {
            "mode": "relative",
            "relative_to": "default",
            "joint_names": ["shoulder"],
            "home": [0.2],
        }
    }


def test_home_rounding_matches_backend_float32_canonical_values() -> None:
    import math

    from orbit_engine_mjlab.translate_checks import canonical_home_value

    assert canonical_home_value(math.pi / 2) == 1.5707964
    assert canonical_home_value(0.34906585) == 0.3490658
    assert resolve_joint_pos_home(
        ["hip", "knee"], {"hip": math.pi / 2, "knee": 0.34906585}
    ) == [1.5707964, 0.3490658]


def test_relative_regex_outside_controlled_joints_resolves_with_model_list() -> None:
    from orbit_engine_mjlab.translate_checks import (
        joint_pos_semantics,
        validate_joint_pos_params,
    )

    field = {
        "name": "q",
        "component_type": "joint_pos",
        "params": {"joint_names": ["hip.*"], "relative_to": "default"},
    }
    with pytest.raises(SpecRejected, match="explicit joint names"):
        joint_pos_semantics(
            [field],
            robot_init_joint_positions={"hip_yaw": 0.2, "hip": 0.1},
            default_joint_names=["hip", "knee"],
        )
    semantics = joint_pos_semantics(
        [field],
        robot_init_joint_positions={"hip_yaw": 0.2, "hip": 0.1},
        default_joint_names=["hip", "knee"],
        available_joint_names=["hip", "hip_yaw", "knee"],
    )
    assert semantics == {
        "q": {
            "mode": "relative",
            "relative_to": "default",
            "joint_names": ["hip", "hip_yaw"],
            "home": [0.1, 0.2],
        }
    }
