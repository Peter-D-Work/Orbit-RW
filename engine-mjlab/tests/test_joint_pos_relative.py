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
        )
    else:
        with pytest.raises(SpecRejected) as excinfo:
            validate_joint_pos_params(
                case["params"],
                robot_init_joint_positions=case["robot_init_joint_positions"],
                field_prefix="observations.q",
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


def test_observation_contract_records_absolute_semantics_for_legacy() -> None:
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
    assert student["joint_pos_semantics"] == {"q": {"mode": "absolute"}}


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
