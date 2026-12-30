"""ORW-84 rules and teacher schedules (CPU, no torch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_engine_mjlab.curriculum_params import (
    check_command_params,
    check_curriculum_component,
    check_curriculum_set,
    nominal_commands_and_curricula,
    staged_value,
)
from orbit_engine_mjlab.recovery_checks import (
    CurriculumStage,
    check_recovery_component,
    evaluate_event_curriculum,
)

# backend/tests/test_curriculum_components.py asserts the same cases.
TABLE = json.loads(
    (Path(__file__).resolve().parents[2] / "backend" / "tests" / "fixtures" / "curriculum_component_cases.json")
    .read_text(encoding="utf-8")
)
# Env steps per PPO iteration in both Replica runs; env.yaml thresholds are iteration * 24.
_SPI = 24
_TEACHERS = [(task, name, spec) for task, items in TABLE["teachers"].items() for name, spec in items.items()]


@pytest.mark.parametrize("case", TABLE["cases"], ids=[c["id"] for c in TABLE["cases"]])
def test_shared_cases(case) -> None:
    ctype = case["component_type"]
    if ctype.endswith("curriculum"):
        problem = check_curriculum_component(
            ctype, case["params"], commands=TABLE["commands"], reward_names=set(TABLE["reward_names"])
        )
    else:
        problem = check_command_params(ctype, case["params"])
    assert (problem is None) == case["valid"], problem


@pytest.mark.parametrize("task,name,spec", _TEACHERS, ids=[f"{t}-{n}" for t, n, _ in _TEACHERS])
def test_teacher_stage_switches_at_the_replica_step(task: str, name: str, spec: dict) -> None:
    """``after`` switches one step past the threshold (Replica ``>``), ``at`` on it (``>=``)."""
    values = spec.get("values") or list(range(len(spec["iterations"])))
    stages = [{"iteration": i, "value": v} for i, v in zip(spec["iterations"], values, strict=True)]
    events = tuple(
        CurriculumStage(iteration=i, step=i * _SPI, value=float(v)) for i, v in zip(spec["iterations"], values)
    )
    late = 1 if spec["boundary"] == "after" else 0

    def read(step: int) -> float:
        value = staged_value(stages, step, steps_per_iteration=_SPI, boundary=spec["boundary"])
        assert evaluate_event_curriculum(events, "step", step, spec["boundary"]) == value
        return value

    assert read(0) == values[0]
    for index in range(1, len(stages)):
        threshold = spec["iterations"][index] * _SPI + late
        assert read(threshold - 1) == values[index - 1]
        assert read(threshold) == values[index]
    assert read(10**9) == values[-1]


@pytest.mark.parametrize("case", TABLE["sets"], ids=[c["id"] for c in TABLE["sets"]])
def test_curriculum_set(case) -> None:
    assert (check_curriculum_set(case["items"]) is None) == case["valid"]


def test_command_with_non_object_params_is_rejected() -> None:
    commands = [{"name": "h", "component_type": "uniform_vector", "params": [2]}]
    params = {"command_name": "h", "parameter": "ranges", "stages": [{"iteration": 0, "value": {}}]}
    assert check_curriculum_component("command_param_curriculum", params, commands=commands)


@pytest.mark.parametrize("mode,valid", [(None, True), ("reset", True), ("startup", False)])
def test_range_curriculum_needs_a_reset_event(mode, valid) -> None:
    events = [{"name": "com", "component_type": "body_com_randomize", "params": {"mode": mode} if mode else {}}]
    params = {"target_event": "com", "parameter": "range", "stages": [{"iteration": 0, "value": 0.001}]}
    assert (not check_recovery_component("event_param_curriculum", params, events=events)) == valid


def test_nominal_removes_dr_event_curricula_only() -> None:
    task = {
        "actions": [
            {"name": "act", "component_type": "joint_position", "params": {"runtime_scale_range": [0.88, 1.02]}}
        ],
        "curriculum": [
            {"component_type": "event_param_curriculum", "params": {"parameter": "range"}},
            {"component_type": "event_param_curriculum", "params": {"parameter": "kp_scale_range"}},
            {"component_type": "event_param_curriculum", "params": {"parameter": "friction_scale_range"}},
            {"component_type": "event_param_curriculum", "params": {"parameter": "mode_weights"}},
            {"component_type": "command_param_curriculum", "params": {}},
        ],
    }
    nominal = nominal_commands_and_curricula(task)
    assert [item["params"]["parameter"] for item in nominal["curriculum"]] == ["mode_weights"]
    assert nominal["actions"] == task["actions"]  # runtime scaling pinned by nominal_evaluation_task


def test_scale_range_event_curriculum_step_and_linear() -> None:
    stages = (
        CurriculumStage(iteration=0, step=0, value=(0.90, 1.05)),
        CurriculumStage(iteration=10, step=240, value=(0.70, 1.10)),
    )
    assert evaluate_event_curriculum(stages, "step", 0) == (0.90, 1.05)
    assert evaluate_event_curriculum(stages, "step", 239) == (0.90, 1.05)
    assert evaluate_event_curriculum(stages, "step", 240) == (0.70, 1.10)
    assert evaluate_event_curriculum(stages, "step", 239, "after") == (0.90, 1.05)
    assert evaluate_event_curriculum(stages, "step", 240, "after") == (0.90, 1.05)
    assert evaluate_event_curriculum(stages, "step", 241, "after") == (0.70, 1.10)
    assert evaluate_event_curriculum(stages, "linear", 120) == pytest.approx((0.80, 1.075))
