"""ORW-81 gait rewards / terminations: registry, validators and the shared parameter rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_backend.domain import TaskComponentRef
from orbit_backend.tasks.gait_params import GAIT_DEFAULTS, GAIT_PARAMS, check_gait_component
from orbit_backend.tasks.registry import BUILTIN_COMPONENTS
from orbit_backend.tasks.validate import _validate_gait_component
from orbit_backend.training.capabilities import _check_gait_item

ROOT = Path(__file__).resolve().parents[2]
# engine-mjlab/tests/test_gait_terms.py asserts the same cases.
TABLE = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "gait_component_cases.json").read_text(encoding="utf-8")
)


def test_engine_rules_are_an_identical_copy() -> None:
    backend = ROOT / "backend" / "src" / "orbit_backend" / "tasks" / "gait_params.py"
    engine = ROOT / "engine-mjlab" / "src" / "orbit_engine_mjlab" / "gait_params.py"
    assert backend.read_bytes().replace(b"\r\n", b"\n") == engine.read_bytes().replace(b"\r\n", b"\n")


def test_registry_and_engine_capabilities_list_every_component() -> None:
    caps = json.loads((ROOT / "engine-mjlab" / "capabilities.json").read_text(encoding="utf-8"))
    for component_type, params in GAIT_PARAMS.items():
        assert set(BUILTIN_COMPONENTS[component_type].params_schema) == params
        assert component_type in caps["components"]


@pytest.mark.parametrize("case", TABLE["cases"], ids=[c["id"] for c in TABLE["cases"]])
def test_shared_cases(case) -> None:
    ctype, params = case["component_type"], case["params"]
    sensors = case.get("sensors", TABLE["scene"]["sensors"])
    commands = case.get("commands", TABLE["commands"])
    assert (check_gait_component(ctype, params, sensors=sensors, commands=commands) is None) == case["valid"]

    snapshot = {"scene": {"sensors": sensors}, "commands": commands}
    assert (_check_gait_item(ctype, params, task_snapshot=snapshot) is None) == case["valid"]

    class _Task:
        scene = {"sensors": sensors}

    _Task.commands = [TaskComponentRef(**item) for item in commands]
    diagnostics: list = []
    _validate_gait_component(_Task(), ctype, params, target="rewards[0].x", diagnostics=diagnostics)
    assert (not diagnostics) == case["valid"]


def test_registry_defaults_are_the_shared_defaults() -> None:
    # engine-mjlab/tests/test_gait_params.py pins GAIT_DEFAULTS to the Replica env.yaml values.
    for component_type in GAIT_PARAMS:
        declared = {
            key: spec.default
            for key, spec in BUILTIN_COMPONENTS[component_type].params_schema.items()
            if spec.default is not None
        }
        assert declared == GAIT_DEFAULTS.get(component_type, {}), component_type
