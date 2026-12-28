"""ORW-81 shared parameter rules (CPU, no torch)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_engine_mjlab.gait_params import check_gait_component

# backend/tests/test_gait_components.py asserts the same cases.
TABLE = json.loads(
    (Path(__file__).resolve().parents[2] / "backend" / "tests" / "fixtures" / "gait_component_cases.json")
    .read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", TABLE["cases"], ids=[c["id"] for c in TABLE["cases"]])
def test_shared_cases(case) -> None:
    problem = check_gait_component(
        case["component_type"],
        case["params"],
        sensors=case.get("sensors", TABLE["scene"]["sensors"]),
        commands=case.get("commands", TABLE["commands"]),
    )
    assert (problem is None) == case["valid"], problem
