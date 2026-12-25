"""Shared boundary fixture: backend and engine AlgorithmProfile validators must agree (ORW-68).

CPU-only: must never import torch, mjlab, warp, or rsl_rl.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_engine_mjlab.ppo_config import validate_algorithm_profile
from orbit_engine_mjlab.smoke_spec import SpecRejected

_CASES = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "backend"
        / "tests"
        / "fixtures"
        / "algorithm_profile_cases.json"
    ).read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_engine_algorithm_profile_validator_matches_shared_fixture(case: dict) -> None:
    if case["valid"]:
        validate_algorithm_profile(case["payload"])
        return
    with pytest.raises(SpecRejected) as info:
        validate_algorithm_profile(case["payload"])
    assert info.value.code == case["code"]
    assert info.value.target == case["target"]
