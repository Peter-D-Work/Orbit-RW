"""CPU checks for scene foundations (PET-197); shares fixtures with the backend validator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import parse_scene_foundations

ROOT = Path(__file__).resolve().parents[2]
CASES = json.loads((ROOT / "backend/tests/fixtures/scene_foundation_cases.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_shared_cases(case) -> None:
    if case["valid"]:
        parse_scene_foundations(case["scene"])
    else:
        with pytest.raises(SpecRejected):
            parse_scene_foundations(case["scene"])


def test_capabilities_json_declares_scene_foundations() -> None:
    caps = json.loads((ROOT / "engine-mjlab/capabilities.json").read_text(encoding="utf-8"))
    for key in ("sensors", "collisions", "solver", "soft_joint_pos_limit_factor"):
        assert f"scene.{key}" in caps["scene"]["supported"]
