"""CPU-only tests for scene.terrain parsing in translate_checks (PET-146)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import (
    TERRAIN_KINDS,
    parse_scene_terrain,
    reject_unsupported_scene_fields,
)

_KIND_PARAMS = {
    "hf_random_uniform": {"amplitude_range": [0.0, 0.05]},
    "hf_pyramid_sloped": {"slope_range": [0.0, 0.3]},
    "hf_perlin_noise": {"amplitude_range": [0.01, 0.1]},
    "hf_wave": {"amplitude_range": [0.0, 0.05], "num_waves": 2},
    "box_random_grid": {"amplitude_range": [0.01, 0.05], "grid_width": 0.5},
}


def _terrain(kind: str = "hf_random_uniform", **overrides):
    body = {"kind": kind, "size_x": 4.0, "size_y": 4.0, "num_rows": 2, "num_cols": 2, **_KIND_PARAMS.get(kind, {})}
    body.update(overrides)
    return body


def test_absent_or_plane_terrain_keeps_legacy_path() -> None:
    assert parse_scene_terrain({}) is None
    assert parse_scene_terrain({"terrain": None}) is None
    assert parse_scene_terrain({"terrain": {"kind": "plane"}}) is None


@pytest.mark.parametrize("kind", [k for k in TERRAIN_KINDS if k != "plane"])
def test_valid_kinds_parse(kind: str) -> None:
    spec = parse_scene_terrain({"terrain": _terrain(kind, seed=5)})
    assert spec is not None and spec.kind == kind and spec.seed == 5
    assert spec.num_rows == 2 and spec.difficulty_range == (0.0, 1.0)
    reject_unsupported_scene_fields({"terrain": _terrain(kind)})


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "hf_bogus"},
        {"size_x": float("nan")},
        {"size_y": float("inf")},
        {"size_x": 0.5},
        {"size_x": 25.0},
        {"num_rows": 0},
        {"num_cols": -1},
        {"num_rows": 9, "num_cols": 9},
        {"num_rows": 1.5},
        {"num_rows": True},
        {"horizontal_scale": -0.1},
        {"horizontal_scale": 0.001},
        {"vertical_scale": 0.0},
        {"border_width": -1.0},
        {"border_width": 0.01},
        {"amplitude_range": [0.0, float("nan")]},
        {"amplitude_range": [0.2, 0.1]},
        {"amplitude_range": [0.0, 9.0]},
        {"amplitude_range": None},
        {"slope_range": [0.0, 0.3]},
        {"difficulty_range": [0.9, 0.1]},
        {"seed": -3},
        {"seed": "7"},
        {"surprise": 1},
        {"horizontal_scale": 0.02, "size_x": 20.0, "size_y": 20.0, "num_rows": 8, "num_cols": 8},
    ],
)
def test_invalid_terrain_rejected(bad) -> None:
    with pytest.raises(SpecRejected) as exc:
        parse_scene_terrain({"terrain": _terrain(**bad)})
    assert exc.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc.value.target.startswith("scene.terrain")


def test_kind_specific_requirements() -> None:
    with pytest.raises(SpecRejected):
        parse_scene_terrain({"terrain": {"kind": "hf_pyramid_sloped"}})
    with pytest.raises(SpecRejected):
        parse_scene_terrain({"terrain": _terrain("hf_pyramid_sloped", amplitude_range=[0.0, 0.1])})
    with pytest.raises(SpecRejected):
        parse_scene_terrain({"terrain": _terrain("box_random_grid", size_y=5.0)})
    with pytest.raises(SpecRejected):
        parse_scene_terrain({"terrain": "flat"})


def test_capabilities_json_declares_scene_terrain() -> None:
    caps = json.loads((Path(__file__).resolve().parents[1] / "capabilities.json").read_text(encoding="utf-8"))
    assert "scene.terrain" in caps["scene"]["supported"]


_BOUNDARY_CASES = json.loads(
    (
        Path(__file__).resolve().parents[2] / "backend" / "tests" / "fixtures" / "terrain_boundary_cases.json"
    ).read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", _BOUNDARY_CASES, ids=[c["id"] for c in _BOUNDARY_CASES])
def test_boundary_cases_match_shared_expectation(case) -> None:
    # backend/tests/test_terrain_scene.py asserts the same expectations for the control-plane
    # validator, so both validators must agree on every case.
    if case["valid"]:
        parse_scene_terrain({"terrain": case["terrain"]})
    else:
        with pytest.raises(SpecRejected):
            parse_scene_terrain({"terrain": case["terrain"]})
