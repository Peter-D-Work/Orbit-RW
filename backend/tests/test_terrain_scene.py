"""Control-plane tests for procedural terrain in TaskScene, capability gating and protocol overrides (PET-146)."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orbit_backend.domain import TaskComponentRef, TaskRevision
from orbit_backend.evaluation.errors import EvaluationConfigError
from orbit_backend.evaluation.protocol import overlay_scene, validate_protocol_payload
from orbit_backend.tasks.binding import TaskRoleBinding
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.scene import (
    TERRAIN_KINDS,
    SceneTerrain,
    TaskScene,
    default_task_scene,
    scene_to_hash_dict,
)
from orbit_backend.training.capabilities import check_task_capabilities
from orbit_backend.training.service import task_revision_snapshot

SHA = "a" * 64

_HASH_KWARGS: dict[str, Any] = {
    "control_dt": 0.02,
    "decimation": 4,
    "commands": [],
    "observations": [],
    "actions": [],
    "rewards": [],
    "terminations": [],
    "events": [],
    "randomization": [],
    "curriculum": [],
}

_KIND_PARAMS: dict[str, dict[str, Any]] = {
    "hf_random_uniform": {"amplitude_range": [0.0, 0.05]},
    "hf_pyramid_sloped": {"slope_range": [0.0, 0.3]},
    "hf_perlin_noise": {"amplitude_range": [0.01, 0.1]},
    "hf_wave": {"amplitude_range": [0.0, 0.05], "num_waves": 2},
    "box_random_grid": {"amplitude_range": [0.01, 0.05], "grid_width": 0.5},
}


def _terrain(kind: str = "hf_random_uniform", **overrides: Any) -> dict[str, Any]:
    body = {"kind": kind, "size_x": 4.0, "size_y": 4.0, "num_rows": 2, "num_cols": 2, **_KIND_PARAMS.get(kind, {})}
    body.update(overrides)
    return body


def _make_task(scene: TaskScene) -> TaskRevision:
    return TaskRevision(
        task_id="tsk_" + "0" * 26,
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[
            TaskComponentRef(name="q", component_type="joint_pos", params={"joint_names": ["hip", "knee"]}),
        ],
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={"actuator_names": ["a_hip", "a_knee"], "scale": 0.5},
            )
        ],
        rewards=[TaskComponentRef(name="alive", component_type="constant_reward", params={"value": 1.0}, weight=1.0)],
        terminations=[TaskComponentRef(name="timeout", component_type="time_out", params={"max_episode_steps": 100})],
        events=[],
        randomization=[],
        curriculum=[],
        scene=scene,
        role_binding=TaskRoleBinding(
            base_body="base", controlled_joints=["hip", "knee"], actuators=["a_hip", "a_knee"]
        ),
        content_sha256=SHA,
    )


@pytest.mark.parametrize("kind", [k for k in TERRAIN_KINDS if k != "plane"])
def test_every_terrain_kind_validates_and_round_trips(kind: str) -> None:
    scene = TaskScene.model_validate({"terrain": _terrain(kind)})
    assert scene.terrain is not None and scene.terrain.kind == kind
    dumped = scene_to_hash_dict(scene)
    assert TaskScene.model_validate(dumped) == scene
    assert dumped["terrain"]["kind"] == kind


def test_legacy_scene_hash_and_payload_unchanged_when_terrain_is_none() -> None:
    scene = default_task_scene()
    assert scene.terrain is None
    hash_dict = scene_to_hash_dict(scene)
    assert "terrain" not in hash_dict
    assert "terrain" not in scene.model_dump()
    assert "terrain" not in json.loads(scene.model_dump_json())
    assert set(hash_dict) == {"ground", "robot_init", "obstacles", "target", "reset", "physics", "randomization"}
    assert scene_to_hash_dict(TaskScene(terrain=None)) == hash_dict
    h_default = task_content_sha256(**_HASH_KWARGS, scene=scene)
    assert task_content_sha256(**_HASH_KWARGS, scene=TaskScene(terrain=None)) == h_default
    assert task_content_sha256(**_HASH_KWARGS, scene=None) == h_default
    # "plane" is a distinct declared terrain, so it must not alias the legacy hash.
    assert task_content_sha256(**_HASH_KWARGS, scene=TaskScene(terrain=SceneTerrain(kind="plane"))) != h_default
    hf = TaskScene(terrain=SceneTerrain.model_validate(_terrain()))
    assert task_content_sha256(**_HASH_KWARGS, scene=hf) != h_default
    # Independent of the Pydantic dump: legacy dict canonicalizes to the same digest.
    assert hashlib.sha256(json.dumps(hash_dict, sort_keys=True).encode()).hexdigest() == hashlib.sha256(
        json.dumps(scene_to_hash_dict(TaskScene.model_validate(hash_dict)), sort_keys=True).encode()
    ).hexdigest()


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "hf_bogus"},
        {"size_x": float("nan")},
        {"size_y": float("inf")},
        {"size_x": 0.0},
        {"size_x": -1.0},
        {"size_x": 21.0},
        {"num_rows": 0},
        {"num_cols": -2},
        {"num_rows": 17},
        {"num_rows": 9, "num_cols": 9},
        {"num_rows": 1.5},
        {"num_rows": True},
        {"horizontal_scale": 0.0},
        {"horizontal_scale": -0.1},
        {"horizontal_scale": 0.001},
        {"horizontal_scale": 2.0},
        {"vertical_scale": 0.0},
        {"vertical_scale": float("nan")},
        {"border_width": -0.5},
        {"border_width": 0.01},
        {"border_width": 2.5},
        {"amplitude_range": [0.0, float("nan")]},
        {"amplitude_range": [0.1, 0.0]},
        {"amplitude_range": [0.0, 5.0]},
        {"amplitude_range": [0.0]},
        {"amplitude_range": None},
        {"slope_range": [0.0, 0.3]},
        {"difficulty_range": [0.5, 0.1]},
        {"difficulty_range": [0.0, 2.0]},
        {"seed": -1},
        {"seed": 2**40},
        {"seed": 1.5},
        {"horizontal_scale": 0.02, "size_x": 20.0, "size_y": 20.0, "num_rows": 8, "num_cols": 8},
        {"vertical_scale": 1e-4, "amplitude_range": [-2.0, 2.0]},
        {"surprise": 1},
    ],
)
def test_invalid_terrain_rejected(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SceneTerrain.model_validate(_terrain(**bad))


def test_pyramid_and_box_grid_specific_validation() -> None:
    with pytest.raises(ValidationError):
        SceneTerrain.model_validate({"kind": "hf_pyramid_sloped", "size_x": 4.0, "size_y": 4.0})
    with pytest.raises(ValidationError):
        SceneTerrain.model_validate(_terrain("hf_pyramid_sloped", amplitude_range=[0.0, 0.1]))
    with pytest.raises(ValidationError):
        SceneTerrain.model_validate(_terrain("hf_pyramid_sloped", slope_range=[0.0, 3.0]))
    with pytest.raises(ValidationError):
        SceneTerrain.model_validate(_terrain("hf_pyramid_sloped", platform_width=9.0))
    with pytest.raises(ValidationError):
        SceneTerrain.model_validate(_terrain("box_random_grid", size_y=5.0))
    with pytest.raises(ValidationError):
        SceneTerrain.model_validate(_terrain("box_random_grid", grid_width=0.05, num_rows=8, num_cols=8))
    # A plain plane needs no parameters.
    assert SceneTerrain.model_validate({"kind": "plane"}).kind == "plane"


def test_capabilities_accept_valid_terrain_and_reject_bad_payloads() -> None:
    for kind in _KIND_PARAMS:
        scene = TaskScene.model_validate({"terrain": _terrain(kind)})
        assert check_task_capabilities(task_revision_snapshot(_make_task(scene))) is None, kind

    snapshot = task_revision_snapshot(_make_task(TaskScene.model_validate({"terrain": _terrain()})))
    for bad in (
        {**_terrain(), "kind": "hf_bogus"},
        {**_terrain(), "size_x": float("nan")},
        {**_terrain(), "num_rows": -1},
        {**_terrain(), "horizontal_scale": -0.1},
        {**_terrain(), "num_rows": 16, "num_cols": 16},
        {**_terrain(), "horizontal_scale": 0.02, "size_x": 20.0, "size_y": 20.0},
        "not-an-object",
    ):
        bad_snapshot = {**snapshot, "scene": {**snapshot["scene"], "terrain": bad}}
        rejection = check_task_capabilities(bad_snapshot)
        assert rejection is not None, bad
        assert rejection.code == "UNSUPPORTED_BY_ENGINE"
        assert rejection.target.startswith("scene.terrain")


def test_protocol_scene_can_override_terrain_without_touching_task_revision() -> None:
    base_scene = TaskScene.model_validate({"terrain": _terrain("hf_random_uniform", seed=1)})
    task = _make_task(base_scene)
    base_snapshot = task_revision_snapshot(task)

    override = scene_to_hash_dict(
        TaskScene.model_validate(
            {"terrain": _terrain("hf_pyramid_sloped", seed=42, difficulty_range=[0.5, 0.5])}
        )
    )
    overlaid = overlay_scene(base_snapshot, override)
    assert overlaid["scene"]["terrain"]["kind"] == "hf_pyramid_sloped"
    assert overlaid["scene"]["terrain"]["seed"] == 42
    assert overlaid["content_sha256"] == base_snapshot["content_sha256"]
    assert base_snapshot["scene"]["terrain"]["kind"] == "hf_random_uniform"
    assert task.scene.terrain is not None and task.scene.terrain.seed == 1


def test_protocol_validation_accepts_terrain_scenes_and_rejects_invalid() -> None:
    task = _make_task(default_task_scene())
    metrics = [
        {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
        {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
    ]

    def body(scene: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": "terrain-eval",
            "model_revision_id": "mrev_x",
            "task_revision_id": "trev_x",
            "seeds": [1, 2],
            "scenes": [{"scene_id": "rough", "scene": scene}],
            "num_episodes": 1,
            "max_steps": 8,
            "metrics": metrics,
            "regression_thresholds": {"locomotion_return": 0.1, "recovery_success": 0.05},
        }

    good_scene = {
        **default_task_scene().model_dump(mode="json"),
        "terrain": _terrain("hf_pyramid_sloped", seed=3, difficulty_range=[0.2, 0.2]),
    }
    normalized = validate_protocol_payload(body(good_scene), task=task)
    assert normalized["scenes"][0]["scene"]["terrain"]["seed"] == 3

    for bad_terrain in ({**_terrain(), "kind": "nope"}, {**_terrain(), "size_x": float("inf")}):
        with pytest.raises(EvaluationConfigError, match="invalid"):
            validate_protocol_payload(body({**good_scene, "terrain": bad_terrain}), task=task)
    with pytest.raises(EvaluationConfigError, match="unsupported"):
        validate_protocol_payload(body({"heightfield": True}), task=task)


def test_control_plane_terrain_code_has_no_gpu_imports() -> None:
    src = Path(__file__).resolve().parents[1] / "src" / "orbit_backend"
    banned = {"torch", "mjlab", "warp", "mujoco"}
    for rel in ("tasks/scene.py", "training/capabilities.py", "evaluation/protocol.py"):
        tree = ast.parse((src / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            assert not (set(names) & banned), (rel, names)


_BOUNDARY_CASES = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "terrain_boundary_cases.json").read_text(encoding="utf-8")
)


@pytest.mark.parametrize("case", _BOUNDARY_CASES, ids=[c["id"] for c in _BOUNDARY_CASES])
def test_boundary_cases_match_shared_expectation(case: dict[str, Any]) -> None:
    # engine-mjlab/tests/test_terrain_checks.py asserts the same expectations for the engine
    # validator, so both validators must agree on every case.
    if case["valid"]:
        SceneTerrain.model_validate(case["terrain"])
    else:
        with pytest.raises(ValidationError):
            SceneTerrain.model_validate(case["terrain"])
