"""Tests for the pre-launch mjlab engine capability gate (PET-67 / ORW-27).

Must never import ``orbit_engine_mjlab``, ``torch``, ``mjlab``, or ``warp``.
"""

from __future__ import annotations

import ast
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    ExperimentRun,
    ModelRevision,
    TaskComponentRef,
    TaskDefinition,
    TaskRevision,
)
from orbit_backend.envdiag.service import repo_root_from_package
from orbit_backend.tasks.registry import BUILTIN_COMPONENTS
from orbit_backend.tasks.scene import (
    SceneBoxObstacle,
    SceneGround,
    ScenePhysics,
    SceneRandomization,
    SceneRobotInit,
    SceneTarget,
    SceneVec3,
    TaskScene,
    default_task_scene,
)
from orbit_backend.training.capabilities import (
    check_backend_id,
    check_task_capabilities,
    load_engine_capabilities,
    resolve_capabilities_path,
)

SHA = "d" * 64

MINIMAL_MJCF = """<mujoco model="cap_gate_bot">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.01 0.01 0.01"/>
      <freejoint name="root"/>
      <geom name="torso" type="box" size="0.1 0.1 0.05"/>
      <body name="leg" pos="0 0 -0.2">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip" type="hinge" axis="0 1 0" damping="0.5"/>
        <geom name="leg_geom" type="capsule" size="0.03 0.15"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip_motor" joint="hip" gear="20"/>
  </actuator>
</mujoco>
"""


def _extract_translator_supported_components(translate_path: Path) -> set[str]:
    """Parse ``translate.py`` via AST (never importing torch/mjlab/warp) to collect translated component types."""
    tree = ast.parse(translate_path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in {"build_env_cfg", "_gait_reward_term", "_pose_reward_term", "_dr_event_term"}:
            for inner in ast.walk(node):
                if (
                    isinstance(inner, ast.Compare)
                    and isinstance(inner.left, ast.Name)
                    and inner.left.id == "ctype"
                    and len(inner.ops) == 1
                    and isinstance(inner.ops[0], ast.Eq)
                    and len(inner.comparators) == 1
                    and isinstance(inner.comparators[0], ast.Constant)
                    and isinstance(inner.comparators[0].value, str)
                ):
                    found.add(inner.comparators[0].value)
    return found


def test_capabilities_json_matches_translator_and_no_gpu_imports() -> None:
    """AC: capabilities.json component set equals translator supported set, without importing GPU libs."""
    banned = {"orbit_engine_mjlab", "torch", "mjlab", "warp"}
    for mod_name in banned:
        assert mod_name not in sys.modules

    cap_module_path = (
        Path(__file__).resolve().parents[1] / "src" / "orbit_backend" / "training" / "capabilities.py"
    )
    cap_tree = ast.parse(cap_module_path.read_text(encoding="utf-8"))
    for node in ast.walk(cap_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned

    cap_path = resolve_capabilities_path()
    assert cap_path is not None and cap_path.is_file()
    caps = load_engine_capabilities(capabilities_path=cap_path)

    translate_path = repo_root_from_package() / "engine-mjlab" / "src" / "orbit_engine_mjlab" / "translate.py"
    assert translate_path.is_file()
    translator_components = _extract_translator_supported_components(translate_path)
    assert caps.components == translator_components
    assert caps.components == frozenset(BUILTIN_COMPONENTS.keys())
    assert len(caps.components) == 77
    assert caps.plugins is False
    assert {
        "scene.randomization.friction_range",
        "scene.randomization.robot_xy_range",
        "scene.randomization.gravity_z_range",
    } <= caps.scene_supported
    assert "target" not in caps.scene_supported
    assert "scene.target" not in caps.scene_supported

    # Ensure translate.py reads from capabilities instead of hardcoding a literal set.
    translate_source = translate_path.read_text(encoding="utf-8")
    assert "load_engine_capabilities" in translate_source
    assert "require_supported_component" in translate_source


def _seed_experiment(
    client,
    *,
    observations: list[dict[str, Any]] | None = None,
    actions: list[dict[str, Any]] | None = None,
    rewards: list[dict[str, Any]] | None = None,
    terminations: list[dict[str, Any]] | None = None,
    commands: list[dict[str, Any]] | None = None,
    randomization: list[dict[str, Any]] | None = None,
    curriculum: list[dict[str, Any]] | None = None,
    scene: TaskScene | None = None,
    control_dt: float = 0.02,
    decimation: int = 4,
    role_binding: dict[str, Any] | None = None,
    backend_id: str = "mjlab_warp",
) -> dict[str, str]:  # type: ignore[no-untyped-def]
    project = client.post("/api/v1/projects", json={"name": "cap-gate-proj"}).json()
    project_id = project["id"]
    model_resp = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "bot"},
        files={"file": ("robot.xml", MINIMAL_MJCF.encode("utf-8"), "application/xml")},
    )
    assert model_resp.status_code == 201, model_resp.text
    model_body = model_resp.json()
    factory = client.app.state.session_factory

    obs_list = observations if observations is not None else [
        {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}
    ]
    act_list = actions if actions is not None else [
        {"name": "a", "component_type": "joint_position", "params": {"actuator_names": ["hip_motor"]}}
    ]
    rew_list = rewards if rewards is not None else [
        {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
    ]
    term_list = terminations if terminations is not None else [
        {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 100}}
    ]
    cmd_list = commands or []
    rand_list = randomization or []
    curr_list = curriculum or []
    binding_payload = (
        role_binding
        if role_binding is not None
        else {
            "base_body": "base",
            "controlled_joints": ["hip"],
            "actuators": ["hip_motor"],
            "contact_bodies": [],
            "pose_sensors": [],
            "target_sites": [],
        }
    )

    with session_scope(factory) as session:
        task = Repository(session, TaskDefinition).add(
            TaskDefinition(project_id=project_id, name="gate_task")
        )
        trev = Repository(session, TaskRevision).add(
            TaskRevision(
                task_id=task.id,
                revision_number=1,
                control_dt=control_dt,
                decimation=decimation,
                commands=[TaskComponentRef.model_validate(item) for item in cmd_list],
                observations=[TaskComponentRef.model_validate(item) for item in obs_list],
                actions=[TaskComponentRef.model_validate(item) for item in act_list],
                rewards=[TaskComponentRef.model_validate(item) for item in rew_list],
                terminations=[TaskComponentRef.model_validate(item) for item in term_list],
                randomization=[TaskComponentRef.model_validate(item) for item in rand_list],
                curriculum=[TaskComponentRef.model_validate(item) for item in curr_list],
                scene=scene if scene is not None else default_task_scene(),
                role_binding=binding_payload,
                content_sha256=SHA,
            )
        )
        project_ids = {
            "project_id": project_id,
            "model_id": model_body["model_id"],
            "model_revision_id": model_body["revision_id"],
            "task_id": task.id,
            "task_revision_id": trev.id,
        }

    exp_resp = client.post(
        f"/api/v1/projects/{project_id}/experiments",
        json={
            "name": "exp-gate",
            "model_revision_id": project_ids["model_revision_id"],
            "task_revision_id": project_ids["task_revision_id"],
            "backend_id": backend_id,
            "num_envs": 32,
            "max_iterations": 3,
        },
    )
    assert exp_resp.status_code == 201, exp_resp.text
    project_ids["experiment_id"] = exp_resp.json()["id"]
    return project_ids


def _assert_rejected_run(run: dict[str, Any], *, expected_code: str, expected_target: str) -> None:
    assert run["status"] == "failed"
    snap = run["spec_snapshot"]
    assert snap["error"]["code"] == expected_code
    assert snap["error"]["target"] == expected_target
    runtime = snap["_runtime"]
    assert runtime["error_code"] == expected_code
    assert runtime["error_target"] == expected_target
    assert runtime["result"]["status"] == "failed"
    assert runtime["result"]["error"]["code"] == expected_code
    assert runtime["result"]["error"]["target"] == expected_target
    result_file = Path(snap["output_dir"]) / "result.json"
    assert result_file.is_file()
    disk_result = json.loads(result_file.read_text(encoding="utf-8"))
    assert disk_result["error"]["code"] == expected_code
    assert disk_result["error"]["target"] == expected_target


@pytest.mark.parametrize("kind", ["smoke", "train"])
def test_unsupported_builtin_in_restricted_capabilities_rejected_before_engine_launch(
    client, monkeypatch, tmp_path: Path, kind: str
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(
        client,
        observations=[
            {"name": "contact", "component_type": "contact", "params": {"body_names": ["base"]}},
            {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
        ],
    )

    restricted_root = tmp_path / "restricted-engine"
    restricted_root.mkdir()
    (restricted_root / "capabilities.json").write_text(
        json.dumps(
            {
                "version": 1,
                "engine": "mjlab_warp",
                "components": ["joint_pos", "joint_position", "constant_reward", "time_out"],
                "plugins": False,
                "scene": {
                    "supported": ["physics.timestep", "physics.gravity", "robot_init", "obstacles"],
                    "max_box_obstacles": 8,
                },
                "decimation": 4,
            }
        ),
        encoding="utf-8",
    )

    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    original_settings = client.app.state.settings
    try:
        client.app.state.settings = replace(original_settings, engine_root=restricted_root)
        resp = client.post(
            f"/api/v1/experiments/{ids['experiment_id']}/runs",
            json={"kind": kind, "created_by": "gui"},
        )
        assert resp.status_code == 201, resp.text
        run = resp.json()
        _assert_rejected_run(run, expected_code="UNSUPPORTED_BY_ENGINE", expected_target="contact")
        assert started == [], "engine subprocess must never be started for unsupported tasks"

        # Also verify persisted state on GET /runs/{id}.
        fetched = client.get(f"/api/v1/runs/{run['id']}").json()
        _assert_rejected_run(fetched, expected_code="UNSUPPORTED_BY_ENGINE", expected_target="contact")
    finally:
        client.app.state.settings = original_settings


def test_remaining_builtin_components_and_scene_randomization_pass_capability_gate() -> None:
    snapshot = {
        "commands": [],
        "observations": [
            {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
            {"name": "c", "component_type": "contact", "params": {"body_names": ["base"]}},
            {"name": "s", "component_type": "sensor_reading", "params": {"sensor_names": ["imu"]}},
        ],
        "actions": [
            {"name": "eff", "component_type": "joint_effort", "params": {"actuator_names": ["hip_motor"]}},
        ],
        "rewards": [
            {"name": "torq", "component_type": "joint_torques_l2", "params": {"actuator_names": ["hip_motor"]}},
            {"name": "bad_c", "component_type": "undesired_contacts", "params": {"body_names": ["base"]}},
        ],
        "terminations": [{"name": "t", "component_type": "time_out", "params": {"max_episode_steps": 100}}],
        "events": [],
        "randomization": [
            {
                "name": "fric",
                "component_type": "joint_friction_randomize",
                "params": {"joint_names": ["hip"], "friction_scale": [0.5, 1.5]},
            },
            {
                "name": "gain",
                "component_type": "actuator_gain_randomize",
                "params": {"actuator_names": ["hip_motor"], "gain_scale": [0.8, 1.2]},
            },
        ],
        "curriculum": [
            {
                "name": "curr",
                "component_type": "reward_weight_curriculum",
                "params": {
                    "target_name": "torq",
                    "start_weight": -0.001,
                    "end_weight": -0.05,
                    "start_iteration": 0,
                    "end_iteration": 50,
                },
            },
        ],
        "scene": {
            "ground": {"size_x": 10.0, "size_y": 10.0, "friction": 1.0},
            "reset": {"fall_height": -0.1, "max_episode_steps": None},
            "randomization": {
                "friction_range": [0.5, 1.2],
                "robot_xy_range": [-0.2, 0.2],
                "gravity_z_range": [-10.5, -9.0],
            },
            "target": None,
        },
    }
    assert check_task_capabilities(snapshot) is None


def test_unknown_scene_randomization_key_and_invalid_range_rejected() -> None:
    base_snapshot = {
        "commands": [],
        "observations": [{"name": "q", "component_type": "joint_pos", "params": {}}],
        "actions": [{"name": "a", "component_type": "joint_position", "params": {}}],
        "rewards": [{"name": "r", "component_type": "constant_reward", "params": {}}],
        "terminations": [{"name": "t", "component_type": "time_out", "params": {}}],
        "events": [],
        "randomization": [],
        "curriculum": [],
    }
    unknown = dict(base_snapshot, scene={"randomization": {"mass_range": [0.8, 1.2]}})
    rej = check_task_capabilities(unknown)
    assert rej is not None
    assert rej.code == "UNSUPPORTED_BY_ENGINE"
    assert rej.target == "scene.randomization.mass_range"

    negative_fric = dict(base_snapshot, scene={"randomization": {"friction_range": [-0.5, 1.0]}})
    rej_neg = check_task_capabilities(negative_fric)
    assert rej_neg is not None
    assert rej_neg.code == "UNSUPPORTED_BY_ENGINE"
    assert rej_neg.target == "scene.randomization.friction_range"


def test_train_rejected_even_when_completed_smoke_exists(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    plugin_ref = "plugin://custom_obs.py"
    ids = _seed_experiment(
        client,
        observations=[
            {"name": "custom_obs", "component_type": plugin_ref, "params": {}},
        ],
    )
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=ids["experiment_id"],
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": ids["project_id"]},
                dependency_versions={},
                created_by="gui",
            )
        )

    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": "train", "created_by": "gui"},
    )
    assert resp.status_code == 201, resp.text
    _assert_rejected_run(resp.json(), expected_code="UNSUPPORTED_BY_ENGINE", expected_target=plugin_ref)
    assert started == []


def test_plugin_component_rejected_before_engine_launch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    plugin_ref = "plugin://custom_reward.py"
    ids = _seed_experiment(
        client,
        rewards=[{"name": "custom", "component_type": plugin_ref, "params": {}, "weight": 1.0}],
    )
    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": "smoke", "created_by": "gui"},
    )
    assert resp.status_code == 201, resp.text
    _assert_rejected_run(resp.json(), expected_code="UNSUPPORTED_BY_ENGINE", expected_target=plugin_ref)
    assert started == []


def test_unknown_component_rejected_with_unknown_component_code(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(
        client,
        rewards=[{"name": "mystery", "component_type": "not_in_registry", "params": {}, "weight": 1.0}],
    )
    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": "smoke", "created_by": "gui"},
    )
    assert resp.status_code == 201, resp.text
    _assert_rejected_run(resp.json(), expected_code="UNKNOWN_COMPONENT", expected_target="not_in_registry")
    assert started == []


@pytest.mark.parametrize(
    ("scene", "expected_target"),
    [
        (TaskScene(ground=SceneGround(friction=1.25)), "scene.ground.friction"),
        (
            TaskScene(target=SceneTarget(mode="position", position=SceneVec3(x=1.0, y=0.0, z=0.0))),
            "scene.target",
        ),
    ],
)
def test_unsupported_scene_fields_rejected_before_engine_launch(
    client,
    monkeypatch,
    scene: TaskScene,
    expected_target: str,
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(client, scene=scene)
    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": "smoke", "created_by": "gui"},
    )
    assert resp.status_code == 201, resp.text
    _assert_rejected_run(resp.json(), expected_code="UNSUPPORTED_BY_ENGINE", expected_target=expected_target)
    assert started == []


def test_supported_friction_and_fall_height_pass_capability_gate() -> None:
    snapshot = {
        "commands": [],
        "observations": [{"name": "q", "component_type": "joint_pos", "params": {}}],
        "actions": [{"name": "a", "component_type": "joint_position", "params": {}}],
        "rewards": [{"name": "r", "component_type": "constant_reward", "params": {}}],
        "terminations": [{"name": "t", "component_type": "time_out", "params": {}}],
        "events": [],
        "randomization": [],
        "curriculum": [],
        "scene": {
            "ground": {"size_x": 10.0, "size_y": 10.0, "friction": 1.0},
            "reset": {"fall_height": -0.1, "max_episode_steps": None},
        },
    }
    assert check_task_capabilities(snapshot) is None


def test_more_than_8_obstacles_rejected() -> None:
    snapshot = {
        "commands": [],
        "observations": [{"name": "q", "component_type": "joint_pos", "params": {}}],
        "actions": [{"name": "a", "component_type": "joint_position", "params": {}}],
        "rewards": [{"name": "r", "component_type": "constant_reward", "params": {}}],
        "terminations": [{"name": "t", "component_type": "time_out", "params": {}}],
        "events": [],
        "randomization": [],
        "curriculum": [],
        "scene": {
            "obstacles": [{"name": f"box_{i}"} for i in range(9)],
        },
    }
    rejection = check_task_capabilities(snapshot)
    assert rejection is not None
    assert rejection.code == "UNSUPPORTED_BY_ENGINE"
    assert rejection.target == "scene.obstacles"


def test_missing_and_corrupt_capabilities_json_fail_closed(client, monkeypatch, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(client)
    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    empty_engine_root = tmp_path / "empty-engine"
    empty_engine_root.mkdir()
    original_settings = client.app.state.settings
    try:
        client.app.state.settings = replace(original_settings, engine_root=empty_engine_root)
        resp = client.post(
            f"/api/v1/experiments/{ids['experiment_id']}/runs",
            json={"kind": "smoke", "created_by": "gui"},
        )
        assert resp.status_code == 201, resp.text
        _assert_rejected_run(resp.json(), expected_code="UNSUPPORTED_BY_ENGINE", expected_target="capabilities.json")
        assert started == []

        (empty_engine_root / "capabilities.json").write_text("{not valid json", encoding="utf-8")
        resp_bad = client.post(
            f"/api/v1/experiments/{ids['experiment_id']}/runs",
            json={"kind": "smoke", "created_by": "gui"},
        )
        assert resp_bad.status_code == 201, resp_bad.text
        _assert_rejected_run(
            resp_bad.json(),
            expected_code="UNSUPPORTED_BY_ENGINE",
            expected_target="capabilities.json",
        )
        assert started == []
    finally:
        client.app.state.settings = original_settings


@pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")
def test_supported_components_and_supported_scene_reach_engine_launch(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    supported_scene = TaskScene(
        physics=ScenePhysics(timestep=0.002, gravity=SceneVec3(x=0.0, y=0.0, z=-9.8)),
        robot_init=SceneRobotInit(
            position=SceneVec3(x=0.1, y=-0.1, z=0.4),
            joint_positions={"hip": 0.15},
        ),
        obstacles=[
            SceneBoxObstacle(name="crate_1", position=SceneVec3(x=1.0, y=0.0, z=0.25)),
            SceneBoxObstacle(name="crate_2", position=SceneVec3(x=-1.0, y=0.5, z=0.25)),
        ],
        randomization=SceneRandomization(
            friction_range=[0.6, 1.2],
            robot_xy_range=[-0.15, 0.15],
            gravity_z_range=[-10.2, -9.4],
        ),
    )
    ids = _seed_experiment(
        client,
        observations=[
            {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
            {"name": "c", "component_type": "contact", "params": {"body_names": ["base"]}},
        ],
        actions=[
            {"name": "a", "component_type": "joint_effort", "params": {"actuator_names": ["hip_motor"]}},
        ],
        rewards=[
            {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0},
            {"name": "torq", "component_type": "joint_torques_l2", "params": {"actuator_names": ["hip_motor"]}, "weight": -0.01},
            {"name": "bad_c", "component_type": "undesired_contacts", "params": {"body_names": ["base"]}, "weight": -1.0},
        ],
        randomization=[
            {"name": "fric", "component_type": "joint_friction_randomize", "params": {"joint_names": ["hip"]}},
            {"name": "gain", "component_type": "actuator_gain_randomize", "params": {"actuator_names": ["hip_motor"]}},
        ],
        curriculum=[
            {
                "name": "curr",
                "component_type": "reward_weight_curriculum",
                "params": {
                    "target_name": "torq",
                    "start_weight": -0.001,
                    "end_weight": -0.05,
                    "start_iteration": 0,
                    "end_iteration": 10,
                },
            },
        ],
        scene=supported_scene,
        control_dt=0.008,
        decimation=4,
    )

    worker = tmp_path / "ok_worker.py"
    worker.write_text(
        """
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
(out / "metrics.jsonl").write_text(json.dumps({"iteration": 1, "reward": 1.0, "episode_length": 5.0, "fps": 100.0}) + "\\n", encoding="utf-8")
(out / "result.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
""",
        encoding="utf-8",
    )

    from orbit_backend.training import service as training_service

    original = training_service.ExperimentService._build_engine_argv
    launched: list[Path] = []

    def _fake_build(self, *, spec_path: Path, output_dir: Path) -> list[str]:
        launched.append(spec_path)
        return [sys.executable, str(worker), str(output_dir)]

    training_service.ExperimentService._build_engine_argv = _fake_build  # type: ignore[method-assign]
    try:
        smoke_resp = client.post(
            f"/api/v1/experiments/{ids['experiment_id']}/runs",
            json={"kind": "smoke", "created_by": "gui"},
        )
        assert smoke_resp.status_code == 201, smoke_resp.text
        smoke_run = smoke_resp.json()
        assert smoke_run["status"] in {"starting", "running", "completed"}
        for _ in range(100):
            body = client.get(f"/api/v1/runs/{smoke_run['id']}").json()
            if body["status"] == "completed":
                break
            time.sleep(0.05)
        assert body["status"] == "completed"

        train_resp = client.post(
            f"/api/v1/experiments/{ids['experiment_id']}/runs",
            json={"kind": "train", "created_by": "gui"},
        )
        assert train_resp.status_code == 201, train_resp.text
        train_run = train_resp.json()
        assert train_run["status"] in {"starting", "running", "completed"}
        for _ in range(100):
            tbody = client.get(f"/api/v1/runs/{train_run['id']}").json()
            if tbody["status"] == "completed":
                break
            time.sleep(0.05)
        assert tbody["status"] == "completed"
        assert len(launched) == 2
    finally:
        training_service.ExperimentService._build_engine_argv = original  # type: ignore[method-assign]


def test_approve_run_enforces_capability_gate_when_capabilities_missing(
    client, monkeypatch, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(client)
    # Seed a completed smoke run and a high-cost pending_approval train run.
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=ids["experiment_id"],
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": ids["project_id"]},
                dependency_versions={},
                created_by="gui",
            )
        )
    exp_high = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": "exp-approve-gate",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "num_envs": 512,
            "max_iterations": 100,
        },
    ).json()
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=exp_high["id"],
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": ids["project_id"]},
                dependency_versions={},
                created_by="gui",
            )
        )

    pending = client.post(
        f"/api/v1/experiments/{exp_high['id']}/runs",
        headers={"X-Orbit-Actor": "mcp"},
        json={"kind": "train", "created_by": "mcp"},
    )
    assert pending.status_code == 201, pending.text
    pending_run = pending.json()
    assert pending_run["status"] == "pending_approval"
    token = next(i["approval_token"] for i in client.get("/api/v1/approvals").json() if i["run_id"] == pending_run["id"])

    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    empty_root = tmp_path / "missing-caps-approve"
    empty_root.mkdir()
    original_settings = client.app.state.settings
    try:
        client.app.state.settings = replace(original_settings, engine_root=empty_root)
        approved = client.post(
            f"/api/v1/runs/{pending_run['id']}/approve",
            headers={"X-Orbit-Actor": "gui"},
            json={"actor": "gui", "approval_token": token},
        )
        assert approved.status_code == 200, approved.text
        _assert_rejected_run(
            approved.json(),
            expected_code="UNSUPPORTED_BY_ENGINE",
            expected_target="capabilities.json",
        )
        assert started == []
    finally:
        client.app.state.settings = original_settings


def test_static_validation_and_cpu_debugger_unaffected_by_gpu_gate(client) -> None:  # type: ignore[no-untyped-def]
    project = client.post("/api/v1/projects", json={"name": "cpu-debug-proj"}).json()
    project_id = project["id"]
    model_resp = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "walker"},
        files={"file": ("walker.xml", MINIMAL_MJCF.encode("utf-8"), "application/xml")},
    )
    assert model_resp.status_code == 201, model_resp.text
    model_rev_id = model_resp.json()["revision_id"]

    task_resp = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "loco_with_base_lin_vel",
            "control_dt": 0.02,
            "decimation": 4,
            "observations": [
                {"name": "lin_vel", "component_type": "base_lin_vel", "params": {"body_name": "base"}},
                {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}},
            ],
            "actions": [
                {"name": "a", "component_type": "joint_position", "params": {"actuator_names": ["hip_motor"]}}
            ],
            "rewards": [
                {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
            ],
            "terminations": [
                {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 50}}
            ],
            "role_binding": {
                "base_body": "base",
                "controlled_joints": ["hip"],
                "actuators": ["hip_motor"],
                "contact_bodies": [],
                "pose_sensors": [],
                "target_sites": [],
            },
        },
    )
    assert task_resp.status_code == 201, task_resp.text
    task_body = task_resp.json()
    task_id = task_body["task_id"]
    task_rev_id = task_body["revision_id"]

    val_resp = client.post(
        f"/api/v1/tasks/{task_id}/revisions/{task_rev_id}/validate",
        json={"model_revision_id": model_rev_id},
    )
    assert val_resp.status_code == 200, val_resp.text
    assert val_resp.json()["status"] == "valid"

    dbg_resp = client.post(
        f"/api/v1/tasks/{task_id}/revisions/{task_rev_id}/debug/sessions",
        json={"model_revision_id": model_rev_id, "max_steps": 16},
    )
    assert dbg_resp.status_code == 201, dbg_resp.text
    session_id = dbg_resp.json()["session_id"]

    step_resp = client.post(
        f"/api/v1/task-debug/sessions/{session_id}/step",
        json={"steps": 1, "actions": [0.0]},
    )
    assert step_resp.status_code == 200, step_resp.text
    step_body = step_resp.json()
    assert step_body["step"] == 1
    assert step_body["observation_dim"] == 4


def test_constant_reward_inject_non_finite_rejected_before_gpu_launch(client, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(
        client,
        rewards=[
            {
                "name": "probe",
                "component_type": "constant_reward",
                "params": {"value": 0.0, "inject_non_finite": True},
                "weight": 1.0,
            }
        ],
    )
    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kwargs: started.append(kwargs),
    )

    resp = client.post(
        f"/api/v1/experiments/{ids['experiment_id']}/runs",
        json={"kind": "smoke", "created_by": "gui"},
    )
    assert resp.status_code == 201, resp.text
    _assert_rejected_run(
        resp.json(),
        expected_code="UNSUPPORTED_BY_ENGINE",
        expected_target="constant_reward.inject_non_finite",
    )
    assert started == []


def test_capability_gate_max_episode_steps_conflict_and_undesired_contacts_force_threshold() -> None:
    assert "force_threshold" in BUILTIN_COMPONENTS["undesired_contacts"].params_schema
    assert BUILTIN_COMPONENTS["undesired_contacts"].params_schema["force_threshold"].default == 1.0

    base_snapshot = {
        "commands": [],
        "observations": [{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}],
        "actions": [{"name": "a", "component_type": "joint_position", "params": {"actuator_names": ["hip_motor"]}}],
        "rewards": [
            {
                "name": "alive",
                "component_type": "constant_reward",
                "params": {"value": 1.0, "inject_non_finite": False},
            },
            {
                "name": "bad_c",
                "component_type": "undesired_contacts",
                "params": {"body_names": ["base"], "force_threshold": 2.5},
            },
        ],
        "terminations": [{"name": "t", "component_type": "time_out", "params": {"max_episode_steps": 100}}],
        "events": [],
        "randomization": [],
        "curriculum": [],
        "scene": {"reset": {"fall_height": -0.5, "max_episode_steps": 100}},
    }
    assert check_task_capabilities(base_snapshot) is None

    conflict = dict(base_snapshot, scene={"reset": {"fall_height": -0.5, "max_episode_steps": 250}})
    rej_conflict = check_task_capabilities(conflict)
    assert rej_conflict is not None
    assert rej_conflict.code == "UNSUPPORTED_BY_ENGINE"
    assert rej_conflict.target == "scene.reset.max_episode_steps"

    bad_thresh = dict(
        base_snapshot,
        rewards=[
            {
                "name": "bad_c",
                "component_type": "undesired_contacts",
                "params": {"body_names": ["base"], "force_threshold": 0.0},
            }
        ],
    )
    rej_thresh = check_task_capabilities(bad_thresh)
    assert rej_thresh is not None
    assert rej_thresh.code == "UNSUPPORTED_BY_ENGINE"
    assert rej_thresh.target == "undesired_contacts.force_threshold"


def test_capability_gate_rejects_backend_and_strict_numeric_violations() -> None:
    import math

    assert check_backend_id("mjlab_warp") is None
    rej_cpu = check_backend_id("mujoco_cpu")
    assert rej_cpu is not None
    assert rej_cpu.code == "UNSUPPORTED_BY_ENGINE"
    assert rej_cpu.target == "backend_id"

    base_snapshot = {
        "control_dt": 0.02,
        "decimation": 4,
        "commands": [
            {
                "name": "vel",
                "component_type": "uniform_velocity",
                "params": {"lin_vel_x": [-1.0, 1.0]},
            }
        ],
        "observations": [{"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["hip"]}}],
        "actions": [{"name": "a", "component_type": "joint_position", "params": {"actuator_names": ["hip_motor"]}}],
        "rewards": [
            {
                "name": "track",
                "component_type": "track_lin_vel_xy",
                "params": {"body_name": "base", "std": 0.5},
                "weight": 1.0,
            }
        ],
        "terminations": [
            {"name": "tilt", "component_type": "bad_orientation", "params": {"body_name": "base", "limit_angle": 1.0}},
            {"name": "t", "component_type": "time_out", "params": {"max_episode_steps": 100}},
        ],
        "events": [],
        "randomization": [],
        "curriculum": [],
        "scene": {
            "ground": {"size_x": 10.0, "size_y": 10.0, "friction": 1.0},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {"hip": 0.0},
            },
            "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
            "reset": {"fall_height": -0.5, "max_episode_steps": None},
            "randomization": {"friction_range": [0.5, 1.2], "gravity_z_range": None, "robot_xy_range": None},
            "obstacles": [],
            "target": None,
        },
    }
    assert check_task_capabilities(base_snapshot) is None

    cases = [
        # NaN / Inf in control_dt and timestep
        ({**base_snapshot, "control_dt": float("nan")}, "control_dt"),
        ({**base_snapshot, "control_dt": float("inf")}, "control_dt"),
        ({**base_snapshot, "control_dt": 0.05}, "control_dt"),
        ({**base_snapshot, "scene": {**base_snapshot["scene"], "physics": {"timestep": 0.0}}}, "scene.physics.timestep"),
        ({**base_snapshot, "scene": {**base_snapshot["scene"], "physics": {"timestep": float("nan")}}}, "scene.physics.timestep"),
        # Zero quaternion
        (
            {
                **base_snapshot,
                "scene": {
                    **base_snapshot["scene"],
                    "robot_init": {"orientation": {"w": 0.0, "x": 0.0, "y": 0.0, "z": 0.0}},
                },
            },
            "scene.robot_init.orientation",
        ),
        # Reversed command range & NaN command range
        (
            {
                **base_snapshot,
                "commands": [
                    {"name": "vel", "component_type": "uniform_velocity", "params": {"lin_vel_x": [1.0, -1.0]}}
                ],
            },
            "uniform_velocity.lin_vel_x",
        ),
        (
            {
                **base_snapshot,
                "commands": [
                    {"name": "vel", "component_type": "uniform_velocity", "params": {"lin_vel_x": [float("nan"), 1.0]}}
                ],
            },
            "uniform_velocity.lin_vel_x",
        ),
        # std <= 0 and limit_angle > pi
        (
            {
                **base_snapshot,
                "rewards": [
                    {"name": "track", "component_type": "track_lin_vel_xy", "params": {"body_name": "base", "std": 0.0}}
                ],
            },
            "track_lin_vel_xy.std",
        ),
        (
            {
                **base_snapshot,
                "terminations": [
                    {
                        "name": "tilt",
                        "component_type": "bad_orientation",
                        "params": {"body_name": "base", "limit_angle": math.pi + 0.5},
                    }
                ],
            },
            "bad_orientation.limit_angle",
        ),
        # Non-finite weight
        (
            {
                **base_snapshot,
                "rewards": [
                    {
                        "name": "track",
                        "component_type": "track_lin_vel_xy",
                        "params": {"body_name": "base", "std": 0.5},
                        "weight": float("inf"),
                    }
                ],
            },
            "track_lin_vel_xy.weight",
        ),
    ]
    for mutated, expected_target in cases:
        rej = check_task_capabilities(mutated)
        assert rej is not None, expected_target
        assert rej.code == "UNSUPPORTED_BY_ENGINE"
        assert rej.target == expected_target


@pytest.mark.parametrize("actor", ["gui", "cli", "mcp"])
@pytest.mark.parametrize(
    ("scenario", "expected_code"),
    [
        ("invalid_model_status", "MODEL_INVALID"),
        ("pending_model_status", "MODEL_INVALID"),
        ("cross_project_model", "MODEL_INVALID"),
        ("invalid_task_unknown_joint", "TASK_INVALID"),
        ("invalid_task_dt_mismatch", "TASK_INVALID"),
        ("unbound_role_binding", "ROLE_BINDING_UNBOUND"),
        ("invalid_role_binding", "ROLE_BINDING_INVALID"),
        ("mujoco_cpu_backend", "UNSUPPORTED_BY_ENGINE"),
        ("invalid_algorithm", "UNSUPPORTED_BY_ENGINE"),
    ],
)
def test_unified_preflight_gate_blocks_start_run_across_gui_cli_mcp(
    client,
    monkeypatch,
    actor: str,
    scenario: str,
    expected_code: str,
) -> None:  # type: ignore[no-untyped-def]
    from orbit_backend.domain import AlgorithmProfile, ExperimentSpec

    kwargs: dict[str, Any] = {}
    if scenario == "invalid_task_unknown_joint":
        kwargs["observations"] = [
            {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["ghost_joint"]}}
        ]
    elif scenario == "invalid_task_dt_mismatch":
        kwargs["control_dt"] = 0.05
        kwargs["decimation"] = 4
    elif scenario == "unbound_role_binding":
        kwargs["role_binding"] = {}
    elif scenario == "invalid_role_binding":
        kwargs["role_binding"] = {
            "base_body": "base",
            "controlled_joints": ["nonexistent_joint"],
            "actuators": ["hip_motor"],
            "contact_bodies": [],
            "pose_sensors": [],
            "target_sites": [],
        }
    elif scenario == "mujoco_cpu_backend":
        kwargs["backend_id"] = "mujoco_cpu"

    ids = _seed_experiment(client, **kwargs)

    # Create a high-cost experiment with completed smoke run so any bypass would hit pending_approval.
    algo_id = "ppo_default"
    model_rev_id = ids["model_revision_id"]
    with session_scope(client.app.state.session_factory) as session:
        if scenario == "invalid_model_status":
            Repository(session, ModelRevision).update(model_rev_id, validation_status="invalid")
        elif scenario == "pending_model_status":
            Repository(session, ModelRevision).update(model_rev_id, validation_status="pending")
        elif scenario == "cross_project_model":
            other_proj = client.post("/api/v1/projects", json={"name": "other-proj"}).json()
            other_model = client.post(
                f"/api/v1/projects/{other_proj['id']}/models",
                data={"created_by": "gui", "name": "foreign"},
                files={"file": ("robot.xml", MINIMAL_MJCF.encode("utf-8"), "application/xml")},
            )
            assert other_model.status_code == 201
            model_rev_id = other_model.json()["revision_id"]
        elif scenario == "invalid_algorithm":
            bad_algo = Repository(session, AlgorithmProfile).add(
                AlgorithmProfile(
                    id=f"ppo_bad_{actor}",
                    algorithm="rsl_rl_ppo",
                    hyperparameters={"learning_rate": 3e-4, "num_mini_batches": 4},
                )
            )
            algo_id = bad_algo.id

        high_spec = Repository(session, ExperimentSpec).add(
            ExperimentSpec(
                project_id=ids["project_id"],
                name=f"high-{scenario}-{actor}",
                model_revision_id=model_rev_id,
                task_revision_id=ids["task_revision_id"],
                backend_id="mujoco_cpu" if scenario == "mujoco_cpu_backend" else "mjlab_warp",
                algorithm_profile_id=algo_id,
                num_envs=512,
                max_iterations=100,
                save_interval=25,
            )
        )
        Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=high_spec.id,
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": ids["project_id"]},
                dependency_versions={},
                created_by="gui",
            )
        )
        high_exp_id = high_spec.id

    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kw: started.append(kw),
    )

    resp = client.post(
        f"/api/v1/experiments/{high_exp_id}/runs",
        headers={"X-Orbit-Actor": actor},
        json={"kind": "train", "created_by": actor},
    )
    assert resp.status_code == 201, resp.text
    run = resp.json()
    assert run["status"] == "failed", f"must not enter pending_approval or start ({scenario}/{actor})"
    assert run["spec_snapshot"]["error"]["code"] == expected_code
    assert started == [], "engine subprocess must never start when preflight gate fails"
    gpu_lock_file = client.app.state.settings.workspace / "locks" / "gpu.lock"
    assert not gpu_lock_file.exists(), "GPU lock must never be touched on preflight failure"


@pytest.mark.parametrize(
    ("mutation", "expected_code"),
    [
        ("invalid_model_status", "MODEL_INVALID"),
        ("invalid_task_snapshot", "TASK_INVALID"),
        ("unbound_role_binding", "ROLE_BINDING_UNBOUND"),
        ("invalid_role_binding", "ROLE_BINDING_INVALID"),
        ("mujoco_cpu_backend", "UNSUPPORTED_BY_ENGINE"),
        ("invalid_algorithm", "UNSUPPORTED_BY_ENGINE"),
    ],
)
def test_unified_preflight_gate_blocks_approve_run(
    client,
    monkeypatch,
    mutation: str,
    expected_code: str,
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_experiment(client)
    exp_high = client.post(
        f"/api/v1/projects/{ids['project_id']}/experiments",
        json={
            "name": f"approve-{mutation}",
            "model_revision_id": ids["model_revision_id"],
            "task_revision_id": ids["task_revision_id"],
            "num_envs": 512,
            "max_iterations": 100,
        },
    ).json()
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, ExperimentRun).add(
            ExperimentRun(
                experiment_spec_id=exp_high["id"],
                kind="smoke",
                status="completed",
                spec_snapshot={"project_id": ids["project_id"]},
                dependency_versions={},
                created_by="gui",
            )
        )

    pending = client.post(
        f"/api/v1/experiments/{exp_high['id']}/runs",
        headers={"X-Orbit-Actor": "mcp"},
        json={"kind": "train", "created_by": "mcp"},
    )
    assert pending.status_code == 201, pending.text
    pending_run = pending.json()
    assert pending_run["status"] == "pending_approval"
    token = next(i["approval_token"] for i in client.get("/api/v1/approvals").json() if i["run_id"] == pending_run["id"])

    with session_scope(client.app.state.session_factory) as session:
        row = Repository(session, ExperimentRun).get(pending_run["id"])
        assert row is not None
        mutated = dict(row.spec_snapshot)
        if mutation == "invalid_model_status":
            Repository(session, ModelRevision).update(ids["model_revision_id"], validation_status="invalid")
        elif mutation == "invalid_task_snapshot":
            task_copy = dict(mutated["task_revision"])
            task_copy["observations"] = [
                {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["ghost_joint"]}}
            ]
            mutated["task_revision"] = task_copy
            Repository(session, ExperimentRun).update(pending_run["id"], spec_snapshot=mutated)
        elif mutation == "unbound_role_binding":
            task_copy = dict(mutated["task_revision"])
            task_copy["role_binding"] = {
                "model_revision_id": None,
                "base_body": None,
                "controlled_joints": [],
                "actuators": [],
                "contact_bodies": [],
                "pose_sensors": [],
                "target_sites": [],
            }
            mutated["task_revision"] = task_copy
            Repository(session, ExperimentRun).update(pending_run["id"], spec_snapshot=mutated)
        elif mutation == "invalid_role_binding":
            task_copy = dict(mutated["task_revision"])
            task_copy["role_binding"] = {
                "model_revision_id": None,
                "base_body": "missing_body",
                "controlled_joints": ["hip"],
                "actuators": ["hip_motor"],
                "contact_bodies": [],
                "pose_sensors": [],
                "target_sites": [],
            }
            mutated["task_revision"] = task_copy
            Repository(session, ExperimentRun).update(pending_run["id"], spec_snapshot=mutated)
        elif mutation == "mujoco_cpu_backend":
            mutated["backend_id"] = "mujoco_cpu"
            Repository(session, ExperimentRun).update(pending_run["id"], spec_snapshot=mutated)
        elif mutation == "invalid_algorithm":
            mutated["algorithm"] = {
                "id": "ppo_default",
                "algorithm": "rsl_rl_ppo",
                "hyperparameters": {"learning_rate": -1.0},
            }
            Repository(session, ExperimentRun).update(pending_run["id"], spec_snapshot=mutated)

    started: list[Any] = []
    monkeypatch.setattr(
        client.app.state.training_orchestrator,
        "start_process",
        lambda **kw: started.append(kw),
    )

    approved = client.post(
        f"/api/v1/runs/{pending_run['id']}/approve",
        headers={"X-Orbit-Actor": "gui"},
        json={"actor": "gui", "approval_token": token},
    )
    assert approved.status_code == 200, approved.text
    body = approved.json()
    assert body["status"] == "failed"
    assert body["spec_snapshot"]["error"]["code"] == expected_code
    assert started == [], "engine subprocess must never start when approve_run preflight fails"
    gpu_lock_file = client.app.state.settings.workspace / "locks" / "gpu.lock"
    assert not gpu_lock_file.exists(), "GPU lock must never be touched on approve_run preflight failure"
