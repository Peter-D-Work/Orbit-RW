"""Task↔Model contract validation: portable walking template, refs, dimensions."""

from __future__ import annotations

from pathlib import Path

import mujoco
from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project, TaskComponentRef, TaskRevision
from orbit_backend.ids import new_id
from orbit_backend.mjcf.structure import extract_structure
from orbit_backend.tasks.hashing import task_content_sha256
from orbit_backend.tasks.validate import (
    bind_walking_template,
    validate_task_against_model,
    walking_task_template,
)

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"
PLACEHOLDER_SHA = "0" * 64


def _structure(folder: str) -> dict:
    path = FIXTURES / folder / "robot.xml"
    spec = mujoco.MjSpec.from_file(str(path))
    return extract_structure(spec, model=spec.compile())


def _base_body(folder: str) -> str:
    return {"quadruped": "trunk", "biped": "pelvis"}[folder]


def test_walking_template_binds_to_quadruped_and_biped() -> None:
    task_id = new_id("tsk")
    template = walking_task_template(task_id=task_id, content_sha256=PLACEHOLDER_SHA)

    for folder in ("quadruped", "biped"):
        bound = bind_walking_template(template, base_body=_base_body(folder))
        result = validate_task_against_model(bound, _structure(folder))
        assert result.status == "valid", (folder, result.diagnostics)
        assert result.action_dim is not None and result.action_dim > 0
        assert result.observation_dim is not None and result.observation_dim > result.action_dim


def test_unknown_joint_returns_precise_error() -> None:
    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        observations=[
            TaskComponentRef(
                name="bad_joints",
                component_type="joint_pos",
                params={"joint_names": ["does_not_exist"]},
            )
        ],
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={"actuator_names": ["*"]},
            )
        ],
        content_sha256=PLACEHOLDER_SHA,
    )
    result = validate_task_against_model(task, _structure("quadruped"))
    assert result.status == "invalid"
    codes = {item.code for item in result.diagnostics}
    assert "unknown_joint" in codes
    joint_errors = [item for item in result.diagnostics if item.code == "unknown_joint"]
    assert joint_errors[0].message == "joint 'does_not_exist' does not exist on the bound ModelRevision"
    assert "observations[0].bad_joints.params.joint_names" == joint_errors[0].target


def test_action_dimension_mismatch_returns_precise_error() -> None:
    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        actions=[
            TaskComponentRef(
                name="partial",
                component_type="joint_position",
                params={"actuator_names": ["fl_hip_motor"]},
            )
        ],
        content_sha256=PLACEHOLDER_SHA,
    )
    result = validate_task_against_model(task, _structure("quadruped"))
    assert result.status == "invalid"
    mismatch = next(item for item in result.diagnostics if item.code == "action_dim_mismatch")
    assert "action dimension 1" in mismatch.message
    assert "actuator count 5" in mismatch.message
    assert mismatch.target == "actions"


def test_unknown_component_type_rejected() -> None:
    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        rewards=[TaskComponentRef(name="x", component_type="not_a_real_reward", params={})],
        content_sha256=PLACEHOLDER_SHA,
    )
    result = validate_task_against_model(task, _structure("biped"))
    assert result.status == "invalid"
    assert any(item.code == "unknown_component_type" for item in result.diagnostics)


def test_plugin_component_validated_in_subprocess(tmp_path: Path) -> None:
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "custom_reward.py").write_text(
        "def compute(env):\n    return 1.0\n",
        encoding="utf-8",
    )
    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        rewards=[
            TaskComponentRef(
                name="custom",
                component_type="plugin://custom_reward:compute",
                params={},
                weight=1.0,
            )
        ],
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={"actuator_names": ["*"]},
            )
        ],
        content_sha256=PLACEHOLDER_SHA,
    )
    result = validate_task_against_model(task, _structure("biped"), plugins_root=plugins)
    assert result.status == "valid", result.diagnostics
    assert "plugin://custom_reward:compute" in result.plugin_hashes
    assert len(result.plugin_hashes["plugin://custom_reward:compute"]) == 64


def test_plugin_outside_whitelist_rejected_during_validation(tmp_path: Path) -> None:
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        rewards=[
            TaskComponentRef(
                name="evil",
                component_type="plugin://missing_mod:fn",
                params={},
            )
        ],
        content_sha256=PLACEHOLDER_SHA,
    )
    result = validate_task_against_model(task, _structure("biped"), plugins_root=plugins)
    assert result.status == "invalid"
    assert any(item.code == "plugin_not_found" for item in result.diagnostics)


def test_create_and_validate_task_api(client: TestClient) -> None:
    with session_scope(client.app.state.session_factory) as session:
        project = Repository(session, Project).add(Project(name="task-api"))
        project_id = project.id

    xml = (FIXTURES / "quadruped" / "robot.xml").read_bytes()
    imported = client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": "quad"},
        files={"file": ("robot.xml", xml, "application/octet-stream")},
    )
    assert imported.status_code == 201, imported.text
    model_revision_id = imported.json()["revision_id"]

    template = walking_task_template(task_id=new_id("tsk"), content_sha256=PLACEHOLDER_SHA)
    bound = bind_walking_template(template, base_body="trunk")
    create = client.post(
        f"/api/v1/projects/{project_id}/tasks",
        json={
            "name": "walk",
            "control_dt": bound.control_dt,
            "decimation": bound.decimation,
            "commands": [item.model_dump() for item in bound.commands],
            "observations": [item.model_dump() for item in bound.observations],
            "actions": [item.model_dump() for item in bound.actions],
            "rewards": [item.model_dump() for item in bound.rewards],
            "terminations": [item.model_dump() for item in bound.terminations],
            "events": [item.model_dump() for item in bound.events],
        },
    )
    assert create.status_code == 201, create.text
    body = create.json()
    assert body["content_sha256"]
    assert len(body["content_sha256"]) == 64

    validated = client.post(
        f"/api/v1/tasks/{body['task_id']}/revisions/{body['revision_id']}/validate",
        json={"model_revision_id": model_revision_id},
    )
    assert validated.status_code == 200, validated.text
    payload = validated.json()
    assert payload["status"] == "valid"
    assert payload["action_dim"] == 5
    assert payload["observation_dim"] > 5


def test_task_content_hash_is_stable() -> None:
    refs = [TaskComponentRef(name="a", component_type="time_out", params={"max_episode_steps": 10})]
    first = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=refs,
        events=[],
        randomization=[],
        curriculum=[],
    )
    second = task_content_sha256(
        control_dt=0.02,
        decimation=4,
        commands=[],
        observations=[],
        actions=[],
        rewards=[],
        terminations=refs,
        events=[],
        randomization=[],
        curriculum=[],
    )
    assert first == second
    assert len(first) == 64


MULTI_BODY_MULTI_SENSOR_XML = """<mujoco model="passive_and_sensors">
  <worldbody>
    <body name="base" pos="0 0 0.4">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="3.0" diaginertia="0.03 0.03 0.03"/>
      <geom name="base_col" type="box" size="0.12 0.1 0.05"/>
      <site name="imu_site" pos="0 0 0" size="0.01"/>
      <body name="leg_l" pos="0 0.1 0">
        <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip_l" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom name="leg_l_col" type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/>
        <site name="foot_site" pos="0 0 -0.2" size="0.015"/>
      </body>
      <body name="leg_r" pos="0 -0.1 0">
        <inertial pos="0 0 -0.1" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip_r" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom name="leg_r_col" type="capsule" fromto="0 0 0 0 0 -0.2" size="0.02"/>
      </body>
      <body name="passive_tail" pos="-0.15 0 0">
        <inertial pos="-0.05 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>
        <joint name="tail_passive" type="hinge" axis="0 1 0" range="-0.5 0.5"/>
        <geom name="tail_col" type="capsule" fromto="0 0 0 -0.1 0 0" size="0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="hip_l_motor" joint="hip_l" ctrlrange="-1 1"/>
    <motor name="hip_r_motor" joint="hip_r" ctrlrange="-1 1"/>
  </actuator>
  <sensor>
    <framequat name="orientation" objtype="site" objname="imu_site"/>
    <gyro name="imu_ang_vel" site="imu_site"/>
    <touch name="foot_touch" site="foot_site"/>
  </sensor>
</mujoco>
"""


def test_sensor_reading_uses_real_compiled_dimensions_and_rejects_missing_dim() -> None:
    spec = mujoco.MjSpec.from_string(MULTI_BODY_MULTI_SENSOR_XML)
    compiled_structure = extract_structure(spec, model=spec.compile())
    uncompiled_structure = extract_structure(spec)

    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        observations=[
            TaskComponentRef(
                name="imu_and_touch",
                component_type="sensor_reading",
                params={"sensor_names": ["orientation", "imu_ang_vel", "foot_touch"]},
            ),
        ],
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={"actuator_names": ["*"]},
            )
        ],
        content_sha256=PLACEHOLDER_SHA,
    )

    valid = validate_task_against_model(task, compiled_structure)
    assert valid.status == "valid", valid.diagnostics
    # framequat(4) + gyro(3) + touch(1) = 8 (not 3)
    assert valid.observation_dim == 8
    assert valid.action_dim == 2

    missing_dim = validate_task_against_model(task, uncompiled_structure)
    assert missing_dim.status == "invalid"
    assert missing_dim.observation_dim is None
    assert any(item.code == "missing_sensor_dim" for item in missing_dim.diagnostics)


def test_star_expansion_honors_role_binding_and_matches_debugger() -> None:
    from orbit_backend.tasks.binding import TaskRoleBinding
    from orbit_backend.tasks.debug import TaskDebugSession
    from orbit_backend.tasks.scene import default_task_scene

    spec = mujoco.MjSpec.from_string(MULTI_BODY_MULTI_SENSOR_XML)
    mj_model = spec.compile()
    structure = extract_structure(spec, model=mj_model)

    # Role binding excludes passive hinge joint `tail_passive`, extra body `passive_tail`,
    # and extra sensor `foot_touch`.
    binding = TaskRoleBinding(
        base_body="base",
        controlled_joints=["hip_l", "hip_r"],
        actuators=["hip_l_motor", "hip_r_motor"],
        contact_bodies=["leg_l", "leg_r"],
        pose_sensors=["orientation", "imu_ang_vel"],
    )
    task = TaskRevision(
        task_id=new_id("tsk"),
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        observations=[
            TaskComponentRef(name="q", component_type="joint_pos", params={"joint_names": ["*"]}),
            TaskComponentRef(name="qd", component_type="joint_vel", params={"joint_names": ["*"]}),
            TaskComponentRef(name="contacts", component_type="contact", params={"body_names": ["*"]}),
            TaskComponentRef(name="imu", component_type="sensor_reading", params={"sensor_names": ["*"]}),
            TaskComponentRef(name="prev_act", component_type="last_action", params={}),
        ],
        actions=[
            TaskComponentRef(
                name="act",
                component_type="joint_position",
                params={"actuator_names": ["*"]},
            )
        ],
        role_binding=binding,
        content_sha256=PLACEHOLDER_SHA,
    )

    validated = validate_task_against_model(task, structure)
    assert validated.status == "valid", validated.diagnostics
    # q(2) + qd(2) + contacts(2) + imu(4+3=7) + prev_act(2) = 15
    assert validated.observation_dim == 15
    assert validated.action_dim == 2

    dbg = TaskDebugSession(
        model_id="mdl_test",
        model_revision_id="mrev_test",
        task_id=task.task_id,
        task_revision_id=task.id,
        task=task,
        scene=default_task_scene(),
        binding=binding,
        model=mj_model,
    )
    snap = dbg.snapshot()
    assert snap["observation_dim"] == validated.observation_dim == 15
    assert len(snap["observation_vector"]) == 15

    # When contact_bodies and pose_sensors are empty, ["*"] falls back to all non-world bodies
    # (4: base, leg_l, leg_r, passive_tail) and all sensors (4+3+1=8).
    fallback_binding = TaskRoleBinding(
        base_body="base",
        controlled_joints=["hip_l", "hip_r"],
        actuators=["hip_l_motor", "hip_r_motor"],
        contact_bodies=[],
        pose_sensors=[],
    )
    fallback_task = task.model_copy(update={"role_binding": fallback_binding})
    fallback_val = validate_task_against_model(fallback_task, structure)
    assert fallback_val.status == "valid", fallback_val.diagnostics
    # q(2) + qd(2) + contacts(4 non-world bodies) + imu(4+3+1=8) + prev_act(2) = 18
    assert fallback_val.observation_dim == 18

    fallback_dbg = TaskDebugSession(
        model_id="mdl_test",
        model_revision_id="mrev_test",
        task_id=fallback_task.task_id,
        task_revision_id=fallback_task.id,
        task=fallback_task,
        scene=default_task_scene(),
        binding=fallback_binding,
        model=mj_model,
    )
    assert fallback_dbg.snapshot()["observation_dim"] == fallback_val.observation_dim == 18


def test_task_validator_rejects_non_finite_ranges_bounds_curriculum_and_dt_mismatch() -> None:
    import math
    from orbit_backend.tasks.scene import ScenePhysics, TaskScene

    structure = _structure("quadruped")

    def _base_task(**overrides):
        kwargs = dict(
            task_id=new_id("tsk"),
            revision_number=1,
            control_dt=0.02,
            decimation=4,
            commands=[
                TaskComponentRef(name="vel", component_type="uniform_velocity", params={})
            ],
            observations=[
                TaskComponentRef(
                    name="q", component_type="joint_pos", params={"joint_names": ["*"]}
                )
            ],
            actions=[
                TaskComponentRef(
                    name="act",
                    component_type="joint_position",
                    params={"actuator_names": ["*"]},
                )
            ],
            rewards=[
                TaskComponentRef(
                    name="track",
                    component_type="track_lin_vel_xy",
                    params={"body_name": "trunk", "std": 0.5},
                    weight=1.0,
                )
            ],
            terminations=[
                TaskComponentRef(
                    name="tilt",
                    component_type="bad_orientation",
                    params={"body_name": "trunk", "limit_angle": 1.0},
                ),
                TaskComponentRef(
                    name="timeout",
                    component_type="time_out",
                    params={"max_episode_steps": 100},
                ),
            ],
            events=[
                TaskComponentRef(
                    name="reset_j",
                    component_type="reset_joints",
                    params={"joint_names": ["*"], "position_range": [-0.1, 0.1]},
                )
            ],
            randomization=[],
            curriculum=[],
            content_sha256=PLACEHOLDER_SHA,
        )
        kwargs.update(overrides)
        return TaskRevision(**kwargs)

    # Baseline is valid
    assert validate_task_against_model(_base_task(), structure).status == "valid"

    # Non-finite float and float_list params
    for bad in (float("nan"), float("inf"), float("-inf")):
        res_std = validate_task_against_model(
            _base_task(
                rewards=[
                    TaskComponentRef(
                        name="track",
                        component_type="track_lin_vel_xy",
                        params={"body_name": "trunk", "std": bad},
                        weight=1.0,
                    )
                ]
            ),
            structure,
        )
        assert res_std.status == "invalid"
        assert any(d.code == "non_finite_param" for d in res_std.diagnostics)

        res_list = validate_task_against_model(
            _base_task(
                commands=[
                    TaskComponentRef(
                        name="vel",
                        component_type="uniform_velocity",
                        params={"lin_vel_x": [bad, 1.0]},
                    )
                ]
            ),
            structure,
        )
        assert res_list.status == "invalid"
        assert any(d.code == "non_finite_param" for d in res_list.diagnostics)

    # Reversed ranges & wrong lengths & negative scale ranges
    bad_range_cases = [
        dict(
            commands=[
                TaskComponentRef(
                    name="vel",
                    component_type="uniform_velocity",
                    params={"lin_vel_x": [1.0, -1.0]},
                )
            ]
        ),
        dict(
            commands=[
                TaskComponentRef(
                    name="vel",
                    component_type="uniform_velocity",
                    params={"lin_vel_y": [0.5]},
                )
            ]
        ),
        dict(
            commands=[
                TaskComponentRef(
                    name="vel",
                    component_type="uniform_velocity",
                    params={"ang_vel_z": [2.0, -2.0]},
                )
            ]
        ),
        dict(
            events=[
                TaskComponentRef(
                    name="reset_j",
                    component_type="reset_joints",
                    params={"joint_names": ["*"], "position_range": [0.2, -0.2]},
                )
            ]
        ),
        dict(
            randomization=[
                TaskComponentRef(
                    name="fric",
                    component_type="joint_friction_randomize",
                    params={"joint_names": ["*"], "friction_scale": [-0.1, 1.0]},
                )
            ]
        ),
        dict(
            randomization=[
                TaskComponentRef(
                    name="gain",
                    component_type="actuator_gain_randomize",
                    params={"actuator_names": ["*"], "gain_scale": [1.2, 0.8]},
                )
            ]
        ),
    ]
    for overrides in bad_range_cases:
        res = validate_task_against_model(_base_task(**overrides), structure)
        assert res.status == "invalid", overrides
        assert any(d.code == "invalid_range" for d in res.diagnostics), res.diagnostics

    # std <= 0, force_threshold <= 0, limit_angle <= 0 or > pi, max_episode_steps < 1
    out_of_range_cases = [
        dict(
            rewards=[
                TaskComponentRef(
                    name="track",
                    component_type="track_lin_vel_xy",
                    params={"body_name": "trunk", "std": 0.0},
                )
            ]
        ),
        dict(
            rewards=[
                TaskComponentRef(
                    name="track_yaw",
                    component_type="track_ang_vel_z",
                    params={"body_name": "trunk", "std": -0.25},
                )
            ]
        ),
        dict(
            rewards=[
                TaskComponentRef(
                    name="bad_c",
                    component_type="undesired_contacts",
                    params={"body_names": ["trunk"], "force_threshold": 0.0},
                )
            ]
        ),
        dict(
            terminations=[
                TaskComponentRef(
                    name="tilt",
                    component_type="bad_orientation",
                    params={"body_name": "trunk", "limit_angle": 0.0},
                )
            ]
        ),
        dict(
            terminations=[
                TaskComponentRef(
                    name="tilt",
                    component_type="bad_orientation",
                    params={"body_name": "trunk", "limit_angle": math.pi + 0.1},
                )
            ]
        ),
        dict(
            terminations=[
                TaskComponentRef(
                    name="timeout",
                    component_type="time_out",
                    params={"max_episode_steps": 0},
                )
            ]
        ),
    ]
    for overrides in out_of_range_cases:
        res = validate_task_against_model(_base_task(**overrides), structure)
        assert res.status == "invalid", overrides
        assert any(d.code == "param_out_of_range" for d in res.diagnostics), res.diagnostics

    # Dangling curriculum target_name & invalid iteration order
    res_dangling = validate_task_against_model(
        _base_task(
            curriculum=[
                TaskComponentRef(
                    name="curr",
                    component_type="reward_weight_curriculum",
                    params={
                        "target_name": "nonexistent_reward",
                        "start_weight": 0.0,
                        "end_weight": 1.0,
                        "start_iteration": 0,
                        "end_iteration": 10,
                    },
                )
            ]
        ),
        structure,
    )
    assert res_dangling.status == "invalid"
    assert any(d.code == "unknown_reward_target" for d in res_dangling.diagnostics)

    res_neg_start = validate_task_against_model(
        _base_task(
            curriculum=[
                TaskComponentRef(
                    name="curr",
                    component_type="reward_weight_curriculum",
                    params={
                        "target_name": "track",
                        "start_weight": 0.0,
                        "end_weight": 1.0,
                        "start_iteration": -1,
                        "end_iteration": 10,
                    },
                )
            ]
        ),
        structure,
    )
    assert res_neg_start.status == "invalid"
    assert any(d.code == "param_out_of_range" for d in res_neg_start.diagnostics)

    res_bad_end = validate_task_against_model(
        _base_task(
            curriculum=[
                TaskComponentRef(
                    name="curr",
                    component_type="reward_weight_curriculum",
                    params={
                        "target_name": "track",
                        "start_weight": 0.0,
                        "end_weight": 1.0,
                        "start_iteration": 10,
                        "end_iteration": 5,
                    },
                )
            ]
        ),
        structure,
    )
    assert res_bad_end.status == "invalid"
    assert any(d.code == "param_out_of_range" for d in res_bad_end.diagnostics)

    # control_dt != scene.physics.timestep * decimation
    res_dt = validate_task_against_model(
        _base_task(
            control_dt=0.05,
            decimation=4,
            scene=TaskScene(physics=ScenePhysics(timestep=0.005)),
        ),
        structure,
    )
    assert res_dt.status == "invalid"
    assert any(d.code == "control_dt_mismatch" for d in res_dt.diagnostics)

    # Matching custom timestep * decimation == control_dt passes
    res_dt_ok = validate_task_against_model(
        _base_task(
            control_dt=0.01,
            decimation=5,
            scene=TaskScene(physics=ScenePhysics(timestep=0.002)),
        ),
        structure,
    )
    assert res_dt_ok.status == "valid", res_dt_ok.diagnostics
