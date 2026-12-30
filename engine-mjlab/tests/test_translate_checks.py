"""CPU-only translation-table / scene checks (must not import mjlab / torch / warp)."""

from __future__ import annotations

import ast
import struct
import sys
from pathlib import Path

import mujoco
import pytest

from orbit_engine_mjlab.smoke_spec import BUILTIN_COMPONENT_TYPES, SpecRejected, extract_mjcf_names
from orbit_engine_mjlab.translate_checks import (
    DEFAULT_MAX_EPISODE_STEPS,
    SceneRandomizationRanges,
    check_constant_reward_gpu_params,
    collect_mjcf_assets,
    compute_curriculum_weight,
    float_pair,
    parse_finite_float,
    parse_limit_angle,
    parse_positive_float,
    parse_quat,
    parse_reward_weight_curriculum,
    parse_scale_range,
    parse_scene_randomization,
    parse_vec3,
    reject_unsupported_scene_fields,
    resolve_decimation,
    resolve_max_episode_steps,
    resolve_reset_root_body,
    resolve_target_body,
)

from orbit_engine_mjlab.gait_params import GAIT_PARAMS
from orbit_engine_mjlab.dr_params import DR_EVENT_PARAMS
from orbit_engine_mjlab.pose_params import POSE_REWARD_PARAMS

ALL_BUILTIN_COMPONENTS = frozenset(
    {
        "reset_pose_mixture",
        "push_root_velocity",
        "event_param_curriculum",
        "orientation_progress",
        "height_progress",
        "upward_velocity",
        "state_condition_penalty",
        "recovery_success_bonus",
        "joint_pos",
        "joint_position",
        "joint_effort",
        "constant_reward",
        "time_out",
        "uniform_velocity",
        "uniform_vector",
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "joint_vel",
        "last_action",
        "velocity_commands",
        "vector_commands",
        "contact",
        "sensor_reading",
        "track_lin_vel_xy",
        "track_ang_vel_z",
        "flat_orientation_l2",
        "action_rate_l2",
        "action_over_limit",
        "joint_torques_l2",
        "undesired_contacts",
        "termination_penalty",
        "bad_orientation",
        "illegal_contact",
        "reset_root_state",
        "reset_joints",
        "joint_friction_randomize",
        "actuator_gain_randomize",
        "actuator_dynamics_randomize",
        "action_scale_randomize",
        "reward_weight_curriculum",
        "reward_weight_stage_curriculum",
        "command_param_curriculum",
        "imu_ang_vel",
        "imu_projected_gravity",
        "foot_height",
        "foot_air_time",
        "foot_contact",
        "foot_contact_forces",
        *GAIT_PARAMS,
        *POSE_REWARD_PARAMS,
        *DR_EVENT_PARAMS,
    }
)


def _extract_translator_supported_components(translate_path: Path) -> set[str]:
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


def test_translator_ast_covers_all_builtin_components() -> None:
    translate_path = Path(__file__).resolve().parents[1] / "src" / "orbit_engine_mjlab" / "translate.py"
    found = _extract_translator_supported_components(translate_path)
    assert found == ALL_BUILTIN_COMPONENTS
    assert found == BUILTIN_COMPONENT_TYPES


def test_resolve_decimation_reads_task_field() -> None:
    assert resolve_decimation({"decimation": 4, "control_dt": 0.02}, timestep=0.005) == 4
    assert resolve_decimation({"decimation": 8, "control_dt": 0.04}, timestep=0.005) == 8


def test_resolve_decimation_rejects_control_dt_mismatch() -> None:
    with pytest.raises(SpecRejected) as excinfo:
        resolve_decimation({"decimation": 4, "control_dt": 0.01}, timestep=0.005)
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "decimation"


def test_scene_randomization_supported_fields_and_nulls() -> None:
    assert parse_scene_randomization({}) == SceneRandomizationRanges()
    assert parse_scene_randomization(
        {"randomization": {"friction_range": None, "robot_xy_range": None, "gravity_z_range": None}}
    ) == SceneRandomizationRanges()

    parsed = parse_scene_randomization(
        {
            "randomization": {
                "friction_range": [0.5, 1.2],
                "robot_xy_range": [-0.3, 0.3],
                "gravity_z_range": [-10.2, -9.4],
            }
        }
    )
    assert parsed == SceneRandomizationRanges(
        friction_range=(0.5, 1.2),
        robot_xy_range=(-0.3, 0.3),
        gravity_z_range=(-10.2, -9.4),
    )

    partial = parse_scene_randomization({"randomization": {"gravity_z_range": [-10.0, -9.5]}})
    assert partial == SceneRandomizationRanges(
        friction_range=None,
        robot_xy_range=None,
        gravity_z_range=(-10.0, -9.5),
    )
    reject_unsupported_scene_fields(
        {
            "ground": {"friction": 1.0},
            "randomization": {
                "friction_range": [0.5, 1.2],
                "robot_xy_range": [-0.2, 0.2],
                "gravity_z_range": [-10.5, -9.0],
            },
        }
    )


def test_reject_unknown_randomization_invalid_ranges_and_target() -> None:
    with pytest.raises(SpecRejected) as excinfo:
        reject_unsupported_scene_fields({"randomization": {"mass_range": [0.8, 1.2]}})
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "scene.randomization.mass_range"

    with pytest.raises(SpecRejected) as exc_neg:
        reject_unsupported_scene_fields({"randomization": {"friction_range": [-0.2, 1.0]}})
    assert exc_neg.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_neg.value.target == "scene.randomization.friction_range"

    with pytest.raises(SpecRejected) as exc_inv:
        reject_unsupported_scene_fields({"randomization": {"gravity_z_range": [-9.0, -10.5]}})
    assert exc_inv.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_inv.value.target == "scene.randomization.gravity_z_range"

    with pytest.raises(SpecRejected) as excinfo2:
        reject_unsupported_scene_fields({"target": {"mode": "position", "position": {"x": 1.0}}})
    assert excinfo2.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo2.value.target == "scene.target"


def test_parse_scale_range_and_reward_weight_curriculum() -> None:
    assert parse_scale_range(None, default=(0.5, 1.5), field_name="friction_scale") == (0.5, 1.5)
    assert parse_scale_range([0.7, 1.3], default=(0.5, 1.5), field_name="friction_scale") == (0.7, 1.3)
    with pytest.raises(SpecRejected) as exc_scale:
        parse_scale_range([-0.1, 1.0], default=(0.5, 1.5), field_name="gain_scale")
    assert exc_scale.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_scale.value.target == "gain_scale"

    schedule = parse_reward_weight_curriculum(
        {
            "target_name": "torque_pen",
            "start_weight": -0.001,
            "end_weight": -0.05,
            "start_iteration": 2,
            "end_iteration": 12,
        },
        reward_names={"torque_pen", "alive"},
        steps_per_iteration=24,
    )
    assert schedule.start_step == 48
    assert schedule.end_step == 288
    assert compute_curriculum_weight(
        0,
        start_weight=schedule.start_weight,
        end_weight=schedule.end_weight,
        start_step=schedule.start_step,
        end_step=schedule.end_step,
    ) == pytest.approx(-0.001)
    assert compute_curriculum_weight(
        168,
        start_weight=schedule.start_weight,
        end_weight=schedule.end_weight,
        start_step=schedule.start_step,
        end_step=schedule.end_step,
    ) == pytest.approx(-0.0255)
    assert compute_curriculum_weight(
        500,
        start_weight=schedule.start_weight,
        end_weight=schedule.end_weight,
        start_step=schedule.start_step,
        end_step=schedule.end_step,
    ) == pytest.approx(-0.05)

    with pytest.raises(SpecRejected) as exc_missing:
        parse_reward_weight_curriculum(
            {
                "target_name": "missing_reward",
                "start_weight": 0.0,
                "end_weight": 1.0,
                "end_iteration": 5,
            },
            reward_names={"alive"},
            steps_per_iteration=24,
        )
    assert exc_missing.value.code == "NAME_MISSING"
    assert exc_missing.value.target == "missing_reward"

    with pytest.raises(SpecRejected) as exc_order:
        parse_reward_weight_curriculum(
            {
                "target_name": "alive",
                "start_weight": 0.0,
                "end_weight": 1.0,
                "start_iteration": 10,
                "end_iteration": 5,
            },
            reward_names={"alive"},
            steps_per_iteration=24,
        )
    assert exc_order.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_order.value.target == "end_iteration"


def test_reject_non_default_plane_friction() -> None:
    with pytest.raises(SpecRejected) as excinfo:
        reject_unsupported_scene_fields({"ground": {"friction": 0.8}})
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "scene.ground.friction"


def test_translate_checks_module_does_not_import_gpu_stack() -> None:
    banned = {"mjlab", "torch", "warp"}
    import orbit_engine_mjlab.translate_checks as mod

    for name in banned:
        assert name not in mod.__dict__
    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned
    assert "orbit_engine_mjlab.translate_checks" in sys.modules


def _binary_tetrahedron_stl() -> bytes:
    header = b"unit test stl".ljust(80, b"\x00")
    tris = [
        ((0, 0, 0), (1, 0, 0), (0, 1, 0)),
        ((0, 0, 0), (0, 1, 0), (0, 0, 1)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 0)),
        ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    ]
    buf = bytearray(header)
    buf += struct.pack("<I", len(tris))
    for v1, v2, v3 in tris:
        buf += struct.pack("<3f3f3f3fH", 0, 0, 0, *v1, *v2, *v3, 0)
    return bytes(buf)


def test_collect_mjcf_assets_auto_discovers_original_and_compiles(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    model_root = ws / "artifacts" / "prj_1" / "models" / "mdl_1"
    rev_dir = model_root / "revisions" / "mrev_1"
    orig_assets = model_root / "original" / "assets"
    rev_dir.mkdir(parents=True)
    orig_assets.mkdir(parents=True)

    stl = _binary_tetrahedron_stl()
    (orig_assets / "tri.stl").write_bytes(stl)
    (model_root / "original" / "scene.xml").write_text("<mujoco/>", encoding="utf-8")

    outside = tmp_path / "outside.stl"
    outside.write_bytes(stl)
    (orig_assets / "link.stl").symlink_to(outside)

    compiled = rev_dir / "compiled.xml"
    compiled.write_text(
        """<mujoco model="mesh_bot">
  <compiler angle="radian"/>
  <asset><mesh name="tri" file="assets/tri.stl"/></asset>
  <worldbody><body name="base"><geom type="mesh" mesh="tri"/></body></worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    assets = collect_mjcf_assets(compiled, workspace_root=ws)
    assert list(assets.keys()) == ["assets/tri.stl"]
    assert assets["assets/tri.stl"] == stl

    child = mujoco.MjSpec.from_file(str(compiled), assets=assets)
    scene = mujoco.MjSpec()
    scene.attach(child, prefix="robot/", frame=scene.worldbody.add_frame())
    model = scene.compile()
    assert model.nmesh == 1


def test_collect_mjcf_assets_prefers_revision_local_bundle(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    model_root = ws / "artifacts" / "prj_1" / "models" / "mdl_1"
    rev_dir = model_root / "revisions" / "mrev_2"
    base_assets = model_root / "original" / "assets"
    rev_assets = rev_dir / "original" / "assets"
    base_assets.mkdir(parents=True)
    rev_assets.mkdir(parents=True)

    base_stl = b"base-stl-bytes"
    rev_stl = _binary_tetrahedron_stl()
    (base_assets / "link.stl").write_bytes(base_stl)
    (rev_assets / "link.stl").write_bytes(rev_stl)

    compiled = rev_dir / "compiled.xml"
    compiled.write_text(
        """<mujoco model="mesh_bot">
  <asset><mesh name="link" file="assets/link.stl"/></asset>
  <worldbody><body name="base"><geom type="mesh" mesh="link"/></body></worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    assets = collect_mjcf_assets(compiled, workspace_root=ws)
    assert assets == {"assets/link.stl": rev_stl}


def test_collect_mjcf_assets_rejects_inherited_bundle_without_explicit_dir(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    model_root = ws / "artifacts" / "prj_1" / "models" / "mdl_1"
    parent_rev = model_root / "revisions" / "mrev_2"
    child_rev = model_root / "revisions" / "mrev_3"
    base_assets = model_root / "original" / "assets"
    parent_assets = parent_rev / "original" / "assets"
    base_assets.mkdir(parents=True)
    parent_assets.mkdir(parents=True)
    child_rev.mkdir(parents=True)

    base_stl = b"base-stl-bytes"
    parent_stl = _binary_tetrahedron_stl()
    (base_assets / "link.stl").write_bytes(base_stl)
    (parent_assets / "link.stl").write_bytes(parent_stl)
    (child_rev / "source_bundle.json").write_text(
        '{"source_bundle_artifact_id": "art_2"}', encoding="utf-8"
    )

    compiled = child_rev / "compiled.xml"
    compiled.write_text(
        """<mujoco model="mesh_bot">
  <asset><mesh name="link" file="assets/link.stl"/></asset>
  <worldbody><body name="base"><geom type="mesh" mesh="link"/></body></worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    with pytest.raises(SpecRejected) as excinfo:
        collect_mjcf_assets(compiled, workspace_root=ws)
    assert excinfo.value.code == "PATH_ESCAPE"

    # Backend specs for bundle-backed revisions always pass model_assets_dir; that
    # resolves the inherited parent bundle rather than the base model original.
    assets = collect_mjcf_assets(
        compiled,
        workspace_root=ws,
        model_assets_dir=parent_rev / "original",
    )
    assert assets == {"assets/link.stl": parent_stl}


def test_collect_mjcf_assets_base_revision_ignores_bundle_sibling(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    model_root = ws / "artifacts" / "prj_1" / "models" / "mdl_1"
    base_rev = model_root / "revisions" / "mrev_1"
    bundle_sibling = model_root / "revisions" / "mrev_2"
    base_assets = model_root / "original" / "assets"
    sibling_assets = bundle_sibling / "original" / "assets"
    base_rev.mkdir(parents=True)
    sibling_assets.mkdir(parents=True)
    base_assets.mkdir(parents=True)

    base_stl = b"base-stl-bytes"
    sibling_stl = _binary_tetrahedron_stl()
    (base_assets / "link.stl").write_bytes(base_stl)
    (sibling_assets / "link.stl").write_bytes(sibling_stl)

    compiled = base_rev / "compiled.xml"
    compiled.write_text(
        """<mujoco model="mesh_bot">
  <asset><mesh name="link" file="assets/link.stl"/></asset>
  <worldbody><body name="base"><geom type="mesh" mesh="link"/></body></worldbody>
</mujoco>
""",
        encoding="utf-8",
    )

    assets = collect_mjcf_assets(compiled, workspace_root=ws)
    assert assets == {"assets/link.stl": base_stl}


def test_collect_mjcf_assets_explicit_nested_dir_and_escape(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    nested = ws / "artifacts" / "prj_1" / "models" / "mdl_1" / "original" / "nested"
    (nested / "meshes").mkdir(parents=True)
    stl = _binary_tetrahedron_stl()
    (nested / "meshes" / "part.stl").write_bytes(stl)
    compiled = ws / "compiled.xml"
    compiled.write_text("<mujoco/>", encoding="utf-8")

    assets = collect_mjcf_assets(compiled, workspace_root=ws, model_assets_dir=nested)
    assert assets == {"meshes/part.stl": stl}

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    with pytest.raises(SpecRejected) as excinfo:
        collect_mjcf_assets(compiled, workspace_root=ws, model_assets_dir=outside_dir)
    assert excinfo.value.code == "PATH_ESCAPE"


def test_extract_mjcf_names_records_root_body(tmp_path: Path) -> None:
    mjcf = tmp_path / "multi_body.xml"
    mjcf.write_text(
        """<mujoco model="multi">
  <worldbody>
    <light pos="0 0 3"/>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="pelvis" pos="0 0 0.5">
      <freejoint name="root"/>
      <body name="torso" pos="0 0 0.2">
        <joint name="waist" type="hinge" axis="0 1 0"/>
        <body name="head" pos="0 0 0.2"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    catalog = extract_mjcf_names(mjcf)
    assert catalog.root_body == "pelvis"
    assert catalog.bodies == {"pelvis", "torso", "head"}


def test_resolve_target_body_and_reset_root_body() -> None:
    bodies = {"pelvis", "torso", "foot"}
    assert (
        resolve_target_body(
            {"body_name": "torso"},
            base_body="pelvis",
            bodies=bodies,
            component_type="base_lin_vel",
        )
        == "torso"
    )
    assert (
        resolve_target_body(
            {},
            base_body="pelvis",
            bodies=bodies,
            component_type="base_lin_vel",
        )
        == "pelvis"
    )
    with pytest.raises(SpecRejected) as exc_missing:
        resolve_target_body(
            {"body_name": "ghost_link"},
            base_body="pelvis",
            bodies=bodies,
            component_type="projected_gravity",
        )
    assert exc_missing.value.code == "NAME_MISSING"
    assert exc_missing.value.target == "ghost_link"

    assert (
        resolve_reset_root_body(
            {"body_name": "pelvis"},
            base_body="torso",
            root_body="pelvis",
            bodies=bodies,
        )
        == "pelvis"
    )
    with pytest.raises(SpecRejected) as exc_non_root:
        resolve_reset_root_body(
            {"body_name": "torso"},
            base_body="pelvis",
            root_body="pelvis",
            bodies=bodies,
        )
    assert exc_non_root.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_non_root.value.target == "reset_root_state.body_name"

    with pytest.raises(SpecRejected) as exc_missing_reset:
        resolve_reset_root_body(
            {"body_name": "nonexistent"},
            base_body="pelvis",
            root_body="pelvis",
            bodies=bodies,
        )
    assert exc_missing_reset.value.code == "NAME_MISSING"
    assert exc_missing_reset.value.target == "nonexistent"


def test_resolve_max_episode_steps_all_combinations() -> None:
    # 1. Only scene.reset.max_episode_steps
    assert (
        resolve_max_episode_steps(
            {
                "scene": {"reset": {"max_episode_steps": 250}},
                "terminations": [{"name": "t", "component_type": "time_out", "params": {}}],
            }
        )
        == 250
    )
    assert resolve_max_episode_steps({"scene": {"reset": {"max_episode_steps": 75}}}) == 75

    # 2. Only time_out.params.max_episode_steps
    assert (
        resolve_max_episode_steps(
            {
                "scene": {"reset": {"max_episode_steps": None}},
                "terminations": [
                    {"name": "t", "component_type": "time_out", "params": {"max_episode_steps": 300}}
                ],
            }
        )
        == 300
    )

    # 3. Both set and equal
    assert (
        resolve_max_episode_steps(
            {
                "scene": {"reset": {"max_episode_steps": 400}},
                "terminations": [
                    {"name": "t", "component_type": "time_out", "params": {"max_episode_steps": 400}}
                ],
            }
        )
        == 400
    )

    # 4. Both set and conflicting -> reject
    with pytest.raises(SpecRejected) as exc_conflict:
        resolve_max_episode_steps(
            {
                "scene": {"reset": {"max_episode_steps": 200}},
                "terminations": [
                    {"name": "t", "component_type": "time_out", "params": {"max_episode_steps": 100}}
                ],
            }
        )
    assert exc_conflict.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_conflict.value.target == "scene.reset.max_episode_steps"

    # 5. Neither set -> unified default 1000
    assert resolve_max_episode_steps({}) == DEFAULT_MAX_EPISODE_STEPS == 1000
    assert (
        resolve_max_episode_steps(
            {
                "scene": {"reset": {"fall_height": -0.5, "max_episode_steps": None}},
                "terminations": [{"name": "t", "component_type": "time_out", "params": {}}],
            }
        )
        == 1000
    )


def test_check_constant_reward_gpu_params_and_positive_float() -> None:
    assert check_constant_reward_gpu_params({"value": 2.5}) == pytest.approx(2.5)
    assert check_constant_reward_gpu_params({"value": 1.0, "inject_non_finite": False}) == pytest.approx(1.0)

    with pytest.raises(SpecRejected) as exc_inf:
        check_constant_reward_gpu_params({"value": 0.0, "inject_non_finite": True})
    assert exc_inf.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_inf.value.target == "constant_reward.inject_non_finite"

    assert parse_positive_float(None, default=1.0, field_name="undesired_contacts.force_threshold") == 1.0
    assert parse_positive_float(2.5, default=1.0, field_name="undesired_contacts.force_threshold") == 2.5
    with pytest.raises(SpecRejected) as exc_thresh:
        parse_positive_float(0.0, default=1.0, field_name="undesired_contacts.force_threshold")
    assert exc_thresh.value.code == "UNSUPPORTED_BY_ENGINE"
    assert exc_thresh.value.target == "undesired_contacts.force_threshold"


def test_float_pair_and_resolve_decimation_reject_non_finite_reversed_and_non_positive() -> None:
    import math

    # float_pair valid cases
    assert float_pair(None, default=(-1.0, 1.0), field_name="lin_vel_x") == (-1.0, 1.0)
    assert float_pair([-0.5, 0.5], default=(-1.0, 1.0), field_name="lin_vel_x") == (-0.5, 0.5)
    assert float_pair([0.0, 0.0], default=(-1.0, 1.0), field_name="lin_vel_x") == (0.0, 0.0)

    # float_pair rejects NaN, +/-Inf, reversed order, bad length, bool
    for bad_pair in (
        [float("nan"), 1.0],
        [-1.0, float("nan")],
        [float("-inf"), 1.0],
        [-1.0, float("inf")],
        [1.0, -1.0],
        [0.5],
        [True, 1.0],
    ):
        with pytest.raises(SpecRejected) as exc:
            float_pair(bad_pair, default=(-1.0, 1.0), field_name="lin_vel_x")
        assert exc.value.code == "UNSUPPORTED_BY_ENGINE"
        assert exc.value.target == "lin_vel_x"

    # resolve_decimation rejects non-positive / non-finite timestep & control_dt & invalid decimation
    for bad_ts in (0.0, -0.005, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(SpecRejected) as exc_ts:
            resolve_decimation({"decimation": 4, "control_dt": 0.02}, timestep=bad_ts)
        assert exc_ts.value.code == "UNSUPPORTED_BY_ENGINE"
        assert exc_ts.value.target == "scene.physics.timestep"

    for bad_dt in (0.0, -0.02, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(SpecRejected) as exc_dt:
            resolve_decimation({"decimation": 4, "control_dt": bad_dt}, timestep=0.005)
        assert exc_dt.value.code == "UNSUPPORTED_BY_ENGINE"
        assert exc_dt.value.target == "control_dt"

    for bad_dec in (0, -2, True, 4.5):
        with pytest.raises(SpecRejected) as exc_dec:
            resolve_decimation({"decimation": bad_dec, "control_dt": 0.02}, timestep=0.005)
        assert exc_dec.value.code == "UNSUPPORTED_BY_ENGINE"
        assert exc_dec.value.target == "decimation"

    # Strict numeric helpers: parse_finite_float, parse_limit_angle, parse_vec3, parse_quat
    for bad_num in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(SpecRejected):
            parse_finite_float(bad_num, default=1.0, field_name="scale")
        with pytest.raises(SpecRejected):
            parse_positive_float(bad_num, default=0.5, field_name="track_lin_vel_xy.std")

    with pytest.raises(SpecRejected):
        parse_positive_float(-0.1, default=0.5, field_name="track_lin_vel_xy.std")
    with pytest.raises(SpecRejected):
        parse_limit_angle(0.0)
    with pytest.raises(SpecRejected):
        parse_limit_angle(math.pi + 0.1)
    assert parse_limit_angle(math.pi) == pytest.approx(math.pi)

    with pytest.raises(SpecRejected) as exc_quat:
        parse_quat({"w": 0.0, "x": 0.0, "y": 0.0, "z": 0.0}, field_name="scene.robot_init.orientation")
    assert exc_quat.value.target == "scene.robot_init.orientation"

    with pytest.raises(SpecRejected) as exc_vec:
        parse_vec3({"x": 0.0, "y": 0.25, "z": 0.25}, default=(0.25, 0.25, 0.25), field_name="half", positive=True)
    assert exc_vec.value.target == "half.x"

    # reject_unsupported_scene_fields also catches zero quat and non-positive timestep
    with pytest.raises(SpecRejected) as exc_scene_quat:
        reject_unsupported_scene_fields(
            {"robot_init": {"orientation": {"w": 0.0, "x": 0.0, "y": 0.0, "z": 0.0}}}
        )
    assert exc_scene_quat.value.target == "scene.robot_init.orientation"

    with pytest.raises(SpecRejected) as exc_scene_ts:
        reject_unsupported_scene_fields({"physics": {"timestep": 0.0}})
    assert exc_scene_ts.value.target == "scene.physics.timestep"
