"""CPU-only translation-table / scene checks (must not import mjlab / torch / warp)."""

from __future__ import annotations

import ast
import struct
import sys
from pathlib import Path

import mujoco
import pytest

from orbit_engine_mjlab.smoke_spec import BUILTIN_COMPONENT_TYPES, SpecRejected
from orbit_engine_mjlab.translate_checks import (
    SceneRandomizationRanges,
    collect_mjcf_assets,
    compute_curriculum_weight,
    parse_reward_weight_curriculum,
    parse_scale_range,
    parse_scene_randomization,
    reject_unsupported_scene_fields,
    resolve_decimation,
)

ALL_BUILTIN_COMPONENTS = frozenset(
    {
        "joint_pos",
        "joint_position",
        "joint_effort",
        "constant_reward",
        "time_out",
        "uniform_velocity",
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "joint_vel",
        "last_action",
        "velocity_commands",
        "contact",
        "sensor_reading",
        "track_lin_vel_xy",
        "track_ang_vel_z",
        "flat_orientation_l2",
        "action_rate_l2",
        "joint_torques_l2",
        "undesired_contacts",
        "termination_penalty",
        "bad_orientation",
        "illegal_contact",
        "reset_root_state",
        "reset_joints",
        "joint_friction_randomize",
        "actuator_gain_randomize",
        "reward_weight_curriculum",
    }
)


def _extract_translator_supported_components(translate_path: Path) -> set[str]:
    tree = ast.parse(translate_path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "build_env_cfg":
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
