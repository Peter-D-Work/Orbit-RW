"""CPU-only translation-table / scene checks (must not import mjlab / torch / warp)."""

from __future__ import annotations

import ast
import struct
import sys
from pathlib import Path

import mujoco
import pytest

from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import (
    collect_mjcf_assets,
    reject_unsupported_scene_fields,
    resolve_decimation,
)

SUPPORTED_LOCOMOTION_COMPONENTS = frozenset(
    {
        "joint_pos",
        "joint_position",
        "constant_reward",
        "time_out",
        "uniform_velocity",
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "joint_vel",
        "last_action",
        "velocity_commands",
        "track_lin_vel_xy",
        "track_ang_vel_z",
        "flat_orientation_l2",
        "action_rate_l2",
        "termination_penalty",
        "bad_orientation",
        "illegal_contact",
        "reset_root_state",
        "reset_joints",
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


def test_translator_ast_covers_locomotion_support_set() -> None:
    translate_path = Path(__file__).resolve().parents[1] / "src" / "orbit_engine_mjlab" / "translate.py"
    found = _extract_translator_supported_components(translate_path)
    assert found == SUPPORTED_LOCOMOTION_COMPONENTS


def test_resolve_decimation_reads_task_field() -> None:
    assert resolve_decimation({"decimation": 4, "control_dt": 0.02}, timestep=0.005) == 4
    assert resolve_decimation({"decimation": 8, "control_dt": 0.04}, timestep=0.005) == 8


def test_resolve_decimation_rejects_control_dt_mismatch() -> None:
    with pytest.raises(SpecRejected) as excinfo:
        resolve_decimation({"decimation": 4, "control_dt": 0.01}, timestep=0.005)
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "decimation"


def test_reject_contact_via_capabilities_is_out_of_scope_here() -> None:
    # contact remains unsupported by capabilities.json; scene checks cover randomization/target/friction.
    reject_unsupported_scene_fields({"ground": {"friction": 1.0}})


def test_reject_nonempty_randomization_and_target() -> None:
    with pytest.raises(SpecRejected) as excinfo:
        reject_unsupported_scene_fields({"randomization": {"friction_range": [0.5, 1.2]}})
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "scene.randomization.friction_range"

    with pytest.raises(SpecRejected) as excinfo2:
        reject_unsupported_scene_fields({"target": {"mode": "position", "position": {"x": 1.0}}})
    assert excinfo2.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo2.value.target == "scene.target"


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
