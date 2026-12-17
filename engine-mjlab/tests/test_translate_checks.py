"""CPU-only translation-table / scene checks (must not import mjlab / torch / warp)."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from orbit_engine_mjlab.smoke_spec import SpecRejected
from orbit_engine_mjlab.translate_checks import (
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
