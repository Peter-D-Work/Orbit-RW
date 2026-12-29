"""CPU-only tests for engine-mjlab/capabilities.json and translator support gate."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orbit_engine_mjlab.capabilities import (
    DEFAULT_CAPABILITIES_PATH,
    EngineCapabilities,
    load_engine_capabilities,
    require_supported_component,
)
from orbit_engine_mjlab.smoke_spec import BUILTIN_COMPONENT_TYPES, SpecRejected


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


def test_load_default_capabilities_matches_translator() -> None:
    assert DEFAULT_CAPABILITIES_PATH.is_file()
    caps = load_engine_capabilities()
    assert caps.components == BUILTIN_COMPONENT_TYPES
    assert len(caps.components) == 74
    assert caps.plugins is False
    assert caps.max_box_obstacles == 8
    assert caps.decimation == 4
    assert caps.scene_supported == frozenset(
        {
            "physics.timestep",
            "physics.gravity",
            "robot_init",
            "obstacles",
            "ground.friction",
            "reset.fall_height",
            "scene.randomization.friction_range",
            "scene.randomization.robot_xy_range",
            "scene.randomization.gravity_z_range",
            "scene.randomization.domain_randomization",
            "scene.randomization.observation_corruption",
            "scene.randomization.teacher_observation_corruption",
            "scene.actuator_models",
            "scene.actuator_models.backlash",
            "scene.terrain",
            "scene.sensors",
            "scene.collisions",
            "scene.solver",
            "scene.soft_joint_pos_limit_factor",
        }
    )

    translate_path = Path(__file__).resolve().parents[1] / "src" / "orbit_engine_mjlab" / "translate.py"
    assert caps.components == _extract_translator_supported_components(translate_path)


def test_supported_components_pass() -> None:
    for ctype in sorted(BUILTIN_COMPONENT_TYPES):
        require_supported_component(ctype)


def test_unsupported_builtin_component_code() -> None:
    restricted = EngineCapabilities(
        components=frozenset({"joint_pos", "joint_position"}),
        plugins=False,
        scene_supported=frozenset(),
        max_box_obstacles=8,
        decimation=4,
    )
    with pytest.raises(SpecRejected) as excinfo:
        require_supported_component("contact", capabilities=restricted)
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "contact"


def test_plugin_component_rejected_as_unsupported_by_engine() -> None:
    with pytest.raises(SpecRejected) as excinfo:
        require_supported_component("plugin://custom_reward.py")
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "plugin://custom_reward.py"


def test_unknown_component_keeps_unknown_component_code() -> None:
    with pytest.raises(SpecRejected) as excinfo:
        require_supported_component("not_a_real_component")
    assert excinfo.value.code == "UNKNOWN_COMPONENT"
    assert excinfo.value.target == "not_a_real_component"


def test_missing_and_invalid_capabilities_fail_closed(tmp_path: Path) -> None:
    missing = tmp_path / "capabilities.json"
    with pytest.raises(SpecRejected) as excinfo:
        require_supported_component("joint_pos", capabilities_path=missing)
    assert excinfo.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo.value.target == "capabilities.json"

    bad = tmp_path / "bad.json"
    bad.write_text('{"components": "not-a-list"}', encoding="utf-8")
    with pytest.raises(SpecRejected) as excinfo2:
        load_engine_capabilities(bad)
    assert excinfo2.value.code == "UNSUPPORTED_BY_ENGINE"
    assert excinfo2.value.target == "capabilities.json"


def test_capabilities_module_does_not_import_gpu_stack() -> None:
    import orbit_engine_mjlab.capabilities as mod

    banned = {"mjlab", "torch", "warp"}
    for name in banned:
        assert name not in mod.__dict__

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in banned
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in banned

    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(src_dir)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, orbit_engine_mjlab.capabilities; "
                "assert not ({'mjlab', 'torch', 'warp'} & set(sys.modules))"
            ),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
