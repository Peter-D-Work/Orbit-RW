"""CPU-only rejection tests for smoke_spec (must not import mjlab)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from orbit_engine_mjlab.smoke_spec import (
    SpecRejected,
    build_launch_argv,
    load_smoke_spec,
)

FIXTURE_ARM = (
    Path(__file__).resolve().parents[2]
    / "backend"
    / "tests"
    / "fixtures"
    / "mjcf"
    / "arm"
    / "robot.xml"
)


def _arm_task_revision(**binding_overrides: object) -> dict:
    binding = {
        "base_body": "base",
        "controlled_joints": ["shoulder", "elbow"],
        "actuators": ["shoulder_motor", "elbow_motor"],
        "contact_bodies": [],
        "pose_sensors": [],
        "target_sites": [],
    }
    binding.update(binding_overrides)  # type: ignore[arg-type]
    return {
        "scene": {
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {},
            },
            "obstacles": [],
            "physics": {
                "gravity": {"x": 0.0, "y": 0.0, "z": -9.81},
                "timestep": 0.005,
            },
            "reset": {"fall_height": -0.5, "max_episode_steps": 200},
        },
        "role_binding": binding,
        "commands": [],
        "observations": [
            {
                "name": "q",
                "component_type": "joint_pos",
                "params": {"joint_names": ["shoulder", "elbow"]},
                "weight": 1.0,
            }
        ],
        "actions": [
            {
                "name": "a",
                "component_type": "joint_position",
                "params": {
                    "actuator_names": ["shoulder_motor", "elbow_motor"],
                    "scale": 0.5,
                },
                "weight": 1.0,
            }
        ],
        "rewards": [
            {
                "name": "alive",
                "component_type": "constant_reward",
                "params": {"value": 1.0},
                "weight": 1.0,
            }
        ],
        "terminations": [
            {
                "name": "timeout",
                "component_type": "time_out",
                "params": {"max_episode_steps": 100},
                "weight": 1.0,
            }
        ],
        "events": [],
        "randomization": [],
        "curriculum": [],
    }


def _write_spec(tmp_path: Path, **overrides: object) -> Path:
    assert FIXTURE_ARM.is_file(), f"missing arm fixture: {FIXTURE_ARM}"
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    payload = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(compiled.resolve()),
        "task_revision": _arm_task_revision(),
        "num_envs": 64,
        "max_iterations": 5,
        "seed": 0,
        "resume_checkpoint": None,
        "output_dir": str(out.resolve()),
        "plugin_hashes": {},
    }
    payload.update(overrides)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    return spec_path


def test_build_launch_argv_is_list_with_frozen_flags() -> None:
    argv = build_launch_argv(
        project_dir="/home/taeja/Orbit-RW-pet-42/engine-mjlab",
        spec_path="/tmp/spec.json",
        output_dir="/tmp/out",
    )
    assert isinstance(argv, list)
    assert all(isinstance(x, str) for x in argv)
    assert "--frozen" in argv
    assert "--no-sync" in argv
    assert "--offline" in argv
    assert "--spec" in argv
    assert "shell=True" not in argv


def test_load_valid_arm_spec(tmp_path: Path) -> None:
    spec_path = _write_spec(tmp_path)
    spec = load_smoke_spec(spec_path)
    assert spec.num_envs == 64
    assert spec.max_iterations == 5
    assert spec.compiled_mjcf_path.is_file()


def test_binding_incomplete_empty_actuators(tmp_path: Path) -> None:
    task = _arm_task_revision(actuators=[])
    spec_path = _write_spec(tmp_path, task_revision=task)
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(spec_path)
    assert excinfo.value.code == "BINDING_INCOMPLETE"
    assert excinfo.value.target == "actuators"


def test_binding_incomplete_empty_base_body(tmp_path: Path) -> None:
    task = _arm_task_revision(base_body="")
    spec_path = _write_spec(tmp_path, task_revision=task)
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(spec_path)
    assert excinfo.value.code == "BINDING_INCOMPLETE"
    assert excinfo.value.target == "base_body"


def test_unknown_component(tmp_path: Path) -> None:
    task = _arm_task_revision()
    task["rewards"] = [
        {
            "name": "x",
            "component_type": "not_a_real_component",
            "params": {},
            "weight": 1.0,
        }
    ]
    spec_path = _write_spec(tmp_path, task_revision=task)
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(spec_path)
    assert excinfo.value.code == "UNKNOWN_COMPONENT"
    assert excinfo.value.target == "not_a_real_component"


def test_path_escape_compiled_outside_workspace(tmp_path: Path) -> None:
    outside = tmp_path / "outside.xml"
    outside.write_bytes(FIXTURE_ARM.read_bytes())
    spec_path = _write_spec(tmp_path, compiled_mjcf_path=str(outside.resolve()))
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(spec_path)
    assert excinfo.value.code == "PATH_ESCAPE"


def test_path_escape_resume_outside_output_dir(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    escape_ckpt = workspace / "escape.pt"
    escape_ckpt.write_bytes(b"not-a-real-checkpoint")
    payload = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(compiled.resolve()),
        "task_revision": _arm_task_revision(),
        "num_envs": 64,
        "max_iterations": 5,
        "seed": 0,
        "resume_checkpoint": str(escape_ckpt.resolve()),
        "output_dir": str(out.resolve()),
        "plugin_hashes": {},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(spec_path)
    assert excinfo.value.code == "PATH_ESCAPE"
    assert "escape.pt" in str(excinfo.value.target)


def test_plugin_rejected_path_escape(tmp_path: Path) -> None:
    task = _arm_task_revision()
    task["rewards"] = [
        {
            "name": "bad",
            "component_type": "plugin://../evil.py",
            "params": {},
            "weight": 1.0,
        }
    ]
    # Create a file that would resolve outside plugins/ after join+resolve.
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    (workspace / "evil.py").write_text("print('x')\n", encoding="utf-8")
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    (workspace / "plugins").mkdir()
    payload = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(compiled.resolve()),
        "task_revision": task,
        "num_envs": 64,
        "max_iterations": 5,
        "seed": 0,
        "resume_checkpoint": None,
        "output_dir": str(out.resolve()),
        "plugin_hashes": {},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(spec_path)
    assert excinfo.value.code == "PLUGIN_REJECTED"
    assert "plugin://" in str(excinfo.value.target)


def test_plugin_rejected_hash_mismatch(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    plugins = workspace / "plugins"
    plugins.mkdir(parents=True)
    plugin_file = plugins / "reward.py"
    plugin_file.write_text("def reward():\n    return 1.0\n", encoding="utf-8")
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    task = _arm_task_revision()
    ctype = "plugin://reward.py"
    task["rewards"] = [
        {"name": "p", "component_type": ctype, "params": {}, "weight": 1.0}
    ]
    payload = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(compiled.resolve()),
        "task_revision": task,
        "num_envs": 64,
        "max_iterations": 5,
        "seed": 0,
        "resume_checkpoint": None,
        "output_dir": str(out.resolve()),
        "plugin_hashes": {ctype: "0" * 64},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(spec_path)
    assert excinfo.value.code == "PLUGIN_REJECTED"
    assert excinfo.value.target == ctype


def test_name_missing_joint(tmp_path: Path) -> None:
    task = _arm_task_revision(controlled_joints=["shoulder", "missing_joint"])
    spec_path = _write_spec(tmp_path, task_revision=task)
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(spec_path)
    assert excinfo.value.code == "NAME_MISSING"
    assert excinfo.value.target == "missing_joint"


def test_module_does_not_import_mjlab() -> None:
    """Guard: importing smoke_spec must not pull mjlab into sys.modules."""
    banned = {"mjlab", "torch", "warp"}
    # Re-import path already loaded under test collection; assert symbols absent
    # from smoke_spec module globals instead.
    import orbit_engine_mjlab.smoke_spec as mod

    for name in banned:
        assert name not in mod.__dict__
    # And the source file itself must not mention those imports.
    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "import mjlab" not in source
    assert "import torch" not in source
    assert "import warp" not in source


def test_sha_helper_available_for_valid_plugin(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    plugins = workspace / "plugins"
    plugins.mkdir(parents=True)
    plugin_file = plugins / "ok.py"
    content = b"VALUE = 1\n"
    plugin_file.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    compiled = workspace / "compiled.xml"
    compiled.write_bytes(FIXTURE_ARM.read_bytes())
    out = workspace / "out"
    out.mkdir()
    task = _arm_task_revision()
    ctype = "plugin://ok.py"
    # Keep builtin rewards for a valid overall task, and also include a plugin
    # term that should pass path+hash checks (translator will still reject later).
    task["rewards"] = [
        {
            "name": "alive",
            "component_type": "constant_reward",
            "params": {"value": 1.0},
            "weight": 1.0,
        },
        {"name": "p", "component_type": ctype, "params": {}, "weight": 1.0},
    ]
    payload = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(compiled.resolve()),
        "task_revision": task,
        "num_envs": 64,
        "max_iterations": 5,
        "seed": 0,
        "resume_checkpoint": None,
        "output_dir": str(out.resolve()),
        "plugin_hashes": {ctype: digest},
    }
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(payload), encoding="utf-8")
    # Path/hash accepted; load succeeds (plugin execution not required here).
    spec = load_smoke_spec(spec_path)
    assert spec.plugin_hashes[ctype] == digest


def test_sys_modules_guard_no_mjlab_required_for_tests() -> None:
    # Collection of this file must succeed on CPU CI without mjlab installed.
    assert "orbit_engine_mjlab.smoke_spec" in sys.modules


def test_model_assets_dir_containment(tmp_path: Path) -> None:
    good_root = tmp_path / "good"
    good_root.mkdir()
    assets_dir = good_root / "workspace" / "models" / "m1" / "original"
    spec_path = _write_spec(good_root, model_assets_dir=str(assets_dir.resolve()))
    assets_dir.mkdir(parents=True)
    spec = load_smoke_spec(spec_path)
    assert spec.model_assets_dir == assets_dir.resolve()

    bad_root = tmp_path / "bad"
    bad_root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    bad_spec_path = _write_spec(bad_root, model_assets_dir=str(outside.resolve()))
    with pytest.raises(SpecRejected) as excinfo:
        load_smoke_spec(bad_spec_path)
    assert excinfo.value.code == "PATH_ESCAPE"
