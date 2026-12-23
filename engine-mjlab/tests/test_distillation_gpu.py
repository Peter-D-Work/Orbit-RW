"""WSL2 + CUDA short distillation smoke with two hetero teachers.

Not part of required GitHub CI. Does not require the student to learn a skill.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

FIXTURE_ARM = (
    Path(__file__).resolve().parents[2]
    / "backend"
    / "tests"
    / "fixtures"
    / "mjcf"
    / "arm"
    / "robot.xml"
)


def _contract(contract_id: str, role: str, policy_id: str, fields: list[dict], dimension: int, mean: float) -> dict:
    units = {
        "joint_pos": "rad",
        "joint_vel": "rad/s",
        "last_action": "1",
        "base_ang_vel": "rad/s",
        "projected_gravity": "1",
    }
    frames = {
        "joint_pos": "joint",
        "joint_vel": "joint",
        "last_action": "action",
        "base_ang_vel": "body",
        "projected_gravity": "body",
    }
    return {
        "contract_id": contract_id,
        "role": role,
        "policy_id": policy_id,
        "fields": fields,
        "source": "robot_state",
        "timestep": "control_step",
        "units": {item["name"]: units[item["component_type"]] for item in fields},
        "frames": {item["name"]: frames[item["component_type"]] for item in fields},
        "declared_dimension": dimension,
        "normalization": {"mode": "independent", "mean": [mean] * dimension, "std": [1.0] * dimension, "count": 4},
    }


def _task() -> dict:
    student_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "last_action", "component_type": "last_action", "params": {}},
    ]
    walk_fields = [
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder"]}},
    ]
    recovery_fields = [
        {"name": "shoulder_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder"]}},
        {"name": "joint_vel", "component_type": "joint_vel", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "base_ang_vel", "component_type": "base_ang_vel", "params": {"body_name": "base"}},
    ]
    return {
        "id": "trev_distill",
        "task_id": "tsk_distill",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "a" * 64,
        "scene": {
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.4},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {},
            },
            "obstacles": [],
            "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
            "reset": {"fall_height": -0.5, "max_episode_steps": 32},
        },
        "role_binding": {
            "base_body": "base",
            "controlled_joints": ["shoulder", "elbow"],
            "actuators": ["shoulder_motor", "elbow_motor"],
            "contact_bodies": ["base"],
            "pose_sensors": [],
            "target_sites": [],
        },
        "commands": [],
        "observations": student_fields,
        "observation_contracts": [
            _contract("student", "student", "student", student_fields, 4, 0.0),
            _contract("critic", "critic", "critic", student_fields, 4, 0.0),
            _contract("walk_teacher", "teacher", "walk_teacher", walk_fields, 1, 0.1),
            _contract("recovery_teacher", "teacher", "recovery_teacher", recovery_fields, 6, 0.2),
        ],
        "observation_mappings": [
            {
                "mapping_id": "map_walk",
                "source_contract_id": "walk_teacher",
                "target_contract_id": "student",
                "source": "robot_state",
                "timestep": "control_step",
                "unit": "rad",
                "frame": "joint",
                "field_map": [{"source_field": "joint_pos", "target_field": "joint_pos"}],
            },
            {
                "mapping_id": "map_recovery",
                "source_contract_id": "recovery_teacher",
                "target_contract_id": "student",
                "source": "robot_state",
                "timestep": "control_step",
                "unit": "per_field",
                "frame": "per_field",
                "field_map": [{"source_field": "shoulder_pos", "target_field": "joint_pos"}],
            },
        ],
        "actions": [
            {
                "name": "joint_pos",
                "component_type": "joint_position",
                "params": {"actuator_names": ["shoulder_motor", "elbow_motor"], "scale": 0.5},
            }
        ],
        "rewards": [{"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}],
        "terminations": [{"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 32}}],
        "events": [],
        "randomization": [],
        "curriculum": [],
    }


def _write_teacher(path: Path, *, obs_dim: int, action_dim: int, group: str) -> str:
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    dummy = TensorDict({group: torch.zeros(1, obs_dim)}, batch_size=[1])
    model = MLPModel(
        dummy,
        {"actor": [group]},
        "actor",
        action_dim,
        hidden_dims=(32, 32),
        activation="elu",
        obs_normalization=False,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )
    torch.save({"actor_state_dict": model.state_dict()}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_short_distillation_smoke_two_hetero_teachers(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    os.environ["MUJOCO_GL"] = "egl"
    from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "arm.xml"
    shutil.copy2(FIXTURE_ARM, compiled)
    teachers_dir = workspace / "teachers"
    teachers_dir.mkdir()
    walk_path = teachers_dir / "walk.pt"
    recovery_path = teachers_dir / "recovery.pt"
    walk_hash = _write_teacher(walk_path, obs_dim=1, action_dim=2, group="teacher_walk_teacher")
    recovery_hash = _write_teacher(recovery_path, obs_dim=6, action_dim=2, group="teacher_recovery_teacher")
    task = _task()
    out = workspace / "distill"
    out.mkdir()
    teachers = [
        {
            "expert_id": "walk_teacher",
            "policy_artifact_id": "par_walk",
            "policy_id": "walk_teacher",
            "version": 1,
            "file_hash": walk_hash,
            "checkpoint_path": str(walk_path),
            "observation_contract": task["observation_contracts"][2],
            "normalization": task["observation_contracts"][2]["normalization"],
            "network_architecture": {"actor_hidden_dims": [32, 32], "activation": "elu"},
            "observation_group": "teacher_walk_teacher",
        },
        {
            "expert_id": "recovery_teacher",
            "policy_artifact_id": "par_recovery",
            "policy_id": "recovery_teacher",
            "version": 1,
            "file_hash": recovery_hash,
            "checkpoint_path": str(recovery_path),
            "observation_contract": task["observation_contracts"][3],
            "normalization": task["observation_contracts"][3]["normalization"],
            "network_architecture": {"actor_hidden_dims": [32, 32], "activation": "elu"},
            "observation_group": "teacher_recovery_teacher",
        },
    ]
    rules = {
        "experts": [
            {
                "expert_id": "walk_teacher",
                "priority": 20,
                "observation_contract_id": "walk_teacher",
                "selection": {"type": "threshold", "field": "joint_pos", "op": "lt", "value": 10.0},
                "mask": {"type": "threshold", "field": "joint_pos", "op": "lt", "value": 10.0},
            },
            {
                "expert_id": "recovery_teacher",
                "priority": 10,
                "observation_contract_id": "recovery_teacher",
                "selection": {"type": "threshold", "field": "shoulder_pos", "op": "gt", "value": -10.0},
                "mask": {"type": "range", "field": "shoulder_pos", "min": -10.0, "max": 10.0},
            },
        ],
        "no_match_policy": {"strategy": "none"},
    }
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task,
        num_envs=8,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=out.resolve(),
        plugin_hashes={},
        raw={
            "teachers": teachers,
            "expert_rule_config": rules,
            "teacher_student_mappings": [],
            "observation_mappings": task["observation_mappings"],
        },
        algorithm={
            "id": "distillation_default",
            "algorithm": "distillation",
            "hyperparameters": {"learning_rate": 3e-4, "num_steps_per_env": 8, "distill_coef": 1.0, "bc_coef": 1.0},
        },
        save_interval=1,
    )
    result = DistillationAdapter().train(
        env_cfg=build_env_cfg(smoke),
        max_iterations=1,
        seed=0,
        output_dir=out,
        algorithm=smoke.algorithm,
        save_interval=1,
        device="cuda:0",
        load_mode="train",
        spec=smoke,
        teachers=teachers,
        expert_rule_config=rules,
        task_revision=task,
    )
    assert result["finite"] is True
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert metrics
    row = metrics[-1]
    for key in ("reward", "episode_length", "fps", "ppo_loss", "distill_loss", "bc_loss", "mask_coverage"):
        assert key in row
    assert set(row["mask_coverage"]) == {"walk_teacher", "recovery_teacher"}
    lineage = json.loads((out / "distillation_lineage.json").read_text(encoding="utf-8"))
    assert lineage["expert_rule_config"]["experts"]
    assert lineage["algorithm"]["algorithm"] == "distillation"
    assert lineage["student_checkpoint_sha256"] == result["checkpoint_sha256"]
    assert len(lineage["teachers"]) == 2
    assert {item["normalization"]["mean"][0] for item in lineage["teachers"]} == {0.1, 0.2}
    assert hashlib.sha256(walk_path.read_bytes()).hexdigest() == walk_hash
    assert hashlib.sha256(recovery_path.read_bytes()).hexdigest() == recovery_hash
    assert lineage["teacher_weight_sha256"]["before"] == lineage["teacher_weight_sha256"]["after"]

    checkpoint = Path(result["checkpoint_path"])
    checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert checkpoint_sha == result["checkpoint_sha256"]
    assert checkpoint_sha == lineage["student_checkpoint_sha256"]
    assert Path(lineage["student_checkpoint_path"]).resolve() == checkpoint.resolve()
    saved_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert saved_payload["infos"]["orbit"]["role"] == "student"
    from orbit_engine_mjlab import evaluate as evaluate_entry
    from orbit_engine_mjlab import export_policy as export_entry
    from orbit_engine_mjlab.translate import build_env_cfg

    def write_eval_spec(name: str, *, protocol: dict | None = None) -> tuple[Path, Path]:
        eval_out = workspace / name
        eval_out.mkdir()
        local_checkpoint = eval_out / "checkpoint.pt"
        shutil.copy2(checkpoint, local_checkpoint)
        spec = {
            "workspace_root": str(workspace.resolve()),
            "compiled_mjcf_path": str(compiled.resolve()),
            "task_revision": task,
            "policy_id": "student",
            "algorithm": smoke.algorithm,
            "checkpoint_path": str(local_checkpoint.resolve()),
            "output_dir": str(eval_out.resolve()),
            "num_episodes": 1,
            "seed": 0,
            "max_steps": 4,
            "device": "cuda:0",
            "mujoco_gl": "egl",
            "record_video": False,
            "num_envs": 1,
            "max_iterations": 1,
        }
        if protocol is not None:
            spec["protocol"] = protocol
        spec_path = eval_out / "eval_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        return eval_out, spec_path

    eval_out, eval_spec = write_eval_spec("distill_eval")
    assert evaluate_entry.main(["--spec", str(eval_spec), "--output-dir", str(eval_out)]) == 0
    evaluated = json.loads((eval_out / "result.json").read_text(encoding="utf-8"))
    assert evaluated["ok"] is True
    assert evaluated["policy_id"] == "student"
    assert evaluated["observation_group"] == "actor"
    assert evaluated["observation_dim"] == 4

    protocol = {
        "id": "epr_distill",
        "seeds": [0],
        "scenes": [{"scene_id": "flat", "scene": task["scene"]}],
        "metrics": [
            {"metric_id": "locomotion_return", "group": "locomotion", "kind": "episode_return"},
            {"metric_id": "recovery_success", "group": "recovery", "kind": "survival_rate"},
            {
                "metric_id": "student_joint_name",
                "group": "locomotion",
                "kind": "field_threshold_rate",
                "observation_contract_id": "student",
                "field_name": "joint_pos",
                "comparison": "gte",
                "threshold": -100.0,
            },
        ],
        "num_episodes": 1,
        "max_steps": 4,
    }
    protocol_out, protocol_spec = write_eval_spec("distill_protocol_eval", protocol=protocol)
    assert evaluate_entry.main(["--spec", str(protocol_spec), "--output-dir", str(protocol_out)]) == 0
    protocol_result = json.loads((protocol_out / "result.json").read_text(encoding="utf-8"))
    assert protocol_result["ok"] is True
    assert protocol_result["policy_id"] == "student"
    assert protocol_result["observation_group"] == "actor"
    assert protocol_result["observation_dim"] == 4
    assert protocol_result["cells"]
    assert set(protocol_result["cells"][0]["metrics"]) == {
        "locomotion_return", "recovery_success", "student_joint_name"
    }
    assert protocol_result["cells"][0]["metrics"]["student_joint_name"] == 1.0

    export_out = workspace / "distill_export"
    export_out.mkdir()
    local_export_checkpoint = export_out / "checkpoint.pt"
    shutil.copy2(checkpoint, local_export_checkpoint)
    export_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(compiled.resolve()),
        "task_revision": task,
        "policy_id": "student",
        "algorithm": smoke.algorithm,
        "checkpoint_path": str(local_export_checkpoint.resolve()),
        "checkpoint_id": "ckpt_distilled_student",
        "checkpoint_sha256": result["checkpoint_sha256"],
        "model_revision_id": "mrev_distill_test",
        "export_id": "xprt_distill_test",
        "output_dir": str(export_out.resolve()),
        "device": "cpu",
        "seed": 0,
        "num_envs": 1,
        "max_iterations": 1,
    }
    export_spec_path = export_out / "export_spec.json"
    export_spec_path.write_text(json.dumps(export_spec, indent=2) + "\n", encoding="utf-8")
    previous_gl = os.environ.get("MUJOCO_GL")
    os.environ["MUJOCO_GL"] = "disabled"
    try:
        assert export_entry.main(["--spec", str(export_spec_path), "--output-dir", str(export_out)]) == 0
    finally:
        if previous_gl is None:
            os.environ.pop("MUJOCO_GL", None)
        else:
            os.environ["MUJOCO_GL"] = previous_gl
    exported = json.loads((export_out / "result.json").read_text(encoding="utf-8"))
    assert exported["ok"] is True
    manifest = json.loads((export_out / "manifest.json").read_text(encoding="utf-8"))
    student_names = ["joint_pos", "last_action"]
    teacher_only = {"shoulder_pos", "joint_vel", "base_ang_vel"}
    assert manifest["observation_dim"] == 4
    assert manifest["observation_contract"]["role"] == "student"
    assert [field["name"] for field in manifest["observation_contract"]["fields"]] == student_names
    assert [field["name"] for field in manifest["task_revision"]["observation_input"]["fields"]] == student_names
    assert [field["name"] for field in manifest["task_revision"]["observations"]] == student_names
    assert teacher_only.isdisjoint(field["name"] for field in manifest["observation_contract"]["fields"])
    import onnxruntime as ort

    session = ort.InferenceSession(str(export_out / "policy.onnx"), providers=["CPUExecutionProvider"])
    assert int(session.get_inputs()[0].shape[-1]) == 4

    from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter
    from orbit_engine_mjlab.smoke_spec import SmokeSpec

    no_mask_out = workspace / "distill_no_mask"
    no_mask_out.mkdir()
    no_mask_rules = deepcopy(rules)
    for expert in no_mask_rules["experts"]:
        expert["mask"] = {
            "type": "threshold",
            "field": "joint_pos" if expert["expert_id"] == "walk_teacher" else "shoulder_pos",
            "op": "gt",
            "value": 9999.0,
        }
    no_mask_smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task,
        num_envs=8,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=no_mask_out.resolve(),
        plugin_hashes={},
        raw={
            "teachers": teachers,
            "expert_rule_config": no_mask_rules,
            "teacher_student_mappings": [],
            "observation_mappings": task["observation_mappings"],
        },
        algorithm=smoke.algorithm,
        save_interval=1,
    )
    no_mask_result = DistillationAdapter().train(
        env_cfg=build_env_cfg(no_mask_smoke),
        max_iterations=1,
        seed=0,
        output_dir=no_mask_out,
        algorithm=no_mask_smoke.algorithm,
        save_interval=1,
        device="cuda:0",
        load_mode="train",
        spec=no_mask_smoke,
        teachers=teachers,
        expert_rule_config=no_mask_rules,
        task_revision=task,
    )
    assert no_mask_result["finite"] is True
    no_mask_row = json.loads(
        [line for line in (no_mask_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line][-1]
    )
    assert no_mask_row["bc_loss"] == 0.0
    assert no_mask_row["distill_loss"] == 0.0
    assert no_mask_row["ppo_loss"] == no_mask_row["ppo_loss"]
    assert no_mask_row["mask_coverage"] == {"walk_teacher": 0.0, "recovery_teacher": 0.0}


def _wildcard_rule_task() -> dict:
    task = _task()
    fields = [
        {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["*"]}},
        {"name": "qd", "component_type": "joint_vel", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "omega", "component_type": "base_ang_vel", "params": {"body_name": "base"}},
        {"name": "touch", "component_type": "contact", "params": {"body_names": ["*"]}},
        {"name": "sensors", "component_type": "sensor_reading", "params": {"sensor_names": ["*"]}},
        {"name": "elbow", "component_type": "joint_pos", "params": {"joint_names": ["elbow"]}},
    ]
    units = {
        "joint_pos": "rad",
        "joint_vel": "rad/s",
        "base_ang_vel": "rad/s",
        "contact": "1",
        "sensor_reading": "sensor",
    }
    frames = {
        "joint_pos": "joint",
        "joint_vel": "joint",
        "base_ang_vel": "body",
        "contact": "body",
        "sensor_reading": "sensor",
    }

    def contract(contract_id: str, role: str, policy_id: str) -> dict:
        return {
            "contract_id": contract_id,
            "role": role,
            "policy_id": policy_id,
            "fields": fields,
            "source": "robot_state",
            "timestep": "control_step",
            "units": {item["name"]: units[item["component_type"]] for item in fields},
            "frames": {item["name"]: frames[item["component_type"]] for item in fields},
            "declared_dimension": 13,
            "normalization": {"mode": "independent", "mean": [0.0] * 13, "std": [1.0] * 13, "count": 4},
        }

    task["role_binding"]["contact_bodies"] = ["base", "link1", "link2"]
    task["observation_contracts"] = [
        contract("student", "student", "student"),
        contract("critic", "critic", "critic"),
    ]
    task["observation_mappings"] = []
    return task


def test_rule_samples_follow_real_wildcard_contact_and_sensor_term_widths(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    os.environ["MUJOCO_GL"] = "egl"
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.distillation import _samples_for_rules
    from orbit_engine_mjlab.distillation_config import field_layouts_from_terms
    from orbit_engine_mjlab.expert_rules import execute_expert_rules
    from orbit_engine_mjlab.observation_contracts import resolve_observation_contracts
    from orbit_engine_mjlab.smoke_spec import SmokeSpec, SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "arm.xml"
    shutil.copy2(FIXTURE_ARM, compiled)
    task = _wildcard_rule_task()
    spec = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task,
        num_envs=2,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=(workspace / "env").resolve(),
        plugin_hashes={},
        raw={},
    )
    raw_env = ManagerBasedRlEnv(cfg=build_env_cfg(spec), device="cuda:0")
    try:
        raw_env.reset(seed=0)
        manager = raw_env.observation_manager
        obs = manager.compute(update_history=True)
        contracts = resolve_observation_contracts(task)
        layouts = field_layouts_from_terms(contracts, manager.active_terms, manager.group_obs_term_dim)
        assert layouts["actor"] == [
            ("q", 2),
            ("qd", 2),
            ("omega", 3),
            ("touch", 3),
            ("sensors", 2),
            ("elbow", 1),
        ]
        samples = _samples_for_rules(obs, contracts=contracts, layouts=layouts)
        sample = samples[0]["student"]
        actor = [float(value) for value in obs["actor"][0].detach().cpu().tolist()]
        assert sample["q"] == pytest.approx(actor[0:2])
        assert sample["qd"] == pytest.approx(actor[2:4])
        assert sample["omega"] == pytest.approx(actor[4:7])
        assert sample["touch"] == pytest.approx(actor[7:10])
        assert sample["sensors"] == pytest.approx(actor[10:12])
        assert sample["elbow"] == pytest.approx(actor[12])
        assert isinstance(sample["q"], list) and len(sample["q"]) == 2
        assert isinstance(sample["touch"], list) and len(sample["touch"]) == 3
        assert isinstance(sample["sensors"], list) and len(sample["sensors"]) == 2
        assert isinstance(sample["elbow"], float)

        scalar_rules = {
            "experts": [
                {
                    "expert_id": "scalar_teacher",
                    "priority": 1,
                    "observation_contract_id": "student",
                    "selection": {"type": "threshold", "field": "elbow", "op": "lt", "value": 10.0},
                    "mask": {"type": "range", "field": "elbow", "min": -10.0, "max": 10.0},
                }
            ],
            "no_match_policy": {"strategy": "none"},
        }
        executed = execute_expert_rules(scalar_rules, samples, task)
        assert executed["selections"] == ["scalar_teacher", "scalar_teacher"]
        assert executed["coverage"]["scalar_teacher"] == 1.0

        vector_rules = {
            "experts": [
                {
                    "expert_id": "vector_teacher",
                    "priority": 1,
                    "observation_contract_id": "student",
                    "selection": {"type": "threshold", "field": "q", "op": "lt", "value": 100.0},
                }
            ],
            "no_match_policy": {"strategy": "none"},
        }
        with pytest.raises(SpecRejected) as excinfo:
            execute_expert_rules(vector_rules, samples, task)
        assert excinfo.value.code == "EXPERT_RULE_NON_SCALAR"
    finally:
        raw_env.close()


def test_distillation_episode_metrics_match_ppo_episode_semantics() -> None:
    from collections import deque
    from orbit_engine_mjlab.distillation import _update_episode_metrics

    rewards_buffer: deque[float] = deque(maxlen=100)
    length_buffer: deque[float] = deque(maxlen=100)
    cur_reward_sum = torch.zeros(2)
    cur_episode_length = torch.zeros(2)
    steps = [
        (torch.tensor([1.0, 1.0]), torch.tensor([False, True])),
        (torch.tensor([1.0, 1.0]), torch.tensor([False, False])),
        (torch.tensor([1.0, 1.0]), torch.tensor([True, False])),
    ]
    for rewards, dones in steps:
        _update_episode_metrics(
            cur_reward_sum=cur_reward_sum,
            cur_episode_length=cur_episode_length,
            rewards=rewards,
            dones=dones,
            reward_buffer=rewards_buffer,
            length_buffer=length_buffer,
        )
    assert list(rewards_buffer) == [1.0, 3.0]
    assert list(length_buffer) == [1.0, 3.0]
    assert cur_reward_sum.tolist() == [0.0, 2.0]
    assert cur_episode_length.tolist() == [0.0, 2.0]


def test_short_distillation_projected_gravity_z_reduction_gating(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    os.environ["MUJOCO_GL"] = "egl"
    from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "arm.xml"
    shutil.copy2(FIXTURE_ARM, compiled)
    teachers_dir = workspace / "teachers"
    teachers_dir.mkdir()
    walk_path = teachers_dir / "walk_gravity.pt"
    recovery_path = teachers_dir / "recovery_gravity.pt"
    walk_hash = _write_teacher(walk_path, obs_dim=5, action_dim=2, group="teacher_walk_teacher")
    recovery_hash = _write_teacher(recovery_path, obs_dim=8, action_dim=2, group="teacher_recovery_teacher")

    task = _task()
    student_fields = [
        {"name": "projected_gravity", "component_type": "projected_gravity", "params": {"body_name": "base"}},
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "last_action", "component_type": "last_action", "params": {}},
    ]
    walk_fields = [
        {"name": "projected_gravity", "component_type": "projected_gravity", "params": {"body_name": "base"}},
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}},
    ]
    recovery_fields = [
        {"name": "projected_gravity", "component_type": "projected_gravity", "params": {"body_name": "base"}},
        {"name": "joint_vel", "component_type": "joint_vel", "params": {"joint_names": ["shoulder", "elbow"]}},
        {"name": "base_ang_vel", "component_type": "base_ang_vel", "params": {"body_name": "base"}},
    ]
    task["observations"] = student_fields
    task["observation_contracts"] = [
        _contract("student", "student", "student", student_fields, 7, 0.0),
        _contract("critic", "critic", "critic", student_fields, 7, 0.0),
        _contract("walk_teacher", "teacher", "walk_teacher", walk_fields, 5, 0.0),
        _contract("recovery_teacher", "teacher", "recovery_teacher", recovery_fields, 8, 0.0),
    ]
    task["observation_mappings"] = [
        {
            "mapping_id": "map_walk",
            "source_contract_id": "walk_teacher",
            "target_contract_id": "student",
            "source": "robot_state",
            "timestep": "control_step",
            "unit": "per_field",
            "frame": "per_field",
            "field_map": [
                {"source_field": "projected_gravity", "target_field": "projected_gravity"},
                {"source_field": "joint_pos", "target_field": "joint_pos"},
            ],
        },
        {
            "mapping_id": "map_recovery",
            "source_contract_id": "recovery_teacher",
            "target_contract_id": "student",
            "source": "robot_state",
            "timestep": "control_step",
            "unit": "1",
            "frame": "body",
            "field_map": [
                {"source_field": "projected_gravity", "target_field": "projected_gravity"},
            ],
        },
    ]

    out = workspace / "distill_gravity_reduce"
    out.mkdir()
    teachers = [
        {
            "expert_id": "walk_teacher",
            "policy_artifact_id": "par_walk_gravity",
            "policy_id": "walk_teacher",
            "version": 1,
            "file_hash": walk_hash,
            "checkpoint_path": str(walk_path),
            "observation_contract": task["observation_contracts"][2],
            "normalization": task["observation_contracts"][2]["normalization"],
            "network_architecture": {"actor_hidden_dims": [32, 32], "activation": "elu"},
            "observation_group": "teacher_walk_teacher",
        },
        {
            "expert_id": "recovery_teacher",
            "policy_artifact_id": "par_recovery_gravity",
            "policy_id": "recovery_teacher",
            "version": 1,
            "file_hash": recovery_hash,
            "checkpoint_path": str(recovery_path),
            "observation_contract": task["observation_contracts"][3],
            "normalization": task["observation_contracts"][3]["normalization"],
            "network_architecture": {"actor_hidden_dims": [32, 32], "activation": "elu"},
            "observation_group": "teacher_recovery_teacher",
        },
    ]
    rules = {
        "experts": [
            {
                "expert_id": "walk_teacher",
                "priority": 20,
                "observation_contract_id": "walk_teacher",
                "selection": {
                    "type": "threshold",
                    "field": "projected_gravity",
                    "reduce": "z",
                    "op": "lt",
                    "value": -0.5,
                },
                "mask": {
                    "type": "threshold",
                    "field": "projected_gravity",
                    "reduce": "z",
                    "op": "lt",
                    "value": -0.5,
                },
            },
            {
                "expert_id": "recovery_teacher",
                "priority": 10,
                "observation_contract_id": "recovery_teacher",
                "selection": {
                    "type": "threshold",
                    "field": "projected_gravity",
                    "reduce": "z",
                    "op": "gte",
                    "value": -0.5,
                },
                "mask": {
                    "type": "range",
                    "field": "projected_gravity",
                    "reduce": "z",
                    "min": -0.5,
                    "max": 1.0,
                },
            },
        ],
        "no_match_policy": {"strategy": "none"},
    }
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=compiled.resolve(),
        task_revision=task,
        num_envs=8,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=out.resolve(),
        plugin_hashes={},
        raw={
            "teachers": teachers,
            "expert_rule_config": rules,
            "teacher_student_mappings": [],
            "observation_mappings": task["observation_mappings"],
        },
        algorithm={
            "id": "distillation_default",
            "algorithm": "distillation",
            "hyperparameters": {
                "learning_rate": 3e-4,
                "num_steps_per_env": 8,
                "distill_coef": 1.0,
                "bc_coef": 1.0,
            },
        },
        save_interval=1,
    )
    result = DistillationAdapter().train(
        env_cfg=build_env_cfg(smoke),
        max_iterations=1,
        seed=0,
        output_dir=out,
        algorithm=smoke.algorithm,
        save_interval=1,
        device="cuda:0",
        load_mode="train",
        spec=smoke,
        teachers=teachers,
        expert_rule_config=rules,
        task_revision=task,
    )
    assert result["finite"] is True
    metrics = [
        json.loads(line)
        for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    assert metrics
    row = metrics[-1]
    for key in ("reward", "episode_length", "fps", "ppo_loss", "distill_loss", "bc_loss"):
        assert key in row
        assert math.isfinite(float(row[key]))
    assert row["mask_coverage"] == {"walk_teacher": 1.0, "recovery_teacher": 0.0}
    lineage = json.loads((out / "distillation_lineage.json").read_text(encoding="utf-8"))
    assert lineage["expert_rule_config"]["experts"][0]["selection"]["reduce"] == "z"
    assert lineage["expert_rule_config"]["experts"][1]["mask"]["reduce"] == "z"
