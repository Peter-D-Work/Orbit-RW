"""CUDA tests: 2048-env rule routing throughput, transforms in the loop, frozen-teacher warm start."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required")]

from test_distillation_gpu import FIXTURE_ARM, _task, _write_teacher  # noqa: E402
from test_expert_rules_torch import (  # noqa: E402
    CONTRACTS,
    LAYOUTS,
    TASK,
    _config,
    _obs,
    _samples,
)

from orbit_engine_mjlab.expert_rules import execute_expert_rules  # noqa: E402
from orbit_engine_mjlab.expert_rules_torch import (  # noqa: E402
    VectorizedExpertRules,
    route_teacher_outputs,
)
from orbit_engine_mjlab.smoke_spec import SpecRejected  # noqa: E402

NUM_ENVS = 2048
BUDGET_MS = 2.0


def _gpu_memory_used_mib() -> int | None:
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        return int(out.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def test_rule_routing_2048_envs_budget_and_no_host_sync() -> None:
    used = _gpu_memory_used_mib()
    for _ in range(5):
        if used is None or used < 4 * 1024:
            break
        time.sleep(60)
        used = _gpu_memory_used_mib()
    device = "cuda:0"
    obs = _obs(NUM_ENVS, device, 0)
    config = _config({"strategy": "fallback", "fallback_expert_id": "gamma"})
    config["teacher_input_transforms"] = [
        {"expert_id": "alpha", "fields": ["cmd", "vec3"], "op": "zero", "stage": "pre_norm",
         "when": {"type": "threshold", "field": "alpha", "op": "gt", "value": 0.5}},
    ]
    rules = VectorizedExpertRules(config, TASK, contracts=CONTRACTS, layouts=LAYOUTS, device=device)
    action_dim = 12
    means = torch.randn(3, NUM_ENVS, action_dim, device=device)
    stds = torch.rand(3, NUM_ENVS, action_dim, device=device) + 0.5

    assert rules.enable_cuda_graph(obs)

    def step() -> None:
        routed, masks = rules.evaluate_step(obs)
        rules.apply_transforms("alpha", "pre_norm", obs["teacher_alpha"], masks)
        route_teacher_outputs(routed, means, stds)

    for _ in range(10):
        step()
    torch.cuda.synchronize()
    # Any implicit device->host synchronization (.tolist/.item/bool()) raises here.
    torch.cuda.set_sync_debug_mode("error")
    try:
        step()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    iterations = 200
    start = time.perf_counter()
    for _ in range(iterations):
        step()
    torch.cuda.synchronize()
    vector_ms = (time.perf_counter() - start) / iterations * 1000.0

    start = time.perf_counter()
    legacy_steps = 2
    for _ in range(legacy_steps):
        ref = execute_expert_rules(config, _samples(obs), TASK)
    legacy_ms = (time.perf_counter() - start) / legacy_steps * 1000.0

    result = rules.evaluate(obs)
    assert result.selection_ids() == ref["selections"]
    assert result.mask_lists() == ref["masks"]
    print(f"\nORW-60 routing @ {NUM_ENVS} envs: vectorized {vector_ms:.3f} ms/step, legacy {legacy_ms:.1f} ms/step")
    assert vector_ms < BUDGET_MS
    assert vector_ms * 10 < legacy_ms


# -- frozen teacher warm start ---------------------------------------------------


def _mlp(obs_dim: int, action_dim: int, hidden: tuple[int, ...], group: str, *, obs_normalization: bool = False):
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    dummy = TensorDict({group: torch.zeros(1, obs_dim)}, batch_size=[1])
    return MLPModel(
        dummy, {"actor": [group]}, "actor", action_dim, hidden_dims=hidden, activation="elu",
        obs_normalization=obs_normalization,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )


def _fake_runner(hidden=(32, 32)):
    actor = _mlp(4, 2, hidden, "actor")
    critic = _mlp(4, 1, hidden, "critic")
    return SimpleNamespace(
        alg=SimpleNamespace(actor=actor, critic=critic), current_learning_iteration=7
    ), SimpleNamespace(common_step_counter=99)


def _spec(path: Path) -> dict:
    return {
        "policy_artifact_id": "par_frozen",
        "version": 1,
        "file_hash": hashlib.sha256(path.read_bytes()).hexdigest(),
        "checkpoint_path": str(path),
    }


def test_warm_start_copies_actor_and_critic_and_resets_progress(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.distillation import _warm_start_from_frozen_teacher

    teacher_actor = _mlp(4, 2, (32, 32), "actor")
    teacher_critic = _mlp(4, 1, (32, 32), "critic")
    path = tmp_path / "warm_start_teacher" / "par_frozen.pt"
    path.parent.mkdir()
    torch.save({"actor_state_dict": teacher_actor.state_dict(), "critic_state_dict": teacher_critic.state_dict(),
                "optimizer_state_dict": {"x": 1}, "iter": 500, "infos": {"orbit": {"role": "teacher"}}}, path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    runner, env = _fake_runner()
    assert not torch.equal(runner.alg.actor.state_dict()["mlp.0.weight"], teacher_actor.state_dict()["mlp.0.weight"])

    report = _warm_start_from_frozen_teacher(runner, env, _spec(path), output_dir=tmp_path)

    for key, value in teacher_actor.state_dict().items():
        assert torch.equal(runner.alg.actor.state_dict()[key], value)
    for key, value in teacher_critic.state_dict().items():
        assert torch.equal(runner.alg.critic.state_dict()[key], value)
    assert runner.current_learning_iteration == 0 and env.common_step_counter == 0
    assert report["actor_loaded"] and report["critic_loaded"]
    assert report["policy_artifact_id"] == "par_frozen"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_warm_start_skips_incompatible_critic_but_rejects_incompatible_actor(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.distillation import _warm_start_from_frozen_teacher

    path = tmp_path / "t.pt"
    torch.save({"actor_state_dict": _mlp(4, 2, (32, 32), "a").state_dict(),
                "critic_state_dict": _mlp(4, 1, (16, 16), "c").state_dict()}, path)
    runner, env = _fake_runner()
    report = _warm_start_from_frozen_teacher(runner, env, _spec(path), output_dir=tmp_path)
    assert report["actor_loaded"] and report["critic_loaded"] is False

    for obs_dim, action_dim, hidden in ((5, 2, (32, 32)), (4, 3, (32, 32)), (4, 2, (64, 64)), (4, 2, (32, 32, 32))):
        bad = tmp_path / f"bad_{obs_dim}_{action_dim}_{len(hidden)}_{hidden[0]}.pt"
        torch.save({"actor_state_dict": _mlp(obs_dim, action_dim, hidden, "a").state_dict()}, bad)
        digest = hashlib.sha256(bad.read_bytes()).hexdigest()
        runner, env = _fake_runner()
        with pytest.raises(SpecRejected) as info:
            _warm_start_from_frozen_teacher(runner, env, _spec(bad), output_dir=tmp_path)
        assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
        assert hashlib.sha256(bad.read_bytes()).hexdigest() == digest
        assert runner.current_learning_iteration == 7


def test_warm_start_rejects_hash_mismatch_and_paths_outside_output_dir(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.distillation import _warm_start_from_frozen_teacher

    path = tmp_path / "t.pt"
    torch.save({"actor_state_dict": _mlp(4, 2, (32, 32), "a").state_dict()}, path)
    runner, env = _fake_runner()
    with pytest.raises(SpecRejected) as info:
        _warm_start_from_frozen_teacher(runner, env, {**_spec(path), "file_hash": "0" * 64}, output_dir=tmp_path)
    assert info.value.code == "INVALID_CHECKPOINT"
    no_hash = {k: v for k, v in _spec(path).items() if k != "file_hash"}
    with pytest.raises(SpecRejected) as info:
        _warm_start_from_frozen_teacher(runner, env, no_hash, output_dir=tmp_path)
    assert info.value.code == "INVALID_CHECKPOINT" and "file_hash" in info.value.target
    elsewhere = tmp_path / "out"
    elsewhere.mkdir()
    with pytest.raises(SpecRejected) as info:
        _warm_start_from_frozen_teacher(runner, env, _spec(path), output_dir=elsewhere)
    assert info.value.code == "PATH_ESCAPE"


def _setup_run(tmp_path: Path, *, with_transforms: bool, warm: bool):
    os.environ["MUJOCO_GL"] = "egl"
    from orbit_engine_mjlab.smoke_spec import SmokeSpec

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    compiled = workspace / "arm.xml"
    shutil.copy2(FIXTURE_ARM, compiled)
    out = workspace / "distill"
    out.mkdir()
    teachers_dir = workspace / "teachers"
    teachers_dir.mkdir()
    task = _task()
    walk_path, recovery_path = teachers_dir / "walk.pt", teachers_dir / "recovery.pt"
    walk_hash = _write_teacher(walk_path, obs_dim=1, action_dim=2, group="teacher_walk_teacher")
    recovery_hash = _write_teacher(recovery_path, obs_dim=6, action_dim=2, group="teacher_recovery_teacher")
    teachers = [
        {"expert_id": "walk_teacher", "policy_artifact_id": "par_walk", "policy_id": "walk_teacher", "version": 1,
         "file_hash": walk_hash, "checkpoint_path": str(walk_path),
         "observation_contract": task["observation_contracts"][2],
         "normalization": task["observation_contracts"][2]["normalization"],
         "network_architecture": {"actor_hidden_dims": [32, 32], "activation": "elu"},
         "observation_group": "teacher_walk_teacher"},
        {"expert_id": "recovery_teacher", "policy_artifact_id": "par_recovery", "policy_id": "recovery_teacher",
         "version": 1, "file_hash": recovery_hash, "checkpoint_path": str(recovery_path),
         "observation_contract": task["observation_contracts"][3],
         "normalization": task["observation_contracts"][3]["normalization"],
         "network_architecture": {"actor_hidden_dims": [32, 32], "activation": "elu"},
         "observation_group": "teacher_recovery_teacher"},
    ]
    rules = {
        "experts": [
            {"expert_id": "walk_teacher", "priority": 20, "observation_contract_id": "walk_teacher",
             "selection": {"type": "threshold", "field": "joint_pos", "op": "lt", "value": 10.0}},
            {"expert_id": "recovery_teacher", "priority": 10, "observation_contract_id": "recovery_teacher",
             "selection": {"type": "threshold", "field": "shoulder_pos", "op": "gt", "value": -10.0}},
        ],
        "no_match_policy": {"strategy": "none"},
    }
    if with_transforms:
        rules["teacher_input_transforms"] = [
            {"expert_id": "recovery_teacher", "fields": ["joint_vel", "base_ang_vel"], "op": "zero",
             "stage": "pre_norm", "when": {"type": "threshold", "field": "shoulder_pos", "op": "gt", "value": 0.0}},
            {"expert_id": "walk_teacher", "fields": ["joint_pos"], "op": "constant", "value": 0.5,
             "stage": "post_norm"},
        ]
    warm_spec = None
    frozen_path = None
    if warm:
        frozen_path = out / "warm_start_teacher" / "par_frozen.pt"
        frozen_path.parent.mkdir()
        frozen_hash = _write_teacher(frozen_path, obs_dim=4, action_dim=2, group="teacher_frozen")
        warm_spec = {"policy_artifact_id": "par_frozen", "version": 1, "file_hash": frozen_hash,
                     "checkpoint_path": str(frozen_path)}
    algorithm = {"id": "distillation_default", "algorithm": "distillation",
                 "hyperparameters": {"learning_rate": 3e-4, "num_steps_per_env": 8, "distill_coef": 1.0,
                                     "bc_coef": 1.0, "actor_hidden_dims": [32, 32], "critic_hidden_dims": [32, 32]}}
    raw = {"teachers": teachers, "expert_rule_config": rules, "teacher_student_mappings": [],
           "observation_mappings": task["observation_mappings"]}
    if warm_spec:
        raw["warm_start_teacher"] = warm_spec
    smoke = SmokeSpec(workspace_root=workspace.resolve(), compiled_mjcf_path=compiled.resolve(), task_revision=task,
                      num_envs=8, max_iterations=1, seed=0, resume_checkpoint=None, output_dir=out.resolve(),
                      plugin_hashes={}, raw=raw, algorithm=algorithm, save_interval=1)
    return smoke, task, teachers, rules, out, warm_spec, frozen_path, (walk_path, recovery_path)


def _train(smoke, task, teachers, rules, out, warm_spec):
    from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter
    from orbit_engine_mjlab.translate import build_env_cfg

    return DistillationAdapter().train(
        env_cfg=build_env_cfg(smoke), max_iterations=1, seed=0, output_dir=out, algorithm=smoke.algorithm,
        save_interval=1, device="cuda:0", load_mode="warm_start" if warm_spec else "train", spec=smoke,
        teachers=teachers, expert_rule_config=rules, task_revision=task,
    )


def test_distillation_runs_with_transforms_and_frozen_teacher_warm_start(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    smoke, task, teachers, rules, out, warm_spec, frozen_path, teacher_paths = _setup_run(
        tmp_path, with_transforms=True, warm=True
    )
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (frozen_path, *teacher_paths)}
    result = _train(smoke, task, teachers, rules, out, warm_spec)
    assert result["finite"] is True and result["load_mode"] == "warm_start"
    for p, digest in hashes.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    lineage = json.loads((out / "distillation_lineage.json").read_text(encoding="utf-8"))
    assert lineage["warm_start"]["mode"] == "frozen_teacher"
    assert lineage["warm_start"]["policy_artifact_id"] == "par_frozen"
    assert lineage["warm_start"]["file_hash_before"] == lineage["warm_start"]["file_hash_after"] == warm_spec["file_hash"]
    assert lineage["expert_rule_config"]["teacher_input_transforms"] == rules["teacher_input_transforms"]
    payload = torch.load(Path(result["checkpoint_path"]), map_location="cpu", weights_only=False)
    assert payload["infos"]["orbit"]["role"] == "student"
    metrics = [json.loads(line) for line in (out / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line]
    assert metrics[0]["iteration"] == 0
    assert result["final_iteration"] == 0


def test_existing_style_config_has_no_warm_start_or_transform_traces(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    smoke, task, teachers, rules, out, warm_spec, _, _ = _setup_run(tmp_path, with_transforms=False, warm=False)
    snapshot = deepcopy(rules)
    result = _train(smoke, task, teachers, rules, out, warm_spec)
    assert result["finite"] is True and result["load_mode"] == "train"
    assert "warm_start" not in result
    lineage = json.loads((out / "distillation_lineage.json").read_text(encoding="utf-8"))
    assert "warm_start" not in lineage
    assert lineage["expert_rule_config"] == snapshot
    assert "teacher_input_transforms" not in lineage["expert_rule_config"]


def test_warm_start_teacher_and_student_checkpoint_together_rejected(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.distillation import run_distillation

    with pytest.raises(SpecRejected) as info:
        run_distillation(
            env_cfg=None, max_iterations=1, seed=0, output_dir=tmp_path, algorithm=None, save_interval=1,
            device="cuda:0", load_mode="warm_start", warm_start_checkpoint=tmp_path / "x.pt",
            resume_checkpoint=None, teachers=[], expert_rule_config={}, task_revision={},
            warm_start_teacher={"checkpoint_path": str(tmp_path / "t.pt")},
        )
    assert info.value.code == "INVALID_CHECKPOINT"


def test_cuda_graph_step_matches_eager_across_changing_observations() -> None:
    device = "cuda:0"
    config = _config({"strategy": "fallback", "fallback_expert_id": "gamma"})
    config["teacher_input_transforms"] = [
        {"expert_id": "alpha", "fields": ["cmd"], "op": "zero", "stage": "pre_norm",
         "when": {"type": "threshold", "field": "alpha", "op": "gt", "value": 0.0}},
    ]
    graphed = VectorizedExpertRules(config, TASK, contracts=CONTRACTS, layouts=LAYOUTS, device=device)
    eager = VectorizedExpertRules(config, TASK, contracts=CONTRACTS, layouts=LAYOUTS, device=device)
    assert graphed.enable_cuda_graph(_obs(256, device, 0))
    for seed in range(1, 6):
        obs = _obs(256, device, seed)
        with torch.inference_mode():
            got, got_when = graphed.evaluate_step(obs)
            want, want_when = eager.evaluate_step(obs)
            assert torch.equal(got.selected, want.selected)
            assert torch.equal(got.masks, want.masks)
            assert torch.equal(got.coverage, want.coverage)
            assert torch.equal(got.error_code, want.error_code)
            assert all(torch.equal(a, b) for a, b in zip(got_when, want_when, strict=True))


def _write_internal_norm_teacher(path: Path, *, obs_dim: int, action_dim: int, group: str) -> str:
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    dummy = TensorDict({group: torch.zeros(1, obs_dim)}, batch_size=[1])
    model = MLPModel(
        dummy, {"actor": [group]}, "actor", action_dim, hidden_dims=(32, 32), activation="elu",
        obs_normalization=True,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
    )
    torch.save({"actor_state_dict": model.state_dict()}, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_post_norm_rejected_for_internally_normalized_teacher_pre_norm_runs(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    smoke, task, teachers, rules, out, _, _, (walk_path, _) = _setup_run(tmp_path, with_transforms=False, warm=False)
    new_hash = _write_internal_norm_teacher(walk_path, obs_dim=1, action_dim=2, group="teacher_walk_teacher")
    teachers[0]["file_hash"] = new_hash
    teachers[0]["normalization"] = {"mode": "none", "mean": [], "std": [], "count": 0}
    base = {"expert_id": "walk_teacher", "fields": ["joint_pos"], "op": "zero"}
    bad = deepcopy(rules)
    bad["teacher_input_transforms"] = [{**base, "stage": "post_norm"}]
    with pytest.raises(SpecRejected) as info:
        _train(smoke, task, teachers, bad, out, None)
    assert info.value.code == "EXPERT_RULE_POST_NORM_INTERNAL_NORMALIZATION"
    assert not (out / "distillation_lineage.json").exists()
    good = deepcopy(rules)
    good["teacher_input_transforms"] = [{**base, "stage": "pre_norm"}]
    assert _train(smoke, task, teachers, good, out, None)["finite"] is True


def test_invalid_rule_value_persists_nothing_from_the_invalid_iteration(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    smoke, task, teachers, rules, out, _, _, _ = _setup_run(tmp_path, with_transforms=False, warm=False)
    # `reject` + a selection that never matches makes the very first environment fail at iteration 0.
    rules = deepcopy(rules)
    for expert in rules["experts"]:
        expert["selection"] = {"type": "threshold", "field": expert["selection"]["field"], "op": "gt", "value": 1e9}
    rules["no_match_policy"] = {"strategy": "reject"}
    with pytest.raises(SpecRejected) as info:
        _train(smoke, task, teachers, rules, out, None)
    assert info.value.code == "EXPERT_RULE_NO_MATCH_REJECTED"
    assert "steps[" in info.value.target and "samples[" in info.value.target
    assert not (out / "metrics.jsonl").exists() or (out / "metrics.jsonl").read_text(encoding="utf-8") == ""
    assert not (out / "distillation_lineage.json").exists()
    assert not (out / "checkpoint.pt").exists()
    assert not list((out / "rsl_rl").glob("model_*.pt"))


def test_warm_start_independent_normalization_teacher_with_student_obs_normalization(tmp_path: Path) -> None:
    """Real checkpoints: both actors carry obs_normalizer.* state, so the pairing must load."""
    pytest.importorskip("mjlab")
    from orbit_engine_mjlab.distillation import _warm_start_from_frozen_teacher

    teacher_actor = _mlp(4, 2, (32, 32), "actor", obs_normalization=True)

    path = tmp_path / "teacher.pt"
    torch.save({"actor_state_dict": teacher_actor.state_dict()}, path)
    assert any(k.startswith("obs_normalizer.") for k in teacher_actor.state_dict())
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    student = _mlp(4, 2, (32, 32), "actor", obs_normalization=True)
    critic = _mlp(4, 1, (32, 32), "critic", obs_normalization=True)
    runner = SimpleNamespace(alg=SimpleNamespace(actor=student, critic=critic), current_learning_iteration=5)
    report = _warm_start_from_frozen_teacher(runner, SimpleNamespace(common_step_counter=3), _spec(path), output_dir=tmp_path)
    assert report["actor_loaded"] is True
    for key, value in teacher_actor.state_dict().items():
        assert torch.equal(student.state_dict()[key], value)
    assert runner.current_learning_iteration == 0
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before

    # A teacher without obs_normalizer.* state is a real structural mismatch the engine still rejects.
    plain = tmp_path / "plain.pt"
    torch.save({"actor_state_dict": _mlp(4, 2, (32, 32), "actor").state_dict()}, plain)
    with pytest.raises(SpecRejected) as info:
        _warm_start_from_frozen_teacher(runner, SimpleNamespace(common_step_counter=0), _spec(plain), output_dir=tmp_path)
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"


def test_none_mode_teacher_post_norm_depends_on_real_internal_normalizer(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    smoke, task, teachers, rules, out, _, _, (walk_path, _) = _setup_run(tmp_path, with_transforms=False, warm=False)
    teachers[0]["normalization"] = {"mode": "none", "mean": [], "std": [], "count": 0}
    base = {"expert_id": "walk_teacher", "fields": ["joint_pos"], "op": "zero", "stage": "post_norm"}
    post = deepcopy(rules)
    post["teacher_input_transforms"] = [base]
    # plain weights, mode none: accepted
    assert _train(smoke, task, teachers, post, out, None)["finite"] is True
    # same configuration with an internal normalizer in the checkpoint: rejected
    teachers[0]["file_hash"] = _write_internal_norm_teacher(walk_path, obs_dim=1, action_dim=2, group="teacher_walk_teacher")
    with pytest.raises(SpecRejected) as info:
        _train(smoke, task, teachers, post, out, None)
    assert info.value.code == "EXPERT_RULE_POST_NORM_INTERNAL_NORMALIZATION"
