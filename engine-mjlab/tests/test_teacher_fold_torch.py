"""CPU torch tests: ORW-67 teacher-fold warm start numerical equivalence and safety."""

from __future__ import annotations

import hashlib
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from test_teacher_fold_cpu import (  # noqa: E402
    AUX_FIELDS,
    SHARED_FIELDS,
    make_case,
    plan_kwargs,
)

from orbit_engine_mjlab.smoke_spec import SpecRejected  # noqa: E402
from orbit_engine_mjlab.warm_start import (  # noqa: E402
    fold_actor_state,
    fold_teacher_warm_start,
    plan_teacher_fold,
)

HIDDEN = (512, 256, 128)
ACTION_DIM = 14


class _MLP(torch.nn.Module):
    """rsl_rl MLPModel-shaped stack: mlp.{0,2,4,6}.weight/bias keys."""

    def __init__(self, in_dim: int, action_dim: int = ACTION_DIM, hidden: tuple[int, ...] = HIDDEN):
        super().__init__()
        layers: list[torch.nn.Module] = []
        previous = in_dim
        for width in hidden:
            layers.extend([torch.nn.Linear(previous, width), torch.nn.ELU()])
            previous = width
        layers.append(torch.nn.Linear(previous, action_dim))
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(obs)


def _actor_state(in_dim: int, hidden: tuple[int, ...] = HIDDEN, action_dim: int = ACTION_DIM) -> dict:
    model = _MLP(in_dim, action_dim, hidden)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    state["distribution.std_param"] = torch.ones(action_dim)
    return state


def _assemble(field_values: dict[str, torch.Tensor], layout: list[tuple[str, int]]) -> torch.Tensor:
    parts = [field_values[name] for name, _ in layout]
    return torch.cat(parts, dim=1)


def _field_values(case: dict, batch: int, *, seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    values: dict[str, torch.Tensor] = {}
    for name, width in case["student_layout"]:
        values[name] = torch.randn(batch, width, generator=generator)
    for name, width in case["teacher_layout"]:
        if name not in values:
            values[name] = torch.zeros(batch, width)
    return values


def _reference_outputs(
    case: dict,
    plan: dict,
    teacher_state: dict,
    folded: dict,
    batch: int = 64,
    *,
    seed: int = 0,
    hidden: tuple[int, ...] = HIDDEN,
) -> tuple[float, torch.Tensor | None]:
    field_values = _field_values(case, batch, seed=seed)
    x_student = _assemble(field_values, case["student_layout"])
    x_teacher = _assemble(field_values, case["teacher_layout"])
    teacher_model = _MLP(len(plan["mean"]), ACTION_DIM, hidden)
    teacher_model.load_state_dict(
        {key: value for key, value in teacher_state.items() if key != "distribution.std_param"},
        strict=True,
    )
    student_model = _MLP(plan["student_dim"], ACTION_DIM, hidden)
    student_model.load_state_dict(
        {key: value for key, value in folded.items() if key != "distribution.std_param"},
        strict=True,
    )
    mean = torch.tensor(plan["mean"], dtype=torch.float32)
    denominator = torch.tensor(plan["denominator"], dtype=torch.float32)
    with torch.no_grad():
        teacher_out = teacher_model((x_teacher - mean) / denominator)
        student_out = student_model(x_student)
    return float((teacher_out - student_out).abs().max().item()), teacher_out


def test_fold_reproduces_teacher_with_zero_aux_on_hd1910_shapes() -> None:
    torch.manual_seed(0)
    case = make_case()
    plan = plan_teacher_fold(**plan_kwargs(case))
    teacher_state = _actor_state(61)
    student_model = _MLP(51)
    student_state = {key: value.detach().clone() for key, value in student_model.state_dict().items()}
    student_state["distribution.std_param"] = torch.zeros(ACTION_DIM)

    folded, weight_key, bias_key = fold_actor_state(teacher_state, student_state, plan)
    assert weight_key == "mlp.0.weight"
    assert bias_key == "mlp.0.bias"
    assert tuple(folded["mlp.0.weight"].shape) == (512, 51)
    assert torch.equal(folded["distribution.std_param"], teacher_state["distribution.std_param"])
    for key in ("mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.6.weight", "mlp.6.bias"):
        assert torch.equal(folded[key], teacher_state[key])

    max_diff, _ = _reference_outputs(case, plan, teacher_state, folded)
    print(f"\nORW-67 teacher_fold 61->51 max abs diff: {max_diff:.3e}")
    assert max_diff < 1e-5


def test_fold_matches_teacher_with_eps_reordered_fields_none_norm_and_equal_dims() -> None:
    torch.manual_seed(1)
    student_order = [
        SHARED_FIELDS[4],
        SHARED_FIELDS[0],
        SHARED_FIELDS[1],
        SHARED_FIELDS[2],
        SHARED_FIELDS[3],
        SHARED_FIELDS[5],
    ]
    teacher_order = [
        AUX_FIELDS[0],
        SHARED_FIELDS[2],
        SHARED_FIELDS[0],
        SHARED_FIELDS[4],
        AUX_FIELDS[1],
        SHARED_FIELDS[1],
        SHARED_FIELDS[3],
        SHARED_FIELDS[5],
    ]
    normalization = dict(make_case()["teacher_normalization"])
    normalization["eps"] = 1e-3
    case = make_case(
        student_fields=student_order,
        teacher_fields=teacher_order,
        teacher_normalization=normalization,
        mapping_source="student",
    )
    plan = plan_teacher_fold(**plan_kwargs(case))
    assert plan["eps"] == 1e-3
    teacher_state = _actor_state(61)
    student_state = _actor_state(51, hidden=HIDDEN)
    folded, _, _ = fold_actor_state(teacher_state, student_state, plan)
    max_diff, _ = _reference_outputs(case, plan, teacher_state, folded)
    assert max_diff < 1e-5

    # Teacher normalization mode none: raw inputs, identity stats.
    none_case = make_case(teacher_normalization={"mode": "none", "mean": [], "std": [], "count": 0})
    none_plan = plan_teacher_fold(**plan_kwargs(none_case))
    none_teacher_state = _actor_state(61)
    none_folded, _, _ = fold_actor_state(none_teacher_state, _actor_state(51), none_plan)
    none_diff, _ = _reference_outputs(none_case, none_plan, none_teacher_state, none_folded)
    assert none_diff < 1e-5

    # Same dimensions (no aux fields) still folds the teacher normalizer.
    equal_norm = dict(make_case()["teacher_normalization"])
    equal_norm["mean"] = equal_norm["mean"][:51]
    equal_norm["std"] = equal_norm["std"][:51]
    equal_norm["eps"] = 0.0
    equal_case = make_case(teacher_fields=SHARED_FIELDS, teacher_normalization=equal_norm)
    equal_plan = plan_teacher_fold(**plan_kwargs(equal_case))
    assert equal_plan["dropped_teacher_columns"] == []
    equal_teacher_state = _actor_state(51)
    equal_folded, _, _ = fold_actor_state(equal_teacher_state, _actor_state(51), equal_plan)
    equal_diff, _ = _reference_outputs(equal_case, equal_plan, equal_teacher_state, equal_folded)
    assert equal_diff < 1e-5


def test_fold_rejects_non_finite_folded_tensors() -> None:
    case = make_case()
    plan = plan_teacher_fold(**plan_kwargs(case))
    for bad_value in (float("nan"), float("inf")):
        teacher_state = _actor_state(61)
        teacher_state["mlp.0.weight"][0, 0] = bad_value
        with pytest.raises(SpecRejected) as info:
            fold_actor_state(teacher_state, _actor_state(51), plan)
        assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
        assert "non-finite" in info.value.message


def test_fold_eps_through_fold_teacher_warm_start(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    case = make_case()
    path, _ = _write_teacher_fold_checkpoint(tmp_path)
    before = _sha(path)
    runner, env = _runner(tmp_path)
    spec = {
        "policy_artifact_id": "par_frozen",
        "version": 1,
        "file_hash": before,
        "checkpoint_path": str(path),
        "observation_contract": case["teacher_contract"],
        "normalization": {**case["teacher_normalization"], "eps": -1.0},
    }
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(runner, env, spec, output_dir=tmp_path / "out", context=_context(case))
    assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"
    assert info.value.target == "warm_start_teacher.normalization.eps"
    assert _sha(path) == before
    assert runner.current_learning_iteration == 7

    spec["normalization"] = {**case["teacher_normalization"], "eps": 0.01}
    report = fold_teacher_warm_start(runner, env, spec, output_dir=tmp_path / "out", context=_context(case))
    assert report["fold_rule"]["eps"] == 0.01
    assert _sha(path) == before


def test_fold_rejects_incompatible_actor_architectures() -> None:
    case = make_case()
    plan = plan_teacher_fold(**plan_kwargs(case))
    student_state = _actor_state(51)

    with pytest.raises(SpecRejected) as info:
        fold_actor_state(_actor_state(61, hidden=(256, 128, 64)), student_state, plan)
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"

    with pytest.raises(SpecRejected) as info:
        fold_actor_state(_actor_state(61, hidden=(512, 256, 64)), student_state, plan)
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "mlp.4.weight" in info.value.message

    with pytest.raises(SpecRejected) as info:
        fold_actor_state(_actor_state(61), _actor_state(52), plan)
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"

    with pytest.raises(SpecRejected) as info:
        fold_actor_state(_actor_state(61), _actor_state(51, action_dim=12), plan)
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"

    teacher_state = _actor_state(61)
    teacher_state["bogus.weight"] = torch.zeros(2, 2)
    with pytest.raises(SpecRejected) as info:
        fold_actor_state(teacher_state, student_state, plan)
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"


class _StateHolder:
    def __init__(self, state: dict):
        self._state = {key: value.detach().clone() for key, value in state.items()}

    def state_dict(self) -> dict:
        return self._state

    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        if set(state) != set(self._state):
            raise RuntimeError("state key mismatch")
        for key, value in state.items():
            if tuple(value.shape) != tuple(self._state[key].shape):
                raise RuntimeError(f"shape mismatch at {key}")
        self._state = {key: value.detach().clone() for key, value in state.items()}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_teacher_fold_checkpoint(tmp_path: Path, *, hidden: tuple[int, ...] = (32, 16)) -> tuple[Path, dict]:
    output_dir = tmp_path / "out"
    path = output_dir / "warm_start_teacher" / "par_frozen.pt"
    path.parent.mkdir(parents=True)
    teacher_actor = _actor_state(61, hidden=hidden)
    teacher_actor["obs_normalizer._mean"] = torch.zeros(1, 61)
    teacher_actor["obs_normalizer._var"] = torch.ones(1, 61)
    teacher_actor["obs_normalizer._std"] = torch.ones(1, 61)
    teacher_actor["obs_normalizer.count"] = torch.tensor(5)
    critic = _actor_state(51, hidden=hidden, action_dim=1)
    payload = {
        "actor_state_dict": teacher_actor,
        "critic_state_dict": critic,
        "optimizer_state_dict": {"x": 1},
        "iter": 500,
    }
    torch.save(payload, path)
    return path, payload


def _runner(tmp_path: Path, *, hidden: tuple[int, ...] = (32, 16)) -> SimpleNamespace:
    actor = _StateHolder(_actor_state(51, hidden=hidden))
    critic = _StateHolder(_actor_state(51, hidden=hidden, action_dim=1))
    runner = SimpleNamespace(
        alg=SimpleNamespace(actor=actor, critic=critic),
        current_learning_iteration=7,
    )
    env = SimpleNamespace(common_step_counter=99)
    return runner, env


def _context(case: dict) -> dict:
    return {
        "task_revision": case["task_revision"],
        "contracts": case["task_revision"]["observation_contracts"],
        "field_layouts": {
            "actor": case["student_layout"],
            "teacher_walk_teacher": case["teacher_layout"],
        },
        "observation_mappings": [case["observation_mapping"]],
        "teacher_student_mappings": [],
        "teachers": [],
    }


def test_fold_teacher_warm_start_records_lineage_and_leaves_teacher_read_only(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    case = make_case()
    path, payload = _write_teacher_fold_checkpoint(tmp_path)
    before = _sha(path)
    runner, env = _runner(tmp_path)
    spec = {
        "policy_artifact_id": "par_frozen",
        "version": 1,
        "file_hash": before,
        "checkpoint_path": str(path),
        "observation_contract": case["teacher_contract"],
        "normalization": case["teacher_normalization"],
        "network_architecture": {"actor_hidden_dims": [32, 16], "activation": "elu"},
    }
    report = fold_teacher_warm_start(runner, env, spec, output_dir=tmp_path / "out", context=_context(case))

    assert report["mode"] == "teacher_fold"
    assert report["policy_artifact_id"] == "par_frozen"
    assert report["version"] == 1
    assert report["actor_loaded"] is True
    assert report["critic_loaded"] is True
    assert report["file_hash_before"] == report["file_hash"] == before
    assert report["teacher_dimension"] == 61 and report["student_dimension"] == 51
    assert report["teacher_observation_contract_id"] == "walk_teacher"
    assert report["student_observation_contract_id"] == "student"
    assert report["observation_mapping_id"] == "map_walk_to_student"
    assert report["copied_teacher_columns"] == list(range(51))
    assert report["copied_student_columns"] == list(range(51))
    assert report["dropped_teacher_columns"] == list(range(51, 61))
    assert [item["field"] for item in report["dropped_fields"]] == ["aux_cmd_a", "aux_cmd_b"]
    assert len(report["mapped_fields"]) == 6
    assert report["teacher_internal_normalizer_dropped"] is True
    assert report["fold_rule"]["name"] == "teacher_fold"
    assert report["fold_rule"]["teacher_normalization"] == "independent"
    assert report["fold_rule"]["eps"] == 0.0
    assert report["fold_rule"]["denominator"] == "std+eps"
    assert report["fold_rule"]["first_layer_weight_key"] == "mlp.0.weight"
    assert report["fold_rule"]["later_layers"] == "copied_directly"
    assert report["warm_start_teacher_selected"] is False
    assert "warm_start_expert_id" not in report
    assert report["warnings"] and "not among the selected teachers" in report["warnings"][0]
    assert report["active_teacher_input_transforms"] == []
    assert report["fold_rule"]["teacher_input_transforms_status"] == "none"
    assert "exactness_scope" in report["fold_rule"]
    assert runner.current_learning_iteration == 0
    assert env.common_step_counter == 0
    assert _sha(path) == before

    # Actor numerically matches teacher(x61 with aux=0).
    plan = plan_teacher_fold(**plan_kwargs(case))
    folded_state = dict(runner.alg.actor.state_dict())
    teacher_state = {
        key: value for key, value in payload["actor_state_dict"].items() if not key.startswith("obs_normalizer.")
    }
    teacher_state = {
        key: value.detach().clone() for key, value in teacher_state.items()
    }
    max_diff, _ = _reference_outputs(case, plan, teacher_state, folded_state, hidden=(32, 16))
    print(f"\nORW-67 fold_teacher_warm_start integration max abs diff: {max_diff:.3e}")
    assert max_diff < 1e-5


def test_fold_metadata_can_come_from_teachers_list_and_critic_is_optional(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    case = make_case()
    path, payload = _write_teacher_fold_checkpoint(tmp_path)
    payload["critic_state_dict"] = _actor_state(51, hidden=(16, 8), action_dim=1)
    torch.save(payload, path)
    before = _sha(path)
    runner, env = _runner(tmp_path)
    spec = {
        "policy_artifact_id": "par_frozen",
        "version": 1,
        "file_hash": before,
        "checkpoint_path": str(path),
    }
    context = _context(case)
    context["teachers"] = [
        {
            "policy_artifact_id": "par_frozen",
            "observation_contract": case["teacher_contract"],
            "normalization": case["teacher_normalization"],
            "network_architecture": {"actor_hidden_dims": [32, 16], "activation": "elu"},
        }
    ]
    report = fold_teacher_warm_start(runner, env, spec, output_dir=tmp_path / "out", context=context)
    assert report["mode"] == "teacher_fold"
    assert report["actor_loaded"] is True
    assert report["critic_loaded"] is False
    assert _sha(path) == before


def test_fold_records_warm_start_expert_and_rejects_effective_transforms(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    case = make_case()
    path, _ = _write_teacher_fold_checkpoint(tmp_path)
    before = _sha(path)
    spec = {
        "policy_artifact_id": "par_frozen",
        "version": 1,
        "file_hash": before,
        "checkpoint_path": str(path),
        "observation_contract": case["teacher_contract"],
        "normalization": case["teacher_normalization"],
    }
    aux_zero = {
        "expert_id": "walk_teacher",
        "when": {"type": "threshold", "field": "joint_pos", "reduce": "x", "op": "gt", "value": 0.0},
        "fields": ["aux_cmd_b"],
        "op": "zero",
        "stage": "pre_norm",
    }
    other_expert = {
        "expert_id": "recovery_teacher",
        "fields": ["joint_pos"],
        "op": "zero",
        "stage": "post_norm",
    }
    runner, env = _runner(tmp_path)
    context = _context(case)
    context["teachers"] = [{"policy_artifact_id": "par_frozen", "expert_id": "walk_teacher"}]
    context["expert_rule_config"] = {"teacher_input_transforms": [aux_zero, other_expert]}
    report = fold_teacher_warm_start(runner, env, spec, output_dir=tmp_path / "out", context=context)
    assert report["warm_start_teacher_selected"] is True
    assert report["warm_start_expert_id"] == "walk_teacher"
    assert report["warnings"] == []
    assert report["active_teacher_input_transforms"] == [aux_zero]
    assert report["fold_rule"]["teacher_input_transforms_status"] == (
        "equivalent_noop_pre_norm_zero_on_dropped_aux"
    )
    assert report["fold_rule"]["active_teacher_input_transforms"] == [aux_zero]
    assert _sha(path) == before

    bad = {**aux_zero, "fields": ["joint_pos"]}
    runner, env = _runner(tmp_path)
    context["expert_rule_config"] = {"teacher_input_transforms": [bad]}
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(runner, env, spec, output_dir=tmp_path / "out", context=context)
    assert info.value.code == "WARM_START_TRANSFORMS_UNSUPPORTED"
    assert info.value.target == "expert_rule_config.teacher_input_transforms[0]"
    assert runner.current_learning_iteration == 7
    assert _sha(path) == before


def test_fold_teacher_warm_start_rejections(tmp_path: Path) -> None:
    pytest.importorskip("mjlab")
    case = make_case()
    path, _ = _write_teacher_fold_checkpoint(tmp_path)
    before = _sha(path)

    def spec(**overrides):
        base = {
            "policy_artifact_id": "par_frozen",
            "version": 1,
            "file_hash": before,
            "checkpoint_path": str(path),
            "observation_contract": case["teacher_contract"],
            "normalization": case["teacher_normalization"],
        }
        base.update(overrides)
        return base

    runner, env = _runner(tmp_path)
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(
            runner, env, spec(file_hash="0" * 64), output_dir=tmp_path / "out", context=_context(case)
        )
    assert info.value.code == "INVALID_CHECKPOINT"

    no_hash = spec()
    del no_hash["file_hash"]
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(runner, env, no_hash, output_dir=tmp_path / "out", context=_context(case))
    assert info.value.code == "INVALID_CHECKPOINT"

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(
            runner,
            env,
            spec(checkpoint_path=str(elsewhere / "par_frozen.pt")),
            output_dir=tmp_path / "out",
            context=_context(case),
        )
    assert info.value.code == "PATH_ESCAPE"

    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(
            runner,
            env,
            spec(normalization={"mode": "none", "mean": [], "std": [], "count": 0}),
            output_dir=tmp_path / "out",
            context=_context(case),
        )
    assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"

    ghost = {**case["teacher_contract"], "contract_id": "ghost_teacher", "policy_id": "ghost_teacher"}
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(
            runner,
            env,
            spec(observation_contract=ghost),
            output_dir=tmp_path / "out",
            context=_context(case),
        )
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"

    missing_mapping_case = make_case(observation_mapping=None)
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(
            runner,
            env,
            spec(),
            output_dir=tmp_path / "out",
            context=_context(missing_mapping_case),
        )
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert info.value.target == "observation_mappings"

    bad_norm_case = make_case()
    bad_commands = deepcopy(bad_norm_case["task_revision"])
    bad_commands["commands"][0]["params"]["high"] = [1.0, 0.0, 0.0, 0.0]
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(
            runner,
            env,
            spec(),
            output_dir=tmp_path / "out",
            context={**_context(bad_norm_case), "task_revision": bad_commands},
        )
    assert info.value.code == "WARM_START_AUX_NOT_CONSTANT"

    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(
            runner,
            env,
            spec(),
            output_dir=tmp_path / "out",
            context={**_context(case), "resolved": {"hyperparameters": {"obs_normalization": True}}},
        )
    assert info.value.code == "WARM_START_NORMALIZATION_UNSUPPORTED"

    bad_params_case = deepcopy(case)
    for field in bad_params_case["teacher_contract"]["fields"]:
        if field["name"] == "joint_pos":
            field["params"]["joint_names"] = list(reversed(field["params"]["joint_names"]))
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(
            runner,
            env,
            spec(observation_contract=bad_params_case["teacher_contract"]),
            output_dir=tmp_path / "out",
            context=_context(bad_params_case),
        )
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "incompatible params" in info.value.message

    nan_path = tmp_path / "out" / "warm_start_teacher" / "nan.pt"
    nan_path.parent.mkdir(parents=True, exist_ok=True)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    payload["actor_state_dict"]["mlp.0.weight"][0, 0] = float("nan")
    torch.save(payload, nan_path)
    nan_before = _sha(nan_path)
    actor_before = {key: value.clone() for key, value in runner.alg.actor.state_dict().items()}
    with pytest.raises(SpecRejected) as info:
        fold_teacher_warm_start(
            runner,
            env,
            spec(checkpoint_path=str(nan_path), file_hash=nan_before),
            output_dir=tmp_path / "out",
            context=_context(case),
        )
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert "non-finite" in info.value.message
    assert all(torch.equal(actor_before[key], runner.alg.actor.state_dict()[key]) for key in actor_before)
    assert _sha(nan_path) == nan_before

    assert _sha(path) == before
    assert runner.current_learning_iteration == 7
    assert env.common_step_counter == 99
