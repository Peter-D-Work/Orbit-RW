"""Bit-exact parity of the vectorized rule engine with the scalar oracle (review follow-up)."""

from __future__ import annotations

import math
import random
import struct

import pytest

torch = pytest.importorskip("torch")

from orbit_engine_mjlab.expert_rules import (  # noqa: E402
    execute_expert_rules,
    reject_post_norm_for_internal_normalization,
    validate_expert_rule_config,
)
from orbit_engine_mjlab.expert_rules_torch import ErrorTracker, VectorizedExpertRules  # noqa: E402
from orbit_engine_mjlab.smoke_spec import SpecRejected  # noqa: E402

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def contract(cid: str, role: str, pid: str, fields: list[str]) -> dict:
    return {
        "contract_id": cid, "role": role, "policy_id": pid,
        "fields": [{"name": n, "component_type": "x", "params": {}} for n in fields],
        "source": "robot_state", "timestep": "control_step",
    }


def build(width: int) -> tuple[dict, list[dict], dict]:
    contracts = [
        contract("a_obs", "teacher", "a", ["s", "v"]),
        contract("b_obs", "teacher", "b", ["s"]),
    ]
    task = {"observation_contracts": contracts, "observations": [{"name": "s"}]}
    layouts = {"teacher_a": [("s", 1), ("v", width)], "teacher_b": [("s", 1)]}
    return task, contracts, layouts


def reduce_ref(vec: list[float], reduction: str) -> float:
    if reduction == "norm":
        return math.sqrt(sum(v * v for v in vec))
    if reduction == "l2_xy":
        return math.hypot(vec[0], vec[1])
    if reduction == "mean":
        return sum(vec) / len(vec)
    return (min if reduction == "min" else max)(vec)


def two_experts(op: str, value: float, reduction: str, extra: dict | None = None) -> dict:
    cond = {"type": "threshold", "field": "v", "op": op, "value": value, "reduce": reduction}
    return {
        "experts": [
            {"expert_id": "a", "priority": 2, "observation_contract_id": "a_obs", "selection": cond,
             "mask": {"type": "range", "field": "v", "min": value, "max": value, "reduce": reduction}},
            {"expert_id": "b", "priority": 1, "observation_contract_id": "b_obs",
             "selection": {"type": "threshold", "field": "s", "op": "lt", "value": 1e9}},
        ],
        "no_match_policy": {"strategy": "none"},
        **(extra or {}),
    }


def neighbours(x: float) -> list[float]:
    return [math.nextafter(x, -math.inf), x, math.nextafter(x, math.inf)]


# CUDA graphs only exist on CUDA, so the graph variant is generated per device instead of skipped.
DEVICE_GRAPH = [("cpu", False)] + ([("cuda:0", False), ("cuda:0", True)] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device, graph", DEVICE_GRAPH)
@pytest.mark.parametrize("reduction", ["norm", "l2_xy", "mean", "min", "max"])
def test_thresholds_at_exact_scalar_value_and_ulp_neighbours(device: str, graph: bool, reduction: str) -> None:
    rnd = random.Random(2024 + len(reduction))
    lengths = [2, 3, 4, 5, 8, 17, 31, 64]
    for width in lengths:
        task, contracts, layouts = build(width)
        n = 192
        rows = [[f32(rnd.uniform(-1, 1) * 10 ** rnd.randint(-3, 3)) for _ in range(width)] for _ in range(n)]
        values = torch.tensor([[0.0] + r for r in rows], dtype=torch.float32, device=device)
        obs = {"teacher_a": values, "teacher_b": torch.zeros(n, 1, device=device)}
        samples = [{"a_obs": {"s": 0.0, "v": r}, "b_obs": {"s": 0.0}} for r in rows]
        for index in rng_indices(n):
            for threshold in neighbours(reduce_ref(rows[index], reduction)):
                for op in ("gt", "gte", "lt", "lte", "eq"):
                    config = two_experts(op, threshold, reduction)
                    ref = execute_expert_rules(config, samples, task)
                    rules = VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device)
                    if graph:
                        assert rules.enable_cuda_graph(obs)
                        result, _ = rules.evaluate_step(obs)
                    else:
                        result = rules.evaluate(obs)
                    result.raise_if_errors()
                    assert result.selection_ids() == ref["selections"], (reduction, width, op, threshold)
                    assert result.mask_lists() == ref["masks"], (reduction, width, op, threshold)
                    assert result.coverage_dict() == ref["coverage"]


def rng_indices(n: int) -> list[int]:
    return [0, n // 3, n - 1]


@pytest.mark.parametrize("device", DEVICES)
def test_known_review_counterexamples(device: str) -> None:
    cases = [
        ("norm", [-0.998516857624054, -0.5765017867088318, 6.641585826873779], "gte"),
        ("l2_xy", [-4.756550312042236, 4.332715034484863], "eq"),
        ("norm", [2.8400638103485107, 9.302816390991211, -5.660089492797852], "eq"),
    ]
    for reduction, vec, op in cases:
        vec = [f32(v) for v in vec]
        task, contracts, layouts = build(len(vec))
        config = two_experts(op, reduce_ref(vec, reduction), reduction)
        obs = {"teacher_a": torch.tensor([[0.0] + vec], dtype=torch.float32, device=device),
               "teacher_b": torch.zeros(1, 1, device=device)}
        ref = execute_expert_rules(config, [{"a_obs": {"s": 0.0, "v": vec}, "b_obs": {"s": 0.0}}], task)
        rules = VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device)
        assert rules.evaluate(obs).selection_ids() == ref["selections"]


@pytest.mark.parametrize("device", DEVICES)
def test_float64_extremes_match_scalar(device: str) -> None:
    rnd = random.Random(9)
    task, contracts, layouts = build(4)
    rows = [[rnd.uniform(-1, 1) * 10 ** rnd.randint(-320, 150) for _ in range(4)] for _ in range(200)]
    obs = {"teacher_a": torch.tensor([[0.0] + r for r in rows], dtype=torch.float64, device=device),
           "teacher_b": torch.zeros(200, 1, dtype=torch.float64, device=device)}
    for reduction in ("norm", "l2_xy", "mean"):
        for row in rows[:40]:
            config = two_experts("eq", reduce_ref(row, reduction), reduction)
            samples = [{"a_obs": {"s": 0.0, "v": r}, "b_obs": {"s": 0.0}} for r in rows]
            ref = execute_expert_rules(config, samples, task)
            res = VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device).evaluate(obs)
            assert res.selection_ids() == ref["selections"]


# -- short-circuit and error parity ----------------------------------------------


def sc_task() -> tuple[dict, list[dict], dict]:
    return build(3)


def s_cond(field: str, op: str, value: float, **extra: object) -> dict:
    return {"type": "threshold", "field": field, "op": op, "value": value, **extra}


def run_both(config: dict, rows: list[list[float]], s_values: list[float], device: str):
    task, contracts, layouts = sc_task()
    n = len(rows)
    obs = {"teacher_a": torch.tensor([[s] + r for s, r in zip(s_values, rows)], dtype=torch.float64, device=device),
           "teacher_b": torch.zeros(n, 1, dtype=torch.float64, device=device)}
    samples = [{"a_obs": {"s": s, "v": r}, "b_obs": {"s": 0.0}} for s, r in zip(s_values, rows)]
    try:
        scalar = ("ok", execute_expert_rules(config, samples, task)["selections"])
    except SpecRejected as exc:
        scalar = ("err", exc.code)
    rules = VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device)
    result = rules.evaluate(obs)
    try:
        result.raise_if_errors()
        vector = ("ok", result.selection_ids())
    except SpecRejected as exc:
        vector = ("err", exc.code)
    return scalar, vector


def cfg_with(selection: dict) -> dict:
    return {"experts": [
        {"expert_id": "a", "priority": 2, "observation_contract_id": "a_obs", "selection": selection},
        {"expert_id": "b", "priority": 1, "observation_contract_id": "b_obs", "selection": s_cond("s", "lt", 1e9)},
    ], "no_match_policy": {"strategy": "none"}}


NAN = float("nan")
INF = float("inf")
BAD_ROWS = [[NAN, 0.0, 0.0], [INF, 0.0, 0.0], [0.0, -INF, 0.0], [1.0, 2.0, 3.0]]
NORM_GT = s_cond("v", "gt", 0.0, reduce="norm")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad", BAD_ROWS)
@pytest.mark.parametrize("s_value", [0.0, 20.0])
def test_and_or_short_circuit_error_parity(device: str, bad: list[float], s_value: float) -> None:
    trees = {
        "and_unreached": {"type": "and", "conditions": [s_cond("s", "gt", 10.0), NORM_GT]},
        "or_unreached": {"type": "or", "conditions": [s_cond("s", "lt", 1.0), NORM_GT]},
        "nested_and_or": {"type": "and", "conditions": [
            {"type": "or", "conditions": [s_cond("s", "gt", 10.0), s_cond("s", "lt", -5.0)]}, NORM_GT]},
        "nested_or_and": {"type": "or", "conditions": [
            {"type": "and", "conditions": [s_cond("s", "gt", 10.0), s_cond("s", "lt", 30.0)]}, NORM_GT]},
        "three_and": {"type": "and", "conditions": [s_cond("s", "gt", -1.0), s_cond("s", "lt", 5.0), NORM_GT]},
        "bare": NORM_GT,
    }
    for name, tree in trees.items():
        scalar, vector = run_both(cfg_with(tree), [bad], [s_value], device)
        assert scalar == vector, (name, bad, s_value, scalar, vector)


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_batch_error_depends_on_reached_envs_only(device: str) -> None:
    tree = {"type": "and", "conditions": [s_cond("s", "gt", 10.0), NORM_GT]}
    rows = [[NAN, 0, 0], [1.0, 2.0, 3.0], [NAN, 1, 1]]
    assert run_both(cfg_with(tree), rows, [0.0, 20.0, 0.0], device) == (("ok", ["b", "a", "b"]),) * 2
    scalar, vector = run_both(cfg_with(tree), rows, [0.0, 20.0, 30.0], device)
    assert scalar == vector == ("err", "EXPERT_RULE_INVALID_VALUE")


@pytest.mark.parametrize("device", DEVICES)
def test_reduction_result_must_be_finite(device: str) -> None:
    rows = [[1e200, 0.0, 0.0]]
    scalar, vector = run_both(cfg_with(NORM_GT), rows, [0.0], device)
    assert scalar == vector == ("err", "EXPERT_RULE_INVALID_VALUE")


@pytest.mark.parametrize("device", DEVICES)
def test_error_precedence_is_lowest_env_with_scalar_within_sample_order(device: str) -> None:
    task, contracts, layouts = build(3)
    config = {"experts": [
        {"expert_id": "a", "priority": 1, "observation_contract_id": "a_obs", "selection": s_cond("s", "gt", 5.0)},
        {"expert_id": "b", "priority": 1, "observation_contract_id": "b_obs", "selection": s_cond("s", "gt", 5.0, observation_contract_id="a_obs")},
    ], "no_match_policy": {"strategy": "reject"}}
    s_values = [0.0, 10.0]  # env0: nothing matches (reject), env1: both match at priority 1 (tie)
    obs = {"teacher_a": torch.tensor([[s, 0, 0, 0] for s in s_values], dtype=torch.float32, device=device),
           "teacher_b": torch.zeros(2, 1, device=device)}
    samples = [{"a_obs": {"s": s, "v": [0.0] * 3}, "b_obs": {"s": 0.0}} for s in s_values]
    with pytest.raises(SpecRejected) as scalar:
        execute_expert_rules(config, samples, task)
    result = VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device).evaluate(obs)
    with pytest.raises(SpecRejected) as vector:
        result.raise_if_errors()
    assert vector.value.code == scalar.value.code == "EXPERT_RULE_NO_MATCH_REJECTED"
    assert "samples[0]" in vector.value.target
    # only env 1 failing: tie reported with its env index
    result = VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device).evaluate(
        {"teacher_a": obs["teacher_a"][1:], "teacher_b": obs["teacher_b"][1:]}
    )
    with pytest.raises(SpecRejected) as tie:
        result.raise_if_errors()
    assert tie.value.code == "EXPERT_RULE_PRIORITY_TIE"


@pytest.mark.parametrize("device", DEVICES)
def test_error_tracker_reports_earliest_step_then_env(device: str) -> None:
    tracker = ErrorTracker(3, device)
    codes = [
        torch.tensor([0, 0, 0], dtype=torch.int8, device=device),
        torch.tensor([0, 4, 3], dtype=torch.int8, device=device),
        torch.tensor([1, 0, 0], dtype=torch.int8, device=device),
    ]
    for code in codes:
        tracker.update(code)
    with pytest.raises(SpecRejected) as info:
        tracker.raise_if_any()
    assert info.value.code == "EXPERT_RULE_NO_MATCH_REJECTED"
    assert "steps[1]" in info.value.target and "samples[1]" in info.value.target


# -- validation hardening -----------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_padded_ids_and_out_of_range_priority_are_rejected_by_validation(device: str) -> None:
    task, contracts, layouts = build(3)
    base = two_experts("gt", 0.0, "norm")

    def mutate(fn):
        config = {k: (v if k != "experts" else [dict(e) for e in v]) for k, v in base.items()}
        fn(config)
        return config

    bad = [
        mutate(lambda c: c["experts"][0].update(expert_id=" a ")),
        mutate(lambda c: c.update(no_match_policy={"strategy": "fallback", "fallback_expert_id": " b "})),
        mutate(lambda c: c.update(teacher_input_transforms=[
            {"expert_id": " a ", "fields": ["s"], "op": "zero", "stage": "pre_norm"}])),
        mutate(lambda c: c["experts"][0].update(priority=2**63)),
        mutate(lambda c: c["experts"][0].update(priority=-(2**63) - 1)),
    ]
    for config in bad:
        with pytest.raises(SpecRejected) as info:
            validate_expert_rule_config(config, task)
        assert info.value.code == "EXPERT_RULE_INVALID_CONFIG"
        with pytest.raises(SpecRejected):
            VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device)
    for edge in (2**63 - 1, -(2**63)):
        config = mutate(lambda c: c["experts"][0].update(priority=edge))
        VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device)


def test_post_norm_rejected_for_internally_normalized_teachers_pre_norm_allowed() -> None:
    config = {"teacher_input_transforms": [
        {"expert_id": "a", "fields": ["s"], "op": "zero", "stage": "pre_norm"},
        {"expert_id": "b", "fields": ["s"], "op": "zero", "stage": "post_norm"},
    ]}
    reject_post_norm_for_internal_normalization(config, {"a": True, "b": False})
    with pytest.raises(SpecRejected) as info:
        reject_post_norm_for_internal_normalization(config, {"a": False, "b": True})
    assert info.value.code == "EXPERT_RULE_POST_NORM_INTERNAL_NORMALIZATION"
    assert "teacher_input_transforms[1].stage" in info.value.target
    reject_post_norm_for_internal_normalization({}, {"a": True})
