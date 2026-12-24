"""Bit-exact float64 sqrt near the top of the range, and the norm path built on it."""

from __future__ import annotations

import math
import random
import struct

import pytest

torch = pytest.importorskip("torch")

from orbit_engine_mjlab.expert_rules import execute_expert_rules  # noqa: E402
from orbit_engine_mjlab.expert_rules_torch import VectorizedExpertRules, _sqrt  # noqa: E402

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
DEVICE_GRAPH = [("cpu", False)] + ([("cuda:0", False), ("cuda:0", True)] if torch.cuda.is_available() else [])
DBL_MAX = 1.7976931348623157e308


def bits(x: float) -> int:
    return struct.unpack(">q", struct.pack(">d", x))[0]


def check_sqrt(values: list[float], device: str) -> None:
    got = _sqrt(torch.tensor(values, dtype=torch.float64, device=device)).tolist()
    for v, g in zip(values, got, strict=True):
        want = math.sqrt(v)
        assert bits(g) == bits(want), (repr(v), repr(g), repr(want))


@pytest.mark.parametrize("device", DEVICES)
def test_sqrt_top_of_range_band_ulp_by_ulp(device: str) -> None:
    values, v = [], DBL_MAX
    for _ in range(4000):
        values.append(v)
        v = math.nextafter(v, 0.0)
    band = [x for x in values if x >= 1.7976931080746007e308]
    assert band and band[0] == DBL_MAX
    check_sqrt(values, device)


@pytest.mark.parametrize("device", DEVICES)
def test_sqrt_exact_squares_near_1p34e154_and_scale_sweep(device: str) -> None:
    values = []
    x = 1.3407807929942596e154
    for _ in range(600):
        values.append(x * x)
        x = math.nextafter(x, 0.0)
    x = 1.3407807929942596e154
    for _ in range(600):
        x = math.nextafter(x, math.inf)
        if x * x < math.inf:
            values.append(x * x)
    rnd = random.Random(3)
    values += [rnd.uniform(1.0, 10.0) * 10.0 ** rnd.uniform(150, 155) for _ in range(6000)]
    values += [rnd.uniform(0.5, 1.0) * 10.0 ** e for e in range(290, 309) for _ in range(100)]
    check_sqrt([v for v in values if math.isfinite(v)], device)


@pytest.mark.parametrize("device", DEVICES)
def test_sqrt_special_values_and_ordinary_range(device: str) -> None:
    rnd = random.Random(8)
    values = [0.0, 5e-324, 2.2250738585072014e-308, 1.0, 2.0, 4.0, DBL_MAX, math.inf]
    values += [rnd.uniform(0, 1) * 10.0 ** rnd.randint(-320, 300) for _ in range(6000)]
    check_sqrt(values, device)
    nan = _sqrt(torch.tensor([float("nan"), -1.0], dtype=torch.float64, device=device)).tolist()
    assert all(math.isnan(n) for n in nan)


def contract(cid: str, role: str, pid: str, fields: list[str]) -> dict:
    return {
        "contract_id": cid, "role": role, "policy_id": pid,
        "fields": [{"name": n, "component_type": "x", "params": {}} for n in fields],
        "source": "robot_state", "timestep": "control_step",
    }


def setup(width: int):
    contracts = [contract("a_obs", "teacher", "a", ["s", "v"]), contract("b_obs", "teacher", "b", ["s"])]
    task = {"observation_contracts": contracts, "observations": [{"name": "s"}]}
    layouts = {"teacher_a": [("s", 1), ("v", width)], "teacher_b": [("s", 1)]}
    return task, contracts, layouts


def config_for(selection: dict, mask: dict | None = None) -> dict:
    expert = {"expert_id": "a", "priority": 2, "observation_contract_id": "a_obs", "selection": selection}
    if mask is not None:
        expert["mask"] = mask
    return {"experts": [
        expert,
        {"expert_id": "b", "priority": 1, "observation_contract_id": "b_obs",
         "selection": {"type": "threshold", "field": "s", "op": "lt", "value": 1e9}}],
        "no_match_policy": {"strategy": "none"}}


@pytest.mark.parametrize("device, graph", DEVICE_GRAPH)
def test_norm_threshold_full_path_at_top_of_range(device: str, graph: bool) -> None:
    task, contracts, layouts = setup(2)  # width 1 is a scalar field and cannot take `reduce`
    x = 1.3407807929942596e154
    xs = [x, math.nextafter(x, 0.0), math.nextafter(math.nextafter(x, 0.0), 0.0), 1.34e154, 1e150, 1.3407807929942594e154]
    xs = [v for v in xs if math.isfinite(v * v)]  # an overflowing square is an error in both engines
    assert x in xs
    obs = {"teacher_a": torch.tensor([[0.0, v, 0.0] for v in xs], dtype=torch.float64, device=device),
           "teacher_b": torch.zeros(len(xs), 1, dtype=torch.float64, device=device)}
    samples = [{"a_obs": {"s": 0.0, "v": [v, 0.0]}, "b_obs": {"s": 0.0}} for v in xs]
    for v in xs:
        base = math.sqrt(sum(t * t for t in [v, 0.0]))
        for threshold in (math.nextafter(base, 0.0), base, math.nextafter(base, math.inf)):
            for op in ("gt", "gte", "lt", "lte", "eq"):
                config = config_for({"type": "threshold", "field": "v", "op": op, "value": threshold, "reduce": "norm"})
                ref = execute_expert_rules(config, samples, task)
                rules = VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device)
                if graph:
                    assert rules.enable_cuda_graph(obs)
                    res, _ = rules.evaluate_step(obs)
                else:
                    res = rules.evaluate(obs)
                assert res.selection_ids() == ref["selections"], (repr(v), op, repr(threshold))
                assert res.mask_lists() == ref["masks"]


@pytest.mark.parametrize("device", DEVICES)
def test_min_max_signed_zero_does_not_change_selection(device: str) -> None:
    task, contracts, layouts = setup(3)
    rows = [[0.0, -0.0, 0.0], [-0.0, 0.0, -0.0], [-0.0, -0.0, -0.0], [0.0, 0.0, 0.0], [1.0, -0.0, 0.0], [-1.0, 0.0, -0.0]]
    obs = {"teacher_a": torch.tensor([[0.0] + r for r in rows], dtype=torch.float64, device=device),
           "teacher_b": torch.zeros(len(rows), 1, dtype=torch.float64, device=device)}
    samples = [{"a_obs": {"s": 0.0, "v": r}, "b_obs": {"s": 0.0}} for r in rows]
    for reduction in ("min", "max"):
        for threshold in (-5e-324, 0.0, -0.0, 5e-324):
            conds = [
                {"type": "threshold", "field": "v", "op": op, "value": threshold, "reduce": reduction}
                for op in ("gt", "gte", "lt", "lte", "eq")
            ] + [{"type": "range", "field": "v", "min": min(threshold, 0.0), "max": max(threshold, 0.0), "reduce": reduction}]
            for cond in conds:
                config = config_for(cond, cond)
                ref = execute_expert_rules(config, samples, task)
                res = VectorizedExpertRules(config, task, contracts=contracts, layouts=layouts, device=device).evaluate(obs)
                assert res.selection_ids() == ref["selections"]
                assert res.mask_lists() == ref["masks"]
                assert res.coverage_dict() == ref["coverage"]
