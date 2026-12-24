"""Vectorized (tensor) rule engine vs the scalar reference, plus teacher input transforms.

Runs on CPU torch and, when available, CUDA. Skipped where torch is not installed.
"""

from __future__ import annotations

import random

import pytest

torch = pytest.importorskip("torch")

from orbit_engine_mjlab.distillation_config import split_vector_fields  # noqa: E402
from orbit_engine_mjlab.expert_rules import execute_expert_rules  # noqa: E402
from orbit_engine_mjlab.expert_rules_torch import (  # noqa: E402
    VectorizedExpertRules,
    ErrorTracker,
    route_teacher_outputs,
)
from orbit_engine_mjlab.observation_contracts import observation_group_name  # noqa: E402
from orbit_engine_mjlab.smoke_spec import SpecRejected  # noqa: E402

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])

# field name -> width, per contract
LAYOUT_SPEC = {
    "student": [("gen_scalar", 1), ("gen_vec3", 3), ("gen_vec5", 5)],
    "critic": [("gen_scalar", 1)],
    "alpha_obs": [("alpha", 1), ("flag", 1), ("vec3", 3), ("vec5", 5), ("cmd", 2)],
    "beta_obs": [("alpha", 1), ("beta", 1), ("flag", 1), ("vec3", 3), ("cmd", 2)],
    "gamma_obs": [("alpha", 1), ("vec5", 5), ("cmd", 2)],
}
POLICY = {"alpha_obs": "alpha", "beta_obs": "beta", "gamma_obs": "gamma"}


def _contract(contract_id: str) -> dict:
    role = "teacher" if contract_id in POLICY else contract_id
    fields = [{"name": n, "component_type": "x", "params": {}} for n, _ in LAYOUT_SPEC[contract_id]]
    return {
        "contract_id": contract_id,
        "role": role,
        "policy_id": POLICY.get(contract_id, contract_id),
        "fields": fields,
        "source": "robot_state",
        "timestep": "control_step",
    }


CONTRACTS = [_contract(cid) for cid in LAYOUT_SPEC]
TASK = {"observation_contracts": CONTRACTS, "observations": [{"name": "gen_scalar"}]}
LAYOUTS = {observation_group_name(c): LAYOUT_SPEC[c["contract_id"]] for c in CONTRACTS}
GROUP_OF = {c["contract_id"]: observation_group_name(c) for c in CONTRACTS}


def _obs(num_envs: int, device: str, seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    out = {}
    for group, layout in LAYOUTS.items():
        dim = sum(w for _, w in layout)
        # Quarter grid in [-2, 2]: exact in float32 and float64, hits boundaries often.
        grid = torch.randint(-8, 9, (num_envs, dim), generator=gen).to(torch.float32) / 4.0
        out[group] = grid.to(device)
    return out


def _samples(obs: dict[str, torch.Tensor]) -> list[dict]:
    num = next(iter(obs.values())).shape[0]
    samples = []
    for i in range(num):
        sample = {}
        for cid, group in GROUP_OF.items():
            sample[cid] = split_vector_fields(obs[group][i].tolist(), LAYOUTS[group])
        samples.append(sample)
    return samples


def _vec(contract_id: str, device: str, config: dict) -> VectorizedExpertRules:
    return VectorizedExpertRules(config, TASK, contracts=CONTRACTS, layouts=LAYOUTS, device=device)


def _assert_equivalent(config: dict, obs: dict, device: str) -> None:
    ref = execute_expert_rules(config, _samples(obs), TASK)
    result = _vec("alpha_obs", device, config).evaluate(obs)
    result.raise_if_errors()
    assert result.selection_ids() == ref["selections"]
    assert result.mask_lists() == ref["masks"]
    assert result.coverage_dict() == ref["coverage"]  # exact float equality


def _th(field, op, value, **extra):
    return {"type": "threshold", "field": field, "op": op, "value": value, **extra}


def _config(strategy: dict | None = None) -> dict:
    return {
        "experts": [
            {
                "expert_id": "alpha",
                "priority": 30,
                "observation_contract_id": "alpha_obs",
                "selection": {
                    "type": "and",
                    "conditions": [
                        _th("alpha", "lte", 0.5),
                        {"type": "boolean", "field": "flag", "equals": True},
                        {"type": "or", "conditions": [_th("vec3", "gte", 1.0, reduce="norm"), _th("vec5", "eq", 0.0, reduce="mean")]},
                    ],
                },
                "mask": {"type": "range", "field": "alpha", "min": -0.5, "max": 0.5},
            },
            {
                "expert_id": "beta",
                "priority": 20,
                "observation_contract_id": "beta_obs",
                "selection": {"type": "or", "conditions": [_th("beta", "gt", 0.25), _th("vec3", "lt", -0.5, reduce="min"), {"type": "boolean", "field": "flag", "equals": False}]},
            },
            {
                "expert_id": "gamma",
                "priority": 10,
                "observation_contract_id": "gamma_obs",
                "selection": {"type": "and", "conditions": [_th("vec5", "gte", 1.0, reduce="l2_xy"), _th("vec5", "lt", 1.5, reduce="max")]},
                "mask": {"type": "boolean", "field": "cmd", "equals": True},
            },
        ],
        "no_match_policy": strategy or {"strategy": "none"},
    }


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("strategy", [{"strategy": "none"}, {"strategy": "fallback", "fallback_expert_id": "gamma"}])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_equivalence_on_grid_boundaries(device: str, strategy: dict, seed: int) -> None:
    obs = _obs(257, device, seed)
    _assert_equivalent(_config(strategy), obs, device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reduction", ["x", "y", "z", "norm", "l2_xy", "mean", "min", "max"])
@pytest.mark.parametrize("op", ["gt", "gte", "lt", "lte", "eq"])
def test_every_operator_and_reduction_matches_scalar(device: str, reduction: str, op: str) -> None:
    obs = _obs(300, device, 7)
    for value in (-1.0, 0.0, 0.5, 1.0, 5.0 ** 0.5):
        config = {
            "experts": [
                {"expert_id": "alpha", "priority": 2, "observation_contract_id": "alpha_obs",
                 "selection": _th("vec5", op, value, reduce=reduction),
                 "mask": {"type": "range", "field": "vec5", "min": -1.0, "max": value, "reduce": reduction}},
                {"expert_id": "beta", "priority": 1, "observation_contract_id": "beta_obs",
                 "selection": _th("alpha", op, value)},
            ],
            "no_match_policy": {"strategy": "none"},
        }
        _assert_equivalent(config, obs, device)


@pytest.mark.parametrize("device", DEVICES)
def test_random_rule_configs_match_scalar(device: str) -> None:
    rnd = random.Random(1234)
    fields = {"alpha_obs": ["alpha", "flag", "vec3", "vec5", "cmd"], "beta_obs": ["alpha", "beta", "flag", "vec3", "cmd"]}
    widths = {n: w for spec in LAYOUT_SPEC.values() for n, w in spec}

    def leaf(cid: str) -> dict:
        name = rnd.choice(fields[cid])
        if widths[name] == 1:
            kind = rnd.choice(["threshold", "range", "boolean"])
            if kind == "boolean":
                return {"type": "boolean", "field": name, "equals": rnd.random() < 0.5}
            reduce = {}
        else:
            kind = rnd.choice(["threshold", "range", "boolean"])
            if kind == "boolean":
                return {"type": "boolean", "field": name, "equals": rnd.random() < 0.5}
            allowed = ["x", "y", "norm", "l2_xy", "mean", "min", "max"] + (["z"] if widths[name] >= 3 else [])
            reduce = {"reduce": rnd.choice(allowed)}
        value = rnd.randint(-8, 8) / 4.0
        if kind == "range":
            return {"type": "range", "field": name, "min": value, "max": value + rnd.randint(0, 6) / 4.0, **reduce}
        return {"type": "threshold", "field": name, "op": rnd.choice(["gt", "gte", "lt", "lte", "eq"]), "value": value, **reduce}

    def cond(cid: str, depth: int) -> dict:
        if depth == 0 or rnd.random() < 0.4:
            return leaf(cid)
        return {"type": rnd.choice(["and", "or"]), "conditions": [cond(cid, depth - 1) for _ in range(rnd.randint(1, 3))]}

    for trial in range(40):
        config = {
            "experts": [
                {"expert_id": eid, "priority": prio, "observation_contract_id": cid, "selection": cond(cid, 2),
                 **({"mask": cond(cid, 1)} if rnd.random() < 0.5 else {})}
                for eid, prio, cid in (("alpha", 3, "alpha_obs"), ("beta", 2, "beta_obs"))
            ],
            "no_match_policy": rnd.choice([{"strategy": "none"}, {"strategy": "fallback", "fallback_expert_id": "beta"}]),
        }
        _assert_equivalent(config, _obs(129, device, trial), device)


@pytest.mark.parametrize("device", DEVICES)
def test_cross_contract_condition(device: str) -> None:
    config = _config()
    config["experts"][0]["selection"] = {
        "type": "and",
        "conditions": [_th("alpha", "lte", 0.5), _th("beta", "gt", 0.0, observation_contract_id="beta_obs")],
    }
    _assert_equivalent(config, _obs(200, device, 3), device)


@pytest.mark.parametrize("device", DEVICES)
def test_empty_batch(device: str) -> None:
    obs = {g: torch.zeros(0, sum(w for _, w in layout), device=device) for g, layout in LAYOUTS.items()}
    config = _config()
    ref = execute_expert_rules(config, [], TASK)
    result = _vec("alpha_obs", device, config).evaluate(obs)
    assert result.selection_ids() == ref["selections"] == []
    assert result.coverage_dict() == ref["coverage"]


@pytest.mark.parametrize("device", DEVICES)
def test_priority_tie_is_an_error_like_scalar(device: str) -> None:
    config = {
        "experts": [
            {"expert_id": "alpha", "priority": 5, "observation_contract_id": "alpha_obs", "selection": _th("alpha", "gte", -9.0)},
            {"expert_id": "beta", "priority": 5, "observation_contract_id": "beta_obs", "selection": _th("alpha", "gte", -9.0)},
        ],
        "no_match_policy": {"strategy": "none"},
    }
    obs = _obs(4, device, 0)
    with pytest.raises(SpecRejected) as scalar:
        execute_expert_rules(config, _samples(obs), TASK)
    result = _vec("alpha_obs", device, config).evaluate(obs)
    with pytest.raises(SpecRejected) as vector:
        result.raise_if_errors()
    assert vector.value.code == scalar.value.code == "EXPERT_RULE_PRIORITY_TIE"
    tracker = ErrorTracker(4, device)
    tracker.update(result.error_code)
    with pytest.raises(SpecRejected) as tracked:
        tracker.raise_if_any()
    assert tracked.value.code == "EXPERT_RULE_PRIORITY_TIE"


@pytest.mark.parametrize("device", DEVICES)
def test_equal_priority_without_overlap_is_not_an_error(device: str) -> None:
    config = {
        "experts": [
            {"expert_id": "alpha", "priority": 5, "observation_contract_id": "alpha_obs", "selection": _th("alpha", "gte", 0.0)},
            {"expert_id": "beta", "priority": 5, "observation_contract_id": "beta_obs", "selection": _th("alpha", "lt", 0.0, observation_contract_id="alpha_obs")},
        ],
        "no_match_policy": {"strategy": "none"},
    }
    _assert_equivalent(config, _obs(64, device, 5), device)


@pytest.mark.parametrize("device", DEVICES)
def test_reject_no_match_is_an_error_like_scalar(device: str) -> None:
    config = {
        "experts": [
            {"expert_id": "alpha", "priority": 5, "observation_contract_id": "alpha_obs", "selection": _th("alpha", "gt", 100.0)},
        ],
        "no_match_policy": {"strategy": "reject"},
    }
    obs = _obs(4, device, 0)
    with pytest.raises(SpecRejected) as scalar:
        execute_expert_rules(config, _samples(obs), TASK)
    result = _vec("alpha_obs", device, config).evaluate(obs)
    with pytest.raises(SpecRejected) as vector:
        result.raise_if_errors()
    assert vector.value.code == scalar.value.code == "EXPERT_RULE_NO_MATCH_REJECTED"


@pytest.mark.parametrize("device", DEVICES)
def test_reject_policy_ok_when_everything_matches(device: str) -> None:
    config = {
        "experts": [
            {"expert_id": "alpha", "priority": 5, "observation_contract_id": "alpha_obs", "selection": _th("alpha", "gte", -9.0)},
        ],
        "no_match_policy": {"strategy": "reject"},
    }
    _assert_equivalent(config, _obs(16, device, 0), device)


@pytest.mark.parametrize("device", DEVICES)
def test_non_finite_observation_flagged_like_scalar(device: str) -> None:
    obs = _obs(4, device, 0)
    obs["teacher_alpha"][2, 0] = float("nan")
    config = _config()
    with pytest.raises(SpecRejected) as scalar:
        execute_expert_rules(config, _samples(obs), TASK)
    result = _vec("alpha_obs", device, config).evaluate(obs)
    with pytest.raises(SpecRejected) as vector:
        result.raise_if_errors()
    assert vector.value.code == scalar.value.code == "EXPERT_RULE_INVALID_VALUE"


@pytest.mark.parametrize("device", DEVICES)
def test_structural_errors_match_scalar_when_reached(device: str) -> None:
    obs = _obs(8, device, 1)
    for condition in (_th("vec3", "gt", 0.0), _th("alpha", "gt", 0.0, reduce="norm"), _th("alpha", "gt", 0.0, reduce="x")):
        config = _config()
        config["experts"][0]["selection"] = condition
        with pytest.raises(SpecRejected) as scalar:
            execute_expert_rules(config, _samples(obs), TASK)
        result = _vec("alpha_obs", device, config).evaluate(obs)
        with pytest.raises(SpecRejected) as vector:
            result.raise_if_errors()
        assert vector.value.code == scalar.value.code == "EXPERT_RULE_NON_SCALAR"
    # unreached structural error (first operand false everywhere): no error, like the scalar engine
    config = _config()
    config["experts"][0]["selection"] = {"type": "and", "conditions": [_th("alpha", "gt", 99.0), _th("vec3", "gt", 0.0)]}
    _assert_equivalent(config, obs, device)


@pytest.mark.parametrize("device", DEVICES)
def test_routing_matches_scalar_assembly(device: str) -> None:
    from orbit_engine_mjlab.distillation_loss import teacher_supervision_mask

    num, act = 97, 4
    obs = _obs(num, device, 11)
    config = _config({"strategy": "fallback", "fallback_expert_id": "gamma"})
    ref = execute_expert_rules(config, _samples(obs), TASK)
    rules = _vec("alpha_obs", device, config)
    result = rules.evaluate(obs)
    gen = torch.Generator().manual_seed(0)
    means = torch.randn(3, num, act, generator=gen).to(device)
    stds = (torch.rand(3, num, act, generator=gen) + 0.5).to(device)
    mean, std, supervise = route_teacher_outputs(result, means, stds)

    exp_mean = torch.zeros(num, act)
    exp_std = torch.ones(num, act)
    exp_sup = torch.zeros(num)
    gated = {e: teacher_supervision_mask(expert_id=e, selections=ref["selections"], masks=ref["masks"]) for e in rules.expert_ids}
    for i, e in enumerate(ref["selections"]):
        if e is not None and gated[e][i]:
            k = rules.expert_ids.index(e)
            exp_mean[i], exp_std[i], exp_sup[i] = means[k, i].cpu(), stds[k, i].cpu(), 1.0
    assert torch.equal(mean.cpu(), exp_mean)
    assert torch.equal(std.cpu(), exp_std)
    assert torch.equal(supervise.cpu(), exp_sup)
    assert float(supervise.sum()) > 0


# -- teacher input transforms ------------------------------------------------


def _transform_rules(transforms: list[dict]) -> dict:
    config = _config()
    config["teacher_input_transforms"] = transforms
    return config


def _tx(**kw) -> dict:
    base = {"expert_id": "alpha", "fields": ["cmd"], "op": "zero", "stage": "pre_norm"}
    base.update(kw)
    return base


@pytest.mark.parametrize("device", DEVICES)
def test_transform_zeroes_named_fields_only_where_condition_holds(device: str) -> None:
    obs = _obs(64, device, 21)
    cond = _th("alpha", "gt", 0.5, observation_contract_id="alpha_obs")
    rules = _vec("alpha_obs", device, _transform_rules([_tx(when=cond, fields=["vec3", "cmd"])]))
    ctx = rules.new_context(obs)
    masks = rules.evaluate_transform_conditions(ctx)
    raw = obs["teacher_alpha"]
    out = rules.apply_transforms("alpha", "pre_norm", raw, masks)
    expected = raw.clone()
    layout = LAYOUT_SPEC["alpha_obs"]
    offsets, pos = {}, 0
    for n, w in layout:
        offsets[n] = (pos, w)
        pos += w
    hit = raw[:, 0] > 0.5
    for name in ("vec3", "cmd"):
        s, w = offsets[name]
        expected[hit, s : s + w] = 0.0
    assert torch.equal(out, expected)
    assert hit.any() and (~hit).any()
    # raw env observation never mutated
    assert torch.equal(raw, obs["teacher_alpha"]) and out.data_ptr() != raw.data_ptr()
    # other experts and the other stage are untouched
    assert rules.apply_transforms("beta", "pre_norm", obs["teacher_beta"], masks) is obs["teacher_beta"]
    assert rules.apply_transforms("alpha", "post_norm", raw, masks) is raw


@pytest.mark.parametrize("device", DEVICES)
def test_transform_without_when_applies_to_every_env_and_constant_op(device: str) -> None:
    obs = _obs(16, device, 4)
    rules = _vec("alpha_obs", device, _transform_rules([_tx(op="constant", value=0.75, fields=["flag"])]))
    out = rules.apply_transforms("alpha", "pre_norm", obs["teacher_alpha"], [])
    assert torch.all(out[:, 1] == 0.75)
    assert torch.equal(out[:, 2:], obs["teacher_alpha"][:, 2:])


@pytest.mark.parametrize("device", DEVICES)
def test_pre_norm_and_post_norm_have_different_meaning(device: str) -> None:
    """Zero before normalization means physical 0 (normalized to -mean/std); after means mean."""
    obs = _obs(8, device, 9)
    raw = obs["teacher_alpha"]
    dim = raw.shape[1]
    mean = torch.full((dim,), 3.0, device=device)
    std = torch.full((dim,), 2.0, device=device)
    pre = _vec("alpha_obs", device, _transform_rules([_tx(stage="pre_norm", fields=["cmd"])]))
    post = _vec("alpha_obs", device, _transform_rules([_tx(stage="post_norm", fields=["cmd"])]))

    def run(rules: VectorizedExpertRules) -> torch.Tensor:
        x = rules.apply_transforms("alpha", "pre_norm", raw, [])
        x = (x - mean) / std
        return rules.apply_transforms("alpha", "post_norm", x, [])

    cmd = slice(dim - 2, dim)
    assert torch.all(run(pre)[:, cmd] == (0.0 - 3.0) / 2.0)  # physical zero, normalized
    assert torch.all(run(post)[:, cmd] == 0.0)  # normalized zero == the mean
    assert torch.equal(run(pre)[:, : dim - 2], run(post)[:, : dim - 2])


@pytest.mark.parametrize("device", DEVICES)
def test_when_is_evaluated_on_raw_observation_not_on_earlier_transform(device: str) -> None:
    obs = _obs(32, device, 13)
    cond = _th("alpha", "gt", 0.0, observation_contract_id="alpha_obs")
    items = [_tx(fields=["alpha"], when=cond), _tx(fields=["cmd"], when=cond)]
    rules = _vec("alpha_obs", device, _transform_rules(items))
    masks = rules.evaluate_transform_conditions(rules.new_context(obs))
    out = rules.apply_transforms("alpha", "pre_norm", obs["teacher_alpha"], masks)
    hit = obs["teacher_alpha"][:, 0] > 0.0
    assert torch.all(out[hit][:, -2:] == 0.0)  # second item still fired although alpha was zeroed first
    assert torch.equal(out[~hit], obs["teacher_alpha"][~hit])
