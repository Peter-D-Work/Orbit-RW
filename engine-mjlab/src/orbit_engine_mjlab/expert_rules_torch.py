"""GPU-vectorized Expert Selection, Expert Mask, and teacher input transforms.

Tensor twin of the scalar ``expert_rules.execute_expert_rules`` reference. Every
operator is evaluated for all environments at once on the observation device.
Nothing here calls ``.tolist()``, ``.item()`` or otherwise synchronizes with the
host.

Exactness. Observation slices are widened to float64 and compared against the
Python-float thresholds from configuration. The vector reductions reproduce the
scalar formulas bit for bit with explicit float64 operations:

* ``norm``/``mean``: CPython 3.12 ``sum()`` of floats (Neumaier compensated
  summation, then ``c`` added when finite), then ``sqrt`` or ``/ len``.
* ``l2_xy``: CPython 3.12 ``math.hypot`` (scaled, double-length ``vector_norm``
  with differential correction).
* ``x|y|z|min|max``: exact selections.

Error parity. The scalar engine raises ``SpecRejected`` while evaluating a
sample. Here each environment records the first error it would have raised, in
the scalar's order (expert order, selection then mask, left to right, with
``and``/``or`` short-circuit): a condition only reports an error for the
environments that actually reach it. After evaluation, a ``reject`` no-match or a
priority tie is recorded for environments without an earlier error. Callers check
the codes once per iteration (``ErrorTracker``), report the lowest
``(step, env)``, and so fail up to one iteration after the offending step. Nothing
from the failing iteration is persisted, because the check runs before metrics,
checkpoints and lineage are written. Layout mismatches (a field missing from the
engine layout) are rejected at compile time. They cannot occur for layouts derived
from validated contracts.

Teacher input transforms. ``when`` is evaluated on the raw environment
observation. ``stage: pre_norm`` runs before the teacher's external
normalization and ``post_norm`` after it. A teacher that normalizes inside its
model (artifact normalization ``none`` but ``obs_normalizer.*`` in the checkpoint)
cannot honor ``post_norm``; such configs are rejected at startup.

Requires torch. The CPU-safe contract validation stays in ``expert_rules``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from orbit_engine_mjlab.expert_rules import (
    _REDUCTION_MIN_LENGTH,
    TEACHER_INPUT_TRANSFORMS_KEY,
    find_teacher_contract,
    validate_expert_rule_config,
)
from orbit_engine_mjlab.observation_contracts import observation_group_name
from orbit_engine_mjlab.smoke_spec import SpecRejected

NO_EXPERT = -1

ERR_NONE = 0
ERR_INVALID_VALUE = 1
ERR_NON_SCALAR = 2
ERR_PRIORITY_TIE = 3
ERR_NO_MATCH_REJECTED = 4
_ERR_SPEC: dict[int, tuple[str, str]] = {
    ERR_INVALID_VALUE: ("EXPERT_RULE_INVALID_VALUE", "observation value must be a finite number"),
    ERR_NON_SCALAR: (
        "EXPERT_RULE_NON_SCALAR",
        "threshold and range rules read a named scalar field or a valid vector reduction",
    ),
    ERR_PRIORITY_TIE: ("EXPERT_RULE_PRIORITY_TIE", "experts tied at the highest priority"),
    ERR_NO_MATCH_REJECTED: (
        "EXPERT_RULE_NO_MATCH_REJECTED",
        "no expert matched and no_match_policy is reject",
    ),
}

_DBL_MIN = 2.2250738585072014e-308


# -- bit-exact emulation of the scalar reductions -------------------------------


def _py_sum(terms: Sequence[torch.Tensor]) -> torch.Tensor:
    """CPython 3.12 ``sum()`` over floats: Neumaier compensation, ``c`` added if finite."""
    total = terms[0] + 0.0  # int 0 + float
    comp = torch.zeros_like(total)
    for x in terms[1:]:
        t = total + x
        comp = comp + torch.where(total.abs() >= x.abs(), (total - t) + x, (x - t) + total)
        total = t
    return torch.where((comp != 0) & torch.isfinite(comp), total + comp, total)


def _split(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c = a * 134217729.0
    hi = c - (c - a)
    return hi, a - hi


def _product_error(a: torch.Tensor, b: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Exact ``a*b - p`` (Dekker), equal to ``fma(a, b, -p)`` away from over/underflow."""
    ah, al = _split(a)
    bh, bl = _split(b)
    return ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _sqrt(v: torch.Tensor) -> torch.Tensor:
    """Correctly rounded float64 square root (``math.sqrt``).

    ``torch.sqrt`` on CPU is not guaranteed correctly rounded, so the estimate is
    refined: of the estimate and its two neighbours, pick the one whose exact
    residual ``v - c*c`` (Dekker product) is smallest.
    """
    # Dekker products overflow when c*c is within ~3e-8 of DBL_MAX, and underflow for tiny v.
    # Scaling v by an even power of two is exact and sqrt(v * 2**2k) = sqrt(v) * 2**k exactly,
    # so rounding is unaffected: large v is scaled down by 2**1000, tiny v up by 2**1000.
    small = (v > 0) & (v < 2.0**-900)
    large = torch.isfinite(v) & (v >= 2.0**900)
    v = torch.where(small, v * 2.0**1000, torch.where(large, v * 2.0**-1000, v))
    est = torch.sqrt(v)
    best = est
    best_res = None
    for cand in (torch.nextafter(est, torch.zeros_like(est)), est, torch.nextafter(est, torch.full_like(est, float("inf")))):
        prod = cand * cand
        residual = ((v - prod) - _product_error(cand, cand, prod)).abs()
        if best_res is None:
            best, best_res = cand, residual
        else:
            better = residual < best_res
            best = torch.where(better, cand, best)
            best_res = torch.where(better, residual, best_res)
    result = torch.where(torch.isfinite(v) & (v > 0), best, est)
    return torch.where(small, result * 2.0**-500, torch.where(large, result * 2.0**500, result))


def _pow2_scale(exponent: torch.Tensor) -> torch.Tensor:
    """Exactly ``ldexp(1.0, -exponent)`` built from the IEEE-754 bit pattern."""
    biased = 1023 - exponent.to(torch.int64)
    normal = biased << 52
    bits = torch.where(biased >= 1, normal, torch.where(biased == 0, 1 << 51, 1 << 50))
    return bits.view(torch.float64)


def _vector_norm(vectors: Sequence[torch.Tensor], largest: torch.Tensor) -> torch.Tensor:
    """CPython 3.12 ``vector_norm`` for finite, non-negative ``vectors`` with ``max_e >= -1023``."""
    _, exponent = torch.frexp(largest)
    scale = _pow2_scale(exponent)
    csum = torch.ones_like(largest)
    frac1 = torch.zeros_like(largest)
    frac2 = torch.zeros_like(largest)
    for v in vectors:
        x = v * scale
        hi = x * x
        lo = _product_error(x, x, hi)
        s_hi = csum + hi
        s_lo = (csum - s_hi) + hi
        csum = s_hi
        frac1 = frac1 + lo
        frac2 = frac2 + s_lo
    h = _sqrt((csum - 1.0) + (frac1 + frac2))
    neg_h = -h
    hi = neg_h * h
    lo = _product_error(neg_h, h, hi)
    s_hi = csum + hi
    s_lo = (csum - s_hi) + hi
    csum = s_hi
    frac1 = frac1 + lo
    frac2 = frac2 + s_lo
    correction = (csum - 1.0) + (frac1 + frac2)
    h = h + correction / (2.0 * h)
    result = h / scale
    return torch.where(largest == 0, largest, result)


def _hypot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """CPython 3.12 ``math.hypot(a, b)`` for finite inputs."""
    ax, ay = a.abs(), b.abs()
    largest = torch.maximum(ax, ay)
    _, exponent = torch.frexp(largest)
    tiny = exponent < -1023  # CPython rescales subnormal-range inputs by DBL_MIN
    ax = torch.where(tiny, ax / _DBL_MIN, ax)
    ay = torch.where(tiny, ay / _DBL_MIN, ay)
    result = _vector_norm([ax, ay], torch.where(tiny, largest / _DBL_MIN, largest))
    return torch.where(tiny, result * _DBL_MIN, result)


def _reduce(x: torch.Tensor, reduction: str) -> torch.Tensor:
    """Scalar-engine reductions, bit-identical. ``x`` is ``(num_envs, width)`` float64."""
    columns = [x[:, i] for i in range(x.shape[-1])]
    if reduction == "x":
        return columns[0]
    if reduction == "y":
        return columns[1]
    if reduction == "z":
        return columns[2]
    if reduction == "norm":
        return _sqrt(_py_sum([c * c for c in columns]))
    if reduction == "l2_xy":
        return _hypot(columns[0], columns[1])
    if reduction == "mean":
        return _py_sum(columns) / torch.full_like(columns[0], float(len(columns)))
    # min/max: the reduced value may differ from Python's only in the sign of a zero when
    # 0.0 and -0.0 are mixed (torch.amin/amax keep either). Comparisons treat them as equal,
    # so selection, masks and coverage are unaffected.
    if reduction == "min":
        return x.amin(dim=-1)
    return x.amax(dim=-1)


# -- evaluation context and condition compiler -----------------------------------


class _EvalContext:
    """Per-step cache of float64 observation groups plus per-env first-error codes."""

    def __init__(self, obs: Any, group_dims: Mapping[str, int], device: torch.device) -> None:
        self._obs = obs
        self._group_dims = group_dims
        self.device = device
        self._cache: dict[str, torch.Tensor] = {}
        self._finite: dict[str, torch.Tensor] = {}
        self.num_envs = self._infer_num_envs()
        self.err = torch.zeros(self.num_envs, dtype=torch.int8, device=device)
        self.all_envs = torch.ones(self.num_envs, dtype=torch.bool, device=device)

    def _infer_num_envs(self) -> int:
        for name in self._group_dims:
            try:
                return int(self._obs[name].shape[0])
            except (KeyError, TypeError):
                continue
        raise SpecRejected("EXPERT_RULE_MISSING_FIELD", "no observation group is available", "observations")

    def group(self, name: str) -> torch.Tensor:
        cached = self._cache.get(name)
        if cached is not None:
            return cached
        try:
            tensor = self._obs[name]
        except (KeyError, TypeError) as exc:
            raise SpecRejected(
                "EXPERT_RULE_MISSING_FIELD",
                f"observation group {name!r} is missing",
                name,
            ) from exc
        expected = self._group_dims[name]
        if tensor.ndim != 2 or int(tensor.shape[-1]) != expected:
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                f"observation group {name!r} has shape {tuple(tensor.shape)}, expected (num_envs, {expected})",
                name,
            )
        wide = tensor.to(device=self.device, dtype=torch.float64)
        self._cache[name] = wide
        return wide

    def finite(self, name: str) -> torch.Tensor:
        cached = self._finite.get(name)
        if cached is None:
            cached = torch.isfinite(self.group(name))
            self._finite[name] = cached
        return cached

    def record(self, code: int, where: torch.Tensor) -> None:
        """Keep the first error per environment (scalar order)."""
        self.err = self.err.masked_fill((self.err == 0) & where, code)


_Condition = Callable[[_EvalContext, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class _FieldRef:
    group: str
    offset: int
    width: int


def _build_field_index(
    contracts: Sequence[dict[str, Any]],
    layouts: Mapping[str, Sequence[tuple[str, int]]],
) -> tuple[dict[str, dict[str, _FieldRef]], dict[str, int]]:
    index: dict[str, dict[str, _FieldRef]] = {}
    dims: dict[str, int] = {}
    for contract in contracts:
        group = observation_group_name(contract)
        layout = layouts.get(group)
        if layout is None:
            continue
        offset = 0
        fields: dict[str, _FieldRef] = {}
        for name, width in layout:
            fields[name] = _FieldRef(group=group, offset=offset, width=int(width))
            offset += int(width)
        index[str(contract.get("contract_id") or "")] = fields
        dims[group] = offset
    return index, dims


_COMPARATORS: dict[str, Callable[[torch.Tensor, float], torch.Tensor]] = {
    "gt": lambda x, v: x > v,
    "gte": lambda x, v: x >= v,
    "lt": lambda x, v: x < v,
    "lte": lambda x, v: x <= v,
    "eq": lambda x, v: x == v,
}


class _ConditionCompiler:
    def __init__(self, contracts: Sequence[dict[str, Any]], layouts: Mapping[str, Sequence[tuple[str, int]]]) -> None:
        self.fields, self.group_dims = _build_field_index(contracts, layouts)
        self.read_groups: set[str] = set()

    def compile(self, condition: dict[str, Any], *, default_contract_id: str, target: str) -> _Condition:
        """Compile to ``fn(ctx, reached) -> bool (num_envs,)``.

        ``reached`` marks the environments for which the scalar engine would
        evaluate this condition. Errors are only recorded there.
        """
        condition_type = str(condition.get("type") or "")
        if condition_type in {"and", "or"}:
            children = [
                self.compile(child, default_contract_id=default_contract_id, target=f"{target}.conditions[{i}]")
                for i, child in enumerate(condition.get("conditions") or [])
            ]
            is_and = condition_type == "and"

            def combined(ctx: _EvalContext, reached: torch.Tensor) -> torch.Tensor:
                result = children[0](ctx, reached)
                for child in children[1:]:
                    # all()/any() stop at the first False/True: later children only run where undecided.
                    live = reached & (result if is_and else ~result)
                    outcome = child(ctx, live)
                    result = (result & outcome) if is_and else (result | outcome)
                return result

            return combined

        contract_id = str(condition.get("observation_contract_id") or default_contract_id)
        field_name = str(condition.get("field") or "")
        ref = self.fields.get(contract_id, {}).get(field_name)
        if ref is None:
            raise SpecRejected(
                "EXPERT_RULE_MISSING_FIELD",
                f"observation field {field_name!r} on contract {contract_id!r} has no engine layout",
                f"{target}.{field_name}",
            )
        self.read_groups.add(ref.group)

        def read(ctx: _EvalContext) -> torch.Tensor:
            return ctx.group(ref.group)[:, ref.offset : ref.offset + ref.width]

        if condition_type == "boolean":
            expected = bool(condition.get("equals", True))

            def boolean(ctx: _EvalContext, reached: torch.Tensor) -> torch.Tensor:
                values = read(ctx)
                if ref.width == 1:
                    truthy = values[:, 0] != 0
                else:
                    truthy = torch.ones(values.shape[0], dtype=torch.bool, device=values.device)
                return truthy if expected else ~truthy

            return boolean

        reduction = condition.get("reduce")
        structural_error = False
        if reduction is None:
            structural_error = ref.width != 1
        else:
            structural_error = ref.width == 1 or ref.width < _REDUCTION_MIN_LENGTH[str(reduction)]
        if structural_error:
            # The scalar engine raises EXPERT_RULE_NON_SCALAR only when it reaches the condition.
            def unreadable(ctx: _EvalContext, reached: torch.Tensor) -> torch.Tensor:
                ctx.record(ERR_NON_SCALAR, reached)
                return torch.zeros_like(reached)

            return unreadable

        def scalar(ctx: _EvalContext, reached: torch.Tensor) -> torch.Tensor:
            values = read(ctx)
            fin = ctx.finite(ref.group)[:, ref.offset : ref.offset + ref.width]
            bad = ~fin.all(dim=-1)
            if reduction is None:
                number = values[:, 0]
            else:
                number = _reduce(values, str(reduction))
                bad = bad | ~torch.isfinite(number)
            ctx.record(ERR_INVALID_VALUE, reached & bad)
            return number

        if condition_type == "range":
            low = float(condition["min"])
            high = float(condition["max"])
            return lambda ctx, reached: (lambda n: (n >= low) & (n <= high))(scalar(ctx, reached))
        comparator = _COMPARATORS[str(condition.get("op") or "")]
        threshold = float(condition["value"])
        return lambda ctx, reached: comparator(scalar(ctx, reached), threshold)


class ErrorTracker:
    """Accumulates per-env first errors across steps; one host sync in ``raise_if_any``."""

    def __init__(self, num_envs: int, device: str | torch.device) -> None:
        self._num_envs = int(num_envs)
        self._step = torch.full((self._num_envs,), -1, dtype=torch.int64, device=device)
        self._code = torch.zeros(self._num_envs, dtype=torch.int8, device=device)
        self._env = torch.arange(self._num_envs, dtype=torch.int64, device=device)
        self._count = 0

    def update(self, error_code: torch.Tensor) -> None:
        new = (self._step < 0) & (error_code > 0)
        self._step = self._step.masked_fill(new, self._count)
        self._code = torch.where(new, error_code, self._code)
        self._count += 1

    def raise_if_any(self) -> None:
        if not self._num_envs or not self._count:
            return
        sentinel = torch.iinfo(torch.int64).max
        key = torch.where(self._step >= 0, self._step * self._num_envs + self._env, torch.full_like(self._step, sentinel))
        first_key = key.min()
        first_env = torch.remainder(first_key, self._num_envs).clamp(max=self._num_envs - 1)
        # One host sync: the earliest key and its error code are fetched together.
        first, code = torch.stack([first_key, self._code[first_env].to(torch.int64)]).tolist()
        if first == sentinel:
            return
        step, env = divmod(int(first), self._num_envs)
        _raise_code(int(code), f"steps[{step}].samples[{env}]")


def _raise_code(code: int, target: str) -> None:
    error_code, message = _ERR_SPEC[code]
    raise SpecRejected(error_code, message, target)


@dataclass
class VectorRuleResult:
    """Per-environment routing decided by the vectorized rule engine.

    ``selected`` holds the index into ``expert_ids`` (``-1`` for no expert).
    ``masks`` is ``(num_experts, num_envs)``. ``coverage`` is ``(num_experts,)``
    float64. ``error_code`` is ``(num_envs,)`` int8: 0, or the ``ERR_*`` code of
    the first error the scalar engine would raise for that environment.
    """

    expert_ids: tuple[str, ...]
    selected: torch.Tensor
    masks: torch.Tensor
    coverage: torch.Tensor
    error_code: torch.Tensor

    def selection_ids(self) -> list[str | None]:
        """Host copy for tests and diagnostics. Synchronizes."""
        return [None if i < 0 else self.expert_ids[i] for i in self.selected.tolist()]

    def mask_lists(self) -> dict[str, list[bool]]:
        rows = self.masks.tolist()
        return {expert_id: [bool(v) for v in rows[i]] for i, expert_id in enumerate(self.expert_ids)}

    def coverage_dict(self) -> dict[str, float]:
        values = self.coverage.tolist()
        return {expert_id: float(values[i]) for i, expert_id in enumerate(self.expert_ids)}

    def raise_if_errors(self) -> None:
        """Raise what the scalar engine raises: the lowest environment's first error."""
        failing = (self.error_code > 0).nonzero()
        if failing.numel() == 0:
            return
        env = int(failing[0].item())
        _raise_code(int(self.error_code[env].item()), f"samples[{env}]")


@dataclass(frozen=True)
class _CompiledTransform:
    expert_id: str
    stage: str
    columns: torch.Tensor
    value: float
    when_index: int | None


class VectorizedExpertRules:
    """Compiled rule set evaluated entirely on tensors."""

    def __init__(
        self,
        config: dict[str, Any],
        task_revision: dict[str, Any],
        *,
        contracts: Sequence[dict[str, Any]],
        layouts: Mapping[str, Sequence[tuple[str, int]]],
        device: str | torch.device,
    ) -> None:
        validated = validate_expert_rule_config(config, task_revision)
        self.device = torch.device(device)
        self._compiler = _ConditionCompiler(contracts, layouts)
        experts = list(validated["experts"])
        policy = dict(validated["no_match_policy"])
        self.expert_ids: tuple[str, ...] = tuple(str(e["expert_id"]) for e in experts)
        self._selection: list[_Condition] = []
        self._mask: list[_Condition | None] = []
        for expert in experts:
            expert_id = str(expert["expert_id"])
            contract_id = str(expert["observation_contract_id"])
            self._selection.append(
                self._compiler.compile(
                    expert["selection"], default_contract_id=contract_id, target=f"{expert_id}.selection"
                )
            )
            self._mask.append(
                self._compiler.compile(expert["mask"], default_contract_id=contract_id, target=f"{expert_id}.mask")
                if "mask" in expert
                else None
            )
        self._priority = torch.tensor(
            [int(e["priority"]) for e in experts], dtype=torch.int64, device=self.device
        ).unsqueeze(1)
        self._strategy = str(policy.get("strategy") or "")
        self._fallback_index = NO_EXPERT
        if self._strategy == "fallback":
            fallback_id = str(policy["fallback_expert_id"])
            if fallback_id not in self.expert_ids:
                raise SpecRejected(
                    "EXPERT_RULE_INVALID_CONFIG",
                    f"fallback expert {fallback_id!r} is not declared",
                    "expert_rules.no_match_policy.fallback_expert_id",
                )
            self._fallback_index = self.expert_ids.index(fallback_id)
        self.group_dims = self._compiler.group_dims
        self._transforms = _compile_transforms(
            validated.get(TEACHER_INPUT_TRANSFORMS_KEY),
            experts=experts,
            contracts=contracts,
            compiler=self._compiler,
            layouts=layouts,
            device=self.device,
        )
        self._num_envs_cache: dict[int, torch.Tensor] = {}
        self._graph: Any = None
        self._graph_inputs: dict[str, torch.Tensor] = {}
        self._graph_output: tuple[VectorRuleResult, list[torch.Tensor]] | None = None

    # -- evaluation -----------------------------------------------------------

    def _num_envs_tensor(self, num_envs: int) -> torch.Tensor:
        cached = self._num_envs_cache.get(num_envs)
        if cached is None:
            cached = torch.full((1,), float(num_envs), dtype=torch.float64, device=self.device)
            self._num_envs_cache[num_envs] = cached
        return cached

    def new_context(self, obs: Any) -> _EvalContext:
        return _EvalContext(obs, self.group_dims, self.device)

    def evaluate(self, obs: Any, *, ctx: _EvalContext | None = None) -> VectorRuleResult:
        ctx = ctx or self.new_context(obs)
        selections = []
        masks = []
        for select, mask in zip(self._selection, self._mask, strict=True):
            chosen = select(ctx, ctx.all_envs)
            selections.append(chosen)
            masks.append(chosen if mask is None else mask(ctx, ctx.all_envs))
        sel = torch.stack(selections)
        mask_matrix = torch.stack(masks)

        sentinel = torch.iinfo(torch.int64).min
        ranked = torch.where(sel, self._priority, torch.full_like(self._priority, sentinel))
        highest = ranked.amax(dim=0)
        winners = sel & (self._priority == highest)
        any_match = sel.any(dim=0)
        tie = any_match & (winners.sum(dim=0) > 1)
        first_winner = winners.to(torch.int32).argmax(dim=0)
        no_match_value = torch.full_like(first_winner, self._fallback_index)
        selected = torch.where(any_match, first_winner, no_match_value).to(torch.int64)
        rejected = (~any_match) if self._strategy == "reject" else torch.zeros_like(any_match)

        num_envs = int(sel.shape[1])
        if num_envs:
            # Tensor divisor: a Python-scalar divisor may be applied as a reciprocal multiply on CUDA.
            coverage = mask_matrix.sum(dim=1).to(torch.float64) / self._num_envs_tensor(num_envs)
        else:
            coverage = torch.zeros(len(self.expert_ids), dtype=torch.float64, device=self.device)
        # Scalar order per sample: evaluation errors first, then the selection error.
        selection_error = torch.where(
            rejected,
            ERR_NO_MATCH_REJECTED,
            torch.where(tie, ERR_PRIORITY_TIE, ERR_NONE),
        ).to(torch.int8)
        error_code = torch.where(ctx.err > 0, ctx.err, selection_error)
        return VectorRuleResult(
            expert_ids=self.expert_ids,
            selected=selected,
            masks=mask_matrix,
            coverage=coverage,
            error_code=error_code,
        )

    # -- per-step entry point ---------------------------------------------------

    def _eager_step(self, obs: Any) -> tuple[VectorRuleResult, list[torch.Tensor]]:
        result = self.evaluate(obs)
        if self._transforms[1]:
            # Transform conditions are not part of the scalar reference: their errors rank after rule errors.
            when_ctx = self.new_context(obs)
            when_masks = self.evaluate_transform_conditions(when_ctx)
            result.error_code = torch.where(result.error_code > 0, result.error_code, when_ctx.err)
            return result, when_masks
        return result, []

    def enable_cuda_graph(self, obs: Any) -> bool:
        """Capture rule evaluation as one CUDA graph; the per-step cost then stays flat.

        Rule evaluation is ~90 tiny kernels, so eager launch overhead dominates at
        any env count. Returns False (and stays eager) when capture is unavailable.
        """
        if self.device.type != "cuda":
            return False
        try:
            inputs = {g: obs[g].detach().clone() for g in sorted(self._compiler.read_groups)}
            side = torch.cuda.Stream(device=self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._eager_step(inputs)
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = self._eager_step(inputs)
        except RuntimeError:
            self._graph = None
            return False
        self._graph, self._graph_inputs, self._graph_output = graph, inputs, output
        return True

    def evaluate_step(self, obs: Any) -> tuple[VectorRuleResult, list[torch.Tensor]]:
        """Rules plus ``when`` masks for one environment step.

        With a captured graph the returned tensors are graph-owned and overwritten
        by the next call, so consume or copy them within the step.
        """
        if self._graph is None:
            return self._eager_step(obs)
        for name, buffer in self._graph_inputs.items():
            buffer.copy_(obs[name])
        self._graph.replay()
        assert self._graph_output is not None
        return self._graph_output

    # -- teacher input transforms ---------------------------------------------

    @property
    def has_transforms(self) -> bool:
        return bool(self._transforms[0])

    def evaluate_transform_conditions(self, ctx: _EvalContext) -> list[torch.Tensor]:
        """Boolean ``(num_envs,)`` mask per ``when`` condition, on the raw observations."""
        return [when(ctx, ctx.all_envs) for when in self._transforms[1]]

    def apply_transforms(
        self,
        expert_id: str,
        stage: str,
        values: torch.Tensor,
        when_masks: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Return ``values`` with this expert's transforms for ``stage`` applied.

        The input tensor (a view of the environment observation) is never mutated.
        """
        items = [t for t in self._transforms[0] if t.expert_id == expert_id and t.stage == stage]
        if not items:
            return values
        out = values.clone()
        for item in items:
            current = out[:, item.columns]
            fill = torch.full_like(current, item.value)
            if item.when_index is not None:
                fill = torch.where(when_masks[item.when_index].unsqueeze(1), fill, current)
            out[:, item.columns] = fill
        return out


def _compile_transforms(
    transforms: Any,
    *,
    experts: Sequence[dict[str, Any]],
    contracts: Sequence[dict[str, Any]],
    compiler: _ConditionCompiler,
    layouts: Mapping[str, Sequence[tuple[str, int]]],
    device: torch.device,
) -> tuple[list[_CompiledTransform], list[_Condition]]:
    compiled: list[_CompiledTransform] = []
    conditions: list[_Condition] = []
    if not transforms:
        return compiled, conditions
    expert_contracts = {str(e["expert_id"]): str(e["observation_contract_id"]) for e in experts}
    for index, item in enumerate(transforms):
        expert_id = str(item["expert_id"])
        teacher_contract = find_teacher_contract(list(contracts), expert_id)
        if teacher_contract is None:
            raise SpecRejected(
                "EXPERT_RULE_MISSING_CONTRACT",
                f"task declares no teacher observation contract for expert {expert_id!r}",
                f"{TEACHER_INPUT_TRANSFORMS_KEY}[{index}].expert_id",
            )
        group = observation_group_name(teacher_contract)
        offsets: dict[str, tuple[int, int]] = {}
        position = 0
        for name, width in layouts[group]:
            offsets[name] = (position, int(width))
            position += int(width)
        columns: list[int] = []
        for name in item["fields"]:
            start, width = offsets[str(name)]
            columns.extend(range(start, start + width))
        when_index = None
        if "when" in item:
            when_index = len(conditions)
            conditions.append(
                compiler.compile(
                    item["when"],
                    default_contract_id=expert_contracts[expert_id],
                    target=f"{TEACHER_INPUT_TRANSFORMS_KEY}[{index}].when",
                )
            )
        compiled.append(
            _CompiledTransform(
                expert_id=expert_id,
                stage=str(item["stage"]),
                columns=torch.tensor(columns, dtype=torch.int64, device=device),
                value=float(item["value"]) if item["op"] == "constant" else 0.0,
                when_index=when_index,
            )
        )
    return compiled, conditions


def route_teacher_outputs(
    result: VectorRuleResult,
    teacher_means: torch.Tensor,
    teacher_stds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather each environment's selected-teacher output without host loops.

    ``teacher_means`` / ``teacher_stds`` are ``(num_experts, num_envs, action_dim)``
    in ``result.expert_ids`` order. Returns ``(mean, std, supervise)`` where
    unsupervised rows hold mean 0, std 1, supervise 0. Supervision requires the
    selected expert and its own mask, matching ``teacher_supervision_mask``.
    """
    num_envs = int(result.selected.shape[0])
    rows = torch.arange(num_envs, device=result.selected.device)
    chosen = result.selected.clamp(min=0)
    supervise = (result.selected >= 0) & result.masks[chosen, rows]
    gate = supervise.unsqueeze(1)
    mean = torch.where(gate, teacher_means[chosen, rows], torch.zeros_like(teacher_means[0]))
    std = torch.where(gate, teacher_stds[chosen, rows], torch.ones_like(teacher_stds[0]))
    return mean, std, supervise.to(mean.dtype)
