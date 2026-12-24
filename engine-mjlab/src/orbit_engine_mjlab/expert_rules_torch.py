"""GPU-vectorized Expert Selection, Expert Mask, and teacher input transforms.

Tensor twin of the scalar ``expert_rules.execute_expert_rules`` reference. Every
operator is evaluated for all environments at once on the observation device.
Nothing here calls ``.tolist()``, ``.item()`` or otherwise synchronizes with the
host. Conditions that the scalar engine reports with ``SpecRejected`` at
evaluation time (non-finite observations, priority ties, ``reject`` no-match)
are recorded as device-side flags. Callers check them once per iteration with
``raise_for_error_flags``.

Numerics: observation slices are widened to float64 and compared against the
Python-float thresholds from configuration, exactly like the scalar engine
that receives float32 values converted to Python floats.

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

ERROR_INVALID_VALUE = 0
ERROR_PRIORITY_TIE = 1
ERROR_NO_MATCH_REJECTED = 2
NO_EXPERT = -1


class _EvalContext:
    """Per-step cache of float64 observation groups plus device-side error flags."""

    def __init__(
        self,
        obs: Any,
        group_dims: Mapping[str, int],
        used_columns: Mapping[str, torch.Tensor],
        device: torch.device,
    ) -> None:
        self._obs = obs
        self._group_dims = group_dims
        self._used_columns = used_columns
        self.device = device
        self._cache: dict[str, torch.Tensor] = {}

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

    def invalid_flag(self) -> torch.Tensor:
        """True when any numeric field read by a scalar condition is non-finite.

        One reduction per observation group, over the columns that numeric
        conditions read (``used_columns``), instead of one per condition.
        """
        bad = [
            ~torch.isfinite(self._cache[name][:, cols]).all()
            for name, cols in self._used_columns.items()
            if name in self._cache
        ]
        if not bad:
            return torch.zeros((), dtype=torch.bool, device=self.device)
        return torch.stack(bad).any()


_Condition = Callable[[_EvalContext], torch.Tensor]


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


def _reduce(x: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "x":
        return x[:, 0]
    if reduction == "y":
        return x[:, 1]
    if reduction == "z":
        return x[:, 2]
    if reduction == "norm":
        return torch.sqrt((x * x).sum(dim=-1))
    if reduction == "l2_xy":
        return torch.hypot(x[:, 0], x[:, 1])
    if reduction == "mean":
        return x.sum(dim=-1) / x.shape[-1]
    if reduction == "min":
        return x.amin(dim=-1)
    return x.amax(dim=-1)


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
        self._numeric_columns: dict[str, set[int]] = {}
        self.read_groups: set[str] = set()

    def used_columns(self, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            group: torch.tensor(sorted(cols), dtype=torch.int64, device=device)
            for group, cols in self._numeric_columns.items()
        }

    def compile(self, condition: dict[str, Any], *, default_contract_id: str, target: str) -> _Condition:
        condition_type = str(condition.get("type") or "")
        if condition_type in {"and", "or"}:
            children = [
                self.compile(child, default_contract_id=default_contract_id, target=f"{target}.conditions[{i}]")
                for i, child in enumerate(condition.get("conditions") or [])
            ]
            combine = torch.logical_and if condition_type == "and" else torch.logical_or

            def combined(ctx: _EvalContext) -> torch.Tensor:
                result = children[0](ctx)
                for child in children[1:]:
                    result = combine(result, child(ctx))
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

            def boolean(ctx: _EvalContext) -> torch.Tensor:
                values = read(ctx)
                if ref.width == 1:
                    truthy = values[:, 0] != 0
                else:
                    truthy = torch.ones(values.shape[0], dtype=torch.bool, device=values.device)
                return truthy if expected else ~truthy

            return boolean

        reduction = condition.get("reduce")
        if reduction is None:
            if ref.width != 1:
                raise SpecRejected(
                    "EXPERT_RULE_NON_SCALAR",
                    "threshold and range rules read a named scalar field, not a vector index",
                    f"{target}.{field_name}",
                )
        else:
            if ref.width == 1:
                raise SpecRejected(
                    "EXPERT_RULE_NON_SCALAR",
                    f"reduce {reduction!r} requires a named vector observation field",
                    f"{target}.{field_name}",
                )
            minimum_length = _REDUCTION_MIN_LENGTH[str(reduction)]
            if ref.width < minimum_length:
                raise SpecRejected(
                    "EXPERT_RULE_NON_SCALAR",
                    f"reduce {reduction!r} requires vector length >= {minimum_length}, got {ref.width}",
                    f"{target}.{field_name}",
                )

        self._numeric_columns.setdefault(ref.group, set()).update(range(ref.offset, ref.offset + ref.width))

        def scalar(ctx: _EvalContext) -> torch.Tensor:
            values = read(ctx)
            return values[:, 0] if reduction is None else _reduce(values, str(reduction))

        if condition_type == "range":
            low = float(condition["min"])
            high = float(condition["max"])
            return lambda ctx: (lambda n: (n >= low) & (n <= high))(scalar(ctx))
        comparator = _COMPARATORS[str(condition.get("op") or "")]
        threshold = float(condition["value"])
        return lambda ctx: comparator(scalar(ctx), threshold)


@dataclass
class VectorRuleResult:
    """Per-environment routing decided by the vectorized rule engine.

    ``selected`` holds the index into ``expert_ids`` (``-1`` for no expert).
    ``masks`` is ``(num_experts, num_envs)``. ``coverage`` is ``(num_experts,)``
    float64. ``errors`` is a bool vector of the three error classes.
    """

    expert_ids: tuple[str, ...]
    selected: torch.Tensor
    masks: torch.Tensor
    coverage: torch.Tensor
    errors: torch.Tensor
    tie: torch.Tensor
    rejected: torch.Tensor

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
        """Raise the same SpecRejected the scalar engine would, naming the first env."""
        flags = self.errors.tolist()
        if flags[ERROR_INVALID_VALUE]:
            raise SpecRejected(
                "EXPERT_RULE_INVALID_VALUE",
                "observation value must be a finite number",
                "observations",
            )
        if flags[ERROR_PRIORITY_TIE]:
            env = int(self.tie.nonzero()[0].item())
            raise SpecRejected("EXPERT_RULE_PRIORITY_TIE", "experts tied at the highest priority", f"samples[{env}]")
        if flags[ERROR_NO_MATCH_REJECTED]:
            env = int(self.rejected.nonzero()[0].item())
            raise SpecRejected(
                "EXPERT_RULE_NO_MATCH_REJECTED",
                "no expert matched and no_match_policy is reject",
                f"samples[{env}]",
            )


def raise_for_error_flags(errors: torch.Tensor) -> None:
    """Raise for an accumulated ``(3,)`` bool error vector (one host sync)."""
    flags = errors.tolist()
    if flags[ERROR_INVALID_VALUE]:
        raise SpecRejected(
            "EXPERT_RULE_INVALID_VALUE",
            "observation value must be a finite number",
            "observations",
        )
    if flags[ERROR_PRIORITY_TIE]:
        raise SpecRejected("EXPERT_RULE_PRIORITY_TIE", "experts tied at the highest priority", "samples")
    if flags[ERROR_NO_MATCH_REJECTED]:
        raise SpecRejected(
            "EXPERT_RULE_NO_MATCH_REJECTED",
            "no expert matched and no_match_policy is reject",
            "samples",
        )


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
        self._fallback_index = (
            self.expert_ids.index(str(policy["fallback_expert_id"])) if self._strategy == "fallback" else NO_EXPERT
        )
        self.group_dims = self._compiler.group_dims
        self._transforms = _compile_transforms(
            validated.get(TEACHER_INPUT_TRANSFORMS_KEY),
            experts=experts,
            contracts=contracts,
            compiler=self._compiler,
            layouts=layouts,
            device=self.device,
        )
        self._used_columns = self._compiler.used_columns(self.device)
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
        return _EvalContext(obs, self.group_dims, self._used_columns, self.device)

    def evaluate(self, obs: Any, *, ctx: _EvalContext | None = None) -> VectorRuleResult:
        ctx = ctx or self.new_context(obs)
        selections = []
        masks = []
        for select, mask in zip(self._selection, self._mask, strict=True):
            chosen = select(ctx)
            selections.append(chosen)
            masks.append(chosen if mask is None else mask(ctx))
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
            total = self._num_envs_tensor(num_envs)
            coverage = mask_matrix.sum(dim=1).to(torch.float64) / total
        else:
            coverage = torch.zeros(len(self.expert_ids), dtype=torch.float64, device=self.device)
        errors = torch.stack([ctx.invalid_flag(), tie.any(), rejected.any()])
        return VectorRuleResult(
            expert_ids=self.expert_ids,
            selected=selected,
            masks=mask_matrix,
            coverage=coverage,
            errors=errors,
            tie=tie,
            rejected=rejected,
        )

    # -- per-step entry point ---------------------------------------------------

    def _eager_step(self, obs: Any) -> tuple[VectorRuleResult, list[torch.Tensor]]:
        ctx = self.new_context(obs)
        when_masks = self.evaluate_transform_conditions(ctx)
        return self.evaluate(obs, ctx=ctx), when_masks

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
        return [when(ctx) for when in self._transforms[1]]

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
        assert teacher_contract is not None  # validated by validate_expert_rule_config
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
