"""CPU-safe distillation algorithm configuration.

Must never import torch, mjlab, warp, or rsl_rl.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from orbit_engine_mjlab.algorithms.registry import (
    DISTILLATION_ALGORITHM_KIND,
    DISTILLATION_HYPERPARAMETER_KEYS,
)
from orbit_engine_mjlab.observation_contracts import observation_group_name
from orbit_engine_mjlab.smoke_spec import SpecRejected

_ALLOWED_TOP_KEYS = frozenset(
    {
        "id",
        "algorithm",
        "hyperparameters",
        # Optional ORW-68 profile metadata; ignored for execution.
        "version",
        "parent_profile_id",
        "content_sha256",
        "created_at",
    }
)
PPO_NETWORK_KEYS = (
    "learning_rate",
    "num_steps_per_env",
    "clip_param",
    "actor_hidden_dims",
    "critic_hidden_dims",
    "activation",
    "obs_normalization",
)
_ACTIVATIONS = frozenset({"elu", "relu", "tanh", "selu", "sigmoid"})

# PET-153 / ORW-61: optional per-expert balancing and decoupled distillation optimizer.
# All three keys are optional. When absent nothing is added to resolved payloads.
BALANCING_HYPERPARAMETER_KEYS = ("expert_weights", "sample_balancing", "distill_optimizer")
EXPERT_WEIGHT_KEYS = ("bc_weight", "distill_weight")
SAMPLE_BALANCING_MODES = ("global_mean", "per_expert_mean", "balanced_oversample")
SAMPLE_BALANCING_KEYS = ("mode", "min_expert_samples_per_minibatch", "max_oversample_ratio")
DISTILL_OPTIMIZER_MODES = ("shared", "decoupled")
DISTILL_LR_SCHEDULES = ("constant", "linear", "cosine")
DISTILL_OPTIMIZER_KEYS = (
    "mode",
    "learning_rate",
    "lr_schedule",
    "min_learning_rate",
    "weight_decay",
    "max_grad_norm",
    "updates_per_iteration",
)
DEFAULT_MIN_EXPERT_SAMPLES = 1
"""Floor on the virtual per-expert sample count in ``balanced_oversample`` when the config sets none."""
DEFAULT_MAX_OVERSAMPLE_RATIO = 10.0
"""Cap on the per-expert amplification in ``balanced_oversample`` when the config sets none.

An expert with n samples next to a largest expert with n_max is amplified by
min(ratio, n_max / n). The cap keeps a single rare sample from dominating the gradient;
10 lets a 1% expert reach 10x its natural weight without full 99x balancing.
"""
DEFAULT_DISTILL_WEIGHT = 1.0
"""Per-expert ``bc_weight`` / ``distill_weight`` when an expert or a weight key is not listed."""
# ORW-67: opt-in frozen-teacher warm start modes. Absent means the legacy
# frozen_teacher copy path; only "teacher_fold" is accepted.
WARM_START_KEY = "warm_start"
WARM_START_MODES = ("teacher_fold",)
# Finite upper bounds keep accepted configs numerically safe in float32 training.
MAX_EXPERT_WEIGHT = 1.0e6
MAX_OVERSAMPLE_RATIO_BOUND = 1.0e6
MAX_MIN_EXPERT_SAMPLES = 1_000_000
MAX_DISTILL_LEARNING_RATE = 1.0
MAX_DISTILL_WEIGHT_DECAY = 1.0
MAX_DISTILL_GRAD_NORM = 1.0e6
MAX_DISTILL_UPDATES_PER_ITERATION = 10_000


def _is_finite_real(value: Any) -> bool:
    """``isfinite`` that treats ints too large for a float as non-finite instead of raising."""
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _finite_positive(value: Any, *, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not _is_finite_real(value):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{key}' must be a positive finite number",
            f"algorithm.hyperparameters.{key}",
        )
    numeric = float(value)
    if numeric <= 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{key}' must be a positive finite number",
            f"algorithm.hyperparameters.{key}",
        )
    return numeric


def _finite_non_negative(value: Any, *, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not _is_finite_real(value):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{key}' must be a finite non-negative number",
            f"algorithm.hyperparameters.{key}",
        )
    numeric = float(value)
    if numeric < 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{key}' must be a finite non-negative number",
            f"algorithm.hyperparameters.{key}",
        )
    return numeric


def _reject_balancing(message: str, target: str) -> SpecRejected:
    return SpecRejected("UNSUPPORTED_BY_ENGINE", message, f"algorithm.hyperparameters.{target}")


def _bounded_number(value: Any, *, target: str, low: float, high: float, low_open: bool) -> float:
    """Finite real number (not bool, not string) inside the declared bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _reject_balancing(f"{target} must be a finite number", target)
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise _reject_balancing(f"{target} must be a finite number", target) from exc
    if not math.isfinite(numeric) or numeric > high or numeric < low or (low_open and numeric <= low):
        bound = f"> {low}" if low_open else f">= {low}"
        raise _reject_balancing(f"{target} must be a finite number {bound} and <= {high}", target)
    return numeric


def _bounded_int(value: Any, *, target: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low or value > high:
        raise _reject_balancing(f"{target} must be an integer between {low} and {high}", target)
    return int(value)


def _enum_value(value: Any, *, target: str, allowed: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise _reject_balancing(f"{target} must be one of {', '.join(allowed)}", target)
    return value


def _object_with_keys(value: Any, *, target: str, allowed: Sequence[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _reject_balancing(f"{target} must be an object", target)
    for key in value:
        if not isinstance(key, str) or key not in allowed:
            raise _reject_balancing(f"{target} does not support field {key!r}", f"{target}.{key}")
    return value


def validate_balancing_hyperparameters(hparams: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize expert_weights, sample_balancing and distill_optimizer.

    Returns only the keys that were present. Absent keys are never filled with
    defaults here, so default runs keep byte-identical resolved payloads.
    """
    resolved: dict[str, Any] = {}
    if "expert_weights" in hparams:
        raw = hparams["expert_weights"]
        if not isinstance(raw, dict):
            raise _reject_balancing("expert_weights must be an object keyed by expert_id", "expert_weights")
        weights: dict[str, dict[str, float]] = {}
        for expert_id, entry in raw.items():
            target = f"expert_weights.{expert_id}"
            if not isinstance(expert_id, str) or not expert_id or expert_id != expert_id.strip():
                raise _reject_balancing(
                    "expert_weights keys must be non-empty expert_ids without surrounding whitespace",
                    "expert_weights",
                )
            _object_with_keys(entry, target=target, allowed=EXPERT_WEIGHT_KEYS)
            weights[expert_id] = {
                key: _bounded_number(
                    entry[key], target=f"{target}.{key}", low=0.0, high=MAX_EXPERT_WEIGHT, low_open=False
                )
                for key in EXPERT_WEIGHT_KEYS
                if key in entry
            }
        resolved["expert_weights"] = weights

    balancing_mode = "global_mean"
    if "sample_balancing" in hparams:
        raw = _object_with_keys(hparams["sample_balancing"], target="sample_balancing", allowed=SAMPLE_BALANCING_KEYS)
        balancing: dict[str, Any] = {}
        if "mode" in raw:
            balancing_mode = _enum_value(raw["mode"], target="sample_balancing.mode", allowed=SAMPLE_BALANCING_MODES)
            balancing["mode"] = balancing_mode
        for key in ("min_expert_samples_per_minibatch", "max_oversample_ratio"):
            if key in raw and balancing_mode != "balanced_oversample":
                raise _reject_balancing(
                    f"sample_balancing.{key} requires sample_balancing.mode 'balanced_oversample'",
                    f"sample_balancing.{key}",
                )
        if "min_expert_samples_per_minibatch" in raw:
            balancing["min_expert_samples_per_minibatch"] = _bounded_int(
                raw["min_expert_samples_per_minibatch"],
                target="sample_balancing.min_expert_samples_per_minibatch",
                low=1,
                high=MAX_MIN_EXPERT_SAMPLES,
            )
        if "max_oversample_ratio" in raw:
            balancing["max_oversample_ratio"] = _bounded_number(
                raw["max_oversample_ratio"],
                target="sample_balancing.max_oversample_ratio",
                low=1.0,
                high=MAX_OVERSAMPLE_RATIO_BOUND,
                low_open=False,
            )
        resolved["sample_balancing"] = balancing

    if "distill_optimizer" in hparams:
        raw = _object_with_keys(hparams["distill_optimizer"], target="distill_optimizer", allowed=DISTILL_OPTIMIZER_KEYS)
        optimizer: dict[str, Any] = {}
        optimizer_mode = "shared"
        if "mode" in raw:
            optimizer_mode = _enum_value(raw["mode"], target="distill_optimizer.mode", allowed=DISTILL_OPTIMIZER_MODES)
            optimizer["mode"] = optimizer_mode
        if optimizer_mode == "shared":
            for key in DISTILL_OPTIMIZER_KEYS:
                if key != "mode" and key in raw:
                    raise _reject_balancing(
                        f"distill_optimizer.{key} requires distill_optimizer.mode 'decoupled'",
                        f"distill_optimizer.{key}",
                    )
        else:
            if "learning_rate" not in raw:
                raise _reject_balancing(
                    "distill_optimizer.learning_rate is required when mode is 'decoupled'",
                    "distill_optimizer.learning_rate",
                )
            learning_rate = _bounded_number(
                raw["learning_rate"],
                target="distill_optimizer.learning_rate",
                low=0.0,
                high=MAX_DISTILL_LEARNING_RATE,
                low_open=True,
            )
            optimizer["learning_rate"] = learning_rate
            schedule = "constant"
            if "lr_schedule" in raw:
                schedule = _enum_value(
                    raw["lr_schedule"], target="distill_optimizer.lr_schedule", allowed=DISTILL_LR_SCHEDULES
                )
                optimizer["lr_schedule"] = schedule
            if "min_learning_rate" in raw:
                if schedule == "constant":
                    raise _reject_balancing(
                        "distill_optimizer.min_learning_rate requires lr_schedule 'linear' or 'cosine'",
                        "distill_optimizer.min_learning_rate",
                    )
                optimizer["min_learning_rate"] = _bounded_number(
                    raw["min_learning_rate"],
                    target="distill_optimizer.min_learning_rate",
                    low=0.0,
                    high=learning_rate,
                    low_open=False,
                )
            if "weight_decay" in raw:
                optimizer["weight_decay"] = _bounded_number(
                    raw["weight_decay"],
                    target="distill_optimizer.weight_decay",
                    low=0.0,
                    high=MAX_DISTILL_WEIGHT_DECAY,
                    low_open=False,
                )
            if "max_grad_norm" in raw:
                optimizer["max_grad_norm"] = _bounded_number(
                    raw["max_grad_norm"],
                    target="distill_optimizer.max_grad_norm",
                    low=0.0,
                    high=MAX_DISTILL_GRAD_NORM,
                    low_open=True,
                )
            if "updates_per_iteration" in raw:
                optimizer["updates_per_iteration"] = _bounded_int(
                    raw["updates_per_iteration"],
                    target="distill_optimizer.updates_per_iteration",
                    low=1,
                    high=MAX_DISTILL_UPDATES_PER_ITERATION,
                )
        resolved["distill_optimizer"] = optimizer
    return resolved


def check_distillation_expert_ids(resolved: Mapping[str, Any], expert_ids: Sequence[str]) -> None:
    """Reject expert_weights entries that name an expert outside the selected teachers."""
    weights = (resolved.get("hyperparameters") or {}).get("expert_weights")
    if not weights:
        return
    known = {str(item) for item in expert_ids}
    for expert_id in weights:
        if expert_id not in known:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"expert_weights references unknown expert_id {expert_id!r}",
                f"algorithm.hyperparameters.expert_weights.{expert_id}",
            )


def effective_distillation_settings(
    hparams: Mapping[str, Any],
    *,
    default_updates_per_iteration: int,
    default_max_grad_norm: float,
) -> dict[str, Any]:
    """Fully resolved values of the PET-153 keys the config sets, defaults filled in.

    Contains a section only when the corresponding key is present in ``hparams``, so a run
    without new keys has no record at all and stays byte-identical. The user-supplied
    config is never modified; this is a separate, derived record.
    """
    effective: dict[str, Any] = {}
    if "expert_weights" in hparams:
        effective["expert_weights"] = {
            expert_id: {
                key: float(dict(entry).get(key, DEFAULT_DISTILL_WEIGHT)) for key in EXPERT_WEIGHT_KEYS
            }
            for expert_id, entry in dict(hparams["expert_weights"]).items()
        }
    if "sample_balancing" in hparams:
        raw = dict(hparams["sample_balancing"])
        mode = str(raw.get("mode", "global_mean"))
        section: dict[str, Any] = {"mode": mode}
        if mode == "balanced_oversample":
            section["min_expert_samples_per_minibatch"] = int(
                raw.get("min_expert_samples_per_minibatch", DEFAULT_MIN_EXPERT_SAMPLES)
            )
            section["max_oversample_ratio"] = float(raw.get("max_oversample_ratio", DEFAULT_MAX_OVERSAMPLE_RATIO))
        effective["sample_balancing"] = section
    if "distill_optimizer" in hparams:
        raw = dict(hparams["distill_optimizer"])
        mode = str(raw.get("mode", "shared"))
        section = {"mode": mode}
        if mode == "decoupled":
            schedule = str(raw.get("lr_schedule", "constant"))
            section.update(
                learning_rate=float(raw["learning_rate"]),
                lr_schedule=schedule,
                weight_decay=float(raw.get("weight_decay", 0.0)),
                max_grad_norm=float(raw.get("max_grad_norm", default_max_grad_norm)),
                updates_per_iteration=int(raw.get("updates_per_iteration", default_updates_per_iteration)),
            )
            if schedule != "constant":
                section["min_learning_rate"] = float(raw.get("min_learning_rate", 0.0))
        effective["distill_optimizer"] = section
    return effective


def distill_learning_rate(optimizer: Mapping[str, Any], step: int, total_steps: int) -> float:
    """Decoupled distillation learning rate at update ``step`` (0-based) of ``total_steps``."""
    base = float(optimizer["learning_rate"])
    schedule = str(optimizer.get("lr_schedule") or "constant")
    if schedule == "constant":
        return base
    floor = float(optimizer.get("min_learning_rate", 0.0))
    progress = min(max(float(step) / float(max(int(total_steps), 1)), 0.0), 1.0)
    if schedule == "linear":
        return base + (floor - base) * progress
    return floor + (base - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def validate_distillation_config(algorithm_payload: dict[str, Any] | None) -> dict[str, Any]:
    if algorithm_payload is None or not isinstance(algorithm_payload, dict):
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", "algorithm profile must be an object", "algorithm")
    unknown_top = sorted(key for key in algorithm_payload if key not in _ALLOWED_TOP_KEYS)
    if unknown_top:
        key = unknown_top[0]
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"mjlab engine does not support algorithm profile field '{key}'",
            f"algorithm.{key}",
        )
    raw_id = algorithm_payload.get("id")
    if raw_id is not None and (not isinstance(raw_id, str) or not raw_id.strip()):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "algorithm profile 'id' must be a non-empty string",
            "algorithm.id",
        )
    hparams = algorithm_payload.get("hyperparameters")
    if hparams is None:
        hparams = {}
    elif not isinstance(hparams, dict):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "algorithm hyperparameters must be an object",
            "algorithm.hyperparameters",
        )
    unknown_keys = sorted(key for key in hparams if key not in DISTILLATION_HYPERPARAMETER_KEYS)
    if unknown_keys:
        key = unknown_keys[0]
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"distillation adapter does not support algorithm hyperparameter '{key}'",
            f"algorithm.hyperparameters.{key}",
        )
    if "learning_rate" in hparams:
        _finite_positive(hparams["learning_rate"], key="learning_rate")
    if "clip_param" in hparams:
        _finite_positive(hparams["clip_param"], key="clip_param")
    if "num_steps_per_env" in hparams:
        steps = hparams["num_steps_per_env"]
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                "algorithm hyperparameter 'num_steps_per_env' must be a positive integer",
                "algorithm.hyperparameters.num_steps_per_env",
            )
    for key in ("actor_hidden_dims", "critic_hidden_dims"):
        if key not in hparams:
            continue
        value = hparams[key]
        if not isinstance(value, list) or not value or not all(type(item) is int and item > 0 for item in value):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"invalid PPO network setting {key}",
                f"algorithm.hyperparameters.{key}",
            )
    if "activation" in hparams and hparams["activation"] not in _ACTIVATIONS:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "invalid PPO network setting activation",
            "algorithm.hyperparameters.activation",
        )
    if "obs_normalization" in hparams and not isinstance(hparams["obs_normalization"], bool):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "invalid PPO network setting obs_normalization",
            "algorithm.hyperparameters.obs_normalization",
        )
    distill_coef = _finite_non_negative(hparams.get("distill_coef", 0.0), key="distill_coef")
    bc_coef = _finite_non_negative(hparams.get("bc_coef", 0.0), key="bc_coef")
    if distill_coef <= 0.0 and bc_coef <= 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "distill_coef and bc_coef must include at least one value greater than 0",
            "algorithm.hyperparameters.distill_coef",
        )
    balancing = validate_balancing_hyperparameters(hparams)
    warm_start: dict[str, Any] = {}
    if WARM_START_KEY in hparams:
        mode = hparams[WARM_START_KEY]
        if not isinstance(mode, str) or mode not in WARM_START_MODES:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"algorithm hyperparameter '{WARM_START_KEY}' must be one of {', '.join(WARM_START_MODES)}",
                f"algorithm.hyperparameters.{WARM_START_KEY}",
            )
        warm_start[WARM_START_KEY] = mode
    resolved = {
        "id": algorithm_payload.get("id") or "distillation_default",
        "algorithm": DISTILLATION_ALGORITHM_KIND,
        "hyperparameters": {
            **{key: hparams[key] for key in PPO_NETWORK_KEYS if key in hparams},
            "distill_coef": distill_coef,
            "bc_coef": bc_coef,
            **balancing,
            **warm_start,
        },
    }
    return resolved


@dataclass(frozen=True)
class TeacherNormalizationStats:
    """Resolved artifact-owned normalization: ``(x - mean) / (std + eps)``."""

    mean: list[float]
    std: list[float]
    eps: float = 0.0


def resolve_teacher_normalization(
    normalization: dict[str, Any] | None,
) -> TeacherNormalizationStats | None:
    """Return artifact-owned normalization statistics, or None when normalization is off.

    The Policy Artifact normalization is authoritative for teacher inputs. When
    it is active, the checkpoint's internal observation normalizer must not be
    applied a second time. ``eps`` defaults to 0.0 (legacy ``/ std``); set it to
    match a reference implementation such as Replica's ``/ (std + 0.01)``.
    """
    stats = dict(normalization or {})
    raw_eps = stats.get("eps")
    if raw_eps is None:
        eps = 0.0
    else:
        if isinstance(raw_eps, bool) or not isinstance(raw_eps, (int, float)) or not _is_finite_real(raw_eps):
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                "teacher normalization eps must be a finite number >= 0",
                "normalization.eps",
            )
        eps = float(raw_eps)
        if eps < 0.0:
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                "teacher normalization eps must be a finite number >= 0",
                "normalization.eps",
            )
    mode = str(stats.get("mode") or "none")
    if mode == "none":
        return None
    if mode != "independent":
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            f"unsupported teacher normalization mode {mode!r}",
            "normalization.mode",
        )
    mean = stats.get("mean")
    std = stats.get("std")
    if not isinstance(mean, list) or not isinstance(std, list) or not mean or len(mean) != len(std):
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            "teacher normalization mean and std must be non-empty lists of equal length",
            "normalization",
        )
    for label, values in (("mean", mean), ("std", std)):
        for index, value in enumerate(values):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not _is_finite_real(value):
                raise SpecRejected(
                    "OBS_MAPPING_INCOMPATIBLE",
                    f"teacher normalization {label} contains an invalid value",
                    f"normalization.{label}[{index}]",
                )
            if label == "std" and float(value) <= 0.0:
                raise SpecRejected(
                    "OBS_MAPPING_INCOMPATIBLE",
                    "teacher normalization std must be positive",
                    f"normalization.std[{index}]",
                )
    return TeacherNormalizationStats(
        mean=[float(value) for value in mean],
        std=[float(value) for value in std],
        eps=eps,
    )


def field_layouts_from_terms(
    contracts: Sequence[dict[str, Any]],
    active_terms: Mapping[str, Sequence[str]],
    term_dims: Mapping[str, Sequence[Sequence[int]]],
) -> dict[str, list[tuple[str, int]]]:
    """Resolve each observation contract field to its actual engine term width.

    Term metadata comes from the instantiated ObservationManager, so wildcard
    expansions, contact body counts, sensor dimensions, last_action and fixed
    fields all use the same layout as the observations the engine produces.
    """
    layouts: dict[str, list[tuple[str, int]]] = {}
    for contract in contracts:
        group_name = observation_group_name(contract)
        contract_id = str(contract.get("contract_id") or "")
        fields = [field for field in (contract.get("fields") or []) if isinstance(field, dict)]
        expected_names = [str(field.get("name") or "") for field in fields]
        actual_names = [str(name) for name in (active_terms.get(group_name) or [])]
        if actual_names != expected_names:
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                (
                    f"observation group {group_name!r} terms {actual_names!r} do not match "
                    f"contract {contract_id!r} fields {expected_names!r}"
                ),
                f"observation_contracts.{contract_id}.fields",
            )
        dims_for_group = list(term_dims.get(group_name) or [])
        if len(dims_for_group) != len(fields):
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                (
                    f"observation group {group_name!r} term dimensions do not match "
                    f"contract {contract_id!r} fields"
                ),
                f"observation_contracts.{contract_id}.fields",
            )
        layout: list[tuple[str, int]] = []
        total = 0
        for name, raw_dims in zip(expected_names, dims_for_group, strict=True):
            dims = (raw_dims,) if isinstance(raw_dims, (int, float)) else tuple(raw_dims)
            width = 1
            for dim in dims:
                try:
                    value = int(dim)
                except (TypeError, ValueError) as exc:
                    raise SpecRejected(
                        "OBS_MAPPING_INCOMPATIBLE",
                        f"observation field {name!r} has an invalid engine term dimension",
                        f"observation_contracts.{contract_id}.fields.{name}",
                    ) from exc
                if value < 1:
                    raise SpecRejected(
                        "OBS_MAPPING_INCOMPATIBLE",
                        f"observation field {name!r} has a non-positive engine term dimension",
                        f"observation_contracts.{contract_id}.fields.{name}",
                    )
                width *= value
            layout.append((name, width))
            total += width
        declared = contract.get("declared_dimension")
        if declared is not None and int(declared) != total:
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                (
                    f"observation group {group_name!r} term widths total {total}, "
                    f"but contract {contract_id!r} declares {declared}"
                ),
                f"observation_contracts.{contract_id}.declared_dimension",
            )
        layouts[group_name] = layout
    return layouts


def split_vector_fields(
    values: Sequence[float],
    layout: Sequence[tuple[str, int]],
) -> dict[str, float | list[float]]:
    """Slice a contract observation vector by named field width. Vectors stay vectors."""
    numbers = [float(value) for value in values]
    result: dict[str, float | list[float]] = {}
    offset = 0
    for name, width in layout:
        if width < 1:
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                f"observation field {name!r} must have a positive width",
                f"observation_contracts.fields.{name}",
            )
        chunk = numbers[offset : offset + width]
        if len(chunk) != width:
            raise SpecRejected(
                "OBS_MAPPING_INCOMPATIBLE",
                f"observation field {name!r} has {len(chunk)} values, expected {width}",
                f"observation_contracts.fields.{name}",
            )
        result[name] = chunk[0] if width == 1 else chunk
        offset += width
    if offset != len(numbers):
        raise SpecRejected(
            "OBS_MAPPING_INCOMPATIBLE",
            f"observation vector has {len(numbers)} values, but field layout covers {offset}",
            "observation_contracts.fields",
        )
    return result


def inference_algorithm_profile(
    algorithm_payload: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Strip distillation training-only keys for evaluation and export specs.

    Mirrors student_ppo_algorithm without requiring distillation loss
    coefficients, so an evaluation/export spec can never fail on a
    training-only warm_start flag. Training specs still go through
    validate_distillation_config/load_smoke_spec unchanged.
    """
    if not isinstance(algorithm_payload, dict):
        return algorithm_payload
    if algorithm_payload.get("algorithm") != DISTILLATION_ALGORITHM_KIND:
        return algorithm_payload
    raw_hparams = algorithm_payload.get("hyperparameters")
    hparams = raw_hparams if isinstance(raw_hparams, dict) else {}
    training_only = set(DISTILLATION_HYPERPARAMETER_KEYS) - set(PPO_NETWORK_KEYS)
    cleaned = {
        key: copy.deepcopy(value)
        for key, value in hparams.items()
        if key not in training_only
    }
    return {
        "id": algorithm_payload.get("id") or "distillation_default",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": cleaned,
    }


def student_ppo_algorithm(algorithm_payload: dict[str, Any] | None) -> dict[str, Any]:
    """Rebuild a PPO-shaped student profile from a distillation snapshot.

    Distillation coefficients stay out of the PPO runner. Network fields come
    from the frozen distillation configuration, not from ppo_default.
    """
    resolved = validate_distillation_config(algorithm_payload)
    hparams = dict(resolved["hyperparameters"])
    hparams.pop("distill_coef", None)
    hparams.pop("bc_coef", None)
    hparams.pop(WARM_START_KEY, None)
    for key in BALANCING_HYPERPARAMETER_KEYS:
        hparams.pop(key, None)
    return {
        "id": resolved["id"],
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": hparams,
    }
