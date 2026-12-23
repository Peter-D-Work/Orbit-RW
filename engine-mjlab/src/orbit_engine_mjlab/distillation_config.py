"""CPU-safe distillation algorithm configuration.

Must never import torch, mjlab, warp, or rsl_rl.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from orbit_engine_mjlab.algorithms.registry import (
    DISTILLATION_ALGORITHM_KIND,
    DISTILLATION_HYPERPARAMETER_KEYS,
)
from orbit_engine_mjlab.observation_contracts import observation_group_name
from orbit_engine_mjlab.smoke_spec import SpecRejected

_ALLOWED_TOP_KEYS = frozenset({"id", "algorithm", "hyperparameters"})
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


def _finite_positive(value: Any, *, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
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
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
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
    resolved = {
        "id": algorithm_payload.get("id") or "distillation_default",
        "algorithm": DISTILLATION_ALGORITHM_KIND,
        "hyperparameters": {
            **{key: hparams[key] for key in PPO_NETWORK_KEYS if key in hparams},
            "distill_coef": distill_coef,
            "bc_coef": bc_coef,
        },
    }
    return resolved


def resolve_teacher_normalization(
    normalization: dict[str, Any] | None,
) -> tuple[list[float], list[float]] | None:
    """Return artifact-owned normalization statistics, or None when normalization is off.

    The Policy Artifact normalization is authoritative for teacher inputs. When
    it is active, the checkpoint's internal observation normalizer must not be
    applied a second time.
    """
    stats = dict(normalization or {})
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
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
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
    return ([float(value) for value in mean], [float(value) for value in std])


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


def student_ppo_algorithm(algorithm_payload: dict[str, Any] | None) -> dict[str, Any]:
    """Rebuild a PPO-shaped student profile from a distillation snapshot.

    Distillation coefficients stay out of the PPO runner. Network fields come
    from the frozen distillation configuration, not from ppo_default.
    """
    resolved = validate_distillation_config(algorithm_payload)
    hparams = dict(resolved["hyperparameters"])
    hparams.pop("distill_coef", None)
    hparams.pop("bc_coef", None)
    return {
        "id": resolved["id"],
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": hparams,
    }
