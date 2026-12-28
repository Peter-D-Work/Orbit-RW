"""Pure-Python PPO algorithm profile validation, mapping, and run manifest builder.

Must never import ``mjlab``, ``torch``, ``warp``, or ``rsl_rl`` so it can be tested
on CPU-only CI environments.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orbit_engine_mjlab.algorithms.registry import (
    IMPLEMENTED_ALGORITHM_KINDS,
    PPO_HYPERPARAMETER_KEYS,
    REGISTERED_ALGORITHM_KINDS,
    require_implemented,
    resolve_algorithm_kind,
)
from orbit_engine_mjlab.smoke_spec import SpecRejected

SUPPORTED_ALGORITHM_KINDS: frozenset[str] = REGISTERED_ALGORITHM_KINDS
SUPPORTED_PPO_HYPERPARAMETERS: frozenset[str] = PPO_HYPERPARAMETER_KEYS
_ALLOWED_ALGORITHM_TOP_KEYS: frozenset[str] = frozenset(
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

# Seeded default AlgorithmProfile values (matches backend seed_algorithm_profiles).
DEFAULT_ALGORITHM_ID = "ppo_default"
DEFAULT_ALGORITHM_KIND = "rsl_rl_ppo"
DEFAULT_LEARNING_RATE = 3e-4
DEFAULT_CLIP_PARAM = 0.2
DEFAULT_NUM_STEPS_PER_ENV = 24

# Fixed PPO runner constants not exposed in AlgorithmProfile (recorded as engine defaults).
ENGINE_DEFAULT_HIDDEN_DIMS: tuple[int, ...] = (64, 64)
ENGINE_DEFAULT_ACTIVATION = "elu"
ENGINE_DEFAULT_OBS_NORMALIZATION = False
ENGINE_DEFAULT_GAMMA = 0.99
ENGINE_DEFAULT_LAM = 0.95
ENGINE_DEFAULT_ENTROPY_COEF = 0.01
ENGINE_DEFAULT_NUM_LEARNING_EPOCHS = 2
ENGINE_DEFAULT_NUM_MINI_BATCHES = 4
ENGINE_DEFAULT_VALUE_LOSS_COEF = 1.0
ENGINE_DEFAULT_USE_CLIPPED_VALUE_LOSS = True
ENGINE_DEFAULT_SCHEDULE = "adaptive"
ENGINE_DEFAULT_DESIRED_KL = 0.01
ENGINE_DEFAULT_MAX_GRAD_NORM = 1.0
ENGINE_DEFAULT_INIT_STD = 1.0
ENGINE_DEFAULT_EXPERIMENT_NAME = "orbit_ppo"
ENGINE_DEFAULT_RUN_NAME = "ppo"
ENGINE_DEFAULT_LOGGER = "tensorboard"
ENGINE_DEFAULT_UPLOAD_MODEL = False
_PPO_SCHEDULES: frozenset[str] = frozenset({"adaptive", "fixed"})
# ORW-85: training-only PPO hyperparameters stripped from inference (eval/export) specs.
PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS: frozenset[str] = frozenset(
    {
        "num_learning_epochs",
        "entropy_coef",
        "gamma",
        "lam",
        "value_loss_coef",
        "use_clipped_value_loss",
        "max_grad_norm",
        "desired_kl",
        "schedule",
        "init_std",
    }
)


def _default_distribution_cfg() -> dict[str, Any]:
    return {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
    }


def _default_obs_groups() -> dict[str, tuple[str, ...]]:
    return {"actor": ("actor",), "critic": ("critic",)}


@dataclass(frozen=True)
class ValidatedAlgorithmProfile:
    profile_id: str
    algorithm: str
    learning_rate: float
    num_steps_per_env: int
    clip_param: float
    network: dict[str, Any] = field(default_factory=dict)
    # ORW-85: only explicitly configured PPO runner hyperparameters.
    ppo: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PpoRunnerParams:
    """Resolved RSL-RL PPO runner configuration (profile values + engine defaults)."""

    # User-configured experiment and algorithm profile fields.
    profile_id: str
    algorithm: str
    seed: int
    max_iterations: int
    save_interval: int
    learning_rate: float
    num_steps_per_env: int
    clip_param: float
    network: dict[str, Any] = field(default_factory=dict)

    # Fixed engine default constants (not user-configurable in AlgorithmProfile).
    hidden_dims: tuple[int, ...] = ENGINE_DEFAULT_HIDDEN_DIMS
    activation: str = ENGINE_DEFAULT_ACTIVATION
    obs_normalization: bool = ENGINE_DEFAULT_OBS_NORMALIZATION
    distribution_cfg: dict[str, Any] = field(default_factory=_default_distribution_cfg)
    # ORW-85: effective values (profile overrides or engine defaults).
    gamma: float = ENGINE_DEFAULT_GAMMA
    lam: float = ENGINE_DEFAULT_LAM
    entropy_coef: float = ENGINE_DEFAULT_ENTROPY_COEF
    num_learning_epochs: int = ENGINE_DEFAULT_NUM_LEARNING_EPOCHS
    num_mini_batches: int = ENGINE_DEFAULT_NUM_MINI_BATCHES
    value_loss_coef: float = ENGINE_DEFAULT_VALUE_LOSS_COEF
    use_clipped_value_loss: bool = ENGINE_DEFAULT_USE_CLIPPED_VALUE_LOSS
    schedule: str = ENGINE_DEFAULT_SCHEDULE
    desired_kl: float = ENGINE_DEFAULT_DESIRED_KL
    max_grad_norm: float = ENGINE_DEFAULT_MAX_GRAD_NORM
    init_std: float = ENGINE_DEFAULT_INIT_STD
    experiment_name: str = ENGINE_DEFAULT_EXPERIMENT_NAME
    run_name: str = ENGINE_DEFAULT_RUN_NAME
    logger: str = ENGINE_DEFAULT_LOGGER
    upload_model: bool = ENGINE_DEFAULT_UPLOAD_MODEL
    obs_groups: dict[str, tuple[str, ...]] = field(default_factory=_default_obs_groups)
    # Explicit profile keys only, so unset fields keep existing manifests/hashes.
    explicit_hyperparameters: dict[str, Any] = field(default_factory=dict)


def _require_positive_finite_float(value: Any, *, field_name: str, target: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{field_name}' must be a positive finite number",
            target,
        )
    try:
        numeric = float(value)
    except OverflowError:  # int too large for a float
        numeric = math.inf
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{field_name}' must be a positive finite number",
            target,
        )
    return numeric


def _require_positive_int(value: Any, *, field_name: str, target: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be a positive integer",
            target,
        )
    return int(value)


def _require_non_negative_finite_float(value: Any, *, field_name: str, target: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{field_name}' must be a finite non-negative number",
            target,
        )
    try:
        numeric = float(value)
    except OverflowError:
        numeric = math.inf
    if not math.isfinite(numeric) or numeric < 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{field_name}' must be a finite non-negative number",
            target,
        )
    return numeric


def _require_bounded_finite_float(
    value: Any,
    *,
    field_name: str,
    target: str,
    low: float,
    high: float,
    low_open: bool,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{field_name}' must be a finite number",
            target,
        )
    try:
        numeric = float(value)
    except OverflowError:
        numeric = math.inf if value > 0 else -math.inf
    bound = f"> {low}" if low_open else f">= {low}"
    if not math.isfinite(numeric) or numeric > high or numeric < low or (low_open and numeric <= low):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"algorithm hyperparameter '{field_name}' must be a finite number {bound} and <= {high}",
            target,
        )
    return numeric


def validate_algorithm_profile(
    algorithm_payload: dict[str, Any] | None,
) -> ValidatedAlgorithmProfile:
    """Validate an AlgorithmProfile dict and return resolved PPO hyperparameters.

    When ``algorithm_payload`` is ``None`` (legacy specs / eval / export callers),
    returns the seeded ``ppo_default`` values. Unknown keys are never ignored and
    always fail with ``UNSUPPORTED_BY_ENGINE``.
    """
    if algorithm_payload is None:
        return ValidatedAlgorithmProfile(
            profile_id=DEFAULT_ALGORITHM_ID,
            algorithm=DEFAULT_ALGORITHM_KIND,
            learning_rate=DEFAULT_LEARNING_RATE,
            num_steps_per_env=DEFAULT_NUM_STEPS_PER_ENV,
            clip_param=DEFAULT_CLIP_PARAM,
        )

    if not isinstance(algorithm_payload, dict):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "algorithm profile must be an object",
            "algorithm",
        )

    unknown_top = sorted(
        key for key in algorithm_payload if key not in _ALLOWED_ALGORITHM_TOP_KEYS
    )
    if unknown_top:
        key = unknown_top[0]
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"mjlab engine does not support algorithm profile field '{key}'",
            f"algorithm.{key}",
        )

    raw_id = algorithm_payload.get("id")
    if raw_id is None:
        profile_id = DEFAULT_ALGORITHM_ID
    elif isinstance(raw_id, str) and raw_id.strip():
        profile_id = raw_id
    else:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "algorithm profile 'id' must be a non-empty string",
            "algorithm.id",
        )

    algo_kind = resolve_algorithm_kind(algorithm_payload)
    if algo_kind not in IMPLEMENTED_ALGORITHM_KINDS:
        from orbit_engine_mjlab.algorithms.distillation import DistillationAdapter

        DistillationAdapter().validate_config(algorithm_payload)
        require_implemented(algo_kind)
    if algo_kind == "distillation":
        from orbit_engine_mjlab.distillation_config import validate_distillation_config

        resolved = validate_distillation_config(algorithm_payload)
        hparams = dict(resolved["hyperparameters"])
        return ValidatedAlgorithmProfile(
            profile_id=str(resolved["id"]),
            algorithm="distillation",
            learning_rate=float(hparams.get("learning_rate", DEFAULT_LEARNING_RATE)),
            num_steps_per_env=int(hparams.get("num_steps_per_env", DEFAULT_NUM_STEPS_PER_ENV)),
            clip_param=float(hparams.get("clip_param", DEFAULT_CLIP_PARAM)),
            network={
                key: hparams[key]
                for key in (
                    "actor_hidden_dims",
                    "critic_hidden_dims",
                    "activation",
                    "obs_normalization",
                )
                if key in hparams
            },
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

    unknown_keys = sorted(
        key for key in hparams if key not in SUPPORTED_PPO_HYPERPARAMETERS
    )
    if unknown_keys:
        key = unknown_keys[0]
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            (
                f"mjlab PPO runner does not support algorithm hyperparameter '{key}' "
                f"(supported: {', '.join(sorted(SUPPORTED_PPO_HYPERPARAMETERS))})"
            ),
            f"algorithm.hyperparameters.{key}",
        )

    learning_rate = (
        _require_positive_finite_float(
            hparams["learning_rate"],
            field_name="learning_rate",
            target="algorithm.hyperparameters.learning_rate",
        )
        if "learning_rate" in hparams
        else DEFAULT_LEARNING_RATE
    )
    clip_param = (
        _require_positive_finite_float(
            hparams["clip_param"],
            field_name="clip_param",
            target="algorithm.hyperparameters.clip_param",
        )
        if "clip_param" in hparams
        else DEFAULT_CLIP_PARAM
    )
    num_steps_per_env = (
        _require_positive_int(
            hparams["num_steps_per_env"],
            field_name="algorithm hyperparameter 'num_steps_per_env'",
            target="algorithm.hyperparameters.num_steps_per_env",
        )
        if "num_steps_per_env" in hparams
        else DEFAULT_NUM_STEPS_PER_ENV
    )

    for key in ("actor_hidden_dims", "critic_hidden_dims", "activation", "obs_normalization"):
        if key not in hparams:
            continue
        value = hparams[key]
        if key.endswith("_dims"):
            valid = isinstance(value, list) and bool(value) and all(type(v) is int and v > 0 for v in value)
        elif key == "activation":
            valid = value in ("elu", "relu", "tanh", "selu", "sigmoid")
        else:
            valid = isinstance(value, bool)
        if not valid:
            raise SpecRejected(
                code="UNSUPPORTED_BY_ENGINE", message=f"invalid PPO network setting {key}",
                target=f"algorithm.hyperparameters.{key}",
            )

    # ORW-85: optional RSL-RL PPO algorithm hyperparameters. Must mirror
    # backend orbit_backend.training.capabilities.check_algorithm_profile;
    # backend/tests/fixtures/algorithm_profile_cases.json pins both validators.
    ppo: dict[str, Any] = {}
    if "num_learning_epochs" in hparams:
        ppo["num_learning_epochs"] = _require_positive_int(
            hparams["num_learning_epochs"],
            field_name="algorithm hyperparameter 'num_learning_epochs'",
            target="algorithm.hyperparameters.num_learning_epochs",
        )
    if "entropy_coef" in hparams:
        ppo["entropy_coef"] = _require_non_negative_finite_float(
            hparams["entropy_coef"],
            field_name="entropy_coef",
            target="algorithm.hyperparameters.entropy_coef",
        )
    if "gamma" in hparams:
        ppo["gamma"] = _require_bounded_finite_float(
            hparams["gamma"],
            field_name="gamma",
            target="algorithm.hyperparameters.gamma",
            low=0.0,
            high=1.0,
            low_open=True,
        )
    if "lam" in hparams:
        ppo["lam"] = _require_bounded_finite_float(
            hparams["lam"],
            field_name="lam",
            target="algorithm.hyperparameters.lam",
            low=0.0,
            high=1.0,
            low_open=False,
        )
    if "value_loss_coef" in hparams:
        ppo["value_loss_coef"] = _require_non_negative_finite_float(
            hparams["value_loss_coef"],
            field_name="value_loss_coef",
            target="algorithm.hyperparameters.value_loss_coef",
        )
    if "use_clipped_value_loss" in hparams:
        value = hparams["use_clipped_value_loss"]
        if not isinstance(value, bool):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                "algorithm hyperparameter 'use_clipped_value_loss' must be a boolean",
                "algorithm.hyperparameters.use_clipped_value_loss",
            )
        ppo["use_clipped_value_loss"] = value
    if "max_grad_norm" in hparams:
        ppo["max_grad_norm"] = _require_positive_finite_float(
            hparams["max_grad_norm"],
            field_name="max_grad_norm",
            target="algorithm.hyperparameters.max_grad_norm",
        )
    if "desired_kl" in hparams:
        ppo["desired_kl"] = _require_positive_finite_float(
            hparams["desired_kl"],
            field_name="desired_kl",
            target="algorithm.hyperparameters.desired_kl",
        )
    if "schedule" in hparams:
        value = hparams["schedule"]
        if not isinstance(value, str) or value not in _PPO_SCHEDULES:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                "algorithm hyperparameter 'schedule' must be one of adaptive, fixed",
                "algorithm.hyperparameters.schedule",
            )
        ppo["schedule"] = value
    if "init_std" in hparams:
        ppo["init_std"] = _require_positive_finite_float(
            hparams["init_std"],
            field_name="init_std",
            target="algorithm.hyperparameters.init_std",
        )

    return ValidatedAlgorithmProfile(
        profile_id=profile_id,
        algorithm=algo_kind,
        learning_rate=learning_rate,
        num_steps_per_env=num_steps_per_env,
        clip_param=clip_param,
        network={k: hparams[k] for k in (
            "actor_hidden_dims", "critic_hidden_dims", "activation", "obs_normalization"
        ) if k in hparams},
        ppo=ppo,
    )


def validate_save_interval(value: Any, *, max_iterations: int) -> int:
    """Validate save_interval or fall back to ``max(1, max_iterations)`` when omitted."""
    if value is None:
        return max(1, int(max_iterations))
    return _require_positive_int(
        value,
        field_name="save_interval",
        target="save_interval",
    )


CHECKPOINT_LOAD_MODES: frozenset[str] = frozenset({"train", "resume", "warm_start"})
TEACHER_ROLE = "teacher"
STUDENT_ROLE = "student"


def remaining_resume_iterations(*, checkpoint_iteration: int, target_iterations: int) -> int:
    """Return how many learning iterations Resume still owes toward the declared target.

    ``max_iterations`` is the target iteration budget of the experiment. A checkpoint
    saved at rsl_rl ``iter`` 7 has completed the loop index 7; resuming toward target
    10 therefore runs 3 further iterations.
    """
    if isinstance(checkpoint_iteration, bool) or not isinstance(checkpoint_iteration, int):
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "checkpoint iteration must be an integer",
            "checkpoint.iter",
        )
    if isinstance(target_iterations, bool) or not isinstance(target_iterations, int) or target_iterations < 1:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "max_iterations must be a positive integer",
            "max_iterations",
        )
    return max(0, int(target_iterations) - int(checkpoint_iteration))


def checkpoint_role(payload: dict[str, Any] | None) -> str:
    """Return the Orbit role recorded on a checkpoint payload or sidecar mapping."""
    if not isinstance(payload, dict):
        return STUDENT_ROLE
    infos = payload.get("infos") if isinstance(payload.get("infos"), dict) else {}
    orbit = infos.get("orbit") if isinstance(infos.get("orbit"), dict) else {}
    role = payload.get("role") or orbit.get("role") or payload.get("orbit_role")
    if isinstance(role, str) and role.strip():
        return role.strip()
    return STUDENT_ROLE


def is_teacher_artifact(payload: dict[str, Any] | None) -> bool:
    return checkpoint_role(payload) == TEACHER_ROLE


def resolve_ppo_runner_params(
    *,
    max_iterations: int,
    seed: int,
    algorithm: dict[str, Any] | None = None,
    save_interval: int | None = None,
) -> PpoRunnerParams:
    """Map AlgorithmProfile + ExperimentSpec fields onto PPO runner parameters.

    Shared identically by both smoke and formal training runs.
    """
    profile = validate_algorithm_profile(algorithm)
    resolved_save_interval = validate_save_interval(
        save_interval,
        max_iterations=max_iterations,
    )
    overrides = dict(profile.ppo)
    init_std = float(overrides.get("init_std", ENGINE_DEFAULT_INIT_STD))
    distribution_cfg = _default_distribution_cfg()
    distribution_cfg["init_std"] = init_std
    return PpoRunnerParams(
        profile_id=profile.profile_id,
        algorithm=profile.algorithm,
        seed=int(seed),
        max_iterations=int(max_iterations),
        save_interval=resolved_save_interval,
        learning_rate=profile.learning_rate,
        num_steps_per_env=profile.num_steps_per_env,
        clip_param=profile.clip_param,
        network=profile.network,
        distribution_cfg=distribution_cfg,
        gamma=float(overrides.get("gamma", ENGINE_DEFAULT_GAMMA)),
        lam=float(overrides.get("lam", ENGINE_DEFAULT_LAM)),
        entropy_coef=float(overrides.get("entropy_coef", ENGINE_DEFAULT_ENTROPY_COEF)),
        num_learning_epochs=int(
            overrides.get("num_learning_epochs", ENGINE_DEFAULT_NUM_LEARNING_EPOCHS)
        ),
        value_loss_coef=float(overrides.get("value_loss_coef", ENGINE_DEFAULT_VALUE_LOSS_COEF)),
        use_clipped_value_loss=bool(
            overrides.get("use_clipped_value_loss", ENGINE_DEFAULT_USE_CLIPPED_VALUE_LOSS)
        ),
        schedule=str(overrides.get("schedule", ENGINE_DEFAULT_SCHEDULE)),
        desired_kl=float(overrides.get("desired_kl", ENGINE_DEFAULT_DESIRED_KL)),
        max_grad_norm=float(overrides.get("max_grad_norm", ENGINE_DEFAULT_MAX_GRAD_NORM)),
        init_std=init_std,
        explicit_hyperparameters=overrides,
    )


def strip_ppo_training_hyperparameters(algorithm: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return an inference (eval/export) copy without training-only PPO overrides."""
    if not isinstance(algorithm, dict):
        return algorithm
    kind = algorithm.get("algorithm")
    if kind not in (None, "rsl_rl_ppo"):
        return algorithm
    hyperparameters = algorithm.get("hyperparameters")
    if not isinstance(hyperparameters, dict):
        return algorithm
    if not any(key in hyperparameters for key in PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS):
        return algorithm
    stripped = dict(algorithm)
    stripped["hyperparameters"] = {
        key: value
        for key, value in hyperparameters.items()
        if key not in PPO_TRAINING_ONLY_HYPERPARAMETER_KEYS
    }
    return stripped


def resolved_network_dims(params: PpoRunnerParams) -> tuple[list[int], list[int], str, bool]:
    """Return the actor/critic widths and flags that the runner actually uses."""
    actor = list(params.network.get("actor_hidden_dims", params.hidden_dims))
    critic = list(params.network.get("critic_hidden_dims", params.hidden_dims))
    activation = str(params.network.get("activation", params.activation))
    obs_normalization = bool(params.network.get("obs_normalization", params.obs_normalization))
    return actor, critic, activation, obs_normalization


def build_engine_defaults(params: PpoRunnerParams) -> dict[str, Any]:
    """Return non-user-configurable PPO runner constants explicitly tagged as engine defaults."""
    actor_dims, critic_dims, activation, obs_normalization = resolved_network_dims(params)
    defaults: dict[str, Any] = {
        "source": "engine_default",
        "user_configurable": False,
        "gamma": params.gamma,
        "lam": params.lam,
        "entropy_coef": params.entropy_coef,
        "hidden_dims": list(actor_dims),
        "actor_hidden_dims": list(actor_dims),
        "critic_hidden_dims": list(critic_dims),
        "num_learning_epochs": params.num_learning_epochs,
        "num_mini_batches": params.num_mini_batches,
        "activation": activation,
        "obs_normalization": obs_normalization,
        "value_loss_coef": params.value_loss_coef,
        "use_clipped_value_loss": params.use_clipped_value_loss,
        "schedule": params.schedule,
        "desired_kl": params.desired_kl,
        "max_grad_norm": params.max_grad_norm,
        "distribution_cfg": dict(params.distribution_cfg),
        "experiment_name": params.experiment_name,
        "run_name": params.run_name,
        "logger": params.logger,
        "upload_model": params.upload_model,
    }
    # Keep existing manifests byte-compatible when init_std is not configured.
    if "init_std" in params.explicit_hyperparameters:
        defaults["init_std"] = params.init_std
    return defaults


def build_run_manifest(params: PpoRunnerParams) -> dict[str, Any]:
    """Build run_manifest.json separating user-configured values from engine defaults."""
    return {
        "schema_version": 1,
        "algorithm_profile": {
            "source": "algorithm_profile",
            "user_configurable": True,
            "id": params.profile_id,
            "algorithm": params.algorithm,
            "hyperparameters": {
                "learning_rate": params.learning_rate,
                "num_steps_per_env": params.num_steps_per_env,
                "clip_param": params.clip_param,
                **params.network,
                **params.explicit_hyperparameters,
            },
        },
        "experiment": {
            "source": "experiment_spec",
            "user_configurable": True,
            "max_iterations": params.max_iterations,
            "save_interval": params.save_interval,
            "seed": params.seed,
        },
        "engine_defaults": build_engine_defaults(params),
    }


def write_run_manifest(
    output_dir: Path,
    params: PpoRunnerParams,
) -> tuple[Path, dict[str, Any]]:
    """Atomically write ``output_dir / 'run_manifest.json'`` and return path + payload."""
    manifest = build_run_manifest(params)
    manifest_path = output_dir / "run_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    return manifest_path, manifest
