"""CPU tests: eval/export specs strip distillation training-only keys (ORW-78).

Must never import torch, mjlab, warp, or rsl_rl.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from test_smoke_spec import _write_spec

from orbit_engine_mjlab.distillation_config import inference_algorithm_profile
from orbit_engine_mjlab.evaluate import _load_eval_as_smoke
from orbit_engine_mjlab.export_policy import _load_export_as_smoke
from orbit_engine_mjlab.smoke_spec import SpecRejected, load_smoke_spec

TRAINING_ONLY_KEYS = {
    "distill_coef",
    "bc_coef",
    "expert_weights",
    "sample_balancing",
    "distill_optimizer",
    "warm_start",
}
NETWORK_KEYS = {
    "learning_rate",
    "num_steps_per_env",
    "clip_param",
    "actor_hidden_dims",
    "critic_hidden_dims",
    "activation",
    "obs_normalization",
}

DISTILL_WARM_START = {
    "id": "distill_pet174_fold",
    "algorithm": "distillation",
    "hyperparameters": {
        "actor_hidden_dims": [32, 32],
        "critic_hidden_dims": [32, 32],
        "activation": "elu",
        "learning_rate": 3e-4,
        "num_steps_per_env": 24,
        "clip_param": 0.2,
        "distill_coef": 1.0,
        "bc_coef": 1.0,
        "expert_weights": {
            "walk_teacher": {"bc_weight": 1.0, "distill_weight": 1.0},
        },
        "sample_balancing": {"mode": "balanced_oversample"},
        "distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3},
        "warm_start": "teacher_fold",
    },
}


def _assert_stripped(algorithm: dict) -> None:
    assert algorithm["algorithm"] == "rsl_rl_ppo"
    hparams = algorithm["hyperparameters"]
    assert "warm_start" not in hparams
    assert not (TRAINING_ONLY_KEYS & set(hparams))
    assert set(hparams) <= NETWORK_KEYS
    assert hparams["actor_hidden_dims"] == [32, 32]
    assert hparams["critic_hidden_dims"] == [32, 32]
    assert hparams["activation"] == "elu"


def test_eval_spec_strips_warm_start_without_warm_start_teacher(tmp_path: Path) -> None:
    spec_path = _write_spec(
        tmp_path,
        algorithm=deepcopy(DISTILL_WARM_START),
        checkpoint_path=str((tmp_path / "checkpoint.pt").resolve()),
        seed=0,
    )
    smoke, raw = _load_eval_as_smoke(spec_path)
    _assert_stripped(smoke.algorithm)
    # The raw spec document is left intact for forensics/lineage callers.
    assert raw["algorithm"]["hyperparameters"]["warm_start"] == "teacher_fold"


def test_export_spec_strips_warm_start_without_warm_start_teacher(tmp_path: Path) -> None:
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    spec_path = _write_spec(
        export_dir,
        algorithm=deepcopy(DISTILL_WARM_START),
        checkpoint_path=str((tmp_path / "checkpoint.pt").resolve()),
        checkpoint_id="ckpt_x",
        checkpoint_sha256="a" * 64,
        model_revision_id="mrev_x",
        export_id="xprt_x",
    )
    smoke, raw = _load_export_as_smoke(spec_path)
    _assert_stripped(smoke.algorithm)
    assert raw["algorithm"]["hyperparameters"]["warm_start"] == "teacher_fold"


def test_training_spec_still_requires_warm_start_teacher(tmp_path: Path) -> None:
    spec_path = _write_spec(tmp_path, algorithm=deepcopy(DISTILL_WARM_START))
    with pytest.raises(SpecRejected) as info:
        load_smoke_spec(spec_path)
    assert info.value.code == "WARM_START_TEACHER_INCOMPATIBLE"
    assert info.value.target == "warm_start_teacher"


def test_inference_algorithm_profile_keeps_ppo_unchanged_and_does_not_mutate() -> None:
    ppo = {
        "id": "ppo_custom",
        "algorithm": "rsl_rl_ppo",
        "hyperparameters": {"actor_hidden_dims": [128, 64], "activation": "relu"},
    }
    assert inference_algorithm_profile(ppo) == ppo
    source = deepcopy(DISTILL_WARM_START)
    stripped = inference_algorithm_profile(source)
    _assert_stripped(stripped)
    assert source == DISTILL_WARM_START
