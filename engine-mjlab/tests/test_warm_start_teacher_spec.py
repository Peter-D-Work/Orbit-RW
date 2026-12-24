"""CPU contract tests for the frozen-teacher warm start spec fields (no torch)."""

from __future__ import annotations

import pytest
from test_smoke_spec import _write_spec

from orbit_engine_mjlab.smoke_spec import SpecRejected, load_smoke_spec

DISTILL = {"id": "d", "algorithm": "distillation", "hyperparameters": {"distill_coef": 1.0, "bc_coef": 1.0}}
TEACHER = {"policy_artifact_id": "par_x", "file_hash": "a" * 64, "checkpoint_path": "/tmp/x.pt"}


def test_warm_start_teacher_with_warm_start_load_mode_loads(tmp_path) -> None:
    spec = load_smoke_spec(_write_spec(tmp_path, load_mode="warm_start", warm_start_teacher=TEACHER, algorithm=DISTILL))
    assert spec.load_mode == "warm_start"
    assert spec.warm_start_checkpoint is None
    assert spec.raw["warm_start_teacher"] == TEACHER


def test_warm_start_load_mode_without_any_source_still_rejected(tmp_path) -> None:
    with pytest.raises(SpecRejected) as info:
        load_smoke_spec(_write_spec(tmp_path, load_mode="warm_start", algorithm=DISTILL))
    assert info.value.code == "INVALID_CHECKPOINT"


@pytest.mark.parametrize("load_mode", ["train", "resume", None])
def test_warm_start_teacher_requires_warm_start_mode(tmp_path, load_mode) -> None:
    overrides = {"warm_start_teacher": TEACHER}
    if load_mode is not None:
        overrides["load_mode"] = load_mode
    with pytest.raises(SpecRejected):
        load_smoke_spec(_write_spec(tmp_path, algorithm=DISTILL, **overrides))


def test_warm_start_teacher_must_be_object_with_path(tmp_path) -> None:
    for index, bad in enumerate(("x", {}, {"policy_artifact_id": "p"})):
        sub = tmp_path / str(index)
        sub.mkdir()
        with pytest.raises(SpecRejected):
            load_smoke_spec(_write_spec(sub, load_mode="warm_start", warm_start_teacher=bad, algorithm=DISTILL))


def test_warm_start_teacher_rejected_on_ppo_spec(tmp_path) -> None:
    with pytest.raises(SpecRejected) as info:
        load_smoke_spec(_write_spec(tmp_path, load_mode="warm_start", warm_start_teacher=TEACHER))
    # default _write_spec algorithm is PPO: the distillation test above passes its own algorithm
    assert info.value.code == "UNSUPPORTED_BY_ENGINE"
