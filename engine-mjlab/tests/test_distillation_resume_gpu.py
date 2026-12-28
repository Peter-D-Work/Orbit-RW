"""CUDA check that distillation Resume restores the saved training state exactly (ORW-79)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required")]

from test_distillation_balancing_gpu import _run  # noqa: E402

DECOUPLED = {"distill_optimizer": {"mode": "decoupled", "learning_rate": 1e-3, "lr_schedule": "cosine",
                                   "updates_per_iteration": 2}}


def _assert_same(saved, live, path: str = "state") -> None:
    if isinstance(saved, torch.Tensor):
        assert torch.equal(saved.cpu(), live.cpu()), path
    elif isinstance(saved, dict):
        assert set(saved) == set(live), path
        for key in saved:
            _assert_same(saved[key], live[key], f"{path}.{key}")
    elif isinstance(saved, (list, tuple)):
        assert len(saved) == len(live), path
        for index, (left, right) in enumerate(zip(saved, live)):
            _assert_same(left, right, f"{path}[{index}]")
    else:
        assert saved == live, path


def test_resume_restores_state_and_continues_counters_and_schedules(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("mjlab")
    import orbit_engine_mjlab.distillation as module
    from orbit_engine_mjlab.smoke_spec import SpecRejected

    _, full_rows, full_out = _run(tmp_path / "full", DECOUPLED, iterations=4)
    checkpoint = full_out / "rsl_rl" / "model_1.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)

    restore = module._restore_distillation_state
    checked = []

    def spy(runner, path, payload, balancing):
        state = restore(runner, path, payload, balancing)
        _assert_same(saved["actor_state_dict"], runner.alg.actor.state_dict())
        _assert_same(saved["critic_state_dict"], runner.alg.critic.state_dict())
        _assert_same(saved["optimizer_state_dict"], runner.alg.optimizer.state_dict())
        _assert_same(saved["infos"][module.RESUME_STATE_KEY]["distill_optimizer"], balancing.distill_opt.state_dict())
        assert runner.alg.learning_rate == saved["learning_rate"]
        assert runner.env.unwrapped.common_step_counter == saved["infos"]["env_state"]["common_step_counter"]
        assert runner.current_learning_iteration == 1
        checked.append(True)
        return state

    monkeypatch.setattr(module, "_restore_distillation_state", spy)
    real = module.run_distillation

    def resumed(**kwargs):
        kwargs.update(load_mode="resume", resume_checkpoint=checkpoint,
                      resume_lineage={"parent_run_id": "run_parent"})
        return real(**kwargs)

    monkeypatch.setattr(module, "run_distillation", resumed)
    result, rows, out = _run(tmp_path / "resumed", DECOUPLED, iterations=4)
    assert checked
    assert [row["iteration"] for row in rows] == [2, 3]
    assert [row["distill_lr"] for row in rows] == [row["distill_lr"] for row in full_rows[2:]]
    assert result["load_mode"] == "resume" and result["iterations"] == 2
    lineage = json.loads((out / "distillation_lineage.json").read_text(encoding="utf-8"))
    assert lineage["resume"] == {"parent_run_id": "run_parent", "start_iteration": 2}
    final = torch.load(result["checkpoint_path"], map_location="cpu", weights_only=False)
    assert final["iter"] == 3
    assert final["infos"][module.RESUME_STATE_KEY]["distill_optimizer"]["step_count"] == 8

    # A decoupled checkpoint saved before Resume support has no distill optimizer state.
    del saved["infos"][module.RESUME_STATE_KEY]
    legacy = tmp_path / "legacy.pt"
    torch.save(saved, legacy)
    checkpoint = legacy
    monkeypatch.setattr(module, "_restore_distillation_state", restore)
    with pytest.raises(SpecRejected) as info:
        _run(tmp_path / "legacy_run", DECOUPLED, iterations=4)
    assert info.value.code == "INVALID_CHECKPOINT"


def test_episode_metrics_are_carried_until_every_env_is_past_a_full_episode(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("mjlab")
    import orbit_engine_mjlab.distillation as module

    iterations = 14
    _, _, full_out = _run(tmp_path / "full", None, iterations=iterations)
    checkpoint = full_out / "rsl_rl" / "model_9.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["infos"][module.RESUME_STATE_KEY]
    assert state["length_buffer"], "fixture must finish episodes before the checkpoint"
    restored = sum(state["length_buffer"]) / len(state["length_buffer"])
    real = module.run_distillation
    lengths = []

    def resumed(**kwargs):
        kwargs.update(load_mode="resume", resume_checkpoint=checkpoint)
        wrapper = module.RslRlVecEnvWrapper

        def recording(env, **options):
            wrapped = wrapper(env, **options)
            lengths.append(int(wrapped.max_episode_length))
            return wrapped

        monkeypatch.setattr(module, "RslRlVecEnvWrapper", recording)
        return real(**kwargs)

    monkeypatch.setattr(module, "run_distillation", resumed)
    _, rows, _ = _run(tmp_path / "resumed", None, iterations=iterations + 10)
    steps = 8  # num_steps_per_env of the fixture profile
    assert len(rows) * steps > lengths[0], "resume must outlast one full episode"
    for index, row in enumerate(rows):
        if (index + 1) * steps <= lengths[0]:
            assert row["episode_metrics_carried_over"] is True
            assert row["episode_length"] == pytest.approx(restored)
        elif index * steps >= lengths[0]:
            assert "episode_metrics_carried_over" not in row
    assert "episode_metrics_carried_over" not in rows[-1]
