"""WSL2 + CUDA local only: per-joint action clip and per-episode action_scale_randomize.

Run locally with CUDA::

    uv run pytest tests/test_action_clip_gpu.py -v
"""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

from test_translate_env_cfg_gpu import (  # noqa: E402
    _floating_robot_mjcf,
    _full_floating_task_revision,
    _smoke_spec,
)

DEVICE = "cuda:0"
NUM_ENVS = 8


def _make_env(tmp_path: Path, *, clip=None, events=None, action_type: str = "joint_position"):
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _full_floating_task_revision(action_type=action_type)
    if clip is not None:
        task["actions"][0]["params"]["clip"] = clip
    if events is not None:
        task["events"] = list(task["events"]) + events
    spec = _smoke_spec(
        tmp_path,
        task,
        mjcf_xml=_floating_robot_mjcf(actuator_kind="position" if action_type == "joint_position" else "motor"),
        num_envs=NUM_ENVS,
    )
    return build_env_cfg(spec), ManagerBasedRlEnv


def test_heterogeneous_per_joint_clip_bounds_applied_targets(tmp_path: Path) -> None:
    cfg, env_cls = _make_env(tmp_path, clip={"hip": [-0.5, 0.5], "knee": [-1.2, 1.2]})
    assert set(cfg.actions["act"].clip) == {"hip", "knee"}
    env = env_cls(cfg, device=DEVICE)
    try:
        env.reset()
        term = env.action_manager.get_term("act")
        for sign in (1.0, -1.0):
            env.step(sign * 100.0 * torch.ones((NUM_ENVS, 2), device=DEVICE))
            target = term.processed_actions if hasattr(term, "processed_actions") else term._processed_actions
            hip, knee = target[:, 0], target[:, 1]
            assert (hip.abs() <= 0.5 + 1e-6).all() and (knee.abs() <= 1.2 + 1e-6).all()
            # Over-range input must saturate exactly at the configured per-joint bounds.
            assert torch.allclose(hip, torch.full_like(hip, sign * 0.5), atol=1e-6)
            assert torch.allclose(knee, torch.full_like(knee, sign * 1.2), atol=1e-6)
            applied = env.scene["robot"].data.joint_pos_target
            assert (applied[:, 0].abs() <= 0.5 + 1e-6).all() and (applied[:, 1].abs() <= 1.2 + 1e-6).all()
    finally:
        env.close()


def test_clip_rejected_before_env_build(tmp_path: Path) -> None:
    from orbit_engine_mjlab.smoke_spec import SpecRejected

    for bad in ({"nope": [-1.0, 1.0]}, [1.0, -1.0], float("nan")):
        with pytest.raises(SpecRejected):
            _make_env(tmp_path, clip=bad)


def test_joint_effort_clip_translated(tmp_path: Path) -> None:
    cfg, _ = _make_env(tmp_path, clip=[-2.0, 2.0], action_type="joint_effort")
    assert cfg.actions["act"].clip == {"hip": (-2.0, 2.0), "knee": (-2.0, 2.0)}


@pytest.mark.parametrize("per_joint", [False, True])
def test_action_scale_randomize_per_episode_and_partial_reset(tmp_path: Path, per_joint: bool) -> None:
    events = [
        {
            "name": "asr",
            "component_type": "action_scale_randomize",
            "params": {"scale_range": [0.85, 1.0], "per_joint": per_joint},
        }
    ]
    cfg, env_cls = _make_env(tmp_path, events=events)
    env = env_cls(cfg, device=DEVICE)
    try:
        env.reset()
        term = env.action_manager.get_term("act")
        factor = term._scale / 0.5
        assert factor.shape == (NUM_ENVS, 2)
        assert (factor >= 0.85 - 1e-6).all() and (factor <= 1.0 + 1e-6).all()
        assert torch.unique(factor[:, 0]).numel() > 1  # varies across environments
        before = term._scale.clone()
        env.reset(env_ids=torch.tensor([0, 1], device=DEVICE))
        assert torch.equal(term._scale[2:], before[2:])  # non-reset envs untouched
        assert not torch.equal(term._scale[:2], before[:2])
        obs, rew, _, _, _ = env.step(torch.zeros((NUM_ENVS, 2), device=DEVICE))
        assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
    finally:
        env.close()


def test_action_scale_randomize_identity_range_keeps_base_scale(tmp_path: Path) -> None:
    events = [
        {
            "name": "asr",
            "component_type": "action_scale_randomize",
            "params": {"scale_range": [1.0, 1.0]},
        }
    ]
    cfg, env_cls = _make_env(tmp_path, events=events)
    env = env_cls(cfg, device=DEVICE)
    try:
        env.reset()
        term = env.action_manager.get_term("act")
        assert torch.allclose(term._scale, torch.full_like(term._scale, 0.5))
    finally:
        env.close()
