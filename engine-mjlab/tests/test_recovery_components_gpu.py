"""WSL2 + CUDA tests for multi-pose recovery components (ORW-59).

Generic floating-base multibody MJCF only; no robot-specific parameters. Run locally with::

    uv run pytest tests/test_recovery_components_gpu.py -v -rs

AC2 mixture reset, AC3 push + event curriculum, AC4 progress / condition rewards (reset steps,
repeated and subset resets, auto reset mid rollout), AC5 PPO smoke + ONNX export, plus
translator rejections and extreme accepted configurations.
"""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required")

from test_translate_env_cfg_gpu import (  # noqa: E402
    _floating_robot_mjcf,
    _full_floating_task_revision,
    _smoke_spec,
)

DEVICE = "cuda:0"
BASE_Z = 0.45
MAX_STEPS = 400


def _task(
    *,
    events: list[dict[str, Any]] | None = None,
    rewards: list[dict[str, Any]] | None = None,
    curriculum: list[dict[str, Any]] | None = None,
    scene_randomization: dict | None = None,
    max_episode_steps: int = MAX_STEPS,
) -> dict[str, Any]:
    task = _full_floating_task_revision(
        action_type="joint_position",
        scene_randomization=scene_randomization,
        max_episode_steps=max_episode_steps,
    )
    task["scene"]["reset"] = {"max_episode_steps": max_episode_steps}
    task["terminations"] = [
        {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": max_episode_steps}}
    ]
    task["randomization"] = []
    task["curriculum"] = curriculum or []
    task["rewards"] = rewards or [
        {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
    ]
    task["events"] = events if events is not None else []
    return task


def _mode(name: str, weight: float, **kwargs: Any) -> dict[str, Any]:
    return {"name": name, "weight": weight, **kwargs}


# Three distinct poses: standing, lying with the torso pitched 90 degrees, and upside down.
THREE_MODES = [
    _mode("stand", 0.5, root_position={"z": 0.45}, joint_position_offset={"hip": 0.2}),
    _mode(
        "side",
        0.25,
        root_position={"z": 0.2},
        root_orientation_rpy={"pitch": math.pi / 2},
        joint_position_offset={"knee": -0.3},
    ),
    _mode("flipped", 0.25, root_position={"z": 0.15}, root_orientation_quat={"w": 0.0, "y": 1.0}),
]
MODE_QUAT = [(1.0, 0.0, 0.0, 0.0), (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0), (0.0, 0.0, 1.0, 0.0)]
MODE_Z = [0.45, 0.2, 0.15]
MODE_COS = [1.0, 0.0, -1.0]
MODE_JOINTS = [(0.2, 0.0), (0.0, -0.3), (0.0, 0.0)]


def _mixture_event(modes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "name": "poses",
        "component_type": "reset_pose_mixture",
        "params": {"body_name": "base", "modes": copy.deepcopy(modes or THREE_MODES)},
    }


def _build_env(tmp_path: Path, task: dict[str, Any], *, num_envs: int, seed: int = 0):
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.translate import build_env_cfg

    tmp_path.mkdir(parents=True, exist_ok=True)
    spec = _smoke_spec(
        tmp_path,
        task,
        mjcf_xml=_floating_robot_mjcf(actuator_kind="position"),
        num_envs=num_envs,
    )
    cfg = build_env_cfg(spec)
    cfg.seed = seed
    return ManagerBasedRlEnv(cfg, device=DEVICE)


def _robot(env):
    return env.scene["robot"]


def _mode_term(env):
    return env.event_manager.get_term_cfg("poses").func


def _finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    return bool(torch.isfinite(value).all())


# ----------------------------------------------------------------------------------- AC2


@needs_cuda
def test_ac2_mixture_reset_samples_proportions_and_writes_exact_poses(tmp_path: Path) -> None:
    num_envs, resets = 256, 10
    env = _build_env(tmp_path, _task(events=[_mixture_event()]), num_envs=num_envs, seed=11)
    try:
        term = _mode_term(env)
        assert term.mode_names == ("stand", "side", "flipped")
        counts = torch.zeros(3, device=DEVICE)
        for _ in range(resets):
            obs, _ = env.reset()
            assert _finite(obs)
            ids = term.last_mode_ids
            counts += torch.bincount(ids, minlength=3).float()
            asset = _robot(env)
            pose = asset.data.root_link_pose_w
            origins = env.scene.env_origins
            assert _finite(pose) and _finite(asset.data.joint_pos)
            for mode in range(3):
                sel = ids == mode
                if not bool(sel.any()):
                    continue
                pos = pose[sel, :3] - origins[sel]
                assert torch.allclose(pos[:, 2], torch.full_like(pos[:, 2], MODE_Z[mode]), atol=1e-4)
                assert torch.allclose(pos[:, :2], torch.zeros_like(pos[:, :2]), atol=1e-4)
                expected = torch.tensor(MODE_QUAT[mode], device=DEVICE)
                dots = (pose[sel, 3:7] * expected).sum(dim=-1).abs()
                assert bool((dots > 1.0 - 1e-5).all()), (mode, dots)
                jp = asset.data.joint_pos[sel]
                assert torch.allclose(jp, torch.tensor(MODE_JOINTS[mode], device=DEVICE).expand_as(jp), atol=1e-5)
                # joint velocities are zeroed and root velocity follows the (zero) range
                assert float(asset.data.joint_vel[sel].abs().max()) == 0.0
        n = num_envs * resets
        for mode, weight in enumerate((0.5, 0.25, 0.25)):
            freq = float(counts[mode]) / n
            std_err = math.sqrt(weight * (1.0 - weight) / n)
            assert abs(freq - weight) <= 5.0 * std_err, (mode, freq, weight, std_err)
    finally:
        env.close()


@needs_cuda
def test_ac2_mixture_modes_have_expected_gravity_alignment_and_never_sample_zero_weight(tmp_path: Path) -> None:
    from orbit_engine_mjlab.mdp_terms import _upright_cos

    modes = copy.deepcopy(THREE_MODES)
    modes[0]["weight"] = 0.0
    env = _build_env(tmp_path, _task(events=[_mixture_event(modes)]), num_envs=128, seed=3)
    try:
        term = _mode_term(env)
        for _ in range(6):
            env.reset()
            assert not bool((term.last_mode_ids == 0).any())
        from mjlab.managers.scene_entity_config import SceneEntityCfg

        cfg = SceneEntityCfg("robot", body_names=("base",))
        cfg.resolve(env.scene)
        cos = _upright_cos(env, cfg)
        expected = torch.tensor(MODE_COS, device=DEVICE)[term.last_mode_ids]
        assert torch.allclose(cos, expected, atol=1e-4)
    finally:
        env.close()


@needs_cuda
def test_ac2_seeded_runs_reproduce_and_different_seeds_differ(tmp_path: Path) -> None:
    results: list[torch.Tensor] = []
    for index, seed in enumerate((5, 5, 6)):
        env = _build_env(tmp_path / f"run{index}", _task(events=[_mixture_event()]), num_envs=128, seed=seed)
        try:
            env.reset(seed=seed)
            results.append(_mode_term(env).last_mode_ids.clone())
        finally:
            env.close()
    assert torch.equal(results[0], results[1])
    assert not torch.equal(results[0], results[2])
    # per-env independence: not every env got the same mode
    assert int(results[0].unique().numel()) == 3


@needs_cuda
def test_ac2_subset_reset_only_touches_selected_envs_and_accepts_any_index_style(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _task(events=[_mixture_event()]), num_envs=16, seed=2)
    try:
        env.reset()
        term = _mode_term(env)
        asset = _robot(env)
        # displace every env so that a reset is observable
        pose = asset.data.root_link_pose_w.clone()
        pose[:, 2] += 5.0
        asset.write_root_link_pose_to_sim(pose)
        env.sim.forward()
        before_modes = term.last_mode_ids.clone()
        env.reset(env_ids=torch.tensor([1, 4, 9], device=DEVICE))
        env.sim.forward()
        z = asset.data.root_link_pos_w[:, 2]
        reset = torch.zeros(16, dtype=torch.bool, device=DEVICE)
        reset[[1, 4, 9]] = True
        assert bool((z[~reset] > 4.0).all())
        assert bool((z[reset] < 1.0).all())
        assert torch.equal(term.last_mode_ids[~reset], before_modes[~reset])
        # PyTorch index semantics for direct calls: negative ids, slices, bool masks, None
        cfg = env.event_manager.get_term_cfg("poses")
        for index, count in (
            (torch.tensor([-1, -2], device=DEVICE), 2),
            (slice(2, 6), 4),
            (torch.arange(16, device=DEVICE) % 4 == 0, 4),
            (None, 16),
        ):
            term.last_mode_ids[:] = -1
            cfg.func(env, index, **cfg.params)
            assert int((term.last_mode_ids >= 0).sum()) == count, index
    finally:
        env.close()


# ----------------------------------------------------------------------------------- AC3


def _push_event(velocity_range: dict[str, list[float]], interval: list[float]) -> dict[str, Any]:
    return {
        "name": "shove",
        "component_type": "push_root_velocity",
        "params": {"body_name": "base", "interval_range_s": interval, "velocity_range": velocity_range},
    }


@needs_cuda
def test_ac3_push_pulses_stay_in_range_and_fire_periodically(tmp_path: Path, monkeypatch) -> None:
    import orbit_engine_mjlab.mdp_terms as mdp_terms

    env = _build_env(
        tmp_path,
        _task(events=[_push_event({"x": [0.5, 1.0], "y": [-0.25, -0.125]}, [0.1, 0.1])]),
        num_envs=32,
    )
    original = mdp_terms.push_by_setting_velocity
    records: list[tuple[torch.Tensor, torch.Tensor]] = []

    def recording(env_, env_ids, velocity_range, asset_cfg):
        qvel = env_.sim.data.qvel
        before = qvel[env_ids, :3].clone()
        original(env_, env_ids, velocity_range, asset_cfg)
        records.append((env_ids.clone(), qvel[env_ids, :3] - before))

    monkeypatch.setattr(mdp_terms, "push_by_setting_velocity", recording)
    try:
        env.reset()
        action = torch.zeros((32, 2), device=DEVICE)
        fired = torch.zeros(32, dtype=torch.long, device=DEVICE)
        steps = 30
        for _ in range(steps):
            env.step(action)
        assert records, "push event never fired"
        for ids, delta in records:
            fired[ids] += 1
            assert bool((delta[:, 0] >= 0.5 - 1e-3).all() and (delta[:, 0] <= 1.0 + 1e-3).all()), delta[:, 0]
            assert bool((delta[:, 1] >= -0.25 - 1e-3).all() and (delta[:, 1] <= -0.125 + 1e-3).all()), delta[:, 1]
            assert float(delta[:, 2].abs().max()) < 1e-3
        # 0.1 s interval / 0.02 s control step: every env fires about every 5 steps
        assert int(fired.min()) >= 4 and int(fired.max()) <= 7, fired
    finally:
        env.close()


@needs_cuda
def test_ac3_event_param_curriculum_updates_push_scale_and_mode_weights(tmp_path: Path) -> None:
    push = _push_event({"x": [1.0, 1.0]}, [0.1, 0.1])
    curriculum = [
        {
            "name": "push_ramp",
            "component_type": "event_param_curriculum",
            "params": {
                "target_event": "shove",
                "parameter": "velocity_scale",
                "stages": [{"iteration": 0, "value": 0.0}, {"iteration": 10, "value": 1.0}],
            },
        },
        {
            "name": "pose_shift",
            "component_type": "event_param_curriculum",
            "params": {
                "target_event": "poses",
                "parameter": "mode_weights",
                "interpolation": "step",
                "stages": [
                    {"iteration": 0, "value": {"stand": 1.0, "side": 0.0, "flipped": 0.0}},
                    {"iteration": 10, "value": {"stand": 0.0, "side": 0.5, "flipped": 0.5}},
                ],
            },
        },
    ]
    task = _task(events=[_mixture_event(), push], curriculum=curriculum)
    env = _build_env(tmp_path, task, num_envs=64, seed=1)
    try:
        steps_per_iteration = 24  # default PPO num_steps_per_env
        push_term = env.event_manager.get_term_cfg("shove").func
        poses = _mode_term(env)
        env.reset()
        assert push_term.velocity_scale == 0.0
        assert poses.mode_weights.tolist() == [1.0, 0.0, 0.0]
        assert bool((poses.last_mode_ids == 0).all())

        env.common_step_counter = 5 * steps_per_iteration
        env.reset()
        assert push_term.velocity_scale == pytest.approx(0.5)
        assert poses.mode_weights.tolist() == [1.0, 0.0, 0.0]  # step interpolation: still stage 0

        env.common_step_counter = 10 * steps_per_iteration
        env.reset()
        assert push_term.velocity_scale == pytest.approx(1.0)
        assert poses.mode_weights.tolist() == [0.0, 0.5, 0.5]
        assert not bool((poses.last_mode_ids == 0).any())

        env.common_step_counter = 10_000
        env.reset()
        assert push_term.velocity_scale == pytest.approx(1.0)
    finally:
        env.close()


@needs_cuda
def test_ac3_push_velocity_scale_scales_the_pulse(tmp_path: Path, monkeypatch) -> None:
    import orbit_engine_mjlab.mdp_terms as mdp_terms

    env = _build_env(tmp_path, _task(events=[_push_event({"x": [1.0, 1.0]}, [0.05, 0.05])]), num_envs=8)
    original = mdp_terms.push_by_setting_velocity
    seen: list[float] = []

    def recording(env_, env_ids, velocity_range, asset_cfg):
        seen.append(velocity_range["x"][1])
        original(env_, env_ids, velocity_range, asset_cfg)

    monkeypatch.setattr(mdp_terms, "push_by_setting_velocity", recording)
    try:
        env.reset()
        term = env.event_manager.get_term_cfg("shove").func
        for scale in (0.5, 1.0):
            term.velocity_scale = scale
            seen.clear()
            for _ in range(6):
                env.step(torch.zeros((8, 2), device=DEVICE))
            assert seen and all(abs(v - scale) < 1e-6 for v in seen), (scale, seen)
    finally:
        env.close()


# ----------------------------------------------------------------------------------- AC4


def _reward_task() -> dict[str, Any]:
    rewards = [
        {"name": "orient", "component_type": "orientation_progress", "params": {"max_delta": 5.0}, "weight": 1.0},
        {
            "name": "orient_gated",
            "component_type": "orientation_progress",
            "params": {"active_below_upright": 0.5},
            "weight": 1.0,
        },
        {"name": "height", "component_type": "height_progress", "params": {"target_height": 0.5}, "weight": 1.0},
        {
            "name": "height_clipped",
            "component_type": "height_progress",
            "params": {"target_height": 0.5, "min_height": 0.1, "max_delta": 0.05},
            "weight": 1.0,
        },
        {
            "name": "upward",
            "component_type": "upward_velocity",
            "params": {"max_height": 0.3, "min_tilt_rad": 1.0, "max_velocity": 2.0},
            "weight": 1.0,
        },
        {
            "name": "fallen",
            "component_type": "state_condition_penalty",
            "params": {"upright_below": 0.5, "hold_steps": 2},
            "weight": -1.0,
        },
        {
            "name": "recovered",
            "component_type": "recovery_success_bonus",
            "params": {"upright_above": 0.9, "height_above": 0.3, "mode": "once"},
            "weight": 1.0,
        },
        {
            "name": "recovered_cont",
            "component_type": "recovery_success_bonus",
            "params": {"upright_above": 0.9, "mode": "continuous"},
            "weight": 1.0,
        },
    ]
    return _task(events=[_mixture_event()], rewards=rewards)


def _call(env, name: str) -> torch.Tensor:
    cfg = env.reward_manager.get_term_cfg(name)
    return cfg.func(env, **cfg.params)


def _set_pose(env, ids: torch.Tensor | None, *, z=None, pitch=None, vz=None) -> None:
    """Write the root pose of ``ids`` (default all) relative to env origins and refresh kinematics."""
    from mjlab.utils.lab_api.math import quat_from_euler_xyz

    asset = _robot(env)
    n = env.num_envs if ids is None else len(ids)
    idx = torch.arange(env.num_envs, device=DEVICE) if ids is None else ids
    pose = asset.data.root_link_pose_w[idx].clone()
    if z is not None:
        pose[:, 2] = env.scene.env_origins[idx, 2] + torch.as_tensor(z, device=DEVICE, dtype=torch.float32)
    if pitch is not None:
        p = torch.as_tensor(pitch, device=DEVICE, dtype=torch.float32).expand(n)
        zero = torch.zeros(n, device=DEVICE)
        pose[:, 3:7] = quat_from_euler_xyz(zero, p, zero)
    asset.write_root_link_pose_to_sim(pose, env_ids=idx)
    if vz is not None:
        vel = torch.zeros((n, 6), device=DEVICE)
        vel[:, 2] = torch.as_tensor(vz, device=DEVICE, dtype=torch.float32)
        asset.write_root_link_velocity_to_sim(vel, env_ids=idx)
    env.sim.forward()


def _cos(pitch: float) -> float:
    return math.cos(pitch)


@needs_cuda
def test_ac4_progress_rewards_signs_and_exact_zero_on_reset_steps(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _reward_task(), num_envs=8, seed=4)
    try:
        env.reset()
        names = ("orient", "orient_gated", "height", "height_clipped")
        # first evaluation after reset: always exactly zero, whatever the reset pose was
        _set_pose(env, None, z=0.2, pitch=2.0)
        for name in names:
            assert torch.equal(_call(env, name), torch.zeros(8, device=DEVICE)), name

        # recovering: more upright and higher -> positive
        _set_pose(env, None, z=0.35, pitch=1.0)
        assert bool((_call(env, "orient") > 0).all())
        # history is now (cos 1.0, z 0.35): degrade -> negative
        _set_pose(env, None, z=0.15, pitch=1.5)
        orient = _call(env, "orient")
        assert bool((orient < 0).all())
        assert torch.allclose(orient, torch.full_like(orient, _cos(1.5) - _cos(1.0)), atol=1e-4)
        assert bool((_call(env, "height") < 0).all())
    finally:
        env.close()


@needs_cuda
def test_ac4_progress_values_gate_and_clip(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _reward_task(), num_envs=4, seed=4)
    try:
        env.reset()
        _set_pose(env, None, z=0.2, pitch=1.2)
        for name in ("orient", "orient_gated", "height", "height_clipped"):
            _call(env, name)  # seeds history, zero
        # cos(1.2)=0.362 < 0.5 gate -> active; move to pitch 0.3, z 0.45
        _set_pose(env, None, z=0.45, pitch=0.3)
        assert torch.allclose(_call(env, "orient"), torch.full((4,), _cos(0.3) - _cos(1.2), device=DEVICE), atol=1e-4)
        assert torch.allclose(_call(env, "orient_gated"), torch.full((4,), _cos(0.3) - _cos(1.2), device=DEVICE), atol=1e-4)
        assert torch.allclose(_call(env, "height"), torch.full((4,), 0.25, device=DEVICE), atol=1e-4)
        assert torch.allclose(_call(env, "height_clipped"), torch.full((4,), 0.05, device=DEVICE), atol=1e-4)
        # previous cos(0.3)=0.955 is above the 0.5 gate -> gated reward is off, ungated one stays on
        _set_pose(env, None, z=0.45, pitch=0.0)
        assert bool((_call(env, "orient") > 0).all())
        assert torch.equal(_call(env, "orient_gated"), torch.zeros(4, device=DEVICE))
        # height potential is capped at target_height=0.5: z 0.45 -> 0.9 gives only 0.05
        _set_pose(env, None, z=0.9, pitch=0.0)
        assert torch.allclose(_call(env, "height"), torch.full((4,), 0.05, device=DEVICE), atol=1e-4)
    finally:
        env.close()


@needs_cuda
def test_ac4_reset_clears_history_for_exactly_the_reset_envs_in_any_order(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _reward_task(), num_envs=8, seed=4)
    try:
        env.reset()
        _set_pose(env, None, z=0.2, pitch=1.2)
        _call(env, "orient"), _call(env, "height")
        _set_pose(env, None, z=0.4, pitch=0.5)
        assert bool((_call(env, "orient") > 0).all())  # history: (0.5, 0.4)

        # subset reset
        sub = torch.tensor([1, 5], device=DEVICE)
        env.reset(env_ids=sub)
        mask = torch.zeros(8, dtype=torch.bool, device=DEVICE)
        mask[sub] = True
        _set_pose(env, None, z=0.45, pitch=0.0)
        out = _call(env, "orient")
        assert bool((out[mask] == 0).all()) and bool((out[~mask] > 0).all()), out
        out_h = _call(env, "height")  # history for height was also re-seeded on its own term
        assert bool((out_h[mask] == 0).all())

        # repeated resets of overlapping subsets before the next evaluation: union is zero
        env.reset(env_ids=torch.tensor([0, 1], device=DEVICE))
        env.reset(env_ids=torch.tensor([1, 2], device=DEVICE))
        env.reset(env_ids=torch.tensor([-1], device=DEVICE))
        union = torch.zeros(8, dtype=torch.bool, device=DEVICE)
        union[[0, 1, 2, 7]] = True
        _set_pose(env, None, z=0.3, pitch=1.0)
        out = _call(env, "orient")
        assert bool((out[union] == 0).all()) and bool((out[~union] != 0).all()), out
        # and the evaluation after that is a regular delta for everyone
        _set_pose(env, None, z=0.4, pitch=0.2)
        assert bool((_call(env, "orient") > 0).all())

        # full reset, then no spike even though the pose jumped between reset and evaluation
        env.reset()
        _set_pose(env, None, z=0.45, pitch=0.0)
        assert torch.equal(_call(env, "orient"), torch.zeros(8, device=DEVICE))
        assert torch.equal(_call(env, "height_clipped"), torch.zeros(8, device=DEVICE))
    finally:
        env.close()


@needs_cuda
def test_ac4_manager_rewards_zero_after_reset_and_correct_after_in_rollout(tmp_path: Path) -> None:
    """Through ``env.step``: auto reset of a subset mid rollout via time-out."""
    task = _reward_task()
    task["events"] = []  # robots start standing; they then fall under gravity (height decreases)
    env = _build_env(tmp_path, task, num_envs=8, seed=9)
    try:
        env.reset()
        idx = {name: i for i, name in enumerate(env.reward_manager.active_terms)}
        action = torch.zeros((8, 2), device=DEVICE)

        def step_reward(name: str) -> torch.Tensor:
            return env.reward_manager._step_reward[:, idx[name]].clone()

        env.step(action)
        for name in ("orient", "height", "height_clipped"):
            assert torch.equal(step_reward(name), torch.zeros(8, device=DEVICE)), name  # first step after reset
        for _ in range(3):
            env.step(action)
        assert bool((step_reward("height") < 0).all()), step_reward("height")  # falling

        # force a subset to time out on the next step
        subset = torch.tensor([2, 3, 6], device=DEVICE)
        env.episode_length_buf[subset] = env.max_episode_length - 1
        env.step(action)
        mask = torch.zeros(8, dtype=torch.bool, device=DEVICE)
        mask[subset] = True
        assert bool(env.reset_buf[mask].all()) and not bool(env.reset_buf[~mask].any())
        # the terminal step still carries the regular (non-spiking) falling reward
        terminal = step_reward("height")
        assert bool((terminal < 0).all()) and float(terminal.abs().max()) < 0.2
        # next evaluation: exactly zero for the auto-reset envs, regular for the others
        env.step(action)
        for name in ("orient", "height", "height_clipped"):
            out = step_reward(name)
            assert bool((out[mask] == 0).all()), (name, out)
        assert bool((step_reward("height")[~mask] < 0).all())
        assert bool(torch.isfinite(env.reward_buf).all())
    finally:
        env.close()


@needs_cuda
def test_ac4_upward_velocity_gates_and_clips(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _reward_task(), num_envs=4, seed=4)
    try:
        env.reset()
        # high and upright: gate closed
        _set_pose(env, None, z=0.45, pitch=0.0, vz=1.0)
        assert torch.equal(_call(env, "upward"), torch.zeros(4, device=DEVICE))
        # low (z < 0.3): gate open, velocity passes through
        _set_pose(env, None, z=0.2, pitch=0.0, vz=1.0)
        assert torch.allclose(_call(env, "upward"), torch.ones(4, device=DEVICE), atol=1e-4)
        # tilted beyond min_tilt_rad (1.0) although high: gate open; velocity above max_velocity clips
        _set_pose(env, None, z=0.45, pitch=1.3, vz=5.0)
        assert torch.allclose(_call(env, "upward"), torch.full((4,), 2.0, device=DEVICE), atol=1e-4)
        # only the positive part is rewarded
        _set_pose(env, None, z=0.2, pitch=1.3, vz=-1.0)
        assert torch.equal(_call(env, "upward"), torch.zeros(4, device=DEVICE))
        # mixed per-env gate
        pitch = torch.tensor([0.0, 0.0, 1.3, 1.3], device=DEVICE)
        z = torch.tensor([0.45, 0.2, 0.45, 0.45], device=DEVICE)
        _set_pose(env, None, z=z, pitch=pitch, vz=1.0)
        assert torch.allclose(_call(env, "upward"), torch.tensor([0.0, 1.0, 1.0, 1.0], device=DEVICE), atol=1e-4)
    finally:
        env.close()


def _zeros(n: int = 4) -> torch.Tensor:
    return torch.zeros(n, device=DEVICE)


def _ones(n: int = 4) -> torch.Tensor:
    return torch.ones(n, device=DEVICE)


@needs_cuda
def test_ac4_state_condition_first_evaluation_after_reset_is_zero_and_hold_counts_from_next(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _reward_task(), num_envs=4, seed=4)
    try:
        env.reset()
        # "fallen": cos < 0.5 for hold_steps=2 evaluations. Evaluation 1 only seeds the state.
        _set_pose(env, None, z=0.2, pitch=2.0)
        assert torch.equal(_call(env, "fallen"), _zeros())  # seeding evaluation (reset spawn is fallen)
        assert torch.equal(_call(env, "fallen"), _zeros())  # count 1
        assert torch.equal(_call(env, "fallen"), _ones())  # count 2 -> held
        assert torch.equal(_call(env, "fallen"), _ones())  # continuous while held
        _set_pose(env, None, z=0.2, pitch=0.0)
        assert torch.equal(_call(env, "fallen"), _zeros())  # condition lost clears the count
        _set_pose(env, None, z=0.2, pitch=2.0)
        assert torch.equal(_call(env, "fallen"), _zeros())  # count restarts at 1
        assert torch.equal(_call(env, "fallen"), _ones())

        # a reset starts over: seeding evaluation is 0 even though the env was already fallen
        env.reset(env_ids=torch.tensor([0, 3], device=DEVICE))
        _set_pose(env, None, z=0.2, pitch=2.0)  # the mixture re-sampled the reset envs: fall again
        out = _call(env, "fallen")
        assert out.tolist() == [0.0, 1.0, 1.0, 0.0], out
        assert _call(env, "fallen").tolist() == [0.0, 1.0, 1.0, 0.0]  # reset envs count 1 of 2
        assert _call(env, "fallen").tolist() == [1.0, 1.0, 1.0, 1.0]
    finally:
        env.close()


@needs_cuda
def test_ac4_success_bonus_pays_only_for_a_recovery_never_for_a_standing_spawn(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _reward_task(), num_envs=4, seed=4)
    try:
        env.reset()
        # stand spawn: condition (upright + high) already true at the seeding evaluation
        _set_pose(env, None, z=0.4, pitch=0.0)
        for _ in range(5):
            assert torch.equal(_call(env, "recovered"), _zeros())  # nothing is earned by standing
        # it falls (arms the bonus), then recovers: pays exactly once
        _set_pose(env, None, z=0.2, pitch=2.0)
        assert torch.equal(_call(env, "recovered"), _zeros())
        _set_pose(env, None, z=0.4, pitch=0.0)
        assert torch.equal(_call(env, "recovered"), _ones())
        for _ in range(3):
            assert torch.equal(_call(env, "recovered"), _zeros())  # once per episode
        # a second fall and recovery in the same episode does not pay again
        _set_pose(env, None, z=0.2, pitch=2.0)
        _call(env, "recovered")
        _set_pose(env, None, z=0.4, pitch=0.0)
        assert torch.equal(_call(env, "recovered"), _zeros())
    finally:
        env.close()


@needs_cuda
def test_ac4_success_bonus_for_a_fallen_spawn_pays_exactly_once_when_it_recovers(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _reward_task(), num_envs=4, seed=4)
    try:
        env.reset()
        _set_pose(env, None, z=0.2, pitch=2.0)
        assert torch.equal(_call(env, "recovered"), _zeros())  # seeding evaluation, condition false
        assert torch.equal(_call(env, "recovered"), _zeros())
        _set_pose(env, None, z=0.4, pitch=1.0)  # upright enough? cos(1.0)=0.54 < 0.9: not yet
        assert torch.equal(_call(env, "recovered"), _zeros())
        _set_pose(env, None, z=0.4, pitch=0.0)
        assert torch.equal(_call(env, "recovered"), _ones())
        assert torch.equal(_call(env, "recovered"), _zeros())
        # continuous mode needs no arming: pays on every held evaluation after the seeding one
        assert torch.equal(_call(env, "recovered_cont"), _zeros())  # first evaluation after reset: seeding
        assert torch.equal(_call(env, "recovered_cont"), _ones())
        assert torch.equal(_call(env, "recovered_cont"), _ones())
    finally:
        env.close()


@needs_cuda
def test_ac4_success_bonus_repeated_subset_and_overlapping_resets(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _reward_task(), num_envs=4, seed=4)
    try:
        env.reset()

        def fall_and_recover() -> torch.Tensor:
            _set_pose(env, None, z=0.2, pitch=2.0)
            _call(env, "recovered")
            _set_pose(env, None, z=0.4, pitch=0.0)
            return _call(env, "recovered")

        _set_pose(env, None, z=0.2, pitch=2.0)
        _call(env, "recovered")
        _set_pose(env, None, z=0.4, pitch=0.0)
        assert torch.equal(_call(env, "recovered"), _ones())  # everybody has been paid once

        # subset reset: re-arms exactly the reset envs, and only after they observe the fall
        env.reset(env_ids=torch.tensor([0, 3], device=DEVICE))
        _set_pose(env, None, z=0.4, pitch=0.0)
        assert torch.equal(_call(env, "recovered"), _zeros())  # seeding evaluation (upright spawn)
        assert torch.equal(_call(env, "recovered"), _zeros())  # still nothing for standing
        assert fall_and_recover().tolist() == [1.0, 0.0, 0.0, 1.0]

        # repeated + overlapping + negative-id resets before the next evaluation
        env.reset(env_ids=torch.tensor([0, 1], device=DEVICE))
        env.reset(env_ids=torch.tensor([1, 2], device=DEVICE))
        env.reset(env_ids=torch.tensor([-1], device=DEVICE))
        _set_pose(env, None, z=0.4, pitch=0.0)
        assert torch.equal(_call(env, "recovered"), _zeros())  # union {0,1,2,3} seeded upright
        assert fall_and_recover().tolist() == [1.0, 1.0, 1.0, 1.0]

        # full reset
        env.reset()
        _set_pose(env, None, z=0.4, pitch=0.0)
        for _ in range(3):
            assert torch.equal(_call(env, "recovered"), _zeros())
    finally:
        env.close()


def _hold_task() -> dict[str, Any]:
    rewards = [
        {
            "name": "bonus_hold3",
            "component_type": "recovery_success_bonus",
            "params": {"upright_above": 0.9, "hold_steps": 3, "mode": "once"},
            "weight": 1.0,
        },
        {
            "name": "penalty_hold2",
            "component_type": "state_condition_penalty",
            "params": {"upright_below": 0.5, "hold_steps": 2},
            "weight": -1.0,
        },
    ]
    return _task(events=[_mixture_event()], rewards=rewards)


@needs_cuda
def test_ac4_hold_steps_greater_than_one(tmp_path: Path) -> None:
    env = _build_env(tmp_path, _hold_task(), num_envs=4, seed=4)
    try:
        env.reset()
        _set_pose(env, None, z=0.2, pitch=2.0)
        assert torch.equal(_call(env, "bonus_hold3"), _zeros())  # seed, armed (condition false)
        _set_pose(env, None, z=0.4, pitch=0.0)
        assert torch.equal(_call(env, "bonus_hold3"), _zeros())  # count 1
        assert torch.equal(_call(env, "bonus_hold3"), _zeros())  # count 2
        _set_pose(env, None, z=0.2, pitch=2.0)
        assert torch.equal(_call(env, "bonus_hold3"), _zeros())  # interrupted, count 0
        _set_pose(env, None, z=0.4, pitch=0.0)
        assert torch.equal(_call(env, "bonus_hold3"), _zeros())  # 1
        assert torch.equal(_call(env, "bonus_hold3"), _zeros())  # 2
        assert torch.equal(_call(env, "bonus_hold3"), _ones())  # 3 -> pays
        assert torch.equal(_call(env, "bonus_hold3"), _zeros())
        # penalty hold 2 counts from the first non-pending evaluation
        env.reset()
        _set_pose(env, None, z=0.2, pitch=2.0)
        assert [float(_call(env, "penalty_hold2")[0]) for _ in range(4)] == [0.0, 0.0, 1.0, 1.0]
    finally:
        env.close()


@needs_cuda
def test_ac4_stand_spawn_mixture_never_collects_the_bonus_through_env_step(tmp_path: Path) -> None:
    """Reviewer repro: 50% stand / 50% fallen spawns, sole recovery bonus (once)."""
    modes = [
        _mode("stand", 0.5, root_position={"z": 0.45}),
        _mode("fallen", 0.5, root_position={"z": 0.2}, root_orientation_rpy={"pitch": math.pi}),
    ]
    rewards = [
        {
            "name": "bonus",
            "component_type": "recovery_success_bonus",
            "params": {"upright_above": 0.9, "height_above": 0.3, "mode": "once"},
            "weight": 1.0,
        },
        {
            "name": "penalty",
            "component_type": "state_condition_penalty",
            "params": {"upright_below": 0.5},
            "weight": -1.0,
        },
    ]
    env = _build_env(tmp_path, _task(events=[_mixture_event(modes)], rewards=rewards), num_envs=64, seed=6)
    try:
        env.reset()
        idx = {name: i for i, name in enumerate(env.reward_manager.active_terms)}
        term = _mode_term(env)
        spawn_mode = term.last_mode_ids.clone()
        env.step(torch.zeros((64, 2), device=DEVICE))
        bonus = env.reward_manager._step_reward[:, idx["bonus"]]
        penalty = env.reward_manager._step_reward[:, idx["penalty"]]
        assert torch.equal(bonus, torch.zeros_like(bonus)), "spawning upright must not pay the recovery bonus"
        assert torch.equal(penalty, torch.zeros_like(penalty)), "first evaluation after reset must be exactly 0"
        assert int((spawn_mode == 0).sum()) > 10 and int((spawn_mode == 1).sum()) > 10
        # force a subset to auto-reset by timeout: still zero on the first evaluation after it
        subset = torch.tensor([2, 3, 6, 7], device=DEVICE)
        env.episode_length_buf[subset] = env.max_episode_length - 1
        env.step(torch.zeros((64, 2), device=DEVICE))
        env.step(torch.zeros((64, 2), device=DEVICE))
        mask = torch.zeros(64, dtype=torch.bool, device=DEVICE)
        mask[subset] = True
        assert bool((env.reward_manager._step_reward[mask][:, idx["bonus"]] == 0).all())
        assert bool((env.reward_manager._step_reward[mask][:, idx["penalty"]] == 0).all())
    finally:
        env.close()


@needs_cuda
def test_ac4_zero_weight_term_does_not_leave_stale_history(tmp_path: Path) -> None:
    """A term skipped by the reward manager (weight 0) must not resume from stale history."""
    task = _reward_task()
    task["events"] = []
    env = _build_env(tmp_path, task, num_envs=4, seed=1)
    try:
        env.reset()
        cfg = env.reward_manager.get_term_cfg("height")
        idx = list(env.reward_manager.active_terms).index("height")
        action = torch.zeros((4, 2), device=DEVICE)
        # step 0: the term runs normally and records its history (first evaluation: exactly 0)
        env.step(action)
        assert torch.equal(env.reward_manager._step_reward[:, idx], _zeros())
        # the weight is zero for several steps while the robots fall (potential changes a lot)
        cfg.weight = 0.0
        for _ in range(8):
            env.step(action)
        assert torch.equal(env.reward_manager._step_reward[:, idx], _zeros())
        height_now = float(_height_of(env)[0])
        assert height_now < 0.44, "robots should have dropped while the term was skipped"
        # re-enabling must re-seed instead of differencing against the stale step-0 history
        cfg.weight = 1.0
        env.step(action)
        assert torch.equal(env.reward_manager._step_reward[:, idx], _zeros())
    finally:
        env.close()


def _height_of(env) -> torch.Tensor:
    return _robot(env).data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]


# --------------------------------------------------------------------- build time rejections


def _build_cfg(tmp_path: Path, task: dict[str, Any], *, mjcf: str | None = None):
    from orbit_engine_mjlab.translate import build_env_cfg

    tmp_path.mkdir(parents=True, exist_ok=True)
    spec = _smoke_spec(
        tmp_path, task, mjcf_xml=mjcf or _floating_robot_mjcf(actuator_kind="position"), num_envs=2
    )
    return build_env_cfg(spec)


def _expect_rejected(tmp_path: Path, task: dict[str, Any], match: str, *, mjcf: str | None = None) -> None:
    from orbit_engine_mjlab.smoke_spec import SpecRejected

    with pytest.raises(SpecRejected, match=match):
        _build_cfg(tmp_path, task, mjcf=mjcf)


def test_translator_accepts_recovery_components_and_orders_events(tmp_path: Path) -> None:
    task = _task(
        events=[_mixture_event(), _push_event({"x": [0.0, 1.0]}, [0.5, 1.0])],
        curriculum=[
            {
                "name": "ramp",
                "component_type": "event_param_curriculum",
                "params": {
                    "target_event": "shove",
                    "parameter": "velocity_scale",
                    "stages": [{"iteration": 0, "value": 0.0}, {"iteration": 4, "value": 1.0}],
                },
            }
        ],
    )
    cfg = _build_cfg(tmp_path, task)
    assert cfg.events["poses"].mode == "reset"
    assert cfg.events["shove"].mode == "interval"
    assert cfg.events["shove"].interval_range_s == (0.5, 1.0)
    # the mixture owns the root pose: no implicit reset_root_state event is added next to it
    assert not any(e.func.__name__ == "reset_root_state_uniform" for e in cfg.events.values() if hasattr(e.func, "__name__"))
    assert cfg.curriculum["ramp"].params["stages"][1].step == 4 * 24


def test_translator_rejects_conflicts_and_bad_targets(tmp_path: Path) -> None:
    root = {"name": "root", "component_type": "reset_root_state", "params": {"body_name": "base"}}
    joints = {"name": "j", "component_type": "reset_joints", "params": {"joint_names": ["hip"], "position_range": [0, 0]}}
    _expect_rejected(tmp_path / "a", _task(events=[_mixture_event(), root]), "cannot be combined")
    _expect_rejected(tmp_path / "b", _task(events=[joints, _mixture_event()]), "cannot be combined")
    _expect_rejected(
        tmp_path / "c",
        _task(events=[_mixture_event()], scene_randomization={"robot_xy_range": [-0.1, 0.1]}),
        "robot_xy_range",
    )
    bad_joint = _mixture_event([_mode("m", 1.0, joint_position_offset={"nope": 0.1})])
    _expect_rejected(tmp_path / "d", _task(events=[bad_joint]), "hinge/slide joint")
    # non-root body for the root-only events
    ev = _mixture_event()
    ev["params"]["body_name"] = "thigh"
    _expect_rejected(tmp_path / "e", _task(events=[ev]), "can only reset kinematic root body")
    push = _push_event({"x": [0, 1]}, [1, 2])
    push["params"]["body_name"] = "foot"
    _expect_rejected(tmp_path / "f", _task(events=[push]), "can only push kinematic root body")
    cur = {
        "name": "c",
        "component_type": "event_param_curriculum",
        "params": {"target_event": "ghost", "parameter": "velocity_scale", "stages": [{"iteration": 0, "value": 1.0}]},
    }
    _expect_rejected(tmp_path / "g", _task(curriculum=[cur]), "does not match any event")
    # unknown reward body
    reward = {"name": "o", "component_type": "orientation_progress", "params": {"body_name": "ghost"}, "weight": 1.0}
    _expect_rejected(tmp_path / "h", _task(rewards=[reward]), "body not in compiled model")


@pytest.mark.parametrize(
    "reward_type, params",
    [
        ("height_progress", {"target_height": 1e39}),
        ("height_progress", {"target_height": 0.4, "min_height": -1e39}),
        ("height_progress", {"target_height": 0.4, "max_delta": 1e39}),
        ("orientation_progress", {"max_delta": 1e39}),
        ("upward_velocity", {"max_velocity": 1e39}),
        ("upward_velocity", {"max_height": 1e39}),
        ("state_condition_penalty", {"height_below": 1e39}),
    ],
)
def test_translator_rejects_thresholds_beyond_the_cap_before_env_construction(
    tmp_path: Path, reward_type: str, params: dict[str, Any]
) -> None:
    reward = {"name": "r", "component_type": reward_type, "params": params, "weight": 1.0}
    _expect_rejected(tmp_path, _task(rewards=[reward]), "within|in \\(0")


def test_translator_rejects_curriculum_iteration_beyond_the_cap(tmp_path: Path) -> None:
    cur = {
        "name": "c",
        "component_type": "event_param_curriculum",
        "params": {
            "target_event": "shove",
            "parameter": "velocity_scale",
            "stages": [{"iteration": 10**400, "value": 1.0}],
        },
    }
    _expect_rejected(tmp_path, _task(events=[_push_event({"x": [0, 1]}, [1, 2])], curriculum=[cur]), "iteration")


def test_translator_rejects_fixed_base_robot(tmp_path: Path) -> None:
    fixed = """<mujoco><worldbody><body name="base" pos="0 0 0.5"><geom type="box" size=".1 .1 .05"/><site name="imu" size=".01"/>
<body name="thigh"><joint name="hip" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -.1" size=".02"/>
<body name="foot"><joint name="knee" type="hinge" axis="0 1 0"/><geom type="sphere" size=".02"/></body></body></body></worldbody>
<actuator><position name="hip_motor" joint="hip" kp="10"/><position name="knee_motor" joint="knee" kp="10"/></actuator>
<sensor><jointpos name="hip_pos_sensor" joint="hip"/><gyro name="imu_gyro" site="imu"/></sensor></mujoco>"""
    _expect_rejected(
        tmp_path, _task(events=[_push_event({"x": [0, 1]}, [1, 2])]), "floating-base", mjcf=fixed
    )


# ------------------------------------------------------------ extreme accepted configurations


@needs_cuda
def test_extreme_accepted_configurations_build_reset_and_step_finite(tmp_path: Path) -> None:
    """Every accepted extreme at once; 200 steps with finite state, observations and rewards."""
    modes = [
        _mode(
            f"m{i}",
            1.0e6 if i == 0 else 0.0,
            root_position={"x": 100.0, "y": -100.0, "z": 100.0},
            root_orientation_rpy={"roll": 2 * math.pi, "pitch": -2 * math.pi, "yaw": 2 * math.pi},
            root_position_noise={"x": 100.0, "y": 100.0, "z": 100.0},
            root_orientation_noise={"roll": math.pi, "pitch": math.pi, "yaw": math.pi},
            root_lin_vel_range={"x": [-10.0, 10.0], "y": [-10.0, 10.0], "z": [-10.0, 10.0]},
            root_ang_vel_range={"roll": [-10.0, 10.0], "pitch": [-10.0, 10.0], "yaw": [-10.0, 10.0]},
            joint_position_offset={"hip": 10.0, "knee": -10.0},
            joint_position_noise=10.0,
        )
        for i in range(16)
    ]
    # largest accepted push: 3 m/s (rad/s) per axis, shortest interval allowed by the 20/s rate cap
    push = _push_event({k: [-3.0, 3.0] for k in ("x", "y", "z", "roll", "pitch", "yaw")}, [0.15, 0.15])
    rewards = [
        {"name": "o", "component_type": "orientation_progress", "params": {"max_delta": 1e-9}, "weight": 1.0},
        {"name": "h", "component_type": "height_progress", "params": {"target_height": 1e6, "min_height": -1e6, "max_delta": 1e6}, "weight": 1.0},
        {"name": "u", "component_type": "upward_velocity", "params": {"max_height": 1e6, "max_velocity": 1e6}, "weight": 1.0},
        {"name": "s", "component_type": "state_condition_penalty", "params": {"upright_below": 1.0, "height_below": 1e6, "hold_steps": 100000}, "weight": -1.0},
        {"name": "r", "component_type": "recovery_success_bonus", "params": {"height_above": -1e6, "height_below": 1e6, "mode": "continuous"}, "weight": 1.0},
    ]
    curriculum = [
        {
            "name": "ramp",
            "component_type": "event_param_curriculum",
            "params": {
                "target_event": "shove",
                "parameter": "velocity_scale",
                "stages": [{"iteration": 0, "value": 1.0}, {"iteration": 10**9, "value": 0.0}],
            },
        }
    ]
    env = _build_env(
        tmp_path,
        _task(events=[_mixture_event(modes), push], rewards=rewards, curriculum=curriculum, max_episode_steps=1000),
        num_envs=16,
    )
    try:
        obs, _ = env.reset()
        assert _finite(obs)
        for step in range(200):
            obs, reward, *_ = env.step(torch.randn((16, 2), device=DEVICE) * 0.5)
            data = _robot(env).data
            state = torch.cat(
                [data.root_link_pose_w.flatten(), data.root_link_vel_w.flatten(), data.joint_pos.flatten(), data.joint_vel.flatten()]
            )
            assert bool(torch.isfinite(state).all()), f"non-finite state at step {step}"
            assert _finite(obs), f"non-finite observation at step {step}"
            assert bool(torch.isfinite(reward).all())
            assert bool(torch.isfinite(env.reward_manager._step_reward).all())
            # raw term values (the reward manager would hide NaN with nan_to_num)
            for name in env.reward_manager.active_terms:
                term_cfg = env.reward_manager.get_term_cfg(name)
                assert bool(torch.isfinite(term_cfg.func(env, **term_cfg.params)).all()), (name, step)
    finally:
        env.close()


@needs_cuda
def test_runtime_clamps_survive_thresholds_beyond_float32(tmp_path: Path) -> None:
    """Defence in depth: even if validation were bypassed, huge Python floats must not crash clamps."""
    env = _build_env(tmp_path, _reward_task(), num_envs=4, seed=4)
    try:
        env.reset()
        from orbit_engine_mjlab import mdp_terms

        cfg = env.reward_manager.get_term_cfg("height_clipped").params["asset_cfg"]
        term = mdp_terms.height_progress(env.reward_manager.get_term_cfg("height_clipped"), env)
        _set_pose(env, None, z=0.2, pitch=0.0)
        term(env, cfg, target_height=1e39, min_height=-1e39, max_delta=1e39)
        _set_pose(env, None, z=0.4, pitch=0.0)
        out = term(env, cfg, target_height=1e39, min_height=-1e39, max_delta=1e39)
        assert torch.allclose(out, torch.full((4,), 0.2, device=DEVICE), atol=1e-4)
        up = mdp_terms.upward_velocity(env, cfg, max_height=1e39, max_velocity=1e39)
        assert bool(torch.isfinite(up).all())
    finally:
        env.close()


# --------------------------------------------------------------------- AC5 smoke + ONNX export


@needs_cuda
def test_ac5_mixture_push_curriculum_ppo_smoke_and_onnx_export(tmp_path: Path) -> None:
    os.environ["MUJOCO_GL"] = "egl"
    import onnxruntime as ort

    from orbit_engine_mjlab.export_policy import _load_export_as_smoke, run_export
    from orbit_engine_mjlab.ppo import run_ppo
    from orbit_engine_mjlab.smoke import EXIT_OK, main as smoke_main
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _reward_task()
    task["events"] += [_push_event({"x": [-0.5, 0.5], "y": [-0.5, 0.5], "yaw": [-0.5, 0.5]}, [0.3, 0.6])]
    task["curriculum"] = [
        {
            "name": "push_ramp",
            "component_type": "event_param_curriculum",
            "params": {
                "target_event": "shove",
                "parameter": "velocity_scale",
                "stages": [{"iteration": 0, "value": 0.2}, {"iteration": 2, "value": 1.0}],
            },
        },
        {
            "name": "pose_shift",
            "component_type": "event_param_curriculum",
            "params": {
                "target_event": "poses",
                "parameter": "mode_weights",
                "stages": [
                    {"iteration": 0, "value": {"stand": 1.0, "side": 0.0, "flipped": 0.0}},
                    {"iteration": 2, "value": {"stand": 0.2, "side": 0.4, "flipped": 0.4}},
                ],
            },
        },
    ]
    task["rewards"] += [
        {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 0.1}
    ]
    task["id"], task["task_id"], task["revision_number"] = "trev_recovery", "tsk_recovery", 1
    task["content_sha256"] = "e" * 64
    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "robot.xml"
    mjcf.write_text(_floating_robot_mjcf(actuator_kind="position"), encoding="utf-8")

    smoke_out = artifacts / "smoke"
    smoke_out.mkdir()
    spec_path = smoke_out / "smoke_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "workspace_root": str(workspace.resolve()),
                "compiled_mjcf_path": str(mjcf.resolve()),
                "task_revision": task,
                "algorithm": None,
                "num_envs": 32,
                "max_iterations": 1,
                "save_interval": 1,
                "seed": 0,
                "resume_checkpoint": None,
                "output_dir": str(smoke_out.resolve()),
                "plugin_hashes": {},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    assert smoke_main(["--spec", str(spec_path), "--output-dir", str(smoke_out)]) == EXIT_OK
    result = json.loads((smoke_out / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "completed" and result["finite"] is True and result["error"] is None

    from orbit_engine_mjlab.smoke_spec import SmokeSpec

    train_out = artifacts / "train"
    train_out.mkdir()
    spec = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=mjcf.resolve(),
        task_revision=task,
        num_envs=32,
        max_iterations=3,
        seed=0,
        resume_checkpoint=None,
        output_dir=train_out.resolve(),
        plugin_hashes={},
        raw={},
        save_interval=1,
        algorithm=None,
    )
    train = run_ppo(
        env_cfg=build_env_cfg(spec),
        max_iterations=3,
        seed=0,
        output_dir=train_out,
        resume_checkpoint=None,
        save_interval=1,
        algorithm=None,
        device=DEVICE,
    )
    checkpoint = Path(train["checkpoint_path"])
    assert checkpoint.is_file()

    export_out = artifacts / "export"
    export_out.mkdir()
    ckpt = export_out / "checkpoint.pt"
    ckpt.write_bytes(checkpoint.read_bytes())
    export_spec = export_out / "export_spec.json"
    export_spec.write_text(
        json.dumps(
            {
                "workspace_root": str(workspace.resolve()),
                "compiled_mjcf_path": str(mjcf.resolve()),
                "task_revision": task,
                "algorithm": None,
                "checkpoint_path": str(ckpt.resolve()),
                "checkpoint_id": "ckpt_recovery",
                "checkpoint_sha256": "f" * 64,
                "model_revision_id": "mrev_recovery",
                "export_id": "xprt_recovery",
                "output_dir": str(export_out.resolve()),
                "device": "cpu",
                "seed": 0,
                "num_envs": 1,
                "max_iterations": 1,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    smoke_export, raw_export = _load_export_as_smoke(export_spec)
    export_result = run_export(smoke=smoke_export, raw=raw_export, output_dir=export_out)
    assert export_result["ok"] is True
    assert float(export_result["max_abs_error"]) < 1e-5
    session = ort.InferenceSession(str(export_out / "policy.onnx"), providers=["CPUExecutionProvider"])
    manifest = json.loads((export_out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["consistency"]["passed"] is True
    assert manifest["observation_dim"] == int(session.get_inputs()[0].shape[-1])


# --------------------------------------------------------------- sync-free hooks, duplicate ids


@needs_cuda
def test_mixture_curriculum_and_reward_hooks_do_not_sync_the_host(tmp_path: Path) -> None:
    """The per-reset / per-step hooks must not trip ``torch.cuda.set_sync_debug_mode("error")``."""
    task = _reward_task()
    task["curriculum"] = [
        {
            "name": "pose_shift",
            "component_type": "event_param_curriculum",
            "params": {
                "target_event": "poses",
                "parameter": "mode_weights",
                "stages": [
                    {"iteration": 0, "value": {"stand": 1.0, "side": 0.0, "flipped": 0.0}},
                    {"iteration": 10, "value": {"stand": 0.2, "side": 0.4, "flipped": 0.4}},
                ],
            },
        }
    ]
    env = _build_env(tmp_path, task, num_envs=16, seed=4)
    try:
        env.reset()  # builds the per-mode tables (one-time host copies)
        for name in ("orient", "height", "upward", "fallen", "recovered"):
            _call(env, name)
        term = _mode_term(env)
        cfg = env.event_manager.get_term_cfg("poses")
        cur = env.curriculum_manager.get_term_cfg("pose_shift")
        ids = torch.tensor([1, 5, 9], device=DEVICE)
        mask = torch.zeros(16, dtype=torch.bool, device=DEVICE)
        mask[[0, 2]] = True
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            cur.func(env, None, **cur.params)  # curriculum update -> set_mode_weights
            term.set_mode_weights([0.5, 0.25, 0.25])
            cfg.func(env, ids, **cfg.params)  # mixture reset of a subset
            for name in ("orient", "height", "fallen", "recovered"):
                env.reward_manager.get_term_cfg(name).func.reset(env_ids=ids)
                env.reward_manager.get_term_cfg(name).func.reset(env_ids=mask)
            for name in ("orient", "height", "upward", "fallen", "recovered"):
                _call(env, name)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        assert term.mode_weights.tolist() == [0.5, 0.25, 0.25]
    finally:
        env.close()


@needs_cuda
def test_mixture_with_duplicate_env_ids_is_deterministic_and_coherent(tmp_path: Path) -> None:
    modes = [
        _mode("a", 1.0, root_position={"z": 0.3}),
        _mode("b", 1.0, root_position={"z": 0.6}, root_orientation_rpy={"pitch": math.pi / 2}),
    ]
    env = _build_env(tmp_path, _task(events=[_mixture_event(modes)]), num_envs=8, seed=3)
    try:
        env.reset()
        term = _mode_term(env)
        cfg = env.event_manager.get_term_cfg("poses")
        zs = {"a": 0.3, "b": 0.6}
        for _ in range(8):
            ids = torch.tensor([2, 2, 5, 2, 5], device=DEVICE)
            cfg.func(env, ids, **cfg.params)
            env.sim.forward()
            mode = int(term.last_mode_ids[2])
            z = float(_robot(env).data.root_link_pos_w[2, 2] - env.scene.env_origins[2, 2])
            assert z == pytest.approx(zs["ab"[mode]], abs=1e-4), (mode, z)
            assert int(term.last_mode_ids[5]) in (0, 1)
        # same seed -> same draws, including for duplicated ids
        results = []
        for run in range(2):
            torch.manual_seed(123)
            term.last_mode_ids[:] = -1
            cfg.func(env, torch.tensor([4, 4, 4, 1], device=DEVICE), **cfg.params)
            results.append(term.last_mode_ids.clone())
        assert torch.equal(results[0], results[1])
    finally:
        env.close()


@pytest.mark.parametrize("variant", ["prop_on_fixed_base_robot", "two_free_joints"])
def test_translator_rejects_models_without_exactly_one_root_free_joint(tmp_path: Path, variant: str) -> None:
    sensors = '<sensor><jointpos name="hip_pos_sensor" joint="hip"/><gyro name="imu_gyro" site="imu"/></sensor>'
    robot_body = (
        '<body name="base" pos="0 0 0.5">{free}<geom type="box" size=".1 .1 .05"/><site name="imu" size=".01"/>'
        '<body name="thigh"><joint name="hip" type="hinge" axis="0 1 0"/>'
        '<geom type="capsule" fromto="0 0 0 0 0 -.1" size=".02"/>'
        '<body name="foot"><joint name="knee" type="hinge" axis="0 1 0"/><geom type="sphere" size=".02"/></body></body></body>'
    )
    prop = '<body name="prop" pos="1 0 0.3"><freejoint name="prop_free"/><geom type="box" size=".05 .05 .05"/></body>'
    actuators = (
        '<actuator><position name="hip_motor" joint="hip" kp="10"/>'
        '<position name="knee_motor" joint="knee" kp="10"/></actuator>'
    )
    free = '<freejoint name="root"/>' if variant == "two_free_joints" else ""
    xml = f"<mujoco><worldbody>{robot_body.format(free=free)}{prop}</worldbody>{actuators}{sensors}</mujoco>"
    for event, match in (
        (_mixture_event(), "exactly one free joint|root body"),
        (_push_event({"x": [0, 1]}, [1, 2]), "exactly one free joint|root body"),
    ):
        _expect_rejected(tmp_path / event["name"], _task(events=[event]), match, mjcf=xml)
