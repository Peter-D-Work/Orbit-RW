"""CUDA smoke for the ORW-81 gait terms: every component builds and gives finite values."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

from orbit_engine_mjlab.gait_params import GAIT_REWARD_PARAMS  # noqa: E402
from test_scene_foundations_gpu import _FOUNDATIONS, _MJCF, _task  # noqa: E402
from test_translate_env_cfg_gpu import _smoke_spec  # noqa: E402

_JOINTS = ["knee", "hip"]  # reversed model order
_HEAD = {"joint_names": _JOINTS, "command_name": "head"}
_STD = {".*": 0.3}
_PARAMS = {
    "upright_gaussian": {"body_name": "base", "std": 0.2236},
    "posture_by_speed": {"joint_names": _JOINTS, "std_standing": _STD, "std_walking": _STD, "std_running": _STD},
    "body_ang_vel_xy_l2": {"body_name": "base", "gate_height_low": 0.09},
    "angular_momentum_l2": {},
    "joint_pos_limits": {},
    "feet_air_time": {"threshold_min": 0.125, "threshold_max": 0.3, "command_threshold": 0.01},
    "feet_clearance": {"target_height": 0.02},
    "feet_swing_height": {"target_height": 0.02},
    "feet_slip": {"foot_site_names": ["left_sole", "right_sole"]},
    "self_collision": {},
    "command_joint_pos_tracking": {**_HEAD, "std": 0.5},
    "command_joint_bias": {**_HEAD, "gate_height_low": 0.09},
}
_COMMANDS = [
    {"name": "twist", "component_type": "uniform_velocity", "params": {}},
    {
        "name": "head",
        "component_type": "uniform_vector",
        "params": {"dimension": 2, "low": [-0.1, -0.1], "high": [0.1, 0.1]},
    },
]


def test_gait_terms_smoke(tmp_path: Path) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    from orbit_engine_mjlab.translate import build_env_cfg

    assert set(_PARAMS) == set(GAIT_REWARD_PARAMS)
    task = _task()
    task["scene"].update(_FOUNDATIONS)
    task["commands"] = _COMMANDS
    task["observations"] = [{"name": "actions", "component_type": "last_action", "params": {}}]
    task["rewards"] = [{"name": k, "component_type": k, "params": v, "weight": 1.0} for k, v in _PARAMS.items()]
    task["terminations"] = [{"name": "nan_state", "component_type": "nan_state", "params": {}}]
    task["curriculum"] = []
    cfg = build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_MJCF, num_envs=4))

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        env.reset()
        action = torch.zeros((env.num_envs, env.action_manager.total_action_dim), device=env.device)
        seen = torch.zeros(len(_PARAMS), device=env.device)
        for step in range(30):
            env.step(action if step % 2 else action + 0.5)
            values = env.reward_manager._step_reward
            assert torch.isfinite(values).all()
            # Call the terms directly too: the reward manager replaces NaN with 0.
            for name in env.reward_manager.active_terms:
                term = env.reward_manager.get_term_cfg(name)
                assert torch.isfinite(term.func(env, **term.params)).all(), name
            seen = torch.maximum(seen, values.abs().amax(dim=0))
        nonzero = dict(zip(env.reward_manager.active_terms, (seen > 0).tolist()))
        for name in ("upright_gaussian", "angular_momentum_l2", "self_collision", "command_joint_pos_tracking"):
            assert nonzero[name], name
        env.reset(env_ids=torch.tensor([1], device=env.device))
        assert not env.termination_manager.terminated.any()
    finally:
        env.close()


def test_omitted_params_translate_to_the_replica_values(tmp_path: Path) -> None:
    """The built terms carry the defaults, so an unset param behaves like the teacher run."""
    from orbit_engine_mjlab.gait_params import GAIT_DEFAULTS
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _task()
    task["scene"].update(_FOUNDATIONS)
    task["commands"] = _COMMANDS
    task["observations"] = [{"name": "actions", "component_type": "last_action", "params": {}}]
    task["curriculum"] = []
    task["rewards"] = [
        {"name": k, "component_type": k, "params": {x: y for x, y in _PARAMS[k].items() if x not in GAIT_DEFAULTS[k]},
         "weight": 1.0}
        for k in GAIT_DEFAULTS
    ]
    cfg = build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_MJCF, num_envs=4))
    for name, term in cfg.rewards.items():
        assert {key: term.params[key] for key in GAIT_DEFAULTS[name]} == GAIT_DEFAULTS[name], name
