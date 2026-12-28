"""CUDA smoke for the ORW-82 recovery terms: every component builds and gives finite values."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

from orbit_engine_mjlab.pose_params import POSE_REWARD_PARAMS  # noqa: E402
from test_scene_foundations_gpu import _FOUNDATIONS, _MJCF, _task  # noqa: E402
from test_translate_env_cfg_gpu import _smoke_spec  # noqa: E402

_JOINTS = ["knee", "hip"]  # reversed model order
_PARAMS = {
    "joint_target_gaussian": {"joint_names": _JOINTS},
    "joint_target_l1": {"joint_names": _JOINTS, "target_overrides": {"hip": 0.2}},
    "base_height_gaussian": {"body_name": "base", "target_height": 0.3, "std": 0.1},
    "base_height_l1": {"body_name": "base", "target_height": 0.3},
    "base_vertical_accel_l1": {"body_name": "base"},
    "upright_cos": {"body_name": "base"},
    "upright_cos_gaussian": {"body_name": "base", "gate_height_low": 0.01, "gate_height_high": 0.3},
    "standing_composite": {"body_name": "base", "target_height": 0.3, "height_std": 0.1, "joint_names": _JOINTS},
    "body_pose_command_tracking": {"command_name": "pose", "nominal_height": 0.3, "z_std": 0.1},
    "joint_torque_rate_l2": {},
}
_COMMANDS = [
    {
        "name": "pose",
        "component_type": "uniform_vector",
        "params": {"dimension": 6, "low": [-0.05] * 6, "high": [0.05] * 6},
    },
]


def test_pose_terms_smoke(tmp_path: Path) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    from orbit_engine_mjlab.translate import build_env_cfg

    assert set(_PARAMS) == set(POSE_REWARD_PARAMS)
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
            assert (values >= 0).all()
            seen = torch.maximum(seen, values.amax(dim=0))
        nonzero = dict(zip(env.reward_manager.active_terms, (seen > 0).tolist()))
        for name in (
            "joint_target_gaussian", "joint_target_l1", "base_height_l1", "base_vertical_accel_l1",
            "upright_cos", "upright_cos_gaussian", "joint_torque_rate_l2",
        ):
            assert nonzero[name], name

        ids = torch.tensor([1], device=env.device)
        env.reset(env_ids=ids)
        term = env.reward_manager.get_term_cfg("joint_torque_rate_l2").func
        torch.testing.assert_close(term._previous[ids], env.scene["robot"].data.actuator_force[ids])
    finally:
        env.close()
