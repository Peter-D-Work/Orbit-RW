"""CUDA smoke for ORW-84: stage curricula and command mix act on a live env."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / WSL2+GPU required"),
]

from test_scene_foundations_gpu import _FOUNDATIONS, _MJCF, _task  # noqa: E402
from test_translate_env_cfg_gpu import _smoke_spec  # noqa: E402

_NUM_ENVS = 4096
_SPI = 24


def _item(name: str, component_type: str, **params) -> dict:
    return {"name": name, "component_type": component_type, "params": params}


def _stages(*values) -> list[dict]:
    return [{"iteration": 10 * i, "value": v} for i, v in enumerate(values)]


def test_curricula_and_command_mix(tmp_path: Path) -> None:
    from mjlab.envs import ManagerBasedRlEnv

    from orbit_engine_mjlab.translate import build_env_cfg

    task = _task()
    task["scene"].update(_FOUNDATIONS)
    task["commands"] = [
        _item(
            "twist",
            "uniform_velocity",
            lin_vel_x=[-0.01, 0.01],
            lin_vel_y=[-0.01, 0.01],
            ang_vel_z=[-1.0, 1.0],
            resampling_time_range=[3.0, 8.0],
            rel_standing_envs=0.0,
            rel_forward_envs=0.2,
            rel_heading_envs=0.0,
            rel_turn_in_place_envs=0.15,
        ),
        _item("head", "uniform_vector", dimension=2, low=[-0.1, -0.1], high=[0.1, 0.1], zero_command_prob=0.3),
    ]
    task["observations"] = [_item("actions", "last_action")]
    task["rewards"] = [_item("alive", "constant_reward", value=1.0)]
    task["events"] = [_item("com", "body_com_randomize", body_names=["base"], range=[-0.001, 0.001])]
    task["curriculum"] = [
        _item("w", "reward_weight_stage_curriculum", target_name="alive", boundary="after", stages=_stages(1.0, 2.0)),
        _item(
            "standing",
            "command_param_curriculum",
            command_name="twist",
            parameter="rel_standing_envs",
            boundary="after",
            stages=_stages(0.0, 1.0),
        ),
        _item(
            "head_range",
            "command_param_curriculum",
            command_name="head",
            parameter="ranges",
            stages=_stages({"low": [-0.1, -0.1], "high": [0.1, 0.1]}, {"low": [0.5, 0.5], "high": [0.6, 0.6]}),
        ),
        _item(
            "com_range",
            "event_param_curriculum",
            target_event="com",
            parameter="range",
            interpolation="step",
            boundary="after",
            stages=_stages(0.001, 0.01),
        ),
    ]
    cfg = build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_MJCF, num_envs=_NUM_ENVS))

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        env.reset()
        twist = env.command_manager.get_command("twist")
        head = env.command_manager.get_command("head")
        forward = (twist[:, 0] >= 0.3 - 1e-6) & (twist[:, 2] == 0)
        turning = (twist[:, 0] == 0) & (twist[:, 2].abs() >= 0.4 - 1e-6)
        # turn-in-place overrides forward: 0.2 * 0.85 and 0.15
        assert abs(forward.float().mean().item() - 0.17) < 0.03
        assert abs(turning.float().mean().item() - 0.15) < 0.03
        zero = (head == 0).all(dim=1)
        assert abs(zero.float().mean().item() - 0.3) < 0.03
        assert head.abs().max() <= 0.1

        def state() -> tuple[float, float, tuple[float, float]]:
            return (
                env.reward_manager.get_term_cfg("alive").weight,
                env.command_manager.get_term("twist").cfg.rel_standing_envs,
                env.event_manager.get_term_cfg("com").params["ranges"],
            )

        env.common_step_counter = 10 * _SPI
        env.reset()
        assert state() == (1.0, 0.0, (-0.001, 0.001))  # "after": not yet on the threshold
        head = env.command_manager.get_command("head")
        assert head.max() >= 0.5  # "at": the new range applies on the threshold

        env.common_step_counter = 10 * _SPI + 1
        env.reset()
        assert state() == (2.0, 1.0, (-0.01, 0.01))
        env.step(torch.zeros((_NUM_ENVS, env.action_manager.total_action_dim), device=env.device))
        twist = env.command_manager.get_command("twist")
        # every env is standing except the turn-in-place ones
        assert ((twist == 0).all(dim=1) | (twist[:, 2] != 0)).all()
        offset = env.sim.model.body_ipos - env.sim.get_default_field("body_ipos")
        assert 0.005 < offset.abs().max().item() <= 0.01 + 1e-6
    finally:
        env.close()


def test_translator_rejects_a_duplicate_curriculum(tmp_path: Path) -> None:
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _task()
    task["rewards"] = [_item("alive", "constant_reward", value=1.0)]
    task["curriculum"] = [
        _item(n, "reward_weight_stage_curriculum", target_name="alive", stages=_stages(1.0)) for n in ("a", "b")
    ]
    with pytest.raises(SpecRejected) as excinfo:
        build_env_cfg(_smoke_spec(tmp_path, task, mjcf_xml=_MJCF, num_envs=1))
    assert excinfo.value.target == "curriculum[1]"
