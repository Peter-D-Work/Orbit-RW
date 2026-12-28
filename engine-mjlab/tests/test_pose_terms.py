"""ORW-82 term math against the spec formulas on synthetic tensors (CPU; needs torch + mjlab)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402

from orbit_engine_mjlab import pose_terms  # noqa: E402

N, J = 4, 5
DT = 0.02
BODY = SceneEntityCfg("robot", body_ids=[0])
JOINTS = SceneEntityCfg("robot", joint_ids=[3, 1])
Z = torch.tensor([0.05, 0.10, 0.115, float("nan")])  # NaN reads as 0
Z0 = torch.nan_to_num(Z, nan=0.0)


def _env():
    torch.manual_seed(0)
    quat = torch.nn.functional.normalize(torch.randn(N, 4), dim=-1)
    quat[0] = torch.tensor([0.9659258, 0.258819, 0.0, 0.0])  # 30 deg roll
    pos = torch.zeros(N, 3)
    pos[:, 2] = Z + 1.0  # env origins are at z = 1
    vel = torch.randn(N, 3)
    data = SimpleNamespace(
        joint_pos=torch.randn(N, J),
        default_joint_pos=torch.randn(N, J),
        body_link_pos_w=pos[:, None],
        body_link_quat_w=quat[:, None],
        body_link_lin_vel_w=vel[:, None],
        body_link_ang_vel_w=torch.randn(N, 1, 3),
        root_link_pos_w=pos,
        root_link_quat_w=quat,
        actuator_force=torch.randn(N, J),
    )
    scene = _Scene(robot=SimpleNamespace(data=data))
    scene.env_origins = torch.tensor([[0.0, 0.0, 1.0]]).repeat(N, 1)
    command = torch.randn(N, 6) * 0.1
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        step_dt=DT,
        episode_length_buf=torch.full((N,), 10),
        command_manager=SimpleNamespace(get_command=lambda name: command),
        scene=scene,
    )
    return env, data, command


class _Scene(dict):
    def __init__(self, **items):
        super().__init__(items)


def _tilt_sq(data):
    q = data.root_link_quat_w
    return 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)


def _smooth(x, lo, hi):
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def test_joint_targets_with_overrides() -> None:
    env, data, _ = _env()
    err = data.joint_pos[:, [3, 1]] - data.default_joint_pos[:, [3, 1]]
    torch.testing.assert_close(
        pose_terms.joint_target_gaussian(env, 0.5, asset_cfg=JOINTS), torch.exp(-((err / 0.5) ** 2)).mean(1)
    )
    torch.testing.assert_close(pose_terms.joint_target_l1(env, asset_cfg=JOINTS), err.abs().mean(1))
    before = data.default_joint_pos.clone()
    err[:, 1] = data.joint_pos[:, 1] - 0.7  # column 1 of the selection is joint 1
    torch.testing.assert_close(pose_terms.joint_target_l1(env, ((1, 0.7),), JOINTS), err.abs().mean(1))
    assert torch.equal(data.default_joint_pos, before)


def test_height_and_upright() -> None:
    env, data, _ = _env()
    torch.testing.assert_close(
        pose_terms.base_height_gaussian(env, 0.115, 0.04, BODY), torch.exp(-(((Z0 - 0.115) / 0.04) ** 2))
    )
    torch.testing.assert_close(pose_terms.base_height_l1(env, 0.115, BODY), (Z0 - 0.115).abs())
    t = _tilt_sq(data)
    torch.testing.assert_close(pose_terms.upright_cos(env, BODY), 1 - t)
    assert pose_terms.upright_cos(env, BODY)[0] == pytest.approx(math.cos(math.radians(30)), abs=1e-6)
    plain = torch.exp(-t / 0.09)
    torch.testing.assert_close(pose_terms.upright_cos_gaussian(env, 0.3, BODY), plain)
    torch.testing.assert_close(
        pose_terms.upright_cos_gaussian(env, 0.3, BODY, 0.06, 0.115), plain * _smooth(Z0, 0.06, 0.115)
    )


def test_standing_composite() -> None:
    env, data, _ = _env()
    err = data.joint_pos[:, [3, 1]] - data.default_joint_pos[:, [3, 1]]
    expected = (
        torch.exp(-(((Z0 - 0.115) / 0.04) ** 2))
        * torch.exp(-_tilt_sq(data) / 0.16)
        * torch.exp(-(err**2).mean(1) / 0.16)
    )
    got = pose_terms.standing_composite(env, 0.115, 0.04, 0.4, 0.4, BODY, asset_cfg=JOINTS)
    torch.testing.assert_close(got, expected)


def test_body_pose_command_tracking() -> None:
    env, data, command = _env()
    w, x, y, z = data.root_link_quat_w.unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    std = math.radians(5)
    r_z = torch.exp(-(((Z0 - (0.115 + command[:, 2])) / 0.01) ** 2))
    r_r = torch.exp(-(((roll - command[:, 3]) / std) ** 2))
    r_p = torch.exp(-(((pitch - command[:, 4]) / std) ** 2))
    got = pose_terms.body_pose_command_tracking(env, "pose", 0.115, 0.01, std, (1.0, 1.0, 1.0), BODY)
    torch.testing.assert_close(got, (r_z + r_r + r_p) / 3)
    got = pose_terms.body_pose_command_tracking(env, "pose", 0.115, 0.01, std, (2.0, 0.0, 0.0), BODY)
    torch.testing.assert_close(got, r_z)


def test_vertical_accel_keeps_history_across_resets() -> None:
    env, data, _ = _env()
    term = pose_terms.base_vertical_accel_l1(None, env)
    assert term(env, BODY).abs().sum() == 0  # no previous sample
    first = data.body_link_lin_vel_w[:, 0, 2].clone()
    data.body_link_lin_vel_w[:, 0, 2] += 0.1
    env.episode_length_buf = torch.tensor([1, 0, 2, 50])
    torch.testing.assert_close(term(env, BODY), torch.tensor([0.0, 0.0, 0.1 / DT, 0.1 / DT]))
    assert not hasattr(term, "reset")
    env.episode_length_buf[:] = 10
    data.body_link_lin_vel_w[:, 0, 2] = first
    torch.testing.assert_close(term(env, BODY), torch.full((N,), 0.1 / DT))


def test_torque_rate_and_partial_reset() -> None:
    env, data, _ = _env()
    term = pose_terms.joint_torque_rate_l2(None, env)
    term.reset()  # before the first evaluation there is nothing to overwrite
    assert term(env).abs().sum() == 0
    before = data.actuator_force.clone()
    data.actuator_force = torch.randn(N, J)
    term.reset(torch.tensor([1]))  # env 1 takes the current force as its previous one
    expected = ((data.actuator_force - before) ** 2).sum(1)
    expected[1] = 0.0
    torch.testing.assert_close(term(env), expected)


def test_gated_body_ang_vel() -> None:
    env, data, _ = _env()
    got = pose_terms.body_ang_vel_xy_l2_gated(env, 0.09, 0.11, 20.0, 45.0, BODY)
    tilt = torch.rad2deg(torch.acos((1 - _tilt_sq(data)).clamp(-1, 1)))
    gate = _smooth(Z0, 0.09, 0.11) * _smooth(45 - tilt, 0, 25)
    cost = (data.body_link_ang_vel_w[:, 0, :2] ** 2).sum(1)
    torch.testing.assert_close(got, cost * gate)
