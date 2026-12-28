"""ORW-81 term math against the spec formulas on synthetic tensors (CPU; needs torch + mjlab)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402

from orbit_engine_mjlab import gait_terms  # noqa: E402

N, J, F = 4, 5, 2
DT = 0.02


def _cfg(**params):
    return SimpleNamespace(params=params)


def _env():
    torch.manual_seed(0)
    data = SimpleNamespace(
        joint_pos=torch.randn(N, J),
        joint_vel=torch.randn(N, J),
        default_joint_pos=torch.randn(N, J),
        soft_joint_pos_limits=torch.stack([torch.full((N, J), -0.5), torch.full((N, J), 0.5)], dim=-1),
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.08], [0.0, 0.0, 0.10], [0.0, 0.0, 0.2], [0.0, 0.0, 0.2]]),
        root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]] * 3 + [[0.9659258, 0.258819, 0, 0]]),  # last: 30 deg roll
        root_link_lin_vel_w=torch.zeros(N, 3),
        root_link_ang_vel_w=torch.zeros(N, 3),
        body_link_quat_w=torch.nn.functional.normalize(torch.randn(N, 1, 4), dim=-1),
        body_link_ang_vel_w=torch.randn(N, 1, 3),
        gravity_vec_w=torch.tensor([0.0, 0.0, -1.0]).repeat(N, 1),
        site_lin_vel_w=torch.randn(N, F, 3),
    )
    command = {
        # standing, walking, running, and an env exactly at the 0.01 threshold
        "twist": torch.tensor([[0.0, 0, 0], [0.3, 0.4, 0.2], [1.0, 0, 1.0], [0.006, 0.008, 0.0]]),
        "head": torch.randn(N, 2),
    }
    contact = SimpleNamespace(
        found=torch.tensor([[1, 0], [0, 0], [1, 1], [0, 1]]),
        current_air_time=torch.tensor([[0.0, 0.2], [0.125, 0.3], [0.13, 0.29], [0.2, 0.0]]),
        force=torch.zeros(N, F, 3),
    )
    scene = _Scene(
        robot=SimpleNamespace(data=data),
        feet_contact=SimpleNamespace(data=contact, compute_first_contact=lambda dt: scene.first_contact),
        self_collision=SimpleNamespace(data=SimpleNamespace(found=torch.tensor([[0], [2], [1], [0]]), force_history=None)),
        momentum=SimpleNamespace(data=torch.randn(N, 3)),
    )
    scene.env_origins = torch.zeros(N, 3)
    scene.first_contact = torch.zeros(N, F, dtype=torch.bool)
    env = SimpleNamespace(
        num_envs=N,
        device="cpu",
        step_dt=DT,
        episode_length_buf=torch.full((N,), 10),
        command_manager=SimpleNamespace(get_command=command.__getitem__),
        scene=scene,
        extras={"log": {}},
    )
    return env, data, command, contact


class _Scene(dict):
    def __init__(self, **items):
        super().__init__(items)


JOINTS = SceneEntityCfg("robot", joint_ids=[3, 1])
ACTIVE = torch.tensor([0.0, 1.0, 1.0, 0.0])  # |c_xy| + |wz| > 0.01


def test_command_tracking_follows_joint_order() -> None:
    env, data, command, _ = _env()
    err = torch.stack(
        [data.joint_pos[:, j] - data.default_joint_pos[:, j] - command["head"][:, i] for i, j in enumerate((3, 1))],
        dim=1,
    )
    got = gait_terms.command_joint_pos_tracking(env, "head", 0.5, JOINTS)
    torch.testing.assert_close(got, torch.exp(-((err / 0.5) ** 2)).mean(dim=1))


def test_command_bias_ema_and_partial_reset() -> None:
    env, data, command, _ = _env()
    term = gait_terms.command_joint_bias(_cfg(joint_order=("a", "b")), env)
    err = data.joint_pos[:, [3, 1]] - data.default_joint_pos[:, [3, 1]] - command["head"]
    kwargs = dict(command_name="head", joint_order=("a", "b"), tau_s=1.0, asset_cfg=JOINTS)
    a = DT / 1.0
    torch.testing.assert_close(term(env, **kwargs), (a * err).abs().mean(dim=1))
    torch.testing.assert_close(term(env, **kwargs), (((1 - a) * a + a) * err).abs().mean(dim=1))
    term.reset(torch.tensor([1]))
    third = term(env, **kwargs)
    torch.testing.assert_close(third[1], (a * err[1]).abs().mean())
    torch.testing.assert_close(third[0], ((1 - (1 - a) ** 3) * err[0]).abs().mean())
    env.episode_length_buf[:] = 1  # first step of an episode drops the history
    torch.testing.assert_close(term(env, **kwargs), (a * err).abs().mean(dim=1))


def test_command_bias_gate() -> None:
    env, data, command, _ = _env()
    term = gait_terms.command_joint_bias(_cfg(joint_order=("a", "b")), env)
    err = data.joint_pos[:, [3, 1]] - data.default_joint_pos[:, [3, 1]] - command["head"]
    got = term(
        env, command_name="head", joint_order=("a", "b"), gate_height_low=0.09, asset_cfg=JOINTS
    )
    # z gate: 0.08 -> 0, 0.10 -> 0.5; tilt 30 deg: t = (45 - 30) / 25 = 0.6
    gate = torch.tensor([0.0, 0.5, 1.0, 0.6 * 0.6 * (3 - 2 * 0.6)])
    torch.testing.assert_close(got, (DT * err * gate[:, None]).abs().mean(dim=1) * gate, atol=1e-5, rtol=1e-4)


def test_upright_gaussian_and_body_ang_vel() -> None:
    env, data, _, _ = _env()
    body = SceneEntityCfg("robot", body_ids=[0])
    w, x, y, z = data.body_link_quat_w[:, 0].unbind(-1)
    sin_sq = (2 * (x * z - w * y)) ** 2 + (2 * (y * z + w * x)) ** 2
    term = gait_terms.upright(_cfg(asset_cfg=body), env)
    torch.testing.assert_close(term(env, std=0.2236, asset_cfg=body), torch.exp(-sin_sq / 0.2236**2))
    torch.testing.assert_close(
        gait_terms.body_angular_velocity_penalty(env, body),
        (data.body_link_ang_vel_w[:, 0, :2] ** 2).sum(dim=1),
    )


def test_momentum_self_collision_and_limits() -> None:
    env, data, _, _ = _env()
    torch.testing.assert_close(
        gait_terms.angular_momentum_penalty(env, "momentum"), (env.scene["momentum"].data ** 2).sum(dim=1)
    )
    assert gait_terms.self_collision_cost(env, "self_collision").tolist() == [0.0, 2.0, 1.0, 0.0]
    q = data.joint_pos
    expected = ((-0.5 - q).clamp(min=0) + (q - 0.5).clamp(min=0)).sum(dim=1)
    torch.testing.assert_close(gait_terms.joint_pos_limits(env, SceneEntityCfg("robot")), expected)


def test_variable_posture() -> None:
    env, data, command, _ = _env()
    names = ["a_hip", "a_knee"]
    env.scene["robot"].find_joints = lambda pattern: ([0, 1], names)
    cfg = SceneEntityCfg("robot", joint_names=tuple(names), joint_ids=[0, 1])
    tables = {"std_standing": {".*hip": 0.1, ".*knee": 0.2}, "std_walking": {".*": 0.3}, "std_running": {".*": 0.6}}
    params = dict(asset_cfg=cfg, command_name="twist", walking_threshold=0.01, running_threshold=1.5, **tables)
    term = gait_terms.variable_posture(_cfg(**params), env)
    err = (data.joint_pos[:, :2] - data.default_joint_pos[:, :2]) ** 2
    std = torch.tensor([[0.1, 0.2], [0.3, 0.3], [0.6, 0.6], [0.3, 0.3]])  # speeds 0, 0.7, 2.0, 0.01
    torch.testing.assert_close(term(env, **params), torch.exp(-(err / std**2).mean(dim=1)))


def test_feet_air_time_and_slip() -> None:
    env, data, _, contact = _env()
    t = contact.current_air_time
    got = gait_terms.feet_air_time(env, "feet_contact", 0.125, 0.3, "twist", 0.01)
    torch.testing.assert_close(got, ((t > 0.125) & (t < 0.3)).float().sum(dim=1) * ACTIVE)
    speed_sq = (data.site_lin_vel_w[:, :, :2] ** 2).sum(dim=-1)
    got = gait_terms.feet_slip(env, "feet_contact", "twist", 0.01, SceneEntityCfg("robot", site_ids=[0, 1]))
    torch.testing.assert_close(got, (speed_sq * (contact.found > 0)).sum(dim=1) * ACTIVE)


class _Heights:
    """Stands in for TerrainHeightSensor (mjlab asserts the class)."""

    def __new__(cls, heights):
        from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor

        class _Fake(TerrainHeightSensor):
            data = None
            num_frames = F

            def __init__(self):
                self.data = SimpleNamespace(heights=heights)

        return _Fake()


def test_feet_clearance() -> None:
    env, data, _, _ = _env()
    heights = torch.rand(N, F) * 0.05
    env.scene["foot_height"] = _Heights(heights)
    got = gait_terms.feet_clearance(
        env, 0.02, "foot_height", "twist", 0.01, SceneEntityCfg("robot", site_ids=[0, 1])
    )
    speed = data.site_lin_vel_w[:, :, :2].norm(dim=-1)
    torch.testing.assert_close(got, ((heights - 0.02).abs() * speed).sum(dim=1) * ACTIVE)


def test_feet_swing_height_peak_carries_over_reset() -> None:
    env, _, _, contact = _env()
    heights = torch.full((N, F), 0.03)
    env.scene["foot_height"] = _Heights(heights)
    term = gait_terms.feet_swing_height(_cfg(height_sensor_name="foot_height"), env)
    args = ("feet_contact", "foot_height", 0.02, "twist", 0.01)

    contact.found = torch.zeros(N, F, dtype=torch.long)
    assert term(env, *args).abs().sum() == 0
    heights.fill_(0.01)  # peak stays 0.03
    term(env, *args)
    assert not hasattr(term, "reset")  # so the reward manager never clears the peak
    contact.found = torch.ones(N, F, dtype=torch.long)
    env.scene.first_contact[:] = True
    # (0.03 / 0.02 - 1)^2 = 0.25 per foot, summed over two feet, times the command gate.
    torch.testing.assert_close(term(env, *args), 0.5 * ACTIVE)
    assert term.peak_heights.abs().sum() == 0


def test_nan_state_covers_state_and_contact_force() -> None:
    env, data, _, contact = _env()
    assert not gait_terms.robot_state_is_nan(env, ("feet_contact",)).any()
    data.root_link_ang_vel_w[1, 0] = float("inf")
    contact.force[3, 1, 2] = float("nan")
    assert gait_terms.robot_state_is_nan(env, ("feet_contact",)).tolist() == [False, True, False, True]
    assert gait_terms.robot_state_is_nan(env).tolist() == [False, True, False, False]
