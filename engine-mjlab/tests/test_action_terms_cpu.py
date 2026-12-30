"""PET-204 CPU numeric parity tests for hardware-aligned action, action_over_limit and DR curricula.

Replica reference formulas (Apache-2.0, microduck-replica):
- HardwareAlignedJointPositionAction:
  target = clamp(clip(offset + (scale * runtime_scale) * raw), joint_target_limits_rad)
- action_over_limit_penalty:
  sum(relu(raw * scale + offset - (hi + overshoot)) + relu((lo - overshoot) - raw * scale - offset))
  where lo/hi are MJCF joint_pos_limits intersected with the action's hardware limits.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from orbit_engine_mjlab.action_terms import (  # noqa: E402
    HardwareAlignedJointPositionActionCfg,
    action_over_limit_penalty,
)
from orbit_engine_mjlab.export_policy import _action_transform_manifest  # noqa: E402
from orbit_engine_mjlab.mdp_terms import event_param_curriculum  # noqa: E402
from orbit_engine_mjlab.recovery_checks import parse_event_param_curriculum  # noqa: E402

JOINTS = ["j_hip", "j_knee", "j_ankle"]
HOME = [0.10, -0.20, 0.30]


class _StubEntity:
    def __init__(self, num_envs: int, joint_names: list[str], home: list[float]) -> None:
        self._joint_names = list(joint_names)
        self.data = SimpleNamespace(
            default_joint_pos=torch.tensor([home] * num_envs, dtype=torch.float32),
            encoder_bias=torch.zeros(num_envs, len(joint_names), dtype=torch.float32),
        )
        self.last_target: torch.Tensor | None = None

    def find_joints_by_actuator_names(self, names: tuple[str, ...]) -> tuple[list[int], list[str]]:
        del names
        return list(range(len(self._joint_names))), list(self._joint_names)

    def set_joint_position_target(self, target: torch.Tensor, joint_ids: torch.Tensor) -> None:
        self.last_target = target.clone()


def _make_action(
    *,
    num_envs: int = 3,
    scale: float = 1.0,
    runtime_scale_range: tuple[float, float] = (0.88, 1.02),
    limits: dict[str, tuple[float, float]] | None = None,
    clip: dict[str, tuple[float, float]] | None = None,
):
    entity = _StubEntity(num_envs, JOINTS, HOME)
    env = SimpleNamespace(num_envs=num_envs, device="cpu", scene={"robot": entity})
    cfg = HardwareAlignedJointPositionActionCfg(
        entity_name="robot",
        actuator_names=tuple(JOINTS),
        scale=scale,
        use_default_offset=True,
        clip=clip,
        runtime_scale_range=runtime_scale_range,
        joint_target_limits_rad=dict(limits or {}),
    )
    return cfg.build(env), entity, env


def test_hardware_aligned_action_matches_replica_formula_on_pinned_inputs() -> None:
    torch.manual_seed(0)
    limits = {"j_hip": (-0.15, 0.25), "j_ankle": (-0.05, 0.10)}
    action, entity, _ = _make_action(
        num_envs=3,
        scale=0.5,
        runtime_scale_range=(0.88, 1.02),
        limits=limits,
        clip={"j_knee": (-0.45, 0.45)},
    )
    # Initial per-env runtime scales are sampled in range.
    assert ((action.runtime_scale >= 0.88 - 1e-6) & (action.runtime_scale <= 1.02 + 1e-6)).all()
    # Pin the runtime multiplier for exact numeric parity.
    action._runtime_scale[:] = torch.tensor([[0.88], [1.00], [1.02]])
    raw = torch.tensor(
        [
            [1.0, 0.2, -0.8],
            [-0.6, -0.5, 0.9],
            [2.0, 0.0, 0.6],
        ],
        dtype=torch.float32,
    )
    action.process_actions(raw)

    # Replica reference formula, written out independently:
    home = torch.tensor(HOME)
    scaled = home + (0.5 * action._runtime_scale) * raw
    clip_lo = torch.tensor([-1e9, -0.45, -1e9])
    clip_hi = torch.tensor([1e9, 0.45, 1e9])
    clipped = torch.clamp(scaled, min=clip_lo, max=clip_hi)
    lim_lo = torch.tensor([-0.15, -1e9, -0.05])
    lim_hi = torch.tensor([0.25, 1e9, 0.10])
    expected = torch.clamp(clipped, min=lim_lo, max=lim_hi)

    torch.testing.assert_close(action._processed_actions, expected, atol=1e-6, rtol=0)
    # Raw action observation keeps the policy output untouched.
    torch.testing.assert_close(action.raw_action, raw, atol=0, rtol=0)
    # Hard limits hold even for extreme raw actions; clip happens before hardware limits.
    action.process_actions(torch.full((3, 3), 100.0))
    assert float(action._processed_actions[:, 0].max()) <= 0.25 + 1e-6
    assert float(action._processed_actions[:, 1].max()) <= 0.45 + 1e-6
    assert float(action._processed_actions[:, 2].max()) <= 0.10 + 1e-6


def test_hardware_aligned_action_reset_resamples_only_reset_envs() -> None:
    torch.manual_seed(1)
    action, _, _ = _make_action(num_envs=6, runtime_scale_range=(0.88, 1.02))
    before = action.runtime_scale.clone()
    action.reset(torch.tensor([0, 2]))
    torch.testing.assert_close(action.runtime_scale[1], before[1])
    torch.testing.assert_close(action.runtime_scale[3:], before[3:])
    assert bool((action.runtime_scale[[0, 2]] >= 0.88 - 1e-6).all())
    assert bool((action.runtime_scale[[0, 2]] <= 1.02 + 1e-6).all())
    # Identity range pins the multiplier.
    identity, _, _ = _make_action(num_envs=2, runtime_scale_range=(1.0, 1.0))
    torch.testing.assert_close(identity.runtime_scale, torch.ones(2, 1))


def test_hardware_aligned_action_rejects_invalid_config() -> None:
    with pytest.raises(ValueError):
        _make_action(runtime_scale_range=(0.0, 1.0))
    with pytest.raises(ValueError):
        _make_action(runtime_scale_range=(1.1, 1.0))
    with pytest.raises(ValueError):
        _make_action(limits={"missing_joint": (-1.0, 1.0)})
    with pytest.raises(ValueError):
        _make_action(limits={"j_hip": (1.0, -1.0)})


def test_action_over_limit_penalty_matches_replica_formula_on_pinned_inputs() -> None:
    torch.manual_seed(0)
    limits = {"j_hip": (-0.15, 0.25)}
    action, entity, _ = _make_action(num_envs=3, scale=1.0, runtime_scale_range=(0.88, 1.02), limits=limits)
    action._runtime_scale[:] = torch.tensor([[0.88], [1.0], [1.02]])
    mjcf = torch.tensor(
        [
            [-0.20, 0.30],  # tighter than hardware a little on high side
            [-0.50, 0.50],  # wider than hardware on both sides
            [-0.20, 0.30],
        ]
    )
    entity.data.joint_pos_limits = mjcf.unsqueeze(0).repeat(3, 1, 1)
    env = SimpleNamespace(
        scene={"robot": entity},
        action_manager=SimpleNamespace(get_term=lambda name: action),
    )

    overshoot = 0.15
    home = torch.tensor(HOME).repeat(3, 1)
    desired = home.clone()
    # env 0: j_hip raw target 0.25 + 0.15 + 0.05 (hw hi 0.25 is tighter than mjcf 0.30) -> 0.05
    desired[0, 0] = 0.25 + overshoot + 0.05
    # env 1: j_knee target -0.50 - 0.15 - 0.20 (mjcf lo -0.50, no hardware limit) -> 0.20
    desired[1, 1] = -0.50 - overshoot - 0.20
    # env 2: j_ankle within its mjcf [-0.20, 0.30] -> 0, j_hip -0.15-0.15-0.10 (hw lo -0.15) -> 0.10
    desired[2, 0] = -0.15 - overshoot - 0.10
    raw = desired - home
    action.process_actions(raw)

    hw = action_over_limit_penalty(env, action_name="act", overshoot=overshoot, use_hardware_limits=True)
    torch.testing.assert_close(hw, torch.tensor([0.05, 0.20, 0.10]), atol=1e-6, rtol=0)

    # MJCF-only (use_hardware_limits=False): env 0 uses mjcf hi 0.30 -> 0.0;
    # env 2 uses mjcf lo -0.20 -> -0.35 vs target -0.40 -> 0.05.
    mjcf_only = action_over_limit_penalty(env, action_name="act", overshoot=overshoot)
    torch.testing.assert_close(mjcf_only, torch.tensor([0.0, 0.20, 0.05]), atol=1e-6, rtol=0)

    # Replica reads raw_action * base scale + offset: runtime_scale must not change the penalty.
    action._runtime_scale[:] = 1.0
    unchanged = action_over_limit_penalty(env, action_name="act", overshoot=overshoot, use_hardware_limits=True)
    torch.testing.assert_close(unchanged, hw, atol=0, rtol=0)

    # Private-attribute fallback matches the public properties.
    private_term = SimpleNamespace(
        raw_action=action.raw_action,
        _scale=action.scale,
        _offset=action.offset,
        _target_ids=action.target_ids,
        _target_limit_low=action._target_limit_low,
        _target_limit_high=action._target_limit_high,
    )
    env_private = SimpleNamespace(
        scene={"robot": entity},
        action_manager=SimpleNamespace(get_term=lambda name: private_term),
    )
    private = action_over_limit_penalty(env_private, action_name="act", overshoot=overshoot, use_hardware_limits=True)
    torch.testing.assert_close(private, hw, atol=0, rtol=0)


def test_action_over_limit_uses_base_scale_not_runtime_scale() -> None:
    action, entity, _ = _make_action(num_envs=1, scale=0.5, runtime_scale_range=(0.88, 1.02))
    action._runtime_scale[:] = 0.88
    mjcf = torch.tensor([[-0.2, 0.2]] * 3).unsqueeze(0)
    entity.data.joint_pos_limits = mjcf
    env = SimpleNamespace(
        scene={"robot": entity},
        action_manager=SimpleNamespace(get_term=lambda name: action),
    )
    # raw = 1.0, base scale 0.5, home j_hip 0.1 -> target 0.6; hi 0.2 + 0.1 overshoot = 0.3 -> 0.3.
    action.process_actions(torch.ones(1, 3))
    penalty = action_over_limit_penalty(env, action_name="act", overshoot=0.1)
    # j_hip: 0.1 + 0.5 - (0.2 + 0.1) = 0.3; j_knee: -0.2 + 0.5 = 0.3 <= 0.3; j_ankle: 0.3 + 0.5 - 0.3 = 0.5.
    torch.testing.assert_close(penalty, torch.tensor([0.8]), atol=1e-6, rtol=0)


def test_event_param_curriculum_applies_kp_and_friction_stages() -> None:
    term_cfg = SimpleNamespace(
        func=object(),
        params={"kp_scale_range": (0.9, 1.05), "friction_scale_range": (0.9, 1.2)},
    )
    env = SimpleNamespace(
        device="cpu",
        common_step_counter=0,
        event_manager=SimpleNamespace(get_term_cfg=lambda name: term_cfg),
    )
    for parameter in ("kp_scale_range", "friction_scale_range"):
        spec = parse_event_param_curriculum(
            {
                "target_event": "motor_dr",
                "parameter": parameter,
                "interpolation": "step",
                "stages": [
                    {"iteration": 0, "value": [0.90, 1.05]},
                    {"iteration": 1500, "value": [0.75, 1.10]},
                    {"iteration": 3500, "value": [0.58, 1.10]},
                ],
            },
            events=[
                {"name": "motor_dr", "component_type": "actuator_dynamics_randomize", "params": {}},
            ],
            steps_per_iteration=24,
            field_name="curriculum.kp",
        )
        cfg = SimpleNamespace(
            params={
                "target_event": "motor_dr",
                "parameter": parameter,
                "interpolation": spec.interpolation,
                "stages": spec.stages,
                "mode_names": spec.mode_names,
                "boundary": spec.boundary,
            }
        )
        env.common_step_counter = 0
        curriculum = event_param_curriculum(cfg, env)
        assert term_cfg.params[parameter] == (0.90, 1.05)
        env.common_step_counter = 1500 * 24 - 1
        curriculum(env, None, **cfg.params)
        assert term_cfg.params[parameter] == (0.90, 1.05)
        env.common_step_counter = 1500 * 24
        logged = curriculum(env, None, **cfg.params)
        assert term_cfg.params[parameter] == (0.75, 1.10)
        assert logged == pytest.approx(0.75)
        env.common_step_counter = 10_000 * 24
        curriculum(env, None, **cfg.params)
        assert term_cfg.params[parameter] == (0.58, 1.10)


def test_export_action_transform_manifest_records_effective_values() -> None:
    action, _, _ = _make_action(
        num_envs=1,
        runtime_scale_range=(1.0, 1.0),
        limits={"j_hip": (-0.15, 0.25), "j_ankle": (-0.05, 0.10)},
    )
    manager = SimpleNamespace(active_terms=["joint_pos"], get_term=lambda name: action)
    runtime, limits = _action_transform_manifest(manager)
    assert runtime == {"joint_pos": [1.0, 1.0]}
    assert limits["joint_pos"]["j_hip"] == pytest.approx([-0.15, 0.25])
    assert limits["joint_pos"]["j_ankle"] == pytest.approx([-0.05, 0.10])

    plain_cfg = SimpleNamespace(clip=None)
    plain = SimpleNamespace(cfg=plain_cfg, target_names=JOINTS)
    plain_manager = SimpleNamespace(active_terms=["joint_pos"], get_term=lambda name: plain)
    assert _action_transform_manifest(plain_manager) == ({}, {})


def _build_cfg(tmp_path, task, *, actuator_kind="position"):
    from test_translate_env_cfg_gpu import _floating_robot_mjcf, _smoke_spec

    from orbit_engine_mjlab.translate import build_env_cfg

    tmp_path = tmp_path.mkdir(parents=True, exist_ok=True) or tmp_path
    spec = _smoke_spec(tmp_path, task, mjcf_xml=_floating_robot_mjcf(actuator_kind=actuator_kind))
    return build_env_cfg(spec)


def test_translate_hardware_action_reward_and_nominal_pinning(tmp_path) -> None:
    from test_translate_env_cfg_gpu import _full_floating_task_revision

    from orbit_engine_mjlab.dr_params import nominal_evaluation_task
    from orbit_engine_mjlab.smoke_spec import SpecRejected

    task = _full_floating_task_revision(action_type="joint_position")
    action_params = task["actions"][0]["params"]
    assert type(_build_cfg(tmp_path / "plain", task).actions["act"]).__name__ == "JointPositionActionCfg"

    action_params.update(
        {"scale": 1.0, "runtime_scale_range": [0.88, 1.02], "joint_target_limits": {"hip": [-0.5, 0.5]}}
    )
    task["rewards"].append(
        {
            "name": "over",
            "component_type": "action_over_limit",
            "params": {"action_name": "act", "overshoot": 0.15, "use_hardware_limits": True},
            "weight": -0.5,
        }
    )
    cfg = _build_cfg(tmp_path / "hw", task)
    action_cfg = cfg.actions["act"]
    assert isinstance(action_cfg, HardwareAlignedJointPositionActionCfg)
    assert action_cfg.runtime_scale_range == (0.88, 1.02)
    assert action_cfg.joint_target_limits_rad == {"hip": (-0.5, 0.5)}
    reward = cfg.rewards["over"]
    from orbit_engine_mjlab.action_terms import action_over_limit_penalty

    assert reward.func is action_over_limit_penalty
    assert reward.weight == pytest.approx(-0.5)
    assert reward.params == {"action_name": "act", "overshoot": 0.15, "use_hardware_limits": True}

    # Evaluation/export pin runtime scaling to 1.0 and keep hardware target limits.
    nominal_cfg = _build_cfg(tmp_path / "nominal", nominal_evaluation_task(task))
    assert nominal_cfg.actions["act"].runtime_scale_range == (1.0, 1.0)
    assert nominal_cfg.actions["act"].joint_target_limits_rad == {"hip": (-0.5, 0.5)}

    # Hardware-limit penalty requires the action to declare limits.
    bad_task = _full_floating_task_revision(action_type="joint_position")
    bad_task["rewards"].append(
        {
            "name": "over",
            "component_type": "action_over_limit",
            "params": {"action_name": "act", "use_hardware_limits": True},
            "weight": -0.5,
        }
    )
    with pytest.raises(SpecRejected):
        _build_cfg(tmp_path / "bad_reward", bad_task)

    # action_scale_randomize cannot double-drive an action with runtime_scale_range.
    conflict = _full_floating_task_revision(action_type="joint_position")
    conflict["actions"][0]["params"]["runtime_scale_range"] = [0.88, 1.02]
    conflict["events"].append(
        {
            "name": "asr",
            "component_type": "action_scale_randomize",
            "params": {"action_name": "act", "scale_range": [0.9, 1.0]},
        }
    )
    with pytest.raises(SpecRejected):
        _build_cfg(tmp_path / "conflict", conflict)


def test_translate_dr_scale_range_curriculum_targets_randomization_event(tmp_path) -> None:
    from test_actuator_dynamics_gpu import _servo_model
    from test_translate_env_cfg_gpu import _full_floating_task_revision

    task = _full_floating_task_revision(action_type="joint_position")
    task["scene"]["actuator_models"] = [_servo_model()]
    task["randomization"] = [
        {
            "name": "motor_dr",
            "component_type": "actuator_dynamics_randomize",
            "params": {"kp_scale_range": [0.90, 1.05], "friction_scale_range": [0.90, 1.20]},
        }
    ]
    task["curriculum"] = [
        {
            "name": "kp_cur",
            "component_type": "event_param_curriculum",
            "params": {
                "target_event": "motor_dr",
                "parameter": "kp_scale_range",
                "interpolation": "step",
                "stages": [{"iteration": 0, "value": [0.90, 1.05]}, {"iteration": 1500, "value": [0.75, 1.10]}],
            },
        },
        {
            "name": "fric_cur",
            "component_type": "event_param_curriculum",
            "params": {
                "target_event": "motor_dr",
                "parameter": "friction_scale_range",
                "interpolation": "step",
                "stages": [{"iteration": 0, "value": [0.90, 1.20]}, {"iteration": 1500, "value": [0.85, 1.70]}],
            },
        },
    ]
    cfg = _build_cfg(tmp_path, task)
    from orbit_engine_mjlab.mdp_terms import event_param_curriculum as curriculum_term

    assert cfg.curriculum["kp_cur"].func is curriculum_term
    assert cfg.curriculum["kp_cur"].params["stages"][1].value == (0.75, 1.10)
    assert cfg.curriculum["kp_cur"].params["stages"][1].step == 1500 * 24
    assert cfg.curriculum["fric_cur"].params["stages"][1].value == (0.85, 1.70)
    assert cfg.curriculum["fric_cur"].params["stages"][1].step == 1500 * 24
    assert not cfg.curriculum["kp_cur"].params["stages"][0].value == cfg.curriculum["kp_cur"].params["stages"][1].value
