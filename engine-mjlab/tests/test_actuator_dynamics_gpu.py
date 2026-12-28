"""WSL2 + CUDA tests for configurable physical actuator dynamics pipeline (PET-149).

Covers:
- AC2: Fixed delay_steps=3 step response + subset environment reset isolation
- AC3: Voltage / voltage-sag / low kp_scale monotonic torque & velocity attenuation,
       torque-speed curve saturation, and per-env actuator_dynamics_randomize DR
- AC4: PPO training smoke + ONNX export (max_abs_error < 1e-5) + EvaluationProtocol
       nominal vs stress-scene (low voltage / low kp_scale) override evaluation
- AC5: Orthogonal pre-dynamics stage hook (reserved for PET-147 backlash)
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any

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
FIXTURE_ARM = (
    Path(__file__).resolve().parents[2]
    / "backend"
    / "tests"
    / "fixtures"
    / "mjcf"
    / "arm"
    / "robot.xml"
)


def _servo_model(
    *,
    name: str = "leg_servos",
    target_names_expr: list[str] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": name,
        "target_names_expr": target_names_expr or ["hip", "knee"],
        "kind": "parametric_servo",
        "stiffness": 25.0,
        "damping": 0.5,
        "effort_limit": 10.0,
        "velocity_limit": 12.0,
        "nominal_voltage": 12.0,
        "operating_voltage": 12.0,
        "voltage_sag_resistance": 0.0,
        "back_emf_gain": 0.2,
        "friction_viscous": 0.02,
        "friction_coulomb": 0.05,
        "delay_steps": 0,
    }
    base.update(overrides)
    return base


def _build_floating_env(
    tmp_path: Path,
    *,
    actuator_models: list[dict[str, Any]],
    randomization: list[dict[str, Any]] | None = None,
    num_envs: int = 4,
    joint_positions: dict[str, float] | None = None,
    action_names: list[str] | None = None,
):
    pytest.importorskip("mjlab")
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _full_floating_task_revision(action_type="joint_position")
    if action_names is not None:
        task["actions"][0]["params"]["actuator_names"] = list(action_names)
    task["scene"]["actuator_models"] = actuator_models
    if joint_positions is not None:
        task["scene"]["robot_init"]["joint_positions"] = dict(joint_positions)
    task["events"] = [e for e in task["events"] if e["component_type"] != "reset_joints"]
    if randomization is not None:
        task["randomization"] = list(randomization)
    spec = _smoke_spec(
        tmp_path,
        task,
        mjcf_xml=_floating_robot_mjcf(actuator_kind="position"),
        num_envs=num_envs,
    )
    cfg = build_env_cfg(spec)
    return ManagerBasedRlEnv(cfg, device=DEVICE)


def test_ac2_delay_queue_step_response_and_subset_reset(tmp_path: Path) -> None:
    """AC2: delay_steps=3 holds initial target for steps 0..2 and responds at step 3;
    resetting a subset of envs resets ONLY that subset's delay buffer."""
    # Use xml actuator with delay_steps=3 so ctrl directly reflects the delayed position target.
    env = _build_floating_env(
        tmp_path,
        actuator_models=[
            {
                "name": "delayed_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "delay_steps": 3,
            }
        ],
        num_envs=4,
    )
    try:
        env.reset()
        step_action = torch.ones((4, 2), device=DEVICE)  # scale=0.5 -> position target = 0.5
        ctrl_history: list[torch.Tensor] = []
        for _ in range(5):
            env.step(step_action)
            ctrl_history.append(env.sim.data.ctrl[:, :2].detach().clone())

        # Steps 0, 1, 2 must hold initial target (0.0); step 3 and 4 must respond with 0.5.
        for step_idx in (0, 1, 2):
            assert torch.allclose(ctrl_history[step_idx], torch.zeros((4, 2), device=DEVICE), atol=1e-6), (
                f"step {step_idx} should still hold initial target 0.0, got {ctrl_history[step_idx]}"
            )
        for step_idx in (3, 4):
            assert torch.allclose(ctrl_history[step_idx], torch.full((4, 2), 0.5, device=DEVICE), atol=1e-6), (
                f"step {step_idx} should respond with 0.5, got {ctrl_history[step_idx]}"
            )

        # Now apply a new step (action = -2.0 -> target = -1.0) for 2 steps, then reset ONLY envs [0, 1].
        # After 2 steps of -1.0, FIFO has [-1.0, -1.0, 0.5] for all envs.
        neg_action = -2.0 * torch.ones((4, 2), device=DEVICE)
        env.step(neg_action)
        env.step(neg_action)

        # Subset reset of envs [0, 1] only!
        env.reset(env_ids=torch.tensor([0, 1], device=DEVICE))

        # Next step: envs [0, 1] were reset -> must emit initial target 0.0;
        # envs [2, 3] were NOT reset -> must emit 0.5 (from 3 steps ago), and on the step after that -1.0!
        env.step(neg_action)
        ctrl_after_subset_1 = env.sim.data.ctrl[:, :2].detach().clone()
        assert torch.allclose(ctrl_after_subset_1[:2], torch.zeros((2, 2), device=DEVICE), atol=1e-6)
        assert torch.allclose(ctrl_after_subset_1[2:], torch.full((2, 2), 0.5, device=DEVICE), atol=1e-6)

        env.step(neg_action)
        ctrl_after_subset_2 = env.sim.data.ctrl[:, :2].detach().clone()
        assert torch.allclose(ctrl_after_subset_2[:2], torch.zeros((2, 2), device=DEVICE), atol=1e-6)
        assert torch.allclose(ctrl_after_subset_2[2:], torch.full((2, 2), -1.0, device=DEVICE), atol=1e-6)
    finally:
        env.close()


def test_ac3_voltage_sag_kp_scale_monotonic_attenuation_and_dr(tmp_path: Path) -> None:
    """AC3: Lower voltage / voltage sag / lower kp_scale monotonically reduce torque & peak velocity;
    actuator_dynamics_randomize samples independent per-env values strictly inside configured ranges."""
    from orbit_engine_mjlab.actuators import DelayedActuatorWrapper, ParametricServoActuator

    def _run_step_profile(subdir: str, **model_overrides: Any) -> tuple[float, float]:
        run_dir = tmp_path / subdir
        run_dir.mkdir(parents=True, exist_ok=True)
        env = _build_floating_env(
            run_dir,
            actuator_models=[_servo_model(**model_overrides)],
            num_envs=4,
        )
        try:
            env.reset()
            action = torch.full((4, 2), 2.0, device=DEVICE)  # target = 1.0 rad
            peak_torque = 0.0
            peak_vel = 0.0
            for _ in range(10):
                obs, rew, _, _, _ = env.step(action)
                assert torch.isfinite(obs["actor"]).all()
                assert torch.isfinite(rew).all()
                ctrl = env.sim.data.ctrl[:, :2]
                vel = env.scene["robot"].data.joint_vel[:, :2]
                assert torch.isfinite(ctrl).all() and torch.isfinite(vel).all()
                peak_torque = max(peak_torque, float(ctrl.abs().max().item()))
                peak_vel = max(peak_vel, float(vel.abs().max().item()))
            return peak_torque, peak_vel
        finally:
            env.close()

    tau_nom, vel_nom = _run_step_profile("nom", operating_voltage=12.0, voltage_sag_resistance=0.0, kp_scale=1.0)
    tau_low_v, vel_low_v = _run_step_profile("low_v", operating_voltage=6.0, voltage_sag_resistance=0.0, kp_scale=1.0)
    tau_sag, _ = _run_step_profile("sag", operating_voltage=12.0, voltage_sag_resistance=0.6, kp_scale=1.0)
    tau_low_kp, _ = _run_step_profile("low_kp", operating_voltage=12.0, voltage_sag_resistance=0.0, kp_scale=0.25)

    assert tau_low_v < tau_nom, f"expected lower torque at 6V ({tau_low_v}) < 12V ({tau_nom})"
    assert vel_low_v < vel_nom, f"expected lower peak velocity at 6V ({vel_low_v}) < 12V ({vel_nom})"
    assert tau_sag < tau_nom, f"expected voltage sag torque ({tau_sag}) < nominal ({tau_nom})"
    assert tau_low_kp < tau_nom, f"expected low kp_scale torque ({tau_low_kp}) < nominal ({tau_nom})"

    # Also verify piecewise torque_speed_curve works cleanly on CUDA.
    tau_curve, vel_curve = _run_step_profile(
        "curve",
        torque_speed_curve=[[0.0, 4.0], [3.0, 2.0], [6.0, 0.0]],
        velocity_limit=None,
    )
    assert 0.0 < tau_curve <= 4.0 + 1e-4
    assert vel_curve > 0.0

    # Verify actuator_dynamics_randomize produces per-env independent values inside ranges.
    dr_dir = tmp_path / "dr"
    dr_dir.mkdir(parents=True, exist_ok=True)
    dr_env = _build_floating_env(
        dr_dir,
        actuator_models=[_servo_model(delay_steps=0)],
        randomization=[
            {
                "name": "servo_dr",
                "component_type": "actuator_dynamics_randomize",
                "params": {
                    "actuator_model_name": "leg_servos",
                    "kp_scale_range": [0.7, 1.3],
                    "kd_scale_range": [0.5, 1.5],
                    "voltage_range": [9.0, 12.6],
                    "friction_scale_range": [0.5, 2.0],
                    "delay_steps_range": [1, 5],
                },
            }
        ],
        num_envs=16,
    )
    try:
        dr_env.reset()
        wrapper = dr_env.scene["robot"].actuators[0]
        assert isinstance(wrapper, DelayedActuatorWrapper)
        inner = wrapper.inner_actuator
        assert isinstance(inner, ParametricServoActuator)
        assert wrapper.delay_stage is not None

        assert (inner.kp_scale >= 0.7 - 1e-6).all() and (inner.kp_scale <= 1.3 + 1e-6).all()
        assert (inner.kd_scale >= 0.5 - 1e-6).all() and (inner.kd_scale <= 1.5 + 1e-6).all()
        assert (inner.voltage >= 9.0 - 1e-6).all() and (inner.voltage <= 12.6 + 1e-6).all()
        assert (inner.friction_scale >= 0.5 - 1e-6).all() and (inner.friction_scale <= 2.0 + 1e-6).all()
        lags = wrapper.delay_stage.delay_steps
        assert (lags >= 1).all() and (lags <= 5).all()

        # Verify independent variation across environments.
        assert torch.unique(inner.kp_scale[:, 0]).numel() > 1
        assert torch.unique(inner.voltage[:, 0]).numel() > 1
        assert torch.unique(lags).numel() > 1
    finally:
        dr_env.close()


def test_ac4_ppo_smoke_onnx_export_and_protocol_stress_eval(tmp_path: Path) -> None:
    """AC4: Generic multi-body MJCF with parametric_servo + delay + DR completes PPO smoke,
    ONNX export (<1e-5), and nominal vs low-voltage/low-kp_scale EvaluationProtocol override eval."""
    os.environ["MUJOCO_GL"] = "egl"

    from orbit_engine_mjlab.evaluate import _load_eval_as_smoke, run_evaluation
    from orbit_engine_mjlab.export_policy import _load_export_as_smoke, run_export
    from orbit_engine_mjlab.ppo import run_ppo
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "arm.xml"
    shutil.copy2(FIXTURE_ARM, mjcf)

    def _arm_task(
        *,
        operating_voltage: float = 12.0,
        kp_scale: float = 1.0,
        delay_steps: int = 2,
        include_dr: bool = True,
    ) -> dict[str, Any]:
        return {
            "id": "trev_act_ac4",
            "task_id": "tsk_act_ac4",
            "revision_number": 1,
            "control_dt": 0.02,
            "decimation": 4,
            "content_sha256": "a" * 64,
            "scene": {
                "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
                "robot_init": {
                    "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                    "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                    "joint_positions": {},
                },
                "obstacles": [],
                "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
                "reset": {"fall_height": -0.5, "max_episode_steps": 32},
                "actuator_models": [
                    {
                        "name": "arm_servos",
                        "target_names_expr": ["shoulder", "elbow"],
                        "kind": "parametric_servo",
                        "stiffness": 20.0,
                        "damping": 0.8,
                        "effort_limit": 8.0,
                        "velocity_limit": 10.0,
                        "nominal_voltage": 12.0,
                        "operating_voltage": operating_voltage,
                        "voltage_sag_resistance": 0.2,
                        "back_emf_gain": 0.15,
                        "friction_viscous": 0.03,
                        "friction_coulomb": 0.05,
                        "kp_scale": kp_scale,
                        "delay_steps": delay_steps,
                    }
                ],
            },
            "role_binding": {
                "base_body": "base",
                "controlled_joints": ["shoulder", "elbow"],
                "actuators": ["shoulder_motor", "elbow_motor"],
                "contact_bodies": [],
                "pose_sensors": [],
                "target_sites": [],
            },
            "commands": [],
            "observations": [
                {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}, "weight": 1.0},
                {"name": "dq", "component_type": "joint_vel", "params": {"joint_names": ["shoulder", "elbow"]}, "weight": 1.0},
            ],
            "actions": [
                {
                    "name": "a",
                    "component_type": "joint_position",
                    "params": {"actuator_names": ["shoulder_motor", "elbow_motor"], "scale": 0.5},
                    "weight": 1.0,
                }
            ],
            "rewards": [
                {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
            ],
            "terminations": [
                {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 32}, "weight": 1.0}
            ],
            "events": [],
            "randomization": (
                [
                    {
                        "name": "servo_dr",
                        "component_type": "actuator_dynamics_randomize",
                        "params": {
                            "actuator_model_name": "arm_servos",
                            "kp_scale_range": [0.8, 1.2],
                            "voltage_range": [10.0, 12.6],
                            "delay_steps_range": [1, 3],
                        },
                    }
                ]
                if include_dr
                else []
            ),
            "curriculum": [],
        }

    # 1. PPO smoke training
    train_out = artifacts / "train"
    train_out.mkdir()
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=mjcf.resolve(),
        task_revision=_arm_task(include_dr=True),
        num_envs=8,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=train_out.resolve(),
        plugin_hashes={},
        raw={},
    )
    train_result = run_ppo(
        env_cfg=build_env_cfg(smoke),
        max_iterations=1,
        seed=0,
        output_dir=train_out,
        resume_checkpoint=None,
        device=DEVICE,
    )
    assert train_result["finite"] is True
    checkpoint = Path(train_result["checkpoint_path"])
    assert checkpoint.is_file()

    # 2. ONNX export parity (< 1e-5)
    export_out = artifacts / "export"
    export_out.mkdir()
    ckpt_export = export_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_export)
    export_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": _arm_task(include_dr=False),
        "checkpoint_path": str(ckpt_export.resolve()),
        "checkpoint_id": "ckpt_act_ac4",
        "checkpoint_sha256": "b" * 64,
        "model_revision_id": "mrev_act_ac4",
        "export_id": "xprt_act_ac4",
        "output_dir": str(export_out.resolve()),
        "device": DEVICE,
        "num_envs": 1,
        "max_iterations": 1,
        "seed": 0,
    }
    export_spec_path = export_out / "export_spec.json"
    export_spec_path.write_text(json.dumps(export_spec, indent=2) + "\n", encoding="utf-8")
    smoke_export, raw_export = _load_export_as_smoke(export_spec_path)
    export_result = run_export(smoke=smoke_export, raw=raw_export, output_dir=export_out)
    assert export_result["ok"] is True
    assert float(export_result["max_abs_error"]) < 1e-5

    # 3. EvaluationProtocol scene override: nominal vs low-voltage / low-kp_scale stress scene
    eval_results: dict[str, dict[str, Any]] = {}
    for label, task_rev in (
        ("nominal", _arm_task(operating_voltage=12.0, kp_scale=1.0, delay_steps=2, include_dr=False)),
        ("stress_low_v_kp", _arm_task(operating_voltage=6.5, kp_scale=0.5, delay_steps=4, include_dr=False)),
    ):
        eval_out = artifacts / f"eval_{label}"
        eval_out.mkdir()
        ckpt_local = eval_out / "checkpoint.pt"
        shutil.copy2(checkpoint, ckpt_local)
        eval_spec = {
            "workspace_root": str(workspace.resolve()),
            "compiled_mjcf_path": str(mjcf.resolve()),
            "task_revision": task_rev,
            "checkpoint_path": str(ckpt_local.resolve()),
            "output_dir": str(eval_out.resolve()),
            "num_episodes": 1,
            "seed": 0,
            "max_steps": 16,
            "device": DEVICE,
            "mujoco_gl": "egl",
            "num_envs": 1,
            "max_iterations": 1,
        }
        eval_spec_path = eval_out / "eval_spec.json"
        eval_spec_path.write_text(json.dumps(eval_spec, indent=2) + "\n", encoding="utf-8")
        smoke_eval, raw_eval = _load_eval_as_smoke(eval_spec_path)
        res = run_evaluation(smoke=smoke_eval, raw=raw_eval, output_dir=eval_out)
        assert res["ok"] is True
        assert (eval_out / "trajectory.npz").is_file()
        eval_results[label] = res

    assert set(eval_results.keys()) == {"nominal", "stress_low_v_kp"}


def test_ac5_orthogonal_pre_dynamics_stage_hook_runs_after_delay(tmp_path: Path) -> None:
    """AC5: Custom pre-dynamics stage (e.g. future PET-147 backlash) composes cleanly
    after CommandDelayStage and before electromechanical torque computation."""
    from mjlab.actuator.actuator import ActuatorCmd
    from orbit_engine_mjlab.actuators import ActuatorPipelineStage, DelayedActuatorWrapper

    class _OffsetStage(ActuatorPipelineStage):
        def __init__(self, offset: float) -> None:
            self._offset = offset
            self.calls = 0

        def initialize(self, num_envs: int, num_targets: int, device: str, default_target: torch.Tensor) -> None:
            del num_envs, num_targets, device, default_target

        def apply(self, cmd: ActuatorCmd) -> ActuatorCmd:
            self.calls += 1
            return dataclasses.replace(cmd, position_target=cmd.position_target + self._offset)

    env = _build_floating_env(
        tmp_path,
        actuator_models=[
            {
                "name": "hook_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "delay_steps": 2,
            }
        ],
        num_envs=2,
    )
    try:
        wrapper = env.scene["robot"].actuators[0]
        assert isinstance(wrapper, DelayedActuatorWrapper)
        stage = _OffsetStage(offset=0.25)
        wrapper.insert_pre_dynamics_stage(stage)
        assert len(wrapper.pre_dynamics_stages) == 1

        env.reset()
        action = torch.ones((2, 2), device=DEVICE)  # target = 0.5
        # Step 0 & 1: delayed target is 0.0 -> stage adds 0.25 -> ctrl = 0.25.
        env.step(action)
        assert torch.allclose(env.sim.data.ctrl[:, :2], torch.full((2, 2), 0.25, device=DEVICE), atol=1e-6)
        env.step(action)
        assert torch.allclose(env.sim.data.ctrl[:, :2], torch.full((2, 2), 0.25, device=DEVICE), atol=1e-6)
        # Step 2: delayed target is 0.5 -> stage adds 0.25 -> ctrl = 0.75.
        env.step(action)
        assert torch.allclose(env.sim.data.ctrl[:, :2], torch.full((2, 2), 0.75, device=DEVICE), atol=1e-6)
        assert stage.calls > 0
    finally:
        env.close()


def test_ac2_backlash_zero_gap_matches_no_backlash_and_hysteresis_dead_travel(tmp_path: Path) -> None:
    """AC2: half_gap_rad=0 is numerically identical to no backlash; half_gap>0 produces
    deterministic dead travel on reversal and transmits once the command moves past the gap."""
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    def _xml_env(subdir: str, backlash: dict[str, Any] | None) -> Any:
        run_dir = tmp_path / subdir
        run_dir.mkdir(parents=True, exist_ok=True)
        model: dict[str, Any] = {
            "name": "leg_xml",
            "target_names_expr": ["hip", "knee"],
            "kind": "xml",
        }
        if backlash is not None:
            model["backlash"] = backlash
        return _build_floating_env(run_dir, actuator_models=[model], num_envs=4)

    actions = [
        torch.full((4, 2), 1.0, device=DEVICE),   # target 0.50
        torch.full((4, 2), 1.0, device=DEVICE),   # target 0.50 (hold)
        torch.full((4, 2), 0.7, device=DEVICE),   # target 0.35 (reverse inside gap)
        torch.full((4, 2), 0.62, device=DEVICE),  # target 0.31 (still inside gap)
        torch.full((4, 2), 0.5, device=DEVICE),   # target 0.25 (past gap -> transmits)
        torch.full((4, 2), 0.0, device=DEVICE),   # target 0.00 (past gap -> transmits)
    ]

    env_none = _xml_env("none", None)
    env_zero = _xml_env("zero", {"half_gap_rad": 0.0})
    env_hyst = _xml_env("hyst", {"half_gap_rad": 0.1})
    try:
        for env in (env_none, env_zero, env_hyst):
            env.reset()
        for idx, action in enumerate(actions):
            obs_n, _, _, _, _ = env_none.step(action)
            obs_z, _, _, _, _ = env_zero.step(action)
            obs_h, _, _, _, _ = env_hyst.step(action)
            assert torch.isfinite(obs_n["actor"]).all()
            assert torch.isfinite(obs_z["actor"]).all()
            assert torch.isfinite(obs_h["actor"]).all()
            ctrl_n = env_none.sim.data.ctrl[:, :2]
            ctrl_z = env_zero.sim.data.ctrl[:, :2]
            ctrl_h = env_hyst.sim.data.ctrl[:, :2]
            assert torch.allclose(ctrl_z, ctrl_n, atol=1e-6, rtol=0.0), (
                f"step {idx}: zero-gap backlash diverged from no-backlash: {ctrl_z} vs {ctrl_n}"
            )
            expected = torch.full((4, 2), [0.4, 0.4, 0.4, 0.4, 0.35, 0.1][idx], device=DEVICE)
            assert torch.allclose(ctrl_h, expected, atol=1e-6), (
                f"step {idx}: expected hysteretic ctrl {expected}, got {ctrl_h}"
            )

        wrapper = env_hyst.scene["robot"].actuators[0]
        assert isinstance(wrapper, DelayedActuatorWrapper)
        stage = wrapper.backlash_stage
        assert isinstance(stage, BacklashStage)
        assert stage.offset.shape == (4, 2)
        assert stage.half_gap.shape == (4, 2)
        assert torch.isfinite(stage.offset).all() and torch.isfinite(stage.half_gap).all()
        assert (stage.offset.abs() <= stage.half_gap + 1e-6).all()

        # Subset reset: only envs [0, 1] reset their hysteresis state.
        before = stage.offset.detach().clone()
        assert torch.allclose(before, torch.full((4, 2), 0.1, device=DEVICE), atol=1e-6)
        env_hyst.reset(env_ids=torch.tensor([0, 1], device=DEVICE))
        assert torch.allclose(stage.offset[:2], torch.zeros((2, 2), device=DEVICE), atol=1e-7)
        assert torch.allclose(stage.offset[2:], before[2:], atol=0.0)

        # Reset envs are back at default target 0 -> output 0; untouched envs keep hysteresis output 0.1.
        action_zero = torch.zeros((4, 2), device=DEVICE)
        env_hyst.step(action_zero)
        ctrl_after = env_hyst.sim.data.ctrl[:, :2]
        assert torch.allclose(ctrl_after[:2], torch.zeros((2, 2), device=DEVICE), atol=1e-6)
        assert torch.allclose(ctrl_after[2:], torch.full((2, 2), 0.1, device=DEVICE), atol=1e-6)
        assert torch.isfinite(stage.offset).all() and torch.isfinite(stage.half_gap).all()
    finally:
        for env in (env_none, env_zero, env_hyst):
            env.close()


def _play_reference(inputs: list[float], half_gap: float) -> list[float]:
    """Scalar play operator y = clamp(y_prev, u - h, u + h), starting from rest at 0."""
    last, offset = 0.0, 0.0
    outputs: list[float] = []
    for u in inputs:
        y_prev = last + offset
        offset = min(max(y_prev - u, -half_gap), half_gap)
        outputs.append(u + offset)
        last = u
    return outputs


def test_ac2_backlash_transmits_play_operator_output_for_every_actuator_kind(tmp_path: Path) -> None:
    """For xml, ideal_pd, dc_motor and parametric_servo (delay 2 and delay 0 variants), the
    stage input is the delayed command and the transmitted target reproduces the play operator
    over that input, including dead travel when the command reverses inside the gap."""
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    half_gap = 0.05
    actions = [2.0, 2.0, 2.0, 1.2, 1.2, 0.4, 0.4, 0.0]
    targets = [0.5 * a for a in actions]  # scale 0.5, default joint position 0

    def _model(kind: str, delay: int) -> dict[str, Any]:
        if kind == "xml":
            return {
                "name": "m_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "delay_steps": delay,
                "backlash": {"half_gap_rad": half_gap},
            }
        if kind == "ideal_pd":
            return {
                "name": "m_pd",
                "target_names_expr": ["hip", "knee"],
                "kind": "ideal_pd",
                "stiffness": 25.0,
                "damping": 0.5,
                "effort_limit": 10.0,
                "delay_steps": delay,
                "backlash": {"half_gap_rad": half_gap},
            }
        if kind == "dc_motor":
            return {
                "name": "m_dc",
                "target_names_expr": ["hip", "knee"],
                "kind": "dc_motor",
                "stiffness": 25.0,
                "damping": 0.5,
                "effort_limit": 10.0,
                "saturation_effort": 12.0,
                "velocity_limit": 12.0,
                "delay_steps": delay,
                "backlash": {"half_gap_rad": half_gap},
            }
        return _servo_model(delay_steps=delay, backlash={"half_gap_rad": half_gap})

    configs: list[tuple[str, int]] = [
        ("xml", 2),
        ("ideal_pd", 2),
        ("dc_motor", 2),
        ("parametric_servo", 2),
        ("ideal_pd_d0", 0),
        ("dc_motor_d0", 0),
        ("parametric_servo_d0", 0),
    ]

    for label, delay in configs:
        kind = label.replace("_d0", "")
        model = _model(kind, delay)
        expected_inputs = [0.0] * delay + targets[: len(actions) - delay]
        expected_outputs = _play_reference(expected_inputs, half_gap)
        if delay == 2:
            assert expected_outputs[5] != expected_inputs[5]  # reversal inside the gap
        else:
            assert expected_outputs[2] != expected_inputs[2]
        run_dir = tmp_path / label
        run_dir.mkdir(parents=True, exist_ok=True)
        env = _build_floating_env(run_dir, actuator_models=[model], num_envs=2)
        try:
            env.reset()
            wrapper = env.scene["robot"].actuators[0]
            assert isinstance(wrapper, DelayedActuatorWrapper)
            stage = wrapper.backlash_stage
            assert isinstance(stage, BacklashStage), label

            recorded: list[tuple[float, float]] = []
            original_apply = stage.apply

            def _recording_apply(cmd: Any, _orig: Any = original_apply) -> Any:
                out = _orig(cmd)
                recorded.append((float(cmd.position_target[0, 0]), float(out.position_target[0, 0])))
                return out

            stage.apply = _recording_apply  # type: ignore[method-assign]
            for act in actions:
                env.step(torch.full((2, 2), act, device=DEVICE))

            # decimation=4: one stage application per physics substep.
            assert len(recorded) == 4 * len(actions), label
            per_step = [recorded[4 * idx] for idx in range(len(actions))]
            for idx in range(len(actions)):
                block = recorded[4 * idx : 4 * idx + 4]
                assert all(pair[0] == block[0][0] for pair in block), (label, idx)
            inputs = [pair[0] for pair in per_step]
            outputs = [pair[1] for pair in per_step]
            assert inputs == pytest.approx(expected_inputs, abs=1e-5), label
            assert outputs == pytest.approx(expected_outputs, abs=1e-5), label
            assert all(math.isfinite(value) for value in outputs), label
        finally:
            env.close()


def test_ac2_backlash_half_gap_range_dr_samples_within_bounds_and_varies(tmp_path: Path) -> None:
    """AC2: half_gap_range DR (model config and actuator_dynamics_randomize event) samples
    per-env values within [low, high] that differ across environments."""
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    # Model-level half_gap_range on episode reset.
    model_dir = tmp_path / "model_range"
    model_dir.mkdir()
    env_model = _build_floating_env(
        model_dir,
        actuator_models=[
            {
                "name": "leg_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "backlash": {"half_gap_rad": 0.01, "half_gap_range": [0.01, 0.05]},
            }
        ],
        num_envs=16,
    )
    try:
        env_model.reset()
        wrapper = env_model.scene["robot"].actuators[0]
        assert isinstance(wrapper, DelayedActuatorWrapper)
        stage = wrapper.backlash_stage
        assert isinstance(stage, BacklashStage)
        gaps = stage.half_gap
        assert gaps.shape == (16, 2)
        assert torch.isfinite(gaps).all()
        assert (gaps >= 0.01 - 1e-6).all() and (gaps <= 0.05 + 1e-6).all()
        assert torch.unique(gaps[:, 0]).numel() > 1
        assert torch.unique(gaps[:, 1]).numel() > 1
        assert torch.allclose(stage.offset, torch.zeros((16, 2), device=DEVICE), atol=1e-7)
    finally:
        env_model.close()

    # Event-level half_gap_range via actuator_dynamics_randomize.
    dr_dir = tmp_path / "dr_range"
    dr_dir.mkdir()
    env_dr = _build_floating_env(
        dr_dir,
        actuator_models=[
            {
                "name": "leg_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "backlash": {"half_gap_rad": 0.0},
            }
        ],
        randomization=[
            {
                "name": "backlash_dr",
                "component_type": "actuator_dynamics_randomize",
                "params": {
                    "actuator_model_name": "leg_xml",
                    "half_gap_range": [0.02, 0.06],
                },
            }
        ],
        num_envs=16,
    )
    try:
        env_dr.reset()
        wrapper = env_dr.scene["robot"].actuators[0]
        assert isinstance(wrapper, DelayedActuatorWrapper)
        stage = wrapper.backlash_stage
        assert isinstance(stage, BacklashStage)
        gaps = stage.half_gap
        assert gaps.shape == (16, 2)
        assert torch.isfinite(gaps).all()
        assert (gaps >= 0.02 - 1e-6).all() and (gaps <= 0.06 + 1e-6).all()
        assert torch.unique(gaps[:, 0]).numel() > 1
        assert torch.unique(gaps).numel() > 1
    finally:
        env_dr.close()


def test_ac2_backlash_per_joint_overrides_apply_to_matching_joints(tmp_path: Path) -> None:
    """Optional half_gap_by_joint overrides are resolved per target joint."""
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    run_dir = tmp_path / "per_joint"
    run_dir.mkdir()
    env = _build_floating_env(
        run_dir,
        actuator_models=[
            {
                "name": "leg_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "backlash": {
                    "half_gap_rad": 0.01,
                    "half_gap_by_joint": {"hip": 0.02, "knee": 0.07},
                },
            }
        ],
        num_envs=2,
    )
    try:
        env.reset()
        wrapper = env.scene["robot"].actuators[0]
        assert isinstance(wrapper, DelayedActuatorWrapper)
        stage = wrapper.backlash_stage
        assert isinstance(stage, BacklashStage)
        assert list(wrapper._target_names) == ["hip", "knee"]
        assert torch.allclose(stage.half_gap[:, 0], torch.full((2,), 0.02, device=DEVICE), atol=1e-6)
        assert torch.allclose(stage.half_gap[:, 1], torch.full((2,), 0.07, device=DEVICE), atol=1e-6)
    finally:
        env.close()


def _arm_backlash_task(
    *,
    backlash: dict[str, Any] | None,
    delay_steps: int = 2,
    operating_voltage: float = 12.0,
    kp_scale: float = 1.0,
    include_dr: bool = False,
) -> dict[str, Any]:
    model: dict[str, Any] = {
        "name": "arm_servos",
        "target_names_expr": ["shoulder", "elbow"],
        "kind": "parametric_servo",
        "stiffness": 20.0,
        "damping": 0.8,
        "effort_limit": 8.0,
        "velocity_limit": 10.0,
        "nominal_voltage": 12.0,
        "operating_voltage": operating_voltage,
        "voltage_sag_resistance": 0.2,
        "back_emf_gain": 0.15,
        "friction_viscous": 0.03,
        "friction_coulomb": 0.05,
        "kp_scale": kp_scale,
        "delay_steps": delay_steps,
    }
    if backlash is not None:
        model["backlash"] = backlash
    randomization: list[dict[str, Any]] = []
    if include_dr:
        dr_params: dict[str, Any] = {
            "actuator_model_name": "arm_servos",
            "kp_scale_range": [0.8, 1.2],
            "voltage_range": [10.0, 12.6],
            "delay_steps_range": [1, 3],
        }
        if backlash is not None:
            dr_params["half_gap_range"] = [0.0, 0.06]
        randomization.append(
            {
                "name": "servo_dr",
                "component_type": "actuator_dynamics_randomize",
                "params": dr_params,
            }
        )
    return {
        "id": "trev_backlash_ac3",
        "task_id": "tsk_backlash_ac3",
        "revision_number": 1,
        "control_dt": 0.02,
        "decimation": 4,
        "content_sha256": "c" * 64,
        "scene": {
            "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
            "robot_init": {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                "joint_positions": {},
            },
            "obstacles": [],
            "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
            "reset": {"fall_height": -0.5, "max_episode_steps": 32},
            "actuator_models": [model],
        },
        "role_binding": {
            "base_body": "base",
            "controlled_joints": ["shoulder", "elbow"],
            "actuators": ["shoulder_motor", "elbow_motor"],
            "contact_bodies": [],
            "pose_sensors": [],
            "target_sites": [],
        },
        "commands": [],
        "observations": [
            {"name": "q", "component_type": "joint_pos", "params": {"joint_names": ["shoulder", "elbow"]}, "weight": 1.0},
            {"name": "dq", "component_type": "joint_vel", "params": {"joint_names": ["shoulder", "elbow"]}, "weight": 1.0},
        ],
        "actions": [
            {
                "name": "a",
                "component_type": "joint_position",
                "params": {"actuator_names": ["shoulder_motor", "elbow_motor"], "scale": 0.5},
                "weight": 1.0,
            }
        ],
        "rewards": [
            {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0}
        ],
        "terminations": [
            {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 32}, "weight": 1.0}
        ],
        "events": [],
        "randomization": randomization,
        "curriculum": [],
    }


def test_ac3_backlash_ppo_onnx_and_protocol_stress_eval(tmp_path: Path) -> None:
    """AC3: Generic multibody MJCF with backlash + actuator dynamics completes PPO smoke,
    ONNX export (dims unchanged, max_abs_error < 1e-5), and a 3-scene EvaluationProtocol
    stress evaluation (no backlash vs nominal vs harsh + delay/low voltage)."""
    os.environ["MUJOCO_GL"] = "egl"

    from orbit_engine_mjlab.evaluate import _load_eval_as_smoke, run_evaluation
    from orbit_engine_mjlab.export_policy import _load_export_as_smoke, run_export
    from orbit_engine_mjlab.ppo import run_ppo
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    workspace = tmp_path / "workspace"
    artifacts = workspace / "artifacts"
    artifacts.mkdir(parents=True)
    mjcf = artifacts / "arm.xml"
    shutil.copy2(FIXTURE_ARM, mjcf)

    train_scene = {
        "ground": {"size_x": 4.0, "size_y": 4.0, "friction": 1.0},
        "robot_init": {
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "orientation": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
            "joint_positions": {},
        },
        "obstacles": [],
        "physics": {"gravity": {"x": 0.0, "y": 0.0, "z": -9.81}, "timestep": 0.005},
        "reset": {"fall_height": -0.5, "max_episode_steps": 32},
        "actuator_models": [
            _arm_backlash_task(backlash={"half_gap_rad": 0.04}, include_dr=True)["scene"][
                "actuator_models"
            ][0]
        ],
    }
    train_task = _arm_backlash_task(backlash={"half_gap_rad": 0.04}, include_dr=True)
    train_task["scene"] = train_scene

    train_out = artifacts / "train"
    train_out.mkdir()
    smoke = SmokeSpec(
        workspace_root=workspace.resolve(),
        compiled_mjcf_path=mjcf.resolve(),
        task_revision=train_task,
        num_envs=8,
        max_iterations=1,
        seed=0,
        resume_checkpoint=None,
        output_dir=train_out.resolve(),
        plugin_hashes={},
        raw={},
    )
    train_result = run_ppo(
        env_cfg=build_env_cfg(smoke),
        max_iterations=1,
        seed=0,
        output_dir=train_out,
        resume_checkpoint=None,
        device=DEVICE,
    )
    assert train_result["finite"] is True
    checkpoint = Path(train_result["checkpoint_path"])
    assert checkpoint.is_file()

    # ONNX export with backlash enabled; observation/action dimensions are unchanged.
    export_task = _arm_backlash_task(backlash={"half_gap_rad": 0.04}, include_dr=False)
    export_out = artifacts / "export"
    export_out.mkdir()
    ckpt_export = export_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_export)
    export_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": export_task,
        "checkpoint_path": str(ckpt_export.resolve()),
        "checkpoint_id": "ckpt_backlash_ac3",
        "checkpoint_sha256": "d" * 64,
        "model_revision_id": "mrev_backlash_ac3",
        "export_id": "xprt_backlash_ac3",
        "output_dir": str(export_out.resolve()),
        "device": DEVICE,
        "num_envs": 1,
        "max_iterations": 1,
        "seed": 0,
    }
    export_spec_path = export_out / "export_spec.json"
    export_spec_path.write_text(json.dumps(export_spec, indent=2) + "\n", encoding="utf-8")
    smoke_export, raw_export = _load_export_as_smoke(export_spec_path)
    export_result = run_export(smoke=smoke_export, raw=raw_export, output_dir=export_out)
    assert export_result["ok"] is True
    assert float(export_result["max_abs_error"]) < 1e-5
    manifest = json.loads(Path(export_result["manifest_path"]).read_text(encoding="utf-8"))
    assert int(manifest["observation_dim"]) == 4
    assert int(manifest["action_dim"]) == 2

    # 3-scene EvaluationProtocol stress evaluation: no backlash / nominal / harsh + delay + low V.
    base_task = _arm_backlash_task(backlash=None, include_dr=False)
    scene_no = json.loads(json.dumps(base_task["scene"]))
    scene_nominal = json.loads(json.dumps(base_task["scene"]))
    scene_nominal["actuator_models"][0] = _arm_backlash_task(
        backlash={"half_gap_rad": 0.03}, delay_steps=2, include_dr=False
    )["scene"]["actuator_models"][0]
    scene_harsh = json.loads(json.dumps(base_task["scene"]))
    scene_harsh["actuator_models"][0] = _arm_backlash_task(
        backlash={"half_gap_rad": 0.06, "half_gap_range": [0.03, 0.08]},
        delay_steps=4,
        operating_voltage=6.5,
        kp_scale=0.5,
        include_dr=False,
    )["scene"]["actuator_models"][0]

    protocol = {
        "id": "epr_backlash_stress",
        "seeds": [0],
        "scenes": [
            {"scene_id": "no_backlash", "scene": scene_no},
            {"scene_id": "nominal_backlash", "scene": scene_nominal},
            {"scene_id": "harsh_backlash", "scene": scene_harsh},
        ],
        "metrics": [
            {"metric_id": "m_reward", "group": "locomotion", "kind": "mean_reward"},
            {"metric_id": "m_surv", "group": "recovery", "kind": "survival_rate"},
        ],
        "pass_criteria": [{"metric_id": "m_reward", "op": "gte", "threshold": 0.0}],
    }
    eval_out = artifacts / "eval_protocol"
    eval_out.mkdir()
    ckpt_local = eval_out / "checkpoint.pt"
    shutil.copy2(checkpoint, ckpt_local)
    eval_spec = {
        "workspace_root": str(workspace.resolve()),
        "compiled_mjcf_path": str(mjcf.resolve()),
        "task_revision": base_task,
        "checkpoint_path": str(ckpt_local.resolve()),
        "output_dir": str(eval_out.resolve()),
        "num_episodes": 1,
        "seed": 0,
        "max_steps": 8,
        "device": DEVICE,
        "mujoco_gl": "egl",
        "num_envs": 1,
        "max_iterations": 1,
        "protocol": protocol,
    }
    eval_spec_path = eval_out / "eval_spec.json"
    eval_spec_path.write_text(json.dumps(eval_spec, indent=2) + "\n", encoding="utf-8")
    smoke_eval, raw_eval = _load_eval_as_smoke(eval_spec_path)
    res = run_evaluation(smoke=smoke_eval, raw=raw_eval, output_dir=eval_out)
    assert res["ok"] is True
    summary = json.loads((eval_out / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["cells"]) == 3
    assert {cell["scene_id"] for cell in summary["cells"]} == {
        "no_backlash",
        "nominal_backlash",
        "harsh_backlash",
    }
    assert set(summary["aggregates"].keys()) == {"m_reward", "m_surv"}
    assert all(math.isfinite(float(value)) for value in summary["aggregates"].values())
    assert (eval_out / "trajectory.npz").is_file()


def test_reset_with_nonzero_default_joint_positions_leaves_no_backlash_bias(tmp_path: Path) -> None:
    """Reset-time writes (joint targets zeroed by clear_state) must not move hysteresis state.
    After env.reset() and after one zero-action step, ctrl equals the no-backlash reference."""
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    offsets = {"hip": 0.5, "knee": -0.3}
    base_model = {"name": "leg_xml", "target_names_expr": ["hip", "knee"], "kind": "xml"}
    ref_dir = tmp_path / "ref"
    bl_dir = tmp_path / "bl"
    ref_dir.mkdir()
    bl_dir.mkdir()
    ref_env = _build_floating_env(ref_dir, actuator_models=[base_model], num_envs=4, joint_positions=offsets)
    bl_env = _build_floating_env(
        bl_dir,
        actuator_models=[{**base_model, "backlash": {"half_gap_rad": 0.05}}],
        num_envs=4,
        joint_positions=offsets,
    )
    try:
        ref_env.reset()
        bl_env.reset()
        wrapper = bl_env.scene["robot"].actuators[0]
        assert isinstance(wrapper, DelayedActuatorWrapper)
        stage = wrapper.backlash_stage
        assert isinstance(stage, BacklashStage)
        assert torch.allclose(stage.offset, torch.zeros((4, 2), device=DEVICE), atol=1e-7)
        assert torch.allclose(stage.last_input, torch.tensor([0.5, -0.3], device=DEVICE).expand(4, 2), atol=1e-6)
        assert torch.allclose(bl_env.sim.data.ctrl[:, :2], ref_env.sim.data.ctrl[:, :2], atol=1e-6)

        zero = torch.zeros((4, 2), device=DEVICE)
        ref_env.step(zero)
        bl_env.step(zero)
        nominal = torch.tensor([0.5, -0.3], device=DEVICE).expand(4, 2)
        assert torch.allclose(ref_env.sim.data.ctrl[:, :2], nominal, atol=1e-5)
        assert torch.allclose(bl_env.sim.data.ctrl[:, :2], nominal, atol=1e-5)
    finally:
        ref_env.close()
        bl_env.close()


def test_reset_with_half_gap_range_dr_leaves_no_backlash_bias(tmp_path: Path) -> None:
    """Same contract as the static half-gap case, with the half gap sampled per episode."""
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    offsets = {"hip": 0.5, "knee": -0.3}
    base_model = {"name": "leg_xml", "target_names_expr": ["hip", "knee"], "kind": "xml"}
    ref_dir = tmp_path / "ref_dr"
    bl_dir = tmp_path / "bl_dr"
    ref_dir.mkdir()
    bl_dir.mkdir()
    ref_env = _build_floating_env(ref_dir, actuator_models=[base_model], num_envs=4, joint_positions=offsets)
    bl_env = _build_floating_env(
        bl_dir,
        actuator_models=[{**base_model, "backlash": {"half_gap_rad": 0.0, "half_gap_range": [0.03, 0.06]}}],
        num_envs=4,
        joint_positions=offsets,
    )
    try:
        ref_env.reset()
        bl_env.reset()
        wrapper = bl_env.scene["robot"].actuators[0]
        assert isinstance(wrapper, DelayedActuatorWrapper)
        stage = wrapper.backlash_stage
        assert isinstance(stage, BacklashStage)
        assert torch.all(stage.half_gap >= 0.03 - 1e-6) and torch.all(stage.half_gap <= 0.06 + 1e-6)
        assert torch.allclose(stage.offset, torch.zeros((4, 2), device=DEVICE), atol=1e-7)
        assert torch.allclose(bl_env.sim.data.ctrl[:, :2], ref_env.sim.data.ctrl[:, :2], atol=1e-6)

        zero = torch.zeros((4, 2), device=DEVICE)
        ref_env.step(zero)
        bl_env.step(zero)
        nominal = torch.tensor([0.5, -0.3], device=DEVICE).expand(4, 2)
        assert torch.allclose(bl_env.sim.data.ctrl[:, :2], nominal, atol=1e-5)
    finally:
        ref_env.close()
        bl_env.close()


def test_auto_reset_on_timeout_resets_only_terminated_envs(tmp_path: Path) -> None:
    """A termination mid-rollout on envs [0, 1] resets only their backlash state; envs [2, 3]
    match an identical run that never resets."""
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    offsets = {"hip": 0.5, "knee": -0.3}
    model = {
        "name": "leg_xml",
        "target_names_expr": ["hip", "knee"],
        "kind": "xml",
        "backlash": {"half_gap_rad": 0.05},
    }
    a_dir = tmp_path / "auto_a"
    b_dir = tmp_path / "auto_b"
    a_dir.mkdir()
    b_dir.mkdir()
    env_a = _build_floating_env(a_dir, actuator_models=[model], num_envs=4, joint_positions=offsets)
    env_b = _build_floating_env(b_dir, actuator_models=[model], num_envs=4, joint_positions=offsets)
    try:
        env_a.reset()
        env_b.reset()
        for value in (2.0, 2.0, 0.8, -0.4):
            act = torch.full((4, 2), value, device=DEVICE)
            env_a.step(act)
            env_b.step(act)

        wrapper_a = env_a.scene["robot"].actuators[0]
        wrapper_b = env_b.scene["robot"].actuators[0]
        assert isinstance(wrapper_a, DelayedActuatorWrapper) and isinstance(wrapper_b, DelayedActuatorWrapper)
        stage_a = wrapper_a.backlash_stage
        stage_b = wrapper_b.backlash_stage
        assert isinstance(stage_a, BacklashStage) and isinstance(stage_b, BacklashStage)
        pre_offset_b = stage_b.offset.detach().clone()
        assert torch.any(pre_offset_b.abs() > 1e-4)  # hysteresis is active before the reset

        # Force the time-out termination on envs 0 and 1 only, then step with zero action.
        env_a.episode_length_buf[:2] = env_a.max_episode_length
        zero = torch.zeros((4, 2), device=DEVICE)
        env_a.step(zero)
        env_b.step(zero)

        assert torch.all(env_a.episode_length_buf[:2] == 0)
        assert torch.allclose(stage_a.offset[:2], torch.zeros((2, 2), device=DEVICE), atol=1e-7)
        assert torch.allclose(
            stage_a.last_input[:2],
            torch.tensor([0.5, -0.3], device=DEVICE).expand(2, 2),
            atol=1e-6,
        )
        assert torch.allclose(stage_a.offset[2:], stage_b.offset[2:], atol=1e-6)
        assert torch.allclose(stage_a.last_input[2:], stage_b.last_input[2:], atol=1e-6)
        assert torch.allclose(env_a.sim.data.ctrl[2:, :2], env_b.sim.data.ctrl[2:, :2], atol=1e-5)

        # Next zero-action step: reset envs emit the nominal target with no bias.
        env_a.step(zero)
        nominal = torch.tensor([0.5, -0.3], device=DEVICE).expand(2, 2)
        assert torch.allclose(env_a.sim.data.ctrl[:2, :2], nominal, atol=1e-5)
    finally:
        env_a.close()
        env_b.close()


def test_build_rejects_backlash_on_non_position_xml_command_field(tmp_path: Path) -> None:
    """An XML motor (effort command) with backlash is rejected at translation, before any env is built."""
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _full_floating_task_revision(action_type="joint_position")
    task["scene"]["actuator_models"] = [
        {
            "name": "leg_xml",
            "target_names_expr": ["hip", "knee"],
            "kind": "xml",
            "backlash": {"half_gap_rad": 0.02},
        }
    ]
    spec = _smoke_spec(tmp_path, task, mjcf_xml=_floating_robot_mjcf(actuator_kind="motor"), num_envs=2)
    with pytest.raises(SpecRejected) as excinfo:
        build_env_cfg(spec)
    assert "requires a position command" in excinfo.value.message
    assert "effort" in excinfo.value.message


def test_build_rejects_range_dr_combined_with_per_joint_overrides(tmp_path: Path) -> None:
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    task = _full_floating_task_revision(action_type="joint_position")
    task["scene"]["actuator_models"] = [
        {
            "name": "leg_xml",
            "target_names_expr": ["hip", "knee"],
            "kind": "xml",
            "backlash": {"half_gap_rad": 0.0, "half_gap_by_joint": {"hip": 0.02}},
        }
    ]
    task["randomization"] = [
        {
            "name": "backlash_dr",
            "component_type": "actuator_dynamics_randomize",
            "params": {"actuator_model_name": "leg_xml", "half_gap_range": [0.0, 0.05]},
        }
    ]
    spec = _smoke_spec(tmp_path, task, mjcf_xml=_floating_robot_mjcf(actuator_kind="position"), num_envs=2)
    with pytest.raises(SpecRejected) as excinfo:
        build_env_cfg(spec)
    assert "cannot be combined with half_gap_by_joint" in excinfo.value.message


def test_reset_invariant_survives_intermediate_computes_and_other_env_resets(tmp_path: Path) -> None:
    """After any reset, each env keeps (offset 0, last_input = default target) until the first
    real action write arrives, regardless of repeated resets/write_data_to_sim calls on other envs."""
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    offsets = {"hip": 0.5, "knee": -0.3}
    nominal = torch.tensor([0.5, -0.3], device=DEVICE).expand(4, 2)
    model = {
        "name": "leg_xml",
        "target_names_expr": ["hip", "knee"],
        "kind": "xml",
        "backlash": {"half_gap_rad": 0.05},
    }
    zero = torch.zeros((4, 2), device=DEVICE)

    def _fresh(subdir: str) -> Any:
        run_dir = tmp_path / subdir
        run_dir.mkdir(parents=True, exist_ok=True)
        return _build_floating_env(run_dir, actuator_models=[model], num_envs=4, joint_positions=offsets)

    # Plain single reset.
    env = _fresh("single")
    try:
        env.reset()
        stage = env.scene["robot"].actuators[0].backlash_stage
        assert isinstance(stage, BacklashStage)
        assert torch.allclose(stage.offset, torch.zeros((4, 2), device=DEVICE), atol=1e-7)
        assert torch.allclose(stage.last_input, nominal, atol=1e-6)
        assert torch.allclose(env.sim.data.ctrl[:, :2], torch.zeros((4, 2), device=DEVICE), atol=1e-6)
        env.step(zero)
        assert torch.allclose(env.sim.data.ctrl[:, :2], nominal, atol=1e-5)
    finally:
        env.close()

    # Two complementary partial resets before any action.
    env = _fresh("split_reset")
    try:
        env.reset(env_ids=torch.tensor([0, 1], device=DEVICE))
        env.reset(env_ids=torch.tensor([2, 3], device=DEVICE))
        env.step(zero)
        assert torch.allclose(env.sim.data.ctrl[:, :2], nominal, atol=1e-5)
    finally:
        env.close()

    # Full reset followed by another partial reset.
    env = _fresh("full_then_partial")
    try:
        env.reset()
        env.reset(env_ids=torch.tensor([0, 1], device=DEVICE))
        env.step(zero)
        assert torch.allclose(env.sim.data.ctrl[:, :2], nominal, atol=1e-5)
    finally:
        env.close()

    # Per-env reset loop after hysteresis is active.
    env = _fresh("per_env_loop")
    try:
        env.reset()
        env.step(torch.full((4, 2), 1.0, device=DEVICE))  # target = default + 0.5
        assert torch.allclose(
            env.sim.data.ctrl[:, :2],
            torch.tensor([0.95, 0.15], device=DEVICE).expand(4, 2),
            atol=1e-5,
        )
        for idx in range(4):
            env.reset(env_ids=torch.tensor([idx], device=DEVICE))
        env.step(zero)
        assert torch.allclose(env.sim.data.ctrl[:, :2], nominal, atol=1e-5)
    finally:
        env.close()


def test_reset_invariant_after_partial_auto_reset_then_other_env_reset(tmp_path: Path) -> None:
    """Auto-reset of envs [0,1] inside step() followed by env.reset([2,3]) in the same step:
    all four envs must emit the nominal target after the next zero-action step."""
    from orbit_engine_mjlab.actuators import BacklashStage

    offsets = {"hip": 0.5, "knee": -0.3}
    nominal = torch.tensor([0.5, -0.3], device=DEVICE).expand(4, 2)
    run_dir = tmp_path / "auto_then_manual"
    run_dir.mkdir()
    env = _build_floating_env(
        run_dir,
        actuator_models=[
            {
                "name": "leg_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "backlash": {"half_gap_rad": 0.05},
            }
        ],
        num_envs=4,
        joint_positions=offsets,
    )
    try:
        env.reset()
        env.step(torch.full((4, 2), 1.0, device=DEVICE))
        env.episode_length_buf[:2] = env.max_episode_length
        zero = torch.zeros((4, 2), device=DEVICE)
        env.step(zero)  # auto-resets envs 0,1 at end of step
        env.reset(env_ids=torch.tensor([2, 3], device=DEVICE))
        stage = env.scene["robot"].actuators[0].backlash_stage
        assert isinstance(stage, BacklashStage)
        assert torch.allclose(stage.offset, torch.zeros((4, 2), device=DEVICE), atol=1e-7)
        env.step(zero)
        assert torch.allclose(env.sim.data.ctrl[:, :2], nominal, atol=1e-5)
    finally:
        env.close()


def test_reset_invariant_with_half_gap_range_dr_repeated_resets(tmp_path: Path) -> None:
    from orbit_engine_mjlab.actuators import BacklashStage

    offsets = {"hip": 0.5, "knee": -0.3}
    nominal = torch.tensor([0.5, -0.3], device=DEVICE).expand(4, 2)
    run_dir = tmp_path / "dr_repeat"
    run_dir.mkdir()
    env = _build_floating_env(
        run_dir,
        actuator_models=[
            {
                "name": "leg_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "backlash": {"half_gap_rad": 0.0, "half_gap_range": [0.03, 0.06]},
            }
        ],
        num_envs=4,
        joint_positions=offsets,
    )
    try:
        env.reset()
        env.reset(env_ids=torch.tensor([0, 1], device=DEVICE))
        stage = env.scene["robot"].actuators[0].backlash_stage
        assert isinstance(stage, BacklashStage)
        assert torch.all(stage.half_gap >= 0.03 - 1e-6) and torch.all(stage.half_gap <= 0.06 + 1e-6)
        assert torch.allclose(stage.offset, torch.zeros((4, 2), device=DEVICE), atol=1e-7)
        env.step(torch.zeros((4, 2), device=DEVICE))
        assert torch.allclose(env.sim.data.ctrl[:, :2], nominal, atol=1e-5)
    finally:
        env.close()


def test_first_real_command_after_reset_is_not_masked(tmp_path: Path) -> None:
    """A legitimate command (default + 0.1) right after reset goes through the play operator."""
    from orbit_engine_mjlab.actuators import BacklashStage

    offsets = {"hip": 0.5, "knee": -0.3}
    run_dir = tmp_path / "first_cmd"
    run_dir.mkdir()
    env = _build_floating_env(
        run_dir,
        actuator_models=[
            {
                "name": "leg_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "backlash": {"half_gap_rad": 0.05},
            }
        ],
        num_envs=4,
        joint_positions=offsets,
    )
    try:
        env.reset()
        stage = env.scene["robot"].actuators[0].backlash_stage
        assert isinstance(stage, BacklashStage)
        env.step(torch.full((4, 2), 0.2, device=DEVICE))  # target = default + 0.1
        expected = torch.tensor([0.55, -0.25], device=DEVICE).expand(4, 2)
        assert torch.allclose(env.sim.data.ctrl[:, :2], expected, atol=1e-5)
    finally:
        env.close()


def test_build_rejects_dr_half_gap_range_on_non_position_xml(tmp_path: Path) -> None:
    """DR-sourced backlash (targeted and global) must pass the same position-only check."""
    from orbit_engine_mjlab.smoke_spec import SpecRejected
    from orbit_engine_mjlab.translate import build_env_cfg

    for label, params in (
        ("targeted", {"actuator_model_name": "leg_xml", "half_gap_range": [0.0, 0.05]}),
        ("global", {"half_gap_range": [0.0, 0.05]}),
    ):
        run_dir = tmp_path / label
        run_dir.mkdir()
        task = _full_floating_task_revision(action_type="joint_position")
        task["scene"]["actuator_models"] = [
            {"name": "leg_xml", "target_names_expr": ["hip", "knee"], "kind": "xml"}
        ]
        task["randomization"] = [
            {"name": "backlash_dr", "component_type": "actuator_dynamics_randomize", "params": params}
        ]
        spec = _smoke_spec(run_dir, task, mjcf_xml=_floating_robot_mjcf(actuator_kind="motor"), num_envs=2)
        with pytest.raises(SpecRejected) as excinfo:
            build_env_cfg(spec)
        assert "requires a position command" in excinfo.value.message, label
        assert "effort" in excinfo.value.message, label

    # Position-controlled XML with DR half_gap_range is accepted and builds the stage.
    ok_dir = tmp_path / "position_ok"
    ok_dir.mkdir()
    task = _full_floating_task_revision(action_type="joint_position")
    task["scene"]["actuator_models"] = [
        {"name": "leg_xml", "target_names_expr": ["hip", "knee"], "kind": "xml"}
    ]
    task["randomization"] = [
        {
            "name": "backlash_dr",
            "component_type": "actuator_dynamics_randomize",
            "params": {"actuator_model_name": "leg_xml", "half_gap_range": [0.0, 0.05]},
        }
    ]
    spec = _smoke_spec(ok_dir, task, mjcf_xml=_floating_robot_mjcf(actuator_kind="position"), num_envs=2)
    cfg = build_env_cfg(spec)
    assert cfg is not None


def test_partial_joint_action_preserves_reset_pending_per_target(tmp_path: Path) -> None:
    """A hip-only action must not release the knee target's reset pass-through, for a single
    model covering hip+knee and for two separate models."""
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    offsets = {"hip": 0.5, "knee": -0.3}
    zero_action = torch.zeros((4, 1), device=DEVICE)

    def _build(sub: str, models: list[dict[str, Any]]):
        run_dir = tmp_path / sub
        run_dir.mkdir(parents=True, exist_ok=True)
        return _build_floating_env(
            run_dir,
            actuator_models=models,
            num_envs=4,
            joint_positions=offsets,
            action_names=["hip_motor"],
        )

    base = {"name": "leg_xml", "target_names_expr": ["hip", "knee"], "kind": "xml"}
    m_hip = {"name": "hip_xml", "target_names_expr": ["hip"], "kind": "xml"}
    m_knee = {"name": "knee_xml", "target_names_expr": ["knee"], "kind": "xml"}

    cases = [
        ("single", [base], [{**base, "backlash": {"half_gap_rad": 0.05}}]),
        (
            "two_models",
            [m_hip, m_knee],
            [
                {**m_hip, "backlash": {"half_gap_rad": 0.05}},
                {**m_knee, "backlash": {"half_gap_rad": 0.05}},
            ],
        ),
    ]
    for label, ref_models, bl_models in cases:
        ref_env = _build(f"{label}_ref", ref_models)
        bl_env = _build(f"{label}_bl", bl_models)
        try:
            ref_env.reset()
            bl_env.reset()
            ref_env.step(zero_action)
            bl_env.step(zero_action)
            ref_ctrl = ref_env.sim.data.ctrl[:, :2]
            bl_ctrl = bl_env.sim.data.ctrl[:, :2]
            assert torch.allclose(bl_ctrl, ref_ctrl, atol=1e-5), (label, bl_ctrl, ref_ctrl)
            assert torch.allclose(
                bl_ctrl[:, 0], torch.full((4,), 0.5, device=DEVICE), atol=1e-5
            ), label
            assert torch.allclose(
                bl_ctrl[:, 1], torch.zeros((4,), device=DEVICE), atol=1e-5
            ), label

            wrappers = [
                a for a in bl_env.scene["robot"].actuators if isinstance(a, DelayedActuatorWrapper)
            ]
            for wrapper in wrappers:
                stage = wrapper.backlash_stage
                assert isinstance(stage, BacklashStage)
                names = list(wrapper.target_names)
                if "hip" in names:
                    assert not stage.pending_action[:, names.index("hip")].any()
                if "knee" in names:
                    kidx = names.index("knee")
                    assert stage.pending_action[:, kidx].all()
                    assert torch.allclose(stage.offset[:, kidx], torch.zeros((4,), device=DEVICE), atol=1e-7)
                    assert torch.allclose(
                        stage.last_input[:, kidx], torch.full((4,), -0.3, device=DEVICE), atol=1e-6
                    )

            # After the knee target is finally written, the knee stage starts tracking.
            entity = bl_env.scene["robot"]
            knee_ids, _ = entity.find_joints("knee")
            knee_target = torch.full((4, len(knee_ids)), -0.1, device=DEVICE)  # default -0.3 + 0.2
            entity.set_joint_position_target(
                knee_target, joint_ids=torch.tensor(knee_ids, device=DEVICE, dtype=torch.long)
            )
            bl_env.step(zero_action)
            knee_ctrl = bl_env.sim.data.ctrl[:, 1]
            assert torch.allclose(
                knee_ctrl, torch.full((4,), -0.15, device=DEVICE), atol=1e-5
            ), (label, knee_ctrl)
        finally:
            ref_env.close()
            bl_env.close()


def test_joint_ids_none_write_clears_all_pending_targets(tmp_path: Path) -> None:
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper

    run_dir = tmp_path / "all_joints_write"
    run_dir.mkdir()
    env = _build_floating_env(
        run_dir,
        actuator_models=[
            {
                "name": "leg_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "backlash": {"half_gap_rad": 0.05},
            }
        ],
        num_envs=4,
        joint_positions={"hip": 0.5, "knee": -0.3},
    )
    try:
        env.reset()
        wrapper = env.scene["robot"].actuators[0]
        assert isinstance(wrapper, DelayedActuatorWrapper)
        stage = wrapper.backlash_stage
        assert isinstance(stage, BacklashStage)
        assert stage.pending_action.all()
        entity = env.scene["robot"]
        entity.set_joint_position_target(torch.zeros_like(entity._data.joint_pos_target))
        assert not stage.pending_action.any()
    finally:
        env.close()


def _six_joint_mjcf() -> str:
    bodies = []
    for i in range(6):
        indent = "  " * (2 + i)
        bodies.append(
            f"""{indent}<body name="link{i}" pos="0 0 {0.1 if i == 0 else 0.05}">\n"""
            f"""{indent}  <inertial pos="0 0 0" mass="0.2" diaginertia="0.0005 0.0005 0.0005"/>\n"""
            f"""{indent}  <joint name="j{i}" type="hinge" axis="0 1 0" damping="0.2"/>\n"""
            f"""{indent}  <geom name="g{i}" type="sphere" size="0.02"/>"""
        )
    closing = "".join("  " * (2 + i) + "</body>" for i in reversed(range(6)))
    body_xml = "\n".join(bodies) + "\n" + closing
    acts = "\n".join(
        f'    <position name="a{i}_motor" joint="j{i}" kp="40" kv="2" ctrlrange="-1.5 1.5"/>'
        for i in range(6)
    )
    return f"""<mujoco model="six_bot">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <freejoint name="root"/>
      <geom name="torso_geom" type="box" size="0.1 0.1 0.05"/>
      <site name="imu" pos="0 0 0" size="0.01"/>
{body_xml}
    </body>
  </worldbody>
  <actuator>
{acts}
  </actuator>
  <sensor>
    <jointpos name="j0_pos_sensor" joint="j0"/>
    <gyro name="imu_gyro" site="imu"/>
  </sensor>
</mujoco>
"""


@pytest.fixture(scope="module")
def six_joint_backlash_env(tmp_path_factory):
    from mjlab.envs import ManagerBasedRlEnv
    from orbit_engine_mjlab.actuators import BacklashStage, DelayedActuatorWrapper
    from orbit_engine_mjlab.translate import build_env_cfg

    joints = [f"j{i}" for i in range(6)]
    actuators = [f"a{i}_motor" for i in range(6)]
    task = _full_floating_task_revision(action_type="joint_position")
    task["scene"]["robot_init"]["joint_positions"] = {f"j{i}": round(0.1 * (i + 1), 2) for i in range(6)}
    task["scene"]["actuator_models"] = [
        {
            "name": "mA",
            "target_names_expr": ["j0", "j1", "j3", "j4"],
            "kind": "xml",
            "backlash": {"half_gap_rad": 0.05},
        },
        {
            "name": "mB",
            "target_names_expr": ["j2", "j5"],
            "kind": "xml",
            "backlash": {"half_gap_rad": 0.05},
        },
    ]
    task["events"] = [e for e in task["events"] if e["component_type"] != "reset_joints"]
    task["role_binding"] = {
        **task["role_binding"],
        "controlled_joints": joints,
        "actuators": actuators,
        "contact_bodies": ["base"],
        "pose_sensors": ["j0_pos_sensor", "imu_gyro"],
    }
    task["observations"] = [
        {"name": "base_lin_vel", "component_type": "base_lin_vel", "params": {"body_name": "base"}, "weight": 1.0},
        {"name": "joint_pos", "component_type": "joint_pos", "params": {"joint_names": joints}, "weight": 1.0},
        {"name": "foot_contact", "component_type": "contact", "params": {"body_names": ["base"]}, "weight": 1.0},
        {
            "name": "imu_and_joint",
            "component_type": "sensor_reading",
            "params": {"sensor_names": ["j0_pos_sensor", "imu_gyro"]},
            "weight": 1.0,
        },
    ]
    task["rewards"] = [
        {"name": "torque_pen", "component_type": "joint_torques_l2", "params": {"actuator_names": actuators}, "weight": -0.01},
        {"name": "bad_contact_pen", "component_type": "undesired_contacts", "params": {"body_names": ["base"]}, "weight": -1.0},
        {"name": "alive", "component_type": "constant_reward", "params": {"value": 1.0}, "weight": 1.0},
    ]
    task["terminations"] = [
        {"name": "timeout", "component_type": "time_out", "params": {"max_episode_steps": 100}, "weight": 1.0},
        {"name": "illegal", "component_type": "illegal_contact", "params": {"body_names": ["base"]}, "weight": 1.0},
    ]
    task["randomization"] = []
    task["actions"] = [
        {
            "name": "act",
            "component_type": "joint_position",
            "params": {"actuator_names": actuators, "scale": 0.5},
            "weight": 1.0,
        }
    ]
    run_dir = tmp_path_factory.mktemp("six_joint")
    env = ManagerBasedRlEnv(
        build_env_cfg(_smoke_spec(run_dir, task, mjcf_xml=_six_joint_mjcf(), num_envs=4)),
        device=DEVICE,
    )
    robot = env.scene["robot"]
    wrappers = {
        a.model_name: a
        for a in robot.actuators
        if isinstance(a, DelayedActuatorWrapper) and a.model_name in {"mA", "mB"}
    }
    assert set(wrappers) == {"mA", "mB"}
    stages = {name: w.backlash_stage for name, w in wrappers.items()}
    assert all(isinstance(stage, BacklashStage) for stage in stages.values())
    assert wrappers["mA"]._target_ids.tolist() == [0, 1, 3, 4]
    assert wrappers["mB"]._target_ids.tolist() == [2, 5]
    assert len(robot.joint_names) == 6
    try:
        yield env, robot, wrappers, stages
    finally:
        env.close()


def _index_on_device(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(DEVICE)
    return value


_BOOL_MASK_6 = [True, False, False, True, False, True]
_ACTION_TARGET_CASES: list[tuple[str, Any, Any]] = [
    ("bool_mask_tensor_j", torch.tensor(_BOOL_MASK_6, dtype=torch.bool), None),
    ("bool_mask_list_j", _BOOL_MASK_6, None),
    ("neg_id_tensor_j", torch.tensor([-1], dtype=torch.long), None),
    ("neg_id_list_j", [-1], None),
    ("int_id_j", 0, None),
    ("scalar_tensor_j", torch.tensor(0, dtype=torch.long), None),
    ("slice_step_j", slice(1, 5, 2), None),
    ("slice_none_step_j", slice(None, None, 2), None),
    ("slice_neg_bounds_j", slice(-2, None), None),
    ("slice_empty_j", slice(1, 1), None),
    ("slice_none_j", slice(None), None),
    ("empty_list_j", [], None),
    ("env_list_tensor_j", torch.tensor([3], dtype=torch.long), [1, 3]),
    (
        "env_bool_tensor_j",
        torch.tensor([3], dtype=torch.long),
        torch.tensor([True, False, True, False], dtype=torch.bool),
    ),
    ("env_slice_step_j", torch.tensor([3], dtype=torch.long), slice(0, 4, 2)),
    (
        "paired_tensor_env_joint",
        torch.tensor([3, 5], dtype=torch.long),
        torch.tensor([1, 3], dtype=torch.long),
    ),
    ("none_none", None, None),
]


@pytest.mark.parametrize(
    ("joint_ids", "env_ids"),
    [pytest.param(j, e, id=label) for label, j, e in _ACTION_TARGET_CASES],
)
def test_action_target_hook_masks_match_entity_indexing_semantics(
    six_joint_backlash_env: Any,
    joint_ids: Any,
    env_ids: Any,
) -> None:
    """Pending masks must equal the exact (env, joint) cells written by
    entity.set_joint_position_target for every PyTorch index style on a 6-joint robot
    with two backlash models on non-prefix joint subsets."""
    _env, robot, wrappers, stages = six_joint_backlash_env
    joint_index = _index_on_device(joint_ids)
    env_index = _index_on_device(env_ids)
    robot.reset()
    for stage in stages.values():
        assert stage.pending_action.all()
    probe = torch.zeros_like(robot._data.joint_pos_target)
    selected_shape = probe[slice(None) if env_index is None else env_index, slice(None) if joint_index is None else joint_index].shape
    pos = torch.full(selected_shape, 0.123, device=DEVICE)
    robot.set_joint_position_target(pos, joint_ids=joint_ids, env_ids=env_ids)

    ref_written = torch.zeros_like(robot._data.joint_pos_target, dtype=torch.bool)
    ref_written[
        slice(None) if env_index is None else env_index,
        slice(None) if joint_index is None else joint_index,
    ] = True
    for name, wrapper in wrappers.items():
        own = wrapper._target_ids.to(device=DEVICE, dtype=torch.long)
        expected = ~ref_written[:, own]
        assert torch.equal(stages[name].pending_action, expected), (
            name,
            stages[name].pending_action.cpu(),
            expected.cpu(),
        )


def test_action_target_hook_invalid_index_preserves_pending_and_error_type(
    six_joint_backlash_env: Any,
) -> None:
    _env, robot, _wrappers, stages = six_joint_backlash_env
    robot.reset()
    invalid_joint_ids = torch.tensor([1.5], device=DEVICE)  # float indices are invalid
    pos = torch.zeros((4, 1), device=DEVICE)
    try:
        probe = torch.zeros_like(robot._data.joint_pos_target)
        probe[slice(None), invalid_joint_ids] = 0.0
    except Exception as ref_exc:  # noqa: BLE001
        expected_exc_type = type(ref_exc)
    else:  # pragma: no cover
        raise AssertionError("reference indexing unexpectedly succeeded")
    with pytest.raises(expected_exc_type):
        robot.set_joint_position_target(pos, joint_ids=invalid_joint_ids)
    for stage in stages.values():
        assert stage.pending_action.all()


def test_orw66_joint_override_m6_friction_and_physics_step_delay_smoke(tmp_path: Path) -> None:
    """ORW-66 smoke: MJCF joint damping/frictionloss overrides, M6 friction shape on GPU,
    and sub-control-step physics-step delay mirroring mjlab DelayBuffer."""
    from orbit_engine_mjlab.actuator_friction import (
        ExtendedFrictionParams,
        extended_friction_budget,
    )
    from orbit_engine_mjlab.actuators import (
        ParametricServoActuatorCfg,
        extended_friction_budget_torch,
    )

    # Torch friction budget parity with the pure-Python M6 reference formula.
    cfg = ParametricServoActuatorCfg(
        target_names_expr=("hip", "knee"),
        stiffness=25.0,
        damping=1.0,
        effort_limit=10.0,
        friction_viscous=0.00031,
        friction_coulomb=0.015803365327573494,
        friction_shape="bam_m6",
        frictionloss=0.0,
        viscous_damping=0.0,
        friction_stribeck=0.009590058942953754,
        friction_stribeck_velocity=0.946465692532126,
        friction_stribeck_alpha=1.5220506664931566,
        load_friction_motor=0.06851344455161522,
        load_friction_external=0.15822186020023804,
        load_friction_motor_stribeck=0.12202539397513879,
        load_friction_external_stribeck=0.07862542939514451,
        load_friction_motor_quad=0.001967982142115035,
        load_friction_external_quad=0.0008854091803780388,
    )
    scalar_params = ExtendedFrictionParams(
        friction_coulomb=cfg.friction_coulomb,
        friction_viscous=cfg.friction_viscous,
        friction_stribeck=cfg.friction_stribeck,
        friction_stribeck_velocity=cfg.friction_stribeck_velocity,
        friction_stribeck_alpha=cfg.friction_stribeck_alpha,
        load_friction_motor=cfg.load_friction_motor,
        load_friction_external=cfg.load_friction_external,
        load_friction_motor_stribeck=cfg.load_friction_motor_stribeck,
        load_friction_external_stribeck=cfg.load_friction_external_stribeck,
        load_friction_motor_quad=cfg.load_friction_motor_quad,
        load_friction_external_quad=cfg.load_friction_external_quad,
    )
    dq = torch.tensor([[0.0, 0.2], [-0.5, 1.0]], device=DEVICE)
    prev = torch.tensor([[0.0, 0.12], [-0.05, 0.2]], device=DEVICE)
    ext = torch.tensor([[0.0, -0.02], [0.15, 0.03]], device=DEVICE)
    torch_mag, torch_damp = extended_friction_budget_torch(dq, prev, ext, cfg)
    for i in range(2):
        for j in range(2):
            ref_mag, ref_damp = extended_friction_budget(
                float(dq[i, j]), float(prev[i, j]), float(ext[i, j]), scalar_params
            )
            assert abs(float(torch_mag[i, j]) - ref_mag) < 1e-6
            assert torch_damp == pytest.approx(ref_damp, abs=0.0, rel=0.0)

    # 1) Joint override + M6 friction inside a live GPU env.
    m6_model = _servo_model(
        delay_steps=0,
        friction_shape="bam_m6",
        joint_damping=0.0,
        joint_frictionloss=0.0,
        friction_stribeck=0.009590058942953754,
        friction_stribeck_velocity=0.946465692532126,
        friction_stribeck_alpha=1.5220506664931566,
        load_friction_motor=0.06851344455161522,
        load_friction_external=0.15822186020023804,
        load_friction_motor_stribeck=0.12202539397513879,
        load_friction_external_stribeck=0.07862542939514451,
        load_friction_motor_quad=0.001967982142115035,
        load_friction_external_quad=0.0008854091803780388,
    )
    for subdir in ("m6", "legacy", "phys_delay", "phys_delay6"):
        (tmp_path / subdir).mkdir(parents=True, exist_ok=True)
    env_m6 = _build_floating_env(tmp_path / "m6", actuator_models=[m6_model], num_envs=2)
    try:
        robot = env_m6.scene["robot"]

        def _spec_joint(name: str):
            return next(
                j
                for j in robot.spec.joints
                if str(j.name).split("/")[-1] == name
            )

        hip_joint = _spec_joint("hip")
        assert float(hip_joint.damping[0]) == 0.0
        assert float(hip_joint.frictionloss) == 0.0
        assert [float(x) for x in hip_joint.solref_friction] == [-5.0e4, -2.0e2]
        wrapper = robot.actuators[0]
        assert isinstance(wrapper.inner_actuator.cfg, ParametricServoActuatorCfg)
        assert wrapper.inner_actuator._bam_m6_friction is True
        assert {"dof_frictionloss", "dof_damping"} <= set(env_m6.sim.expanded_fields)
        env_m6.reset()
        action = torch.ones((2, 2), device=DEVICE)
        for _ in range(4):
            obs, rew, _, _, _ = env_m6.step(action)
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(rew).all()
            assert torch.isfinite(env_m6.sim.data.ctrl[:, :2]).all()
        frictionloss = env_m6.sim.model.dof_frictionloss
        damping = env_m6.sim.model.dof_damping
        dof_ids = wrapper.inner_actuator._dof_ids
        assert torch.isfinite(frictionloss).all() and torch.isfinite(damping).all()
        assert float(frictionloss[:, dof_ids].min()) > 0.0
        assert float(damping[:, dof_ids].min()) > 0.0
    finally:
        env_m6.close()

    # Legacy (unset) joint overrides keep the MJCF values from the fixture XML.
    env_legacy = _build_floating_env(
        tmp_path / "legacy",
        actuator_models=[_servo_model(delay_steps=0, friction_viscous=0.0, friction_coulomb=0.0)],
        num_envs=2,
    )
    try:
        legacy_robot = env_legacy.scene["robot"]
        legacy_joints = {
            str(j.name).split("/")[-1]: j for j in legacy_robot.spec.joints
        }
        hip_joint = legacy_joints["hip"]
        knee_joint = legacy_joints["knee"]
        assert float(hip_joint.damping[0]) == pytest.approx(0.5)
        assert float(hip_joint.frictionloss) == pytest.approx(0.4)
        assert float(knee_joint.damping[0]) == pytest.approx(0.3)
        assert float(knee_joint.frictionloss) == pytest.approx(0.2)
    finally:
        env_legacy.close()

    # 2) Physics-step delay: first action becomes effective within the first control step
    # (reset-time write_data_to_sim seeds the history, lag clamps to available history).
    env_delay = _build_floating_env(
        tmp_path / "phys_delay",
        actuator_models=[
            {
                "name": "delayed_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "delay_steps": 0,
                "delay_physics_steps": 3,
            }
        ],
        num_envs=4,
        joint_positions={"hip": 0.4, "knee": -0.2},
    )
    try:
        env_delay.reset()
        # Reset-time write_data_to_sim seeds history with default_target (HOME), not 0.0.
        default_row = torch.tensor([0.4, -0.2], device=DEVICE)
        assert torch.allclose(
            env_delay.sim.data.ctrl[:, :2], default_row.expand(4, 2), atol=1e-6
        )
        stage = env_delay.scene["robot"].actuators[0].delay_stage
        assert stage is not None and stage.physics_delay_mode is True
        with pytest.raises(ValueError):
            stage.set_delay_steps(torch.zeros((4,), dtype=torch.long, device=DEVICE))
        action = torch.full((4, 2), 2.0, device=DEVICE)  # scale=0.5 -> target +1.0 over HOME
        env_delay.step(action)
        ctrl = env_delay.sim.data.ctrl[:, :2]
        expected = (default_row + torch.ones(2, device=DEVICE)).expand(4, 2)
        assert torch.allclose(ctrl, expected, atol=1e-6)
    finally:
        env_delay.close()

    env_delay6 = _build_floating_env(
        tmp_path / "phys_delay6",
        actuator_models=[
            {
                "name": "delayed_xml",
                "target_names_expr": ["hip", "knee"],
                "kind": "xml",
                "delay_steps": 0,
                "delay_physics_steps": 6,
            }
        ],
        num_envs=2,
    )
    try:
        env_delay6.reset()
        action = torch.full((2, 2), 2.0, device=DEVICE)
        env_delay6.step(action)
        assert torch.allclose(
            env_delay6.sim.data.ctrl[:, :2], torch.zeros((2, 2), device=DEVICE), atol=1e-6
        )
        env_delay6.step(action)
        assert torch.allclose(
            env_delay6.sim.data.ctrl[:, :2], torch.full((2, 2), 1.0, device=DEVICE), atol=1e-6
        )
    finally:
        env_delay6.close()


def test_orw66_physics_delay_range_resampling_and_per_env_reset_isolation() -> None:
    """ORW-66: physics-step delay range resamples per physics step; reset only affects
    the reset envs and seeds them with default_target on the next (reset-time) apply."""
    from mjlab.actuator.actuator import ActuatorCmd
    from orbit_engine_mjlab.actuators import CommandDelayStage

    def _cmd(value: torch.Tensor) -> ActuatorCmd:
        zeros = torch.zeros_like(value)
        return ActuatorCmd(
            position_target=value,
            velocity_target=zeros,
            effort_target=zeros,
            pos=zeros,
            vel=zeros,
        )

    # Resampling: every apply() re-draws the lag in [0, 6] for every env.
    stage_range = CommandDelayStage(
        command_field="position",
        delay_physics_steps_range=(0, 6),
    )
    stage_range.initialize(
        8, 2, DEVICE, torch.zeros((8, 2), device=DEVICE)
    )
    observed: set[int] = set()
    for step in range(40):
        out = stage_range.apply(_cmd(torch.full((8, 2), float(step), device=DEVICE)))
        assert torch.isfinite(out.position_target).all()
        lags = stage_range.delay_physics_steps.tolist()
        assert all(0 <= lag <= 6 for lag in lags)
        observed.update(lags)
    assert len(observed) > 1, "delay_physics_steps_range should resample every physics step"

    # Pure zero-lag mode is a pass-through and does not seed default_target on reset.
    stage_zero = CommandDelayStage(command_field="position", delay_physics_steps=0)
    stage_zero.initialize(2, 2, DEVICE, torch.full((2, 2), 9.0, device=DEVICE))
    stage_zero.reset(
        torch.tensor([0, 1], device=DEVICE),
        default_target=torch.full((2, 2), 9.0, device=DEVICE),
    )
    assert stage_zero._has_pending_phys_reset is False
    zero_out = stage_zero.apply(_cmd(torch.full((2, 2), 3.0, device=DEVICE)))
    assert torch.allclose(zero_out.position_target, torch.full((2, 2), 3.0, device=DEVICE))

    # Per-env reset isolation with a fixed lag of 2 physics steps.
    stage = CommandDelayStage(command_field="position", delay_physics_steps=2)
    stage.initialize(4, 2, DEVICE, torch.zeros((4, 2), device=DEVICE))
    # Reset-time write for all envs seeds default_target (0); then actions 1, 2, 3.
    assert torch.allclose(
        stage.apply(_cmd(torch.zeros((4, 2), device=DEVICE))).position_target,
        torch.zeros((4, 2), device=DEVICE),
    )
    for value in (1.0, 2.0):
        out = stage.apply(_cmd(torch.full((4, 2), value, device=DEVICE)))
        assert torch.allclose(out.position_target, torch.zeros((4, 2), device=DEVICE))
    out = stage.apply(_cmd(torch.full((4, 2), 3.0, device=DEVICE)))
    assert torch.allclose(out.position_target, torch.ones((4, 2), device=DEVICE))

    # Reset only envs [0, 1]; envs [2, 3] keep propagating their delayed history.
    stage.reset(
        torch.tensor([0, 1], device=DEVICE),
        default_target=torch.full((4, 2), -5.0, device=DEVICE),
    )
    out = stage.apply(_cmd(torch.full((4, 2), 4.0, device=DEVICE)))
    # Reset envs get the default_target seed (-5.0); untouched envs see lag-2 -> 2.0.
    assert torch.allclose(
        out.position_target[:2], torch.full((2, 2), -5.0, device=DEVICE), atol=1e-6
    )
    assert torch.allclose(
        out.position_target[2:], torch.full((2, 2), 2.0, device=DEVICE), atol=1e-6
    )
    out = stage.apply(_cmd(torch.full((4, 2), 5.0, device=DEVICE)))
    assert torch.allclose(
        out.position_target[:2], torch.full((2, 2), -5.0, device=DEVICE), atol=1e-6
    )
    assert torch.allclose(
        out.position_target[2:], torch.full((2, 2), 3.0, device=DEVICE), atol=1e-6
    )
    out = stage.apply(_cmd(torch.full((4, 2), 6.0, device=DEVICE)))
    # Reset envs: raw 4.0 was overridden by the -5.0 default_target seed, so their history
    # is [-5.0, 5.0, 6.0] and lag 2 still returns -5.0.
    assert torch.allclose(
        out.position_target[:2], torch.full((2, 2), -5.0, device=DEVICE), atol=1e-6
    )
    assert torch.allclose(
        out.position_target[2:], torch.full((2, 2), 4.0, device=DEVICE), atol=1e-6
    )
    out = stage.apply(_cmd(torch.full((4, 2), 7.0, device=DEVICE)))
    assert torch.allclose(
        out.position_target[:2], torch.full((2, 2), 5.0, device=DEVICE), atol=1e-6
    )
    assert torch.allclose(
        out.position_target[2:], torch.full((2, 2), 5.0, device=DEVICE), atol=1e-6
    )
