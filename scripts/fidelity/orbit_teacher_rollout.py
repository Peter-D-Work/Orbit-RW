#!/usr/bin/env python3
"""ORBIT-side flat-ground rollout of the frozen walking teacher.

Builds the ORBIT mjlab env from a TaskRevision JSON + compiled MJCF (read-only
workspace artifacts), pins the twist command and initial state, and records the
same arrays as ``replica_teacher_rollout.py``:

  root_pos, root_quat, joint_pos, joint_vel, projected_gravity, twist, action,
  reward, done  (one row per 20 ms control step)

Primary configuration: calibrated ``parametric_servo`` from ORW-63 section 1
with delay_steps=1 (20 ms, equal to Replica lag 4 physics steps) and the
task's DR events disabled for a nominal comparison.  Use --actuator-mode xml
for the task's default XML actuator, --delay-steps N, --keep-dr, or
--backlash-half-gap-rad to explore variants.

Run with the ORBIT engine venv Python.  Writes only --out; --out (and its
output_dir) is refused if the resolved path lies inside the ORBIT workspace or
the Replica checkout.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _env_name, _env_default in (
    ("PYTHONDONTWRITEBYTECODE", "1"),
    ("MPLCONFIGDIR", "/tmp/fidelity/mpl"),
    ("XDG_CACHE_HOME", "/tmp/fidelity/cache"),
    ("TORCH_EXTENSIONS_DIR", "/tmp/fidelity/torch_ext"),
    ("WARP_CACHE_PATH", "/tmp/fidelity/warp_cache"),
    ("TRITON_CACHE_DIR", "/tmp/fidelity/triton_cache"),
    ("TMPDIR", "/tmp/fidelity/tmp"),
):
    os.environ.setdefault(_env_name, _env_default)
    if _env_name != "PYTHONDONTWRITEBYTECODE":
        os.makedirs(os.environ[_env_name], exist_ok=True)

import argparse
import copy
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from actuator_models import ORBIT_CALIBRATED  # noqa: E402

FORBIDDEN_WRITE_ROOTS = (
    Path("/home/taeja/orbit-workspace").resolve(),
    Path("/home/taeja/microduck-replica").resolve(),
)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _patch_joint_pos_relative(env_cfg) -> int:
    """Make every joint_pos observation relative to the default pose (in-memory).

    Replica's actor obs term ``joint_pos`` is ``joint_pos_rel`` (q - HOME);
    ORBIT translate.joint_pos returns absolute q.  This oracle patch replaces
    the term function so we can separate the observation-contract gap from the
    actuator physics gap.  Returns the number of terms patched.
    """
    def joint_pos_rel(env, asset_cfg):
        asset = env.scene[asset_cfg.name]
        ids = asset_cfg.joint_ids
        return asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]

    patched = 0
    for group in env_cfg.observations.values():
        for term in group.terms.values():
            func = getattr(term, "func", None)
            if getattr(func, "__name__", "") == "joint_pos":
                term.func = joint_pos_rel
                patched += 1
    return patched


def _calibrated_servo(delay_steps: int, backlash_half_gap_rad: float | None) -> dict:
    model = {
        "name": "hd1910_m6",
        "target_names_expr": [".*"],
        "kind": "parametric_servo",
        "stiffness": ORBIT_CALIBRATED["stiffness"],
        "damping": ORBIT_CALIBRATED["damping"],
        "effort_limit": ORBIT_CALIBRATED["effort_limit"],
        "nominal_voltage": ORBIT_CALIBRATED["nominal_voltage"],
        "operating_voltage": ORBIT_CALIBRATED["operating_voltage"],
        "voltage_sag_resistance": ORBIT_CALIBRATED["voltage_sag_resistance"],
        "torque_constant": ORBIT_CALIBRATED["torque_constant"],
        "friction_viscous": ORBIT_CALIBRATED["friction_viscous"],
        "friction_coulomb": ORBIT_CALIBRATED["friction_coulomb"],
        "armature": ORBIT_CALIBRATED["armature"],
        "delay_steps": int(delay_steps),
    }
    if backlash_half_gap_rad is not None:
        model["backlash"] = {
            "mode": "deadband_hysteresis",
            "half_gap_rad": float(backlash_half_gap_rad),
        }
    return model


def _prepare_task(
    task: dict,
    *,
    twist: tuple[float, float, float],
    z0: float,
    actuator_mode: str,
    delay_steps: int,
    backlash_half_gap_rad: float | None,
    disable_dr: bool,
    pin_initial_state: bool,
) -> dict:
    t = copy.deepcopy(task)
    # Pin the velocity command; aux commands are zero already, keep head/body 0.
    for cmd in t.get("commands", []):
        if cmd.get("component_type") == "uniform_velocity":
            p = cmd.setdefault("params", {})
            p["lin_vel_x"] = [float(twist[0]), float(twist[0])]
            p["lin_vel_y"] = [float(twist[1]), float(twist[1])]
            p["ang_vel_z"] = [float(twist[2]), float(twist[2])]
            p["heading_command"] = False
        elif cmd.get("component_type") == "uniform_vector":
            p = cmd.setdefault("params", {})
            dim = int(p.get("dimension", len(p.get("low", []))))
            p["low"] = [0.0] * dim
            p["high"] = [0.0] * dim
    scene = t.setdefault("scene", {})
    scene["robot_init"] = dict(scene.get("robot_init") or {})
    pos = dict(scene["robot_init"].get("position") or {})
    pos["x"] = 0.0
    pos["y"] = 0.0
    pos["z"] = float(z0)
    scene["robot_init"]["position"] = pos
    # Task r5's scene.randomization is friction_range [0.7, 1.3] (per-env
    # all-geom friction at reset, translate.scene_friction_randomize) and
    # robot_xy_range [-0.2, 0.2]; clear both for the pinned nominal comparison.
    scene["randomization"] = {
        "friction_range": None,
        "gravity_z_range": None,
        "robot_xy_range": None,
    }
    if actuator_mode == "calibrated":
        scene["actuator_models"] = [
            _calibrated_servo(delay_steps, backlash_half_gap_rad)
        ]
    elif actuator_mode == "xml":
        scene.pop("actuator_models", None)
        if delay_steps > 0:
            raise SystemExit("xml actuator mode has no delay wrapper in this script")
    else:
        raise SystemExit(f"unknown actuator mode {actuator_mode}")
    if pin_initial_state:
        for event in t.get("events", []):
            if event.get("component_type") == "reset_joints":
                event.setdefault("params", {})["position_range"] = [0.0, 0.0]
    if disable_dr:
        from orbit_engine_mjlab.dr_params import nominal_evaluation_task

        t["randomization"] = []
        t = nominal_evaluation_task(t)
        if pin_initial_state:
            # pose_range offsets would move the root away from the pinned (0, 0, z0).
            for event in t.get("events", []):
                if event.get("component_type") == "reset_root_state":
                    (event.get("params") or {}).pop("pose_range", None)
    # Curriculum only changes commands / DR; evaluation protocol does not run it.
    t["curriculum"] = []
    return t


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workspace-root",
        default="/home/taeja/orbit-workspace",
    )
    parser.add_argument(
        "--task-json",
        default="/home/taeja/orbit-workspace/logs-orw63/task_r5.json",
    )
    parser.add_argument(
        "--compiled-mjcf",
        default=(
            "/home/taeja/orbit-workspace/artifacts/prj_01M9Z3Q3995EJP12EP2D2H0MQ6/"
            "models/mdl_01M9Z3Q4K8MMM4DKWC14HD4K4X/revisions/"
            "mrev_01MANH86VMAJ9ST4ESMBC4TY6G/compiled.xml"
        ),
    )
    parser.add_argument(
        "--model-assets-dir",
        default=(
            "/home/taeja/orbit-workspace/artifacts/prj_01M9Z3Q3995EJP12EP2D2H0MQ6/"
            "models/mdl_01M9Z3Q4K8MMM4DKWC14HD4K4X/original"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        default=(
            "/home/taeja/orbit-workspace/artifacts/prj_01M9Z3Q3995EJP12EP2D2H0MQ6/"
            "teachers/par_01MAGXY51G253AG95HF4TFB91E/v1/checkpoint.pt"
        ),
    )
    parser.add_argument("--policy-id", default="walk_teacher")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--twist", type=float, nargs=3, default=(0.2, 0.0, 0.0))
    parser.add_argument("--z0", type=float, default=0.12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--actuator-mode", choices=("calibrated", "xml"), default="calibrated")
    parser.add_argument("--delay-steps", type=int, default=1)
    parser.add_argument("--backlash-half-gap-rad", type=float, default=None)
    parser.add_argument("--keep-dr", action="store_true")
    parser.add_argument("--allow-reset-joints-jitter", action="store_true")
    parser.add_argument("--fall-height", type=float, default=0.05)
    parser.add_argument("--relative-joint-pos-obs", action="store_true")
    args = parser.parse_args()

    workspace_root = Path(args.workspace_root).resolve()
    out = Path(args.out).resolve()
    output_dir = out.parent
    forbidden = (*FORBIDDEN_WRITE_ROOTS, workspace_root)
    for candidate in (out, output_dir):
        for root in forbidden:
            if _is_within(candidate, root):
                raise SystemExit(
                    f"refusing to write inside a read-only tree: {candidate} is under {root}"
                )
    output_dir.mkdir(parents=True, exist_ok=True)
    import torch

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from orbit_engine_mjlab.evaluate import (
        _build_frozen_policy_artifact_policy,
        _require_group,
        _sample_observations,
    )
    from orbit_engine_mjlab.observation_contracts import (
        observation_group_name,
        policy_input_contract,
    )
    from orbit_engine_mjlab.ppo import build_ppo_runner_cfg
    from orbit_engine_mjlab.smoke_spec import SmokeSpec
    from orbit_engine_mjlab.translate import build_env_cfg

    task_raw = json.loads(Path(args.task_json).read_text(encoding="utf-8"))
    task = _prepare_task(
        task_raw,
        twist=tuple(args.twist),
        z0=args.z0,
        actuator_mode=args.actuator_mode,
        delay_steps=args.delay_steps,
        backlash_half_gap_rad=args.backlash_half_gap_rad,
        disable_dr=not args.keep_dr,
        pin_initial_state=not args.allow_reset_joints_jitter,
    )
    scene = task.get("scene") or {}
    reset = scene.setdefault("reset", {})
    reset["fall_height"] = float(args.fall_height)

    spec = SmokeSpec(
        workspace_root=workspace_root,
        compiled_mjcf_path=Path(args.compiled_mjcf).resolve(),
        task_revision=task,
        num_envs=1,
        max_iterations=1,
        seed=args.seed,
        resume_checkpoint=None,
        output_dir=output_dir,
        algorithm=None,
        raw={},
        model_assets_dir=Path(args.model_assets_dir).resolve(),
    )
    env_cfg = build_env_cfg(spec)
    patched_obs = 0
    if args.relative_joint_pos_obs:
        patched_obs = _patch_joint_pos_relative(env_cfg)
    env_cfg.seed = args.seed
    env_cfg.scene.num_envs = 1
    env_cfg.viewer.width = 640
    env_cfg.viewer.height = 360
    env_cfg.auto_reset = False

    env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode=None)
    raw_env = env
    raw_env.reset(seed=args.seed)
    sample_obs = _sample_observations(env)
    contract = policy_input_contract(task, policy_id=args.policy_id)
    group_name = observation_group_name(contract)
    group = _require_group(sample_obs, group_name=group_name, policy_id=args.policy_id)
    obs_dim = int(group.shape[-1])
    action_dim = int(env.action_manager.total_action_dim)
    raw = {
        "target": {"kind": "policy_artifact"},
        "normalization": contract.get("normalization") or {"mode": "none"},
        "network_architecture": {
            "actor_hidden_dims": [512, 256, 128],
            "activation": "elu",
        },
    }
    policy = _build_frozen_policy_artifact_policy(
        checkpoint=Path(args.checkpoint).resolve(),
        obs_dim=obs_dim,
        action_dim=action_dim,
        contract=contract,
        smoke=spec,
        raw=raw,
        group_name=group_name,
        policy_id=args.policy_id,
        device=args.device,
    )
    agent_cfg = build_ppo_runner_cfg(max_iterations=1, algorithm=None, seed=args.seed)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    robot = raw_env.scene["robot"]

    def read_state() -> dict:
        jp = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32)
        jv = robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32)
        if hasattr(robot.data, "root_link_pos_w"):
            root_pos = robot.data.root_link_pos_w[0].detach().cpu().numpy().astype(np.float32)
            root_quat = robot.data.root_link_quat_w[0].detach().cpu().numpy().astype(np.float32)
        else:
            root_pos = robot.data.body_link_pos_w[0, 0].detach().cpu().numpy().astype(np.float32)
            root_quat = robot.data.body_link_quat_w[0, 0].detach().cpu().numpy().astype(np.float32)
        if hasattr(robot.data, "projected_gravity_b"):
            imu = robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32)
        else:
            imu = np.zeros(3, dtype=np.float32)
        twist = raw_env.command_manager.get_command("twist")[0].detach().cpu().numpy().astype(np.float32)
        return {"joint_pos": jp, "joint_vel": jv, "root_pos": root_pos,
                "root_quat": root_quat, "projected_gravity": imu, "twist": twist}

    initial = read_state()
    try:
        obs0 = np.asarray(sample_obs[group_name][0].detach().cpu(), dtype=np.float32)
    except Exception:
        obs0 = np.zeros(0, dtype=np.float32)
    obs = _sample_observations(env)
    rows = {k: [] for k in ("joint_pos", "joint_vel", "root_pos", "root_quat",
                           "projected_gravity", "twist", "action", "reward", "done")}
    done_step = -1
    with torch.inference_mode():
        for step in range(1, args.steps + 1):
            act = policy(obs)
            act_np = act[0].detach().cpu().numpy().astype(np.float32) if hasattr(act, "detach") else np.asarray(act, dtype=np.float32)
            obs, reward, dones, _extras = env.step(act)
            state = read_state()
            for k in ("joint_pos", "joint_vel", "root_pos", "root_quat", "projected_gravity", "twist"):
                rows[k].append(state[k])
            rows["action"].append(act_np)
            r = reward.detach().cpu().numpy() if hasattr(reward, "detach") else np.asarray(reward)
            rows["reward"].append(float(np.asarray(r).reshape(-1)[0]))
            d = dones.detach().cpu().numpy() if hasattr(dones, "detach") else np.asarray(dones)
            done_val = float(np.asarray(d).reshape(-1)[0])
            rows["done"].append(done_val)
            if done_val > 0.5:
                done_step = step
                break

    payload = {
        "side": "orbit",
        "task_revision_id": task.get("revision_id"),
        "seed": args.seed,
        "steps_requested": args.steps,
        "steps_completed": len(rows["reward"]),
        "done_step": int(done_step),
        "disable_dr": not args.keep_dr,
        "actuator_mode": args.actuator_mode,
        "delay_steps": args.delay_steps,
        "backlash_half_gap_rad": -1.0 if args.backlash_half_gap_rad is None else args.backlash_half_gap_rad,
        "twist": list(args.twist),
        "z0": args.z0,
        "fall_height": args.fall_height,
        "relative_joint_pos_obs": bool(args.relative_joint_pos_obs),
        "relative_joint_pos_terms_patched": int(patched_obs),
        "obs0": obs0,
        "joint_names": list(robot.joint_names),
    }
    for key, value in initial.items():
        payload[f"initial_{key}"] = np.asarray(value)
    for k, v in rows.items():
        payload[k] = np.asarray(v)
    np.savez_compressed(out, **payload)
    print(f"saved {out} steps={len(rows['reward'])} done_step={done_step} "
          f"final_height={float(rows['root_pos'][-1][2]):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
