#!/usr/bin/env python3
"""Replica-side flat-ground rollout of the frozen walking teacher (read-only).

Run with the Replica training venv Python.  The script imports the Replica
task package to build the *in-memory* environment config, but never writes to
the Replica checkout: it disables bytecode writing (sys.dont_write_bytecode)
and defaults PYTHONDONTWRITEBYTECODE and the Warp/Torch/matplotlib caches to
/tmp before importing numpy/torch/mjlab, so a plain rerun cannot write .pyc or
caches into the Replica tree or its venv.  The ``--out`` path is refused if it
resolves inside /home/taeja/microduck-replica.

What is recorded per 20 ms control step (matching the ORBIT rollout script):
root position/quaternion, joint positions/velocities, projected gravity,
twist/head/body commands, reward and done flag.

Default config: Replica `Mjlab-Velocity-Flat-MicroDuck-HD1910` (play=True,
robot_walk.xml, FeetechBamActuatorCfg from 1910_m6.json, 5 ms timestep,
decimation 4), fixed twist (0.2, 0, 0), standing HOME pose, root at
(0, 0, 0.12) yaw 0, DR and push events disabled so the trajectory isolates
actuator/contact physics.  Use --keep-dr to keep the Replica benchmark DR.
"""

from __future__ import annotations

import os
import sys

# Safety: this script runs with the Replica venv Python.  Never let imports or
# caches write into the Replica checkout or its .venv.  Must happen before any
# third-party import.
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
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPLICA_ROOT = Path("/home/taeja/microduck-replica").resolve()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _pin_commands(cfg, twist, resample_s: float = 60.0) -> None:
    cmd = cfg.commands["twist"]
    cmd.ranges.lin_vel_x = (float(twist[0]), float(twist[0]))
    cmd.ranges.lin_vel_y = (float(twist[1]), float(twist[1]))
    cmd.ranges.ang_vel_z = (float(twist[2]), float(twist[2]))
    cmd.resampling_time_range = (resample_s, resample_s)
    for attr in (
        "rel_standing_envs",
        "rel_heading_envs",
        "rel_world_envs",
        "rel_forward_envs",
        "init_velocity_prob",
        "rel_turn_in_place_envs",
    ):
        if hasattr(cmd, attr):
            setattr(cmd, attr, 0.0)
    if hasattr(cmd, "heading_command"):
        cmd.heading_command = False
    if hasattr(cmd.ranges, "heading"):
        cmd.ranges.heading = None
    for name in ("head_pose", "body_pose"):
        if name in cfg.commands:
            c = cfg.commands[name]
            c.ranges = tuple((0.0, 0.0) for _ in range(len(c.ranges)))
            c.resampling_time_range = (resample_s, resample_s)
    for cur in ("standing_envs", "head_pose_range", "body_pose_range"):
        cfg.curriculum.pop(cur, None)


def _pin_initial_state(cfg, z0: float) -> None:
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "z": (z0, z0),
        "yaw": (0.0, 0.0),
    }
    # Replica's reset_robot_joints already uses (0, 0) offset from HOME.


def _disable_dr(cfg) -> None:
    # Curricula mutate the DR events above (and command ranges); with DR off
    # they would also reference removed event terms.  Clear them for a fixed
    # nominal rollout.
    cfg.curriculum.clear()
    for name in (
        "push_robot",
        "foot_friction",
        "encoder_bias",
        "base_com",
        "randomize_com",
        "randomize_head_com",
        "randomize_mass_inertia",
        "randomize_joint_friction",
        "randomize_joint_damping",
        "randomize_armature",
    ):
        cfg.events.pop(name, None)
    for group in ("actor", "critic"):
        if group not in cfg.observations:
            continue
        for term in cfg.observations[group].terms.values():
            if hasattr(term, "noise"):
                term.noise = None
            if isinstance(getattr(term, "params", None), dict) and "max_angle_deg" in term.params:
                term.params["max_angle_deg"] = 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--replica-training-root",
        default="/home/taeja/microduck-replica/software/training",
    )
    parser.add_argument("--task-id", default="Mjlab-Velocity-Flat-MicroDuck-HD1910")
    parser.add_argument(
        "--checkpoint",
        default=(
            "/home/taeja/microduck-replica/software/training/logs/rsl_rl/"
            "microduck_hd1910_velocity/2026-12-10_10-11-54_studio_2d2a09bd7675/"
            "model_20000.pt"
        ),
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--twist", type=float, nargs=3, default=(0.2, 0.0, 0.0))
    parser.add_argument("--z0", type=float, default=0.12)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--keep-dr", action="store_true")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    if _is_within(out, REPLICA_ROOT) or _is_within(out, Path(args.replica_training_root)):
        raise SystemExit(f"refusing to write inside the Replica checkout: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    train_root = Path(args.replica_training_root).resolve()
    sys.path.insert(0, str(train_root / "src"))
    import torch

    import mjlab.tasks  # noqa: F401
    import mjlab_microduck.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.torch import configure_torch_backends

    configure_torch_backends()
    cfg = deepcopy(load_env_cfg(args.task_id, play=True))
    cfg.seed = args.seed
    cfg.scene.num_envs = 1
    cfg.auto_reset = False
    _pin_commands(cfg, args.twist)
    _pin_initial_state(cfg, args.z0)
    if not args.keep_dr:
        _disable_dr(cfg)

    agent_cfg = load_rl_cfg(args.task_id)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode=None)
    raw_env = env
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(args.task_id) or MjlabOnPolicyRunner
    agent = asdict(agent_cfg)
    if isinstance(agent.get("algorithm"), dict) and "bc_cfg" in agent["algorithm"]:
        agent["algorithm"]["bc_cfg"] = None
    runner = runner_cls(env, agent, device=args.device)
    runner.load(str(Path(args.checkpoint).resolve()), map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    if hasattr(raw_env, "common_step_counter"):
        raw_env.common_step_counter = 0

    robot = raw_env.scene["robot"]
    raw_env.reset(seed=args.seed)
    obs = env.get_observations()

    def read_state() -> dict:
        jp = robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float32)
        jv = robot.data.joint_vel[0].detach().cpu().numpy().astype(np.float32)
        root_pos = robot.data.root_link_pos_w[0].detach().cpu().numpy().astype(np.float32)
        root_quat = robot.data.root_link_quat_w[0].detach().cpu().numpy().astype(np.float32)
        imu = robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32)
        twist = raw_env.command_manager.get_command("twist")[0].detach().cpu().numpy().astype(np.float32)
        return {"joint_pos": jp, "joint_vel": jv, "root_pos": root_pos,
                "root_quat": root_quat, "projected_gravity": imu, "twist": twist}

    initial = read_state()
    try:
        obs0 = obs["actor"][0].detach().cpu().numpy().astype(np.float32)
    except Exception:
        obs0 = np.zeros(0, dtype=np.float32)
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
        "side": "replica",
        "task_id": args.task_id,
        "seed": args.seed,
        "steps_requested": args.steps,
        "steps_completed": len(rows["reward"]),
        "done_step": int(done_step),
        "disable_dr": not args.keep_dr,
        "twist": list(args.twist),
        "z0": args.z0,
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
