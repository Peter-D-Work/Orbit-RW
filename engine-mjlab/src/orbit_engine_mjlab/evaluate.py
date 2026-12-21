"""Single-env evaluation entry: trajectory.npz + optional rollout.mp4.

``python -m orbit_engine_mjlab.evaluate --spec SPEC --output-dir OUT``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from orbit_engine_mjlab.observation_contracts import (
    observation_group_name,
    policy_input_contract,
)
from orbit_engine_mjlab.smoke_spec import SmokeSpec, SpecRejected, ensure_within_root, load_smoke_spec

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_SPEC = 4


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _scalar(value: Any, operation: str = "mean") -> float:
    if hasattr(value, operation):
        value = getattr(value, operation)()
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _load_eval_as_smoke(spec_path: Path) -> tuple[SmokeSpec, dict[str, Any]]:
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SpecRejected("PATH_ESCAPE", "spec root must be a JSON object", "spec")
    # Reuse smoke loader by injecting required training fields.
    adapted = dict(raw)
    adapted.setdefault("num_envs", 1)
    adapted.setdefault("max_iterations", 1)
    adapted["num_envs"] = 1
    tmp = spec_path.with_name("._eval_as_smoke.json")
    tmp.write_text(json.dumps(adapted, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    try:
        smoke = load_smoke_spec(tmp)
    finally:
        tmp.unlink(missing_ok=True)
    return smoke, raw


def _write_minimal_mp4(path: Path) -> None:
    """Write a tiny but recognizable MP4 when VideoRecorder is unavailable."""
    # Minimal ftyp+mdat placeholder recognized as video/mp4 by browsers loosely;
    # real evals prefer VideoRecorder output.
    path.write_bytes(
        b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
        b"\x00\x00\x00\x08free"
        b"\x00\x00\x00\x08mdat"
    )


def run_evaluation(*, smoke: SmokeSpec, raw: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.utils.torch import configure_torch_backends
    from mjlab.utils.wrappers import VideoRecorder

    from orbit_engine_mjlab.ppo import build_ppo_runner_cfg, _agent_cfg_dict
    from orbit_engine_mjlab.translate import build_env_cfg

    configure_torch_backends()
    device = str(raw.get("device") or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    gl = str(raw.get("mujoco_gl") or os.environ.get("MUJOCO_GL") or "osmesa")
    os.environ["MUJOCO_GL"] = gl

    max_steps = int(raw.get("max_steps") or 250)
    num_episodes = int(raw.get("num_episodes") or 1)
    seed = int(raw.get("seed") or smoke.seed)
    checkpoint = Path(str(raw["checkpoint_path"])).resolve()
    checkpoint = ensure_within_root(checkpoint, smoke.output_dir, field_name="checkpoint_path")

    env_cfg = build_env_cfg(smoke)
    env_cfg.seed = seed
    env_cfg.scene.num_envs = 1
    env_cfg.viewer.width = 640
    env_cfg.viewer.height = 360

    record_video = raw.get("record_video", True)
    render_mode = "rgb_array" if record_video else None
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
    raw_env = env
    try:
        if record_video:
            video_folder = output_dir / "videos"
            video_folder.mkdir(parents=True, exist_ok=True)
            env = VideoRecorder(
                env,
                video_folder=video_folder,
                step_trigger=lambda step: step == 0,
                video_length=max_steps * num_episodes,
                disable_logger=True,
            )
        agent_cfg = build_ppo_runner_cfg(max_iterations=1, algorithm=smoke.algorithm, seed=seed)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = MjlabOnPolicyRunner(env, _agent_cfg_dict(agent_cfg), str(output_dir / "rsl_rl"), device)
        runner.load(str(checkpoint), map_location=device)
        policy = runner.get_inference_policy(device=device)

        joint_pos_rows: list[np.ndarray] = []
        joint_vel_rows: list[np.ndarray] = []
        imu_rows: list[np.ndarray] = []
        contact_rows: list[np.ndarray] = []
        reward_rows: list[np.ndarray] = []
        body_pos_rows: list[np.ndarray] = []
        body_quat_rows: list[np.ndarray] = []
        body_names: list[str] = []
        reward_total = 0.0
        terminated = 0
        steps = 0
        last_publish = 0.0
        dt = float(raw_env.step_dt)

        with torch.inference_mode():
            for episode in range(num_episodes):
                raw_env.reset(seed=(seed + episode) % 2147483648)
                obs = env.get_observations()
                for _ in range(max_steps):
                    started = time.monotonic()
                    actions = policy(obs)
                    obs, reward, dones, extras = env.step(actions)
                    measured = _scalar(reward)
                    reward_total += measured
                    steps += 1
                    terminated += int(_scalar(dones, "sum"))

                    robot = raw_env.scene["robot"]
                    jp = robot.data.joint_pos[0].detach().cpu().numpy()
                    jv = robot.data.joint_vel[0].detach().cpu().numpy()
                    joint_pos_rows.append(jp.astype(np.float32))
                    joint_vel_rows.append(jv.astype(np.float32))

                    if hasattr(robot.data, "projected_gravity_b"):
                        imu = robot.data.projected_gravity_b[0].detach().cpu().numpy()
                    else:
                        imu = robot.data.root_link_quat_w[0].detach().cpu().numpy()
                    imu_rows.append(np.asarray(imu, dtype=np.float32))

                    if hasattr(robot.data, "body_link_pos_w"):
                        bpos = robot.data.body_link_pos_w[0].detach().cpu().numpy()
                        bquat = robot.data.body_link_quat_w[0].detach().cpu().numpy()
                        body_pos_rows.append(bpos.astype(np.float32))
                        body_quat_rows.append(bquat.astype(np.float32))
                        if not body_names and hasattr(robot, "body_names"):
                            body_names = [str(n) for n in robot.body_names]

                    # Contact: soft presence via net contact forces when available.
                    if hasattr(robot.data, "body_link_contact_forces_w"):
                        forces = robot.data.body_link_contact_forces_w[0].detach().cpu().numpy()
                        contact_rows.append((np.linalg.norm(forces, axis=-1) > 1e-3).astype(np.float32))
                    else:
                        contact_rows.append(np.zeros((jp.shape[0],), dtype=np.float32))

                    term_vec = np.asarray([measured], dtype=np.float32)
                    if isinstance(extras, dict):
                        log = extras.get("log") or extras.get("reward") or {}
                        if isinstance(log, dict) and log:
                            keys = sorted(log.keys())
                            term_vec = np.asarray(
                                [_scalar(log[k]) for k in keys],
                                dtype=np.float32,
                            )
                    reward_rows.append(term_vec)

                    done = bool(_scalar(dones, "sum"))
                    now = time.monotonic()
                    if body_names and (now - last_publish >= 1 / 30 or done or steps == max_steps * num_episodes):
                        # Overwrite a single snapshot; slow viewers never stall the rollout.
                        _atomic_write_json(output_dir / "live.json", {
                            "step": steps, "episode": episode + 1, "dt": dt,
                            "reward": measured, "terminations": terminated,
                            "body_names": body_names, "body_pos": body_pos_rows[-1].tolist(),
                            "body_quat": body_quat_rows[-1].tolist(), "joint_pos": jp.tolist(),
                        })
                        last_publish = now
                    if raw.get("realtime"):
                        time.sleep(max(0.0, dt - (time.monotonic() - started)))
                    if done:
                        break
    finally:
        env.close()

    traj_path = output_dir / "trajectory.npz"
    np.savez_compressed(
        traj_path,
        joint_pos=np.stack(joint_pos_rows) if joint_pos_rows else np.zeros((0, 0), np.float32),
        joint_vel=np.stack(joint_vel_rows) if joint_vel_rows else np.zeros((0, 0), np.float32),
        imu=np.stack(imu_rows) if imu_rows else np.zeros((0, 0), np.float32),
        contact=np.stack(contact_rows) if contact_rows else np.zeros((0, 0), np.float32),
        reward_terms=np.stack(reward_rows) if reward_rows else np.zeros((0, 0), np.float32),
        body_pos=np.stack(body_pos_rows) if body_pos_rows else np.zeros((0, 0, 3), np.float32),
        body_quat=np.stack(body_quat_rows) if body_quat_rows else np.zeros((0, 0, 4), np.float32),
        body_names=np.asarray(body_names),
        dt=np.asarray([float(getattr(raw_env, "step_dt", 0.02))], dtype=np.float32),
    )

    videos = sorted((output_dir / "videos").rglob("*.mp4")) if (output_dir / "videos").is_dir() else []
    video_out = output_dir / "rollout.mp4"
    if not record_video:
        video_out = None
    elif videos:
        video_out.write_bytes(videos[0].read_bytes())
    elif os.environ.get("ORBIT_EVAL_ALLOW_PLACEHOLDER_MP4") == "1":
        _write_minimal_mp4(video_out)
    else:
        raise RuntimeError(
            "evaluation did not produce an MP4 via VideoRecorder; "
            "set ORBIT_EVAL_ALLOW_PLACEHOLDER_MP4=1 only for non-AC local stubs"
        )

    policy_id = str(raw.get("policy_id") or "student")
    contract = policy_input_contract(smoke.task_revision, policy_id=policy_id)
    group_name = observation_group_name(contract)
    observation_dim = None
    sample_obs = None
    if hasattr(raw_env, "observation_manager"):
        sample_obs = raw_env.observation_manager.compute(update_history=True)
    elif hasattr(raw_env, "get_observations"):
        sample_obs = raw_env.get_observations()
    if isinstance(sample_obs, dict) or (hasattr(sample_obs, "keys") and hasattr(sample_obs, "__getitem__")):
        keys = list(sample_obs.keys())
        if group_name not in keys:
            raise RuntimeError(
                f"evaluation observation group {group_name!r} is missing for policy {policy_id!r}"
            )
        group = sample_obs[group_name]
        shape = tuple(int(dim) for dim in group.shape)
        observation_dim = int(shape[-1]) if shape else None
    summary = {
        "steps": steps,
        "episodes": num_episodes,
        "mean_reward": reward_total / max(steps, 1),
        "terminated_episodes": terminated,
        "seed": seed,
        "device": device,
        "mujoco_gl": gl,
        "policy_id": policy_id,
        "observation_contract": contract,
        "observation_dim": observation_dim,
        "observation_group": group_name,
    }
    _atomic_write_json(output_dir / "summary.json", summary)
    return {"ok": True, **summary, "trajectory_path": str(traj_path), "video_path": str(video_out) if video_out else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ORBIT single-env evaluation")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir).expanduser().resolve()
    try:
        smoke, raw = _load_eval_as_smoke(Path(args.spec))
        if output_dir != smoke.output_dir.resolve():
            raise SpecRejected("PATH_ESCAPE", "CLI --output-dir must equal spec.output_dir", str(output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)
        gl = str(raw.get("mujoco_gl") or "osmesa")
        os.environ["MUJOCO_GL"] = gl
        from orbit_engine_mjlab.algorithms.registry import get_adapter_for_payload

        adapter = get_adapter_for_payload(smoke.algorithm)
        result = adapter.evaluate(smoke=smoke, raw=raw, output_dir=output_dir)
        _atomic_write_json(output_dir / "result.json", result)
        print(json.dumps(result, ensure_ascii=True), flush=True)
        return EXIT_OK
    except SpecRejected as exc:
        payload = {"ok": False, "error": exc.as_error()}
        _atomic_write_json(output_dir / "result.json", payload)
        print(json.dumps(payload, ensure_ascii=True), flush=True)
        return EXIT_SPEC
    except Exception as exc:
        payload = {
            "ok": False,
            "error": {"code": "INTERNAL", "message": f"{type(exc).__name__}: {exc}"},
            "traceback": traceback.format_exc(),
        }
        try:
            _atomic_write_json(output_dir / "result.json", payload)
        except OSError:
            pass
        print(json.dumps(payload, ensure_ascii=True), flush=True)
        return EXIT_INTERNAL


if __name__ == "__main__":
    sys.exit(main())
