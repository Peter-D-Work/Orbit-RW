#!/usr/bin/env python3
"""Compare two teacher rollout npz files (Replica reference vs ORBIT).

Reports the first step where the trajectories diverge (action, joint position,
projected gravity, base height) and per-joint first-exceedance steps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


_NEEDED_KEYS = frozenset(
    {
        "side",
        "steps_completed",
        "done_step",
        "actuator_mode",
        "delay_steps",
        "relative_joint_pos_obs",
        "joint_pos",
        "projected_gravity",
        "root_pos",
        "action",
        "reward",
        "obs0",
        "joint_names",
    }
)


def _load(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        out = {}
        for key in z.files:
            if key not in _NEEDED_KEYS:
                continue
            value = z[key]
            if value.dtype == object:
                raise SystemExit(f"{path}: key {key!r} is an object array; regenerate the rollout")
            out[key] = value
        return out


def _done_step(value) -> int | None:
    if value is None:
        return None
    step = int(value)
    return None if step < 0 else step


def _first_above(values: np.ndarray, threshold: float) -> int | None:
    idx = np.where(values > threshold)[0]
    return int(idx[0]) + 1 if len(idx) else None


def compare(
    reference: dict,
    target: dict,
    thresholds: dict | None = None,
) -> dict:
    thresholds = thresholds or {
        "action_max": 0.05,
        "joint_pos": [0.05, 0.1, 0.2],
        "projected_gravity_l2": 0.05,
        "root_z_m": 0.01,
        "root_xy_m": 0.05,
    }
    n = min(len(target["joint_pos"]), len(reference["joint_pos"]))
    jp_r = reference["joint_pos"][:n]
    jp_t = target["joint_pos"][:n]
    g_r = reference["projected_gravity"][:n]
    g_t = target["projected_gravity"][:n]
    rp_r = reference["root_pos"][:n]
    rp_t = target["root_pos"][:n]
    a_r = reference["action"][:n]
    a_t = target["action"][:n]
    names = [str(x) for x in reference["joint_names"]]
    if [str(x) for x in target["joint_names"]] != names:
        raise SystemExit("joint order mismatch between rollouts")

    dq = np.abs(jp_t - jp_r)
    dg = np.linalg.norm(g_t - g_r, axis=1)
    dz = np.abs(rp_t[:, 2] - rp_r[:, 2])
    dxy = np.linalg.norm(rp_t[:, :2] - rp_r[:, :2], axis=1)
    da = np.abs(a_t - a_r)
    dq_max = dq.max(axis=1)

    rp_r_full = reference["root_pos"]
    rp_t_full = target["root_pos"]
    out = {
        "steps_compared": n,
        "reference": {
            "side": str(reference["side"]),
            "steps_completed": int(reference["steps_completed"]),
            "done_step": _done_step(reference.get("done_step", -1)),
            "full_min_root_z_m": round(float(rp_r_full[:, 2].min()), 5),
            "full_final_root_z_m": round(float(rp_r_full[-1, 2]), 5),
            "min_root_z_m_over_compared_steps": round(float(rp_r[:, 2].min()), 5),
            "final_root_z_m_over_compared_steps": round(float(rp_r[-1, 2]), 5),
        },
        "target": {
            "side": str(target["side"]),
            "steps_completed": int(target["steps_completed"]),
            "done_step": _done_step(target.get("done_step", -1)),
            "actuator_mode": str(target.get("actuator_mode", "")),
            "delay_steps": int(target.get("delay_steps", -1)),
            "relative_joint_pos_obs": bool(target.get("relative_joint_pos_obs", False)),
            "full_min_root_z_m": round(float(rp_t_full[:, 2].min()), 5),
            "full_final_root_z_m": round(float(rp_t_full[-1, 2]), 5),
            "min_root_z_m_over_compared_steps": round(float(rp_t[:, 2].min()), 5),
            "final_root_z_m_over_compared_steps": round(float(rp_t[-1, 2]), 5),
        },
        "first_divergence_step": {
            "action_max_gt_threshold": _first_above(da.max(axis=1), thresholds["action_max"]),
            "projected_gravity_l2_gt_threshold": _first_above(dg, thresholds["projected_gravity_l2"]),
            "root_z_gt_threshold": _first_above(dz, thresholds["root_z_m"]),
            "root_xy_gt_threshold": _first_above(dxy, thresholds["root_xy_m"]),
            "action_step1_max_diff": round(float(da[0].max()), 5),
            "joint_pos_step1_max_diff": round(float(dq[0].max()), 5),
        },
        "joint_pos_thresholds": {},
        "peak_differences": {
            "joint_pos_max_rad": round(float(dq.max()), 5),
            "projected_gravity_l2_max": round(float(dg.max()), 5),
            "root_z_max_m": round(float(dz.max()), 5),
            "action_max": round(float(da.max()), 5),
            "final_joint_pos_max_rad": round(float(dq[-1].max()), 5),
        },
        "per_joint_first_step": [],
    }
    for thr in thresholds["joint_pos"]:
        step = _first_above(dq_max, thr)
        joint = None
        value = None
        if step is not None:
            j = int(np.argmax(dq[step - 1]))
            joint = names[j]
            value = round(float(dq[step - 1, j]), 5)
        out["joint_pos_thresholds"][f"gt_{thr}_rad"] = {"step": step, "joint": joint, "diff": value}
    for j, name in enumerate(names):
        out["per_joint_first_step"].append(
            {
                "joint": name,
                "first_step_gt_0p05": _first_above(dq[:, j], 0.05),
                "first_step_gt_0p10": _first_above(dq[:, j], 0.10),
                "max_abs_diff_rad": round(float(dq[:, j].max()), 5),
                "final_abs_diff_rad": round(float(dq[-1, j]), 5),
            }
        )
    obs_r = np.asarray(reference.get("obs0", []), dtype=np.float32)
    obs_t = np.asarray(target.get("obs0", []), dtype=np.float32)
    if obs_r.size and obs_r.size == obs_t.size:
        diff = np.abs(obs_t - obs_r)
        out["initial_obs_max_diff"] = round(float(diff.max()), 6)
        out["initial_obs_argmax"] = int(np.argmax(diff))
    for key in ("reward",):
        if key in reference and key in target and len(reference[key]) >= 1 and len(target[key]) >= 1:
            out["mean_reward_over_compared_steps"] = {
                "reference": round(float(np.mean(reference[key][:n])), 6),
                "target": round(float(np.mean(target[key][:n])), 6),
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    ref = _load(args.reference)
    tgt = _load(args.target)
    result = compare(ref, tgt)
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
