#!/usr/bin/env python3
"""Check the teacher normalizer law difference between Replica and ORBIT.

Replica's rsl_rl ``EmpiricalNormalization.forward`` divides by
``std + eps`` (eps = 1e-2); ORBIT's ``_apply_teacher_normalization`` divides
by ``std``.  This script loads the frozen teacher checkpoint with
``weights_only=True`` (read-only) and the ORBIT task's ``teacher_walk``
contract normalization, compares the statistics, and evaluates the teacher
MLP under both normalization laws on a recorded observation (``--obs0-npz``,
key ``obs0``) or on the pinned initial 61-D observation when no npz is given.

Run with any Python that has torch (e.g. the ORBIT engine venv):

  python scripts/fidelity/normalizer_check.py --obs0-npz /tmp/fidelity/replica_teacher_500.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

EPS = 1e-2

HOME = [
    0.0, -0.0873, -0.4579, -0.0049, 0.4530, 0.3491, 0.3491,
    0.0, 0.0, 0.0, 0.0873, 0.4579, 0.0049, -0.4530,
]


def _default_obs0() -> np.ndarray:
    """Pinned standing-start teacher obs (joint_pos relative, twist (0.2,0,0))."""
    obs = np.zeros(61, dtype=np.float32)
    obs[5] = -1.0  # projected_gravity z
    obs[6:20] = 0.0  # joint_pos_rel at HOME
    obs[48] = 0.2  # velocity command x
    return obs


def _mlp_forward(state: dict, x: torch.Tensor) -> torch.Tensor:
    h = x
    for i, act in ((0, True), (2, True), (4, True), (6, False)):
        h = h @ state[f"mlp.{i}.weight"].T + state[f"mlp.{i}.bias"]
        if act:
            h = torch.nn.functional.elu(h)
    return h


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=(
            "/home/taeja/orbit-workspace/artifacts/prj_01M9Z3Q3995EJP12EP2D2H0MQ6/"
            "teachers/par_01MAGXY51G253AG95HF4TFB91E/v1/checkpoint.pt"
        ),
    )
    parser.add_argument(
        "--task-json",
        default="/home/taeja/orbit-workspace/logs-orw63/task_r5.json",
    )
    parser.add_argument("--contract-id", default="teacher_walk")
    parser.add_argument("--obs0-npz", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    ckpt = torch.load(Path(args.checkpoint), map_location="cpu", weights_only=True)
    state = ckpt["actor_state_dict"]
    mean_ck = state["obs_normalizer._mean"].reshape(-1).to(torch.float32)
    std_ck = state["obs_normalizer._std"].reshape(-1).to(torch.float32)

    task = json.loads(Path(args.task_json).read_text(encoding="utf-8"))
    contract = None
    for item in task.get("observation_contracts", []):
        if item.get("contract_id") == args.contract_id:
            contract = item
            break
    if contract is None:
        raise SystemExit(f"contract {args.contract_id!r} not found in {args.task_json}")
    norm = contract.get("normalization") or {}
    mean_or = torch.tensor(norm["mean"], dtype=torch.float32)
    std_or = torch.tensor(norm["std"], dtype=torch.float32)

    if args.obs0_npz:
        with np.load(args.obs0_npz, allow_pickle=False) as z:
            obs0 = np.asarray(z["obs0"], dtype=np.float32).reshape(-1)
        obs_source = str(args.obs0_npz)
    else:
        obs0 = _default_obs0()
        obs_source = "default pinned standing-start obs"
    if obs0.size != 61:
        raise SystemExit(f"obs0 has {obs0.size} dims, expected 61")
    x = torch.from_numpy(obs0).unsqueeze(0)

    x_replica = (x - mean_ck) / (std_ck + EPS)
    x_orbit = (x - mean_or) / std_or
    with torch.no_grad():
        a_replica = _mlp_forward(state, x_replica)
        a_orbit = _mlp_forward(state, x_orbit)

    result = {
        "checkpoint": str(Path(args.checkpoint)),
        "task_json": str(Path(args.task_json)),
        "contract_id": args.contract_id,
        "checkpoint_normalizer_stats_max_abs_diff_vs_contract": {
            "mean": float(torch.max(torch.abs(mean_ck - mean_or))),
            "std": float(torch.max(torch.abs(std_ck - std_or))),
        },
        "obs0_source": obs_source,
        "obs0_max_abs_value": float(torch.max(torch.abs(x))),
        "normalized_input_max_abs_diff": float(torch.max(torch.abs(x_replica - x_orbit))),
        "normalized_input_rms_diff": float(torch.sqrt(torch.mean((x_replica - x_orbit) ** 2))),
        "action_law_replica_std_plus_eps": a_replica.squeeze(0).tolist(),
        "action_law_orbit_std_only": a_orbit.squeeze(0).tolist(),
        "action_max_abs_diff": float(torch.max(torch.abs(a_replica - a_orbit))),
        "action_rms_diff": float(torch.sqrt(torch.mean((a_replica - a_orbit) ** 2))),
        "eps": EPS,
    }
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
