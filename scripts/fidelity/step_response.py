#!/usr/bin/env python3
"""Per-joint step response: Replica FeetechBam (BAM M6) vs ORBIT parametric_servo.

Runs a deterministic MuJoCo (CPU) simulation of the HD1910 robot with a fixed
base ("suspended", no ground contacts) and compares the two actuator laws on
the same model, same initial pose (HOME) and same target step (+0.2 rad):

  * ``single_joint``: joint i steps +0.2 rad, the other 13 joints hold HOME.
  * ``suspended``: all 14 joints step +0.2 rad at the same time.

The Replica BAM model writes its friction budget into ``dof_frictionloss`` /
``dof_damping`` each 5 ms physics step and uses the stiff friction constraint
(``solreffriction`` = (-5e4, -2e2)), as in ``bam/mjlab.py``.  The ORBIT side
uses the calibrated ``parametric_servo`` parameters from
docs/reports/m6-hd1910-p1-e2e-validation.md section 1, keeps the XML
frictionloss (0.0048) and damping 0 (model r2), and uses whole-control-step
delay with decimation 4 (20 ms per delay step).

Delays compared at equal latency: Replica lag 4 physics steps (20 ms) vs ORBIT
delay_steps 1 control step (20 ms).  Replica lag 3 and 6 (15 ms, 30 ms) and
ORBIT delay 0 and 2 are also reported.

All reported metrics (including the latency variants) subtract each side's
all-HOME baseline trajectory for the same horizon.

Solver note: this offline CPU comparison runs both sides with integrator
``implicitfast`` and the Replica velocity-env solver settings (iterations=10,
ls_iterations=20).  The live ORBIT env uses mjlab defaults (iterations=100,
ls_iterations=50), so the solver-iteration difference between the two real
envs is not modeled here.

Only reads the MJCF and the BAM JSON; writes only the requested --out JSON.
Requires the MuJoCo Python package (engine-mjlab venv has 4.1.0).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from actuator_models import (  # noqa: E402
    ORBIT_XML_FRICTIONLOSS,
    ORBIT_CALIBRATED,
    ReplicaBamM6,
    OrbitParametricServo,
    load_bam_params,
)

HOME = {
    "left_hip_yaw": 0.0,
    "left_hip_roll": -0.0873,
    "left_hip_pitch": -0.4579,
    "left_knee": -0.0049,
    "left_ankle": 0.4530,
    "neck_pitch": 0.3491,
    "head_pitch": 0.3491,
    "head_yaw": 0.0,
    "head_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_hip_roll": 0.0873,
    "right_hip_pitch": 0.4579,
    "right_knee": 0.0049,
    "right_ankle": -0.4530,
}
JOINT_ORDER = list(HOME)

BAM_ARM = 0.0017819049974475338
BAM_STIFF_SOLREF = [-5.0e4, -2.0e2]
BAM_STIFF_SOLIMP = [0.99, 0.9999, 0.001, 0.5, 2.0]
ORBIT_DECIMATION = 4
DT = 0.005


def build_model(xml_path: str, side: str) -> tuple[mujoco.MjModel, list[str], np.ndarray]:
    """Compile a fixed-base copy of the robot model with side-specific joint fields."""
    spec = mujoco.MjSpec.from_file(xml_path)
    free = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_FREE]
    for joint in free:
        spec.delete(joint)
    # The XML position actuators are replaced at runtime by both actuator
    # implementations; remove them so only our torque law acts.
    for act in list(spec.actuators):
        spec.delete(act)
    names: list[str] = []
    for joint in spec.joints:
        if joint.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        names.append(joint.name)
        joint.armature = BAM_ARM
        joint.damping = np.zeros((3, 1))
        if side == "replica":
            joint.frictionloss = 0.0
            joint.solref_friction = np.array(BAM_STIFF_SOLREF, dtype=float)
            joint.solimp_friction = np.array(BAM_STIFF_SOLIMP, dtype=float)
        elif side == "orbit":
            joint.frictionloss = ORBIT_XML_FRICTIONLOSS
        else:
            raise ValueError(side)
    model = spec.compile()
    model.opt.timestep = DT
    model.opt.gravity[:] = (0.0, 0.0, -9.81)
    # Both mjlab envs use integrator="implicitfast", pyramidal cone, Newton solver.
    # Solver iterations here use Replica's velocity-env values (10/20) for BOTH
    # sides; the live ORBIT env uses mjlab defaults (100/50).
    model.opt.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    model.opt.iterations = 10
    model.opt.ls_iterations = 20
    return model, names, np.array([HOME[n] for n in names], dtype=np.float64)


def _friction_constraint_force(data: mujoco.MjData, nv: int) -> np.ndarray:
    out = np.zeros(nv, dtype=np.float64)
    friction_type = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
    for row in range(int(data.nefc)):
        if int(data.efc_type[row]) == friction_type:
            out[int(data.efc_id[row])] += float(data.efc_force[row])
    return out


def simulate(
    xml_path: str,
    bam_params: dict,
    *,
    side: str,
    delay: int,
    step_joints: list[str],
    delta: float = 0.2,
    pre_roll_steps: int = 20,
    post_steps: int = 200,
) -> dict:
    """Simulate one side and return trajectories and per-joint metrics."""
    model, names, home = build_model(xml_path, side)
    data = mujoco.MjData(model)
    n = len(names)
    assert names == JOINT_ORDER, (names, JOINT_ORDER)
    dofs = np.array([model.jnt_dofadr[model.joint(name).id] for name in names], dtype=int)
    data.qpos[:] = home
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    if side == "replica":
        act = ReplicaBamM6(params=bam_params, vin=7.7, vin_drop_gain=0.1, dt=DT)
    else:
        act = OrbitParametricServo(**ORBIT_CALIBRATED)

    raw = home.copy()
    stepped = np.zeros(n, dtype=bool)
    for name in step_joints:
        stepped[names.index(name)] = True
    step_target = home + np.where(stepped, delta, 0.0)
    home_target = home.copy()

    prev_motor_torque = np.zeros(n, dtype=np.float64)
    replica_buffer: list[np.ndarray] = []
    orbit_raw_history: list[np.ndarray] = []
    step_index = pre_roll_steps
    total_steps = pre_roll_steps + post_steps

    q_hist = np.zeros((total_steps, n))
    dq_hist = np.zeros((total_steps, n))
    tau_hist = np.zeros((total_steps, n))
    fl_hist = np.zeros((total_steps, n))
    t_hist = np.zeros(total_steps)

    for k in range(total_steps):
        raw = step_target if k >= step_index else home_target
        q = data.qpos[dofs].copy()
        dq = data.qvel[dofs].copy()

        if side == "replica":
            replica_buffer.append(raw.copy())
            idx = max(0, len(replica_buffer) - 1 - delay)
            delayed = replica_buffer[idx]
            qfrc_friction = _friction_constraint_force(data, model.nv)
            external = (
                -data.qfrc_bias[dofs] + data.qfrc_constraint[dofs] - qfrc_friction[dofs]
            )
            torque = act.torque(
                q,
                dq,
                delayed,
                prev_motor_torque,
                external,
                float(np.abs(prev_motor_torque).sum()),
            )
            frictionloss, damping = act.friction_budget(dq, prev_motor_torque, external)
            model.dof_frictionloss[dofs] = frictionloss
            model.dof_damping[dofs] = damping
            fl_hist[k] = frictionloss
        else:
            cs = k // ORBIT_DECIMATION
            if k % ORBIT_DECIMATION == 0:
                orbit_raw_history.append(raw.copy())
            if cs >= delay:
                delayed = orbit_raw_history[cs - delay]
            else:
                delayed = home_target
            torque = act.torque(q, dq, delayed)
            fl_hist[k] = ORBIT_XML_FRICTIONLOSS
        q_hist[k] = q
        dq_hist[k] = dq
        tau_hist[k] = torque
        t_hist[k] = k * DT
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[dofs] = torque
        mujoco.mj_step(model, data)
        prev_motor_torque = torque.copy()

    return {
        "names": names,
        "q": q_hist,
        "dq": dq_hist,
        "tau": tau_hist,
        "frictionloss": fl_hist,
        "t": t_hist,
        "step_index": step_index,
        "delta": delta,
    }


def metrics_for_joint(sim: dict, j: int, step_index: int) -> dict:
    names = sim["names"]
    delta = sim["delta"]
    q = sim["q"][:, j]
    dq = sim["dq"][:, j]
    tau = sim["tau"][:, j]
    fl = sim["frictionloss"][:, j]
    t = sim["t"]
    q0 = q[step_index]
    target = q0 + delta
    post = slice(step_index, None)
    qp = q[post]
    dqp = dq[post]
    tp = tau[post]
    tt = t[post] - t[step_index]
    moved = np.abs(qp - q0) > 1e-5
    first_motion = float(tt[np.argmax(moved)]) if moved.any() else math.nan
    q_final = float(qp[-1])
    sse = q_final - target
    achieved = q_final - q0
    rise = math.nan
    if abs(achieved) > 1e-4:
        sign = 1.0 if achieved > 0 else -1.0
        progress = (qp - q0) * sign
        above10 = progress >= 0.1 * abs(achieved)
        above90 = progress >= 0.9 * abs(achieved)
        if above10.any() and above90.any():
            t10 = float(tt[np.argmax(above10)])
            t90 = float(tt[np.argmax(above90)])
            rise = t90 - t10
    peak = float(np.max(qp - q0))
    # Overshoot past the commanded +delta (gravity-loaded joints can settle
    # beyond the command; that shows up here and in sse_vs_command_rad).
    overshoot_pct = max(0.0, (peak - delta) / delta * 100.0) if delta > 0 else 0.0
    within = np.abs(qp - q_final) <= 0.02 * max(abs(achieved), 1e-3)
    settle = math.nan
    if within.any():
        bad = np.where(~within)[0]
        k_settle = int(bad[-1]) + 1 if bad.size else 0
        if k_settle < len(within):
            settle = float(tt[k_settle])
    return {
        "joint": names[j],
        "rise_t10_t90_s": None if not math.isfinite(rise) else round(rise, 4),
        "settling_2pct_s": None if not math.isfinite(settle) else round(settle, 4),
        "overshoot_pct": round(overshoot_pct, 2),
        "achieved_delta_rad": round(achieved, 5),
        "sse_vs_command_rad": round(sse, 5),
        "first_motion_s": None if not math.isfinite(first_motion) else round(first_motion, 4),
        "peak_velocity_rad_s": round(float(np.max(np.abs(dqp))), 4),
        "final_velocity_rad_s": round(float(dqp[-1]), 5),
        "peak_torque_nm": round(float(np.max(np.abs(tp))), 4),
        "final_torque_nm": round(float(tp[-1]), 4),
        "frictionloss_rest_nm": round(float(fl[step_index]), 5),
        "frictionloss_ss_nm": round(float(fl[-1]), 5),
        "final_q_rad": round(q_final, 5),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-xml",
        default=(
            "/home/taeja/microduck-replica/software/training/src/"
            "mjlab_microduck/robot/microduck/robot_allcollisions.xml"
        ),
    )
    parser.add_argument(
        "--bam-json",
        default=(
            "/home/taeja/microduck-replica/software/training/src/"
            "mjlab_microduck/robot/hd1910/1910_m6.json"
        ),
    )
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    params = load_bam_params(args.bam_json)
    results: dict = {
        "model_xml": args.model_xml,
        "bam_json": args.bam_json,
        "dt": DT,
        "solver": {"integrator": "implicitfast", "iterations": 10, "ls_iterations": 20},
        "delay_semantics": {"replica_lag_physics_steps": 4, "orbit_delay_control_steps": 1, "latency_ms": 20.0},
        "orbit_params": dict(ORBIT_CALIBRATED),
        "replica_bam_params": params,
        "modes": {},
    }

    for mode in ("single_joint", "suspended"):
        entry = {"per_joint": [], "orbit_variants": {}, "replica_variants": {}}
        if mode == "single_joint":
            step_joints_by_case = {j: [j] for j in JOINT_ORDER}
        else:
            step_joints_by_case = {"all": JOINT_ORDER}
        for case, step_joints in step_joints_by_case.items():
            horizon = 200
            base_r = simulate(args.model_xml, params, side="replica", delay=4, step_joints=[], post_steps=horizon)
            base_o = simulate(args.model_xml, params, side="orbit", delay=1, step_joints=[], post_steps=horizon)
            sim_r4 = simulate(args.model_xml, params, side="replica", delay=4, step_joints=step_joints, post_steps=horizon)
            sim_o1 = simulate(args.model_xml, params, side="orbit", delay=1, step_joints=step_joints, post_steps=horizon)
            # Isolate the step response: subtract the all-HOME trajectory (gravity sag / settling).
            sim_r4 = dict(sim_r4, q=sim_r4["q"] - base_r["q"], dq=sim_r4["dq"] - base_r["dq"])
            sim_o1 = dict(sim_o1, q=sim_o1["q"] - base_o["q"], dq=sim_o1["dq"] - base_o["dq"])
            si = sim_r4["step_index"]
            if mode == "single_joint":
                j = JOINT_ORDER.index(case)
                mr = metrics_for_joint(sim_r4, j, si)
                mo = metrics_for_joint(sim_o1, j, si)
                qd = sim_r4["q"][si:, j] - sim_o1["q"][si:, j]
                td = sim_r4["tau"][si:, j] - sim_o1["tau"][si:, j]
                mr["orbit_delay1"] = mo
                mr["diff_vs_orbit"] = {
                    "max_abs_q_rad": round(float(np.max(np.abs(qd))), 5),
                    "rmse_q_rad": round(float(np.sqrt(np.mean(qd**2))), 5),
                    "max_abs_tau_nm": round(float(np.max(np.abs(td))), 5),
                }
                entry["per_joint"].append(mr)
            else:
                rows = []
                for j, name in enumerate(JOINT_ORDER):
                    mr = metrics_for_joint(sim_r4, j, si)
                    mo = metrics_for_joint(sim_o1, j, si)
                    qd = sim_r4["q"][si:, j] - sim_o1["q"][si:, j]
                    td = sim_r4["tau"][si:, j] - sim_o1["tau"][si:, j]
                    mr["orbit_delay1"] = mo
                    mr["diff_vs_orbit"] = {
                        "max_abs_q_rad": round(float(np.max(np.abs(qd))), 5),
                        "rmse_q_rad": round(float(np.sqrt(np.mean(qd**2))), 5),
                        "max_abs_tau_nm": round(float(np.max(np.abs(td))), 5),
                    }
                    rows.append(mr)
                entry["per_joint"] = rows
                entry["all_joint_summary"] = {
                    "mean_rise_s": round(float(np.mean([r["rise_t10_t90_s"] or 0 for r in rows])), 4),
                    "mean_abs_max_q_diff_rad": round(float(np.mean([r["diff_vs_orbit"]["max_abs_q_rad"] for r in rows])), 5),
                    "max_abs_q_diff_rad": round(float(max(r["diff_vs_orbit"]["max_abs_q_rad"] for r in rows)), 5),
                    "max_abs_tau_diff_nm": round(float(max(r["diff_vs_orbit"]["max_abs_tau_nm"] for r in rows)), 5),
                    "mean_rmse_q_rad": round(float(np.mean([r["diff_vs_orbit"]["rmse_q_rad"] for r in rows])), 5),
                }
                # latency variants on the whole-body case (joint 0 reported as example),
                # baseline-subtracted the same way as the matched rows above.
                for lag in (3, 5, 6):
                    s = simulate(args.model_xml, params, side="replica", delay=lag, step_joints=step_joints, post_steps=horizon)
                    s = dict(s, q=s["q"] - base_r["q"], dq=s["dq"] - base_r["dq"])
                    entry["replica_variants"][f"lag{lag}"] = metrics_for_joint(s, 0, s["step_index"])
                for d in (0, 2):
                    s = simulate(args.model_xml, params, side="orbit", delay=d, step_joints=step_joints, post_steps=horizon)
                    s = dict(s, q=s["q"] - base_o["q"], dq=s["dq"] - base_o["dq"])
                    entry["orbit_variants"][f"delay{d}"] = metrics_for_joint(s, 0, s["step_index"])
        results["modes"][mode] = entry

    text = json.dumps(results, indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
