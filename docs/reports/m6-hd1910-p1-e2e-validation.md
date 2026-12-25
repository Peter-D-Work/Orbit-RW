# ORW-63 (PET-154): HD1910 P1 end-to-end validation on ORBIT M6 (WIP)

Status: work in progress. This report is committed progressively; sections marked PENDING have no measured evidence yet.

- Branch: `docs/orw-63-m6-hd1910-e2e-validation`, based on `origin/main` 1833f91
- Workspace: `/home/taeja/orbit-workspace` (Alembic revision 0009 before and after; already at head, no upgrade needed). Backup: `/home/taeja/orbit-workspace.bak-orw63-20261225-102945`
- Hardware: shared RTX 4060 (8 GiB), WSL2
- Core edits: none. Replica (`/home/taeja/microduck-replica`) read only.

## 1. Calibrated actuator parameters (read from Replica, written as ORBIT declarative config)

Sources (read only): `software/training/src/mjlab_microduck/robot/hd1910/hardware_contract.json` L91-111, `robot/hd1910/1910_m6.json`, `tasks/microduck_hd1910_env_cfg.py` L95-105 and L656-675, `actuator/feetech_bam.py`, `actuator/friction_dr_bam.py`, and the BAM library `bam/actuator.py` (VoltageControlledActuator) and `bam/feetech/actuator.py` (STS3215: error_gain 0.166, max_pwm 0.97).

BAM torque law: duty = clip((q_target - q) * kp_fw * 0.166 * error_gain_ratio, +-0.97); tau = kt * V * duty / R - kt^2 * dq / R.
Mapping to the ORBIT `parametric_servo` (linearised around the unsaturated region):

| ORBIT field | Value | Derivation |
| --- | --- | --- |
| stiffness | 1.0731 N m/rad | kp_fw 5.0 * 0.166 * 1.3217 * V(7.7) * kt 0.6238 / R 4.9102 |
| damping | 0.07924 N m s/rad | kt^2 / R |
| effort_limit | 0.9858 N m | 8.0 V * 0.97 * kt / R |
| nominal_voltage / operating_voltage | 8.0 / 7.7 V | vin_range_v [7.4, 8.0] (upper bound, midpoint) |
| torque_constant | 0.6238 | 1910_m6.json kt |
| voltage_sag_resistance | 0.06238 ohm | vin_drop_gain 0.1 (mid of (0, 0.2)) * kt |
| friction_coulomb / friction_viscous | 0.0158 / 0.00031 | friction_base / friction_viscous |
| armature | 0.001782 | armature |
| delay_steps | 0 to 2 tried | Replica delay [3, 6] is in physics steps (5 ms); control period is 20 ms, so about 1 control step |
| backlash half_gap_rad | 0.017453 | Replica backlash hinges, 1 degree (robot_allcollisions_backlash.xml) |

## 2. Fidelity gaps

PENDING (to be filled: Stribeck and load-dependent friction not representable, `q_target_smooth` goal limiter (max_velocity 100) not represented, voltage sag model differs (previous-step total torque vs per-joint current), vin sampled per environment at startup in Replica vs per reset in ORBIT, per-joint ankle +-70 deg and head_roll +-20 deg clips).

## 3. AC2 physics fix (local CUDA): PARTIAL

Setup: Replica walking teacher `model_20000.pt` (frozen external artifact, 61-D), flat ground, `EvaluationProtocol` with 8 seeds (42 to 49), 1 episode per seed, 500 control steps, scene fall_height 0.05 as in PET-115. Survival is the fraction of seeds whose episode did not terminate.

| Attempt | Model / task revision | Scene | Survival | sd across seeds | Surviving seeds | Mean return |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | model r1 (MJCF damping 0.053 kept), task r4 | baseline XmlActuatorCfg | 0.250 | 0.433 | 47, 49 | 6.29 |
| 1 | same | calibrated parametric_servo, delay 1 | 0.250 | 0.433 | 47, 49 | 7.07 |
| 1 | same | calibrated, delay 1, backlash 1 deg | 0.375 | 0.484 | 43, 47, 49 | 8.70 |
| 2 | model r2 (joint damping 0), task r5 | calibrated, delay 0 | 0.375 | 0.484 | 43, 47, 49 | 8.85 |
| 2 | same | calibrated, delay 1 | 0.375 | 0.484 | 42, 45, 49 | 6.40 |
| 2 | same | calibrated, delay 2 | 0.500 | 0.500 | 42, 45, 48, 49 | 8.09 |
| 2 | same | calibrated, delay 1, backlash 1 deg | 0.500 | 0.500 | 42, 45, 47, 49 | 9.26 |

Evaluations: attempt 1 `evl_01MANH2GYDWGQC48RJH6MHP41N` (protocol `epr_01MANH25FJGCXZBQREDFQASNY9`), attempt 2 `evl_01MANS7659A9FQ3A8FZ99KB4QR` (protocol `epr_01MANH8W1ENJ735WVH9PFPJVH2`). Entities: model r2 `mrev_01MANH86VMAJ9ST4ESMBC4TY6G`, task r5 `trev_01MANH8H56YVVCTA1N7SZN1KHD`, teacher re-import on model r2 `par_01MANHASPQY52BFZAQZW4E04XS` (SHA-256 unchanged, `b7f169f5...9dff`).

Findings:
- The PET-115 baseline of 0.00 survival came from seed 42 alone. Over 8 seeds the baseline XmlActuatorCfg survives 0.25. Seed 42 under the baseline reproduces the PET-115 return of 1.82 (comparability confirmed).
- `parametric_servo` keeps the MJCF joint damping and frictionloss (mjlab `create_motor_actuator` preserves XML values when None). Replica's BAM actuator zeroes both and applies its own friction. Workaround without core edits: model revision r2 sets joint damping to 0 on all 14 joints through `update-model-parameters`, and task r5 binds to it. Attempt 2 used this.
- Calibration raises survival from 0.25 to 0.375 to 0.50 (+0.125 to +0.25). With 8 seeds and sd about 0.5 the difference is within seed noise, so the signal is weak. The teacher is not recovered to a clearly reasonable level. I made two grounded attempts and did not tune further; the delay sweep (0, 1, 2) and backlash variants are all reported.
- Likely remaining gaps are listed under Fidelity gaps (Stribeck and load-dependent friction, goal-rate limiter, per-joint ankle and head_roll clips, voltage model).
- Two earlier runs of the attempt-2 protocol were interrupted (`evl_01MANHCMEEJGTMMNK8RPXKQ5ER` after 19 of 32 cells by a session restart, `evl_01MANREW6C7B74ZQ4H34P3RARM` after 20 of 32 cells when the server died). Platform finding: protocol evaluations are not resumable; after a restart the run is marked failed and must restart from scratch.

Verdict: PARTIAL.
## 4. AC3 2048-env distillation: PENDING
## 5. AC4 evaluation matrix: PENDING
## 6. AC5 deployment export and preflight: PENDING
## 7. Platform findings: PENDING
## 8. Pending manual acceptance: PENDING
