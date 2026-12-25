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
## 4. AC3 2048-env production distillation (local CUDA): PARTIAL

Task revision `hd1910-velstand` r6 `trev_01MANSRBKZP2MAFBMZQ5N82WCY` (parent r5, model r2), created through the REST API (`POST /api/v1/tasks/{id}/revisions`), validated `valid`, 51-D student, 14-D action. Declarative content (all within the platform caps):

| Capability | Configuration |
| --- | --- |
| Calibrated actuator | `parametric_servo` from section 1, `delay_steps` 1 with range [1, 2], static backlash half gap 0.017453 rad (evidence: AC2 attempt 2, delay 2 and backlash scenes had the highest survival, 0.50) |
| Actuator DR | `actuator_dynamics_randomize` voltage_range [7.4, 8.0] V, delay_steps_range [1, 2] |
| Per-joint action clip | `joint_position` clip: left_ankle and right_ankle +-70 deg (1.2217 rad), head_roll +-20 deg (0.3491 rad), from `hardware_contract.json` `joint_limit_policy` |
| action_scale randomization | `action_scale_randomize` [0.88, 1.02] (`HD1910_HARDWARE_RUNTIME_SCALE_RANGE`) |
| Heightfield terrain | `hf_random_uniform`, 3x3 patches of 8 m, horizontal_scale 0.05, vertical_scale 0.005, amplitude [0, 0.02] m, seed 7 |
| 4-pose mixture reset | `reset_pose_mixture`: walk_stand 0.5, face_down 0.125, face_up 0.125, left_side 0.125, right_side 0.125 (quaternions from Replica `set_random_prone_orientation`; fallen joint offsets taken from the PET-115 fallen scene; `reset_root_state`, `reset_joints` and `robot_xy_range` removed as required by the platform) |
| Recovery rewards | `orientation_progress` (w 5), `height_progress` (w 10), `upward_velocity` (w 1), `state_condition_penalty` (w -1), `recovery_success_bonus` (w 20), plus the existing walking rewards |
| Push | `push_root_velocity` x, y +-0.5 m/s every 2 to 4 s (cap 3, rate 0.25/s), `event_param_curriculum` velocity_scale 0.2 to 1.0 over 300 iterations |
| Teacher input transform | `teacher_input_transforms`: zero `velocity_commands` for `recovery_teacher` when projected_gravity z > -0.82 (pre_norm) |
| Rule gating | walk_teacher when projected_gravity z <= -0.82, recovery_teacher otherwise |
| Balancing and optimizer | AlgorithmProfile `distillation_orw63_p1b`: `sample_balancing` `balanced_oversample` (min 64, max ratio 10), `expert_weights` 1.0 each, `distill_optimizer` decoupled Adam lr 1e-3, cosine to 1e-4 |
| Warm start from frozen teacher | NOT used, see findings |

Runs (experiment `exp_01MANSYFSZR4YBJ522JBY7QTGV` short, `exp_01MANT5SAXKYHKVDMJQXCXW56S` medium; both `num_envs=2048`, `num_steps_per_env` 24, seed 42, mjlab_warp, smoke gate passed first):

| Metric | Short run `run_01MANT1XM7DM1Z9ZD075PA0YTN` (20 iterations) | Medium run `run_01MANT6HSWPGBHYPF677MHHKJK` (300 iterations) |
| --- | --- | --- |
| Finite scalar metrics | all finite, 20/20 | all finite, 300/300 |
| Throughput (env steps/s) | mean 13,939 (min 13,602, max 15,461) | mean 11,888 (min 7,887, max 15,148) |
| Time per control step of 2048 envs | 147 ms | 172 ms |
| Heightfield at 2048 envs | fits | fits |
| Peak GPU memory (whole board) | not sampled | 5,638 MiB of 8,188 (about 2.3 GiB of this was held by other processes before the run) |
| Wall time | about 70 s | about 25 min |
| bc_loss first 2 / last 2 iterations (short), first 30 / last 30 (medium) | 0.440 to 0.292 | 0.372 to 0.981 (min 0.194) |
| walk_teacher BC loss | 0.417 to 0.381 | 0.423 to 1.066 |
| recovery_teacher BC loss | 0.476 to 0.280 | 0.369 to 0.883 |
| Expert coverage (walk / recovery) | 0.22 / 0.78 to 0.01 / 0.99 | 0.02 / 0.98 to 0.91 / 0.09 |
| ppo_lr vs distill_lr | ppo_lr 4e-5 to 1.0e-3 (adaptive), distill_lr 1.0e-3 to 1.06e-4 (cosine) | ppo_lr 1e-5 to 3e-4 (adaptive), distill_lr 1.0e-3 to 1.0e-4 (cosine) |
| Episode length (mean) | 17 to 446 | 348 to 1000 (cap) |

Evidence of decoupling: in the medium run `ppo_lr` fell to 1e-5 while `distill_lr` followed its own cosine schedule from 1e-3 to 1e-4. Teacher source and workspace weight SHA-256 are identical before and after the run (lineage `teacher_weight_sha256`: walk `b7f169f5...9dff`, recovery `b6a65e52...db44`).

Interpretation: both experts supply non-zero supervision throughout (the rare branch is the recovery expert early and the walking expert in the first iterations; coverage of each stays above 0.5% in every iteration). The per-expert BC loss falls early (medium run: recovery 0.55 to about 0.17 and overall 0.445 to 0.21 by iteration 80), but it is not monotonic. As the student learns to survive 1000-step episodes, the state distribution shifts toward upright states judged by the walking expert, and BC loss rises again (0.98 over the last 30 iterations). No tuning was done to change this. AC3 is therefore PARTIAL: throughput, finiteness, 2048-env heightfield fit and non-zero coverage are met, while a sustained per-expert BC loss decrease over the 300-iteration horizon is not.

Not measured: maximum stable num_envs above 2048 (2048 with heightfield fits, so the fallback measurement was not required); flat-only 2048-env throughput.
## 5. AC4 evaluation matrix: PENDING
## 6. AC5 deployment export and preflight: PENDING
## 7. Platform findings: PENDING
## 8. Pending manual acceptance: PENDING
