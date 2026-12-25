# ORW-65 (PET-170): Replica vs ORBIT HD1910 fidelity reconciliation

Status: complete as measured. Branch `docs/orw-65-fidelity-reconciliation`, based on `origin/main` 2660d0b.
No core edits (`backend/src`, `engine-mjlab/src`, `frontend/src` untouched). Replica
(`/home/taeja/microduck-replica`) read-only throughout.

## 0. Headline

1. **The largest measured cause of the walking-teacher survival gap is an observation
   contract mismatch, not an actuator parameter.** ORBIT's `joint_pos` observation
   translation returns **absolute** joint angles, while the Replica teacher was trained
   on **`joint_pos_rel`** (q - HOME). At the pinned standing start the 61-D observation
   differs by up to **0.4579 rad** (10 non-zero HOME dims, 14 dims semantically). With
   the current ORBIT contract the teacher falls at step 232 (`fall_height` 0.05); with an
   in-memory oracle patch making `joint_pos` relative (obs diff 0.0) and otherwise the
   same calibrated ORBIT task it survives all 500 steps with final root height 0.1173 m.
2. Among the actuator/physics sources listed in AC4, the largest measured step-response
   gap is **friction shape**: Replica's BAM M6 has Coulomb 0.0158 + Stribeck 0.00959 +
   directional load/quadratic terms (rest dry friction 0.0254-0.0327 Nm per joint), while
   ORBIT's calibrated `parametric_servo` keeps the MJCF `frictionloss` 0.0048 **and**
   adds Coulomb as `0.0158*tanh(dq/0.05)`, which behaves like ~0.316 N m s/rad extra
   low-speed damping. ORBIT rise time is 0.120-0.185 s vs Replica 0.105-0.135 s
   (paired per-joint +14.3% to +76.2%) and settling is 1.22x to 3.51x slower, but
   calibrated ORBIT still survives 500 steps once the observation contract is fixed.
3. **Delay units:** Replica `delay_min_lag` / `delay_max_lag` = 3-6 are **physics steps**
   of 5 ms (15-30 ms, mean 22.5 ms), resampled every physics step. ORBIT `delay_steps`
   is in **control steps** (1 control step = decimation 4 x 5 ms = 20 ms). Equivalent
   single value: `delay_steps = 1` (20 ms, 4 physics steps); `delay_steps = 2` (40 ms)
   overshoots the Replica range; sub-control-step delays are not representable.
4. The Replica 500-step reference at the same pinned command `(0.2, 0, 0)` and same
   initial state survives 500 steps (`min root z` 0.1126 m). ORBIT calibrated with
   `delay_steps=1`, relative-joint-pos oracle obs and DR disabled survives 500 steps but
   the joint trajectories diverge from Replica: first joint > 0.05 rad at step 2
   (`right_hip_pitch`), > 0.1 rad at step 19 (`right_knee`), > 0.2 rad at step 69
   (`right_knee`); base height never differs by more than 0.0074 m and tilt error stays
   below 0.073 (projected-gravity L2).

Everything below distinguishes measured numbers from inference and marks unverified items.

## 1. Method and artifacts

### Sources read (read-only)

- Replica: `software/training/src/mjlab_microduck/actuator/feetech_bam.py`,
  `friction_dr_bam.py`, `tasks/microduck_hd1910_env_cfg.py`,
  `tasks/microduck_velocity_env_cfg.py`, `robot/microduck_constants.py`,
  `robot/hd1910/1910_m6.json`, `robot/hd1910/README.md`,
  `robot/microduck/{robot_walk,robot_allcollisions}.xml`, `joints_properties.xml`,
  mjlab 1.3.0 (`DelayBuffer`, `Actuator`, `manager_based_rl_env.py`, `velocity_env_cfg.py`),
  rsl_rl `EmpiricalNormalization`, and the `bam` library in the Replica venv
  (`bam/actuator.py`, `bam/feetech/actuator.py`, `bam/mjlab.py`, `bam/model.py`).
- ORBIT workspace artifacts (read-only): task revision r5 JSON
  (`trev_01MANH8H56YVVCTA1N7SZN1KHD`), model revision r2 compiled MJCF
  (`mrev_01MANH86VMAJ9ST4ESMBC4TY6G`, `compiled.xml` + `original/robot.xml`),
  teacher checkpoint `par_01MAGXY51G253AG95HF4TFB91E` (SHA-256
  `b7f169f5...9dff`), and the ORW-63 calibrated parameters in
  `docs/reports/m6-hd1910-p1-e2e-validation.md` section 1.

### New scripts (`scripts/fidelity/`, all LF, no Replica imports in the formula scripts)

- `actuator_models.py` - reimplementations of Replica BAM M6 and ORBIT
  `parametric_servo` torque/friction laws, calibrated constants, `delay_semantics_table()`.
- `step_response.py` - MuJoCo CPU fixed-base ("suspended", no ground) step response,
  single-joint and all-joint, Replica BAM vs ORBIT calibrated parametric_servo.
- `replica_teacher_rollout.py` - Replica rollout of the frozen teacher, run with the
  Replica venv Python, reads the Replica task package in memory, writes only `--out`
  (refuses any path under `/home/taeja/microduck-replica`).
- `orbit_teacher_rollout.py` - ORBIT rollout using `orbit_engine_mjlab.translate` +
  the frozen teacher actor; pins command/initial state, can apply the in-memory
  `--relative-joint-pos-obs` oracle patch, delay/backlash/actuator variants.
- `compare_teacher_trajectories.py` - first-divergence and per-joint comparison
  (`allow_pickle=False`; reports full-length and over-compared-steps root z).
- `normalizer_check.py` - loads the teacher checkpoint with `weights_only=True`,
  compares the Replica `(x-mean)/(std+0.01)` law against ORBIT's `/std` law on the
  recorded `obs0`, and runs the teacher MLP under both laws.

### Runs performed (shared RTX 4060 8 GiB, one GPU job at a time)

- Step response: CPU only (`engine-mjlab` venv python, MuJoCo 4.1.0):
  `PYTHONDONTWRITEBYTECODE=1 <orw-63 engine venv>/bin/python -I scripts/fidelity/step_response.py --out /tmp/fidelity/step_response.json`
- Replica 500-step rollout (Replica venv Python, GPU `cuda:0`):
  `replica_teacher_rollout.py --out /tmp/fidelity/replica_teacher_500.npz --steps 500 --seed 42`.
  The script sets `sys.dont_write_bytecode = True` and defaults
  `PYTHONDONTWRITEBYTECODE` plus Warp/Torch/matplotlib/Triton/TMP cache dirs to
  `/tmp/fidelity/...` before importing third-party packages, and refuses any `--out`
  that resolves inside the Replica tree. One first attempt returned a transient Warp
  CUDA error 999 before writing output; an immediate retry exited 0 and completed 500
  steps. No files in Replica were newer than the pre-run marker and `git status
  --porcelain | sha256sum` stayed unchanged.
  **Reproducibility caveat:** this import ran against the Replica *uncommitted working
  tree* (18 modified tracked files + 35 untracked; the `[mdp] Patch 5 active` import
  banner confirms uncommitted patches were loaded), which another session is editing.
  The recorded status hash is `f3495007a40221d595c54ac72671d362c9e7587c754a6ea98084952aebb9dc82`;
  the frozen teacher checkpoint SHA-256 is unchanged `b7f169f5...9dff`.
- ORBIT 500-step rollouts (engine venv Python, GPU `cuda:0`, `MUJOCO_GL=egl`):
  `--steps 500 --seed 42 --delay-steps 1` (current contract, and
  `--relative-joint-pos-obs`), plus relative-obs variants `--delay-steps 0`,
  `--delay-steps 2`, `--delay-steps 1 --backlash-half-gap-rad 0.0174532925`,
  `--actuator-mode xml --delay-steps 0`. The script refuses any `--out` or
  `output_dir` whose resolved path is inside `/home/taeja/orbit-workspace` or
  `/home/taeja/microduck-replica` (guard tested; no file created).
  Available RAM stayed above 7 GiB during all runs; no WSL memory pressure observed.

### Configuration differences noted in the ORBIT artifacts

- ORBIT model revision r2 is based on Replica **`robot_allcollisions.xml`**
  (81 geoms: 10 `collision` geoms - sole_left/right, hip_l x2, leg x2, np_f970, jaw,
  bottom/top_head_shell - plus 1 `self_collision_only` geom), while the Replica
  teacher's task `Mjlab-Velocity-Flat-MicroDuck-HD1910` uses **`robot_walk.xml`**
  (75 geoms: 2 ground-contact `collision` geoms sole_left/right plus 3
  `self_collision_only` geoms). Body masses/inertias and the 14 joint definitions are
  identical (total mass 0.7372 kg, 15 bodies plus world); only collision geoms differ.
- Compiled model r2: joint `damping=0` (override), `frictionloss=0.0048`
  (class `chosen_actuator`), runtime `create_motor_actuator` sets armature to
  `0.0017819` (compiled file shows 0.0018). `parametric_servo` passes
  `frictionloss=None` so 0.0048 stays active.
- Both engines use `integrator=implicitfast`, pyramidal cone, Newton solver, 5 ms
  timestep/decimation 4. Replica velocity env sets iterations=10/ls_iterations=20;
  ORBIT `translate._WarpMujocoCfg` uses mjlab defaults iterations=100/ls_iterations=50.
  The offline CPU `step_response.py` uses iterations=10/ls_iterations=20 for BOTH
  sides, so it does not model the ORBIT 100/50 solver setting.

## 2. (a) Per-joint step response: Replica FeetechBam vs ORBIT parametric_servo

Setup (measured with `step_response.py`): fixed-base robot (no ground, gravity on),
HOME pose, +0.2 rad target step on one joint (others hold HOME) and on all 14 joints
("suspended"), 5 ms physics steps, 100 ms pre-roll, baseline all-HOME trajectory
subtracted per side. Replica side: BAM M6 with `kp_fw=5`, vin 7.7 V, drop gain 0.1,
stiff friction constraint, fixed lag 4 physics steps (20 ms). ORBIT side: calibrated
`parametric_servo` (stiffness 1.073085, damping 0.079239, effort_limit 0.985784,
nominal 8.0 V, operating 7.7 V, sag R 0.062376, kt 0.623761, viscous 0.000310,
coulomb 0.015803, XML frictionloss 0.0048 kept, damping 0), `delay_steps=1` (20 ms).
Same model XML (`robot_allcollisions.xml`), same integrator (`implicitfast`), Newton
solver and pyramidal cone. The offline step response sets iterations=10 and
ls_iterations=20 for both sides (Replica velocity-env values); the live ORBIT env
uses mjlab defaults 100/50, so that solver difference is not modeled in this table.

Balanced delay (both 20 ms), single-joint step (+0.2 rad; rise = 10-90% of achieved
change, settling = +-2% of achieved change, SSE = final - command, frictionloss at rest):

| Joint | R rise s | R settle s | R ov % | R SSE rad | R peak tau Nm | R fl rest Nm | O rise s | O settle s | O ov % | O SSE rad | O peak tau Nm | max abs q diff rad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| left_hip_yaw | 0.115 | 0.195 | 0.0 | -0.0243 | 0.2146 | 0.0254 | 0.160 | 0.585 | 0.0 | -0.0063 | 0.2146 | 0.0180 |
| left_hip_roll | 0.105 | 0.185 | 0.0 | -0.0677 | 0.2148 | 0.0327 | 0.185 | 0.650 | 0.0 | -0.0192 | 0.2406 | 0.0485 |
| left_hip_pitch | 0.105 | 0.185 | 0.0 | -0.0416 | 0.2147 | 0.0276 | 0.155 | 0.610 | 0.0 | -0.0178 | 0.2192 | 0.0238 |
| left_knee | 0.105 | 0.185 | 0.0 | -0.0408 | 0.2147 | 0.0278 | 0.175 | 0.640 | 0.0 | -0.0139 | 0.2200 | 0.0269 |
| left_ankle | 0.110 | 0.195 | 0.0 | -0.0241 | 0.2146 | 0.0258 | 0.160 | 0.580 | 0.0 | -0.0062 | 0.2142 | 0.0180 |
| neck_pitch | 0.135 | 0.230 | 15.2 | +0.0304 | 0.2146 | 0.0294 | 0.160 | 0.280 | 23.4 | +0.0469 | 0.2024 | 0.0165 |
| head_pitch | 0.115 | 0.200 | 4.1 | +0.0083 | 0.2145 | 0.0318 | 0.140 | 0.405 | 8.2 | +0.0164 | 0.1917 | 0.0081 |
| head_yaw | 0.110 | 0.195 | 0.0 | -0.0223 | 0.2146 | 0.0254 | 0.145 | 0.565 | 0.0 | -0.0062 | 0.2146 | 0.0161 |
| head_roll | 0.115 | 0.200 | 0.0 | -0.0204 | 0.2146 | 0.0259 | 0.155 | 0.570 | 0.0 | -0.0036 | 0.2141 | 0.0168 |
| right_hip_yaw | 0.115 | 0.195 | 0.0 | -0.0243 | 0.2146 | 0.0254 | 0.160 | 0.585 | 0.0 | -0.0063 | 0.2146 | 0.0180 |
| right_hip_roll | 0.105 | 0.190 | 0.0 | -0.0065 | 0.2145 | 0.0327 | 0.120 | 0.290 | 0.0 | -0.0099 | 0.1886 | 0.0092 |
| right_hip_pitch | 0.105 | 0.190 | 0.0 | -0.0209 | 0.2146 | 0.0276 | 0.135 | 0.475 | 0.0 | -0.0101 | 0.2100 | 0.0108 |
| right_knee | 0.110 | 0.200 | 0.0 | -0.0181 | 0.2146 | 0.0278 | 0.145 | 0.510 | 0.0 | -0.0059 | 0.2092 | 0.0123 |
| right_ankle | 0.110 | 0.190 | 0.0 | -0.0282 | 0.2146 | 0.0258 | 0.165 | 0.610 | 0.0 | -0.0080 | 0.2150 | 0.0202 |

Whole-body suspended, all 14 joints +0.2 rad at once (equal 20 ms latency):
mean rise 0.1125 s (Replica) vs 0.155 s (ORBIT); mean max abs joint diff 0.0190 rad,
max 0.0480 rad (`left_hip_roll`); max torque diff 0.0414 Nm; mean RMSE 0.0137 rad.
Peak joint velocity e.g. `left_hip_yaw` 1.690 rad/s (Replica) vs 1.754 rad/s (ORBIT);
peak torque 0.2146 Nm both.

Delay sensitivity (whole-body, `left_hip_yaw` reported; first motion = first sample
after the step with response > 1e-5; every row, matched and variant alike, is
baseline-subtracted with the same all-HOME horizon per side):

| Variant | First motion s | Rise s | SSE rad |
| --- | ---: | ---: | ---: |
| Replica lag 3 physics steps (15 ms) | 0.020 | 0.115 | -0.0245 |
| Replica lag 4 (20 ms, matched) | 0.025 | 0.115 | -0.0243 |
| Replica lag 5 (25 ms) | 0.030 | 0.115 | -0.0245 |
| Replica lag 6 (30 ms) | 0.035 | 0.115 | -0.0245 |
| ORBIT delay_steps 0 | 0.005 | 0.160 | -0.0062 |
| ORBIT delay_steps 1 (20 ms, matched) | 0.025 | 0.160 | -0.0063 |
| ORBIT delay_steps 2 (40 ms) | 0.045 | 0.160 | -0.0064 |

Interpretation (measured): peak torque is essentially equal only on some joints -
within 0.2% for hip_yaw, ankles, head_yaw and head_roll, within 2.5% for the knees;
it differs by +12% (left_hip_roll 0.2406 vs 0.2148 Nm) and -12% (right_hip_roll
0.1886 vs 0.2145 Nm), and by about -11% for head_pitch (0.1917 vs 0.2145 Nm) and
-5.7% for neck_pitch. ORBIT is measurably slower: paired per-joint rise ratio
+14.3% to +76.2% (ORBIT 0.120-0.185 s vs Replica 0.105-0.135 s), settling 1.22x to
3.51x, and it has a smaller steady-state gravity/friction sag because:
(i) ORBIT's Coulomb term `0.0158*tanh(dq/0.05)` is ~0.316 N m s/rad of extra damping
near zero speed, whereas BAM uses a constant/residual friction constraint (velocity
independent); (ii) Replica's dry friction is 0.0254-0.0327 Nm at rest and grows to
0.0276-0.0481 Nm under load, while ORBIT's rest dry friction is
`0.0158 + 0.0048 = 0.0206` Nm with no Stribeck/load dependence.

## 3. (b) Walking teacher trajectory comparison, first 500 steps, flat ground

Setup: Replica `Mjlab-Velocity-Flat-MicroDuck-HD1910` (play config, FeetechBam,
`robot_walk.xml`) vs ORBIT task revision r5
(`trev_01MANH8H56YVVCTA1N7SZN1KHD`) with the ORW-63 calibrated scene overlay
(`parametric_servo`, delay `delay_steps=1`) and model r2 (`allcollisions`). Task r5
itself has `actuator_models=None` (default XML actuator); the calibrated overlay is
what ORW-63's protocol applied and what task r6 also uses. Both sides pinned to the
same initial state:
HOME joint positions, root (0, 0, 0.12), identity quaternion, zero velocity; twist
command pinned to `(0.2, 0, 0)`, head/body/aux commands zero; Replica reset z range
pinned to 0.12, DR/push/obs-noise events disabled; ORBIT `reset_joints` range pinned
to (0, 0), task randomization cleared, and scene randomization cleared (task r5's
`friction_range [0.7,1.3]` and `robot_xy_range [-0.2,0.2]`). Seed 42; 20 ms control
step; 500 steps.
Termination differs: Replica `fell_over` (bad orientation) vs ORBIT protocol
`fall_height` 0.05 (root z below 5 cm).

Initial observation check (obs0, 61-D): with the current ORBIT contract the maximum
difference vs Replica is **0.4579 rad at dim 8 (`left_hip_pitch`)**; differences exist
only in the 14 `joint_pos` dims (10 non-zero HOME values; absolute q in ORBIT vs
q - HOME in Replica). With the in-memory `--relative-joint-pos-obs` patch obs0 diff is
**0.0**. Teacher normalizer statistics are identical (mean/std max diff 0.0 between
checkpoint and ORBIT contract), but Replica's `EmpiricalNormalization` divides by
`std + 0.01` while ORBIT divides by `std`. Reproducible with
`scripts/fidelity/normalizer_check.py` (checkpoint loaded `weights_only=True`):
normalized-input max diff 0.136 and action-0 max diff **0.010553 rad** even with
identical obs (action RMS diff 0.00497).

| Run (ORBIT unless noted) | Steps | Done step | Min root z m (full) | Final root z m (full) | First joint >0.05 rad | First joint >0.1 rad | First g L2 >0.05 | Idx/action step 1 max diff | Final max joint diff rad |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| Replica FeetechBam reference | 500 | none | 0.1126 | 0.1155 | - | - | - | - | - |
| Calibrated delay 1, **current contract (absolute joint_pos)** | 232 | 232 | 0.0483 | 0.0500 | step 2 left_hip_pitch 0.079 | step 3 left_hip_pitch 0.106 | step 10 | 0.4579 obs / 0.301 action | 1.858 |
| Calibrated delay 1, **relative-joint-pos oracle patch** | 500 | none | 0.1144 | 0.1173 | step 2 right_hip_pitch 0.068 | step 19 right_knee 0.112 | step 170 (peak 0.072) | 0.0 obs / 0.01055 action | 0.490 |
| Same, delay 0 | 500 | none | 0.1152 | 0.1174 | step 2 right_hip_pitch 0.062 | step 7 left_knee 0.125 | step 13 | 0.0 / 0.01055 | 0.314 |
| Same, delay 2 | 500 | none | 0.1125 | 0.1196 | step 2 right_ankle 0.088 | step 3 right_ankle 0.104 | none (peak 0.043) | 0.0 / 0.01055 | 0.360 |
| Same, delay 1 + backlash 1 deg | 500 | none | 0.1146 | 0.1168 | step 2 right_hip_pitch 0.070 | step 19 right_knee 0.107 | step 268 (peak 0.064) | 0.0 / 0.01055 | 0.478 |
| XML actuator (task default), relative obs | 118 | 118 | 0.0482 | 0.0498 | step 2 right_hip_pitch 0.061 | step 5 left_knee 0.122 | step 7 | 0.0 / 0.01055 | 1.135 |

Root-height columns in this table are full-length values (the reference row is all
500 Replica steps); when the target terminates early (232 or 118 steps) comparison
truncates at the shorter length and the script reports both full-length and
over-compared-steps values (e.g. Replica final root z over the compared 232 steps is
0.1185 m vs 0.1155 m full, and over 118 steps 0.1184 m vs 0.1155 m full).

Per-joint first exceedance for the reference pair (Replica vs ORBIT calibrated
delay 1, relative obs; measured): `right_hip_pitch`, `left_hip_pitch`, `left_ankle`,
`right_ankle` exceed 0.05 rad at step 2; `right_knee` at step 7 (0.1 at step 19,
0.2 at step 69); `left_knee` step 10; `head_yaw` step 12; `left_hip_roll` step 22;
`right_hip_roll` step 30; `left_hip_yaw` step 81; `head_roll` step 80;
`right_hip_yaw` step 94; `neck_pitch` and `head_pitch` never exceed 0.05 rad
(max 0.0484 / 0.0488).

Where the two first diverge and why (measured + source-inferred):

- **Step 1 (current contract):** ORBIT action differs by up to 0.301 because the 14
  absolute `joint_pos` inputs are wrong; joint position diverges > 0.05 rad at step 2,
  tilt error > 0.05 at step 10, root z > 0.01 m at step 89, fall at step 232.
- **Step 1 (oracle relative obs):** Replica moves the joints by up to 0.042 rad in
  step 1 while ORBIT moves 0.0. Replica's `DelayBuffer` clamps the lag to the
  available history after reset, so the first command is applied immediately despite
  lag 3-6; ORBIT's `CommandDelayStage` holds the reset default target for `delay_steps`
  control steps. From step 2 on, Replica's stochastic 15-30 ms delay vs ORBIT's fixed
  20 ms (and the `std+0.01` normalizer action difference of 0.0105) makes the gait
  drift: first > 0.05 rad at step 2, > 0.1 at step 19, > 0.2 at step 69. Base height
  stays within 0.0074 m and projected-gravity L2 within 0.072 over all 500 steps, and
  the robot does not fall.
- **XML actuator** (task default, no calibrated servo/backlash) falls at step 118 even
  with relative obs, confirming the calibrated servo is strictly better for this
  teacher; the gap between Replica and ORBIT calibrated actuators alone is not fatal
  in this pinned nominal test.

Note on ORW-63's 0.25-0.50 survival numbers: that protocol additionally sampled
random twist commands from the task ranges (`lin_vel_x [-0.4,0.4]`, `lin_vel_y
[-0.3,0.3]`, `ang_vel_z [-1,1]`), `reset_joints` +-0.1 rad jitter, ORBIT r5 task DR
(`joint_friction_randomize [0.9,1.1]`, `actuator_gain_randomize [0.85,1.15]`), and
the protocol scene's `fall_height=0.05`; the ORW-63 protocol overlay zeroed task r5's
scene randomization (`friction_range`, `robot_xy_range`), and the Replica benchmark
pinned twist `(0.2,0,0)` and zero joint offsets. Those differ from the pinned
comparison here and are part of the evaluation-parity gap (section 5).

## 4. (c) Delay semantics

Answer (source-verified, not inferred):

- **Replica `delay_min_lag=3`, `delay_max_lag=6`** (`microduck_hd1910_env_cfg.py`
  `_HD1910_ACTUATOR_KWARGS`, passed to `FeetechBamActuatorCfg` -> mjlab
  `ActuatorCfg` fields) are **simulation/physics steps**. `bam/mjlab.py` documents
  "command delay in simulation steps"; mjlab `Actuator.set_lags` says "Lag values in
  physics timesteps"; `DelayBuffer` is appended in `entity._apply_actuator_controls`
  every physics substep (each `env.step()` runs `decimation=4` times
  `apply_action -> write_data_to_sim -> sim.step`); Replica's HD1910 README also
  states "3-6 个仿真步". Physics timestep is 0.005 s, control period 0.02 s
  (decimation 4), so this is **15-30 ms (mean 22.5 ms)**, resampled per env every
  physics step (mjlab `DelayBuffer` with `update_period=0`, `hold_prob=0`,
  `per_env=True`; `_update_lags` samples every append, i.e. every 5 ms).
- **ORBIT `delay_steps`** is in **control steps**: `CommandDelayStage` docstring
  "measured in control steps (1 control step = decimation physics substeps)";
  `update(dt)` advances the FIFO once every `decimation` substeps; gate task r5
  `decimation=4`, `control_dt=0.02`, physics timestep 0.005. `delay_steps=1` = 20 ms
  = 4 physics steps; `delay_steps=2` = 40 ms = 8 physics steps.
- **Equivalent values:** Replica's 3-6 physics steps map to **0.75-1.5 control
  steps** (15-30 ms). ORBIT cannot delay a whole or fractional control step other
  than integers. Nearest single value: **`delay_steps = 1` (20 ms, 4 physics steps,
  -2.5 ms vs Replica mean)**. `delay_steps = 2` (40 ms) is 10-25 ms longer than any
  Replica lag in the range. Task r5 itself has `actuator_models=None` (default XML
  actuator, no delay wrapper); `delay_steps=1` comes from the ORW-63 calibrated
  evaluation-protocol scene overlay on task r5, and task r6 also sets initial
  `delay_steps=1` with `actuator_dynamics_randomize delay_steps_range [1,2]` (20-40 ms
  sampled at reset).
- **Semantic differences beyond the unit** (measured/read):
  1. Replica resamples lag every 5 ms physics step; the ORW-63 calibrated overlay
     fixes `delay_steps=1`, and task r6 fixes initial `delay_steps=1` with `[1,2]`
     sampled only per episode reset (event mode `reset`).
  2. After reset, Replica's `DelayBuffer` clamps the lag to the available history,
     so the first action is emitted with reduced/no delay (observed: Replica moves in
     step 1). ORBIT's `CommandDelayStage` holds the reset default target for
     `delay_steps` control steps (observed: ORBIT delay 1 has zero motion in step 1).
  3. ORBIT delays only the position/velocity/effort command field; Replica delays the
     same position target at physics-step cadence. Step-response first motion with
     matched 20 ms is 0.025 s on both, but Replica lag 3/4/5/6 gives 0.020/0.025/
     0.030/0.035 s and ORBIT delay 0/1/2 gives 0.005/0.025/0.045 s.

## 5. (d) Ranked fidelity gap sources

Measured evidence is marked; items not directly isolated are marked **unverified**.

### Decisive for the teacher survival gap (outside the AC4 actuator list)

0. **Observation contract: `joint_pos` absolute vs relative (measured, rank 0).**
   ORBIT `translate.joint_pos` returns absolute `asset.data.joint_pos`; Replica's
   teacher actor obs term is `joint_pos_rel` (`q - default_joint_pos`). Initial obs
   diff 0.4579 rad; current contract terminates at step 232, oracle relative patch
   survives 500 steps (final z 0.1173 m, min z 0.1144 m). The same field feeds both
   teacher supervision and the student contract in ORBIT, so this affects
   distillation as well as evaluation. A related minor item: Replica
   `EmpiricalNormalization` uses `(x - mean)/(std + 0.01)` while ORBIT
   `_apply_teacher_normalization` uses `/std`; `scripts/fidelity/normalizer_check.py`
   (checkpoint loaded `weights_only=True`) measures normalized-input max diff 0.136
   and action-0 diff up to 0.010553 rad with identical obs. Replica's actor obs noise
   (ang vel +-0.03,
   gravity +-0.01, joint pos +-0.001, joint vel +-0.25), 1-control-step joint_vel
   delay, 6 deg IMU misalignment and +-0.015 rad encoder bias are absent in ORBIT;
   their effect on survival was not isolated (**unverified**; disabled in the nominal
   comparison).

### Actuator/physics gap sources (AC4 list, ranked by measured magnitude)

1. **Stribeck / load-dependent friction and Coulomb shape (measured, largest
   actuator gap).** Replica BAM M6 writes per step
   `friction_base 0.0158 + stribeck_coeff*0.00959 + |ext*0.1582 - prev_tau*0.06851|
   + stribeck*|ext*0.07863 - prev_tau*0.12203| + stribeck*quadratic` into
   `dof_frictionloss`, damping 0.000310. Measured rest dry friction 0.0254-0.0327 Nm
   (vs 0.0206 nominal base at zero load; load terms raise it under gravity), rising to
   0.0276-0.0481 Nm in the step response. ORBIT has only
   `friction_coulomb 0.0158 * tanh(dq/0.05)` plus 0.0048 MJCF frictionloss and
   0.000310 viscous; the tanh slope adds ~0.316 N m s/rad low-speed damping. Measured
   effect: ORBIT rise 0.120-0.185 s vs Replica 0.105-0.135 s (paired per-joint
   +14.3% to +76.2%); settling 0.28-0.65 s vs 0.18-0.23 s (1.22x to 3.51x); max
   joint diff 0.048 rad; Replica gravity sag larger
   (e.g. left_hip_roll SSE -0.0677 vs -0.0192 rad). Trajectory effect in isolation is
   **unverified** by an A/B flag, but calibrated ORBIT with relative obs does not
   fall in 500 steps.
2. **Residual MJCF damping / frictionloss (measured).** ORBIT model r2 has joint
   damping 0 (fix applied) but keeps `frictionloss=0.0048` from class
   `chosen_actuator`; `parametric_servo` passes `frictionloss=None`, so 0.0048 stays
   active on top of its 0.0158 Coulomb (0.0048 is 23% of ORBIT's 0.0206 dry friction,
   30% of Replica's base 0.0158). Replica BAM zeroes XML damping/frictionloss and
   rewrites frictionloss every step. Measured in the step response as
   `frictionloss_rest_nm=0.0048` (ORBIT) vs 0.0254-0.0327 (Replica). Its separate
   effect on the walking trajectory was not isolated (**unverified**; expected
   modest given item 1 is larger).
3. **Delay semantics (measured step response + trajectory variants).** Units are
   compatible only at the integer control-step level (`delay_steps=1` ~ 20 ms vs
   Replica 15-30 ms mean 22.5 ms); see section 4. Measured consequences: stochastic
   per-physics-step resampling in Replica vs fixed/per-episode in ORBIT; first action
   immediate in Replica vs held one control step in ORBIT (step-1 joint diff 0.042
   rad); delay variants change when joint/tilt divergence starts (delay 0: tilt
   >0.05 at step 13; delay 2: never >0.05) but all three survive 500 steps with
   relative obs. Effect on survival in the ORW-63 multi-seed protocol is
   **unverified**.
4. **Voltage sag model (partly measured, walking-load effect unverified).** Replica:
   per-env `vin` sampled once at startup U(7.4,8.0), drop =
   `vin_drop_gain * sum_j |prev_motor_torque_j|` over all joints with
   `vin_drop_gain` U(0,0.2), floor `vin_min=7.0`, updated each physics step. ORBIT:
   per-joint `V_eff = max(0, 7.7 - (|tau_raw|/kt) * R_sag)` with
   `R_sag=0.06238=0.1*kt`; it uses only that joint's raw demanded torque, not the
   sum over the bus, has no 7.0 V floor, and task r5 fixes operating_voltage 7.7 V
   (r6 adds reset DR [7.4,8.0]). Measured: low-load single-joint step peak torque
   matches within 0.2% for hip_yaw, ankles, head_yaw/head_roll and within 2.5% for
   the knees, but differs by +12% left_hip_roll / -12% right_hip_roll and about -11%
   head_pitch (0.1917 vs 0.2145 Nm; neck_pitch -5.7%), so the sag/friction model
   already changes peak torque on some joints at low load; the per-joint vs
   sum-over-14-joints voltage-sag difference under walking loads is **unverified**
   (formula-level difference is measured from source).
5. **Contact model mismatch (measured model diff; survival effect unverified).**
   ORBIT model r2 uses `robot_allcollisions.xml` (81 geoms: 10 `collision` geoms
   including head shell, jaw, hip_l, leg, np_f970 plus 1 `self_collision_only` geom)
   whereas the Replica teacher's task uses `robot_walk.xml` (75 geoms: 2
   ground-contact `collision` geoms `sole_left`, `sole_right` plus 3
   `self_collision_only` geoms). Body masses/inertias and joint definitions are
   identical (0.7372 kg total, 15 bodies plus world). Friction DR mismatch: Replica's
   Velocity task samples foot friction (0.7,1.3) at startup for the two foot
   collision geoms only (`foot_friction`, `shared_random=True`), while ORBIT task r5
   has `scene.randomization.friction_range=[0.7,1.3]`, which
   `translate.scene_friction_randomize` applies per env at reset to ALL scene geoms
   (`geom_friction[env_ids, :, 0] = sample`); task r5 also has
   `scene.randomization.robot_xy_range=[-0.2,0.2]`. Only the ORW-63
   evaluation-protocol overlay (and our pinned script) zeroed those scene ranges.
   Replica termination is bad-orientation (`fell_over`); ORBIT protocol uses root
   height < 0.05 m (`fall_height`). Solver iterations differ (Replica 10/20 vs ORBIT
   100/50). Effect of the extra collision geoms on the teacher's flat
   trajectory/survival was not isolated (**unverified**).
6. **Mass / inertia / DR parameter sets (partly measured, effect unverified).**
   Robot mass and inertia are identical between Replica walk/allcollisions and the
   ORBIT model. Training/eval DR differs: Replica applies startup mass/inertia
   (0.95,1.05), reset armature (0.9,1.1), CoM +-3 mm, head CoM +-3 mm, joint
   friction scale (0.9,1.1), foot friction (0.7,1.3), encoder bias, IMU misalignment,
   while `ENABLE_KP_RANDOMIZATION=False`. ORBIT task r5 has task-level
   `joint_friction_randomize [0.9,1.1]` and `actuator_gain_randomize [0.85,1.15]`
   (kp +-15% not present in Replica) plus the scene-level all-geom friction and
   robot_xy randomization in item 5; task r6 replaces the task-level ones with
   voltage/delay DR. Our trajectory comparison disabled DR and scene randomization on
   both sides, so the survival effect of these DR mismatches is **unverified**.
7. **Backlash (measured variant, low rank for the r5 reference).** Replica's 1.00
   reference task (Velocity-Flat-HD1910, `robot_walk.xml`) has no backlash hinges;
   ORBIT task r5 has no backlash. Backlash 1 deg is only in ORBIT task r6 / our
   variant: calibrated + relative obs + 1 deg backlash survives 500 steps with similar
   divergence (first >0.05 rad step 2, >0.1 step 19, >0.2 step 69, peak 0.62 rad).
   Its independent effect is **unverified**; for the current r5 teacher-parity gap it
   is not a contributor (absent in Replica's reference).

### Evaluation-parity confounders (measured from configs; effect on ORW-63 numbers unverified)

- ORBIT evaluation protocol does not pin the twist command (task r5 samples
  `lin_vel_x [-0.4,0.4]`, `lin_vel_y [-0.3,0.3]`, `ang_vel_z [-1,1]`) and its
  `reset_joints` event adds U(-0.1,0.1) rad to every joint; the Replica benchmark pins
  twist `(0.2,0,0)` with zero joint offset. Task r5's DR sets differ from Replica:
  task-level `joint_friction_randomize [0.9,1.1]` and `actuator_gain_randomize
  [0.85,1.15]` stay active during evaluation, and `scene.randomization.friction_range
  [0.7,1.3]` applies all-geom per-env friction at reset (vs Replica foot-only startup
  friction) plus `robot_xy_range [-0.2,0.2]` root xy offset. The ORW-63 protocol
  overlay zeroed the scene-level ranges but left the task-level randomization list.
  These make ORW-63's 0.25-0.50 survival numbers non-comparable to the Replica 1.00
  benchmark even before actuator physics; our pinned comparison isolates the latter
  by clearing all DR and scene randomization on both sides.

## 6. What was measured vs inferred

Measured: all step-response metrics and friction budgets (CPU MuJoCo, same model XML,
both actuator laws reimplemented from source); the two trajectories per side and
first-divergence steps (GPU rollouts, seed 42, pinned command/state, DR disabled);
delay units and FIFO/update behavior from source and from measured first-motion steps;
model XML/collision-geom/mass comparison; observation-0 diffs, normalizer stats, and
per-joint divergence steps.

Inferred / unverified: effect of individual DR sets and of the voltage-sag bus-sum
difference during walking; contact-geom effect (allcollisions vs walk); residual
0.0048 frictionloss effect in isolation; multi-seed survival under the ORW-63 protocol
(we ran one seed, one episode per side/variant; the ORW-63 protocol had 8 seeds with
random commands and jitter); GPU mjwarp vs CPU MuJoCo numerical differences in the
step response (we used CPU MuJoCo with the same implicitfast integrator/Newton solver
but Replica's 10/20 iterations for both sides, not ORBIT's live 100/50 and not
mjwarp; the normalizer statistics and 0.010553 rad action difference are reproducible
from `scripts/fidelity/normalizer_check.py`).

## 7. AC checklist

- AC1: per-joint step response (position/velocity/torque, single joint and whole body
  suspended), Replica BAM vs ORBIT calibrated parametric_servo: done
  (`scripts/fidelity/step_response.py`; tables in section 2).
- AC2: teacher first-500-step trajectory comparison on flat ground, same command
  `(0.2,0,0)` and same initial state, first divergence step/joint reported for the
  current contract (step 1 action / step 2 joint, left/right hip pitch) and for the
  relative-joint-pos oracle patch (step 2 joint, right/left hip pitch; >0.1 rad step
  19 right_knee): done (section 3).
- AC3: delay semantics (physics steps vs control steps, decimation, equivalent value
  `delay_steps=1` = 20 ms, semantic differences): done (section 4).
- AC4: ranked gap sources with evidence or "unverified": done (section 5; observation
  contract added as rank 0 because it dominated the measured teacher survival gap).
- AC5: report + scripts only, Replica strictly read-only, no Replica assets committed,
  zero changes under `backend/src`, `engine-mjlab/src`, `frontend/src`.

## 8. Integrity audit

- `git diff --stat origin/main -- backend/src engine-mjlab/src frontend/src`: empty.
- `python3 scripts/check_line_endings.py --base origin/main`: OK before each commit;
  report and scripts are LF.
- Replica checkout: `git status --porcelain | sha256sum` =
  `f3495007a40221d595c54ac72671d362c9e7587c754a6ea98084952aebb9dc82`
  (53 porcelain entries: 18 modified + 35 untracked) - identical before and after all
  runs; no file under `/home/taeja/microduck-replica` was newer than the pre-run
  marker; teacher SHA-256 unchanged `b7f169f5f99988d79551f5a183b76dc6506e148fd085516b34b7c8f86fde9dff`.
  The Replica rollout read this uncommitted working tree (Patch 5 active), as noted
  in section 1; this is a reproducibility caveat for the Replica reference numbers.
- No Replica STL/mesh/weights/scripts copied into the repository. Raw rollout npz
  files and comparison JSON were written to `/tmp/fidelity` only and not committed.
- GPU use: sequential single-env rollouts on the shared RTX 4060 (~20-30 s each,
  other processes held ~2.2 GiB; board usage stayed ~2.25 GiB). One transient Warp
  CUDA error 999 on the first Replica 500-step launch; immediate rerun succeeded.
