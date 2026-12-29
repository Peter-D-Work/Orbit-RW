# HD1910 teacher parity spec (ORW-80 to ORW-85)

What ORBIT needs so that the HD1910 walking teacher (velocity) and recovery teacher
(standup_v2) can be trained from scratch the way Replica trained them.

## 0. Sources, conventions, licensing

### 0.1 Sources

| Item | Value |
| --- | --- |
| Effective config | `params/env.yaml` and `params/agent.yaml` of the Replica runs `microduck_hd1910_velocity/2026-12-10_10-11-54_studio_2d2a09bd7675` and `microduck_hd1910_standup_v2/2026-12-21_14-02-55_studio_7ec863d77797`. These win over source code. |
| Walking teacher lineage | Run `..._eef03a274fe8` (iterations 0 to 12000), resumed by `..._2d2a09bd7675` to 20000 (`max_iterations` 40000, teacher is `model_20000.pt`). Both have identical `env.yaml`. |
| Recovery teacher | One run, 20000 iterations, `model_19999.pt`. |
| Formulas | Replica commit `456964aeb986`, plus, for standup, the uncommitted diff saved in the run's `git/` directory. The functions named below match the current Replica tree except `event_param_curriculum` (changed after standup training; semantics below are the staged update only). |
| Library | mjlab 1.3.0, rsl-rl-lib 5.0.1 (both repos pin the same versions). |
| ORBIT | `origin/main` at `c1fbf68`: `tasks/registry.py`, `engine-mjlab` `translate.py`, `mdp_terms.py`, `actuators.py`, `ppo_config.py`. |

### 0.2 Conventions

- Control step `dt` = 0.02 s (5 ms physics, decimation 4). One PPO iteration = 24 control steps.
  Curriculum `step` values are control steps (`common_step_counter`); `iteration = step / 24`.
- Every reward is multiplied by `weight * dt` (`scale_rewards_by_dt=true`).
- `q` joint position, `q0` default (HOME) joint position, `z` = root height minus env origin z.
  `(qw,qx,qy,qz)` = root quaternion. `cos_tilt = 1 - 2(qx^2+qy^2)`. `T = 2(qx^2+qy^2) = 1 - cos_tilt`.
- `smooth(x, lo, hi)`: `t = clamp((x-lo)/(hi-lo), 0, 1); t*t*(3-2t)`.
- **Signs.** Several Replica functions return a negative value and take a positive weight.
  The generic components below return a non-negative cost, so every penalty takes a
  **negative** weight. The tables give the ORBIT weight, already converted.
- "mjlab" column: a function shipped in mjlab 1.3.0 to reuse. "none" means ORBIT must write it.
- "ORBIT" column: existing component, or "missing".
- `LEGS`, `NECK`, `FEET`, `BASE` are task parameters. No builtin default may name duck joints or bodies.

Duck values (configuration of this task only):

| Symbol | Value |
| --- | --- |
| Joint order (14) | left hip_yaw, hip_roll, hip_pitch, knee, ankle; neck_pitch, head_pitch, head_yaw, head_roll; right hip_yaw, hip_roll, hip_pitch, knee, ankle |
| LEGS | indices 0-4 and 9-13 |
| NECK | neck_pitch, head_pitch, head_yaw, head_roll (indices 5-8) |
| BASE | `trunk_base` |
| FEET | sites `left_foot`, `right_foot`; geoms `left_foot_collision`, `right_foot_collision` |
| HOME | hip_yaw 0; hip_roll L -0.0873 / R 0.0873; hip_pitch -0.4579 / 0.4579; knee -0.0049 / 0.0049; ankle 0.453 / -0.453; neck_pitch 0.3491; head_pitch 0.3491; head_yaw 0; head_roll 0 |

### 0.3 Licensing

- Replica training code (`software/training`) is Apache-2.0 (upstream `pollen-robotics/microduck_rl`
  plus Replica's HD1910 additions). Porting functions requires keeping the attribution, shipping the
  Apache-2.0 text and marking changes. ORBIT currently has no root `LICENSE` or `NOTICE` file.
- `1910_m6.json` (servo parameters) is Apache-2.0 from `LuwuDynamics/xgoduck_rl` (commit `326d77a`).
  Keep the attribution if ORBIT stores those values.
- The Microduck 3D models and meshes are **CC BY-NC-SA (non-commercial)**. This covers the MJCF files
  and STLs that both teachers were trained on. Replica's docs outside `software/training` are
  CC BY-NC-SA 4.0; do not copy their text.
- No component in this spec needs those assets. Keep the duck values (HOME, sitting pose, target
  heights, CoM ranges) in the user's task configuration and out of ORBIT builtin defaults and fixtures.
- Not determined: whether numeric task constants tuned on the NC model, or policy checkpoints trained
  on it, count as derivatives. That needs a legal call before redistribution.

## 1. Cross-cutting prerequisites (not covered by ORW-80 to 85)

Without these, the terms below will not reproduce the teachers. Assign them to an issue.

| Item | Replica effective | ORBIT | Action |
| --- | --- | --- | --- |
| Action | joint position, `scale=1.0`, `offset=0`, `use_default_offset=true`, no clip; target = `q0 + a - encoder_bias` (mjlab) | `joint_position` (default scale 0.5) | set scale 1.0 |
| Actuator | BAM M6 from `1910_m6.json`, firmware `kp_fw=5`, `max_pwm` 0.97, stiff friction constraint | `parametric_servo` + `friction_shape="bam_m6"` | calibrate; see `docs/reports/m6-hd1910-fidelity-reconciliation.md` |
| Command delay | 3 to 6 physics steps, resampled every physics step | `delay_physics_steps_range=[3,6]` | exists |
| Supply voltage | per env `vin ~ U(7.4, 8.0)` sampled once at startup; `vin_eff = max(vin - g * sum_j abs(tau_prev_j), 7.0)`, `g ~ U(0, 0.2)` V/Nm once at startup, summed over all joints | `voltage_range` (resampled each reset); `voltage_sag_resistance` is fixed and per joint | **missing**: startup sampling and whole-robot sag with a per-env gain |
| Soft joint limits | `soft_joint_pos_limit_factor=0.9` | hardcoded 1.0 in `translate.py` | make configurable; `dof_pos_limits` depends on it |
| Model variant | velocity: walk MJCF (feet and a few self-collision geoms); standup: all-collisions MJCF | one model revision per task | user picks per task |
| Collisions | geoms `.*_collision`: contype/conaffinity 1, condim 1; feet condim 3, priority 1, friction 1.0; all other geoms disabled | `collisions=()` | **missing** |
| Solver | iterations 10, ls_iterations 20, implicitfast, pyramidal, Newton, impratio 1, `nconmax` 35, `njmax` 1500, `contact_sensor_maxmatch` 64 | 100 / 50 defaults, `nconmax` 64, `njmax` 128 | **missing** settings; `njmax` 128 is likely too small for the all-collisions model (not tested) |
| Terrain | plane, env spacing 2.0 | plane | exists |
| Episode | velocity 20 s; standup 6 s | `time_out.max_episode_steps` 1000 / 300 | exists |
| Envs | 2048 | experiment setting | exists |

Sensors the translator must create (names are internal):

| Sensor | Definition | Used by |
| --- | --- | --- |
| feet contact | FEET geoms (left first) against terrain body; fields `found`,`force`; `reduce=netforce`, 1 slot, `track_air_time=true` | gait rewards, critic, NaN check |
| self collision | BASE subtree against BASE subtree; `found`; `reduce=none`, 1 slot (ORBIT uses `maxforce`: found-only `none` reads 0 on its MuJoCo 4.1, POS stage, though not on Replica's 3.10) | `self_collisions` |
| foot height | mjlab `TerrainHeightSensorCfg`: one frame per foot site, ring radius 0.04 with 2 samples plus center, direction -z, `ray_alignment=yaw`, `max_distance` 1.0, geom group 0, `reduction=min` | velocity clearance, swing height, critic |
| angular momentum | MuJoCo `subtreeangmom` on BASE (duck MJCF declares `root_angmom`); add it if the model lacks one | `angular_momentum` |
| gyro | MuJoCo `gyro` at the IMU site (duck: `imu_ang_vel`) | critic `base_ang_vel` |

## 2. ORW-80: observation noise, delay and critic

ORBIT today: `enable_corruption=False` for every group, no noise, delay, bias or per-term clip
fields. Separate `actor` and `critic` groups already work.

### 2.1 Actor (61-D, identical in both tasks, `enable_corruption=true`, no history)

Order matters. Processing order per term is compute, noise, clip, scale, delay, history.
Noise is additive uniform `U(-n, n)`, resampled every step.

| # | Term (dim) | Formula | n | Delay (control steps) | ORBIT | mjlab |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `base_ang_vel` (3) | `rot(q_imu, omega_root_body)` | 0.03 | lag `U{0,1}`, per env, resampled every 64 steps with per-env phase, hold 0 | `base_ang_vel` without misalignment | none for misalignment |
| 2 | `projected_gravity` (3) | `rot(q_imu, g_body)` | 0.01 | same as 1 | `projected_gravity` without misalignment | none for misalignment |
| 3 | `joint_pos` (14) | `(q + encoder_bias) - q0` | 0.001 | 0 | `joint_pos` with `relative_to="default"`; **no `biased`** | `joint_pos_rel(biased=True)` |
| 4 | `joint_vel` (14) | `qd - qd0` (`qd0 = 0`) | 0.25 | fixed 1 | `joint_vel` | `joint_vel_rel` |
| 5 | `actions` (14) | previous raw policy action | none | 0 | `last_action` | `last_action` |
| 6 | `command` (3) | twist command | none | 0 | `velocity_commands` | `generated_commands` |
| 7 | `head_command` (4) | head pose command | none | 0 | `vector_commands` | `generated_commands` |
| 8 | `body_command` (6) | body pose command | none | 0 | `vector_commands` | `generated_commands` |

`q_imu` (mounting error): one rotation per env, axis = normalized `N(0, I3)`, angle `U(0, 6 deg)`,
sampled once on first use, never resampled, shared by terms 1 and 2.
Term 1 reads the root body angular velocity, not the gyro sensor.

### 2.2 Critic (`enable_corruption=false`, so configured noise is never applied; no delay)

| # | Term (dim) | Formula | Velocity | Standup | ORBIT | mjlab |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `base_lin_vel` (3) | root linear velocity, body frame | yes | yes | `base_lin_vel` | `base_lin_vel` |
| 2 | `base_ang_vel` (3) | gyro sensor, no misalignment | yes | yes | `sensor_reading` | `builtin_sensor` |
| 3 | `projected_gravity` (3) | clean | yes | yes | `projected_gravity` | `projected_gravity` |
| 4 | `joint_pos` (14) | `q - q0`, no encoder bias | yes | yes | `joint_pos` relative | `joint_pos_rel` |
| 5 | `joint_vel` (14) | `qd` | yes | yes | `joint_vel` | `joint_vel_rel` |
| 6 | `actions` (14) | previous action | yes | yes | `last_action` | `last_action` |
| 7 | `command` (3) | twist | yes | yes | `velocity_commands` | `generated_commands` |
| 8 | `foot_height` (2) | height sensor per foot, NaN/inf to 0 | yes | **no** | missing | `velocity.mdp.foot_height` |
| 9 | `foot_air_time` (2) | current air time, NaN/inf to 0 | yes | yes | missing | `velocity.mdp.foot_air_time` |
| 10 | `foot_contact` (2) | `found > 0` | yes | yes | `contact` (different sensor shape) | `velocity.mdp.foot_contact` |
| 11 | `foot_contact_forces` (6) | `sign(F) * log1p(abs(F))`, NaN/inf to 0 | yes | yes | missing | `velocity.mdp.foot_contact_forces` |
| 12 | `head_command` (4) | | yes | yes | `vector_commands` | `generated_commands` |
| 13 | `body_command` (6) | | yes | yes | `vector_commands` | `generated_commands` |

Critic dims: 76 velocity, 74 standup.

### 2.3 What to add

- On each observation field: `noise: [lo, hi]`, `delay: {min_lag, max_lag, update_period, per_env, hold_prob}`.
  Map to `ObservationTermCfg.noise` (`UniformNoiseCfg`) and `delay_*`; mjlab ships both.
- On the contract: `enable_corruption` (true for actor only).
- Components: `imu_ang_vel` and `imu_projected_gravity` with `max_misalignment_deg`, sharing one
  per-env quaternion per IMU; `joint_pos.biased`; `foot_height`, `foot_air_time`, `foot_contact`,
  `foot_contact_forces` with `foot_geom_names` / `foot_site_names`, wrapped in `nan_to_num`.
- Note: `joint_pos` without `relative_to="default"` returns absolute angles, which caused the
  survival gap measured in ORW-65. Both teachers need the relative form.

### 2.4 Implemented (ORW-80, PET-191)

- Any observation field takes `params.noise: [lo, hi]` and
  `params.delay: {min_lag, max_lag, update_period, per_env, hold_prob}`, on `student` and `teacher`
  contracts only. `enable_corruption` has no setting: a group is corrupted when one of its fields has
  noise.
- Components: `imu_ang_vel`, `imu_projected_gravity` (`max_misalignment_deg`, default 6), and
  `foot_height`, `foot_air_time`, `foot_contact`, `foot_contact_forces`, which read
  `scene.sensors.foot_height` / `feet_contact` and take no params. The critic gyro is
  `sensor_reading` on the model's gyro sensor.
- Evaluation and export remove noise and the mounting error, collapse a random lag to `min_lag` and
  keep a constant lag. `scene.randomization.observation_corruption: true` keeps the configured
  inputs. `joint_pos.biased` still follows `domain_randomization`.
- Distillation teacher groups are clean by default; an explicit `joint_pos.biased: true` on a
  teacher contract is kept. The critic never gets `biased` or delay. Replica labels actions from
  the student's own corrupted observations:
  `scene.randomization.teacher_observation_corruption: true` feeds a teacher the student's tensor
  when its contract has the same fields in the same order.
- Replica evaluates and exports in play mode with actor corruption still on. ORBIT differs on
  purpose.
- Exported manifests, evaluation specs and forensics omit `critic` / `privileged` contracts and the
  training-only params.
- Teacher-fold warm start ignores noise. A delay range, mounting error or `biased` that the teacher
  artifact or teacher contract declares must be the same on the student; an undeclared one makes no
  claim.

## 3. ORW-81: walking rewards and terminations (velocity)

`c` = twist command `(vx, vy, wz)`; `|c|t = norm(c_xy) + abs(c_wz)`; `active = |c|t > 0.01`.

| Replica name (weight) | Formula and params | ORBIT | mjlab | Generic component (params) |
| --- | --- | --- | --- | --- |
| `track_linear_velocity` (+2.0) | `exp(-(norm(c_xy - v_xy)^2 + v_z^2)/0.1)`, body frame, std `sqrt(0.1)` | `track_lin_vel_xy` std 0.3162 | `velocity.mdp.track_linear_velocity` | reuse |
| `track_angular_velocity` (+2.0) | `exp(-((c_wz - w_z)^2 + norm(w_xy)^2)/0.5)`, std `sqrt(0.5)` | `track_ang_vel_z` std 0.7071 | `velocity.mdp.track_angular_velocity` | reuse |
| `upright` (+2.0) | `exp(-norm(g_b_xy)^2/0.05)` for BASE, std `sqrt(0.05)` | missing (`flat_orientation_l2` is a different shape) | `velocity.mdp.upright` | `upright_gaussian(body_name, std)` |
| `pose` (+1.0) | `exp(-mean_j((q_j-q0_j)^2 / s_j^2))` over LEGS; `s` = standing table if `\|c\|t < 0.01`, walking if `< 1.5`, else running | missing | `velocity.mdp.variable_posture` | `posture_by_speed(joint_names, command_name, std_standing, std_walking, std_running, walking_threshold, running_threshold)` |
| `body_ang_vel` (-0.05) | `wx^2 + wy^2` of BASE, world frame | missing | `velocity.mdp.body_angular_velocity_penalty` | `body_ang_vel_xy_l2(body_name)` |
| `angular_momentum` (-0.02) | `norm(L_subtree)^2` | missing | `velocity.mdp.angular_momentum_penalty` | `angular_momentum_l2(body_name)` |
| `dof_pos_limits` (-1.0) | `sum_j max(lo_j - q_j, 0) + max(q_j - hi_j, 0)` on soft limits (factor 0.9) | missing | `envs.mdp.joint_pos_limits` | `joint_pos_limits(joint_names)` |
| `action_rate_l2` (-0.1, curriculum to -1.0) | `sum(a_t - a_{t-1})^2` | `action_rate_l2` | `envs.mdp.action_rate_l2` | reuse |
| `air_time` (+3.0) | `active * sum_feet [0.125 < current_air_time < 0.3]` | missing | `velocity.mdp.feet_air_time` | `feet_air_time(foot_geom_names, threshold_min, threshold_max, command_name, command_threshold)` |
| `foot_clearance` (-2.0) | `active * sum_feet abs(h - 0.02) * norm(v_site_xy)` | missing | `velocity.mdp.feet_clearance` | `feet_clearance(foot_site_names, target_height, ...)` |
| `foot_swing_height` (-0.25) | while airborne `peak = max(peak, h)`; on first contact `active * sum (peak/0.02 - 1)^2`; then reset peak | missing | `velocity.mdp.feet_swing_height` (class) | `feet_swing_height(foot_geom_names, foot_site_names, target_height, ...)` |
| `foot_slip` (-0.1) | `active * sum_feet in_contact * norm(v_site_xy)^2` | missing | `velocity.mdp.feet_slip` | `feet_slip(foot_geom_names, foot_site_names, ...)` |
| `self_collisions` (-1.0) | `sum found` of the self-collision sensor (no force history, so the 10 N threshold is unused) | missing | `velocity.mdp.self_collision_cost` | `self_collision(root_body)` |
| `head_pose_tracking` (+2.0) | `mean_j exp(-((q_j - q0_j - cmd_j)/0.5)^2)` over NECK | missing | none | `command_joint_pos_tracking(joint_names, command_name, std)` |
| `head_pose_bias` (0 at start, curriculum to -3.0) | `e = q - q0 - cmd` over NECK; `ema = (1-a)*ema + a*e`, `a = min(1, dt/tau)`, `tau` 1.0 s; `ema` zeroed when `episode_length <= 1`; cost `mean abs(ema)`; no gate in velocity | missing | none | `command_joint_bias(joint_names, command_name, tau_s, gate?)` |

`pose` std tables (patterns resolve against LEGS):

| Joint | standing | walking = running |
| --- | --- | --- |
| hip_yaw | 0.1 | 0.3 |
| hip_roll | 0.05 | 0.05 |
| hip_pitch | 0.15 | 0.4 |
| knee | 0.15 | 0.4 |
| ankle | 0.1 | 0.25 |

NECK tracking: command components are matched to joints in model order. The component must take an
explicit ordered `joint_names` list.

### Terminations (velocity)

| Name | Condition | time_out | ORBIT | mjlab |
| --- | --- | --- | --- | --- |
| `time_out` | 1000 steps | yes | `time_out` | `time_out` |
| `fell_over` | `acos(-g_b_z) > 70 deg` (1.2217 rad) | no | `bad_orientation` | `bad_orientation` |
| `out_of_terrain_bounds` | always false on a plane | yes | missing (no effect) | `velocity.mdp.out_of_terrain_bounds` |
| `nan_state` | any non-finite joint pos/vel, root pose/velocity, or feet contact force | no | missing | `envs.mdp.nan_detection` checks sim data; extend to sensor force |

`out_of_terrain_bounds` can be skipped while ORBIT teachers train on a plane.

## 4. ORW-82: recovery and pose rewards, terminations (standup)

No gait, velocity-tracking or orientation-termination terms. Shared with section 3, same formula:

| Name | Standup weight |
| --- | --- |
| `body_ang_vel` | -0.05 |
| `angular_momentum` | -0.02 |
| `dof_pos_limits` | -1.0 |
| `action_rate_l2` | -0.1, curriculum to -1.0 |
| `self_collisions` | -1.0 |
| `head_pose_tracking` | +0.75 |
| `head_pose_bias` | 0, curriculum to -1.5, **gated**: `gate = smooth(z, 0.09, 0.11) * s`, `s = smooth(45 - tilt_deg, 0, 25)` (1 below 20 deg, 0 above 45 deg). `gate` multiplies `e` before the EMA and multiplies the output again |

Standup-only (all use root height `z` and root quaternion; none has a mjlab equivalent):

| Replica name | ORBIT weight | Formula and params | ORBIT | Generic component (params) |
| --- | --- | --- | --- | --- |
| `pose_stand_legs` | +2.0 | `mean_LEGS exp(-((q-q0)/0.5)^2)` (mean of per-joint Gaussians; mjlab `posture` is the Gaussian of the mean and is not equivalent) | missing | `joint_target_gaussian(joint_names, std, target_overrides?)` |
| `pose_stand_l1` | -1.25 | `mean_LEGS abs(q-q0)` | missing | `joint_target_l1(joint_names, target_overrides?)` |
| `height_stand` | +1.0 | `exp(-((z-0.115)/0.04)^2)` | missing | `base_height_gaussian(body_name, target_height, std)` |
| `height_stand_sharp` | +1.0, curriculum | same, std 0.015 | missing | same component |
| `height_stand_l1` | -7.5 | `abs(z - 0.115)` | missing | `base_height_l1(body_name, target_height)` |
| `com_upward_velocity` | +0.75 | `max(v_z, 0) * [z < 0.125]` | `upward_velocity(max_height=0.125)` | reuse |
| `gentle_rise` | -0.005 | `abs((v_z - v_z_prev)/dt)`; 0 when `episode_length <= 1` | missing | `base_vertical_accel_l1(body_name)` |
| `arrival_damping` | 0, curriculum to -0.05 | `(wx^2+wy^2) * smooth(z, 0.09, 0.11) * smooth(45 - tilt_deg, 0, 25)`, BASE world frame | missing | `body_ang_vel_xy_l2` with optional `height_gate`, `tilt_gate` |
| `upright_linear` | +1.5 | `cos_tilt` | missing | `upright_cos(body_name)` |
| `upright_sharp` | +1.5, curriculum | `exp(-T/0.09) * smooth(z, 0.06, 0.115)` | missing | `upright_gaussian` with optional `height_gate` (note the exponent uses `T/std^2`, `T = 1 - cos_tilt`, unlike the velocity `upright` which uses `sin^2`) |
| `standing_composite` | +3.75, curriculum | `exp(-((z-0.115)/0.04)^2) * exp(-T/0.16) * exp(-mean_LEGS((q-q0)^2)/0.16)` | missing | `standing_composite(body_name, target_height, height_std, upright_std, pose_std, joint_names)` |
| `body_pose_tracking` | 0, curriculum to +4.0 | `(r_z + r_roll + r_pitch)/3`; `r_z = exp(-((z - (0.115 + cmd_dz))/0.01)^2)`; `r_roll = exp(-((roll - cmd_roll)/5 deg)^2)`; same for pitch. Command indices 2, 3, 4 | missing | `body_pose_command_tracking(body_name, command_name, nominal_height, z_std, angle_std, axis_weights)` |
| `joint_torque_rate_l2` | 0, curriculum to -0.001 | `sum_j (tau_t - tau_{t-1})^2` from actuator force; previous value reset on episode reset | missing | `joint_torque_rate_l2(joint_names)` |

Implemented names differ in two places. `upright_sharp` is `upright_cos_gaussian`, a separate component
because `upright_gaussian` uses `sin^2`. `joint_torque_rate_l2` takes no params and sums every
actuator, as Replica does. `gentle_rise` keeps the previous `v_z` across resets and masks the first
step.

Replica's `body_pose_tracking_locomotion` also has x, y and yaw axes measured against the feet; their
weights are 0 here, so the generic component can omit them at first.

`upright_linear`, `upright_sharp` and `standing_composite` use `qx, qy` directly; keep the formulas
above so that values match.

ORBIT's `orientation_progress`, `height_progress`, `state_condition_penalty` and
`recovery_success_bonus` are not used by this teacher. Do not add them to the parity task.

### Terminations (standup)

`time_out` (300 steps), `out_of_terrain_bounds` (no effect on a plane), `nan_state`, as in section 3.
There is no `bad_orientation` and no height termination; do not set `scene.reset.fall_height`.

## 5. ORW-83: events and domain randomization

"Startup" samples once per env for the whole run; "reset" resamples every episode; offsets and scales
apply to model defaults and do not accumulate.

| Replica name | Mode, parameters | Tasks | ORBIT | mjlab | Generic component (params) |
| --- | --- | --- | --- | --- | --- |
| `reset_base` | reset: x, y `U(-0.5,0.5)`, yaw `U(-3.14,3.14)`, z `U(0.12,0.13)` (velocity) or `U(0.01,0.05)` (standup, then overwritten), zero velocity | both | `reset_root_state` (no ranges); `reset_pose_mixture` with one mode works | `reset_root_state_uniform` | add `pose_range` to `reset_root_state` |
| `reset_robot_joints` | reset: `q0 + 0`, zero velocity | both | `reset_joints` range `[0,0]` | `reset_joints_by_offset` | reuse |
| `set_ground_state` | reset, after `reset_base`; section 5.1 | standup | `reset_pose_mixture`, gaps in 5.1 | none | extend `reset_pose_mixture` |
| `push_robot` | interval `U(3,6)` s: add `U(-0.3,0.3)` m/s to x and y root velocity | both | `push_root_velocity` | `push_by_setting_velocity` | reuse |
| `foot_friction` | startup: sliding friction **abs** `U(0.7,1.3)`, one value shared by both foot geoms | both | `scene.friction_range` hits every geom, per reset | `dr.geom_friction(shared_random=True)` | `geom_friction_randomize(geom_names, range, operation, shared, mode)` |
| `encoder_bias` | startup: per joint `U(-0.015,0.015)` rad; affects actor `joint_pos` and the action target | both | missing | `dr.encoder_bias` | `encoder_bias_randomize(joint_names, range)` |
| `randomize_com` | reset: BASE CoM offset, each axis `U(-r,r)`, `r` 0.003 m, curriculum | both | missing | `dr.body_com_offset` | `body_com_randomize(body_names, range)` |
| `randomize_head_com` | reset: same on bodies `neck`, `neck_pitch`, `yaw_roll_motion`, `(bottom_head_shell\|jaw_soft)`, `bearing_roll`, independent per body | both | missing | `dr.body_com_offset` | second instance of the same component |
| `randomize_armature` | reset: scale `U(0.9,1.1)` per joint | both | missing | `dr.joint_armature` | `joint_armature_randomize(joint_names, scale_range)` |
| `randomize_mass_inertia` | startup: BASE, `pseudo_inertia(alpha_range=(-0.025647, 0.024395))`, i.e. mass and inertia scaled by `e^(2 alpha)` in `[0.95, 1.05]` | both | missing | `dr.pseudo_inertia` | `body_mass_inertia_randomize(body_names, scale_range)` |
| `randomize_joint_friction` | reset: **one** factor `U(0.9,1.1)` per env multiplying the BAM friction budget (not the viscous term) | both | `actuator_dynamics_randomize.friction_scale_range` samples per joint and also scales viscous. `joint_friction_randomize` writes `dof_frictionloss`, which `bam_m6` overwrites every step | none | add `friction_shared: true`, `scale_viscous: false` |
| IMU misalignment | startup, 6 deg | both | missing | none | section 2 |
| supply voltage, sag gain, delay | section 1 | both | partial | none | section 1 |
| `reset_action_history` | reset: clears reward history buffers | both | stateful rewards already reset | | each stateful component implements `reset(env_ids)`, except `feet_swing_height`, which keeps mjlab's carry-over |

Implemented in ORW-83 (PET-194). `reset_base`, `push_robot` and `reset_robot_joints` map to
`reset_root_state` (`pose_range`, an offset on the default root pose), `push_root_velocity` and
`reset_joints`; the other rows to the components named above, which call mjlab's `dr` functions.
Supply voltage and sag are actuator model fields `supply_voltage_range`, `voltage_sag_gain_range`
and `voltage_floor` (run values `[7.4, 8.0]`, `[0.0, 0.2]`, `7.0`; unset keeps the old behaviour),
and encoder bias reaches the actor observation through `joint_pos.biased`. `base_com` and
`expand_bam_friction_fields` have no component (section 8). The IMU misalignment belongs to ORW-80.

Evaluation (protocol and checkpoint) and export switch this randomization off: the five DR events
are removed, and `reset_root_state.pose_range`, `supply_voltage_range` and `voltage_sag_gain_range`
collapse to their midpoints. A scene with `randomization.domain_randomization: true` keeps it, for
robustness scenes. Pushes, `reset_joints` / `reset_pose_mixture` sampling and `task.randomization`
run in evaluation as before.

### 5.1 Ground-state spawn (standup)

Mode drawn per env per reset from the weights (section 6 schedules them). `yaw ~ U(-pi, pi)`.

| Mode | Initial weight | Orientation | z (m) | Joints |
| --- | --- | --- | --- | --- |
| face_down | 0.2 | `Rz(yaw) Ry(+90)` | `U(0.05,0.09)` | HOME |
| face_up | 0.0 | `Rz(yaw) Ry(-90) Rz_body(U(-90,90) deg)` | `U(0.05,0.09)` | HOME |
| left_side | 0.1 | quat `(s cy, -s cy, -s sy, s sy)` | `U(0.05,0.09)` | HOME |
| right_side | 0.1 | quat `(s cy, s cy, s sy, s sy)` | `U(0.05,0.09)` | HOME |
| sitting | 0.3 | `Rz(yaw) Ry(U(-10,10) deg) Rx(U(-10,10) deg)` | `U(0.05,0.09)` | overrides plus `N(0, 0.12)` on all 14 |
| standing | 0.3 | as sitting | `U(0.11,0.12)` | HOME |

`s = 2^-0.5`, `cy, sy = cos, sin(yaw/2)`, quaternions are `(w,x,y,z)`. Root velocity is zero.

Sitting angles (absolute, rad):

| Index | Joint | Sitting angle |
| --- | --- | --- |
| 0 | left hip_yaw | HOME (not overridden) |
| 1 | left hip_roll | 0.0 |
| 2 | left hip_pitch | -0.4079 |
| 3 | left knee | 1.35 |
| 4 | left ankle | 0.0 |
| 5-8 | neck and head | HOME |
| 9 | right hip_yaw | HOME (not overridden) |
| 10 | right hip_roll | 0.0 |
| 11 | right hip_pitch | 0.4079 |
| 12 | right knee | -1.35 |
| 13 | right ankle | 0.0 |

The override dict in `env.yaml` is `{1:0.0, 2:-0.4079, 3:1.35, 4:0.0, 10:0.0, 11:0.4079, 12:-1.35, 13:0.0}`.

`reset_pose_mixture` fit:

- Orientation works as is. ORBIT composes `quat_from_euler_xyz(noise) * mode_quat` in the world
  frame, so for face_up with mode yaw 0, roll noise `+-pi/2` plus yaw noise `+-pi` reproduces the
  body-axis roll.
- z and xy: `root_position` plus uniform noise. Matches.
- Joints: use `joint_position_offset = angle - q0`. Gaps: ORBIT noise is uniform, Replica's is
  Gaussian (add `joint_position_noise_std`); ORBIT clamps to soft limits, Replica does not.

## 6. ORW-84: commands and curricula

### 6.1 Commands

| Command | Velocity | Standup |
| --- | --- | --- |
| twist resample (s) | `U(3,8)` | `U(6,12)` |
| `vx` / `vy` / `wz` ranges | +-0.4 / +-0.3 / +-1.0 | +-0.01 / +-0.01 / +-0.05 |
| `rel_standing_envs` | 0.02, curriculum to 0.25 | 0.0 |
| `rel_forward_envs` | 0.2 | 0.2 |
| `rel_turn_in_place_envs` | 0.15 | 0.0 |
| heading | `heading_command=true`, `rel_heading_envs=0` (inactive) | off |
| `rel_world_envs`, `init_velocity_prob` | 0, 0 | 0, 0 |
| head_pose (dim 4) | resample `U(2,5)`, zero_command_prob 0, ranges by curriculum | same |
| body_pose (dim 6: dx, dy, dz, roll, pitch, yaw) | resample `U(2,5)`, zero prob 0, fixed +-0.005 m and +-0.05 rad | resample `U(2,5)`, **zero prob 0.3**, curriculum |

Twist sampling order (mjlab `UniformVelocityCommand` plus Replica's subclass):

1. `vx, vy, wz` uniform.
2. Mark standing with probability `rel_standing_envs`.
3. With probability `rel_forward_envs`: `vx = max(abs(vx), 0.3)`, `vy = wz = 0`.
4. With probability `rel_turn_in_place_envs`: `vx = vy = 0`, `wz = +-U(0.4,1.0) * max(abs(wz range))`, clear standing.
5. Every step: standing envs are zeroed.

Effect in standup: 20% of envs observe `vx = 0.3`, far outside the +-0.01 range, because of the 0.3
floor in step 3. No standup reward reads the twist. Reproduce it for parity.

pose command sampling: independent uniform per component, then the whole vector is zeroed with
`zero_command_prob`.

| Need | ORBIT | mjlab | Generic component (params) |
| --- | --- | --- | --- |
| twist options | `uniform_velocity`: ranges and heading only, resample fixed at 10 s | `UniformVelocityCommandCfg` has all but turn-in-place | add `resampling_time_range`, `rel_standing_envs`, `rel_forward_envs`, `rel_heading_envs`, `heading_control_stiffness` (0.5), `rel_turn_in_place_envs`, `turn_in_place_min_fraction` (0.4) |
| pose commands | `uniform_vector` | none | add `zero_command_prob`; ranges must be curriculum-mutable |

### 6.2 Curricula

All are step functions (last stage whose `step` has been passed). Iterations = step / 24.

Both tasks:

| Name | Target | Stages `iteration: value` |
| --- | --- | --- |
| `action_rate_weight` | `action_rate_l2` | 0: -0.1, 500: -0.2, 750: -0.4, 1000: -0.6, 1250: -0.8, 1500: -1.0 |
| `head_pose_range` | head command, +-`[neck_pitch, head_pitch, head_yaw, head_roll]` | 0: `.05,.05,.07,.015`; 500: `.17,.17,.21,.047`; 1000: `.39,.39,.49,.11`; 1500: `.72,.72,.91,.2`; 2000: `1.1,1.1,1.4,.31` |
| `com_range` | `randomize_com` r (m) | 0: 0.003, 500: 0.005, 1000: 0.01, 1500: 0.015 |
| `head_com_range` | `randomize_head_com` r (m) | 0: 0.003, 500: 0.005, 1000: 0.01 |

Velocity only:

| Name | Target | Stages |
| --- | --- | --- |
| `standing_envs` | `rel_standing_envs` | 0: 0.02, 500: 0.05, 750: 0.1, 1000: 0.15, 1500: 0.2, 2000: 0.25 |
| `head_pose_bias_weight` | ORBIT sign | 0: 0, 600: -1, 1000: -2, 1500: -3 |
| `body_pose_range` | body command | single stage, constant; can be omitted |

Standup only:

| Name | Target | Stages |
| --- | --- | --- |
| `ground_state_mix` | mode weights `(stand, sit, down, up, left, right)` | 0: `.30,.30,.20,0,.10,.10`; 600: `.20,.20,.25,.10,.125,.125`; 1500: `.15,.15,.20,.20,.15,.15`; 2500: `.10,.10,.20,.20,.20,.20` |
| `push_magnitude` | push x, y (m/s) | 0: 0, 500: +-0.08, 1000: +-0.3 |
| `arrival_damping_weight` | ORBIT sign | 0: 0, 3000: -0.025, 4000: -0.05 |
| `head_pose_bias_weight` | ORBIT sign | 0: 0, 3000: -0.5, 4000: -1.5 |
| `torque_rate_weight` | ORBIT sign | 0: 0, 3000: -0.001 |
| `body_pose_tracking_weight` | | 0: 0, 2500: 1.5, 3000: 3.0, 4000: 4.0 |
| `body_pose_range` | `dz` (m); roll, pitch (deg). `dx, dy` stay +-0.005, yaw +-0.05 rad | 0: dz +-0.005, +-0.05 rad; 2500: `[-0.01,0.005]`, 8; 3000: `[-0.018,0.008]`, 12; 4000: `[-0.04,0.03]`, 15 |
| `height_stand_sharp_weight` | | 0: 1.0, 3000: 0.5, 4000: 0.2 |
| `upright_sharp_weight` | | 0: 1.5, 3000: 1.0, 4000: 0.5 |
| `standing_composite_weight` | | 0: 3.75, 3000: 2.5, 4000: 1.5 |

| Need | ORBIT | mjlab | Action |
| --- | --- | --- | --- |
| staged reward weight | `reward_weight_curriculum` is linear between two points | `envs.mdp.reward_curriculum(reward_name, stages=[{step, weight}])` | add `stages` form backed by mjlab |
| ground-state mix | `event_param_curriculum` `mode_weights`, `interpolation="step"` | none | exists |
| push magnitude | `velocity_scale` 0, 0.26667, 1.0 of a +-0.3 push | none | exists |
| CoM range | missing | none (`reward_curriculum` and `termination_curriculum` only) | `event_param_curriculum` parameter `range` |
| command ranges, standing fraction | missing | `velocity.mdp.commands_vel` covers velocity ranges only | `command_param_curriculum(command_name, parameter, stages)` |

Step counter: resume must restore `common_step_counter` (`MjlabOnPolicyRunner.load` does, and ORBIT
resume goes through it). ORBIT warm start resets it to 0, which is correct for a new curriculum.

### 6.3 Implemented (ORW-84, PET-195)

Commands: `uniform_velocity` takes `resampling_time_range`, `rel_standing_envs`, `rel_forward_envs`,
`rel_heading_envs`, `heading_control_stiffness`, `rel_turn_in_place_envs` and
`turn_in_place_min_fraction` (0.4); `uniform_vector` takes `zero_command_prob`. Unset params keep the
previous behaviour, so set `rel_heading_envs: 0` explicitly (the mjlab default is 1.0).

Stage curricula take `stages: [{iteration, value}]` starting at iteration 0. The env-step threshold is
`iteration * num_steps_per_env`, so parity needs `num_steps_per_env: 24`. Replica's functions differ in
whether a stage applies on its step (`>=`, `boundary: "at"`, default) or one step later (`>`,
`boundary: "after"`). mjlab's `reward_curriculum` uses `>=` and is therefore not used.

| Replica function | Curricula | ORBIT component | `boundary` |
| --- | --- | --- | --- |
| `reward_weight` | all `*_weight` rows | `reward_weight_stage_curriculum` | `after` |
| `standing_envs_curriculum` | `standing_envs` | `command_param_curriculum`, `rel_standing_envs` | `after` |
| `pose_command_range_curriculum` | `head_pose_range`, `body_pose_range` | `command_param_curriculum`, `ranges` `{low, high}` | `at` |
| `com_range_curriculum` | `com_range`, `head_com_range` | `event_param_curriculum`, `range`, `interpolation: step` | `after` |
| `push_curriculum` | `push_magnitude` | `event_param_curriculum`, `velocity_scale` 0, 0.26667, 1, `step` | `after` |
| `event_param_curriculum` | `ground_state_mix` | `event_param_curriculum`, `mode_weights`, `step` | `at` |

`body_pose_range` in velocity is a single constant stage and can be omitted. Resume restores
`common_step_counter`; the walking teacher's resumed run started at counter 288048 with every
curriculum at its last stage. ORBIT warm start resets it to 0.

Evaluation and export always remove the stage curricula, `event_param_curriculum` with `range`, the
velocity params above and `zero_command_prob`. `reward_weight_curriculum` and the other
`event_param_curriculum` parameters behave as before.

## 7. ORW-85: PPO

| Setting | Teachers | ORBIT | Action |
| --- | --- | --- | --- |
| actor / critic hidden dims | 512, 256, 128 | profile key (default 64, 64) | set in profile |
| activation | elu | profile key (elu) | none |
| obs_normalization (both) | true | profile key (false) | set |
| distribution | Gaussian, `init_std` 1.0, scalar | same, fixed | none |
| learning_rate | 1e-3, adaptive schedule | profile key (3e-4) | set |
| num_steps_per_env | 24 | profile key (24) | none |
| clip_param | 0.2 | profile key (0.2) | none |
| num_learning_epochs | 5 | fixed at **2** | **add profile key** |
| num_mini_batches | 4 | fixed 4 | expose |
| gamma / lam | 0.99 / 0.95 | fixed, same | expose |
| entropy_coef | 0.01 | fixed, same | expose |
| desired_kl / max_grad_norm | 0.01 / 1.0 | fixed, same | expose |
| value_loss_coef / clipped value loss | 1.0 / true | fixed, same | expose |
| normalize_advantage_per_mini_batch | false | not set (mjlab default) | none |
| symmetry, RND, BC | none | none | none |
| seed | 42 | experiment setting | set |
| num_envs | 2048 | experiment setting | set |
| iterations / save interval | velocity 20000 / 2000; standup 20000 / 250 | experiment settings | set |

Add the new keys (the rows marked add or expose) to `PPO_HYPERPARAMETER_KEYS`, `validate_algorithm_profile`,
`PpoRunnerParams` and the run manifest. A seeded profile such as `ppo_locomotion_teacher` can hold
these values without changing `ppo_default`.

## 8. Excluded: zero-weight, disabled or no-op in the effective config

Do not implement these for parity.

| Item | Reason |
| --- | --- |
| velocity `body_pose_tracking` (`body_pose_tracking_6d`) | weight 0 and no weight curriculum. The body command and its 6-D observation stay |
| velocity `soft_landing`, `command_vel`, `terrain_levels` curricula | removed |
| `height_scan` observations, actor `base_lin_vel`, standup critic `foot_height` | removed |
| `base_com` event | `body_names=[]` resolves to no bodies, so it does nothing |
| `expand_bam_friction_fields` event | empty function (ORBIT has its own `actuator_bam_m6_friction_fields`) |
| kp/kd gain and joint damping randomization | disabled in both tasks (V3 only) |
| encoder-backlash joints, hardware-aligned action, `action_over_limit` | other task variants |
| critic observation noise | configured, corruption disabled |
| `out_of_terrain_bounds` | always false on a plane |

Terms with initial weight 0 that a curriculum turns on (`head_pose_bias`, `arrival_damping`,
`joint_torque_rate_l2`, `body_pose_tracking` in standup) are **included**.

## 9. Acceptance checks for builders

1. Build both ORBIT environments and compare actor dim 61 and critic dim 76 / 74, in term order.
2. For each reward, evaluate ORBIT and the formula here on the same pinned states; require equality
   within float32 tolerance. Include a penalty-sign check.
3. Force `common_step_counter` to each stage boundary and read back weights, ranges and mode weights.
4. Sample 10k resets and compare orientation, height and joint distributions per spawn mode.
5. No builtin default contains a duck joint, body, geom or site name.

## 10. Hard items and open questions

- Whole-robot voltage sag and startup-sampled voltage need a change in the actuator pipeline.
- IMU misalignment must be one quaternion shared across two observation terms.
- Stateful rewards (bias EMA, previous torque and `v_z`) need correct partial reset. `feet_swing_height`
  follows mjlab 1.3.0 and keeps its peak across resets, as the teacher was trained.
- Foot height sensor, collision configuration and solver settings are scene-schema work.
- Actuator fidelity: ORW-65 found remaining step-response differences between BAM and
  `parametric_servo`. Parity of the task terms does not prove the trained policy transfers.
- Not determined: whether `njmax=128` overflows with the all-collisions model; whether a from-scratch
  ORBIT run reaches the teachers' performance (no training was run for this spec).
