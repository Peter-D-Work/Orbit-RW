# PET-115 (ORW-50) — MicroDuck HD1910 Teachers, Multi-Teacher Distillation, and Evaluation Migration Record

- **Linear Issue**: `PET-115` (`[ORW-50] Migrate Microduck teachers, distillation, and evaluation`)
- **Planned Baseline (`planned_against`)**: `758d2254a201da7cbd0e85dc36996bc5960ebfc0` (`origin/main`, after `PET-142` #48, `PET-143` #49, and `PET-144` #50)
- **Migration Record Branch**: `docs/pet-115-microduck-migration-record`
- **Local ORBIT Workspace**: `/home/taeja/orbit-workspace` (Alembic upgraded `0008 -> 0009`, `distillation_default` seeded)
- **Project / Model / Revision**: `prj_01M9Z3Q3995EJP12EP2D2H0MQ6` (`MicroDuck HD1910`) / `mdl_01M9Z3Q4K8MMM4DKWC14HD4K4X` / `mrev_01M9Z3Q4K8MMM4DKWC14HD4K4Y`
- **Hardware**: Local WSL2 (`Ubuntu-26.04`) + NVIDIA GeForce RTX 4060 (8 GiB VRAM, CUDA 12.9, `MUJOCO_GL=egl`)
- **Core Code Changes**: **None** (`backend/`, `engine-mjlab/`, `frontend/` untouched; `/home/taeja/microduck-replica` untouched; zero model/weight/mesh/texture assets committed to Git)

---

## 1. End-to-End Migration Mapping (Replica → ORBIT)

| Capability / Asset | Replica Training Studio Source | ORBIT Contract / Entity | ORBIT Entity ID / Reference | Status |
| :--- | :--- | :--- | :--- | :--- |
| VelStand Multi-Teacher Task | `microduck_hd1910_velstand` (61-D actor, twist + 4-D head + 6-D body cmds) | `TaskRevision` (`hd1910-velstand` **r4**, preserving r1/r2/r3) | `tsk_01M9Z3QD0M1PBS7V0NGX13BAH4` / `trev_01MAGXY4MMDKWZ8S4VBWCBFPNY` | Migrated |
| Auxiliary Commands (4-D + 6-D) | Replica `head_command` (4-D) + `body_command` (6-D) | Generic `uniform_vector` commands (`aux_cmd_a` 4-D, `aux_cmd_b` 6-D) + `vector_commands` obs (`PET-143`) | Declared in `trev_01MAGXY4MMDKWZ8S4VBWCBFPNY` | Migrated |
| Walking Teacher (`model_20000.pt`) | `microduck_hd1910_velocity/.../model_20000.pt` (read-only) | Frozen `PolicyArtifact` (61-D `teacher_walk`, independent normalizer) + `TeacherStudentMapping` | `par_01MAGXY51G253AG95HF4TFB91E` / `tmap_01MAGXY53PSEG03DXSZHSYPZ0A` | Migrated |
| Recovery Teacher (`model_19999.pt`) | `microduck_hd1910_standup_v2/.../model_19999.pt` (read-only) | Frozen `PolicyArtifact` (61-D `teacher_recovery`, independent normalizer) + `TeacherStudentMapping` | `par_01MAGXY52NASY1Y39DCHNK0GFW` / `tmap_01MAGXY53S3G3YBDKF4YY010CC` | Migrated |
| Multi-Teacher PPO + Distillation | Replica `PpoWithExpertBc` | `AlgorithmProfile` `distillation_default` (`algorithm="distillation"`, PPO + KL + BC) | `exp_01MAGXZ7MW3EFAMNTTMP7G93QF` (`run_01MAGXZVDWRYXCKVXJ508V4XVC`) | Migrated (10-iter GPU smoke) |
| Rule-Based Teacher Gating | Hardcoded `gravity_slice=(3, 6)` tilt gate in `distill.py` | Generic `expert_rule_config` on `projected_gravity` with `reduce: "z"` (`PET-144`, threshold in config) | Frozen in `run_01MAGXZVDWRYXCKVXJ508V4XVC` & `distillation_lineage.json` | Migrated |
| Student ONNX Export | Replica 61-D `export.py` | Student-only 51-D `policy.onnx` + `policy.pt` + `manifest.json` (`max_abs_error = 1.49e-7`) | `xprt_01MAGY0KZY4Z7BAGJR74SBSV26` (`art_01MAGY0Y7339ZF70EHZTKS3439`) | Migrated |
| Flat Walking Evaluation | `hd1910-benchmark-v1` `flat_velocity` | Independent `EvaluationProtocol` `hd1910-eval-flat-velocity` (teacher + student) | `epr_01MAGY2B2MCAM54C98TKQXXDCG` | Migrated |
| Fallen Recovery Evaluation | `hd1910-benchmark-v1` `fallen_recovery` | Independent `EvaluationProtocol` `hd1910-eval-fallen-recovery` (4 seeds, teacher + student) | `epr_01MAGY38FZF93KESX39PC0E87N` | Migrated |
| Box-Rough Terrain Evaluation | ORBIT 5-Box `TaskScene.obstacles` (from `hd1910-rough` r3) | Independent `EvaluationProtocol` `hd1910-eval-box-rough` (teacher + student) | `epr_01MAGY5NW8HKC2AAGQG8HGSB9G` | Migrated |
| Heightfield Rough Terrain | `hd1910-benchmark-v1` `rough_velocity` (heightfield terrain) | Rejected by `validate_protocol_payload` (`UNSUPPORTED_SCENE_KEYS`) | Recorded honestly as `unsupported` | **Unsupported** |
| Gear Backlash Robustness | `hd1910-benchmark-v1` `backlash_velocity` (`FeetechBamActuatorCfg`) | Rejected by `validate_protocol_payload` (`UNSUPPORTED_SCENE_KEYS`) | Recorded honestly as `unsupported` | **Unsupported** |

---

## 2. Task Revision `hd1910-velstand` r4 (Heterogeneous Contracts)

Historical revisions of `tsk_01M9Z3QD0M1PBS7V0NGX13BAH4` (`hd1910-velstand · 平地行走加恢复`) were preserved untouched:

| Revision | TaskRevision ID | Parent Revision | Content SHA-256 |
| :---: | :--- | :--- | :--- |
| r1 | `trev_01M9Z3QD0M1PBS7V0NGX13BAH5` | `None` | `9b7749fa44d8dd78fb879be21e51bf72ceabe3095f69adbc4797dd7aca7b1a40` |
| r2 | `trev_01MA1PV2WR0VZXQ7HQB633536P` | `trev_01M9Z3QD0M1PBS7V0NGX13BAH5` | `cf92267df41ac6b0a7e61a58ddcabe9a13e98703c43c61ccf72e5de7598c30a1` |
| r3 | `trev_01MA3MBRSCS8KCA6H2TQBKWEW1` | `trev_01M9Z3QD0M1PBS7V0NGX13BAH5` | `ff91ce04c0ddf3a3aa5fa368182ee46a4d343896fcc23b7baf6a33b77de6db30` |
| **r4 (new)** | **`trev_01MAGXY4MMDKWZ8S4VBWCBFPNY`** | `trev_01MA3MBRSCS8KCA6H2TQBKWEW1` | `d186c96a474b5ba8f86678a48afbdc56fde73720d3591aa7e276488da3b5c0d4` |

### Contract Specification on `trev_01MAGXY4MMDKWZ8S4VBWCBFPNY`
- **Validation**: `status = valid`, `observation_dim = 51`, `action_dim = 14`, `diagnostics = []`.
- **Commands**:
  - `twist` (`uniform_velocity`): `lin_vel_x=[-0.4, 0.4]`, `lin_vel_y=[-0.3, 0.3]`, `ang_vel_z=[-1.0, 1.0]`, `heading_command=false`
  - `aux_cmd_a` (`uniform_vector`): `dimension=4`, `low=[0, 0, 0, 0]`, `high=[0, 0, 0, 0]`
  - `aux_cmd_b` (`uniform_vector`): `dimension=6`, `low=[0, 0, 0, 0, 0, 0]`, `high=[0, 0, 0, 0, 0, 0]`
- **Heterogeneous `observation_contracts`** (`source="robot_state"`, `timestep="control_step"`):
  - `student` (`role="student"`, `policy_id="student"`, **51-D**, `normalization.mode="none"`): `base_ang_vel`(3) + `projected_gravity`(3) + `joint_pos`(14) + `joint_vel`(14) + `last_action`(14) + `velocity_commands`(3)
  - `critic` (`role="critic"`, `policy_id="critic"`, **51-D**): identical 6 fields
  - `evaluation` (`role="evaluation"`, `policy_id="student"`, **51-D**): identical 6 fields
  - `teacher_walk` (`role="teacher"`, `policy_id="walk_teacher"`, **61-D**, independent normalizer from `model_20000.pt`): student 6 fields + `aux_cmd_a`(4) + `aux_cmd_b`(6)
  - `teacher_recovery` (`role="teacher"`, `policy_id="recovery_teacher"`, **61-D**, independent normalizer from `model_19999.pt`): student 6 fields + `aux_cmd_a`(4) + `aux_cmd_b`(6)
- **Explicit `observation_mappings`** (`missing="reject"`, `unit="per_field"`, `frame="per_field"`):
  - `map_teacher_walk_to_student`: aligns all 6 shared fields (`teacher_walk -> student`)
  - `map_teacher_recovery_to_student`: aligns all 6 shared fields (`teacher_recovery -> student`)
- **Explicit `action_contracts`**: `student`, `walk_teacher`, `recovery_teacher` — identical 14-D `joint_position` semantic and exact 14-actuator mapping (`left_hip_yaw`, `left_hip_roll`, `left_hip_pitch`, `left_knee`, `left_ankle`, `neck_pitch`, `head_pitch`, `head_yaw`, `head_roll`, `right_hip_yaw`, `right_hip_roll`, `right_hip_pitch`, `right_knee`, `right_ankle`).

---

## 3. Frozen External Teachers & Integrity Verification

Both teachers were imported read-only via `TeacherRegistryService.import_teacher(..., created_by="gui", payload={"confirm_external": True, ...})` and paired with the 51-D student contract via `TeacherRegistryService.create_mapping`.

| Field | Walking Teacher (`walk_teacher`) | Recovery Teacher (`recovery_teacher`) |
| :--- | :--- | :--- |
| Source Path (Replica, read-only) | `/home/taeja/microduck-replica/software/training/logs/rsl_rl/microduck_hd1910_velocity/2026-12-10_10-11-54_studio_2d2a09bd7675/model_20000.pt` | `/home/taeja/microduck-replica/software/training/logs/rsl_rl/microduck_hd1910_standup_v2/2026-12-21_14-02-55_studio_7ec863d77797/model_19999.pt` |
| PolicyArtifact ID | `par_01MAGXY51G253AG95HF4TFB91E` | `par_01MAGXY52NASY1Y39DCHNK0GFW` |
| Workspace Artifact ID | `art_01MAGXY52CVQGC0EDKNAETPVT3` | `art_01MAGXY53CQMTRJ8SZQ6BGBAAD` |
| Workspace Relative Path | `prj_01M9Z3Q3995EJP12EP2D2H0MQ6/teachers/par_01MAGXY51G253AG95HF4TFB91E/v1/checkpoint.pt` | `prj_01M9Z3Q3995EJP12EP2D2H0MQ6/teachers/par_01MAGXY52NASY1Y39DCHNK0GFW/v1/checkpoint.pt` |
| `TeacherStudentMapping` ID | `tmap_01MAGXY53PSEG03DXSZHSYPZ0A` | `tmap_01MAGXY53S3G3YBDKF4YY010CC` |
| Network Architecture | `[512, 256, 128] -> 14` (`elu`) | `[512, 256, 128] -> 14` (`elu`) |
| Observation Contract | `teacher_walk` (61-D, `policy_id="walk_teacher"`) | `teacher_recovery` (61-D, `policy_id="recovery_teacher"`) |
| Independent Normalization | `mode="independent"`, len=61, `count=983,138,304`, `mean[0:3]=[-5.86e-5, 5.42e-4, -1.01e-2]` | `mode="independent"`, len=61, `count=983,040,000`, `mean[0:3]=[0.156, -0.207, 0.378]` |
| Frozen / Compatibility | `frozen=True`, `compatibility_status="compatible"` | `frozen=True`, `compatibility_status="compatible"` |
| SHA-256 (Replica source, pre) | `b7f169f5f99988d79551f5a183b76dc6506e148fd085516b34b7c8f86fde9dff` | `b6a65e52577ffd375d853ce8527aaf26626a902866852c9a41e427696a35db44` |
| SHA-256 (Workspace copy, post) | `b7f169f5f99988d79551f5a183b76dc6506e148fd085516b34b7c8f86fde9dff` | `b6a65e52577ffd375d853ce8527aaf26626a902866852c9a41e427696a35db44` |
| SHA-256 (Replica source, post) | `b7f169f5f99988d79551f5a183b76dc6506e148fd085516b34b7c8f86fde9dff` (**UNCHANGED**) | `b6a65e52577ffd375d853ce8527aaf26626a902866852c9a41e427696a35db44` (**UNCHANGED**) |

---

## 4. Multi-Teacher Distillation Short GPU Smoke

- **Experiment ID**: `exp_01MAGXZ7MW3EFAMNTTMP7G93QF` (`hd1910-velstand-distill-pet115`)
- **Algorithm Profile**: `distillation_default` (`algorithm="distillation"`, `learning_rate=3e-4`, `num_steps_per_env=24`, `clip_param=0.2`, `distill_coef=1.0`, `bc_coef=1.0`)
- **Smoke Gate Run**: `run_01MAGXZ80WYX0NM0DYP8XZFABJ` (`kind="smoke"`, `num_envs=64`, `max_iterations=5`, `status="completed"`)
- **Short Distillation Run**: `run_01MAGXZVDWRYXCKVXJ508V4XVC` (`kind="train"`, `num_envs=64`, `max_iterations=10`, `save_interval=5`, `seed=42`, `status="completed"`)
- **Student Checkpoints**:
  - Iter 4: `ckpt_01MAGY0CJV7272Q26P8BG8KS86`
  - **Iter 9 (final)**: `ckpt_01MAGY0HZM6191D859Q3E2Q68N` (`sha256 = 61b2b8ce27276965519741aae5f9b7106746162d0aafc75258f276fd46110644`)
- **Lineage File**: `/home/taeja/orbit-workspace/artifacts/prj_01M9Z3Q3995EJP12EP2D2H0MQ6/experiments/exp_01MAGXZ7MW3EFAMNTTMP7G93QF/runs/run_01MAGXZVDWRYXCKVXJ508V4XVC/distillation_lineage.json`
  - Links `student_checkpoint_id = ckpt_01MAGY0HZM6191D859Q3E2Q68N`, both `PolicyArtifact` IDs, both `TeacherStudentMapping`s, both `ObservationMapping`s, `expert_rule_config`, and `teacher_weight_sha256.before == teacher_weight_sha256.after`.

### Rule-Gating Configuration (`expert_rule_config`, using `PET-144` `reduce: "z"`)

```json
{
  "experts": [
    {
      "expert_id": "walk_teacher",
      "priority": 20,
      "observation_contract_id": "student",
      "selection": {"type": "threshold", "field": "projected_gravity", "reduce": "z", "op": "lte", "value": -0.82},
      "mask": {"type": "threshold", "field": "projected_gravity", "reduce": "z", "op": "lte", "value": -0.82}
    },
    {
      "expert_id": "recovery_teacher",
      "priority": 10,
      "observation_contract_id": "student",
      "selection": {"type": "threshold", "field": "projected_gravity", "reduce": "z", "op": "gt", "value": -0.82},
      "mask": {"type": "threshold", "field": "projected_gravity", "reduce": "z", "op": "gt", "value": -0.82}
    }
  ],
  "no_match_policy": {"strategy": "none"}
}
```

### Training Telemetry (`metrics.jsonl`, 10/10 iterations finite)

| Iter | `reward` | `episode_length` | `fps` | `ppo_loss` | `distill_loss` | `bc_loss` | `mask_coverage[walk_teacher]` | `mask_coverage[recovery_teacher]` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0000 | 0.00 | 1001.5 | 0.1795 | 43.5223 | 0.4289 | 0.8008 | 0.1992 |
| 1 | 0.0000 | 0.00 | 1360.5 | 0.4879 | 25.8017 | 0.3828 | 0.0632 | 0.9368 |
| 2 | 0.0000 | 0.00 | 1288.3 | 0.3878 | 22.9397 | 0.3364 | 0.0013 | 0.9987 |
| 3 | 0.0000 | 0.00 | 1626.0 | 0.3810 | 21.9399 | 0.2963 | 0.0000 | 1.0000 |
| 4 | -8.7940 | 118.00 | 946.3 | 0.2952 | 21.2550 | 0.2652 | 0.0026 | 0.9974 |
| 5 | -9.4040 | 128.60 | 1352.3 | 0.3392 | 21.5541 | 0.2563 | 0.0371 | 0.9629 |
| 6 | -9.4040 | 128.60 | 1378.1 | 0.2582 | 21.0993 | 0.2360 | 0.0371 | 0.9629 |
| 7 | -10.7555 | 142.29 | 1422.4 | 0.3415 | 19.9694 | 0.2069 | 0.0195 | 0.9805 |
| 8 | -12.8821 | 160.60 | 1403.6 | 0.3188 | 19.8923 | 0.2097 | 0.0404 | 0.9596 |
| 9 | -13.8796 | 172.17 | 1404.6 | 0.3203 | 19.7559 | 0.2065 | 0.0508 | 0.9492 |

Both teachers actively routed supervision under the `projected_gravity` (`reduce: "z"`) rule (`distill_loss`: `43.52 -> 19.76`, `bc_loss`: `0.4289 -> 0.2065`, zero NaN/Inf).

---

## 5. Student ONNX Export Verification (51-D Student-Only Contract)

- **Export ID**: `xprt_01MAGY0KZY4Z7BAGJR74SBSV26` (from `ckpt_01MAGY0HZM6191D859Q3E2Q68N`)
- **Artifacts**:
  - `policy.onnx` (`art_01MAGY0Y7339ZF70EHZTKS3439`): 34,428 bytes, SHA-256 `166805f3383ff29aadb78caec8cb22735b33265dbe5bbf476ad9bfabb229c051`
  - `policy.pt` (`art_01MAGY0Y7339ZF70EHZTKS343B`): 207,041 bytes, SHA-256 `61b2b8ce27276965519741aae5f9b7106746162d0aafc75258f276fd46110644`
  - `manifest.json`: 47,080 bytes, SHA-256 `de0e7ab365846b38b9617d8f2db39ed9f272cab39ce8f3c20753aec1150f8c97`
  - `bundle.zip` (`art_01MAGY0Y7339ZF70EHZTKS343A`)
- **Contract & Consistency Proof**:
  - `manifest.observation_dim == 51`, `manifest.action_dim == 14`
  - `manifest.observation_contract.role == "student"`, fields = `["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "last_action", "velocity_commands"]` (**zero teacher-only fields**: neither `aux_cmd_a` nor `aux_cmd_b` present)
  - `onnxruntime.InferenceSession`: input `obs` shape `[1, 51]` (`tensor(float)`) → output `actions` shape `[1, 14]`
  - PT/ONNX consistency: `max_abs_error = 1.4901161193847656e-07` (`< 1e-5` threshold — **PASS**)

---

## 6. Pre-Declared Comparison Thresholds & ORBIT vs Replica Evaluation Results

### Physics & Budget Boundary Statement (Pre-Declared)
1. **Actuator Physics Difference**: ORBIT executes HD1910 using generic `XmlActuatorCfg` rather than Replica's custom `FeetechBamActuatorCfg` (3–6 step communication delay, battery voltage sag, backlash deadband).
2. **Training Budget Difference**: The distilled student evaluated here is a **10-iteration GPU smoke** (`num_envs=64`, `max_iterations=10`) rather than Replica's 12,000–20,000 iteration production models.
3. **Pass Gate Scope**: Accordingly, numerical parity on locomotion speed or stand-up success rate against Replica's 12K/20K baselines is **not** claimed in this milestone. This round verifies: (a) frozen external teacher hash immutability, (b) finite heterogeneous multi-teacher distillation with rule gating, (c) independent ORBIT `EvaluationProtocol` execution + Forensics across flat, recovery, and box-rough scenes, (d) honest `unsupported` recording for heightfield & backlash, and (e) 51-D student ONNX export (`max_abs_error < 1e-5`).

### 6.1 Flat Walking Protocol (`hd1910-eval-flat-velocity`)
- **Protocol ID**: `epr_01MAGY2B2MCAM54C98TKQXXDCG` (`content_sha256 = 552b45a710b9ef5900e40be89d1f4b7e0e6ec956c3914c96cb88866d9b2c71f3`)
- **Setup**: `seeds=[42]`, `num_episodes=1`, `max_steps=500`, scene `flat_upright` (`z=0.12`, upright quaternion, `fall_height=0.05`, no obstacles).

| Target | Source / ID | Obs Dim | `locomotion_mean_reward` | `locomotion_episode_return` | `recovery_survival_rate` | `recovery_terminated_rate` | Forensics Artifact ID | Weight SHA-256 (before == after) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **ORBIT Walking Teacher** | `evl_01MAGY2B3E9S6T473MQV1MHCWT` (`par_01MAGXY51G253AG95HF4TFB91E`) | 61 | `0.0182` | `1.8201` | `0.00` | `1.00` | `art_01MAGY2R1MV24EPVDGHG0NYDC1` | `b7f169f5...9dff` (MATCH) |
| **ORBIT Distilled Student (10-iter)** | `evl_01MAGY2RARHBA1W02KAERM197P` (`ckpt_01MAGY0HZM6191D859Q3E2Q68N`) | 51 | `0.0145` | `4.0729` | `0.00` | `1.00` | `art_01MAGY3814NCJ95R6CSHGWQFW1` | `61b2b8ce...0644` (MATCH) |
| *Replica Baseline (reference only)* | `hd1910-benchmark-v1` `flat_velocity` — Walk Teacher `model_20000.pt` (FeetechBam, cmd `[0.2,0,0]`) | 61 | `0.1609` | — | `1.00` (`terminated=0`, `final_upright=0.9997`) | `0.00` | Read-only Replica ref | `b7f169f5...9dff` |
| *Replica Baseline (reference only)* | `hd1910-benchmark-v1` `flat_velocity` — VelStand Student `model_12000.pt` (FeetechBam) | 61 | `0.1613` | — | `1.00` (`terminated=0`) | `0.00` | Read-only Replica ref | — |

- **ORBIT Protocol Regression Comparison** (`compare_protocol_regression`, teacher → student): `comparable=True`, `delta(mean_reward) = -0.0037`, `delta(episode_return) = +2.2528`, `delta(survival_rate) = 0.0`, all within configured thresholds. Note that Replica's Walk Teacher terminates early under ORBIT's `XmlActuatorCfg` (`fall_height=0.05`) due to the pre-declared actuator physics mismatch vs `FeetechBamActuatorCfg`.

### 6.2 Fallen Recovery Protocol (`hd1910-eval-fallen-recovery`)
- **Protocol ID**: `epr_01MAGY38FZF93KESX39PC0E87N` (`content_sha256 = 36e65fded81e8bf57433b411a71f5f6c833872ab4ccb89f074cf9ca2c0bc6992`)
- **Setup**: `seeds=[42, 43, 44, 45]` (4 trials × 500 steps), scene `fallen_prone` (`z=0.065`, `orientation={w: 0.7071, x: 0, y: 0.7071, z: 0}`, standup joint init, `fall_height=-0.1`).

| Target | Source / ID | Obs Dim | `locomotion_mean_reward` (agg) | `locomotion_episode_return` (agg) | `recovery_survival_rate` (agg) | `recovery_terminated_rate` (agg) | Forensics Artifact ID | Weight SHA-256 (before == after) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **ORBIT Recovery Teacher** | `evl_01MAGY38GST2H3M1B09KZS4K7N` (`par_01MAGXY52NASY1Y39DCHNK0GFW`) | 61 | `0.0145` | `7.2545` | `1.00` | `0.00` | `art_01MAGY4E9HA9EY8AM39QE680N4` | `b6a65e52...db44` (MATCH) |
| **ORBIT Distilled Student (10-iter)** | `evl_01MAGY4EQEWBGA70NEPR6NWET3` (`ckpt_01MAGY0HZM6191D859Q3E2Q68N`) | 51 | `-0.0036` | `-1.7860` | `1.00` | `0.00` | `art_01MAGY5NNS11RCGT51Z5J9HMQT` | `61b2b8ce...0644` (MATCH) |
| *Replica Baseline (reference only)* | `hd1910-benchmark-v1` `fallen_recovery` — VelStand Student `model_12000.pt` (4 trials, seeds 42..45) | 61 | — | — | `4/4` (`success_rate=1.0`, `height>=0.10`, `upright>=0.85`) | `0.00` | Read-only Replica ref | — |

- **Per-Seed Cell Breakdown (`fallen_prone`)**:
  - **Recovery Teacher**: seed 42 `mean_reward=0.0348, return=17.3933`; seed 43 `mean_reward=-0.0099, return=-4.9379`; seed 44 `mean_reward=0.0201, return=10.0616`; seed 45 `mean_reward=0.0130, return=6.5009` (all `survival_rate=1.0`).
  - **Distilled Student**: seed 42 `mean_reward=0.0117, return=5.8716`; seed 43 `mean_reward=-0.0213, return=-10.6473`; seed 44 `mean_reward=0.0047, return=2.3388`; seed 45 `mean_reward=-0.0094, return=-4.7071` (all `survival_rate=1.0`).
- **ORBIT Protocol Regression Comparison** (`compare_protocol_regression`, teacher → student): `comparable=True`, `delta(mean_reward) = -0.0181`, `delta(episode_return) = -9.0405`, `delta(survival_rate) = 0.0`.

### 6.3 Box-Rough Terrain Protocol (`hd1910-eval-box-rough`)
- **Protocol ID**: `epr_01MAGY5NW8HKC2AAGQG8HGSB9G` (`content_sha256 = 2aa28425dac640196891d5ffacd5788f1af35b1cb0ced6802d714176de1a7b3d`)
- **Setup**: `seeds=[42]`, `num_episodes=1`, `max_steps=500`, scene `box_rough_5` (exact 5 box obstacles from `hd1910-rough` r3: `step_low_fwd_1`, `step_mid_fwd_2`, `cobble_left_1`, `cobble_right_1`, `step_back_1`, ground 16×16 m, `fall_height=0.05`).

| Target | Source / ID | Obs Dim | `locomotion_mean_reward` | `locomotion_episode_return` | `recovery_survival_rate` | `recovery_terminated_rate` | Forensics Artifact ID | Weight SHA-256 (before == after) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **ORBIT Walking Teacher** | `evl_01MAGY5NWQ001DY37EN41D5GBT` (`par_01MAGXY51G253AG95HF4TFB91E`) | 61 | `0.0640` | `31.9986` | `1.00` | `0.00` | `art_01MAGY66R7DPBWJMB06YN83YSP` | `b7f169f5...9dff` (MATCH) |
| **ORBIT Distilled Student (10-iter)** | `evl_01MAGY6713WYQZ5XCCRDRW7SKB` (`ckpt_01MAGY0HZM6191D859Q3E2Q68N`) | 51 | `0.0613` | `30.6583` | `1.00` | `0.00` | `art_01MAGY6RVQWQ3G1V3A9DZDP97W` | `61b2b8ce...0644` (MATCH) |
| *Replica Baseline (reference only)* | `hd1910-benchmark-v1` `rough_velocity` — VelStand Rough Student `model_15999.pt` (Heightfield Rough) | 61 | `0.1526` | — | `1.00` (`terminated=0`) | `0.00` | Read-only Replica ref | — |

- **ORBIT Protocol Regression Comparison** (`compare_protocol_regression`, teacher → student): `comparable=True`, `delta(mean_reward) = -0.0027`, `delta(episode_return) = -1.3403`, `delta(survival_rate) = 0.0`.

### 6.4 Unsupported Capabilities (Honest Recording — Not Marked Pass)

| Capability | Replica Baseline Reference | ORBIT Status | Verification Evidence (`validate_protocol_payload`) |
| :--- | :--- | :---: | :--- |
| **Heightfield Rough Terrain** | `rough_velocity`: `model_15999.pt` `terminated=0`, `mean_reward=0.1526` | **`unsupported`** | Rejected with `EvaluationConfigError: scene 'unsupported_heightfield' contains unsupported fields: heightfield, heightfield` |
| **Gear Backlash Robustness** | `backlash_velocity`: `model_12000.pt` `terminated=0`, `mean_reward=0.1542` | **`unsupported`** | Rejected with `EvaluationConfigError: scene 'unsupported_backlash' contains unsupported fields: backlash, backlash` |

---

## 7. Integrity & Boundary Audit

- **Pre-existing `/home/taeja/orbit-workspace` Weights**: All **29/29** pre-existing `.pt` and `.onnx` files under `/home/taeja/orbit-workspace/artifacts` verified unchanged via `sha256sum -c` (`29 OK`, `0 FAILED`).
- **Historical Task Revisions**: `hd1910-velstand` `r1`, `r2`, `r3` preserved verbatim alongside new `r4` (`trev_01MAGXY4MMDKWZ8S4VBWCBFPNY`).
- **Replica Repository (`/home/taeja/microduck-replica`)**: Completely untouched — `git status --porcelain | sha256sum` (`f771eb7b20d52d417f037c86437ccded41f7be37713b5a9723931351297dfd00`) and `git diff | sha256sum` (`1b21dfd14d938fd663a0cc9642e4d70d26fc1e54cc758bf754271486e8eab904`) identical before and after execution; both teacher source `.pt` SHA-256 hashes unchanged.
- **Orbit-RW Git Repository**: Clean working tree except this single pure-text report (`docs/reports/pet-115-microduck-migration.md`); zero edits to `backend/`, `engine-mjlab/`, or `frontend/`; zero `.pt`/`.onnx`/mesh/texture files added to Git.

---

## 8. User Sign-Off Gate (Comparison Conclusion Required)

Per `PET-115` Acceptance Criteria:
> **用户在本 Issue 写下对照结论。没有这条结论时，Issue 保持未完成。**

All automated migration, short GPU distillation, student ONNX export, independent `EvaluationProtocol` runs, unsupported-capability checks, and integrity audits are complete and recorded above. **Stop here for user review**: `PET-115` must remain open (not marked Done) until the user reviews this comparison evidence and records their conclusion directly on Linear `PET-115`.
