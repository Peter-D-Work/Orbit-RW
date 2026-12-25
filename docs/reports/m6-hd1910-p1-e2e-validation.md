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

## 3. AC2 physics fix: PENDING
## 4. AC3 2048-env distillation: PENDING
## 5. AC4 evaluation matrix: PENDING
## 6. AC5 deployment export and preflight: PENDING
## 7. Platform findings: PENDING
## 8. Pending manual acceptance: PENDING
