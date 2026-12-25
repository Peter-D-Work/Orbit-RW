"""Read-only reimplementations of the HD1910 actuator torque laws.

Two models are provided for offline comparison:

* ``ReplicaBamM6`` -- the BAM M6 voltage-controlled servo as used by Replica's
  ``FeetechBamActuator`` (``mjlab_microduck/actuator/feetech_bam.py`` wrapping
  ``bam.mjlab.BamActuator`` in the Replica training venv).  Formulas are
  reimplemented from source; nothing from the Replica repository is imported.
  Citations (read-only sources):
    - ``bam/feetech/actuator.py`` (STS3215Actuator): error_gain 0.166,
      max_pwm 0.97, q_target_smooth clamp by max_velocity * dt.
    - ``bam/actuator.py`` (VoltageControlledActuator): duty law and DC motor
      torque ``tau = kt * V * duty / R - kt^2 * dq / R``.
    - ``bam/mjlab.py`` (BamActuator): voltage sag, M6 friction budget
      (Coulomb + Stribeck + directional load + quadratic), per-step write of
      ``dof_frictionloss`` and ``dof_damping``.
    - ``robot/hd1910/1910_m6.json``: identified M6 parameters (read at run time).

* ``OrbitParametricServo`` -- the ORBIT ``parametric_servo`` inner actuator
  (``engine-mjlab/src/orbit_engine_mjlab/actuators.py`` ``compute``).

All arithmetic is scalar/array NumPy.  No model, mesh or weight assets are
copied here.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# bam/feetech/actuator.py STS3215Actuator constants (read-only source).
STS3215_ERROR_GAIN = 0.166
STS3215_MAX_PWM = 0.97

# Replica HD1910 task kwargs (microduck_hd1910_env_cfg.py _HD1910_ACTUATOR_KWARGS).
REPLICA_HD1910_KP_FW = 5.0
REPLICA_HD1910_VIN_RANGE = (7.4, 8.0)
REPLICA_HD1910_VIN_DROP_GAIN_RANGE = (0.0, 0.2)
REPLICA_HD1910_VIN_MIN = 7.0
REPLICA_HD1910_DELAY_LAG_RANGE = (3, 6)  # physics steps of 5 ms

# ORBIT calibrated parametric_servo values from docs/reports/m6-hd1910-p1-e2e-validation.md
# section 1 (derived from the same 1910_m6.json in ORW-63 calib.py).
ORBIT_CALIBRATED = {
    "stiffness": 1.0730854144333286,
    "damping": 0.07923885130622982,
    "effort_limit": 0.9857836003745504,
    "nominal_voltage": 8.0,
    "operating_voltage": 7.7,
    "voltage_sag_resistance": 0.062376112353939896,
    "torque_constant": 0.6237611235393989,
    "friction_viscous": 0.0003101648214055195,
    "friction_coulomb": 0.015803365327573492,
    "armature": 0.0017819049974475338,
}

# MJCF frictionloss preserved by parametric_servo when frictionloss=None
# (robot_allcollisions.xml class chosen_actuator; model r2 zeroes damping only).
ORBIT_XML_FRICTIONLOSS = 0.0048
ORBIT_XML_ARMATURE = 0.0017819049974475338  # runtime create_motor_actuator armature override
ORBIT_DECIMATION = 4
ORBIT_TIMESTEP = 0.005


def load_bam_params(json_path: str | Path) -> dict:
    with open(json_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@dataclass
class ReplicaBamM6:
    """BAM M6 actuator with Replica's FeetechBam goal smoother and sag model."""

    params: dict
    kp_fw: float = REPLICA_HD1910_KP_FW
    vin: float = 7.7
    vin_drop_gain: float = 0.1
    vin_min: float = REPLICA_HD1910_VIN_MIN
    dt: float = 0.005

    def __post_init__(self) -> None:
        p = self.params
        self.kt = float(p["kt"])
        self.error_gain_ratio = float(p["error_gain_ratio"])
        self.R = float(p["R"])
        self.max_velocity = float(p["max_velocity"])
        self.q_target_smooth = None  # seeded from cmd.pos on first compute (FeetechBamActuator)

    # ------------------------------------------------------------------ friction
    def friction_budget(
        self,
        dq: np.ndarray,
        motor_torque_prev: np.ndarray,
        external_torque: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Return (frictionloss, damping) exactly as bam/mjlab.py _compute_friction_budget."""
        p = self.params
        frictionloss = np.full_like(dq, float(p["friction_base"]), dtype=np.float64)
        abs_vel = np.abs(dq)
        stribeck_coeff = np.exp(
            -np.power(abs_vel / float(p["dtheta_stribeck"]), float(p["alpha"]))
        )
        frictionloss = frictionloss + stribeck_coeff * float(p["friction_stribeck"])

        # M6: directional load-dependent friction + Stribeck load + quadratic term.
        gearbox_torque = np.abs(
            external_torque * float(p["load_friction_external"])
            - motor_torque_prev * float(p["load_friction_motor"])
        )
        frictionloss = frictionloss + gearbox_torque
        gearbox_torque_stribeck = np.abs(
            external_torque * float(p["load_friction_external_stribeck"])
            - motor_torque_prev * float(p["load_friction_motor_stribeck"])
        )
        frictionloss = frictionloss + stribeck_coeff * gearbox_torque_stribeck
        abs_ext = np.abs(external_torque)
        abs_mot = np.abs(motor_torque_prev)
        drive_mask = (abs_mot > abs_ext).astype(np.float64)
        backdrive_mask = 1.0 - drive_mask
        quad_term = (
            drive_mask
            * float(p["load_friction_external_quad"])
            * abs_ext**2
            + backdrive_mask * float(p["load_friction_motor_quad"]) * abs_mot**2
        )
        frictionloss = frictionloss + stribeck_coeff * quad_term
        return frictionloss, float(p["friction_viscous"])

    # ------------------------------------------------------------------ torque
    def torque(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        target: np.ndarray,
        motor_torque_prev: np.ndarray,
        external_torque: np.ndarray,
        all_prev_motor_torque_sum: np.ndarray | float,
    ) -> np.ndarray:
        """Compute motor torque for this physics step (bam/mjlab.py compute)."""
        p = self.params
        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if self.q_target_smooth is None:
            self.q_target_smooth = np.array(target, dtype=np.float64, copy=True)
        # STS3215Actuator.compute_control: goal limiter then duty law.
        step_lim = self.max_velocity * self.dt
        self.q_target_smooth = np.clip(
            target, self.q_target_smooth - step_lim, self.q_target_smooth + step_lim
        )
        duty = (
            (self.q_target_smooth - q)
            * self.kp_fw
            * STS3215_ERROR_GAIN
            * self.error_gain_ratio
        )
        duty = np.clip(duty, -STS3215_MAX_PWM, STS3215_MAX_PWM)

        # Supply voltage with sag from the sum of |previous motor torque| over joints.
        vin_eff = self.vin - self.vin_drop_gain * float(all_prev_motor_torque_sum)
        vin_eff = max(vin_eff, self.vin_min) if self.vin_min is not None else vin_eff
        voltage = vin_eff * duty
        torque = self.kt * voltage / self.R - (self.kt**2) * dq / self.R
        return torque

    def reset(self, target: np.ndarray) -> None:
        self.q_target_smooth = np.array(target, dtype=np.float64, copy=True)


@dataclass
class OrbitParametricServo:
    """ORBIT parametric_servo compute() law (actuators.py ParametricServoActuator)."""

    stiffness: float = ORBIT_CALIBRATED["stiffness"]
    damping: float = ORBIT_CALIBRATED["damping"]
    effort_limit: float = ORBIT_CALIBRATED["effort_limit"]
    nominal_voltage: float = ORBIT_CALIBRATED["nominal_voltage"]
    operating_voltage: float = ORBIT_CALIBRATED["operating_voltage"]
    voltage_sag_resistance: float = ORBIT_CALIBRATED["voltage_sag_resistance"]
    torque_constant: float = ORBIT_CALIBRATED["torque_constant"]
    friction_viscous: float = ORBIT_CALIBRATED["friction_viscous"]
    friction_coulomb: float = ORBIT_CALIBRATED["friction_coulomb"]
    armature: float = ORBIT_CALIBRATED["armature"]
    kp_scale: float = 1.0
    kd_scale: float = 1.0
    friction_scale: float = 1.0

    def torque(self, q: np.ndarray, dq: np.ndarray, target: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        dq = np.asarray(dq, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        kp = self.stiffness * self.kp_scale
        kd = self.damping * self.kd_scale
        tau_raw = kp * (target - q) - kd * dq
        effort_lim = self.effort_limit
        i_est = np.clip(np.abs(tau_raw), None, effort_lim) / self.torque_constant
        v_eff = np.clip(
            self.operating_voltage - i_est * self.voltage_sag_resistance, 0.0, None
        )
        v_ratio = v_eff / self.nominal_voltage
        tau_lim_v = effort_lim * v_ratio
        tau_drive = np.clip(tau_raw, -tau_lim_v, tau_lim_v)
        # Viscous + smooth Coulomb (tanh) friction opposing motion.
        tau_fric = self.friction_scale * (
            self.friction_viscous * dq
            + self.friction_coulomb * np.tanh(dq / 0.05)
        )
        return np.clip(tau_drive - tau_fric, -effort_lim, effort_lim)


def delay_semantics_table() -> dict:
    """Numeric mapping between Replica lag (physics steps) and ORBIT delay_steps."""
    rep_lo, rep_hi = REPLICA_HD1910_DELAY_LAG_RANGE
    physics_dt = REPLICA_HD1910_TIMESTEP = 0.005
    control_dt = ORBIT_TIMESTEP * ORBIT_DECIMATION
    rep_ms = (rep_lo * physics_dt * 1000.0, rep_hi * physics_dt * 1000.0)
    mean_ms = (rep_ms[0] + rep_ms[1]) / 2.0
    return {
        "replica_delay_units": "physics steps (mjlab DelayBuffer, 5 ms timestep)",
        "replica_lag_range_steps": [rep_lo, rep_hi],
        "replica_delay_ms": list(rep_ms),
        "replica_mean_delay_ms": mean_ms,
        "orbit_timestep_ms": ORBIT_TIMESTEP * 1000.0,
        "orbit_decimation": ORBIT_DECIMATION,
        "orbit_control_dt_ms": control_dt * 1000.0,
        "orbit_delay_units": "control steps (decimation physics substeps each)",
        "replica_in_orbit_control_steps": [rep_lo * physics_dt / control_dt, rep_hi * physics_dt / control_dt],
        "closest_orbit_delay_steps": 1,
        "orbit_delay_ms_by_steps": {0: 0.0, 1: control_dt * 1000.0, 2: 2 * control_dt * 1000.0},
        "note": (
            "ORBIT can only delay whole control steps (20 ms each); Replica's 15-30 ms "
            "range spans 0.75-1.5 control steps, so delay_steps=1 (20 ms, 4 physics steps) "
            "is the closest single value and delay_steps=2 (40 ms) overshoots the range."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(delay_semantics_table(), indent=2))
