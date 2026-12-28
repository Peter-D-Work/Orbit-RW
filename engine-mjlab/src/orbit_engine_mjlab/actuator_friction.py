"""Pure-Python BAM M6 friction shape for ``parametric_servo`` (ORW-66).

Reimplements only the friction-budget arithmetic of Replica's BAM M6 model
(``coulomb base + Stribeck + directional load + quadratic + viscous``) so the
GPU implementation and the CPU tests share one readable reference.  The exact
formula and constants are documented in
``scripts/fidelity/actuator_models.py`` (``ReplicaBamM6.friction_budget``) and
``docs/reports/m6-hd1910-fidelity-reconciliation.md`` section 5 item 1.

The returned magnitude is the per-step budget written into MuJoCo's
``dof_frictionloss`` (and the viscous damping into ``dof_damping``) with the
stiff friction constraint (``BAM_M6_FRICTION_SOLREF`` / ``SOLIMP``), exactly
like Replica's BAM actuator.  MuJoCo's native friction constraint then supplies
static friction at ``dq == 0``; no sign-based torque is subtracted.

Fidelity differences from Replica's ``BamActuator`` (documented in
``ParametricServoActuatorCfg``):
- ORBIT's ``friction_scale`` DR multiplier scales both the friction budget and
  the written ``dof_damping`` viscous term.
- ``motor_torque_prev`` is the actuator's previous ``compute()`` clamped motor
  torque (zeroed on reset), not MuJoCo's ``qfrc_actuator`` from the previous
  solve.

Parameter mapping (Replica BAM M6 -> ORBIT actuator model):
    friction_base                  -> friction_coulomb (existing field)
    friction_viscous               -> friction_viscous (existing field)
    friction_stribeck              -> friction_stribeck
    dtheta_stribeck                -> friction_stribeck_velocity
    alpha                          -> friction_stribeck_alpha
    load_friction_motor            -> load_friction_motor
    load_friction_external         -> load_friction_external
    load_friction_motor_stribeck   -> load_friction_motor_stribeck
    load_friction_external_stribeck-> load_friction_external_stribeck
    load_friction_motor_quad       -> load_friction_motor_quad
    load_friction_external_quad    -> load_friction_external_quad

Must never import torch, mjlab, or warp.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from orbit_engine_mjlab.translate_checks import MIN_ACTUATOR_STRIBECK_VELOCITY

# Stiff direct-form joint-friction constraint (same values as Replica's BamActuator when
# stiff_frictionloss=True and scripts/fidelity/step_response.py). MuJoCo Warp has no noslip
# solver, so a soft frictionloss constraint creeps under static load; this makes the
# friction constraint hold at rest.
BAM_M6_FRICTION_SOLREF = (-5.0e4, -2.0e2)
BAM_M6_FRICTION_SOLIMP = (0.99, 0.9999, 0.001, 0.5, 2.0)


@dataclass(frozen=True)
class ExtendedFrictionParams:
    """Optional extended friction-shape parameters (``None`` = unset)."""

    friction_shape: str | None = None
    friction_coulomb: float = 0.0
    friction_viscous: float = 0.0
    friction_scale: float = 1.0
    friction_stribeck: float | None = None
    friction_stribeck_velocity: float | None = None
    friction_stribeck_alpha: float | None = None
    load_friction_motor: float | None = None
    load_friction_external: float | None = None
    load_friction_motor_stribeck: float | None = None
    load_friction_external_stribeck: float | None = None
    load_friction_motor_quad: float | None = None
    load_friction_external_quad: float | None = None

    @property
    def extended(self) -> bool:
        """True only for explicit ``friction_shape="bam_m6"``.

        Unset / ``"tanh"`` keeps the legacy
        ``friction_coulomb * tanh(dq / 0.05)`` law.  For ``"bam_m6"`` the budget is
        written into MuJoCo's ``dof_frictionloss`` / ``dof_damping`` every physics
        step (exactly like Replica's BAM actuator), so the native friction
        constraint supplies static friction at ``dq == 0`` instead of a sign law
        that vanishes at rest.
        """
        return self.friction_shape == "bam_m6"


def _value(value: float | None) -> float:
    return 0.0 if value is None else float(value)


def stribeck_coefficient(
    abs_velocity: float,
    velocity: float | None,
    alpha: float | None,
) -> float:
    """Stribeck decay ``exp(-(|dq| / dtheta_stribeck) ** alpha)``; 0 when unset.

    The divisor is clamped to ``MIN_ACTUATOR_STRIBECK_VELOCITY`` (1e-3 rad/s,
    mirroring the torch implementation and the schema lower bound) so tiny
    velocities cannot produce 0/0 NaN.  Overflow of the power term maps to 0.0,
    matching ``torch.exp(-inf) == 0``.
    """
    if velocity is None or alpha is None:
        return 0.0
    safe_velocity = max(float(velocity), MIN_ACTUATOR_STRIBECK_VELOCITY)
    try:
        ratio_power = (float(abs_velocity) / safe_velocity) ** float(alpha)
    except OverflowError:
        return 0.0
    if not math.isfinite(ratio_power):
        return 0.0
    return math.exp(-ratio_power)


def extended_friction_budget(
    dq: float,
    motor_torque_prev: float,
    external_torque: float,
    params: ExtendedFrictionParams,
) -> tuple[float, float]:
    """Return ``(frictionloss_magnitude_nm, viscous_damping)`` for one joint/step.

    Matches ``ReplicaBamM6.friction_budget`` (scripts/fidelity/actuator_models.py)
    term for term, including the directional drive/backdrive mask selection for
    the quadratic term.
    """
    stribeck = stribeck_coefficient(
        abs(float(dq)), params.friction_stribeck_velocity, params.friction_stribeck_alpha
    )
    frictionloss = float(params.friction_coulomb)
    frictionloss = frictionloss + stribeck * _value(params.friction_stribeck)

    gearbox_torque = abs(
        float(external_torque) * _value(params.load_friction_external)
        - float(motor_torque_prev) * _value(params.load_friction_motor)
    )
    frictionloss = frictionloss + gearbox_torque

    gearbox_torque_stribeck = abs(
        float(external_torque) * _value(params.load_friction_external_stribeck)
        - float(motor_torque_prev) * _value(params.load_friction_motor_stribeck)
    )
    frictionloss = frictionloss + stribeck * gearbox_torque_stribeck

    abs_ext = abs(float(external_torque))
    abs_mot = abs(float(motor_torque_prev))
    drive_mask = 1.0 if abs_mot > abs_ext else 0.0
    backdrive_mask = 1.0 - drive_mask
    quad_term = (
        drive_mask
        * _value(params.load_friction_external_quad)
        * abs_ext**2
        + backdrive_mask * _value(params.load_friction_motor_quad) * abs_mot**2
    )
    frictionloss = frictionloss + stribeck * quad_term

    return frictionloss, float(params.friction_viscous)
