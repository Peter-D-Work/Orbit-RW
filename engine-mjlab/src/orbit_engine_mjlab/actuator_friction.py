"""Pure-Python BAM M6 friction shape for ``parametric_servo`` (ORW-66).

Reimplements only the friction-budget arithmetic of Replica's BAM M6 model
(``coulomb base + Stribeck + directional load + quadratic + viscous``) so the
GPU torque law and the CPU tests share one readable reference.  The exact
formula and constants are documented in
``scripts/fidelity/actuator_models.py`` (``ReplicaBamM6.friction_budget``) and
``docs/reports/m6-hd1910-fidelity-reconciliation.md`` section 5 item 1.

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


@dataclass(frozen=True)
class ExtendedFrictionParams:
    """Optional extended friction-shape parameters (``None`` = unset)."""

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
        """True when any optional M6 friction parameter is set (non-``None``).

        When false, ``parametric_servo`` keeps the legacy
        ``friction_coulomb * tanh(dq / 0.05)`` law.  When true, dry friction uses
        the M6 shape: a velocity-independent Coulomb base plus Stribeck/load
        terms applied against the sign of velocity.
        """
        return any(
            value is not None
            for value in (
                self.friction_stribeck,
                self.friction_stribeck_velocity,
                self.friction_stribeck_alpha,
                self.load_friction_motor,
                self.load_friction_external,
                self.load_friction_motor_stribeck,
                self.load_friction_external_stribeck,
                self.load_friction_motor_quad,
                self.load_friction_external_quad,
            )
        )


def _value(value: float | None) -> float:
    return 0.0 if value is None else float(value)


def stribeck_coefficient(
    abs_velocity: float,
    velocity: float | None,
    alpha: float | None,
) -> float:
    """Stribeck decay ``exp(-(|dq| / dtheta_stribeck) ** alpha)``; 0 when unset."""
    if velocity is None or alpha is None:
        return 0.0
    return math.exp(-((abs_velocity / float(velocity)) ** float(alpha)))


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


def extended_friction_torque(
    dq: float,
    motor_torque_prev: float,
    external_torque: float,
    params: ExtendedFrictionParams,
) -> float:
    """Passive friction torque opposing motion in the M6 shape (pure scalar)."""
    magnitude, damping = extended_friction_budget(
        dq, motor_torque_prev, external_torque, params
    )
    sign = 0.0 if dq == 0.0 else math.copysign(1.0, dq)
    return float(params.friction_scale) * (damping * dq + sign * magnitude)
