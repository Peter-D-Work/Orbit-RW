"""CPU-only tests for the BAM M6 friction shape (ORW-66).

Compares ``orbit_engine_mjlab.actuator_friction`` against the read-only reference
formula in ``scripts/fidelity/actuator_models.py`` (``ReplicaBamM6.friction_budget``)
and anchors the numbers reported in
``docs/reports/m6-hd1910-fidelity-reconciliation.md`` section 2/5.

CPU-only: no torch / mjlab / warp imports (numpy is only needed by the reference script
and is skipped with ``pytest.importorskip`` if absent).
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

from orbit_engine_mjlab.actuator_friction import (
    ExtendedFrictionParams,
    extended_friction_budget,
    extended_friction_torque,
    stribeck_coefficient,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# Identified HD1910 M6 parameters (same values as Replica 1910_m6.json / report section 5).
BAM_M6_PARAMS: dict[str, float] = {
    "kt": 0.6237611235393989,
    "error_gain_ratio": 1.321738701681577,
    "R": 4.910191564179625,
    "friction_base": 0.015803365327573494,
    "friction_stribeck": 0.009590058942953754,
    "load_friction_motor": 0.06851344455161522,
    "load_friction_external": 0.15822186020023804,
    "load_friction_motor_stribeck": 0.12202539397513879,
    "load_friction_external_stribeck": 0.07862542939514451,
    "load_friction_motor_quad": 0.001967982142115035,
    "load_friction_external_quad": 0.0008854091803780388,
    "dtheta_stribeck": 0.946465692532126,
    "alpha": 1.5220506664931566,
    "friction_viscous": 0.0003101648214055195,
    "max_velocity": 100.0,
}

# Stated tolerance against the scripts/fidelity reference formula (double precision,
# term-by-term identical arithmetic order).
REFERENCE_ABS_TOL = 1e-12
# Stated tolerance against the report's 4-decimal friction numbers (rounded in the report).
REPORT_REST_TOL = 1e-4
REPORT_LOADED_TOL = 2e-4


def _extended_params_from_bam() -> ExtendedFrictionParams:
    return ExtendedFrictionParams(
        friction_coulomb=BAM_M6_PARAMS["friction_base"],
        friction_viscous=BAM_M6_PARAMS["friction_viscous"],
        friction_stribeck=BAM_M6_PARAMS["friction_stribeck"],
        friction_stribeck_velocity=BAM_M6_PARAMS["dtheta_stribeck"],
        friction_stribeck_alpha=BAM_M6_PARAMS["alpha"],
        load_friction_motor=BAM_M6_PARAMS["load_friction_motor"],
        load_friction_external=BAM_M6_PARAMS["load_friction_external"],
        load_friction_motor_stribeck=BAM_M6_PARAMS["load_friction_motor_stribeck"],
        load_friction_external_stribeck=BAM_M6_PARAMS["load_friction_external_stribeck"],
        load_friction_motor_quad=BAM_M6_PARAMS["load_friction_motor_quad"],
        load_friction_external_quad=BAM_M6_PARAMS["load_friction_external_quad"],
    )


def _load_reference_module():
    pytest.importorskip("numpy")
    path = REPO_ROOT / "scripts" / "fidelity" / "actuator_models.py"
    spec = importlib.util.spec_from_file_location("orw65_actuator_models", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_legacy_params_are_not_extended() -> None:
    assert ExtendedFrictionParams().extended is False
    assert ExtendedFrictionParams(friction_coulomb=0.0158, friction_viscous=0.00031).extended is False
    assert ExtendedFrictionParams(friction_stribeck=0.0).extended is True


def test_m6_friction_budget_matches_reference_formula_within_tolerance() -> None:
    module = _load_reference_module()
    np = pytest.importorskip("numpy")
    reference = module.ReplicaBamM6(params=BAM_M6_PARAMS)
    params = _extended_params_from_bam()

    dq_grid = (0.0, 0.05, 0.2, 0.5, 0.9465, 1.5, 3.0)
    motor_grid = (-0.2, -0.05, 0.0, 0.05, 0.2)
    external_grid = (-0.15, -0.02, 0.0, 0.02, 0.15)
    max_error = 0.0
    for dq in dq_grid:
        for motor in motor_grid:
            for external in external_grid:
                magnitude, damping = extended_friction_budget(dq, motor, external, params)
                ref_magnitude, ref_damping = reference.friction_budget(
                    np.array([dq]), np.array([motor]), np.array([external])
                )
                error = abs(magnitude - float(ref_magnitude[0]))
                max_error = max(max_error, error)
                assert error <= REFERENCE_ABS_TOL, (dq, motor, external, magnitude, ref_magnitude)
                assert damping == pytest.approx(float(ref_damping), abs=0.0, rel=0.0)
    assert max_error <= REFERENCE_ABS_TOL


def test_m6_friction_reproduces_step_response_friction_numbers() -> None:
    module = _load_reference_module()
    np = pytest.importorskip("numpy")
    assert module is not None
    reference = module.ReplicaBamM6(params=BAM_M6_PARAMS)
    params = _extended_params_from_bam()

    def reference_magnitude(dq: float, motor: float, external: float) -> float:
        return float(
            reference.friction_budget(
                np.array([dq]), np.array([motor]), np.array([external])
            )[0][0]
        )

    # Rest dry friction (report table: frictionloss_rest_nm 0.0254 - 0.0327 across joints).
    rest_no_load = extended_friction_budget(0.0, 0.0, 0.0, params)[0]
    assert abs(rest_no_load - 0.0254) <= REPORT_REST_TOL
    assert abs(rest_no_load - reference_magnitude(0.0, 0.0, 0.0)) <= REFERENCE_ABS_TOL
    rest_loaded_external = extended_friction_budget(0.0, 0.0, 0.03085, params)[0]
    assert abs(rest_loaded_external - 0.0327) <= REPORT_REST_TOL
    assert abs(rest_loaded_external - reference_magnitude(0.0, 0.0, 0.03085)) <= REFERENCE_ABS_TOL

    # Loaded step-response dry friction rises to 0.0481 Nm (report section 2/5).
    loaded = extended_friction_budget(0.05, 0.12, 0.0, params)[0]
    assert abs(loaded - 0.0481) <= REPORT_LOADED_TOL
    assert abs(loaded - reference_magnitude(0.05, 0.12, 0.0)) <= REFERENCE_ABS_TOL

    # Stribeck decays monotonically from 1 at rest toward 0 with speed.
    assert stribeck_coefficient(0.0, 0.9465, 1.522) == pytest.approx(1.0)
    assert stribeck_coefficient(0.5, 0.9465, 1.522) < stribeck_coefficient(0.1, 0.9465, 1.522)
    assert stribeck_coefficient(10.0, 0.9465, 1.522) < 0.01
    assert stribeck_coefficient(0.5, None, None) == 0.0


def test_extended_friction_torque_opposes_motion_and_scales() -> None:
    params = ExtendedFrictionParams(
        friction_coulomb=0.0158,
        friction_viscous=0.00031,
        friction_stribeck=0.00959,
        friction_stribeck_velocity=0.9465,
        friction_stribeck_alpha=1.522,
        friction_scale=1.0,
    )
    # Same convention as parametric_servo: tau_out = tau_drive - tau_fric, so the friction
    # term has the sign of velocity and subtracting it opposes motion.
    positive = extended_friction_torque(0.5, 0.0, 0.0, params)
    negative = extended_friction_torque(-0.5, 0.0, 0.0, params)
    assert positive > 0.0 and negative < 0.0
    assert -positive < 0.0 and -negative > 0.0
    assert negative == pytest.approx(-positive, abs=1e-15)
    assert extended_friction_torque(0.0, 0.0, 0.0, params) == 0.0
    scaled = ExtendedFrictionParams(
        friction_coulomb=0.0158,
        friction_viscous=0.00031,
        friction_stribeck=0.00959,
        friction_stribeck_velocity=0.9465,
        friction_stribeck_alpha=1.522,
        friction_scale=2.0,
    )
    assert extended_friction_torque(0.5, 0.0, 0.0, scaled) == pytest.approx(2.0 * positive, abs=1e-15)
    assert math.isfinite(positive)
