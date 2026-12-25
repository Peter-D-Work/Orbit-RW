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
        friction_shape="bam_m6",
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
    assert ExtendedFrictionParams(friction_shape="tanh").extended is False
    assert ExtendedFrictionParams(friction_coulomb=0.0158, friction_viscous=0.00031).extended is False
    # Extended terms without friction_shape="bam_m6" do not activate the M6 shape.
    assert ExtendedFrictionParams(friction_stribeck=0.0).extended is False
    assert ExtendedFrictionParams(friction_shape="bam_m6").extended is True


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


def test_stribeck_coefficient_guards_min_velocity_and_overflow() -> None:
    # Tiny velocities are clamped to the 1e-3 rad/s lower bound (float32 underflow guard).
    assert stribeck_coefficient(0.0, 1e-50, 1.5) == pytest.approx(1.0)
    assert stribeck_coefficient(0.0, 0.0, 1.5) == pytest.approx(1.0)
    # Overflow in the power term maps to exp(-inf) == 0 like torch, never raises.
    assert stribeck_coefficient(1e300, 1e-3, 16.0) == 0.0
    assert math.isfinite(stribeck_coefficient(1e300, 1e-3, 16.0))
    # Zero speed has a full static-friction budget (MuJoCo's friction constraint clips it).
    params = _extended_params_from_bam()
    rest_magnitude, damping = extended_friction_budget(0.0, 0.0, 0.0, params)
    assert rest_magnitude > 0.02
    assert damping == pytest.approx(BAM_M6_PARAMS["friction_viscous"])


_PENDULUM_XML = """
<mujoco model="friction_pendulum">
  <worldbody>
    <body name="link" pos="0 0 0">
      <joint name="hinge" type="hinge" axis="0 1 0" damping="0" frictionloss="0"/>
      <inertial pos="0.05 0 0" mass="0.04" diaginertia="1e-5 1e-5 1e-5"/>
      <geom name="link_geom" type="capsule" fromto="0 0 0 0.1 0 0" size="0.01" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""


def _friction_constraint_force(data) -> float:
    import mujoco

    friction_type = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
    total = 0.0
    for row in range(int(data.nefc)):
        if int(data.efc_type[row]) == friction_type and int(data.efc_id[row]) == 0:
            total += float(data.efc_force[row])
    return total


def _simulate_pendulum(*, use_friction: bool, steps: int = 200) -> tuple[float, float, list[float]]:
    mujoco = pytest.importorskip("mujoco")
    from orbit_engine_mjlab.actuator_friction import (
        BAM_M6_FRICTION_SOLIMP,
        BAM_M6_FRICTION_SOLREF,
    )

    params = _extended_params_from_bam()
    spec = mujoco.MjSpec.from_string(_PENDULUM_XML)
    if use_friction:
        # Mirror ParametricServoActuator.edit_spec for friction_shape='bam_m6'.
        joint = spec.joint("hinge")
        joint.solref_friction = list(BAM_M6_FRICTION_SOLREF)
        joint.solimp_friction = list(BAM_M6_FRICTION_SOLIMP)
    model = spec.compile()
    model.opt.timestep = 0.005
    data = mujoco.MjData(model)
    q0 = 0.3  # gravity load ~m*g*L*sin(q) = 0.0058 Nm < rest budget ~0.0254 Nm
    data.qpos[0] = q0
    data.qvel[0] = 0.0
    mujoco.mj_forward(model, data)
    positions: list[float] = []
    max_velocity = 0.0
    for _ in range(steps):
        dq = float(data.qvel[0])
        if use_friction:
            external = (
                -float(data.qfrc_bias[0])
                + float(data.qfrc_constraint[0])
                - _friction_constraint_force(data)
            )
            magnitude, damping = extended_friction_budget(dq, 0.0, external, params)
            model.dof_frictionloss[0] = magnitude
            model.dof_damping[0] = damping
        else:
            model.dof_frictionloss[0] = 0.0
            model.dof_damping[0] = 0.0
        mujoco.mj_step(model, data)
        max_velocity = max(max_velocity, abs(float(data.qvel[0])))
        positions.append(float(data.qpos[0]))
    return positions[-1] - q0, max_velocity, positions


def test_static_friction_holds_at_rest_under_gravity_load_without_chatter() -> None:
    """Writing the M6 budget into dof_frictionloss gives static friction at dq == 0."""
    drift, max_velocity, positions = _simulate_pendulum(use_friction=True)
    # The joint holds (or sags only boundedly) under a constant gravity-like load.
    assert abs(drift) < 0.02, drift
    assert max_velocity < 0.1, max_velocity
    # No limit cycle / chatter: step-to-step position changes stay tiny and settle.
    max_step_change = max(
        abs(positions[i] - positions[i - 1]) for i in range(1, len(positions))
    )
    assert max_step_change < 0.01
    assert abs(positions[-1] - positions[-10]) < 0.005

    # Sanity: without friction the same pendulum swings (so the hold is due to friction).
    free_drift, free_max_velocity, _ = _simulate_pendulum(use_friction=False)
    assert free_max_velocity > 0.5, free_max_velocity
    assert abs(free_drift) > 0.05, free_drift
