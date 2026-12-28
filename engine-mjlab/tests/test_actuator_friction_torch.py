"""CPU torch tests for the BAM M6 friction torch twin and cfg validation (ORW-66).

Skipped when torch / mjlab are not installed (the required CPU-only engine CI job runs
without them); with the full engine environment this runs on CPU tensors only.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mjlab")

from orbit_engine_mjlab.actuator_friction import (  # noqa: E402
    ExtendedFrictionParams,
    extended_friction_budget,
)
from orbit_engine_mjlab.actuators import (  # noqa: E402
    ParametricServoActuatorCfg,
    _require_per_world_friction_fields,
    extended_friction_budget_torch,
)

M6_KWARGS = {
    "friction_viscous": 0.0003101648214055195,
    "friction_coulomb": 0.015803365327573494,
    "friction_shape": "bam_m6",
    "frictionloss": 0.0,
    "viscous_damping": 0.0,
    "friction_stribeck": 0.009590058942953754,
    "friction_stribeck_velocity": 0.946465692532126,
    "friction_stribeck_alpha": 1.5220506664931566,
    "load_friction_motor": 0.06851344455161522,
    "load_friction_external": 0.15822186020023804,
    "load_friction_motor_stribeck": 0.12202539397513879,
    "load_friction_external_stribeck": 0.07862542939514451,
    "load_friction_motor_quad": 0.001967982142115035,
    "load_friction_external_quad": 0.0008854091803780388,
}


def _cfg(**overrides: object) -> ParametricServoActuatorCfg:
    base: dict[str, object] = {
        "target_names_expr": ("hip", "knee"),
        "stiffness": 25.0,
        "damping": 1.0,
        "effort_limit": 10.0,
    }
    base.update(M6_KWARGS)
    base.update(overrides)
    return ParametricServoActuatorCfg(**base)  # type: ignore[arg-type]


def test_torch_friction_budget_matches_scalar_twin_on_cpu() -> None:
    cfg = _cfg()
    scalar = ExtendedFrictionParams(
        friction_shape="bam_m6",
        friction_coulomb=cfg.friction_coulomb,
        friction_viscous=cfg.friction_viscous,
        friction_stribeck=cfg.friction_stribeck,
        friction_stribeck_velocity=cfg.friction_stribeck_velocity,
        friction_stribeck_alpha=cfg.friction_stribeck_alpha,
        load_friction_motor=cfg.load_friction_motor,
        load_friction_external=cfg.load_friction_external,
        load_friction_motor_stribeck=cfg.load_friction_motor_stribeck,
        load_friction_external_stribeck=cfg.load_friction_external_stribeck,
        load_friction_motor_quad=cfg.load_friction_motor_quad,
        load_friction_external_quad=cfg.load_friction_external_quad,
    )
    dq_values = [0.0, 0.05, 0.2, 0.5, 0.9465, 1.5, 3.0, -0.3]
    motor_values = [-0.2, 0.0, 0.12, 0.2]
    ext_values = [-0.15, 0.0, 0.03085, 0.15]
    dq = torch.tensor(
        [[d for d in dq_values for _ in ext_values]], dtype=torch.float32
    ).expand(len(motor_values), -1)
    motor = torch.tensor(
        [[m for _ in dq_values for _ in ext_values] for m in motor_values],
        dtype=torch.float32,
    )
    ext = torch.tensor(
        [[e for _ in dq_values for e in ext_values] for _ in motor_values],
        dtype=torch.float32,
    )
    magnitude, damping = extended_friction_budget_torch(dq, motor, ext, cfg)
    assert damping == pytest.approx(cfg.friction_viscous, abs=0.0, rel=0.0)
    max_error = 0.0
    for i in range(dq.shape[0]):
        for j in range(dq.shape[1]):
            ref_magnitude, ref_damping = extended_friction_budget(
                float(dq[i, j]), float(motor[i, j]), float(ext[i, j]), scalar
            )
            assert float(magnitude[i, j]) == pytest.approx(ref_magnitude, abs=1e-6)
            max_error = max(max_error, abs(float(magnitude[i, j]) - ref_magnitude))
            assert ref_damping == pytest.approx(cfg.friction_viscous, abs=0.0, rel=0.0)
    assert max_error <= 1e-6


def test_cfg_validation_enforces_friction_shape_rules() -> None:
    assert _cfg().uses_bam_m6_friction is True
    # Extended terms require friction_shape='bam_m6'.
    with pytest.raises(ValueError):
        _cfg(friction_shape=None)
    with pytest.raises(ValueError):
        _cfg(friction_shape="tanh")
    with pytest.raises(ValueError):
        _cfg(friction_shape="unknown")
    # bam_m6 requires explicit zero MJCF overrides.
    with pytest.raises(ValueError):
        _cfg(frictionloss=None)
    with pytest.raises(ValueError):
        _cfg(viscous_damping=None)
    with pytest.raises(ValueError):
        _cfg(frictionloss=0.01)
    with pytest.raises(ValueError):
        _cfg(viscous_damping=0.1)
    # Stribeck velocity/alpha must be set as a pair and velocity >= 1e-3 rad/s.
    with pytest.raises(ValueError):
        _cfg(friction_stribeck_velocity=None)
    with pytest.raises(ValueError):
        _cfg(friction_stribeck_alpha=None)
    with pytest.raises(ValueError):
        _cfg(
            friction_stribeck=None,
            load_friction_motor_stribeck=None,
            load_friction_external_stribeck=None,
            load_friction_motor_quad=None,
            load_friction_external_quad=None,
            friction_stribeck_velocity=0.0009,
            friction_stribeck_alpha=1.5,
        )


def test_require_per_world_friction_fields_rejects_unexpanded_stride_zero_views() -> None:
    base = torch.zeros((1, 4))
    expanded = base.expand(8, 4)
    # mjlab's TorchArray exposes shape[0] == num_envs even when the underlying warp field
    # is a shared (1, nv) buffer; only stride(0) == 0 reveals it.
    assert expanded.shape[0] == 8 and expanded.stride(0) == 0
    with pytest.raises(RuntimeError, match="not expanded per world"):
        _require_per_world_friction_fields(expanded, expanded, 8)
    real = torch.zeros((8, 4))
    assert real.stride(0) != 0
    # Either field unexpanded is rejected.
    with pytest.raises(RuntimeError):
        _require_per_world_friction_fields(real, expanded, 8)
    with pytest.raises(RuntimeError):
        _require_per_world_friction_fields(expanded, real, 8)
    # Real per-world storage is accepted; single-world does not need expansion.
    _require_per_world_friction_fields(real, real, 8)
    _require_per_world_friction_fields(expanded, expanded, 1)


def test_cfg_normalizes_explicit_tanh_shape_to_none() -> None:
    legacy = ParametricServoActuatorCfg(
        target_names_expr=("hip", "knee"),
        stiffness=25.0,
        damping=1.0,
        effort_limit=10.0,
        friction_shape="tanh",
    )
    assert legacy.friction_shape is None
    assert legacy.uses_bam_m6_friction is False
