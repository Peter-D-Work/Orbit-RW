"""Idempotent seeding of reference rows required by foreign keys."""

from __future__ import annotations

from sqlalchemy.orm import Session

from orbit_backend import domain
from orbit_backend.db.repository import Repository
from orbit_backend.domain import utcnow
from orbit_backend.training.algorithms import algorithm_profile_content_sha256

SIMULATION_BACKENDS: tuple[dict[str, object], ...] = (
    {
        "id": "mujoco_cpu",
        "display_name": "Native MuJoCo (CPU)",
        "requires_gpu": False,
        "default_gl": "egl",
    },
    {
        "id": "mjlab_warp",
        "display_name": "mjlab + mujoco-warp (GPU)",
        "requires_gpu": True,
        "default_gl": "egl",
    },
)

DEFAULT_ALGORITHM_ID = "ppo_default"
DEFAULT_DISTILLATION_ID = "distillation_default"


def seed_simulation_backends(session: Session) -> None:
    repo = Repository(session, domain.SimulationBackend)
    for spec in SIMULATION_BACKENDS:
        if repo.get(str(spec["id"])) is None:
            repo.add(domain.SimulationBackend.model_validate(spec))


def _seed_profile(profile_id: str, algorithm: str, hyperparameters: dict[str, object]) -> domain.AlgorithmProfile:
    return domain.AlgorithmProfile(
        id=profile_id,
        algorithm=algorithm,
        hyperparameters=hyperparameters,
        version=1,
        content_sha256=algorithm_profile_content_sha256(algorithm, dict(hyperparameters)),
        created_at=utcnow(),
    )


def seed_algorithm_profiles(session: Session) -> None:
    repo = Repository(session, domain.AlgorithmProfile)
    if repo.get(DEFAULT_ALGORITHM_ID) is None:
        repo.add(
            _seed_profile(
                DEFAULT_ALGORITHM_ID,
                "rsl_rl_ppo",
                {
                    "learning_rate": 3e-4,
                    "num_steps_per_env": 24,
                    "clip_param": 0.2,
                },
            )
        )
    if repo.get(DEFAULT_DISTILLATION_ID) is None:
        repo.add(
            _seed_profile(
                DEFAULT_DISTILLATION_ID,
                "distillation",
                {
                    "learning_rate": 3e-4,
                    "num_steps_per_env": 24,
                    "clip_param": 0.2,
                    "distill_coef": 1.0,
                    "bc_coef": 1.0,
                },
            )
        )


def seed_reference_data(session: Session) -> None:
    """Seed backends + algorithm profiles required by ExperimentSpec FKs."""
    seed_simulation_backends(session)
    seed_algorithm_profiles(session)
