"""Idempotent seeding of reference rows required by foreign keys."""

from __future__ import annotations

from sqlalchemy.orm import Session

from orbit_backend import domain
from orbit_backend.db.repository import Repository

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


def seed_simulation_backends(session: Session) -> None:
    repo = Repository(session, domain.SimulationBackend)
    for spec in SIMULATION_BACKENDS:
        if repo.get(str(spec["id"])) is None:
            repo.add(domain.SimulationBackend.model_validate(spec))


def seed_algorithm_profiles(session: Session) -> None:
    repo = Repository(session, domain.AlgorithmProfile)
    if repo.get(DEFAULT_ALGORITHM_ID) is None:
        repo.add(
            domain.AlgorithmProfile(
                id=DEFAULT_ALGORITHM_ID,
                algorithm="rsl_rl_ppo",
                hyperparameters={
                    "learning_rate": 3e-4,
                    "num_steps_per_env": 24,
                    "clip_param": 0.2,
                },
            )
        )


def seed_reference_data(session: Session) -> None:
    """Seed backends + algorithm profiles required by ExperimentSpec FKs."""
    seed_simulation_backends(session)
    seed_algorithm_profiles(session)
