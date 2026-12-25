"""AlgorithmProfile create/read service (ORW-68).

Profiles are immutable and content-hashed like EvaluationProtocol: changing
hyperparameters creates a new versioned profile with ``parent_profile_id`` set.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from orbit_backend.db.repository import Repository
from orbit_backend.domain import AlgorithmProfile, utcnow
from orbit_backend.ids import new_id
from orbit_backend.training.algorithms import algorithm_profile_content_sha256
from orbit_backend.training.capabilities import check_algorithm_profile
from orbit_backend.training.errors import (
    AlgorithmProfileConflict,
    AlgorithmProfileInvalid,
    AlgorithmProfileNotFound,
)

MAX_PROFILE_ID_LENGTH = 64


@dataclass(frozen=True)
class ProfileCreateResult:
    profile: AlgorithmProfile
    created: bool
    dry_run: bool = False


def profile_content_sha256(profile: AlgorithmProfile) -> str:
    if profile.content_sha256:
        return profile.content_sha256
    return algorithm_profile_content_sha256(profile.algorithm, profile.hyperparameters)


def _generated_id() -> str:
    # AlgorithmId requires lowercase; ULID is generated uppercase.
    return new_id("alg").lower()


def _versioned_id(parent: AlgorithmProfile, version: int) -> str:
    suffix = f"_v{version}"
    parent_id = parent.id[: MAX_PROFILE_ID_LENGTH - len(suffix)]
    return f"{parent_id}{suffix}"


def create_algorithm_profile(
    session: Session,
    *,
    algorithm: str,
    hyperparameters: dict[str, Any],
    profile_id: str | None = None,
    parent_profile_id: str | None = None,
    dry_run: bool = False,
) -> ProfileCreateResult:
    repo = Repository(session, AlgorithmProfile)
    parent: AlgorithmProfile | None = None
    if parent_profile_id is not None:
        parent = repo.get(parent_profile_id)
        if parent is None:
            raise AlgorithmProfileNotFound(
                f"parent algorithm profile not found: {parent_profile_id}"
            )
        if algorithm != parent.algorithm:
            raise AlgorithmProfileInvalid(
                f"profile algorithm '{algorithm}' does not match parent '{parent.id}' "
                f"algorithm '{parent.algorithm}'"
            )
        version = (parent.version or 1) + 1
        resolved_id = profile_id if profile_id is not None else _versioned_id(parent, version)
    else:
        version = 1
        resolved_id = profile_id if profile_id is not None else _generated_id()

    rejection = check_algorithm_profile(
        {
            "id": resolved_id,
            "algorithm": algorithm,
            "hyperparameters": hyperparameters,
        }
    )
    if rejection is not None:
        raise AlgorithmProfileInvalid(
            f"{rejection.code} ({rejection.target}): {rejection.message}"
        )

    digest = algorithm_profile_content_sha256(algorithm, hyperparameters)
    existing = repo.get(resolved_id)
    if existing is not None:
        if existing.algorithm == algorithm and profile_content_sha256(existing) == digest:
            return ProfileCreateResult(profile=existing, created=False, dry_run=dry_run)
        raise AlgorithmProfileConflict(
            f"algorithm profile '{resolved_id}' already exists with different content; "
            f"create a new version with parent_profile_id='{resolved_id}'"
        )

    profile = AlgorithmProfile(
        id=resolved_id,
        algorithm=algorithm,
        hyperparameters=copy.deepcopy(hyperparameters),
        version=version,
        parent_profile_id=parent.id if parent is not None else None,
        content_sha256=digest,
        created_at=utcnow(),
    )
    if dry_run:
        return ProfileCreateResult(profile=profile, created=True, dry_run=True)
    try:
        repo.add(profile)
    except IntegrityError as exc:
        raise AlgorithmProfileConflict(
            f"algorithm profile '{resolved_id}' already exists"
        ) from exc
    return ProfileCreateResult(profile=profile, created=True, dry_run=False)


def get_algorithm_profile(session: Session, profile_id: str) -> AlgorithmProfile:
    profile = Repository(session, AlgorithmProfile).get(profile_id)
    if profile is None:
        raise AlgorithmProfileNotFound(f"algorithm profile not found: {profile_id}")
    return profile
