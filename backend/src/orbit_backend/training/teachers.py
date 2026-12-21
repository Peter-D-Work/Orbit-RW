"""Teacher markers used by Resume / Warm Start rejection.

PET-111 stores full Policy Artifacts. This helper only answers whether a
checkpoint or digest is a frozen teacher.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from orbit_backend.db.repository import Repository
from orbit_backend.domain import PolicyArtifact


class TeacherStore:
    def __init__(self, session: Session) -> None:
        self._session = session

    def list_teachers(self) -> list[dict[str, object]]:
        rows = Repository(self._session, PolicyArtifact).find(limit=10_000)
        return [row.model_dump(mode="json") for row in rows]

    def is_teacher(self, *, checkpoint_id: str | None = None, sha256: str | None = None) -> bool:
        repo = Repository(self._session, PolicyArtifact)
        if checkpoint_id:
            if repo.find(source_checkpoint_id=checkpoint_id, limit=1):
                return True
        if sha256:
            if repo.find(file_hash=sha256, limit=1):
                return True
        return False
