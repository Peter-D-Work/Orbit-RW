"""REST routes for the ORBIT control plane (``/api/v1``)."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict
from sqlalchemy.exc import IntegrityError

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Artifact, ArtifactKind
from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.storage.errors import ArtifactConflict, ArtifactTooLarge

MAX_ARTIFACT_BYTES = 16 * 1024 * 1024

router = APIRouter(prefix="/api/v1", tags=["artifacts"])


class ArtifactCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: ArtifactKind
    relative_path: str
    content_text: str
    owner_type: str | None = None
    owner_id: str | None = None


@router.post("/artifacts", status_code=201, response_model=Artifact)
def create_artifact(body: ArtifactCreate, request: Request) -> Artifact:
    """Store a text artifact under the artifacts root and register it in SQLite.

    Path containment is enforced before any filesystem write: traversal or absolute
    paths return 400, symbolic links return 403, and existing artifacts return 409.
    """
    data = body.content_text.encode("utf-8")
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ArtifactTooLarge(f"artifact exceeds {MAX_ARTIFACT_BYTES} bytes")

    store: ArtifactStore = request.app.state.artifact_store
    stored = store.write_bytes_atomic(body.relative_path, data)
    artifact = Artifact(
        kind=body.kind,
        relative_path=stored.relative_path,
        size_bytes=stored.size_bytes,
        sha256=stored.sha256,
        owner_type=body.owner_type,
        owner_id=body.owner_id,
    )
    try:
        with session_scope(request.app.state.session_factory) as session:
            Repository(session, Artifact).add(artifact)
    except IntegrityError as exc:
        # Do not leave an unindexed file behind; the index is the source of truth for listings.
        store.discard(stored.relative_path)
        raise ArtifactConflict("artifact index conflict for this path") from exc
    except Exception:
        store.discard(stored.relative_path)
        raise
    return artifact
