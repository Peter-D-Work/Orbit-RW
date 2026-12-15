"""In-process simulation sessions keyed by model revision."""

from __future__ import annotations

import threading

from orbit_backend.sim.errors import SimulationNotFound
from orbit_backend.sim.session import SimulationSession


class SimulationSessionStore:
    """Process-local map of live CPU physics sessions.

    A model keeps one session. Opening another revision drops the previous one
    so playback never continues against a stale compile.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[tuple[str, str], SimulationSession] = {}

    def get(self, model_id: str, revision_id: str) -> SimulationSession:
        with self._lock:
            session = self._sessions.get((model_id, revision_id))
        if session is None:
            raise SimulationNotFound(f"no simulation session for revision {revision_id}")
        return session

    def put(self, session: SimulationSession) -> SimulationSession:
        key = (session.model_id, session.revision_id)
        with self._lock:
            stale = [existing for existing in self._sessions if existing[0] == session.model_id and existing != key]
            for existing in stale:
                del self._sessions[existing]
            self._sessions[key] = session
        return session
