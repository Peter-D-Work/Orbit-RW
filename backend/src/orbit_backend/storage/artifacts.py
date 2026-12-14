"""Artifact file storage: containment checks and two-phase atomic writes.

Write protocol (ADR-005): write to a temp file in the target directory, fsync it,
hard-link it into place (fails if the target exists, so artifacts are never
overwritten), remove the temp name, then fsync the directory. The caller registers
the SQLite index row only after this returns.
"""

from __future__ import annotations

import hashlib
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from orbit_backend.storage.errors import (
    ArtifactConflict,
    InvalidArtifactPath,
    PathContainmentViolation,
)
from orbit_backend.storage.paths import validate_relative_path


@dataclass(frozen=True)
class StoredFile:
    relative_path: str
    size_bytes: int
    sha256: str


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self._root = root.resolve()

    @property
    def root(self) -> Path:
        return self._root

    def resolve(self, relative_path: str) -> Path:
        """Return the in-root path for ``relative_path`` or raise.

        Syntactic problems raise ``InvalidArtifactPath`` (400). Any symbolic link on the
        path, or a resolved location outside the root, raises ``PathContainmentViolation`` (403).
        """
        rel = validate_relative_path(relative_path)
        current = self._root
        parts = rel.parts
        for index, part in enumerate(parts):
            current = current / part
            if current.is_symlink():
                raise PathContainmentViolation("symbolic links are not allowed inside the artifact store")
            is_last = index == len(parts) - 1
            if not is_last and current.exists() and not current.is_dir():
                raise InvalidArtifactPath("a parent path component is not a directory")
        if not current.resolve(strict=False).is_relative_to(self._root):
            raise PathContainmentViolation("resolved path escapes the artifact store")
        return current

    def discard(self, relative_path: str) -> None:
        """Remove a file this process just wrote, e.g. after the index insert failed."""
        target = self.resolve(relative_path)
        if target.is_file() and not target.is_symlink():
            target.unlink(missing_ok=True)

    def read_bytes(self, relative_path: str) -> bytes:
        """Read a contained artifact file. Missing paths raise ``FileNotFoundError``."""
        target = self.resolve(relative_path)
        if not target.is_file() or target.is_symlink():
            raise FileNotFoundError(relative_path)
        return target.read_bytes()

    def write_bytes_atomic(self, relative_path: str, data: bytes) -> StoredFile:
        target = self.resolve(relative_path)
        if target.exists():
            raise ArtifactConflict(f"artifact already exists: {relative_path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(data).hexdigest()
        # Fixed-length temp name: independent of the target name length (avoids ENAMETOOLONG).
        tmp = target.parent / f".orbit-{secrets.token_hex(12)}.tmp"
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(tmp, target)
            except FileExistsError as exc:
                raise ArtifactConflict(f"artifact already exists: {relative_path}") from exc
        finally:
            tmp.unlink(missing_ok=True)
        _fsync_directory(target.parent)
        return StoredFile(
            relative_path=target.relative_to(self._root).as_posix(),
            size_bytes=len(data),
            sha256=digest,
        )


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
