import hashlib
import os
from pathlib import Path

import pytest

from orbit_backend.storage.artifacts import ArtifactStore
from orbit_backend.storage.errors import (
    ArtifactConflict,
    InvalidArtifactPath,
    PathContainmentViolation,
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "artifacts"
    path.mkdir()
    return path


@pytest.fixture
def store(root: Path) -> ArtifactStore:
    return ArtifactStore(root)


def test_atomic_write_creates_nested_file_with_sha256(store: ArtifactStore, root: Path) -> None:
    data = b"<mujoco/>"
    stored = store.write_bytes_atomic("prj_x/models/robot.xml", data)

    assert stored.relative_path == "prj_x/models/robot.xml"
    assert stored.size_bytes == len(data)
    assert stored.sha256 == hashlib.sha256(data).hexdigest()
    assert (root / "prj_x" / "models" / "robot.xml").read_bytes() == data


def test_atomic_write_leaves_no_temp_files(store: ArtifactStore, root: Path) -> None:
    store.write_bytes_atomic("nested/file.txt", b"payload")
    assert sorted(p.name for p in (root / "nested").iterdir()) == ["file.txt"]


def test_existing_artifact_is_never_overwritten(store: ArtifactStore, root: Path) -> None:
    store.write_bytes_atomic("a.txt", b"first")
    with pytest.raises(ArtifactConflict):
        store.write_bytes_atomic("a.txt", b"second")
    assert (root / "a.txt").read_bytes() == b"first"


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "..",
        "../escape.txt",
        "a/../../escape.txt",
        "a/./b.txt",
        "a//b.txt",
        "/etc/passwd",
        "C:/Windows/system.ini",
        "a\\..\\escape.txt",
        "bad\x00name.txt",
        "a" * 256,
    ],
)
def test_traversal_and_absolute_paths_are_rejected(store: ArtifactStore, root: Path, bad_path: str) -> None:
    with pytest.raises(InvalidArtifactPath):
        store.write_bytes_atomic(bad_path, b"x")
    assert list(root.iterdir()) == []


def test_symlinked_directory_escape_is_rejected(store: ArtifactStore, root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, root / "link")

    with pytest.raises(PathContainmentViolation):
        store.write_bytes_atomic("link/evil.txt", b"x")
    assert list(outside.iterdir()) == []


def test_symlinked_file_is_rejected(store: ArtifactStore, root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("keep me")
    os.symlink(outside, root / "alias.txt")

    with pytest.raises(PathContainmentViolation):
        store.write_bytes_atomic("alias.txt", b"overwrite attempt")
    assert outside.read_text() == "keep me"


def test_parent_component_that_is_a_file_is_rejected(store: ArtifactStore, root: Path) -> None:
    (root / "file.txt").write_text("regular file")
    with pytest.raises(InvalidArtifactPath):
        store.write_bytes_atomic("file.txt/child.txt", b"x")
