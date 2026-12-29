"""Import file-count limit raised for split meshes (ORW-74 / PET-185)."""

from __future__ import annotations

import io
import zipfile

import pytest

from orbit_backend.mjcf.errors import InvalidMjcfPackage
from orbit_backend.mjcf.package import MAX_FILE_COUNT, load_upload
from orbit_backend.storage.errors import ArtifactTooLarge, InvalidArtifactPath


def _zip_with_files(count: int) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("robot.xml", b'<mujoco model="t"><worldbody/></mujoco>')
        for index in range(count - 1):
            archive.writestr(f"assets/part_{index:04d}.stl", b"solid x\nendsolid x\n")
    return buffer.getvalue()


def test_file_count_limit_is_512() -> None:
    assert MAX_FILE_COUNT == 512


def test_zip_at_file_count_limit_is_accepted() -> None:
    package = load_upload(filename="many.zip", data=_zip_with_files(MAX_FILE_COUNT))
    assert len(package.files) == MAX_FILE_COUNT
    assert package.root_mjcf == "robot.xml"


def test_zip_over_file_count_limit_is_rejected() -> None:
    with pytest.raises(ArtifactTooLarge):
        load_upload(filename="too_many.zip", data=_zip_with_files(MAX_FILE_COUNT + 1))


def test_zip_symlink_and_path_guards_remain() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("robot.xml", b'<mujoco model="t"><worldbody/></mujoco>')
        info = zipfile.ZipInfo("assets/link.stl")
        info.external_attr = (0o120777 << 16)
        archive.writestr(info, b"target")
    with pytest.raises(Exception) as excinfo:
        load_upload(filename="symlink.zip", data=buffer.getvalue())
    assert getattr(excinfo.value, "code", None) == "INVALID_PATH"

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("robot.xml", b'<mujoco model="t"><worldbody/></mujoco>')
        archive.writestr("../escape.txt", b"nope")
    with pytest.raises((InvalidMjcfPackage, InvalidArtifactPath)):
        load_upload(filename="escape.zip", data=buffer.getvalue())
