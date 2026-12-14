"""Persist an imported MJCF package as RobotModel + ModelRevision + artifacts."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import mujoco
from sqlalchemy.orm import Session

from orbit_backend.db.repository import Repository
from orbit_backend.domain import Artifact, CreatedBy, ModelRevision, Project, RobotModel
from orbit_backend.ids import new_id
from orbit_backend.mjcf.errors import InvalidMjcfPackage
from orbit_backend.mjcf.package import MjcfPackage, load_directory, load_upload
from orbit_backend.mjcf.security import assert_package_paths_contained, collect_unsupported_features, parse_mjcf_xml
from orbit_backend.mjcf.scene import empty_scene, extract_scene
from orbit_backend.mjcf.structure import build_diagnostics, extract_structure, validation_status_for
from orbit_backend.storage.artifacts import ArtifactStore, StoredFile
from orbit_backend.storage.errors import InvalidArtifactPath
from orbit_backend.storage.paths import validate_relative_path


@dataclass(frozen=True)
class ImportResult:
    model: RobotModel
    revision: ModelRevision
    structure: dict[str, Any]
    files: list[StoredFile]
    root_mjcf_relative_path: str


@dataclass(frozen=True)
class SceneResult:
    model: RobotModel
    revision: ModelRevision
    project_id: str
    original_prefix: str
    scene: dict[str, Any]


class ModelImportService:
    def __init__(self, session: Session, store: ArtifactStore) -> None:
        self._session = session
        self._store = store

    def import_upload(
        self,
        *,
        project_id: str,
        filename: str,
        data: bytes,
        name: str | None = None,
        created_by: CreatedBy = "gui",
    ) -> ImportResult:
        package = load_upload(filename=filename, data=data)
        return self.import_package(
            project_id=project_id,
            package=package,
            name=name,
            created_by=created_by,
        )

    def import_package(
        self,
        *,
        project_id: str,
        package: MjcfPackage,
        name: str | None = None,
        created_by: CreatedBy = "gui",
    ) -> ImportResult:
        project = Repository(self._session, Project).get(project_id)
        if project is None:
            raise LookupError(project_id)

        # Safety gates before any model row or artifact write.
        for path, payload in package.files.items():
            if path.lower().endswith(".xml"):
                parse_mjcf_xml(payload, path=path)
        assert_package_paths_contained(package.files, root_mjcf=package.root_mjcf)
        unsupported = collect_unsupported_features(package.files)

        model_id = new_id("mdl")
        revision_id = new_id("mrev")
        model_name = name or PurePosixPath(package.root_mjcf).stem
        original_prefix = f"{project_id}/models/{model_id}/original"
        written: list[StoredFile] = []
        written_paths: list[str] = []

        try:
            for rel, payload in sorted(package.files.items()):
                stored = self._store.write_bytes_atomic(f"{original_prefix}/{rel}", payload)
                written.append(stored)
                written_paths.append(stored.relative_path)

            root_rel = f"{original_prefix}/{package.root_mjcf}"
            root_stored = next(item for item in written if item.relative_path == root_rel)

            spec, compile_error, compiled_xml = _compile_archived_root(
                self._store,
                original_prefix=original_prefix,
                root_mjcf=package.root_mjcf,
            )
            structure = extract_structure(spec) if spec is not None else _empty_structure()
            diagnostics = build_diagnostics(
                spec,
                unsupported_xml_paths=unsupported,
                compile_error=compile_error,
            )
            status = validation_status_for(diagnostics)

            compiled_artifact_id = None
            if compiled_xml is not None and compile_error is None:
                compiled_rel = f"{project_id}/models/{model_id}/revisions/{revision_id}/compiled.xml"
                compiled_stored = self._store.write_bytes_atomic(
                    compiled_rel, compiled_xml.encode("utf-8")
                )
                written.append(compiled_stored)
                written_paths.append(compiled_stored.relative_path)
                compiled_row = Artifact(
                    kind="compiled_mjcf",
                    relative_path=compiled_stored.relative_path,
                    size_bytes=compiled_stored.size_bytes,
                    sha256=compiled_stored.sha256,
                    owner_type="model_revision",
                    owner_id=revision_id,
                )
                Repository(self._session, Artifact).add(compiled_row)
                compiled_artifact_id = compiled_row.id

            bundle = Artifact(
                kind="mjcf_bundle",
                relative_path=root_stored.relative_path,
                size_bytes=root_stored.size_bytes,
                sha256=root_stored.sha256,
                owner_type="robot_model",
                owner_id=model_id,
            )
            Repository(self._session, Artifact).add(bundle)

            robot = RobotModel(
                id=model_id,
                project_id=project_id,
                name=model_name,
                base_asset_bundle_id=bundle.id,
            )
            Repository(self._session, RobotModel).add(robot)

            revision = ModelRevision(
                id=revision_id,
                model_id=model_id,
                revision_number=1,
                parent_revision_id=None,
                overrides=[],
                compiled_mjcf_artifact_id=compiled_artifact_id,
                validation_status=status,
                diagnostics=[item.as_dict() for item in diagnostics],
                content_sha256=root_stored.sha256,
                created_by=created_by,
            )
            Repository(self._session, ModelRevision).add(revision)
        except Exception:
            for path in written_paths:
                self._store.discard(path)
            raise

        return ImportResult(
            model=robot,
            revision=revision,
            structure=structure,
            files=written,
            root_mjcf_relative_path=root_rel,
        )

    def get_revision(self, *, model_id: str, revision_id: str) -> ImportResult:
        robot, revision, bundle, original_prefix, root_mjcf = self._load_revision_context(
            model_id=model_id, revision_id=revision_id
        )
        spec, _compile_error, _compiled_xml = _compile_archived_root(
            self._store,
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
        )
        structure = extract_structure(spec) if spec is not None else _empty_structure()
        return ImportResult(
            model=robot,
            revision=revision,
            structure=structure,
            files=[
                StoredFile(
                    relative_path=bundle.relative_path,
                    size_bytes=bundle.size_bytes,
                    sha256=bundle.sha256,
                )
            ],
            root_mjcf_relative_path=bundle.relative_path,
        )

    def get_scene(self, *, model_id: str, revision_id: str) -> SceneResult:
        robot, revision, _bundle, original_prefix, root_mjcf = self._load_revision_context(
            model_id=model_id, revision_id=revision_id
        )
        spec, compile_error, _compiled_xml = _compile_archived_root(
            self._store,
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
        )
        if spec is None or compile_error is not None:
            scene = empty_scene()
        else:
            scene = extract_scene(spec)
        return SceneResult(
            model=robot,
            revision=revision,
            project_id=robot.project_id,
            original_prefix=original_prefix,
            scene=scene,
        )

    def read_revision_file(self, *, model_id: str, revision_id: str, file_path: str) -> bytes:
        """Read an archived original/ or compiled.xml file for this revision only."""
        robot, revision, _bundle, original_prefix, _root_mjcf = self._load_revision_context(
            model_id=model_id, revision_id=revision_id
        )
        target = resolve_allowed_revision_file_path(
            project_id=robot.project_id,
            model_id=model_id,
            revision_id=revision_id,
            original_prefix=original_prefix,
            file_path=file_path,
        )
        return self._store.read_bytes(target)

    def _load_revision_context(
        self, *, model_id: str, revision_id: str
    ) -> tuple[RobotModel, ModelRevision, Artifact, str, str]:
        robot = Repository(self._session, RobotModel).get(model_id)
        if robot is None:
            raise LookupError(model_id)
        revision = Repository(self._session, ModelRevision).get(revision_id)
        if revision is None or revision.model_id != model_id:
            raise LookupError(revision_id)
        if robot.base_asset_bundle_id is None:
            raise InvalidMjcfPackage("model has no base MJCF artifact")
        bundle = Repository(self._session, Artifact).get(robot.base_asset_bundle_id)
        if bundle is None:
            raise InvalidMjcfPackage("base MJCF artifact is missing")
        original_prefix, root_mjcf = _split_original_root(bundle.relative_path)
        return robot, revision, bundle, original_prefix, root_mjcf


def import_package_from_directory(
    service: ModelImportService,
    *,
    project_id: str,
    directory: Path,
    root_mjcf: str | None = None,
    name: str | None = None,
    created_by: CreatedBy = "gui",
) -> ImportResult:
    """Test helper: load a filesystem directory with the same rules as ZIP import."""
    files: dict[str, bytes] = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            rel = path.relative_to(directory).as_posix()
            files[rel] = path.read_bytes()
    package = load_directory(files, root_mjcf=root_mjcf)
    return service.import_package(
        project_id=project_id,
        package=package,
        name=name,
        created_by=created_by,
    )


def _compile_archived_root(
    store: ArtifactStore,
    *,
    original_prefix: str,
    root_mjcf: str,
) -> tuple[mujoco.MjSpec | None, str | None, str | None]:
    """Materialize the archived original/ tree into a temp dir and compile the root MJCF."""
    root_dir = store.resolve(original_prefix)
    if not root_dir.is_dir():
        return None, f"original archive missing: {original_prefix}", None

    with tempfile.TemporaryDirectory(prefix="orbit-mjcf-") as tmp:
        tmp_root = Path(tmp)
        for path in root_dir.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(root_dir).as_posix()
            target = tmp_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
        mjcf_path = tmp_root / root_mjcf
        if not mjcf_path.is_file():
            return None, f"root MJCF missing after archive: {root_mjcf}", None
        try:
            spec = mujoco.MjSpec.from_file(str(mjcf_path))
        except Exception as exc:  # noqa: BLE001 - MuJoCo raises varied native errors
            return None, str(exc), None
        try:
            spec.compile()
            return spec, None, spec.to_xml()
        except Exception as exc:  # noqa: BLE001
            return spec, str(exc), None


def _split_original_root(bundle_relative_path: str) -> tuple[str, str]:
    parts = PurePosixPath(bundle_relative_path).parts
    try:
        idx = parts.index("original")
    except ValueError as exc:
        raise InvalidMjcfPackage(f"bundle path missing original/: {bundle_relative_path}") from exc
    original_prefix = PurePosixPath(*parts[: idx + 1]).as_posix()
    root_mjcf = PurePosixPath(*parts[idx + 1 :]).as_posix()
    return original_prefix, root_mjcf


def resolve_allowed_revision_file_path(
    *,
    project_id: str,
    model_id: str,
    revision_id: str,
    original_prefix: str,
    file_path: str,
) -> str:
    """Map a request path to a contained artifact path under the two allowed prefixes."""
    requested = validate_relative_path(file_path).as_posix()
    compiled_path = f"{project_id}/models/{model_id}/revisions/{revision_id}/compiled.xml"
    original_root = original_prefix if original_prefix.endswith("/") else f"{original_prefix}/"

    if requested in ("compiled.xml", compiled_path):
        return compiled_path
    if requested.startswith(original_root) or requested == original_prefix:
        return requested
    # Package-relative short form (e.g. assets/link.stl from scene.mesh).
    if requested.startswith(f"{project_id}/models/"):
        raise InvalidArtifactPath("path not allowed for this model revision")
    return f"{original_prefix}/{requested}"


def _empty_structure() -> dict[str, Any]:
    return {
        "bodies": [],
        "joints": [],
        "geoms": [],
        "sites": [],
        "actuators": [],
        "sensors": [],
        "tendons": [],
    }
