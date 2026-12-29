"""Persist an imported MJCF package as RobotModel + ModelRevision + artifacts."""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import mujoco
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from orbit_backend.blender.builder import (
    BlenderWorkspaceResult,
    build_revision_workspace,
    canonicalize_compiled_xml,
)
from orbit_backend.db.repository import Repository
from orbit_backend.domain import (
    Artifact,
    CreatedBy,
    ModelRevision,
    ParameterOverride,
    Project,
    RobotModel,
)
from orbit_backend.ids import new_id
from orbit_backend.mjcf.errors import InvalidMjcfPackage, StaleGeometryPatch
from orbit_backend.mjcf.overrides import (
    OverrideError,
    apply_overrides,
    diff_overrides,
    merge_overrides,
    read_compiled_value,
)
from orbit_backend.mjcf.package import MjcfPackage, load_directory, load_upload
from orbit_backend.mjcf.security import assert_package_paths_contained, collect_unsupported_features, parse_mjcf_xml
from orbit_backend.mjcf.scene import empty_scene, extract_scene
from orbit_backend.mjcf.structure import build_diagnostics, extract_structure, validation_status_for
from orbit_backend.storage.artifacts import ArtifactStore, StoredFile
from orbit_backend.storage.errors import InvalidArtifactPath
from orbit_backend.storage.paths import validate_relative_path

SOURCE_BUNDLE_MARKER = "source_bundle.json"


@dataclass(frozen=True)
class ImportResult:
    model: RobotModel
    revision: ModelRevision
    structure: dict[str, Any]
    files: list[StoredFile]
    root_mjcf_relative_path: str
    diff: dict[str, list[dict[str, Any]]] | None = None


@dataclass(frozen=True)
class SceneResult:
    model: RobotModel
    revision: ModelRevision
    project_id: str
    original_prefix: str
    scene: dict[str, Any]


@dataclass(frozen=True)
class CompileOutcome:
    spec: mujoco.MjSpec | None
    model: Any | None
    compile_error: str | None
    compiled_xml: str | None
    structure: dict[str, Any]
    diagnostics: list[dict[str, Any]]
    validation_status: str


class CompileFailed(InvalidMjcfPackage):
    code = "COMPILE_FAILED"
    http_status = 400

    def __init__(self, message: str, *, diagnostics: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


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
        unsupported = _validate_package(package)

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

            spec, compile_error, compiled_xml, compiled_model = _compile_archived_root(
                self._store,
                original_prefix=original_prefix,
                root_mjcf=package.root_mjcf,
            )
            structure = (
                extract_structure(spec, model=compiled_model)
                if spec is not None
                else _empty_structure()
            )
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
        outcome = self._compile_revision(
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
            overrides=list(revision.overrides),
            unsupported_xml_paths=[],
        )
        return ImportResult(
            model=robot,
            revision=revision,
            structure=outcome.structure,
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
        outcome = self._compile_revision(
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
            overrides=list(revision.overrides),
            unsupported_xml_paths=[],
        )
        if outcome.spec is None or outcome.compile_error is not None:
            scene = empty_scene()
        else:
            scene = extract_scene(
                outcome.spec, root_mjcf=root_mjcf, model=outcome.model
            )
        return SceneResult(
            model=robot,
            revision=revision,
            project_id=robot.project_id,
            original_prefix=original_prefix,
            scene=scene,
        )

    def build_blender_workspace(
        self, *, model_id: str, revision_id: str
    ) -> BlenderWorkspaceResult:
        """Build the Blender workspace ZIP for this revision's compiled model."""
        robot, revision, bundle, original_prefix, root_mjcf = self._load_revision_context(
            model_id=model_id, revision_id=revision_id
        )
        outcome = self._compile_revision(
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
            overrides=list(revision.overrides),
            unsupported_xml_paths=[],
        )
        return build_revision_workspace(
            model=robot,
            revision=revision,
            bundle=bundle,
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
            store=self._store,
            spec=outcome.spec,
            compiled_model=outcome.model,
            compiled_xml=outcome.compiled_xml,
            compile_error=outcome.compile_error,
        )

    def apply_geometry_patch(
        self,
        *,
        model_id: str,
        revision_id: str,
        spec_bytes: bytes,
        package_mesh_files: dict[str, bytes],
        dry_run: bool = False,
        created_by: CreatedBy = "gui",
    ) -> Any:
        """Apply a Blender replacement_spec + metric STL package (ORW-76)."""
        from orbit_backend.blender.patch import apply_revision_geometry_patch

        return apply_revision_geometry_patch(
            self,
            model_id=model_id,
            revision_id=revision_id,
            spec_bytes=spec_bytes,
            package_mesh_files=package_mesh_files,
            dry_run=dry_run,
            created_by=created_by,
        )

    def list_revisions(self, *, model_id: str) -> list[ModelRevision]:
        robot = Repository(self._session, RobotModel).get(model_id)
        if robot is None:
            raise LookupError(model_id)
        revisions = Repository(self._session, ModelRevision).find(model_id=model_id, limit=10_000)
        return sorted(revisions, key=lambda item: (-item.revision_number, item.id))

    def create_bundle_revision(
        self,
        *,
        model_id: str,
        parent_revision_id: str,
        package: MjcfPackage,
        overrides: list[ParameterOverride] | None = None,
        created_by: CreatedBy = "gui",
        require_latest_parent: bool = False,
    ) -> ImportResult:
        """Create a revision that carries its own source MJCF/asset bundle (ORW-74).

        The package is stored under ``revisions/<revision_id>/original/`` and never
        touches the robot model's base bundle. Parent overrides are inherited unless
        superseded by ``overrides``, mirroring override revisions.
        """
        robot, parent, _parent_bundle, _parent_prefix, _parent_root = self._load_revision_context(
            model_id=model_id, revision_id=parent_revision_id
        )

        def _assert_parent_still_latest() -> None:
            if not require_latest_parent:
                return
            latest = max(
                self.list_revisions(model_id=model_id),
                key=lambda item: (item.revision_number, item.id),
            )
            if latest.id != parent.id:
                raise StaleGeometryPatch(
                    f"revision {parent.id!r} is no longer the latest revision "
                    f"(current latest is {latest.id!r}, revision {latest.revision_number})"
                )

        _assert_parent_still_latest()
        package = load_directory(package.files, root_mjcf=package.root_mjcf)
        unsupported = _validate_package(package)
        cumulative = merge_overrides(list(parent.overrides), list(overrides or []))

        revision_id = new_id("mrev")
        original_prefix = f"{robot.project_id}/models/{model_id}/revisions/{revision_id}/original"
        written: list[StoredFile] = []
        written_paths: list[str] = []
        try:
            for rel, payload in sorted(package.files.items()):
                stored = self._store.write_bytes_atomic(f"{original_prefix}/{rel}", payload)
                written.append(stored)
                written_paths.append(stored.relative_path)
            root_rel = f"{original_prefix}/{package.root_mjcf}"
            root_stored = next(item for item in written if item.relative_path == root_rel)

            outcome = self._compile_revision(
                original_prefix=original_prefix,
                root_mjcf=package.root_mjcf,
                overrides=cumulative,
                unsupported_xml_paths=unsupported,
            )
            if outcome.compile_error is not None or outcome.model is None or outcome.compiled_xml is None:
                raise CompileFailed(
                    outcome.compile_error or "compile failed",
                    diagnostics=outcome.diagnostics,
                )
            for item in cumulative:
                expected = float(item.value)
                actual = read_compiled_value(outcome.model, item)
                if abs(actual - expected) > 1e-6:
                    raise CompileFailed(
                        f"compiled value mismatch for {item.target_type}.{item.attribute}: "
                        f"expected {expected}, got {actual}",
                        diagnostics=outcome.diagnostics,
                    )

            compiled_rel = f"{robot.project_id}/models/{model_id}/revisions/{revision_id}/compiled.xml"
            compiled_stored = self._store.write_bytes_atomic(
                compiled_rel, outcome.compiled_xml.encode("utf-8")
            )
            written.append(compiled_stored)
            written_paths.append(compiled_stored.relative_path)

            bundle_row = Artifact(
                kind="mjcf_bundle",
                relative_path=root_stored.relative_path,
                size_bytes=root_stored.size_bytes,
                sha256=root_stored.sha256,
                owner_type="model_revision",
                owner_id=revision_id,
            )
            Repository(self._session, Artifact).add(bundle_row)
            compiled_row = Artifact(
                kind="compiled_mjcf",
                relative_path=compiled_stored.relative_path,
                size_bytes=compiled_stored.size_bytes,
                sha256=compiled_stored.sha256,
                owner_type="model_revision",
                owner_id=revision_id,
            )
            Repository(self._session, Artifact).add(compiled_row)
            _assert_parent_still_latest()
            next_number = max(
                (item.revision_number for item in self.list_revisions(model_id=model_id)),
                default=0,
            ) + 1
            revision = ModelRevision(
                id=revision_id,
                model_id=model_id,
                revision_number=next_number,
                parent_revision_id=parent.id,
                overrides=cumulative,
                compiled_mjcf_artifact_id=compiled_row.id,
                source_bundle_artifact_id=bundle_row.id,
                validation_status=outcome.validation_status,  # type: ignore[arg-type]
                diagnostics=outcome.diagnostics,
                content_sha256=compiled_stored.sha256,
                created_by=created_by,
            )
            try:
                Repository(self._session, ModelRevision).add(revision)
            except IntegrityError as exc:
                if require_latest_parent:
                    raise StaleGeometryPatch(
                        f"concurrent revision creation made {parent.id!r} stale"
                    ) from exc
                raise
        except Exception:
            for path in written_paths:
                self._store.discard(path)
            raise

        return ImportResult(
            model=robot,
            revision=revision,
            structure=outcome.structure,
            files=written,
            root_mjcf_relative_path=root_stored.relative_path,
        )

    def create_override_revision(
        self,
        *,
        model_id: str,
        parent_revision_id: str,
        overrides: list[ParameterOverride],
        created_by: CreatedBy = "gui",
        dry_run: bool = False,
    ) -> ImportResult:
        robot, parent, bundle, original_prefix, root_mjcf = self._load_revision_context(
            model_id=model_id, revision_id=parent_revision_id
        )
        cumulative = merge_overrides(list(parent.overrides), overrides)
        outcome = self._compile_revision(
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
            overrides=cumulative,
            unsupported_xml_paths=[],
        )
        if outcome.compile_error is not None or outcome.model is None:
            raise CompileFailed(
                outcome.compile_error or "compile failed",
                diagnostics=outcome.diagnostics,
            )
        for item in cumulative:
            expected = float(item.value)
            actual = read_compiled_value(outcome.model, item)
            if abs(actual - expected) > 1e-6:
                raise CompileFailed(
                    f"compiled value mismatch for {item.target_type}.{item.attribute}: "
                    f"expected {expected}, got {actual}",
                    diagnostics=outcome.diagnostics,
                )

        override_diff = diff_overrides(list(parent.overrides), cumulative)

        if dry_run:
            preview = ModelRevision(
                id=parent.id,
                model_id=model_id,
                revision_number=parent.revision_number,
                parent_revision_id=parent.parent_revision_id,
                overrides=cumulative,
                compiled_mjcf_artifact_id=parent.compiled_mjcf_artifact_id,
                source_bundle_artifact_id=parent.source_bundle_artifact_id,
                validation_status=outcome.validation_status,  # type: ignore[arg-type]
                diagnostics=outcome.diagnostics,
                content_sha256=parent.content_sha256,
                created_by=created_by,
            )
            return ImportResult(
                model=robot,
                revision=preview,
                structure=outcome.structure,
                files=[
                    StoredFile(
                        relative_path=bundle.relative_path,
                        size_bytes=bundle.size_bytes,
                        sha256=bundle.sha256,
                    )
                ],
                root_mjcf_relative_path=bundle.relative_path,
                diff=override_diff,
            )

        revision_id = new_id("mrev")
        assert outcome.compiled_xml is not None
        compiled_rel = f"{robot.project_id}/models/{model_id}/revisions/{revision_id}/compiled.xml"
        compiled_stored = self._store.write_bytes_atomic(
            compiled_rel, outcome.compiled_xml.encode("utf-8")
        )
        marker_stored = None
        if parent.source_bundle_artifact_id is not None:
            marker_stored = _write_source_bundle_marker(
                self._store,
                project_id=robot.project_id,
                model_id=model_id,
                revision_id=revision_id,
                bundle=bundle,
                source_bundle_artifact_id=parent.source_bundle_artifact_id,
            )
        try:
            compiled_row = Artifact(
                kind="compiled_mjcf",
                relative_path=compiled_stored.relative_path,
                size_bytes=compiled_stored.size_bytes,
                sha256=compiled_stored.sha256,
                owner_type="model_revision",
                owner_id=revision_id,
            )
            Repository(self._session, Artifact).add(compiled_row)
            next_number = max((item.revision_number for item in self.list_revisions(model_id=model_id)), default=0) + 1
            revision = ModelRevision(
                id=revision_id,
                model_id=model_id,
                revision_number=next_number,
                parent_revision_id=parent.id,
                overrides=cumulative,
                compiled_mjcf_artifact_id=compiled_row.id,
                source_bundle_artifact_id=parent.source_bundle_artifact_id,
                validation_status=outcome.validation_status,  # type: ignore[arg-type]
                diagnostics=outcome.diagnostics,
                content_sha256=compiled_stored.sha256,
                created_by=created_by,
            )
            Repository(self._session, ModelRevision).add(revision)
        except Exception:
            self._store.discard(compiled_stored.relative_path)
            if marker_stored is not None:
                self._store.discard(marker_stored.relative_path)
            raise

        return ImportResult(
            model=robot,
            revision=revision,
            structure=outcome.structure,
            files=[
                StoredFile(
                    relative_path=bundle.relative_path,
                    size_bytes=bundle.size_bytes,
                    sha256=bundle.sha256,
                ),
                compiled_stored,
            ],
            root_mjcf_relative_path=bundle.relative_path,
            diff=override_diff,
        )

    def rollback_revision(
        self,
        *,
        model_id: str,
        current_revision_id: str,
        target_revision_id: str,
        created_by: CreatedBy = "gui",
    ) -> ImportResult:
        _robot, current, _bundle, _prefix, _root = self._load_revision_context(
            model_id=model_id, revision_id=current_revision_id
        )
        _robot2, target, _b2, _p2, _r2 = self._load_revision_context(
            model_id=model_id, revision_id=target_revision_id
        )
        return self._create_absolute_override_revision(
            model_id=model_id,
            parent_revision_id=current.id,
            source_revision_id=target.id,
            absolute_overrides=list(target.overrides),
            created_by=created_by,
        )

    def diff_revisions(
        self, *, model_id: str, from_revision_id: str, to_revision_id: str
    ) -> dict[str, list[dict[str, Any]]]:
        _r1, left, *_rest1 = self._load_revision_context(model_id=model_id, revision_id=from_revision_id)
        _r2, right, *_rest2 = self._load_revision_context(model_id=model_id, revision_id=to_revision_id)
        return diff_overrides(list(left.overrides), list(right.overrides))

    def validate_revision(
        self,
        *,
        model_id: str,
        revision_id: str,
        backend_id: str = "mujoco_cpu",
    ) -> dict[str, Any]:
        """Compile and diagnose a model revision against the requested simulation backend."""
        _robot, revision, _bundle, original_prefix, root_mjcf = self._load_revision_context(
            model_id=model_id, revision_id=revision_id
        )
        outcome = self._compile_revision(
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
            overrides=list(revision.overrides),
            unsupported_xml_paths=[],
        )
        diagnostics = list(outcome.diagnostics)
        status = outcome.validation_status
        if outcome.compile_error is not None:
            status = "invalid"
        return {
            "model_id": model_id,
            "revision_id": revision_id,
            "backend_id": backend_id,
            "validation_status": status,
            "diagnostics": diagnostics,
            "structure": outcome.structure,
        }

    def _create_absolute_override_revision(
        self,
        *,
        model_id: str,
        parent_revision_id: str,
        source_revision_id: str | None = None,
        absolute_overrides: list[ParameterOverride],
        created_by: CreatedBy,
    ) -> ImportResult:
        robot, parent, bundle, original_prefix, root_mjcf = self._load_revision_context(
            model_id=model_id, revision_id=parent_revision_id
        )
        source_bundle_artifact_id = parent.source_bundle_artifact_id
        if source_revision_id is not None and source_revision_id != parent_revision_id:
            _robot2, source, bundle, original_prefix, root_mjcf = self._load_revision_context(
                model_id=model_id, revision_id=source_revision_id
            )
            source_bundle_artifact_id = source.source_bundle_artifact_id
        outcome = self._compile_revision(
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
            overrides=absolute_overrides,
            unsupported_xml_paths=[],
        )
        if outcome.compile_error is not None or outcome.model is None:
            raise CompileFailed(
                outcome.compile_error or "compile failed",
                diagnostics=outcome.diagnostics,
            )
        revision_id = new_id("mrev")
        assert outcome.compiled_xml is not None
        compiled_rel = f"{robot.project_id}/models/{model_id}/revisions/{revision_id}/compiled.xml"
        compiled_stored = self._store.write_bytes_atomic(
            compiled_rel, outcome.compiled_xml.encode("utf-8")
        )
        marker_stored = None
        if source_bundle_artifact_id is not None:
            marker_stored = _write_source_bundle_marker(
                self._store,
                project_id=robot.project_id,
                model_id=model_id,
                revision_id=revision_id,
                bundle=bundle,
                source_bundle_artifact_id=source_bundle_artifact_id,
            )
        try:
            compiled_row = Artifact(
                kind="compiled_mjcf",
                relative_path=compiled_stored.relative_path,
                size_bytes=compiled_stored.size_bytes,
                sha256=compiled_stored.sha256,
                owner_type="model_revision",
                owner_id=revision_id,
            )
            Repository(self._session, Artifact).add(compiled_row)
            next_number = max((item.revision_number for item in self.list_revisions(model_id=model_id)), default=0) + 1
            revision = ModelRevision(
                id=revision_id,
                model_id=model_id,
                revision_number=next_number,
                parent_revision_id=parent.id,
                overrides=absolute_overrides,
                compiled_mjcf_artifact_id=compiled_row.id,
                source_bundle_artifact_id=source_bundle_artifact_id,
                validation_status=outcome.validation_status,  # type: ignore[arg-type]
                diagnostics=outcome.diagnostics,
                content_sha256=compiled_stored.sha256,
                created_by=created_by,
            )
            Repository(self._session, ModelRevision).add(revision)
        except Exception:
            self._store.discard(compiled_stored.relative_path)
            if marker_stored is not None:
                self._store.discard(marker_stored.relative_path)
            raise
        return ImportResult(
            model=robot,
            revision=revision,
            structure=outcome.structure,
            files=[
                StoredFile(
                    relative_path=bundle.relative_path,
                    size_bytes=bundle.size_bytes,
                    sha256=bundle.sha256,
                ),
                compiled_stored,
            ],
            root_mjcf_relative_path=bundle.relative_path,
        )

    def compile_for_simulation(self, *, model_id: str, revision_id: str) -> Any:
        """Compile this revision on CPU for an interactive physics session.

        Reuses ``_compile_revision`` and does not write artifacts or structure.
        """
        _robot, revision, _bundle, original_prefix, root_mjcf = self._load_revision_context(
            model_id=model_id, revision_id=revision_id
        )
        outcome = self._compile_revision(
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
            overrides=list(revision.overrides),
            unsupported_xml_paths=[],
        )
        if outcome.compile_error is not None or outcome.model is None:
            raise CompileFailed(
                outcome.compile_error or "compile failed",
                diagnostics=outcome.diagnostics,
            )
        return outcome.model

    def _compile_revision(
        self,
        *,
        original_prefix: str,
        root_mjcf: str,
        overrides: list[ParameterOverride],
        unsupported_xml_paths: list[str],
    ) -> CompileOutcome:
        spec, compile_error, compiled_xml, compiled_model = _compile_archived_root(
            self._store,
            original_prefix=original_prefix,
            root_mjcf=root_mjcf,
            overrides=overrides,
        )
        structure = (
            extract_structure(spec, model=compiled_model)
            if spec is not None
            else _empty_structure()
        )
        diag_objs = build_diagnostics(
            spec, unsupported_xml_paths=unsupported_xml_paths, compile_error=compile_error
        )
        return CompileOutcome(
            spec=spec,
            model=compiled_model,
            compile_error=compile_error,
            compiled_xml=compiled_xml,
            structure=structure,
            diagnostics=[item.as_dict() for item in diag_objs],
            validation_status=validation_status_for(diag_objs),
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
        bundle = resolve_source_bundle(self._session, robot, revision)
        if bundle is None:
            if robot.base_asset_bundle_id is None:
                raise InvalidMjcfPackage("model has no base MJCF artifact")
            raise InvalidMjcfPackage("base MJCF artifact is missing")
        original_prefix, root_mjcf = _split_original_root(bundle.relative_path)
        return robot, revision, bundle, original_prefix, root_mjcf


def _write_source_bundle_marker(
    store: ArtifactStore,
    *,
    project_id: str,
    model_id: str,
    revision_id: str,
    bundle: Artifact,
    source_bundle_artifact_id: str,
) -> StoredFile:
    """Record that ``revision_id`` inherits another revision's source bundle.

    The engine reads this marker to refuse silently resolving the model base original/
    when a spec omits ``model_assets_dir``.
    """
    marker_rel = (
        f"{project_id}/models/{model_id}/revisions/{revision_id}/{SOURCE_BUNDLE_MARKER}"
    )
    payload = {
        "source_bundle_artifact_id": source_bundle_artifact_id,
        "bundle_relative_path": bundle.relative_path,
    }
    return store.write_bytes_atomic(
        marker_rel,
        (json.dumps(payload, indent=2, ensure_ascii=True) + "\n").encode("utf-8"),
    )


def resolve_source_bundle(
    session: Session, robot: RobotModel, revision: ModelRevision
) -> Artifact | None:
    """Return the asset bundle artifact a revision compiles from (ORW-74)."""
    bundle_id = revision.source_bundle_artifact_id or robot.base_asset_bundle_id
    if bundle_id is None:
        return None
    bundle = Repository(session, Artifact).get(bundle_id)
    if bundle is None and revision.source_bundle_artifact_id is not None:
        raise InvalidMjcfPackage(f"revision source bundle artifact is missing: {bundle_id}")
    return bundle


def revision_assets_dir(
    store: ArtifactStore, session: Session, robot: RobotModel, revision: ModelRevision
) -> Path | None:
    """Directory holding external meshes/textures for a revision's source bundle.

    A revision with ``source_bundle_artifact_id`` must resolve to its own (possibly
    inherited) bundle directory; a missing bundle raises instead of silently falling
    back to the robot model's base ``original/`` directory.
    """
    bundle = resolve_source_bundle(session, robot, revision)
    if bundle is None:
        return None
    bundle_path = store.resolve(bundle.relative_path)
    if revision.source_bundle_artifact_id is not None:
        if not bundle_path.is_file() or not bundle_path.parent.is_dir():
            raise InvalidMjcfPackage(f"revision source bundle is missing: {bundle.relative_path}")
    return bundle_path.parent if bundle_path.parent.is_dir() else None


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
    overrides: list[ParameterOverride] | None = None,
) -> tuple[mujoco.MjSpec | None, str | None, str | None, Any | None]:
    """Materialize original/, apply overrides, and compile. Never writes under original/."""
    root_dir = store.resolve(original_prefix)
    if not root_dir.is_dir():
        return None, f"original archive missing: {original_prefix}", None, None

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
            return None, f"root MJCF missing after archive: {root_mjcf}", None, None
        tmp_prefix = str(tmp_root.resolve())
        try:
            spec = mujoco.MjSpec.from_file(str(mjcf_path))
        except Exception as exc:  # noqa: BLE001 - MuJoCo raises varied native errors
            return None, _sanitize_temp_path(str(exc), tmp_prefix), None, None
        try:
            if overrides:
                apply_overrides(spec, overrides)
        except OverrideError:
            raise
        try:
            model = spec.compile()
            canonical_xml = canonicalize_compiled_xml(
                spec.to_xml(),
                modelfiledir=str(getattr(spec, "modelfiledir", "") or tmp_prefix),
                root_mjcf=root_mjcf,
            )
            return spec, None, canonical_xml, model
        except Exception as exc:  # noqa: BLE001
            return spec, _sanitize_temp_path(str(exc), tmp_prefix), None, None


def _sanitize_temp_path(message: str, tmp_prefix: str) -> str:
    prefix = tmp_prefix.rstrip("/")
    if not prefix:
        return message
    return message.replace(prefix + "/", "").replace(prefix, "")


def _split_original_root(bundle_relative_path: str) -> tuple[str, str]:
    parts = PurePosixPath(bundle_relative_path).parts
    try:
        idx = parts.index("original")
    except ValueError:
        path = PurePosixPath(bundle_relative_path)
        if len(path.parts) < 2:
            raise InvalidMjcfPackage(
                f"bundle path must include a root directory: {bundle_relative_path}"
            ) from None
        return path.parent.as_posix(), path.name
    original_prefix = PurePosixPath(*parts[: idx + 1]).as_posix()
    root_mjcf = PurePosixPath(*parts[idx + 1 :]).as_posix()
    return original_prefix, root_mjcf


def _validate_package(package: MjcfPackage) -> list[str]:
    for path, payload in package.files.items():
        if path.lower().endswith(".xml"):
            parse_mjcf_xml(payload, path=path)
    assert_package_paths_contained(package.files, root_mjcf=package.root_mjcf)
    return collect_unsupported_features(package.files)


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
