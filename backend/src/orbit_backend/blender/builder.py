"""Assemble Blender workspace ZIPs for a model revision (ORW-75 / PET-186).

Bridges the backend artifact store and the shared ``tools/orbit_blender`` core.
Assets and the optional profile are always read from the revision's own source
bundle (falling back to the model base bundle only when the revision does not
carry one, per ORW-74).
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

_TOOLS_DIR = Path(__file__).resolve().parents[4] / "tools"
if (_TOOLS_DIR / "orbit_blender").is_dir() and str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from orbit_blender import manifest as manifest_schema  # noqa: E402
from orbit_blender import profile as profile_schema  # noqa: E402
from orbit_blender import workspace as workspace_schema  # noqa: E402
from orbit_blender.errors import OrbitBlenderError  # noqa: E402
from orbit_blender.mjcf import build_scene_manifest  # noqa: E402
from orbit_blender.paths import canonicalize_compiled_xml  # noqa: E402

from orbit_backend.domain import Artifact, ModelRevision, RobotModel  # noqa: E402
from orbit_backend.mjcf.errors import (  # noqa: E402
    InvalidRobotProfile,
    WorkspaceUnavailable,
)
from orbit_backend.storage.artifacts import ArtifactStore  # noqa: E402


_TEMP_PATH_PATTERN = re.compile(r"/[^\s\"'<>]*orbit-mjcf-[A-Za-z0-9_-]+/?")


def _sanitize_message(message: str) -> str:
    """Never leak backend temp extraction paths in API error messages."""
    return _TEMP_PATH_PATTERN.sub("", message)


@dataclass(frozen=True)
class BlenderWorkspaceResult:
    model: RobotModel
    revision: ModelRevision
    filename: str
    archive: bytes
    manifest: dict[str, Any]
    workspace: dict[str, Any]


def build_revision_workspace(
    *,
    model: RobotModel,
    revision: ModelRevision,
    bundle: Artifact,
    original_prefix: str,
    root_mjcf: str,
    store: ArtifactStore,
    spec: Any | None,
    compiled_model: Any | None,
    compiled_xml: str | None,
    compile_error: str | None,
) -> BlenderWorkspaceResult:
    """Build the deterministic workspace ZIP for a compiled revision."""
    if (
        compile_error is not None
        or spec is None
        or compiled_model is None
        or compiled_xml is None
    ):
        raise WorkspaceUnavailable(
            _sanitize_message(
                "revision cannot be exported to a Blender workspace: "
                f"{compile_error or 'revision did not compile'}"
            )
        )

    files = _collect_bundle_files(store, original_prefix)
    source_hashes = {
        path: hashlib.sha256(payload).hexdigest()
        for path, payload in sorted(files.items())
    }
    if root_mjcf not in source_hashes:
        raise WorkspaceUnavailable(
            f"root MJCF {root_mjcf!r} is missing from the revision's source bundle"
        )

    profile_rel = (PurePosixPath(root_mjcf).parent / profile_schema.PROFILE_FILENAME).as_posix()
    if profile_rel.startswith("./"):
        profile_rel = profile_rel[2:]
    profile_bytes: bytes | None = None
    profile_ref: dict[str, str] | None = None
    if profile_rel in files:
        profile_bytes = files[profile_rel]
        try:
            profile_schema.load_profile(profile_bytes, available_files=set(files))
        except OrbitBlenderError as exc:
            raise InvalidRobotProfile(_sanitize_message(f"{profile_rel}: {exc}")) from exc
        profile_ref = {
            "path": manifest_schema.PROFILE_WORKSPACE_PATH,
            "source_path": profile_rel,
            "sha256": source_hashes[profile_rel],
        }

    canonical_xml = canonicalize_compiled_xml(
        compiled_xml,
        modelfiledir=str(getattr(spec, "modelfiledir", "") or ""),
        root_mjcf=root_mjcf,
    )
    compiled_sha256 = hashlib.sha256(canonical_xml.encode("utf-8")).hexdigest()
    source = {
        "project_id": model.project_id,
        "model_id": model.id,
        "model_name": model.name,
        "revision_id": revision.id,
        "revision_number": revision.revision_number,
        "parent_revision_id": revision.parent_revision_id,
        "content_sha256": revision.content_sha256,
        "compiled_mjcf_sha256": compiled_sha256,
        "source_bundle_artifact_id": revision.source_bundle_artifact_id,
        "source_bundle_sha256": bundle.sha256,
        "root_mjcf": root_mjcf,
        "root_mjcf_sha256": source_hashes[root_mjcf],
        "profile": profile_ref,
        "source_hashes": source_hashes,
    }
    try:
        manifest = build_scene_manifest(
            spec, compiled_model, source=source, root_mjcf=root_mjcf
        )
        archive, workspace_doc = workspace_schema.build_workspace_zip(
            manifest=manifest, source_files=files, profile_bytes=profile_bytes
        )
    except OrbitBlenderError as exc:
        raise WorkspaceUnavailable(_sanitize_message(str(exc))) from exc

    return BlenderWorkspaceResult(
        model=model,
        revision=revision,
        filename=f"blender-workspace-{model.id}-{revision.id}.zip",
        archive=archive,
        manifest=manifest,
        workspace=workspace_doc,
    )


def _collect_bundle_files(store: ArtifactStore, original_prefix: str) -> dict[str, bytes]:
    root = store.resolve(original_prefix)
    if not root.is_dir():
        raise WorkspaceUnavailable(f"source bundle directory is missing: {original_prefix}")
    files: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        files[rel] = path.read_bytes()
    if not files:
        raise WorkspaceUnavailable(f"source bundle directory is empty: {original_prefix}")
    return files
