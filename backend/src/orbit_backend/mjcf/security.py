"""XXE-safe MJCF XML checks and asset path containment inside a package."""

from __future__ import annotations

from pathlib import PurePosixPath
from xml.etree.ElementTree import Element

from defusedxml.ElementTree import ParseError, fromstring
from defusedxml.common import DTDForbidden, EntitiesForbidden, ExternalReferenceForbidden

from orbit_backend.mjcf.errors import InvalidMjcfPackage, XxeRejected
from orbit_backend.storage.errors import InvalidArtifactPath
from orbit_backend.storage.paths import validate_relative_path

_ASSET_TAGS = frozenset({"include", "mesh", "texture", "hfield"})
_UNSUPPORTED_TAGS = frozenset({"flexcomp", "fluid"})


def parse_mjcf_xml(data: bytes, *, path: str) -> Element:
    """Parse MJCF bytes with external entities / DTD disabled."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidMjcfPackage(f"MJCF is not valid UTF-8: {path}") from exc
    try:
        return fromstring(text)
    except (EntitiesForbidden, ExternalReferenceForbidden, DTDForbidden) as exc:
        raise XxeRejected(f"external XML entities or DTD are not allowed: {path}") from exc
    except ParseError as exc:
        raise InvalidMjcfPackage(f"malformed MJCF XML: {path}: {exc}") from exc


def collect_unsupported_features(files: dict[str, bytes]) -> list[str]:
    """Return package-relative XML paths that contain flexcomp/fluid elements."""
    hits: list[str] = []
    for path, data in files.items():
        if not path.lower().endswith(".xml"):
            continue
        root = parse_mjcf_xml(data, path=path)
        for element in root.iter():
            tag = _local_name(element.tag).lower()
            if tag in _UNSUPPORTED_TAGS:
                hits.append(path)
                break
    return hits


def assert_package_paths_contained(files: dict[str, bytes], *, root_mjcf: str) -> None:
    """Ensure every include/mesh/texture reference resolves inside the package map."""
    package_root = PurePosixPath(".")
    main_dir = PurePosixPath(root_mjcf).parent
    for path, data in files.items():
        if not path.lower().endswith(".xml"):
            continue
        root = parse_mjcf_xml(data, path=path)
        base_dir = PurePosixPath(path).parent
        for element in root.iter():
            tag = _local_name(element.tag).lower()
            if tag not in _ASSET_TAGS:
                continue
            attr = "file" if tag != "include" else "file"
            ref = element.attrib.get(attr) or element.attrib.get("href")
            if not ref:
                if tag == "include":
                    raise InvalidMjcfPackage(f"<include> missing file attribute in {path}")
                continue
            if tag == "include":
                # MuJoCo resolves nested includes relative to the main model
                # directory first, then relative to the including file.
                candidates: list[PurePosixPath] = []
                errors: list[Exception] = []
                for candidate_dir in (main_dir, base_dir):
                    try:
                        candidates.append(
                            _resolve_within_package(candidate_dir, ref, package_root=package_root)
                        )
                    except InvalidArtifactPath as exc:
                        errors.append(exc)
                match = next(
                    (item for item in candidates if item.as_posix() in files), None
                )
                if match is None:
                    if not candidates and errors:
                        raise errors[0]
                    target = candidates[0] if candidates else PurePosixPath(ref)
                    raise InvalidMjcfPackage(
                        f"<include> target missing from package: {target.as_posix()}"
                    )
                continue
            resolved = _resolve_within_package(base_dir, ref, package_root=package_root)
            if resolved.as_posix() not in files:
                # Mesh/texture may be missing until compile; still require path to stay in-package.
                # Missing file is left to MuJoCo compile diagnostics.
                pass


def _resolve_within_package(
    base_dir: PurePosixPath,
    ref: str,
    *,
    package_root: PurePosixPath,
) -> PurePosixPath:
    raw = ref.replace("\\", "/")
    if raw.startswith("/") or PurePosixPath(raw).is_absolute() or raw.startswith("file:"):
        raise InvalidArtifactPath(f"absolute asset path is not allowed: {ref}")
    candidate = (base_dir / raw) if str(base_dir) != "." else PurePosixPath(raw)
    parts: list[str] = []
    for part in candidate.parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                raise InvalidArtifactPath(f"asset path escapes package root: {ref}")
            parts.pop()
            continue
        parts.append(part)
    if not parts:
        raise InvalidArtifactPath(f"empty asset path is not allowed: {ref}")
    try:
        return validate_relative_path("/".join(parts))
    except InvalidArtifactPath as exc:
        raise InvalidArtifactPath(f"invalid asset path: {ref}") from exc


def _local_name(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag
