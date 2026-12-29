"""Deterministic packager for the ORBIT Blender add-on (PET-188).

Builds two self-contained installable ZIP archives from the thin bpy layer in
``addon_src/`` and the vendored pure ``tools/orbit_blender`` modules
(``__init__``, ``errors``, ``manifest``, ``paths``, ``profile``, ``workspace``,
``patch`` and ``addon``; ``mjcf`` is deliberately excluded because Blender has
no MuJoCo):

* Blender 4.2+ Extension (``blender_manifest.toml`` at the ZIP root)
* Blender 3.6-4.1 Legacy Add-on (``orbit_blender_workspace/`` package folder)

Pure standard library; used by the backend ``GET /api/v1/blender-addon`` route.
"""

from __future__ import annotations

import ast
import io
import sys
import zipfile
import zlib
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parents[1]
if (_TOOLS_DIR / "orbit_blender").is_dir() and str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from orbit_blender import addon as addon_core  # noqa: E402

ADDON_SRC_DIR = Path(__file__).resolve().parent / "addon_src"
ORBIT_BLENDER_DIR = _TOOLS_DIR / "orbit_blender"

ADDON_SRC_FILES = ("bpy_scene.py", "orbit_addon.py")
VENDORED_FILES = (
    "__init__.py",
    "errors.py",
    "manifest.py",
    "paths.py",
    "profile.py",
    "workspace.py",
    "patch.py",
    "addon.py",
)
ZIP_FLAVORS = ("extension", "legacy")
_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


def validate_python_source(source: str, filename: str) -> None:
    """Verify Python 3.10 AST syntax (Blender 3.6) and reject PEP 701 f-strings."""
    tree = ast.parse(source, filename=filename, feature_version=(3, 10))
    for node in ast.walk(tree):
        if isinstance(node, ast.FormattedValue):
            segment = ast.get_source_segment(source, node) or ""
            if "\\" in segment:
                raise SyntaxError(
                    f"{filename}:{node.lineno}: Python 3.10/3.11-incompatible "
                    f"backslash inside f-string expression: {segment!r}"
                )


def render_extension_init() -> str:
    return (
        '"""Blender 4.2+ Extension entrypoint for Orbit Blender Workspace."""\n'
        "\n"
        "if \"orbit_addon\" in locals():\n"
        "    import importlib\n"
        "\n"
        "    importlib.reload(orbit_addon)\n"
        "else:\n"
        "    from . import orbit_addon\n"
        "\n"
        "\n"
        "def register():\n"
        "    orbit_addon.register()\n"
        "\n"
        "\n"
        "def unregister():\n"
        "    orbit_addon.unregister()\n"
    )


def render_legacy_init() -> str:
    return (
        '"""Blender 3.6-4.1 Legacy Add-on entrypoint for Orbit Blender Workspace."""\n'
        "\n"
        "bl_info = {\n"
        f'    "name": "{addon_core.ADDON_NAME}",\n'
        f'    "author": "{addon_core.ADDON_MAINTAINER}",\n'
        f'    "version": {addon_core.ADDON_VERSION_TUPLE!r},\n'
        f'    "blender": {addon_core.ADDON_BLENDER_MIN_LEGACY!r},\n'
        '    "location": "View3D > Sidebar (N) > Orbit",\n'
        f'    "description": "{addon_core.ADDON_TAGLINE}",\n'
        '    "category": "Import-Export",\n'
        "}\n"
        "\n"
        "if \"orbit_addon\" in locals():\n"
        "    import importlib\n"
        "\n"
        "    importlib.reload(orbit_addon)\n"
        "else:\n"
        "    from . import orbit_addon\n"
        "\n"
        "\n"
        "def register():\n"
        "    orbit_addon.register()\n"
        "\n"
        "\n"
        "def unregister():\n"
        "    orbit_addon.unregister()\n"
    )


def render_blender_manifest_toml() -> str:
    return (
        'schema_version = "1.0.0"\n'
        "\n"
        f'id = "{addon_core.ADDON_ID}"\n'
        f'version = "{addon_core.ADDON_VERSION}"\n'
        f'name = "{addon_core.ADDON_NAME}"\n'
        f'tagline = "{addon_core.ADDON_TAGLINE}"\n'
        f'maintainer = "{addon_core.ADDON_MAINTAINER}"\n'
        'type = "add-on"\n'
        "\n"
        f'blender_version_min = "{addon_core.ADDON_BLENDER_MIN_EXTENSION}"\n'
        "\n"
        "license = [\n"
        '  "SPDX:MIT",\n'
        "]\n"
        "\n"
        'tags = ["Import-Export", "3D View", "Mesh"]\n'
        "\n"
        "[permissions]\n"
        'files = "Read workspace ZIPs and write patch ZIPs selected by the user"\n'
    )


def _source_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _package_members() -> dict[str, bytes]:
    """Package-root relative files (excluding the flavor-specific ``__init__``)."""
    members: dict[str, bytes] = {}
    for name in ADDON_SRC_FILES:
        path = ADDON_SRC_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"missing add-on source file: {path}")
        text = _source_text(path)
        validate_python_source(text, name)
        members[name] = text.encode("utf-8")
    for name in VENDORED_FILES:
        path = ORBIT_BLENDER_DIR / name
        if not path.is_file():
            raise FileNotFoundError(f"missing vendored orbit_blender module: {path}")
        text = _source_text(path)
        validate_python_source(text, f"orbit_blender/{name}")
        members[f"orbit_blender/{name}"] = text.encode("utf-8")
    return members


def _compression_ratio_within_limit(payload: bytes) -> bool:
    if not payload:
        return True
    compressor = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15)
    compressed = compressor.compress(payload) + compressor.flush()
    if not compressed:
        return False
    return len(payload) / len(compressed) <= 50


def _encode_zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(members):
            payload = members[path]
            info = zipfile.ZipInfo(path, date_time=_ZIP_TIMESTAMP)
            info.compress_type = (
                zipfile.ZIP_DEFLATED
                if _compression_ratio_within_limit(payload)
                else zipfile.ZIP_STORED
            )
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload)
    return buffer.getvalue()


def build_addon_zip(variant: str = "extension") -> bytes:
    """Build one deterministic add-on ZIP (``extension`` or ``legacy``)."""
    if variant not in ZIP_FLAVORS:
        raise ValueError(f"unknown add-on flavor: {variant!r}")
    members = _package_members()
    if variant == "extension":
        init_text = render_extension_init()
        validate_python_source(init_text, "__init__.py (extension)")
        members["__init__.py"] = init_text.encode("utf-8")
        members["blender_manifest.toml"] = render_blender_manifest_toml().encode("utf-8")
        return _encode_zip(members)
    init_text = render_legacy_init()
    validate_python_source(init_text, "__init__.py (legacy)")
    prefix = f"{addon_core.ADDON_ID}/"
    legacy_members = {f"{prefix}{path}": payload for path, payload in members.items()}
    legacy_members[f"{prefix}__init__.py"] = init_text.encode("utf-8")
    return _encode_zip(legacy_members)


def build_addon_packages() -> dict[str, bytes]:
    """Build both the 4.2+ Extension and 3.6-4.1 Legacy add-on ZIPs."""
    return {variant: build_addon_zip(variant) for variant in ZIP_FLAVORS}


def addon_filename(variant: str = "extension") -> str:
    if variant == "extension":
        return addon_core.EXTENSION_ZIP_NAME
    if variant == "legacy":
        return addon_core.LEGACY_ZIP_NAME
    raise ValueError(f"unknown add-on flavor: {variant!r}")
