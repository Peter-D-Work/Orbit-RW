"""Packaging and download-endpoint tests for the Blender add-on (PET-188)."""

from __future__ import annotations

import ast
import io
import subprocess
import sys
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from blender_addon import packaging

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


def _zip_members(payload: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return {info.filename: archive.read(info) for info in archive.infolist()}


def test_extension_zip_layout_manifest_and_vendored_pure_modules() -> None:
    payload = packaging.build_addon_zip("extension")
    assert payload == packaging.build_addon_zip("extension")
    members = _zip_members(payload)
    assert sorted(members) == [
        "__init__.py",
        "blender_manifest.toml",
        "bpy_scene.py",
        "orbit_addon.py",
        "orbit_blender/__init__.py",
        "orbit_blender/addon.py",
        "orbit_blender/errors.py",
        "orbit_blender/manifest.py",
        "orbit_blender/patch.py",
        "orbit_blender/paths.py",
        "orbit_blender/profile.py",
        "orbit_blender/workspace.py",
    ]
    assert "orbit_blender/mjcf.py" not in members
    manifest_text = members["blender_manifest.toml"].decode("utf-8")
    assert 'schema_version = "1.0.0"' in manifest_text
    assert 'id = "orbit_blender_workspace"' in manifest_text
    assert 'type = "add-on"' in manifest_text
    assert 'blender_version_min = "4.2.0"' in manifest_text
    assert 'license = [' in manifest_text
    assert "SPDX:MIT" in manifest_text
    # Vendored pure modules are byte-identical to tools/orbit_blender sources.
    for name in packaging.VENDORED_FILES:
        assert members[f"orbit_blender/{name}"] == (TOOLS_DIR / "orbit_blender" / name).read_bytes()
    for name in packaging.ADDON_SRC_FILES:
        assert members[name] == (TOOLS_DIR / "blender_addon" / "addon_src" / name).read_bytes()


def test_legacy_zip_layout_and_python310_compatibility() -> None:
    payload = packaging.build_addon_zip("legacy")
    assert payload == packaging.build_addon_zip("legacy")
    members = _zip_members(payload)
    prefix = "orbit_blender_workspace/"
    assert f"{prefix}__init__.py" in members
    assert f"{prefix}orbit_addon.py" in members
    assert f"{prefix}bpy_scene.py" in members
    assert f"{prefix}orbit_blender/addon.py" in members
    assert f"{prefix}orbit_blender/mjcf.py" not in members
    init_text = members[f"{prefix}__init__.py"].decode("utf-8")
    assert "bl_info" in init_text
    assert 'blender": (3, 6, 0)' in init_text
    assert "def register():" in init_text and "def unregister():" in init_text
    for name, data in members.items():
        if name.endswith(".py"):
            ast.parse(data.decode("utf-8"), filename=name, feature_version=(3, 10))


def test_packages_only_contain_python_toml_and_vendored_modules() -> None:
    for variant in packaging.ZIP_FLAVORS:
        members = _zip_members(packaging.build_addon_zip(variant))
        for name in members:
            assert name.endswith((".py", ".toml")), name
            assert not name.lower().endswith((".stl", ".obj", ".dae", ".png", ".jpg"))


def test_vendored_pure_modules_import_standalone_from_package(tmp_path: Path) -> None:
    legacy_root = tmp_path / "legacy"
    with zipfile.ZipFile(io.BytesIO(packaging.build_addon_zip("legacy"))) as archive:
        archive.extractall(legacy_root)
    vendored_parent = legacy_root / "orbit_blender_workspace"
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(vendored_parent)!r}); "
        "from orbit_blender import addon, patch, workspace; "
        "assert addon.ADDON_ID == 'orbit_blender_workspace'; "
        "assert 'bpy' not in sys.modules and 'mujoco' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True, capture_output=True, text=True)


def _write_fake_bpy_modules(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "bpy.py").write_text(
        "class _Scene:\n"
        "    pass\n"
        "\n"
        "class _Base:\n"
        "    def report(self, *args, **kwargs):\n"
        "        pass\n"
        "\n"
        "class _Types:\n"
        "    Operator = _Base\n"
        "    Panel = _Base\n"
        "    Scene = _Scene\n"
        "\n"
        "types = _Types()\n"
        "\n"
        "class _Props:\n"
        "    @staticmethod\n"
        "    def StringProperty(**kwargs):\n"
        "        return kwargs\n"
        "    @staticmethod\n"
        "    def BoolProperty(**kwargs):\n"
        "        return kwargs\n"
        "\n"
        "props = _Props()\n"
        "\n"
        "class _Utils:\n"
        "    registered = []\n"
        "    @classmethod\n"
        "    def register_class(cls, value):\n"
        "        cls.registered.append(value)\n"
        "    @classmethod\n"
        "    def unregister_class(cls, value):\n"
        "        cls.registered.remove(value)\n"
        "\n"
        "utils = _Utils()\n"
        "\n"
        "class _Path:\n"
        "    @staticmethod\n"
        "    def abspath(value):\n"
        "        return value\n"
        "\n"
        "path = _Path()\n"
        "\n"
        "class _Text:\n"
        "    def __init__(self, name):\n"
        "        self.name = name\n"
        "        self._value = ''\n"
        "        self.use_fake_user = False\n"
        "    def write(self, value):\n"
        "        self._value += value\n"
        "    def clear(self):\n"
        "        self._value = ''\n"
        "    def as_string(self):\n"
        "        return self._value\n"
        "\n"
        "class _Texts(dict):\n"
        "    def new(self, name):\n"
        "        item = _Text(name)\n"
        "        self[name] = item\n"
        "        return item\n"
        "    def remove(self, item):\n"
        "        self.pop(item.name, None)\n"
        "\n"
        "class _Data:\n"
        "    def __init__(self):\n"
        "        self.texts = _Texts()\n"
        "\n"
        "data = _Data()\n"
        "current_context = None\n"
        "\n"
        "class _ObjectOps:\n"
        "    @staticmethod\n"
        "    def mode_set(mode='OBJECT'):\n"
        "        if current_context is not None:\n"
        "            current_context.mode = mode\n"
        "\n"
        "class _Ops:\n"
        "    object = _ObjectOps()\n"
        "\n"
        "ops = _Ops()\n",
        encoding="utf-8",
    )
    (root / "mathutils.py").write_text(
        "class Vector(tuple):\n"
        "    pass\n"
        "\n"
        "class Matrix:\n"
        "    @staticmethod\n"
        "    def Identity(size):\n"
        "        return Matrix()\n"
        "    def inverted(self):\n"
        "        return self\n"
        "    def __matmul__(self, other):\n"
        "        return other\n",
        encoding="utf-8",
    )


def test_packaged_addon_imports_and_registers_with_stub_bpy(tmp_path: Path) -> None:
    fake_root = tmp_path / "fake"
    _write_fake_bpy_modules(fake_root)
    for variant in packaging.ZIP_FLAVORS:
        target_parent = tmp_path / variant
        target_parent.mkdir(parents=True)
        target = target_parent / "orbit_blender_workspace"
        with zipfile.ZipFile(io.BytesIO(packaging.build_addon_zip(variant))) as archive:
            if variant == "extension":
                target.mkdir(parents=True)
                archive.extractall(target)
            else:
                archive.extractall(target_parent)
        code = "\n".join(
            [
                "import sys",
                f"sys.path[:0] = [{str(fake_root)!r}, {str(target_parent)!r}]",
                "import orbit_blender_workspace as pkg",
                "pkg.register()",
                "import bpy",
                "assert len(bpy.utils.registered) == 3",
                "assert hasattr(bpy.types.Scene, 'orbit_workspace_path')",
                "assert hasattr(bpy.types.Scene, 'orbit_patch_path')",
                "assert hasattr(bpy.types.Scene, 'orbit_allow_shared_mesh_replace')",
                "assert hasattr(bpy.types.Scene, 'orbit_allow_all_users')",
                "pkg.unregister()",
                "assert not hasattr(bpy.types.Scene, 'orbit_workspace_path')",
                "assert not hasattr(bpy.types.Scene, 'orbit_allow_all_users')",
                "assert bpy.utils.registered == []",
                "bs = pkg.orbit_addon.bpy_scene",
                "bs.store_workspace_cache(b'PKTEST')",
                "assert bs.load_cached_workspace() == b'PKTEST'",
                "class Ctx:",
                "    mode = 'EDIT_MESH'",
                "ctx = Ctx()",
                "bpy.current_context = ctx",
                "bs.ensure_object_mode(ctx, 'export')",
                "assert ctx.mode == 'OBJECT'",
                "class BadObjectOps:",
                "    @staticmethod",
                "    def mode_set(mode='OBJECT'):",
                "        raise RuntimeError('blocked')",
                "class BadOps:",
                "    object = BadObjectOps()",
                "saved_ops = bpy.ops",
                "bpy.ops = BadOps()",
                "ctx.mode = 'EDIT_MESH'",
                "try:",
                "    bs.ensure_object_mode(ctx, 'export')",
                "    raise AssertionError('expected refusal')",
                "except Exception as exc:",
                "    assert 'Edit Mode' in str(exc)",
                "bpy.ops = saved_ops",
            ]
        )
        subprocess.run([sys.executable, "-I", "-c", code], check=True, capture_output=True, text=True)


def test_addon_download_endpoint(client: TestClient) -> None:
    default = client.get("/api/v1/blender-addon")
    assert default.status_code == 200
    assert default.headers["content-type"] == "application/zip"
    assert packaging.addon_filename("extension") in default.headers["content-disposition"]
    assert default.content == packaging.build_addon_zip("extension")

    legacy = client.get("/api/v1/blender-addon", params={"flavor": "legacy"})
    assert legacy.status_code == 200
    assert packaging.addon_filename("legacy") in legacy.headers["content-disposition"]
    assert legacy.content == packaging.build_addon_zip("legacy")

    bad = client.get("/api/v1/blender-addon", params={"flavor": "nope"})
    assert bad.status_code == 400
