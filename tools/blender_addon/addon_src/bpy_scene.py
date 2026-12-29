"""Thin Blender (bpy) scene <-> pure add-on core bridge.

This module is only imported inside Blender. It creates one Empty per
non-world body and one mesh object per workspace mesh geom, caches the raw
workspace ZIP bytes in the .blend, and extracts an edited scene snapshot back
into the pure :mod:`orbit_blender.addon` types.
"""

import base64

import bpy
from mathutils import Matrix

from .orbit_blender import addon as addon_core

COLLECTION_NAME = "Orbit Workspace"
BODY_NAME_PREFIX = "B:"
GEOM_NAME_PREFIX = "G:"
WORKSPACE_CACHE_TEXT = "orbit_workspace_cache.b64"

_MATERIAL_CACHE = {}


def _material_for_rgba(rgba):
    key = tuple(round(float(value), 4) for value in rgba)
    material = _MATERIAL_CACHE.get(key)
    if material is not None and material.name in bpy.data.materials:
        return material
    index = len(_MATERIAL_CACHE)
    material = bpy.data.materials.new(name="OrbitMaterial_{0}".format(index))
    material.diffuse_color = (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
    _MATERIAL_CACHE[key] = material
    return material


def _clear_existing_collection():
    existing = bpy.data.collections.get(COLLECTION_NAME)
    if existing is not None:
        for obj in list(existing.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(existing)


def _set_parent(child, parent):
    child.parent = parent
    child.matrix_parent_inverse = Matrix.Identity(4)


def ensure_object_mode(context, action):
    """Flush/leave Edit Mode or refuse with a clear message (no silent loss)."""
    mode = getattr(context, "mode", "OBJECT")
    if mode == "OBJECT":
        return
    try:
        bpy.ops.object.mode_set(mode="OBJECT")
    except Exception as exc:
        raise addon_core.AddonError(
            "Cannot {0} while Blender is in {1} mode; press Tab to exit Edit Mode and try again".format(
                action, mode
            )
        ) from exc
    if getattr(context, "mode", "OBJECT") != "OBJECT":
        raise addon_core.AddonError(
            "Cannot {0} while Blender is in {1} mode; press Tab to exit Edit Mode and try again".format(
                action, getattr(context, "mode", mode)
            )
        )


def store_workspace_cache(archive):
    """Keep the verified workspace ZIP bytes inside the .blend as base64 text."""
    encoded = base64.b64encode(archive).decode("ascii")
    existing = bpy.data.texts.get(WORKSPACE_CACHE_TEXT)
    if existing is not None:
        bpy.data.texts.remove(existing)
    text = bpy.data.texts.new(WORKSPACE_CACHE_TEXT)
    text.write(encoded)
    text.use_fake_user = True


def load_cached_workspace():
    """Return cached workspace ZIP bytes or None when the cache is absent."""
    text = bpy.data.texts.get(WORKSPACE_CACHE_TEXT)
    if text is None:
        return None
    try:
        return base64.b64decode(text.as_string().encode("ascii"), validate=True)
    except Exception as exc:
        raise addon_core.AddonError(
            "cached workspace ZIP data in this .blend is corrupted; re-import the workspace ZIP"
        ) from exc


def import_workspace_archive(context, archive):
    """Verify workspace ZIP bytes, build the Blender scene and cache the ZIP."""
    ensure_object_mode(context, "import a workspace")
    # Untrusted input: verify hashes/limits and parse all meshes before touching the scene.
    plan = addon_core.load_workspace_plan(archive)
    summary = addon_core.workspace_summary(plan)

    _clear_existing_collection()
    _MATERIAL_CACHE.clear()
    scene = context.scene
    collection = bpy.data.collections.new(COLLECTION_NAME)
    scene.collection.children.link(collection)

    body_objects = {}
    for body in plan.bodies:
        empty = bpy.data.objects.new(BODY_NAME_PREFIX + body.id, None)
        empty.empty_display_type = "PLAIN_AXES"
        empty.empty_display_size = 0.05
        empty["orbit_kind"] = "body"
        empty["orbit_body_id"] = body.id
        empty["orbit_patchable"] = bool(body.patchable)
        collection.objects.link(empty)
        body_objects[body.id] = empty

    for body in plan.bodies:
        empty = body_objects[body.id]
        parent = body_objects.get(body.parent) if body.parent and body.parent != "world" else None
        _set_parent(empty, parent)
        empty.rotation_mode = "QUATERNION"
        empty.location = body.pos
        empty.rotation_quaternion = body.quat
        # Body frames are fixed by the MJCF kinematics; lock them.
        empty.lock_location = (True, True, True)
        empty.lock_rotation = (True, True, True)
        empty.lock_scale = (True, True, True)

    for geom in plan.geoms:
        if geom.type != "mesh" or geom.mesh is None:
            continue
        mesh_record = plan.mesh_map.get(geom.mesh)
        if mesh_record is None or not mesh_record.triangles_local:
            continue
        vertices = []
        faces = []
        for triangle in mesh_record.triangles_local:
            start = len(vertices)
            vertices.extend(triangle)
            faces.append((start, start + 1, start + 2))
        mesh_data = bpy.data.meshes.new("orbit_mesh_" + geom.id)
        mesh_data.from_pydata(vertices, [], faces)
        mesh_data.update()
        mesh_data.materials.append(_material_for_rgba(geom.rgba))

        obj = bpy.data.objects.new(GEOM_NAME_PREFIX + geom.id, mesh_data)
        obj["orbit_kind"] = "geom"
        obj["orbit_geom_id"] = geom.id
        obj["orbit_body"] = geom.body
        obj["orbit_patchable"] = bool(geom.patchable)
        obj["orbit_protected"] = bool(geom.protected)
        obj["orbit_editable"] = bool(geom.editable)
        obj["orbit_role"] = geom.role
        obj["orbit_source_path"] = geom.source_path or ""
        collection.objects.link(obj)
        parent = body_objects.get(geom.body) if geom.body != "world" else None
        _set_parent(obj, parent)
        obj.rotation_mode = "QUATERNION"
        obj.location = geom.pos
        obj.rotation_quaternion = geom.quat
        if not geom.patchable:
            obj.lock_location = (True, True, True)
            obj.lock_rotation = (True, True, True)
            obj.lock_scale = (True, True, True)

    context.view_layer.update()
    store_workspace_cache(archive)
    return plan, summary


def import_workspace_zip(context, filepath):
    """Read and import a workspace ZIP chosen by the user."""
    try:
        with open(filepath, "rb") as handle:
            archive = handle.read()
    except OSError as exc:
        raise addon_core.AddonError("cannot read workspace ZIP: {0}".format(exc)) from exc
    return import_workspace_archive(context, archive)


def _scene_objects_by_property(context, kind):
    result = {}
    for obj in context.scene.objects:
        if obj.get("orbit_kind") != kind:
            continue
        key = obj.get("orbit_body_id") if kind == "body" else obj.get("orbit_geom_id")
        if not isinstance(key, str) or not key:
            continue
        if key in result:
            raise addon_core.AddonError(
                "scene contains duplicate Orbit {0} objects for {1!r}".format(kind, key)
            )
        result[key] = obj
    return result


def _transform_point(matrix, point):
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    return (
        matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z + matrix[0][3],
        matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z + matrix[1][3],
        matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z + matrix[2][3],
    )


def _extract_body_transforms(plan, body_objects):
    transforms = {}
    for body in plan.bodies:
        obj = body_objects.get(body.id)
        if obj is None:
            raise addon_core.AddonError(
                "body object {0}{1} is missing; re-import the workspace ZIP".format(
                    BODY_NAME_PREFIX, body.id
                )
            )
        location, rotation, scale = obj.matrix_basis.decompose()
        parent_obj = obj.parent
        if parent_obj is None:
            parent_id = None
        elif parent_obj.get("orbit_kind") == "body":
            parent_id = parent_obj.get("orbit_body_id")
        else:
            parent_id = "<non-orbit parent: {0}>".format(parent_obj.name)
        transforms[body.id] = addon_core.BodySnapshot(
            body_id=body.id,
            pos=(float(location[0]), float(location[1]), float(location[2])),
            quat=(float(rotation.w), float(rotation.x), float(rotation.y), float(rotation.z)),
            scale=(float(scale[0]), float(scale[1]), float(scale[2])),
            parent=parent_id if isinstance(parent_id, str) else None,
        )
    return transforms


def extract_scene_snapshot(context, plan):
    """Convert the current Blender scene into add-on core snapshots."""
    ensure_object_mode(context, "export a patch")
    context.view_layer.update()
    body_objects = _scene_objects_by_property(context, "body")
    addon_core.validate_body_transforms(plan, _extract_body_transforms(plan, body_objects))
    geom_objects = _scene_objects_by_property(context, "geom")
    identity = Matrix.Identity(4)
    snapshots = {}

    for geom in plan.geoms:
        if geom.type != "mesh" or geom.mesh is None:
            continue
        mesh_record = plan.mesh_map.get(geom.mesh)
        if mesh_record is None or mesh_record.source_path is None or not mesh_record.triangles_local:
            continue
        obj = geom_objects.get(geom.id)
        if obj is None:
            snapshots[geom.id] = addon_core.MeshSnapshot(
                geom_id=geom.id,
                pos=(0.0, 0.0, 0.0),
                quat=(1.0, 0.0, 0.0, 0.0),
                vertices=(),
                triangles=(),
                deleted=True,
            )
            continue
        if obj.type != "MESH" or obj.data is None:
            raise addon_core.AddonError(
                "object {0!r} for geom {1!r} is not a mesh".format(obj.name, geom.id)
            )
        if len(obj.modifiers) > 0:
            raise addon_core.AddonError(
                "object {0!r} for geom {1!r} has modifiers; apply modifiers before exporting".format(
                    obj.name, geom.id
                )
            )
        if geom.body == "world":
            body_matrix = identity
        else:
            body_obj = body_objects.get(geom.body)
            if body_obj is None:
                raise addon_core.AddonError(
                    "body object for geom {0!r} (body {1!r}) is missing".format(
                        geom.id, geom.body
                    )
                )
            body_matrix = body_obj.matrix_world
        relative = body_matrix.inverted() @ obj.matrix_world
        location, rotation, _scale = relative.decompose()
        pos = (float(location[0]), float(location[1]), float(location[2]))
        quat = (
            float(rotation.w),
            float(rotation.x),
            float(rotation.y),
            float(rotation.z),
        )
        flip_winding = bool(relative.to_3x3().determinant() < 0.0)
        mesh_data = obj.data
        vertices = tuple(_transform_point(relative, vertex.co) for vertex in mesh_data.vertices)
        mesh_data.calc_loop_triangles()
        triangles = tuple(
            (int(tri.vertices[0]), int(tri.vertices[1]), int(tri.vertices[2]))
            for tri in mesh_data.loop_triangles
        )
        snapshots[geom.id] = addon_core.MeshSnapshot(
            geom_id=geom.id,
            pos=pos,
            quat=quat,
            vertices=vertices,
            triangles=triangles,
            deleted=False,
            flip_winding=flip_winding,
        )
    return snapshots
