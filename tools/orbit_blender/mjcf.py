"""Build scene manifest v2 from a loaded MjSpec and its compiled MjModel.

This module is the only part of ``orbit_blender`` that imports MuJoCo. The
Blender add-on can import ``manifest``, ``profile`` and ``workspace`` without
MuJoCo; the backend calls :func:`build_scene_manifest` after compiling a
revision.

All poses, sizes, inertial values, joint limits and contact masks come from
the compiled ``MjModel`` so ``<include>``, default-class inheritance,
``euler``/``xyaxes``/``fromto`` orientations and mesh recentring are already
resolved to SI units (metres, radians, kilograms, kg*m^2).
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

import mujoco

from .errors import ManifestValidationError
from .manifest import (
    ANGLE_UNIT,
    INERTIA_UNIT,
    JOINT_TYPES,
    LENGTH_UNIT,
    MANIFEST_KIND,
    MANIFEST_SCHEMA_VERSION,
    MASS_UNIT,
    MESH_WORKSPACE_PREFIX,
    QUATERNION_ORDER,
    UNNAMED_ID_PREFIX,
    classify_geom_role,
    manifest_counts,
    validate_manifest,
)
from .paths import resolve_absolute_bundle_path, resolve_reference_path

_GEOM_TYPE_NAMES = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_HFIELD): "hfield",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
    int(mujoco.mjtGeom.mjGEOM_MESH): "mesh",
    int(mujoco.mjtGeom.mjGEOM_SDF): "sdf",
}
_JOINT_TYPE_NAMES = {
    0: "free",
    1: "ball",
    2: "slide",
    3: "hinge",
}
_CAMERA_MODE_NAMES = {
    0: "fixed",
    1: "track",
    2: "trackcom",
    3: "targetbody",
    4: "targetbodycom",
}
_IDENTITY_QUAT = [1.0, 0.0, 0.0, 0.0]


class _IdAllocator:
    """Allocate unique manifest ids: MJCF name when named, synthetic otherwise.

    Named elements always keep ``id == name`` (MJCF forbids duplicate names per
    object type). Unnamed elements get a manifest-local synthetic id with the
    ``__orbit_unnamed_`` prefix and are explicitly marked ``patchable: false``.
    """

    def __init__(self, kind: str, reserved: set[str] | None = None) -> None:
        self._kind = kind
        self._reserved = set(reserved or ())
        self._used: set[str] = set()

    def allocate(self, name: str | None, index: int) -> str:
        if name:
            if name in self._used:
                raise ManifestValidationError(
                    f"duplicate {self._kind} name {name!r} in MJCF spec"
                )
            self._used.add(name)
            return name
        base = f"{UNNAMED_ID_PREFIX}{self._kind}_{index}"
        candidate = base
        suffix = 2
        while candidate in self._used or candidate in self._reserved:
            candidate = f"{base}_{suffix}"
            suffix += 1
        self._used.add(candidate)
        return candidate


def _reserved_names(items: Any) -> set[str]:
    return {item.name for item in items if getattr(item, "name", "")}


def _is_absolute_ref(raw: str) -> bool:
    value = raw.replace("\\", "/")
    if value.startswith("/"):
        return True
    return len(value) >= 2 and value[0].isalpha() and value[1] == ":"


def build_scene_manifest(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    *,
    source: dict[str, Any],
    root_mjcf: str,
) -> dict[str, Any]:
    """Return a validated scene manifest v2 dict for a compiled revision."""
    materials, material_lookup, material_rgba = _build_materials(spec)
    modelfiledir = str(getattr(spec, "modelfiledir", "") or "")
    meshes, mesh_by_name = _build_meshes(
        spec, root_mjcf=root_mjcf, modelfiledir=modelfiledir
    )

    bodies, compiled_to_body_id = _build_bodies(spec, model)
    joints = _build_joints(spec, model, compiled_to_body_id)
    geoms = _build_geoms(
        spec,
        model,
        compiled_to_body_id=compiled_to_body_id,
        mesh_by_name=mesh_by_name,
        material_lookup=material_lookup,
        material_rgba=material_rgba,
    )
    sites = _build_sites(spec, model, compiled_to_body_id, material_lookup, material_rgba)
    cameras = _build_cameras(spec, model, compiled_to_body_id)

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "kind": MANIFEST_KIND,
        "length_unit": LENGTH_UNIT,
        "angle_unit": ANGLE_UNIT,
        "mass_unit": MASS_UNIT,
        "inertia_unit": INERTIA_UNIT,
        "quaternion_order": QUATERNION_ORDER,
        "source": source,
        "counts": manifest_counts(
            materials=materials,
            meshes=meshes,
            bodies=bodies,
            joints=joints,
            geoms=geoms,
            sites=sites,
            cameras=cameras,
        ),
        "materials": materials,
        "meshes": meshes,
        "bodies": bodies,
        "joints": joints,
        "geoms": geoms,
        "sites": sites,
        "cameras": cameras,
    }
    validate_manifest(manifest)
    return manifest


def _build_materials(
    spec: mujoco.MjSpec,
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, list[float]]]:
    allocator = _IdAllocator("material", _reserved_names(spec.materials))
    materials: list[dict[str, Any]] = []
    lookup: dict[str, str] = {}
    rgba_by_id: dict[str, list[float]] = {}
    for index, material in enumerate(spec.materials):
        name = material.name or None
        material_id = allocator.allocate(name, index)
        rgba = _vec4(material.rgba)
        materials.append(
            {
                "id": material_id,
                "name": name,
                "rgba": rgba,
            }
        )
        rgba_by_id[material_id] = rgba
        if name:
            lookup[name] = material_id
        lookup[material_id] = material_id
    return materials, lookup, rgba_by_id


def _build_meshes(
    spec: mujoco.MjSpec, *, root_mjcf: str, modelfiledir: str
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    root_dir = PurePosixPath(root_mjcf).parent.as_posix()
    if root_dir == ".":
        root_dir = ""
    meshdir = (getattr(spec, "meshdir", "") or "").strip()
    if meshdir and meshdir != ".":
        if _is_absolute_ref(meshdir):
            asset_dir = resolve_absolute_bundle_path(
                meshdir, modelfiledir=modelfiledir, root_mjcf=root_mjcf
            )
        else:
            asset_dir = resolve_reference_path(root_dir, meshdir)
    else:
        asset_dir = root_dir

    allocator = _IdAllocator("mesh", _reserved_names(spec.meshes))
    meshes: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for index, mesh in enumerate(spec.meshes):
        name = mesh.name or None
        mesh_id = allocator.allocate(name, index)
        file_attr = (mesh.file or "").strip()
        if file_attr:
            if _is_absolute_ref(file_attr):
                source_path: str | None = resolve_absolute_bundle_path(
                    file_attr, modelfiledir=modelfiledir, root_mjcf=root_mjcf
                )
            else:
                source_path = resolve_reference_path(asset_dir, file_attr)
            workspace_path: str | None = f"{MESH_WORKSPACE_PREFIX}{source_path}"
        else:
            source_path = None
            workspace_path = None
        record = {
            "id": mesh_id,
            "name": name,
            "source_path": source_path,
            "workspace_path": workspace_path,
            "scale": _vec3(mesh.scale),
            "ref_pos": _vec3(mesh.refpos),
            "ref_quat": _quat_normalize(_vec4(mesh.refquat)),
        }
        meshes.append(record)
        for key in (mesh_id, name):
            if key:
                by_name.setdefault(key, record)
    return meshes, by_name


def _build_bodies(
    spec: mujoco.MjSpec, model: mujoco.MjModel
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    allocator = _IdAllocator("body", _reserved_names(spec.bodies))
    name_to_id = _model_name_map(model, mujoco.mjtObj.mjOBJ_BODY, int(model.nbody))
    raw: list[tuple[Any, int, str, str | None]] = []
    compiled_to_manifest: dict[int, str] = {}
    for index, body in enumerate(spec.bodies):
        compiled_index = _match_compiled_index(
            model, mujoco.mjtObj.mjOBJ_BODY, index, body.name, name_to_id, int(model.nbody)
        )
        if compiled_index is None:
            raise ManifestValidationError(
                f"body {body.name or index!r} at spec index {index} is missing from the compiled model"
            )
        if compiled_index == 0:
            body_id = allocator.allocate("world", index)
            name = body.name or "world"
        else:
            name = body.name or None
            body_id = allocator.allocate(name, index)
        compiled_to_manifest[compiled_index] = body_id
        raw.append((body, compiled_index, body_id, name))

    bodies: list[dict[str, Any]] = []
    for body, compiled_index, body_id, name in raw:
        pos = _vec3(model.body_pos[compiled_index])
        quat = _vec4(model.body_quat[compiled_index])
        if compiled_index == 0:
            parent: str | None = None
            inertial: dict[str, Any] | None = None
        else:
            parent_index = int(model.body_parentid[compiled_index])
            parent = compiled_to_manifest.get(parent_index)
            if parent is None:
                raise ManifestValidationError(
                    f"body {name or body_id!r} has an unmapped compiled parent id {parent_index}"
                )
            inertial = {
                "pos": _vec3(model.body_ipos[compiled_index]),
                "quat": _vec4(model.body_iquat[compiled_index]),
                "mass": float(model.body_mass[compiled_index]),
                "inertia": _vec3(model.body_inertia[compiled_index]),
                "explicit": bool(getattr(body, "explicitinertial", False)),
            }
        bodies.append(
            {
                "id": body_id,
                "name": name,
                "parent": parent,
                "pos": pos,
                "quat": quat,
                "mjcf_class": _class_name(body),
                "inertial": inertial,
                "patchable": compiled_index != 0 and name is not None,
            }
        )
    return bodies, compiled_to_manifest


def _build_joints(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    compiled_to_body_id: dict[int, str],
) -> list[dict[str, Any]]:
    allocator = _IdAllocator("joint", _reserved_names(spec.joints))
    name_to_id = _model_name_map(model, mujoco.mjtObj.mjOBJ_JOINT, int(model.njnt))
    joints: list[dict[str, Any]] = []
    for index, joint in enumerate(spec.joints):
        name = joint.name or None
        joint_id = allocator.allocate(name, index)
        compiled_index = _match_compiled_index(
            model, mujoco.mjtObj.mjOBJ_JOINT, index, joint.name, name_to_id, int(model.njnt)
        )
        if compiled_index is None:
            raise ManifestValidationError(
                f"joint {joint.name or index!r} at spec index {index} is missing from the compiled model"
            )
        joint_type = _JOINT_TYPE_NAMES.get(int(model.jnt_type[compiled_index]), f"unknown:{int(model.jnt_type[compiled_index])}")
        if joint_type not in JOINT_TYPES:
            raise ManifestValidationError(f"unsupported joint type for joint {joint_id!r}: {joint_type}")
        body_index = int(model.jnt_bodyid[compiled_index])
        body_ref = compiled_to_body_id.get(body_index)
        if body_ref is None:
            raise ManifestValidationError(
                f"joint {joint_id!r} references unmapped compiled body id {body_index}"
            )
        if joint_type in ("hinge", "slide"):
            ref: float | None = float(model.qpos0[int(model.jnt_qposadr[compiled_index])])
        else:
            ref = None
        damping = float(model.dof_damping[int(model.jnt_dofadr[compiled_index])])
        joints.append(
            {
                "id": joint_id,
                "name": name,
                "body": body_ref,
                "type": joint_type,
                "axis": _vec3(model.jnt_axis[compiled_index]),
                "pos": _vec3(model.jnt_pos[compiled_index]),
                "range": [float(model.jnt_range[compiled_index][0]), float(model.jnt_range[compiled_index][1])],
                "limited": bool(model.jnt_limited[compiled_index]),
                "ref": ref,
                "damping": damping,
                "mjcf_class": _class_name(joint),
                "patchable": name is not None,
            }
        )
    return joints


def _build_geoms(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    *,
    compiled_to_body_id: dict[int, str],
    mesh_by_name: dict[str, dict[str, Any]],
    material_lookup: dict[str, str],
    material_rgba: dict[str, list[float]],
) -> list[dict[str, Any]]:
    allocator = _IdAllocator("geom", _reserved_names(spec.geoms))
    name_to_id = _model_name_map(model, mujoco.mjtObj.mjOBJ_GEOM, int(model.ngeom))
    geoms: list[dict[str, Any]] = []
    for index, geom in enumerate(spec.geoms):
        name = geom.name or None
        geom_id = allocator.allocate(name, index)
        compiled_index = _match_compiled_index(
            model, mujoco.mjtObj.mjOBJ_GEOM, index, geom.name, name_to_id, int(model.ngeom)
        )
        if compiled_index is None:
            raise ManifestValidationError(
                f"geom {geom.name or index!r} at spec index {index} is missing from the compiled model"
            )
        geom_type = int(model.geom_type[compiled_index])
        type_name = _GEOM_TYPE_NAMES.get(geom_type, f"unknown:{geom_type}")
        if type_name not in _GEOM_TYPE_NAMES.values():
            raise ManifestValidationError(f"unsupported geom type for geom {geom_id!r}: {type_name}")
        pos = _vec3(model.geom_pos[compiled_index])
        quat = _vec4(model.geom_quat[compiled_index])
        size = _vec3(model.geom_size[compiled_index])
        mesh_ref: str | None = None
        scale = [1.0, 1.0, 1.0]
        if type_name == "mesh":
            mesh_id = int(model.geom_dataid[compiled_index])
            compiled_mesh_name = ""
            if 0 <= mesh_id < int(model.nmesh):
                compiled_mesh_name = (
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or ""
                )
            record = mesh_by_name.get(compiled_mesh_name) or mesh_by_name.get(geom.meshname or "")
            if record is None:
                raise ManifestValidationError(
                    f"could not resolve mesh {compiled_mesh_name or geom.meshname!r} for geom {geom_id!r}"
                )
            mesh_ref = record["id"]
            scale = list(record["scale"])
            if 0 <= mesh_id < int(model.nmesh):
                pos, quat = _remove_mesh_frame(
                    pos,
                    quat,
                    _vec3(model.mesh_pos[mesh_id]),
                    _vec4(model.mesh_quat[mesh_id]),
                )
        contype = int(model.geom_contype[compiled_index])
        conaffinity = int(model.geom_conaffinity[compiled_index])
        material = _resolve_material(
            model,
            int(model.geom_matid[compiled_index]) if hasattr(model, "geom_matid") else -1,
            material_lookup,
        )
        if material is None and geom.material:
            material = material_lookup.get(geom.material)
        body_index = int(model.geom_bodyid[compiled_index])
        body_ref = compiled_to_body_id.get(body_index)
        if body_ref is None:
            raise ManifestValidationError(
                f"geom {geom_id!r} references unmapped compiled body id {body_index}"
            )
        rgba = _vec4(model.geom_rgba[compiled_index])
        if material is not None and material in material_rgba:
            rgba = list(material_rgba[material])
        geoms.append(
            {
                "id": geom_id,
                "name": name,
                "body": body_ref,
                "type": type_name,
                "role": classify_geom_role(contype, conaffinity),
                "size": size,
                "pos": pos,
                "quat": quat,
                "rgba": rgba,
                "material": material,
                "mesh": mesh_ref,
                "scale": scale,
                "group": int(model.geom_group[compiled_index]),
                "contype": contype,
                "conaffinity": conaffinity,
                "mjcf_class": _class_name(geom),
                "patchable": name is not None,
            }
        )
    return geoms


def _build_sites(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    compiled_to_body_id: dict[int, str],
    material_lookup: dict[str, str],
    material_rgba: dict[str, list[float]],
) -> list[dict[str, Any]]:
    allocator = _IdAllocator("site", _reserved_names(spec.sites))
    name_to_id = _model_name_map(model, mujoco.mjtObj.mjOBJ_SITE, int(model.nsite))
    sites: list[dict[str, Any]] = []
    for index, site in enumerate(spec.sites):
        name = site.name or None
        site_id = allocator.allocate(name, index)
        compiled_index = _match_compiled_index(
            model, mujoco.mjtObj.mjOBJ_SITE, index, site.name, name_to_id, int(model.nsite)
        )
        if compiled_index is None:
            raise ManifestValidationError(
                f"site {site.name or index!r} at spec index {index} is missing from the compiled model"
            )
        site_type = _GEOM_TYPE_NAMES.get(int(site.type), f"unknown:{int(site.type)}")
        if site_type not in _GEOM_TYPE_NAMES.values():
            raise ManifestValidationError(f"unsupported site type for site {site_id!r}: {site_type}")
        rgba = (
            _vec4(model.site_rgba[compiled_index])
            if hasattr(model, "site_rgba")
            else _vec4(site.rgba)
        )
        material = _resolve_material(
            model,
            int(model.site_matid[compiled_index]) if hasattr(model, "site_matid") else -1,
            material_lookup,
        )
        if material is None and site.material:
            material = material_lookup.get(site.material)
        if material is not None and material in material_rgba:
            rgba = list(material_rgba[material])
        body_index = int(model.site_bodyid[compiled_index])
        body_ref = compiled_to_body_id.get(body_index)
        if body_ref is None:
            raise ManifestValidationError(
                f"site {site_id!r} references unmapped compiled body id {body_index}"
            )
        group = (
            int(model.site_group[compiled_index])
            if hasattr(model, "site_group")
            else int(getattr(site, "group", 0))
        )
        sites.append(
            {
                "id": site_id,
                "name": name,
                "body": body_ref,
                "type": site_type,
                "pos": _vec3(model.site_pos[compiled_index]),
                "quat": _vec4(model.site_quat[compiled_index]),
                "size": _vec3(model.site_size[compiled_index]),
                "rgba": rgba,
                "material": material,
                "group": group,
                "patchable": name is not None,
            }
        )
    return sites


def _build_cameras(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel,
    compiled_to_body_id: dict[int, str],
) -> list[dict[str, Any]]:
    allocator = _IdAllocator("camera", _reserved_names(spec.cameras))
    name_to_id = _model_name_map(model, mujoco.mjtObj.mjOBJ_CAMERA, int(model.ncam))
    cameras: list[dict[str, Any]] = []
    for index, camera in enumerate(spec.cameras):
        name = camera.name or None
        camera_id = allocator.allocate(name, index)
        compiled_index = _match_compiled_index(
            model, mujoco.mjtObj.mjOBJ_CAMERA, index, camera.name, name_to_id, int(model.ncam)
        )
        if compiled_index is None:
            raise ManifestValidationError(
                f"camera {camera.name or index!r} at spec index {index} is missing from the compiled model"
            )
        body_index = int(model.cam_bodyid[compiled_index])
        body_ref = compiled_to_body_id.get(body_index)
        if body_ref is None:
            raise ManifestValidationError(
                f"camera {camera_id!r} references unmapped compiled body id {body_index}"
            )
        target_index = (
            int(model.cam_targetbodyid[compiled_index])
            if hasattr(model, "cam_targetbodyid")
            else -1
        )
        target_body = compiled_to_body_id.get(target_index) if target_index >= 0 else None
        mode_value = int(model.cam_mode[compiled_index]) if hasattr(model, "cam_mode") else 0
        mode = _CAMERA_MODE_NAMES.get(mode_value, f"unknown:{mode_value}")
        if mode not in _CAMERA_MODE_NAMES.values():
            raise ManifestValidationError(
                f"unsupported camera mode for camera {camera_id!r}: {mode}"
            )
        cameras.append(
            {
                "id": camera_id,
                "name": name,
                "body": body_ref,
                "pos": _vec3(model.cam_pos[compiled_index]),
                "quat": _vec4(model.cam_quat[compiled_index]),
                "fovy": float(model.cam_fovy[compiled_index]),
                "mode": mode,
                "target_body": target_body,
                "patchable": name is not None,
            }
        )
    return cameras


def _resolve_material(
    model: mujoco.MjModel, material_id: int, material_lookup: dict[str, str]
) -> str | None:
    if material_id < 0:
        return None
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, material_id) or ""
    if not name:
        return None
    return material_lookup.get(name)


def _class_name(obj: Any) -> str | None:
    default_class = getattr(obj, "classname", None)
    name = getattr(default_class, "name", None) if default_class is not None else None
    return str(name) if name else None


def _model_name_map(
    model: mujoco.MjModel, obj_type: mujoco.mjtObj, count: int
) -> dict[str, int]:
    result: dict[str, int] = {}
    for index in range(count):
        name = mujoco.mj_id2name(model, obj_type, index)
        if name:
            result.setdefault(name, index)
    return result


def _match_compiled_index(
    model: mujoco.MjModel,
    obj_type: mujoco.mjtObj,
    spec_index: int,
    name: str,
    name_to_id: dict[str, int],
    count: int,
) -> int | None:
    if spec_index < count:
        model_name = mujoco.mj_id2name(model, obj_type, spec_index) or ""
        if model_name == (name or ""):
            return spec_index
    if name and name in name_to_id:
        return name_to_id[name]
    return None


def _remove_mesh_frame(
    pos: list[float],
    quat: list[float],
    mesh_pos: list[float],
    mesh_quat: list[float],
) -> tuple[list[float], list[float]]:
    """Recover the geom's declared pose from the compiled (recentred) mesh pose."""
    inverse_mesh_quat = [mesh_quat[0], -mesh_quat[1], -mesh_quat[2], -mesh_quat[3]]
    declared_quat = _quat_normalize(_quat_mul(quat, inverse_mesh_quat))
    rotation = _quat_to_rotation(declared_quat)
    declared_pos = [
        pos[row]
        - (
            rotation[row][0] * mesh_pos[0]
            + rotation[row][1] * mesh_pos[1]
            + rotation[row][2] * mesh_pos[2]
        )
        for row in range(3)
    ]
    return declared_pos, declared_quat


def _quat_mul(a: list[float], b: list[float]) -> list[float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ]


def _quat_normalize(quat: list[float]) -> list[float]:
    norm = (quat[0] ** 2 + quat[1] ** 2 + quat[2] ** 2 + quat[3] ** 2) ** 0.5
    if norm == 0.0:
        return list(_IDENTITY_QUAT)
    return [value / norm for value in quat]


def _quat_to_rotation(quat: list[float]) -> list[list[float]]:
    w, x, y, z = quat
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def _vec3(values: Any) -> list[float]:
    return [float(values[0]), float(values[1]), float(values[2])]


def _vec4(values: Any) -> list[float]:
    return [float(values[0]), float(values[1]), float(values[2]), float(values[3])]
