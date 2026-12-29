"""Build Model Studio scene geometry from a compiled MjSpec (CPU)."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Any

import mujoco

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

_MESH_GEOM_TYPE = int(mujoco.mjtGeom.mjGEOM_MESH)
_IDENTITY_QUAT = [1.0, 0.0, 0.0, 0.0]


def extract_scene(
    spec: mujoco.MjSpec,
    *,
    root_mjcf: str = "robot.xml",
    model: mujoco.MjModel | None = None,
) -> dict[str, Any]:
    """Return body/geom pose data for the viewer. Does not mutate ``structure``.

    Poses and sizes come from the compiled ``model`` (compiling ``spec`` when the
    caller has not already done so), so ``euler``/``axisangle``/``xyaxes``/
    ``zaxis``/``fromto`` orientations match the physics model. For mesh geoms,
    MuJoCo's compiled pose includes the mesh recentring frame (``mesh_pos`` /
    ``mesh_quat``); it is removed here because the viewer loads the raw mesh file
    and applies the mesh ``scale`` itself.
    """
    if model is None:
        model = spec.compile()

    mesh_dir = PurePosixPath(root_mjcf).parent / spec.meshdir
    mesh_files = {
        mesh.name: (mesh_dir / mesh.file).as_posix() for mesh in spec.meshes if mesh.file
    }
    mesh_scales = {mesh.name: _vec3(mesh.scale) for mesh in spec.meshes}
    materials = {material.name: material.rgba for material in spec.materials}

    body_count = int(model.nbody)
    body_ids = _model_ids_by_name(model, mujoco.mjtObj.mjOBJ_BODY, body_count)
    bodies: list[dict[str, Any]] = []
    for index, body in enumerate(spec.bodies):
        model_id = _matching_model_id(
            model, mujoco.mjtObj.mjOBJ_BODY, index, body.name, body_ids, body_count
        )
        if model_id is None:
            pos, quat = _vec3(body.pos), _vec4(body.quat)
        else:
            pos, quat = _vec3(model.body_pos[model_id]), _vec4(model.body_quat[model_id])
        parent = body.parent
        bodies.append(
            {
                "name": body.name or "",
                "parent": (parent.name or "") if parent is not None else None,
                "pos": pos,
                "quat": quat,
            }
        )

    geom_count = int(model.ngeom)
    geom_ids = _model_ids_by_name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_count)
    geoms: list[dict[str, Any]] = []
    for index, geom in enumerate(spec.geoms):
        visual = int(geom.contype) == 0 and int(geom.conaffinity) == 0
        mesh_name = geom.meshname or ""
        rgba = _vec4(geom.rgba)
        if rgba == [0.5, 0.5, 0.5, 1.0] and geom.material in materials:
            rgba = _vec4(materials[geom.material])
        parent_body = geom.parent
        body_name = parent_body.name if parent_body is not None else ""
        model_id = _matching_model_id(
            model, mujoco.mjtObj.mjOBJ_GEOM, index, geom.name, geom_ids, geom_count
        )
        if model_id is None:
            geom_type = int(geom.type)
            pos = _vec3(geom.pos)
            quat = _vec4(geom.quat)
            size = _vec3(geom.size)
        else:
            geom_type = int(model.geom_type[model_id])
            pos = _vec3(model.geom_pos[model_id])
            quat = _vec4(model.geom_quat[model_id])
            size = _vec3(model.geom_size[model_id])
            if geom_type == _MESH_GEOM_TYPE:
                mesh_id = int(model.geom_dataid[model_id])
                if 0 <= mesh_id < int(model.nmesh):
                    compiled_name = (
                        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or ""
                    )
                    if compiled_name:
                        mesh_name = compiled_name
                    pos, quat = _remove_mesh_frame(
                        pos,
                        quat,
                        _vec3(model.mesh_pos[mesh_id]),
                        _vec4(model.mesh_quat[mesh_id]),
                    )
        mesh_path = mesh_files.get(mesh_name) if mesh_name else None
        scale = mesh_scales.get(mesh_name, [1.0, 1.0, 1.0]) if mesh_name else [1.0, 1.0, 1.0]
        geoms.append(
            {
                "name": geom.name or "",
                "body": body_name or "",
                "type": _GEOM_TYPE_NAMES.get(geom_type, f"unknown:{geom_type}"),
                "visual": visual,
                "size": size,
                "pos": pos,
                "quat": quat,
                "rgba": rgba,
                "mesh": mesh_path,
                "scale": scale,
            }
        )

    return {"bodies": bodies, "geoms": geoms}


def empty_scene() -> dict[str, Any]:
    return {"bodies": [], "geoms": []}


def _model_ids_by_name(
    model: mujoco.MjModel, obj_type: mujoco.mjtObj, count: int
) -> dict[str, int]:
    ids: dict[str, int] = {}
    for index in range(count):
        name = mujoco.mj_id2name(model, obj_type, index)
        if name:
            ids.setdefault(name, index)
    return ids


def _matching_model_id(
    model: mujoco.MjModel,
    obj_type: mujoco.mjtObj,
    index: int,
    name: str,
    name_to_id: dict[str, int],
    count: int,
) -> int | None:
    if index < count:
        model_name = mujoco.mj_id2name(model, obj_type, index) or ""
        if model_name == (name or ""):
            return index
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
