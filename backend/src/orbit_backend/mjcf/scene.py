"""Build Model Studio scene geometry from a compiled MjSpec (CPU)."""

from __future__ import annotations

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


def extract_scene(spec: mujoco.MjSpec) -> dict[str, Any]:
    """Return body/geom pose data for the viewer. Does not mutate ``structure``."""
    mesh_files = {mesh.name: (mesh.file or None) for mesh in spec.meshes}

    bodies: list[dict[str, Any]] = []
    for body in spec.bodies:
        parent = body.parent
        bodies.append(
            {
                "name": body.name or "",
                "parent": (parent.name or "") if parent is not None else None,
                "pos": _vec3(body.pos),
                "quat": _vec4(body.quat),
            }
        )

    geoms: list[dict[str, Any]] = []
    for geom in spec.geoms:
        visual = int(geom.contype) == 0 and int(geom.conaffinity) == 0
        mesh_name = geom.meshname or ""
        mesh_path = mesh_files.get(mesh_name) if mesh_name else None
        if mesh_path == "":
            mesh_path = None
        parent_body = geom.parent
        body_name = parent_body.name if parent_body is not None else ""
        geoms.append(
            {
                "name": geom.name or "",
                "body": body_name or "",
                "type": _GEOM_TYPE_NAMES.get(int(geom.type), f"unknown:{int(geom.type)}"),
                "visual": visual,
                "size": _vec3(geom.size),
                "pos": _vec3(geom.pos),
                "quat": _vec4(geom.quat),
                "rgba": _vec4(geom.rgba),
                "mesh": mesh_path,
            }
        )

    return {"bodies": bodies, "geoms": geoms}


def empty_scene() -> dict[str, Any]:
    return {"bodies": [], "geoms": []}


def _vec3(values: Any) -> list[float]:
    return [float(values[0]), float(values[1]), float(values[2])]


def _vec4(values: Any) -> list[float]:
    return [float(values[0]), float(values[1]), float(values[2]), float(values[3])]
