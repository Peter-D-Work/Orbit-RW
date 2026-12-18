"""Extract the Model Studio structure tree and backend-compatibility diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import mujoco

DiagnosticLevel = Literal["ERROR", "WARNING"]

_JOINT_TYPE_NAMES = {
    int(mujoco.mjtJoint.mjJNT_FREE): "free",
    int(mujoco.mjtJoint.mjJNT_BALL): "ball",
    int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
    int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
}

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

_SENSOR_TYPE_NAMES = {
    int(value): name.removeprefix("mjSENS_").lower()
    for name, value in mujoco.mjtSensor.__members__.items()
}


@dataclass(frozen=True)
class Diagnostic:
    level: DiagnosticLevel
    code: str
    message: str
    target: str

    def as_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "code": self.code,
            "message": self.message,
            "target": self.target,
        }


def extract_structure(
    spec: mujoco.MjSpec,
    model: mujoco.MjModel | None = None,
) -> dict[str, Any]:
    bodies: list[dict[str, Any]] = []
    for body in spec.bodies:
        mass: float | None
        if body.explicitinertial:
            mass = float(body.mass)
        else:
            mass = None
        bodies.append({"name": body.name or "", "mass": mass})

    joints: list[dict[str, Any]] = []
    for joint in spec.joints:
        joints.append(
            {
                "name": joint.name or "",
                "type": _JOINT_TYPE_NAMES.get(int(joint.type), f"unknown:{int(joint.type)}"),
                "range": [float(joint.range[0]), float(joint.range[1])],
                "damping": float(joint.damping[0]),
            }
        )

    geoms: list[dict[str, Any]] = []
    for geom in spec.geoms:
        visual = int(geom.contype) == 0 and int(geom.conaffinity) == 0
        geoms.append(
            {
                "name": geom.name or "",
                "type": _GEOM_TYPE_NAMES.get(int(geom.type), f"unknown:{int(geom.type)}"),
                "visual": visual,
            }
        )

    sites = [{"name": site.name or ""} for site in spec.sites]
    actuators = [
        {
            "name": actuator.name or "",
            "ctrlrange": [float(actuator.ctrlrange[0]), float(actuator.ctrlrange[1])],
            "gear": float(actuator.gear[0]),
        }
        for actuator in spec.actuators
    ]
    sensors: list[dict[str, Any]] = []
    for index, sensor in enumerate(spec.sensors):
        sensor_name = sensor.name or ""
        sensor_type = _SENSOR_TYPE_NAMES.get(int(sensor.type), f"unknown:{int(sensor.type)}")
        sensor_dim: int | None = None
        if model is not None:
            sid = (
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
                if sensor_name
                else index
            )
            if 0 <= sid < int(model.nsensor):
                sensor_dim = int(model.sensor_dim[sid])
        sensors.append(
            {
                "name": sensor_name,
                "type": sensor_type,
                "dim": sensor_dim,
            }
        )
    tendons = [{"name": tendon.name or ""} for tendon in spec.tendons]
    return {
        "bodies": bodies,
        "joints": joints,
        "geoms": geoms,
        "sites": sites,
        "actuators": actuators,
        "sensors": sensors,
        "tendons": tendons,
    }


def build_diagnostics(
    spec: mujoco.MjSpec | None,
    *,
    unsupported_xml_paths: list[str],
    compile_error: str | None,
) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []

    for path in unsupported_xml_paths:
        diagnostics.append(
            Diagnostic(
                level="ERROR",
                code="unsupported_mjlab_feature",
                message="flexcomp/fluid are not supported by the mjlab_warp target backend",
                target=path,
            )
        )

    if compile_error is not None:
        diagnostics.append(
            Diagnostic(
                level="ERROR",
                code="compile_failed",
                message=compile_error,
                target="mjcf",
            )
        )

    if spec is None:
        return diagnostics

    free_joints = [joint for joint in spec.joints if int(joint.type) == int(mujoco.mjtJoint.mjJNT_FREE)]
    if len(free_joints) > 1:
        names = ", ".join(joint.name or "(unnamed)" for joint in free_joints)
        diagnostics.append(
            Diagnostic(
                level="WARNING",
                code="multiple_free_joints",
                message=f"model has {len(free_joints)} free joints ({names})",
                target="joints",
            )
        )

    for joint in spec.joints:
        if int(joint.type) == int(mujoco.mjtJoint.mjJNT_BALL):
            diagnostics.append(
                Diagnostic(
                    level="WARNING",
                    code="ball_joint",
                    message="ball joints need extra review on the mjlab_warp backend",
                    target=joint.name or "(unnamed)",
                )
            )

    for geom in spec.geoms:
        visual = int(geom.contype) == 0 and int(geom.conaffinity) == 0
        if int(geom.type) == int(mujoco.mjtGeom.mjGEOM_MESH) and not visual:
            diagnostics.append(
                Diagnostic(
                    level="WARNING",
                    code="collision_mesh",
                    message="collision mesh geoms can be expensive on GPU training backends",
                    target=geom.name or "(unnamed)",
                )
            )

    for tendon in spec.tendons:
        diagnostics.append(
            Diagnostic(
                level="WARNING",
                code="tendon_present",
                message="tendons have limited support on the mjlab_warp backend",
                target=tendon.name or "(unnamed)",
            )
        )

    return diagnostics


def validation_status_for(diagnostics: list[Diagnostic]) -> Literal["valid", "invalid"]:
    if any(item.level == "ERROR" for item in diagnostics):
        return "invalid"
    return "valid"
