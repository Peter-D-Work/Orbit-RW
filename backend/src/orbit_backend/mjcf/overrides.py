"""Apply ParameterOverride lists onto MuJoCo MjSpec and diff revision override sets."""

from __future__ import annotations

from typing import Any

import numpy as np
from mujoco import MjSpec

from orbit_backend.domain import ParameterOverride
from orbit_backend.mjcf.errors import InvalidMjcfPackage

_SUPPORTED: dict[str, set[str]] = {
    "body": {"mass"},
    "joint": {"damping"},
    "actuator": {"gear"},
}


class OverrideError(InvalidMjcfPackage):
    """Invalid override target or attribute (HTTP 400 via MjcfImportError handler)."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.code = "INVALID_OVERRIDE"
        self.http_status = 400


def override_key(item: ParameterOverride) -> tuple[str, str, str]:
    return (item.target_type, item.target_name, item.attribute)


def merge_overrides(
    base: list[ParameterOverride],
    changes: list[ParameterOverride],
) -> list[ParameterOverride]:
    """Return cumulative overrides: changes replace matching keys; None value deletes."""
    merged = {override_key(item): item for item in base}
    for change in changes:
        key = override_key(change)
        if change.value is None:
            merged.pop(key, None)
            continue
        previous = merged.get(key)
        merged[key] = ParameterOverride(
            target_type=change.target_type,
            target_name=change.target_name,
            attribute=change.attribute,
            value=change.value,
            previous_value=previous.value if previous is not None else change.previous_value,
        )
    return list(merged.values())


def apply_overrides(spec: MjSpec, overrides: list[ParameterOverride]) -> None:
    for item in overrides:
        _apply_one(spec, item)


def _apply_one(spec: MjSpec, item: ParameterOverride) -> None:
    allowed = _SUPPORTED.get(item.target_type)
    if allowed is None or item.attribute not in allowed:
        raise OverrideError(
            f"unsupported override {item.target_type}.{item.attribute} on {item.target_name!r}"
        )
    try:
        if item.target_type == "body":
            element = spec.body(item.target_name)
        elif item.target_type == "joint":
            element = spec.joint(item.target_name)
        elif item.target_type == "actuator":
            element = spec.actuator(item.target_name)
        else:
            raise OverrideError(f"unsupported target type: {item.target_type}")
    except OverrideError:
        raise
    except Exception as exc:  # noqa: BLE001 - MuJoCo raises KeyError/native errors
        raise OverrideError(f"unknown {item.target_type} {item.target_name!r}") from exc

    if element is None:
        raise OverrideError(f"unknown {item.target_type} {item.target_name!r}")

    if item.attribute == "mass":
        element.mass = float(item.value)
        return
    if item.attribute == "damping":
        values = np.array(element.damping, copy=True)
        values[0] = float(item.value)
        element.damping = values
        return
    if item.attribute == "gear":
        values = np.array(element.gear, copy=True)
        values[0] = float(item.value)
        element.gear = values
        return
    raise OverrideError(f"unsupported attribute: {item.attribute}")


def read_compiled_value(model: Any, item: ParameterOverride) -> float:
    """Read the effective physical value from a compiled MjModel."""
    import mujoco

    if item.target_type == "body" and item.attribute == "mass":
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, item.target_name)
        if body_id < 0:
            raise OverrideError(f"unknown body {item.target_name!r} in compiled model")
        return float(model.body_mass[body_id])
    if item.target_type == "joint" and item.attribute == "damping":
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, item.target_name)
        if joint_id < 0:
            raise OverrideError(f"unknown joint {item.target_name!r} in compiled model")
        return float(model.dof_damping[model.jnt_dofadr[joint_id]])
    if item.target_type == "actuator" and item.attribute == "gear":
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, item.target_name)
        if actuator_id < 0:
            raise OverrideError(f"unknown actuator {item.target_name!r} in compiled model")
        return float(model.actuator_gear[actuator_id][0])
    raise OverrideError(f"unsupported readback {item.target_type}.{item.attribute}")


def diff_overrides(
    before: list[ParameterOverride],
    after: list[ParameterOverride],
) -> dict[str, list[dict[str, Any]]]:
    before_map = {override_key(item): item for item in before}
    after_map = {override_key(item): item for item in after}
    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    changed: list[dict[str, Any]] = []

    for key, item in after_map.items():
        if key not in before_map:
            added.append(_entry(item))
        elif before_map[key].value != item.value:
            changed.append(
                {
                    **_entry(item),
                    "from_value": before_map[key].value,
                    "to_value": item.value,
                }
            )
    for key, item in before_map.items():
        if key not in after_map:
            removed.append(_entry(item))

    return {"added": added, "changed": changed, "removed": removed}


def _entry(item: ParameterOverride) -> dict[str, Any]:
    return {
        "target_type": item.target_type,
        "target_name": item.target_name,
        "attribute": item.attribute,
        "value": item.value,
        "previous_value": item.previous_value,
    }
