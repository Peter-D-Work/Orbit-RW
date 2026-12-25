"""Pure joint-position observation semantics helpers (control plane only).

Mirrors the engine-side checks in ``orbit_engine_mjlab.translate_checks`` so
``joint_pos`` with ``relative_to="default"`` accepts/rejects the same cases and
resolves HOME values with the same mjlab ``resolve_expr`` semantics (regex
``match`` in declaration order, unspecified joints default to 0.0).
"""

from __future__ import annotations

import math
import re
from typing import Any

RELATIVE_TO_DEFAULT = "default"


class JointPosParamError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except OverflowError:
        return None
    return numeric if math.isfinite(numeric) else None


def parse_joint_pos_relative_to(params: Any, *, field_prefix: str = "joint_pos") -> str | None:
    """Return ``"default"`` for relative mode, ``None`` for legacy absolute mode."""
    if not isinstance(params, dict):
        return None
    raw = params.get("relative_to")
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw:
        raise JointPosParamError(
            "invalid_relative_to",
            f"{field_prefix}.relative_to must be 'default' (got {raw!r})",
        )
    if raw != RELATIVE_TO_DEFAULT:
        raise JointPosParamError(
            "invalid_relative_to",
            f"{field_prefix}.relative_to must be 'default' (got {raw!r})",
        )
    return raw


def validate_relative_home(
    joint_positions: Any,
    *,
    field_prefix: str = "joint_pos",
) -> dict[str, float]:
    """Validate a relative-mode HOME pose and return finite ``{joint: value}``.

    ``relative_to='default'`` needs an explicitly declared HOME pose: an empty
    ``scene.robot_init.joint_positions`` would otherwise silently default every
    joint to 0.0.
    """
    if not isinstance(joint_positions, dict) or not joint_positions:
        raise JointPosParamError(
            "relative_joint_pos_home_missing",
            (
                f"{field_prefix}.relative_to='default' requires a non-empty "
                "scene.robot_init.joint_positions HOME pose"
            ),
        )
    home: dict[str, float] = {}
    for raw_name, raw_value in joint_positions.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise JointPosParamError(
                "invalid_home_joint_positions",
                "scene.robot_init.joint_positions keys must be non-empty joint names",
            )
        try:
            re.compile(raw_name)
        except re.error as exc:
            raise JointPosParamError(
                "invalid_home_joint_positions",
                f"scene.robot_init.joint_positions key {raw_name!r} is not a valid pattern: {exc}",
            ) from exc
        numeric = _finite_number(raw_value)
        if numeric is None:
            raise JointPosParamError(
                "invalid_home_joint_positions",
                f"scene.robot_init.joint_positions.{raw_name} must be a finite number",
            )
        home[raw_name] = numeric
    return home


def resolve_joint_pos_home(
    joint_names: list[str],
    joint_positions: dict[str, float],
) -> list[float]:
    """Resolve per-joint HOME values exactly as mjlab ``resolve_expr`` does.

    Patterns are matched with ``re.match`` in insertion order; joints matched by
    no pattern use mjlab's default 0.0.
    """
    patterns = [(re.compile(pattern), float(value)) for pattern, value in joint_positions.items()]
    resolved: list[float] = []
    for name in joint_names:
        for pattern, value in patterns:
            if pattern.match(name):
                resolved.append(value)
                break
        else:
            resolved.append(0.0)
    return resolved


def scene_robot_init_joint_positions(scene: Any) -> Any:
    if scene is None:
        return {}
    if isinstance(scene, dict):
        robot_init = scene.get("robot_init") or {}
    else:
        robot_init = getattr(scene, "robot_init", None)
        if hasattr(robot_init, "model_dump"):
            robot_init = robot_init.model_dump(mode="json")
    if isinstance(robot_init, dict):
        return robot_init.get("joint_positions") or {}
    return getattr(robot_init, "joint_positions", {}) or {}


def _selected_joint_names(params: dict[str, Any], default_joint_names: list[str] | None) -> list[str]:
    raw = params.get("joint_names")
    if isinstance(raw, str):
        names = [raw]
    elif isinstance(raw, list):
        names = [str(item) for item in raw]
    else:
        names = list(default_joint_names or [])
    if names == ["*"]:
        names = list(default_joint_names or [])
    return names


def joint_pos_semantics(
    fields: list[Any],
    *,
    scene: Any = None,
    default_joint_names: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build the manifest/contract ``joint_pos_semantics`` mapping per field."""
    joint_positions = scene_robot_init_joint_positions(scene)
    result: dict[str, dict[str, Any]] = {}
    for field in fields:
        if isinstance(field, dict):
            name = str(field.get("name") or field.get("component_type") or "")
            component_type = str(field.get("component_type") or "")
            params = dict(field.get("params") or {})
        else:
            name = str(getattr(field, "name", "") or getattr(field, "component_type", "") or "")
            component_type = str(getattr(field, "component_type", "") or "")
            params = dict(getattr(field, "params", {}) or {})
        if component_type != "joint_pos" or not name:
            continue
        raw_relative = params.get("relative_to")
        if raw_relative is None:
            result[name] = {"mode": "absolute"}
            continue
        if raw_relative != RELATIVE_TO_DEFAULT:
            raise JointPosParamError(
                "invalid_relative_to",
                f"joint_pos {name!r} has unsupported relative_to {raw_relative!r}",
            )
        home_map = validate_relative_home(joint_positions, field_prefix=f"joint_pos.{name}")
        names = _selected_joint_names(params, default_joint_names)
        result[name] = {
            "mode": "relative",
            "relative_to": RELATIVE_TO_DEFAULT,
            "joint_names": names,
            "home": resolve_joint_pos_home(names, home_map),
        }
    return result
