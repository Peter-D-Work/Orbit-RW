"""Pure joint-position observation semantics helpers (control plane only).

Mirrors the engine-side checks in ``orbit_engine_mjlab.translate_checks``.
``joint_pos`` with ``relative_to="default"`` requires explicit literal
``joint_names`` (no regex, no ``"*"``, not omitted), so the observation order and
the HOME vector follow from the field params and ``scene.robot_init`` alone.
HOME values resolve with mjlab ``resolve_expr`` semantics (regex ``match`` in
declaration order, unspecified joints default to 0.0).
"""

from __future__ import annotations

import math
import re
import struct
from typing import Any

RELATIVE_TO_DEFAULT = "default"
# Shared with engine translate_checks: float32 default_joint_pos values are
# rounded to this many decimals before being written to contracts/manifests.
JOINT_POS_HOME_DECIMALS = 7
_REGEX_META = re.compile(r"[.^$*+?{}\[\]\\|()]")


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
            f"joint_pos.relative_to must be 'default' (got {raw!r})",
        )
    if raw != RELATIVE_TO_DEFAULT:
        raise JointPosParamError(
            "invalid_relative_to",
            f"joint_pos.relative_to must be 'default' (got {raw!r})",
        )
    return raw


def validate_relative_joint_names(
    params: dict[str, Any],
    *,
    field_prefix: str = "joint_pos",
    available_joint_names: list[str] | None = None,
) -> list[str]:
    """Return the explicit literal ``joint_names`` that relative mode requires."""
    names = params.get("joint_names")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(item, str) and item and not _REGEX_META.search(item) for item in names)
        or len(set(names)) != len(names)
    ):
        raise JointPosParamError(
            "joint_pos_explicit_names_required",
            (
                f"{field_prefix}.relative_to='default' requires joint_names to list explicit, "
                f"unique joint names; regex, '*' and omitted joint_names are not supported "
                f"(got {names!r})"
            ),
        )
    if available_joint_names is not None:
        unknown = [name for name in names if name not in available_joint_names]
        if unknown:
            raise JointPosParamError(
                "unknown_joint",
                f"{field_prefix}.joint_names {unknown} do not exist on the bound model",
            )
    return list(names)


def validate_relative_home(
    joint_positions: Any,
    *,
    field_prefix: str = "joint_pos",
    available_joint_names: list[str] | None = None,
) -> dict[str, float]:
    """Validate a relative-mode HOME pose and return finite ``{joint: value}``.

    ``relative_to='default'`` needs an explicitly declared HOME pose: an empty
    ``scene.robot_init.joint_positions`` would otherwise silently default every
    joint to 0.0. When ``available_joint_names`` is known, every HOME pattern
    must match at least one bound joint so a typo cannot silently zero HOME.
    """
    if not isinstance(joint_positions, dict) or not joint_positions:
        raise JointPosParamError(
            "relative_joint_pos_home_missing",
            (
                "joint_pos.relative_to='default' requires a non-empty "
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
            pattern = re.compile(raw_name)
        except re.error as exc:
            raise JointPosParamError(
                "invalid_home_joint_positions",
                f"scene.robot_init.joint_positions key {raw_name!r} is not a valid pattern: {exc}",
            ) from exc
        if available_joint_names is not None:
            has_regex_meta = bool(_REGEX_META.search(raw_name))
            if has_regex_meta:
                matched = any(pattern.match(name) for name in available_joint_names)
            else:
                matched = any(pattern.fullmatch(name) for name in available_joint_names)
            if not matched:
                raise JointPosParamError(
                    "relative_joint_pos_home_unmatched",
                    (
                        f"scene.robot_init.joint_positions key {raw_name!r} matches no joint "
                        f"of the bound model ({sorted(available_joint_names)})"
                    ),
                )
        numeric = _finite_number(raw_value)
        if numeric is None:
            raise JointPosParamError(
                "invalid_home_joint_positions",
                f"scene.robot_init.joint_positions.{raw_name} must be a finite number",
            )
        home[raw_name] = numeric
    return home


def canonical_home_value(value: Any) -> float:
    """Canonicalize a HOME scalar like the float32 runtime tensor, then round.

    Both the backend JSON builder and the engine export builder use this exact
    function so pi/2 and similar values compare byte-for-byte.
    """
    as_f32 = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    return round(float(as_f32), JOINT_POS_HOME_DECIMALS)


def resolve_joint_pos_home(
    joint_names: list[str],
    joint_positions: dict[str, float],
    *,
    round_home: bool = True,
) -> list[float]:
    """Resolve per-joint HOME values exactly as mjlab ``resolve_expr`` does.

    Patterns are matched with ``re.match`` in insertion order; joints matched by
    no pattern use mjlab's default 0.0. Values are canonicalized to float32 and
    rounded to the shared contract precision ``JOINT_POS_HOME_DECIMALS`` unless
    ``round_home=False`` (runtime initial state).
    """
    patterns = []
    for pattern_text, value in joint_positions.items():
        try:
            patterns.append((re.compile(pattern_text), float(value)))
        except re.error as exc:
            raise JointPosParamError(
                "invalid_home_joint_positions",
                f"scene.robot_init.joint_positions key {pattern_text!r} is not a valid pattern: {exc}",
            ) from exc
    resolved: list[float] = []
    for name in joint_names:
        for pattern, value in patterns:
            if pattern.match(name):
                resolved.append(canonical_home_value(value) if round_home else value)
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


def model_structure_movable_joint_names(model_structure: dict[str, Any] | None) -> list[str] | None:
    if not isinstance(model_structure, dict):
        return None
    joints = model_structure.get("joints")
    if not isinstance(joints, list):
        return None
    names: list[str] = []
    for item in joints:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "")
        if not name or item.get("type") == "free":
            continue
        names.append(name)
    return names


def _field_parts(field: Any) -> tuple[str, str, dict[str, Any]]:
    get = field.get if isinstance(field, dict) else lambda key: getattr(field, key, None)
    component_type = str(get("component_type") or "")
    params = get("params")
    return str(get("name") or component_type), component_type, params if isinstance(params, dict) else {}


def joint_pos_semantics(fields: list[Any], *, scene: Any = None) -> dict[str, dict[str, Any]]:
    """The one derivation of ``joint_pos_semantics``: field params + scene HOME."""
    result: dict[str, dict[str, Any]] = {}
    for field in fields:
        name, component_type, params = _field_parts(field)
        if component_type != "joint_pos" or not name:
            continue
        if parse_joint_pos_relative_to(params) is None:
            result[name] = {"mode": "absolute"}
            continue
        home_map = validate_relative_home(scene_robot_init_joint_positions(scene))
        names = validate_relative_joint_names(params, field_prefix=f"joint_pos.{name}")
        result[name] = {
            "mode": "relative",
            "relative_to": RELATIVE_TO_DEFAULT,
            "joint_names": names,
            "home": resolve_joint_pos_home(names, home_map),
        }
    return result


def semantics_has_relative(semantics: dict[str, Any] | None) -> bool:
    if not isinstance(semantics, dict):
        return False
    return any(
        isinstance(entry, dict) and entry.get("mode") == "relative"
        for entry in semantics.values()
    )


def with_task_semantics(contract: dict[str, Any], scene: Any) -> dict[str, Any]:
    """Copy of a task-side contract carrying semantics derived from the task scene."""
    result = {key: value for key, value in contract.items() if key != "joint_pos_semantics"}
    semantics = joint_pos_semantics(list(result.get("fields") or []), scene=scene)
    if semantics_has_relative(semantics):
        result["joint_pos_semantics"] = semantics
    return result


class JointPosSemanticsMissing(ValueError):
    """A relative contract lacks complete joint_pos semantics for comparison."""


def contract_joint_pos_semantics(contract: dict[str, Any]) -> dict[str, Any]:
    """Relative ``joint_pos`` entries a contract carries, for comparison.

    Absolute fields have no entry, so legacy contracts compare as ``{}``.
    Relative fields require a complete stored entry matching the field params.
    """
    stored = contract.get("joint_pos_semantics")
    stored_map = stored if isinstance(stored, dict) else {}
    canonical: dict[str, dict[str, Any]] = {}
    for field in contract.get("fields") or []:
        name, component_type, params = _field_parts(field)
        if component_type != "joint_pos":
            continue
        entry = stored_map.get(name)
        if params.get("relative_to") is None:
            if isinstance(entry, dict) and entry.get("mode") != "absolute":
                raise JointPosSemanticsMissing(
                    f"joint_pos field {name!r} is absolute but stored semantics disagree"
                )
            continue
        names = entry.get("joint_names") if isinstance(entry, dict) else None
        home = entry.get("home") if isinstance(entry, dict) else None
        if (
            params.get("relative_to") != RELATIVE_TO_DEFAULT
            or not isinstance(entry, dict)
            or entry.get("mode") != "relative"
            or entry.get("relative_to") != RELATIVE_TO_DEFAULT
            or not names
            or names != params.get("joint_names")
            or not isinstance(home, list)
            or len(home) != len(names)
            or any(_finite_number(value) is None for value in home)
        ):
            raise JointPosSemanticsMissing(
                f"relative joint_pos field {name!r} is missing complete joint_pos_semantics"
            )
        canonical[name] = {
            "mode": "relative",
            "relative_to": RELATIVE_TO_DEFAULT,
            "joint_names": list(names),
            "home": [canonical_home_value(value) for value in home],
        }
    return canonical
