"""Pure joint-position observation semantics helpers (control plane only).

Mirrors the engine-side checks in ``orbit_engine_mjlab.translate_checks`` so
``joint_pos`` with ``relative_to="default"`` accepts/rejects the same cases and
resolves HOME values with the same mjlab ``resolve_expr`` semantics (regex
``match`` in declaration order, unspecified joints default to 0.0).

Joint selection order is the same everywhere: joint names/patterns are
expanded against the model joint list (in model order) and emitted in pattern
order (mjlab ``resolve_matching_names(..., preserve_order=True)``), matching the
translator's ``SceneEntityCfg(preserve_order=True)`` for ``joint_pos``.
"""

from __future__ import annotations

import copy
import math
import re
import struct
from typing import Any

RELATIVE_TO_DEFAULT = "default"
# Shared with engine translate_checks: float32 default_joint_pos values are
# rounded to this many decimals before being written to contracts/manifests.
JOINT_POS_HOME_DECIMALS = 7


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
            has_regex_meta = bool(re.search(r"[.^$*+?{}\[\]\\|()]", raw_name))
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


def resolve_joint_patterns(
    patterns: list[str],
    available_joint_names: list[str],
    *,
    preserve_order: bool = True,
) -> list[str]:
    """Mirror mjlab ``resolve_matching_names`` for joint name/pattern lists."""
    matches: list[list[str]] = []
    seen: dict[str, str] = {}
    for pattern_text in patterns:
        if not isinstance(pattern_text, str) or not pattern_text:
            raise JointPosParamError(
                "unknown_joint",
                "joint name patterns must be non-empty strings",
            )
        try:
            pattern = re.compile(pattern_text)
        except re.error as exc:
            raise JointPosParamError(
                "unknown_joint",
                f"joint name pattern {pattern_text!r} is not a valid regex: {exc}",
            ) from exc
        matched = [
            name for name in available_joint_names if pattern.fullmatch(name)
        ]
        if not matched:
            raise JointPosParamError(
                "unknown_joint",
                f"joint {pattern_text!r} does not exist on the bound ModelRevision",
            )
        for name in matched:
            if name in seen:
                raise JointPosParamError(
                    "ambiguous_joint_pattern",
                    (
                        f"joint {name!r} matches multiple joint name patterns: "
                        f"{seen[name]!r} and {pattern_text!r}"
                    ),
                )
            seen[name] = pattern_text
        matches.append(matched)
    if preserve_order:
        return [name for matched in matches for name in matched]
    matched_set = {name for matched in matches for name in matched}
    return [name for name in available_joint_names if name in matched_set]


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


def default_joint_names_from_task(task: Any) -> list[str]:
    """Best-effort controlled-joint fallback shared with the translator order."""
    if isinstance(task, dict):
        binding: Any = task.get("role_binding") or {}
        action_contracts = task.get("action_contracts") or []
        actions = task.get("actions") or []
    else:
        binding = getattr(task, "role_binding", None) or {}
        action_contracts = getattr(task, "action_contracts", None) or []
        actions = getattr(task, "actions", None) or []
    if hasattr(binding, "model_dump"):
        binding = binding.model_dump(mode="json")
    if isinstance(binding, dict):
        controlled = binding.get("controlled_joints") or []
        if isinstance(controlled, list):
            names = [str(item) for item in controlled if isinstance(item, str) and item]
            if names:
                return names
    for contract in action_contracts:
        mapping = (
            contract.get("joint_actuator_mapping")
            if isinstance(contract, dict)
            else getattr(contract, "joint_actuator_mapping", None)
        )
        if isinstance(mapping, list):
            names = []
            for item in mapping:
                joint = item.get("joint") if isinstance(item, dict) else getattr(item, "joint", None)
                if isinstance(joint, str) and joint and joint not in names:
                    names.append(joint)
            if names:
                return names
    for action in actions:
        params = (
            action.get("params") if isinstance(action, dict) else getattr(action, "params", None)
        ) or {}
        raw = params.get("actuator_names") if isinstance(params, dict) else None
        if isinstance(raw, list) and raw != ["*"]:
            names = [str(item) for item in raw if isinstance(item, str) and item]
            if names:
                return names
    if isinstance(binding, dict):
        actuators = binding.get("actuators") or []
        if isinstance(actuators, list):
            names = [str(item) for item in actuators if isinstance(item, str) and item]
            if names:
                return names
    return []


def _selected_joint_names(
    params: dict[str, Any],
    default_joint_names: list[str] | None,
    available_joint_names: list[str] | None,
) -> list[str]:
    raw = params.get("joint_names")
    if isinstance(raw, str):
        patterns = [raw]
    elif isinstance(raw, list):
        patterns = [str(item) for item in raw]
    else:
        patterns = list(default_joint_names or [])
    if patterns == ["*"]:
        patterns = list(default_joint_names or [])
        if not patterns:
            raise JointPosParamError(
                "joint_pos_explicit_names_required",
                "relative joint_pos with joint_names=['*'] requires a resolvable default joint list",
            )
        return patterns
    if available_joint_names is not None:
        return resolve_joint_patterns(patterns, available_joint_names, preserve_order=True)
    if any(re.search(r"[.^$*+?{}\[\]\\|()]", pattern) for pattern in patterns):
        raise JointPosParamError(
            "joint_pos_explicit_names_required",
            (
                "relative joint_pos with regex joint_names requires the model joint list "
                "or explicit joint names"
            ),
        )
    return patterns


def joint_pos_semantics(
    fields: list[Any],
    *,
    scene: Any = None,
    default_joint_names: list[str] | None = None,
    available_joint_names: list[str] | None = None,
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
        home_map = validate_relative_home(
            joint_positions,
            field_prefix=f"joint_pos.{name}",
            available_joint_names=available_joint_names,
        )
        names = _selected_joint_names(params, default_joint_names, available_joint_names)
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


class JointPosSemanticsMissing(ValueError):
    """A relative contract lacks complete joint_pos semantics for comparison."""


def contract_joint_pos_semantics(contract: Any) -> dict[str, Any]:
    """Canonical semantics for contract comparison.

    Absolute fields are represented by ``{"mode": "absolute"}`` on both sides.
    Relative fields require a complete stored entry (mode, relative_to,
    joint_names and a full HOME vector); a short derivation without HOME is
    never accepted as proof that two relative contracts match.
    """
    if isinstance(contract, dict):
        stored = contract.get("joint_pos_semantics")
        fields = contract.get("fields") or []
    else:
        stored = getattr(contract, "joint_pos_semantics", None)
        fields = getattr(contract, "fields", None) or []
    stored_map = stored if isinstance(stored, dict) else {}
    canonical: dict[str, dict[str, Any]] = {}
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
        stored_entry = stored_map.get(name)
        if raw_relative is None:
            if isinstance(stored_entry, dict):
                if stored_entry.get("mode") != "absolute":
                    raise JointPosSemanticsMissing(
                        f"joint_pos field {name!r} is absolute in field params but stored semantics disagree"
                    )
                if set(stored_entry) - {"mode"}:
                    raise JointPosSemanticsMissing(
                        f"joint_pos field {name!r} absolute semantics contain unexpected keys"
                    )
            canonical[name] = {"mode": "absolute"}
            continue
        if raw_relative != RELATIVE_TO_DEFAULT:
            raise JointPosSemanticsMissing(
                f"joint_pos field {name!r} has unsupported relative_to {raw_relative!r}"
            )
        if not isinstance(stored_entry, dict):
            raise JointPosSemanticsMissing(
                f"relative joint_pos field {name!r} is missing full joint_pos_semantics"
            )
        if stored_entry.get("mode") != "relative" or stored_entry.get("relative_to") != RELATIVE_TO_DEFAULT:
            raise JointPosSemanticsMissing(
                f"relative joint_pos field {name!r} has inconsistent stored semantics"
            )
        names = stored_entry.get("joint_names")
        home = stored_entry.get("home")
        if (
            not isinstance(names, list)
            or not names
            or not all(isinstance(item, str) and item for item in names)
        ):
            raise JointPosSemanticsMissing(
                f"relative joint_pos field {name!r} is missing resolved joint_names"
            )
        if not isinstance(home, list) or len(home) != len(names):
            raise JointPosSemanticsMissing(
                f"relative joint_pos field {name!r} is missing a complete HOME vector"
            )
        canonical_home: list[float] = []
        for value in home:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise JointPosSemanticsMissing(
                    f"relative joint_pos field {name!r} HOME contains an invalid value"
                )
            canonical_home.append(canonical_home_value(value))
        raw_names = params.get("joint_names")
        if (
            isinstance(raw_names, list)
            and raw_names
            and raw_names != ["*"]
            and all(isinstance(item, str) and item for item in raw_names)
            and not any(
                re.search(r"[.^$*+?{}\[\]\\|()]", item) for item in raw_names
            )
            and list(raw_names) != list(names)
        ):
            raise JointPosSemanticsMissing(
                f"relative joint_pos field {name!r} joint_names {names!r} do not match field params {list(raw_names)!r}"
            )
        canonical[name] = {
            "mode": "relative",
            "relative_to": RELATIVE_TO_DEFAULT,
            "joint_names": list(names),
            "home": canonical_home,
        }
    return canonical
