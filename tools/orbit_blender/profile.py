"""Optional per-robot ``robot_profile.json`` schema and matching helpers.

A profile lives next to the root MJCF inside the revision's source bundle. It is
optional: without one, the workflow performs only generic validation. This
module is pure standard library.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
from collections.abc import Collection
from typing import Any

from .errors import OrbitBlenderError, ProfileValidationError
from .manifest import GEOM_ROLES
from .paths import normalize_relative_path

PROFILE_FILENAME = "robot_profile.json"
PROFILE_SCHEMA_VERSION = "1.0"

_TOP_LEVEL_KEYS = {
    "schema_version",
    "protected_parts",
    "collision_rules",
    "variants",
    "materials",
    "hardware_mass_kg",
}
_RULE_KEYS = {"body", "role", "exactly", "min", "max", "name"}
_VARIANT_KEYS = {"id", "root"}
_MATERIAL_KEYS = {"density_kg_m3", "infill_factor"}
_VARIANT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def parse_profile_bytes(data: bytes) -> Any:
    """Parse profile JSON bytes, rejecting duplicate object keys and bad UTF-8."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProfileValidationError("robot_profile.json is not valid UTF-8") from exc
    try:
        return json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except OrbitBlenderError:
        raise
    except RecursionError as exc:
        raise ProfileValidationError("robot_profile.json is nested too deeply") from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise ProfileValidationError(f"robot_profile.json is not valid JSON: {exc}") from exc


def load_profile(data: bytes, *, available_files: Collection[str] | None = None) -> dict[str, Any]:
    """Parse and validate profile bytes; returns the normalized profile dict."""
    return validate_profile(parse_profile_bytes(data), available_files=available_files)


def validate_profile(
    profile: Any, *, available_files: Collection[str] | None = None
) -> dict[str, Any]:
    """Validate a profile document and return a normalized copy.

    When ``available_files`` is given (bundle-relative paths), every variant
    ``root`` must name a file that exists in the revision's source bundle.
    """
    problems: list[str] = []
    if not isinstance(profile, dict):
        raise ProfileValidationError("robot_profile.json must be a JSON object")
    unknown = sorted(set(profile) - _TOP_LEVEL_KEYS)
    if unknown:
        problems.append(f"robot_profile has unexpected keys: {', '.join(unknown)}")
    version = profile.get("schema_version", PROFILE_SCHEMA_VERSION)
    if version != PROFILE_SCHEMA_VERSION:
        problems.append(
            f"schema_version must be {PROFILE_SCHEMA_VERSION!r}; got {version!r}"
        )

    protected_parts = _validate_protected_parts(profile.get("protected_parts", []), problems)
    collision_rules = _validate_collision_rules(profile.get("collision_rules", []), problems)
    variants = _validate_variants(profile.get("variants", []), available_files, problems)
    materials = _validate_materials(profile.get("materials", {}), problems)
    hardware_mass = _validate_hardware_mass(profile.get("hardware_mass_kg", {}), problems)

    if problems:
        raise ProfileValidationError("invalid robot_profile.json", problems=problems)
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "protected_parts": protected_parts,
        "collision_rules": collision_rules,
        "variants": variants,
        "materials": materials,
        "hardware_mass_kg": hardware_mass,
    }


def is_protected_mesh(profile: dict[str, Any], mesh: dict[str, Any]) -> bool:
    """True when a manifest mesh entry matches ``protected_parts`` patterns."""
    candidates = [value for value in (mesh.get("id"), mesh.get("name")) if isinstance(value, str) and value]
    return any(
        matches_pattern(pattern, candidate)
        for pattern in profile.get("protected_parts", [])
        for candidate in candidates
    )


def protected_mesh_ids(profile: dict[str, Any], manifest: dict[str, Any]) -> set[str]:
    """Ids of manifest meshes protected by the profile."""
    result: set[str] = set()
    for mesh in manifest.get("meshes", []):
        if isinstance(mesh, dict) and is_protected_mesh(profile, mesh):
            result.add(str(mesh["id"]))
    return result


def check_collision_rules(profile: dict[str, Any], manifest: dict[str, Any]) -> list[str]:
    """Evaluate profile collision rules against a manifest; returns violations."""
    violations: list[str] = []
    bodies = {
        item.get("id"): item
        for item in manifest.get("bodies", [])
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    geoms = [item for item in manifest.get("geoms", []) if isinstance(item, dict)]
    for index, rule in enumerate(profile.get("collision_rules", [])):
        body_pattern = rule["body"]
        matched_bodies = sorted(
            body_id for body_id in bodies if matches_pattern(body_pattern, body_id)
        )
        if not matched_bodies:
            violations.append(
                f"collision_rules[{index}]: body pattern {body_pattern!r} matches no bodies"
            )
            continue
        role = rule.get("role", "collision")
        name_pattern = rule.get("name")
        for body_id in matched_bodies:
            matches = [
                geom
                for geom in geoms
                if geom.get("body") == body_id
                and geom.get("role") == role
                and (
                    name_pattern is None
                    or matches_pattern(
                        name_pattern,
                        str(geom.get("id") or geom.get("name") or ""),
                    )
                )
            ]
            count = len(matches)
            if "exactly" in rule and count != rule["exactly"]:
                violations.append(
                    f"collision_rules[{index}]: body {body_id!r} has {count} matching "
                    f"geom(s), expected exactly {rule['exactly']}"
                )
            if "min" in rule and count < rule["min"]:
                violations.append(
                    f"collision_rules[{index}]: body {body_id!r} has {count} matching "
                    f"geom(s), expected at least {rule['min']}"
                )
            if "max" in rule and count > rule["max"]:
                violations.append(
                    f"collision_rules[{index}]: body {body_id!r} has {count} matching "
                    f"geom(s), expected at most {rule['max']}"
                )
    return violations


def matches_pattern(pattern: str, value: str) -> bool:
    """Case-sensitive shell glob match (``*``, ``?``, ``[...]``)."""
    return fnmatch.fnmatchcase(value, pattern)


def _validate_protected_parts(raw: Any, problems: list[str]) -> list[str]:
    if not isinstance(raw, list):
        problems.append("protected_parts must be a list of strings")
        return []
    result: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip() or "\x00" in item:
            problems.append(f"protected_parts[{index}] must be a non-empty pattern string")
            continue
        result.append(item)
    return result


def _validate_collision_rules(raw: Any, problems: list[str]) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        problems.append("collision_rules must be a list of objects")
        return []
    result: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        where = f"collision_rules[{index}]"
        if not isinstance(item, dict):
            problems.append(f"{where} must be an object")
            continue
        extra = sorted(set(item) - _RULE_KEYS)
        if extra:
            problems.append(f"{where} has unexpected keys: {', '.join(extra)}")
        body = item.get("body")
        if not isinstance(body, str) or not body.strip():
            problems.append(f"{where}.body must be a non-empty pattern string")
        role = item.get("role", "collision")
        if role not in GEOM_ROLES:
            problems.append(f"{where}.role must be one of {', '.join(GEOM_ROLES)}")
        name = item.get("name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            problems.append(f"{where}.name must be a non-empty pattern string or omitted")
        normalized: dict[str, Any] = {"body": body, "role": role}
        if name is not None:
            normalized["name"] = name
        count_keys = [key for key in ("exactly", "min", "max") if key in item]
        if not count_keys:
            problems.append(f"{where} must declare 'exactly' and/or 'min'/'max'")
        if "exactly" in item and ("min" in item or "max" in item):
            problems.append(f"{where} cannot combine 'exactly' with 'min'/'max'")
        for key in ("exactly", "min", "max"):
            if key not in item:
                continue
            value = item[key]
            if not _is_int(value) or value < 0 or value > _MAX_COUNT:
                problems.append(f"{where}.{key} must be a non-negative integer <= {_MAX_COUNT}")
            else:
                normalized[key] = value
        if (
            "min" in normalized
            and "max" in normalized
            and normalized["min"] > normalized["max"]
        ):
            problems.append(f"{where}.min must not exceed .max")
        result.append(normalized)
    return result


def _validate_variants(
    raw: Any,
    available_files: Collection[str] | None,
    problems: list[str],
) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        problems.append("variants must be a list of objects")
        return []
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        where = f"variants[{index}]"
        if not isinstance(item, dict):
            problems.append(f"{where} must be an object")
            continue
        extra = sorted(set(item) - _VARIANT_KEYS)
        if extra:
            problems.append(f"{where} has unexpected keys: {', '.join(extra)}")
        variant_id = item.get("id")
        if not isinstance(variant_id, str) or not _VARIANT_ID.fullmatch(variant_id):
            problems.append(f"{where}.id must match {_VARIANT_ID.pattern}")
        elif variant_id in seen:
            problems.append(f"{where}.id duplicates {variant_id!r}")
        else:
            seen.add(variant_id)
        root = item.get("root")
        normalized_root: str | None = None
        if not isinstance(root, str) or not root:
            problems.append(f"{where}.root must be a non-empty relative path")
        else:
            try:
                normalized_root = normalize_relative_path(root, what=f"{where}.root")
            except OrbitBlenderError as exc:
                problems.append(str(exc))
        if (
            normalized_root is not None
            and available_files is not None
            and normalized_root not in available_files
        ):
            problems.append(f"{where}.root does not exist in the source bundle: {normalized_root}")
        if isinstance(variant_id, str) and normalized_root is not None:
            result.append({"id": variant_id, "root": normalized_root})
    return result


def _validate_materials(raw: Any, problems: list[str]) -> dict[str, dict[str, float]]:
    if not isinstance(raw, dict):
        problems.append("materials must be an object")
        return {}
    result: dict[str, dict[str, float]] = {}
    for name, item in raw.items():
        where = f"materials[{name!r}]"
        if not isinstance(name, str) or not name.strip():
            problems.append("materials keys must be non-empty strings")
            continue
        if not isinstance(item, dict):
            problems.append(f"{where} must be an object")
            continue
        extra = sorted(set(item) - _MATERIAL_KEYS)
        if extra:
            problems.append(f"{where} has unexpected keys: {', '.join(extra)}")
        density = item.get("density_kg_m3")
        if not _is_positive_number(density):
            problems.append(f"{where}.density_kg_m3 must be a number > 0")
        else:
            entry = {"density_kg_m3": float(density)}
            if "infill_factor" in item:
                infill = item["infill_factor"]
                if not _is_positive_number(infill) or float(infill) > 1.0:
                    problems.append(f"{where}.infill_factor must be a number in (0, 1]")
                else:
                    entry["infill_factor"] = float(infill)
            else:
                entry["infill_factor"] = 1.0
            result[name] = entry
    return result


def _validate_hardware_mass(raw: Any, problems: list[str]) -> dict[str, float]:
    if not isinstance(raw, dict):
        problems.append("hardware_mass_kg must be an object")
        return {}
    result: dict[str, float] = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not name.strip():
            problems.append("hardware_mass_kg keys must be non-empty strings")
            continue
        if not _is_positive_number(value):
            problems.append(f"hardware_mass_kg[{name!r}] must be a number > 0")
            continue
        result[name] = float(value)
    return result


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ProfileValidationError(f"robot_profile.json has duplicate key {key!r}")
        result[key] = value
    return result


_MAX_COUNT = 1_000_000
_MAX_SAFE_INT = 1 << 53


def _is_int(value: Any) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and -_MAX_SAFE_INT <= value <= _MAX_SAFE_INT
    )


def _is_positive_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value)) and value > 0
    except (OverflowError, ValueError):
        return False
