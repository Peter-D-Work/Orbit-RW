"""Evaluation-only fixed twist command override (PET-200).

Pure CPU module shared by evaluation and protocol validation. Must never import
torch, mjlab, warp or mujoco.
"""

from __future__ import annotations

import math
from typing import Any

PRESETS: dict[str, dict[str, float]] = {
    "straight": {"vx": 0.2, "vy": 0.0, "wz": 0.0},
    "turn_in_place": {"vx": 0.0, "vy": 0.0, "wz": 0.5},
}
_MAX_LIN = 5.0
_MAX_ANG = 10.0
_ALLOWED_KEYS = frozenset({"preset", "vx", "vy", "wz"})


def _number(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def normalize_twist_override(raw: Any) -> dict[str, Any] | None:
    """Validate and canonicalize a twist override request.

    Accepts ``None``, a preset name, ``{"preset": ...}`` or custom
    ``{"vx": ..., "vy": ..., "wz": ...}``. Returns a canonical dict with
    ``preset``, ``vx``, ``vy`` and ``wz``, or ``None``.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = {"preset": raw}
    if not isinstance(raw, dict):
        raise ValueError("twist_override must be a preset name or an object")
    unknown = sorted(set(raw) - _ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"twist_override has unknown field(s): {', '.join(unknown)}")
    def _custom_values() -> dict[str, Any]:
        missing = [key for key in ("vx", "vy", "wz") if raw.get(key) is None]
        if missing:
            raise ValueError(
                "custom twist_override requires vx, vy and wz (or use preset)"
            )
        vx = _number(raw["vx"], field="twist_override.vx")
        vy = _number(raw["vy"], field="twist_override.vy")
        wz = _number(raw["wz"], field="twist_override.wz")
        if abs(vx) > _MAX_LIN or abs(vy) > _MAX_LIN:
            raise ValueError(f"twist_override vx/vy must be within +/-{_MAX_LIN} m/s")
        if abs(wz) > _MAX_ANG:
            raise ValueError(f"twist_override wz must be within +/-{_MAX_ANG} rad/s")
        return {"preset": "custom", "vx": vx, "vy": vy, "wz": wz}

    preset_raw = raw.get("preset")
    if preset_raw is not None:
        if not isinstance(preset_raw, str):
            raise ValueError(
                "twist_override.preset must be one of: custom, "
                + ", ".join(sorted(PRESETS))
            )
        if preset_raw == "custom":
            return _custom_values()
        if preset_raw not in PRESETS:
            raise ValueError(
                "twist_override.preset must be one of: custom, "
                + ", ".join(sorted(PRESETS))
            )
        preset_values = PRESETS[preset_raw]
        supplied = {key: raw[key] for key in ("vx", "vy", "wz") if key in raw and raw[key] is not None}
        if supplied:
            compared = {key: _number(value, field=f"twist_override.{key}") for key, value in supplied.items()}
            mismatched = [
                key for key in supplied if not math.isclose(compared[key], preset_values[key], abs_tol=1e-9)
            ]
            if mismatched:
                raise ValueError(
                    f"twist_override preset {preset_raw!r} does not allow custom "
                    + ", ".join(sorted(mismatched))
                )
        return {"preset": preset_raw, **preset_values}
    return _custom_values()


def find_twist_command_name(task: Any) -> str | None:
    """First uniform_velocity command in declaration order (same as translator), or ``None``."""
    commands = task.get("commands") if isinstance(task, dict) else getattr(task, "commands", None)
    for item in commands if isinstance(commands, (list, tuple)) else []:
        if isinstance(item, dict):
            ctype = item.get("component_type")
            name = item.get("name")
        else:
            ctype = getattr(item, "component_type", None)
            name = getattr(item, "name", None)
        if ctype != "uniform_velocity":
            continue
        return str(name) if name else "uniform_velocity"
    return None


def validate_twist_override(raw: Any, *, task: Any) -> dict[str, Any] | None:
    """Normalize a twist override and reject tasks without a twist command."""
    canonical = normalize_twist_override(raw)
    if canonical is not None and find_twist_command_name(task) is None:
        raise ValueError(
            "twist_override requires a commands.twist (uniform_velocity) command on the task revision"
        )
    return canonical
