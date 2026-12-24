"""Pure-Python parsing of per-joint action target ``clip`` params (control plane only).

Accepted shapes for ``joint_position`` / ``joint_effort`` ``params.clip``:

* scalar ``c`` (finite, ``> 0``): symmetric ``[-c, c]`` applied to every controlled joint;
* ``[low, high]`` pair (finite, ``low < high``): applied to every controlled joint;
* ``{joint_expr: [low, high]}``: per joint name / regex (``re.fullmatch``) bounds.

Must never import ``torch``, ``mjlab``, or ``warp``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

ALL_JOINTS_EXPR = ".*"


class ActionClipError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _finite(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:  # int too large for a float
        return False


def _parse_pair(value: Any, *, where: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ActionClipError("invalid_clip", f"{where} must be a [low, high] pair")
    if not all(_finite(item) for item in value):
        raise ActionClipError("non_finite_param", f"{where} bounds must be finite numbers")
    low, high = float(value[0]), float(value[1])
    if low >= high:
        raise ActionClipError("invalid_clip", f"{where} requires low < high (got [{low}, {high}])")
    return [low, high]


def parse_action_clip(value: Any) -> dict[str, list[float]]:
    """Normalize ``clip`` to ``{joint_expr: [low, high]}`` or raise :class:`ActionClipError`."""
    if isinstance(value, bool):
        raise ActionClipError("invalid_clip", "clip must be a number, [low, high] pair, or mapping")
    if isinstance(value, (int, float)):
        if not _finite(value):
            raise ActionClipError("non_finite_param", "clip must be a finite number")
        limit = float(value)
        if limit <= 0.0:
            raise ActionClipError("invalid_clip", f"scalar clip must be > 0 (got {limit})")
        return {ALL_JOINTS_EXPR: [-limit, limit]}
    if isinstance(value, (list, tuple)):
        return {ALL_JOINTS_EXPR: _parse_pair(value, where="clip")}
    if isinstance(value, dict):
        if not value:
            raise ActionClipError("invalid_clip", "clip mapping must not be empty")
        parsed: dict[str, list[float]] = {}
        for expr, bounds in value.items():
            if not isinstance(expr, str) or not expr:
                raise ActionClipError("invalid_clip", "clip mapping keys must be non-empty strings")
            try:
                re.compile(expr)
            except re.error as exc:
                raise ActionClipError("invalid_clip", f"clip expression {expr!r} is not a valid regex: {exc}") from exc
            parsed[expr] = _parse_pair(bounds, where=f"clip[{expr!r}]")
        return parsed
    raise ActionClipError("invalid_clip", "clip must be a number, [low, high] pair, or mapping")


def resolve_action_clip(
    clip: dict[str, list[float]],
    joint_names: Iterable[str],
) -> dict[str, list[float]]:
    """Resolve a normalized clip mapping to per-joint bounds, rejecting dangling/overlapping rules."""
    names = list(joint_names)
    resolved: dict[str, list[float]] = {}
    for expr, bounds in clip.items():
        matched = [name for name in names if re.fullmatch(expr, name)]
        if not matched:
            raise ActionClipError(
                "clip_unmatched_joint",
                f"clip expression {expr!r} does not match any controlled joint",
            )
        for name in matched:
            if name in resolved:
                raise ActionClipError(
                    "clip_overlap",
                    f"joint {name!r} is matched by more than one clip expression",
                )
            resolved[name] = list(bounds)
    return resolved
