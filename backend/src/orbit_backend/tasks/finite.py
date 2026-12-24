"""Detection of non-finite numbers inside free-form component params.

``TaskComponentRef.params`` is ``dict[str, Any]`` so Pydantic does not look inside it. A NaN or
infinity that slips in is silently turned into ``null`` by ``model_dump(mode="json")``, which
changes semantics (a NaN gate becomes "ungated"). Ingestion paths reject such values with this
helper and the training snapshot preserves them so the capability gate can still see them.
"""

from __future__ import annotations

import math
from typing import Any

_MAX_DEPTH = 32


def safe_float(value: Any) -> float:
    """``float(value)`` that maps ints too large for a float to +/-inf instead of raising.

    Use it wherever an unbounded ``int`` from a free-form JSON parameter is converted before a
    finiteness / range check, so an absurd value is rejected with a structured error instead of an
    ``OverflowError`` (HTTP 500).
    """
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def describe_problem(path: str, value: Any) -> str:
    """Message for a ``first_non_finite`` hit (NaN/inf, unrepresentable int, or over-deep nesting)."""
    if isinstance(value, str):
        return f"{path} is not acceptable: {value[1:-1]}"
    return f"{path} must be a finite number (got {value!r})"


class NonFiniteParamError(ValueError):
    """A component parameter contains NaN/infinity, an int too large for a float, or is nested too deep."""

    def __init__(self, path: str, value: Any) -> None:
        super().__init__(describe_problem(path, value))
        self.path = path
        self.value = value


def first_non_finite(value: Any, path: str = "", *, _depth: int = 0) -> tuple[str, Any] | None:
    """Return ``(path, value)`` of the first NaN/inf float, float-unrepresentable int or over-deep nesting, else ``None``."""
    if isinstance(value, float):
        return None if math.isfinite(value) else (path, value)
    if isinstance(value, int) and not isinstance(value, bool):
        # an int that cannot be represented as a float would crash every later float() conversion
        return None if math.isfinite(safe_float(value)) else (path, f"<int with {value.bit_length()} bits>")
    if isinstance(value, (dict, list, tuple)) and _depth >= _MAX_DEPTH:
        return (path, "<nesting too deep>")
    if isinstance(value, dict):
        for key, item in value.items():
            found = first_non_finite(item, f"{path}.{key}" if path else str(key), _depth=_depth + 1)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = first_non_finite(item, f"{path}[{index}]", _depth=_depth + 1)
            if found is not None:
                return found
    return None


def reject_non_finite_components(sections: dict[str, list[Any]]) -> None:
    """Raise ``NonFiniteParamError`` for the first non-finite value in any component's params."""
    for section, items in sections.items():
        for index, item in enumerate(items):
            found = first_non_finite(item.params, "params")
            if found is not None:
                raise NonFiniteParamError(f"{section}[{index}].{item.name}.{found[0]}", found[1])
