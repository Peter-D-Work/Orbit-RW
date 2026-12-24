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


class NonFiniteParamError(ValueError):
    """A component parameter contains NaN or infinity."""

    def __init__(self, path: str, value: Any) -> None:
        super().__init__(f"{path} must be a finite number (got {value!r})")
        self.path = path
        self.value = value


def first_non_finite(value: Any, path: str = "", *, _depth: int = 0) -> tuple[str, Any] | None:
    """Return ``(path, value)`` of the first NaN/inf float found, or ``None``."""
    if isinstance(value, float):
        return None if math.isfinite(value) else (path, value)
    if _depth >= _MAX_DEPTH:
        return None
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
