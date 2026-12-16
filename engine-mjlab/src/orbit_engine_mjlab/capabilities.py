"""Load and enforce mjlab engine capabilities from ``engine-mjlab/capabilities.json``.

Pure standard library + ``smoke_spec`` (must never import torch, mjlab, or warp).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orbit_engine_mjlab.smoke_spec import BUILTIN_COMPONENT_TYPES, SpecRejected

DEFAULT_CAPABILITIES_PATH = Path(__file__).resolve().parents[2] / "capabilities.json"


@dataclass(frozen=True)
class EngineCapabilities:
    components: frozenset[str]
    plugins: bool
    scene_supported: frozenset[str]
    max_box_obstacles: int
    decimation: int


def _fail_closed(message: str) -> SpecRejected:
    return SpecRejected("UNSUPPORTED_BY_ENGINE", message, "capabilities.json")


def _string_set(raw: Any, *, field_name: str) -> frozenset[str]:
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise _fail_closed(f"capabilities.json field '{field_name}' must be a list of non-empty strings")
    return frozenset(raw)


def load_engine_capabilities(path: Path | None = None) -> EngineCapabilities:
    """Read ``capabilities.json`` and fail closed if missing or malformed."""
    cap_path = DEFAULT_CAPABILITIES_PATH if path is None else Path(path)
    if not cap_path.is_file():
        raise _fail_closed(f"engine capabilities.json is missing: {cap_path}")
    try:
        raw = json.loads(cap_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise _fail_closed(f"failed to read engine capabilities.json: {exc}") from exc
    if not isinstance(raw, dict):
        raise _fail_closed("capabilities.json root must be a JSON object")

    components = _string_set(raw.get("components"), field_name="components")

    plugins = raw.get("plugins")
    if not isinstance(plugins, bool):
        raise _fail_closed("capabilities.json field 'plugins' must be a boolean")

    scene = raw.get("scene")
    if not isinstance(scene, dict):
        raise _fail_closed("capabilities.json field 'scene' must be a JSON object")
    scene_supported = _string_set(scene.get("supported"), field_name="scene.supported")

    max_obstacles = scene.get("max_box_obstacles")
    if isinstance(max_obstacles, bool) or not isinstance(max_obstacles, int) or max_obstacles < 0:
        raise _fail_closed("capabilities.json field 'scene.max_box_obstacles' must be a non-negative integer")

    decimation = raw.get("decimation")
    if isinstance(decimation, bool) or not isinstance(decimation, int) or decimation <= 0:
        raise _fail_closed("capabilities.json field 'decimation' must be a positive integer")

    return EngineCapabilities(
        components=components,
        plugins=plugins,
        scene_supported=scene_supported,
        max_box_obstacles=max_obstacles,
        decimation=decimation,
    )


def require_supported_component(
    component_type: str,
    *,
    capabilities: EngineCapabilities | None = None,
    capabilities_path: Path | None = None,
) -> None:
    """Reject unsupported builtin components, plugins, and unknown components."""
    caps = capabilities if capabilities is not None else load_engine_capabilities(capabilities_path)
    if component_type.startswith("plugin://"):
        if not caps.plugins:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                "plugin components are not executed by the mjlab translator",
                component_type,
            )
        return
    if component_type not in BUILTIN_COMPONENT_TYPES:
        raise SpecRejected(
            "UNKNOWN_COMPONENT",
            f"component_type not in builtin registry: {component_type}",
            component_type,
        )
    if component_type not in caps.components:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"mjlab translator does not support component_type: {component_type}",
            component_type,
        )
