"""Task Schema: builtin MDP registry, controlled plugins, and model contract validation."""

from __future__ import annotations

from orbit_backend.tasks.plugins import PluginLoadError, PluginRef, load_plugin_ref
from orbit_backend.tasks.registry import (
    BUILTIN_COMPONENTS,
    BuiltinComponent,
    TaskSection,
    get_component,
    list_components,
)
from orbit_backend.tasks.validate import (
    TaskValidationResult,
    ValidationItem,
    validate_task_against_model,
)

__all__ = [
    "BUILTIN_COMPONENTS",
    "BuiltinComponent",
    "PluginLoadError",
    "PluginRef",
    "TaskSection",
    "TaskValidationResult",
    "ValidationItem",
    "get_component",
    "list_components",
    "load_plugin_ref",
    "validate_task_against_model",
]
