"""Shared core for ORBIT's Blender workspace workflow.

This package has no ``bpy`` and no ``orbit_backend`` dependencies, so the same
code can run inside the backend process and inside Blender's Python.

Importing ``orbit_blender`` (or ``manifest``, ``profile``, ``workspace``)
never imports MuJoCo. The optional :mod:`orbit_blender.mjcf` module builds
scene manifest v2 from an MjSpec/MjModel and requires ``mujoco``.
"""

from __future__ import annotations

from . import addon, manifest, patch, paths, profile, workspace
from .errors import (
    ManifestValidationError,
    OrbitBlenderError,
    PatchStaleError,
    PatchValidationError,
    ProfileValidationError,
    WorkspaceValidationError,
)

__version__ = "0.1.0"

__all__ = [
    "ManifestValidationError",
    "OrbitBlenderError",
    "PatchStaleError",
    "PatchValidationError",
    "ProfileValidationError",
    "WorkspaceValidationError",
    "__version__",
    "addon",
    "manifest",
    "patch",
    "paths",
    "profile",
    "workspace",
]
