"""Pure TaskRevision checks used by the mjlab translator (no torch / mjlab / warp)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from orbit_engine_mjlab.smoke_spec import SpecRejected, ensure_within_root

_MUJOCO_PLANE_FRICTION = 1.0
_FRICTION_TOL = 1e-6
_DT_TOL = 1e-6

_RANDOMIZATION_FIELDS: tuple[str, ...] = (
    "friction_range",
    "gravity_z_range",
    "robot_xy_range",
)


def _is_non_empty_range(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, dict, set, str)):
        return len(value) > 0
    return True


def float_pair(value: Any, *, default: tuple[float, float], field_name: str) -> tuple[float, float]:
    if value is None:
        return default
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SpecRejected("UNKNOWN_COMPONENT", f"{field_name} must be a [low, high] pair", field_name)
    return (float(value[0]), float(value[1]))


def resolve_decimation(task_revision: dict[str, Any], *, timestep: float) -> int:
    """Read TaskRevision.decimation and reject control_dt / timestep mismatches."""
    raw = task_revision.get("decimation", 4)
    try:
        decimation = int(raw)
    except (TypeError, ValueError) as exc:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"decimation must be a positive integer (got {raw!r})",
            "decimation",
        ) from exc
    if isinstance(raw, bool) or decimation <= 0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"decimation must be a positive integer (got {raw!r})",
            "decimation",
        )

    control_dt = task_revision.get("control_dt")
    if control_dt is not None:
        try:
            control_dt_f = float(control_dt)
        except (TypeError, ValueError) as exc:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"control_dt must be a finite float (got {control_dt!r})",
                "control_dt",
            ) from exc
        expected = float(timestep) * float(decimation)
        if abs(control_dt_f - expected) > _DT_TOL:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                (
                    f"control_dt={control_dt_f} != timestep*decimation="
                    f"{timestep}*{decimation}={expected}"
                ),
                "decimation",
            )
    return decimation


def reject_unsupported_scene_fields(scene: dict[str, Any]) -> None:
    """Reject scene.randomization ranges and scene.target; constrain ground.friction."""
    randomization = scene.get("randomization")
    if isinstance(randomization, dict):
        ordered_keys = list(_RANDOMIZATION_FIELDS) + sorted(
            key for key in randomization if key not in _RANDOMIZATION_FIELDS
        )
        for key in ordered_keys:
            if key not in randomization:
                continue
            if _is_non_empty_range(randomization[key]):
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"mjlab translator does not execute scene.randomization.{key}",
                    f"scene.randomization.{key}",
                )

    if scene.get("target") is not None:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "mjlab translator does not execute scene.target",
            "scene.target",
        )

    ground = scene.get("ground") or {}
    if isinstance(ground, dict) and ground.get("friction") is not None:
        try:
            friction = float(ground["friction"])
        except (TypeError, ValueError) as exc:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"ground.friction must be a float (got {ground['friction']!r})",
                "scene.ground.friction",
            ) from exc
        # mjlab 1.3.0 TerrainEntityCfg plane has no friction knob; MuJoCo plane default is 1.0.
        if not math.isfinite(friction) or abs(friction - _MUJOCO_PLANE_FRICTION) > _FRICTION_TOL:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                (
                    f"mjlab 1.3.0 cannot set plane friction; only friction={_MUJOCO_PLANE_FRICTION} "
                    f"is accepted (got {friction})"
                ),
                "scene.ground.friction",
            )


def resolve_mjcf_assets_dir(
    compiled_mjcf_path: Path,
    *,
    workspace_root: Path,
    model_assets_dir: Path | None = None,
) -> Path | None:
    """Resolve the model archive root holding external meshes/textures for a compiled MJCF."""
    workspace_resolved = workspace_root.resolve()
    if model_assets_dir is not None:
        resolved = ensure_within_root(
            model_assets_dir,
            workspace_resolved,
            field_name="model_assets_dir",
        )
        return resolved if resolved.is_dir() else None

    # ORBIT stores compiled revisions at models/<model_id>/revisions/<rev_id>/compiled.xml
    # while original meshes/textures remain under models/<model_id>/original/.
    if compiled_mjcf_path.parent.parent.name != "revisions":
        return None
    candidate = compiled_mjcf_path.parent.parent.parent / "original"
    if candidate.is_symlink() or not candidate.is_dir():
        return None
    resolved = candidate.resolve()
    try:
        resolved.relative_to(workspace_resolved)
    except ValueError:
        return None
    return resolved


def collect_mjcf_assets(
    compiled_mjcf_path: Path,
    *,
    workspace_root: Path,
    model_assets_dir: Path | None = None,
) -> dict[str, bytes]:
    """Load non-XML model assets into a relative-path dict for ``mujoco.MjSpec.from_file``."""
    asset_root = resolve_mjcf_assets_dir(
        compiled_mjcf_path,
        workspace_root=workspace_root,
        model_assets_dir=model_assets_dir,
    )
    if asset_root is None:
        return {}

    workspace_resolved = workspace_root.resolve()
    assets: dict[str, bytes] = {}
    for entry in sorted(asset_root.rglob("*")):
        if entry.is_symlink() or not entry.is_file():
            continue
        if entry.suffix.lower() == ".xml":
            continue
        resolved_entry = entry.resolve()
        try:
            resolved_entry.relative_to(asset_root)
            resolved_entry.relative_to(workspace_resolved)
        except ValueError:
            continue
        rel = entry.relative_to(asset_root).as_posix()
        assets[rel] = entry.read_bytes()
    return assets
