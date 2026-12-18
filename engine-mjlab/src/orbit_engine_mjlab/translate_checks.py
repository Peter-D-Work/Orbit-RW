"""Pure TaskRevision checks used by the mjlab translator (no torch / mjlab / warp)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

from orbit_engine_mjlab.smoke_spec import SpecRejected, ensure_within_root

_MUJOCO_PLANE_FRICTION = 1.0
_FRICTION_TOL = 1e-6
_DT_TOL = 1e-6
DEFAULT_MAX_EPISODE_STEPS = 1000

SUPPORTED_SCENE_RANDOMIZATION_FIELDS: tuple[str, ...] = (
    "friction_range",
    "gravity_z_range",
    "robot_xy_range",
)


@dataclass(frozen=True)
class SceneRandomizationRanges:
    friction_range: tuple[float, float] | None = None
    robot_xy_range: tuple[float, float] | None = None
    gravity_z_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class RewardWeightSchedule:
    target_name: str
    start_weight: float
    end_weight: float
    start_iteration: int
    end_iteration: int
    start_step: int
    end_step: int


def _is_non_empty_range(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, dict, set, str)):
        return len(value) > 0
    return True


def _finite_float(value: Any, *, field_name: str, target: str, code: str = "UNSUPPORTED_BY_ENGINE") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecRejected(code, f"{field_name} must be a finite number (got {value!r})", target)
    numeric = float(value)
    if not math.isfinite(numeric):
        raise SpecRejected(code, f"{field_name} must be a finite number (got {value!r})", target)
    return numeric


def validate_range_pair(
    value: Any,
    *,
    field_name: str,
    target: str | None = None,
    non_negative: bool = False,
    code: str = "UNSUPPORTED_BY_ENGINE",
) -> tuple[float, float]:
    """Validate a finite ``[low, high]`` numeric range with ``low <= high``."""
    err_target = field_name if target is None else target
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise SpecRejected(code, f"{field_name} must be a [low, high] pair", err_target)
    low = _finite_float(value[0], field_name=f"{field_name}[0]", target=err_target, code=code)
    high = _finite_float(value[1], field_name=f"{field_name}[1]", target=err_target, code=code)
    if low > high:
        raise SpecRejected(code, f"{field_name} low ({low}) must be <= high ({high})", err_target)
    if non_negative and low < 0.0:
        raise SpecRejected(code, f"{field_name} low ({low}) must be >= 0.0", err_target)
    return (low, high)


def parse_scale_range(
    value: Any,
    *,
    default: tuple[float, float],
    field_name: str,
) -> tuple[float, float]:
    """Validate a non-negative randomization scale range, falling back to ``default``."""
    if value is None:
        return default
    return validate_range_pair(value, field_name=field_name, target=field_name, non_negative=True)


def parse_scene_randomization(scene: dict[str, Any]) -> SceneRandomizationRanges:
    """Validate ``scene.randomization`` fields and reject unknown keys."""
    randomization = scene.get("randomization")
    if randomization is None:
        return SceneRandomizationRanges()
    if not isinstance(randomization, dict):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "scene.randomization must be an object",
            "scene.randomization",
        )

    unknown_keys = sorted(
        key for key in randomization if key not in SUPPORTED_SCENE_RANDOMIZATION_FIELDS
    )
    for key in unknown_keys:
        if _is_non_empty_range(randomization[key]):
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"mjlab translator does not execute scene.randomization.{key}",
                f"scene.randomization.{key}",
            )

    friction_raw = randomization.get("friction_range")
    friction_range = (
        None
        if friction_raw is None
        else validate_range_pair(
            friction_raw,
            field_name="scene.randomization.friction_range",
            target="scene.randomization.friction_range",
            non_negative=True,
        )
    )

    robot_xy_raw = randomization.get("robot_xy_range")
    robot_xy_range = (
        None
        if robot_xy_raw is None
        else validate_range_pair(
            robot_xy_raw,
            field_name="scene.randomization.robot_xy_range",
            target="scene.randomization.robot_xy_range",
            non_negative=False,
        )
    )

    gravity_z_raw = randomization.get("gravity_z_range")
    gravity_z_range = (
        None
        if gravity_z_raw is None
        else validate_range_pair(
            gravity_z_raw,
            field_name="scene.randomization.gravity_z_range",
            target="scene.randomization.gravity_z_range",
            non_negative=False,
        )
    )

    return SceneRandomizationRanges(
        friction_range=friction_range,
        robot_xy_range=robot_xy_range,
        gravity_z_range=gravity_z_range,
    )


def parse_reward_weight_curriculum(
    params: dict[str, Any],
    *,
    reward_names: set[str] | frozenset[str],
    steps_per_iteration: int,
) -> RewardWeightSchedule:
    """Validate ``reward_weight_curriculum`` params and convert iterations to env steps."""
    target_name = params.get("target_name")
    if not isinstance(target_name, str) or not target_name.strip():
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            "reward_weight_curriculum requires a non-empty target_name",
            "target_name",
        )
    if target_name not in reward_names:
        raise SpecRejected(
            "NAME_MISSING",
            f"reward_weight_curriculum target_name not found in rewards: {target_name}",
            target_name,
        )

    if "start_weight" not in params or params["start_weight"] is None:
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            "reward_weight_curriculum requires start_weight",
            "start_weight",
        )
    if "end_weight" not in params or params["end_weight"] is None:
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            "reward_weight_curriculum requires end_weight",
            "end_weight",
        )
    start_weight = _finite_float(
        params["start_weight"],
        field_name="start_weight",
        target="start_weight",
    )
    end_weight = _finite_float(
        params["end_weight"],
        field_name="end_weight",
        target="end_weight",
    )

    raw_start_iter = params.get("start_iteration", 0)
    if isinstance(raw_start_iter, bool) or not isinstance(raw_start_iter, int) or raw_start_iter < 0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"start_iteration must be a non-negative integer (got {raw_start_iter!r})",
            "start_iteration",
        )
    raw_end_iter = params.get("end_iteration")
    if isinstance(raw_end_iter, bool) or not isinstance(raw_end_iter, int) or raw_end_iter < raw_start_iter:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            (
                f"end_iteration must be an integer >= start_iteration ({raw_start_iter}) "
                f"(got {raw_end_iter!r})"
            ),
            "end_iteration",
        )

    if isinstance(steps_per_iteration, bool) or not isinstance(steps_per_iteration, int) or steps_per_iteration < 1:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"steps_per_iteration must be a positive integer (got {steps_per_iteration!r})",
            "num_steps_per_env",
        )

    return RewardWeightSchedule(
        target_name=target_name,
        start_weight=start_weight,
        end_weight=end_weight,
        start_iteration=raw_start_iter,
        end_iteration=raw_end_iter,
        start_step=raw_start_iter * steps_per_iteration,
        end_step=raw_end_iter * steps_per_iteration,
    )


def compute_curriculum_weight(
    step: int,
    *,
    start_weight: float,
    end_weight: float,
    start_step: int,
    end_step: int,
) -> float:
    """Linearly interpolate a reward weight from ``start_weight`` to ``end_weight``."""
    if step >= end_step:
        return float(end_weight)
    if step <= start_step or end_step <= start_step:
        return float(start_weight)
    alpha = float(step - start_step) / float(end_step - start_step)
    return float(start_weight + alpha * (end_weight - start_weight))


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
    """Validate scene.randomization ranges, reject scene.target, and constrain ground.friction."""
    parse_scene_randomization(scene)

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


def _positive_int(value: Any, *, field_name: str, target: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be a positive integer (got {value!r})",
            target,
        )
    return value


def parse_positive_float(value: Any, *, default: float, field_name: str) -> float:
    """Validate an optional positive finite float, falling back to ``default``."""
    if value is None:
        return float(default)
    numeric = _finite_float(value, field_name=field_name, target=field_name)
    if numeric <= 0.0:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{field_name} must be > 0.0 (got {numeric})",
            field_name,
        )
    return numeric


def resolve_target_body(
    params: dict[str, Any],
    *,
    base_body: str | None,
    bodies: set[str] | frozenset[str],
    component_type: str,
) -> str:
    """Resolve target body from ``params['body_name']`` or fallback ``role_binding.base_body``."""
    raw = params.get("body_name")
    if raw is not None:
        if not isinstance(raw, str) or not raw.strip():
            raise SpecRejected(
                "BINDING_INCOMPLETE",
                f"{component_type} body_name must be a non-empty string",
                f"{component_type}.body_name",
            )
        target_body = raw
    else:
        if not isinstance(base_body, str) or not base_body.strip():
            raise SpecRejected(
                "BINDING_INCOMPLETE",
                f"{component_type} requires body_name or role_binding.base_body",
                f"{component_type}.body_name",
            )
        target_body = base_body

    if target_body not in bodies:
        raise SpecRejected(
            "NAME_MISSING",
            f"{component_type} body not in compiled model: {target_body}",
            target_body,
        )
    return target_body


def resolve_reset_root_body(
    params: dict[str, Any],
    *,
    base_body: str | None,
    root_body: str | None,
    bodies: set[str] | frozenset[str],
) -> str:
    """Validate ``reset_root_state`` body_name; reject non-root bodies explicitly."""
    target_body = resolve_target_body(
        params,
        base_body=base_body,
        bodies=bodies,
        component_type="reset_root_state",
    )
    if root_body is None or target_body != root_body:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            (
                f"reset_root_state can only reset kinematic root body {root_body!r} "
                f"(got {target_body!r})"
            ),
            "reset_root_state.body_name",
        )
    return target_body


def resolve_max_episode_steps(task_revision: dict[str, Any]) -> int:
    """Unify ``scene.reset.max_episode_steps`` and ``time_out.params.max_episode_steps``.

    - If both are explicitly provided and unequal, reject with ``UNSUPPORTED_BY_ENGINE``.
    - If only one is provided, use it.
    - If neither is provided, default to ``DEFAULT_MAX_EPISODE_STEPS`` (1000).
    """
    scene_steps: int | None = None
    scene = task_revision.get("scene")
    if isinstance(scene, dict):
        reset = scene.get("reset")
        if isinstance(reset, dict) and reset.get("max_episode_steps") is not None:
            scene_steps = _positive_int(
                reset["max_episode_steps"],
                field_name="scene.reset.max_episode_steps",
                target="scene.reset.max_episode_steps",
            )

    timeout_steps: int | None = None
    terminations = task_revision.get("terminations") or []
    if isinstance(terminations, list):
        for item in terminations:
            if not isinstance(item, dict) or item.get("component_type") != "time_out":
                continue
            params = item.get("params") or {}
            if not isinstance(params, dict):
                continue
            raw_steps = params.get("max_episode_steps")
            if raw_steps is None:
                continue
            parsed = _positive_int(
                raw_steps,
                field_name="time_out.params.max_episode_steps",
                target="time_out.max_episode_steps",
            )
            if timeout_steps is not None and timeout_steps != parsed:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    (
                        f"conflicting time_out.params.max_episode_steps values: "
                        f"{timeout_steps} != {parsed}"
                    ),
                    "time_out.max_episode_steps",
                )
            timeout_steps = parsed

    if scene_steps is not None and timeout_steps is not None and scene_steps != timeout_steps:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            (
                f"conflicting max_episode_steps: scene.reset.max_episode_steps={scene_steps} "
                f"!= time_out.params.max_episode_steps={timeout_steps}"
            ),
            "scene.reset.max_episode_steps",
        )
    if scene_steps is not None:
        return scene_steps
    if timeout_steps is not None:
        return timeout_steps
    return DEFAULT_MAX_EPISODE_STEPS


def check_constant_reward_gpu_params(params: dict[str, Any]) -> float:
    """Validate ``constant_reward`` params for GPU execution; reject ``inject_non_finite=True``."""
    inject = params.get("inject_non_finite", False)
    if inject is not None and not isinstance(inject, bool):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"constant_reward.inject_non_finite must be a boolean (got {inject!r})",
            "constant_reward.inject_non_finite",
        )
    if inject is True:
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "mjlab translator does not execute constant_reward.inject_non_finite=True (CPU debugger probe only)",
            "constant_reward.inject_non_finite",
        )
    return _finite_float(
        params.get("value", 0.0),
        field_name="constant_reward.value",
        target="constant_reward.value",
    )
