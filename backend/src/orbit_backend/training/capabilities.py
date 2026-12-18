"""Control-plane engine capability gate (reads ``engine-mjlab/capabilities.json`` only).

Must never import ``orbit_engine_mjlab``, ``torch``, ``mjlab``, or ``warp``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from orbit_backend.envdiag.service import resolve_engine_root
from orbit_backend.tasks.registry import BUILTIN_COMPONENTS, TASK_SECTIONS
from orbit_backend.tasks.scene import default_task_scene

_RANDOMIZATION_FIELDS: tuple[str, ...] = (
    "friction_range",
    "gravity_z_range",
    "robot_xy_range",
)

SUPPORTED_ALGORITHM_KINDS: frozenset[str] = frozenset({"rsl_rl_ppo"})
SUPPORTED_PPO_HYPERPARAMETERS: frozenset[str] = frozenset(
    {
        "learning_rate",
        "num_steps_per_env",
        "clip_param",
    }
)
_ALLOWED_ALGORITHM_TOP_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "algorithm",
        "hyperparameters",
    }
)


@dataclass(frozen=True)
class CapabilityRejection:
    code: str
    message: str
    target: str

    def as_error(self) -> dict[str, str]:
        return {
            "code": self.code,
            "message": self.message,
            "target": self.target,
        }


@dataclass(frozen=True)
class EngineCapabilities:
    components: frozenset[str]
    plugins: bool
    scene_supported: frozenset[str]
    max_box_obstacles: int
    decimation: int


class CapabilitiesLoadError(Exception):
    def __init__(self, rejection: CapabilityRejection) -> None:
        super().__init__(rejection.message)
        self.rejection = rejection


def resolve_capabilities_path(*, engine_root: Path | None = None) -> Path | None:
    root = resolve_engine_root(configured=engine_root)
    if root is None:
        return None
    return root / "capabilities.json"


def _fail_closed(message: str) -> CapabilitiesLoadError:
    return CapabilitiesLoadError(
        CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=message,
            target="capabilities.json",
        )
    )


def _string_set(raw: Any, *, field_name: str) -> frozenset[str]:
    if not isinstance(raw, list) or not all(isinstance(item, str) and item.strip() for item in raw):
        raise _fail_closed(f"capabilities.json field '{field_name}' must be a list of non-empty strings")
    return frozenset(raw)


def load_engine_capabilities(
    *,
    engine_root: Path | None = None,
    capabilities_path: Path | None = None,
) -> EngineCapabilities:
    """Load ``engine-mjlab/capabilities.json`` and fail closed on missing/invalid file."""
    path = capabilities_path if capabilities_path is not None else resolve_capabilities_path(engine_root=engine_root)
    if path is None or not path.is_file():
        raise _fail_closed(f"engine capabilities.json is missing: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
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


def _is_non_empty_range(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, dict, set, str)):
        return len(value) > 0
    return True


def _float_differs(value: Any, default: float) -> bool:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return True
    if not math.isfinite(numeric):
        return True
    return not math.isclose(numeric, default, rel_tol=0.0, abs_tol=1e-9)


def check_task_capabilities(
    task_snapshot: dict[str, Any],
    *,
    engine_root: Path | None = None,
    capabilities_path: Path | None = None,
) -> CapabilityRejection | None:
    """Validate that a task snapshot only uses components and scene fields executed by mjlab."""
    try:
        caps = load_engine_capabilities(
            engine_root=engine_root,
            capabilities_path=capabilities_path,
        )
    except CapabilitiesLoadError as exc:
        return exc.rejection

    timeout_steps: int | None = None
    for section in TASK_SECTIONS:
        items = task_snapshot.get(section) or []
        if not isinstance(items, list):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=f"task section '{section}' must be a list",
                target=section,
            )
        for item in items:
            if not isinstance(item, dict):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=f"component in '{section}' must be an object",
                    target=section,
                )
            ctype = str(item.get("component_type") or "")
            if not ctype:
                return CapabilityRejection(
                    code="UNKNOWN_COMPONENT",
                    message=f"component in '{section}' is missing component_type",
                    target=section,
                )
            if ctype.startswith("plugin://"):
                if not caps.plugins:
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message=f"mjlab engine does not execute plugin component: {ctype}",
                        target=ctype,
                    )
                continue
            if ctype not in BUILTIN_COMPONENTS:
                return CapabilityRejection(
                    code="UNKNOWN_COMPONENT",
                    message=f"component_type not in builtin registry: {ctype}",
                    target=ctype,
                )
            if ctype not in caps.components:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=f"mjlab engine does not support component_type: {ctype}",
                    target=ctype,
                )
            params = item.get("params")
            if isinstance(params, dict):
                if ctype == "constant_reward":
                    inject = params.get("inject_non_finite", False)
                    if inject is not None and not isinstance(inject, bool):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="constant_reward.inject_non_finite must be a boolean",
                            target="constant_reward.inject_non_finite",
                        )
                    if inject is True:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=(
                                "mjlab engine does not execute constant_reward.inject_non_finite=True "
                                "(CPU debugger probe only)"
                            ),
                            target="constant_reward.inject_non_finite",
                        )
                elif ctype == "undesired_contacts":
                    raw_thresh = params.get("force_threshold")
                    if raw_thresh is not None and not _is_positive_finite_number(raw_thresh):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="undesired_contacts.force_threshold must be a positive finite number",
                            target="undesired_contacts.force_threshold",
                        )
                elif ctype == "time_out":
                    raw_steps = params.get("max_episode_steps")
                    if raw_steps is not None:
                        if not _is_positive_int(raw_steps):
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message="time_out.params.max_episode_steps must be a positive integer",
                                target="time_out.max_episode_steps",
                            )
                        if timeout_steps is not None and timeout_steps != raw_steps:
                            return CapabilityRejection(
                                code="UNSUPPORTED_BY_ENGINE",
                                message=(
                                    f"conflicting time_out.params.max_episode_steps values: "
                                    f"{timeout_steps} != {raw_steps}"
                                ),
                                target="time_out.max_episode_steps",
                            )
                        timeout_steps = raw_steps

    scene = task_snapshot.get("scene")
    if isinstance(scene, dict):
        defaults = default_task_scene()

        ground = scene.get("ground")
        friction_supported = (
            "ground.friction" in caps.scene_supported or "scene.ground.friction" in caps.scene_supported
        )
        if isinstance(ground, dict) and ground.get("friction") is not None:
            if friction_supported:
                # mjlab 1.3.0 plane terrain has no friction knob; only MuJoCo default 1.0 is executable.
                if _float_differs(ground["friction"], 1.0):
                    return CapabilityRejection(
                        code="UNSUPPORTED_BY_ENGINE",
                        message=(
                            f"mjlab 1.3.0 can only execute ground.friction=1.0 "
                            f"(got {ground['friction']})"
                        ),
                        target="scene.ground.friction",
                    )
            elif _float_differs(ground["friction"], defaults.ground.friction):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        f"mjlab engine does not execute ground.friction={ground['friction']} "
                        f"(default {defaults.ground.friction})"
                    ),
                    target="scene.ground.friction",
                )

        randomization = scene.get("randomization")
        if isinstance(randomization, dict):
            all_randomization_supported = (
                "scene.randomization" in caps.scene_supported
                or "randomization" in caps.scene_supported
            )
            ordered_keys = list(_RANDOMIZATION_FIELDS) + sorted(
                key for key in randomization if key not in _RANDOMIZATION_FIELDS
            )
            for key in ordered_keys:
                if key not in randomization:
                    continue
                val = randomization[key]
                key_supported = (
                    all_randomization_supported
                    or f"scene.randomization.{key}" in caps.scene_supported
                    or f"randomization.{key}" in caps.scene_supported
                )
                if not key_supported:
                    if _is_non_empty_range(val):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"mjlab engine does not execute scene.randomization.{key}",
                            target=f"scene.randomization.{key}",
                        )
                    continue
                if val is not None:
                    if not isinstance(val, (list, tuple)) or len(val) != 2:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"scene.randomization.{key} must be a [low, high] pair",
                            target=f"scene.randomization.{key}",
                        )
                    raw_low, raw_high = val[0], val[1]
                    if (
                        isinstance(raw_low, bool)
                        or isinstance(raw_high, bool)
                        or not isinstance(raw_low, (int, float))
                        or not isinstance(raw_high, (int, float))
                    ):
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"scene.randomization.{key} bounds must be finite numbers",
                            target=f"scene.randomization.{key}",
                        )
                    low, high = float(raw_low), float(raw_high)
                    if not (math.isfinite(low) and math.isfinite(high)) or low > high:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message=f"scene.randomization.{key} must have finite low <= high",
                            target=f"scene.randomization.{key}",
                        )
                    if key == "friction_range" and low < 0.0:
                        return CapabilityRejection(
                            code="UNSUPPORTED_BY_ENGINE",
                            message="scene.randomization.friction_range low must be >= 0.0",
                            target="scene.randomization.friction_range",
                        )

        if (
            "target" not in caps.scene_supported
            and "scene.target" not in caps.scene_supported
            and scene.get("target") is not None
        ):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message="mjlab engine does not execute scene.target",
                target="scene.target",
            )

        reset = scene.get("reset")
        if (
            "reset.fall_height" not in caps.scene_supported
            and "scene.reset.fall_height" not in caps.scene_supported
            and isinstance(reset, dict)
            and reset.get("fall_height") is not None
            and _float_differs(reset["fall_height"], defaults.reset.fall_height)
        ):
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=(
                    f"mjlab engine does not execute reset.fall_height={reset['fall_height']} "
                    f"(default {defaults.reset.fall_height})"
                ),
                target="scene.reset.fall_height",
            )
        if isinstance(reset, dict) and reset.get("max_episode_steps") is not None:
            scene_steps = reset["max_episode_steps"]
            if not _is_positive_int(scene_steps):
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message="scene.reset.max_episode_steps must be a positive integer",
                    target="scene.reset.max_episode_steps",
                )
            if timeout_steps is not None and scene_steps != timeout_steps:
                return CapabilityRejection(
                    code="UNSUPPORTED_BY_ENGINE",
                    message=(
                        f"conflicting max_episode_steps: scene.reset.max_episode_steps={scene_steps} "
                        f"!= time_out.params.max_episode_steps={timeout_steps}"
                    ),
                    target="scene.reset.max_episode_steps",
                )

        obstacles = scene.get("obstacles")
        if isinstance(obstacles, list) and len(obstacles) > caps.max_box_obstacles:
            return CapabilityRejection(
                code="UNSUPPORTED_BY_ENGINE",
                message=(
                    f"mjlab engine supports at most {caps.max_box_obstacles} box obstacles "
                    f"(got {len(obstacles)})"
                ),
                target="scene.obstacles",
            )

    return None


def _is_positive_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    numeric = float(value)
    return math.isfinite(numeric) and numeric > 0.0


def _is_positive_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value >= 1


def check_algorithm_profile(
    algorithm_payload: dict[str, Any] | None,
    *,
    save_interval: int | None = None,
) -> CapabilityRejection | None:
    """Validate AlgorithmProfile hyperparameters and save_interval before engine launch.

    Rejects unknown hyperparameter keys with ``UNSUPPORTED_BY_ENGINE`` rather than
    silently ignoring them.
    """
    if not isinstance(algorithm_payload, dict):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm profile must be an object",
            target="algorithm",
        )

    unknown_top = sorted(key for key in algorithm_payload if key not in _ALLOWED_ALGORITHM_TOP_KEYS)
    if unknown_top:
        key = unknown_top[0]
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"mjlab engine does not support algorithm profile field '{key}'",
            target=f"algorithm.{key}",
        )

    algo_kind = algorithm_payload.get("algorithm")
    if algo_kind is not None and (
        not isinstance(algo_kind, str) or algo_kind not in SUPPORTED_ALGORITHM_KINDS
    ):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=f"mjlab engine does not support algorithm '{algo_kind}'",
            target="algorithm.algorithm",
        )

    hparams = algorithm_payload.get("hyperparameters")
    if hparams is None:
        hparams = {}
    elif not isinstance(hparams, dict):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameters must be an object",
            target="algorithm.hyperparameters",
        )

    unknown_keys = sorted(key for key in hparams if key not in SUPPORTED_PPO_HYPERPARAMETERS)
    if unknown_keys:
        key = unknown_keys[0]
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message=(
                f"mjlab PPO runner does not support algorithm hyperparameter '{key}' "
                f"(supported: {', '.join(sorted(SUPPORTED_PPO_HYPERPARAMETERS))})"
            ),
            target=f"algorithm.hyperparameters.{key}",
        )

    if "learning_rate" in hparams and not _is_positive_finite_number(hparams["learning_rate"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'learning_rate' must be a positive finite number",
            target="algorithm.hyperparameters.learning_rate",
        )

    if "clip_param" in hparams and not _is_positive_finite_number(hparams["clip_param"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'clip_param' must be a positive finite number",
            target="algorithm.hyperparameters.clip_param",
        )

    if "num_steps_per_env" in hparams and not _is_positive_int(hparams["num_steps_per_env"]):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="algorithm hyperparameter 'num_steps_per_env' must be a positive integer",
            target="algorithm.hyperparameters.num_steps_per_env",
        )

    if save_interval is not None and not _is_positive_int(save_interval):
        return CapabilityRejection(
            code="UNSUPPORTED_BY_ENGINE",
            message="save_interval must be a positive integer",
            target="save_interval",
        )

    return None
