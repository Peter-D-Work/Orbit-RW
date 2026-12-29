"""Pure rules for observation noise, delay, IMU mounting error and critic terms (ORW-80).

This file is kept identical in ``backend/src/orbit_backend/tasks/observation_params.py`` and
``engine-mjlab/src/orbit_engine_mjlab/observation_params.py``;
``backend/tests/fixtures/observation_param_cases.json`` is the shared boundary table.

Any observation field may carry ``params.noise: [lo, hi]`` (additive uniform) and
``params.delay: {min_lag, max_lag, update_period, per_env, hold_prob}`` (control steps). Only
student and teacher contracts may: the critic is clean. A group is corrupted when one of its
fields has noise.

Must stay free of ``torch`` / ``mjlab`` / ``warp`` / ``mujoco`` imports.
"""

from __future__ import annotations

import copy
from typing import Any

from .gait_params import _MAX, _number

# IMU component -> the clean component it corresponds to.
IMU_COMPONENTS: dict[str, str] = {
    "imu_ang_vel": "base_ang_vel",
    "imu_projected_gravity": "projected_gravity",
}
# The effective value of both Replica HD1910 runs.
IMU_DEFAULT_MAX_MISALIGNMENT_DEG = 6.0
# Foot component -> (scene sensor it reads, name list on that sensor, values per name).
FOOT_COMPONENTS: dict[str, tuple[str, str, int]] = {
    "foot_height": ("foot_height", "site_names", 1),
    "foot_air_time": ("feet_contact", "geom_names", 1),
    "foot_contact": ("feet_contact", "geom_names", 1),
    "foot_contact_forces": ("feet_contact", "geom_names", 3),
}
# Params that only shape training inputs; they are not part of an exported policy contract.
TRAINING_ONLY_PARAMS = ("noise", "delay", "max_misalignment_deg")
CORRUPTIBLE_ROLES = frozenset({"student", "teacher"})
PRIVILEGED_ROLES = frozenset({"critic", "privileged"})

# Scene flags (``scene.randomization``); both default to off, i.e. clean inputs.
EVALUATION_CORRUPTION_FLAG = "observation_corruption"
TEACHER_CORRUPTION_FLAG = "teacher_observation_corruption"
CORRUPTION_FLAGS = (EVALUATION_CORRUPTION_FLAG, TEACHER_CORRUPTION_FLAG)

_DELAY_DEFAULTS: dict[str, Any] = {
    "min_lag": 0,
    "max_lag": 0,
    "update_period": 0,
    "per_env": True,
    "hold_prob": 0.0,
}
_MAX_LAG = 100
_MAX_UPDATE_PERIOD = 100_000


def _int_in(value: Any, high: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= high


def check_observation_params(ctype: str, params: Any) -> tuple[str, str] | None:
    """First problem with the corruption params of one field as ``(key, message)``, or None."""
    if not isinstance(params, dict):
        return None
    noise = params.get("noise")
    if noise is not None:
        if (
            not isinstance(noise, (list, tuple))
            or len(noise) != 2
            or not all(_number(item, -_MAX) and item <= _MAX for item in noise)
            or not noise[0] < noise[1]
        ):
            return "noise", "noise must be [low, high] finite numbers with low < high"
    delay = params.get("delay")
    if delay is not None:
        if not isinstance(delay, dict):
            return "delay", "delay must be an object"
        unknown = sorted(str(key) for key in delay if key not in _DELAY_DEFAULTS)
        if unknown:
            return "delay", f"unknown delay key(s): {', '.join(unknown)}"
        if "max_lag" not in delay:
            return "delay", "delay.max_lag is required"
        values = {**_DELAY_DEFAULTS, **delay}
        for key, high in (("min_lag", _MAX_LAG), ("max_lag", _MAX_LAG), ("update_period", _MAX_UPDATE_PERIOD)):
            if not _int_in(values[key], high):
                return "delay", f"delay.{key} must be an integer in [0, {high}]"
        if values["min_lag"] > values["max_lag"]:
            return "delay", "delay.min_lag must be <= delay.max_lag"
        if not isinstance(values["per_env"], bool):
            return "delay", "delay.per_env must be a boolean"
        if not (_number(values["hold_prob"], 0.0) and values["hold_prob"] <= 1.0):
            return "delay", "delay.hold_prob must be in [0, 1]"
    angle = params.get("max_misalignment_deg")
    if angle is not None:
        if ctype not in IMU_COMPONENTS:
            return "max_misalignment_deg", f"max_misalignment_deg is only valid on {', '.join(IMU_COMPONENTS)}"
        if not (_number(angle, 0.0) and angle <= 180.0):
            return "max_misalignment_deg", "max_misalignment_deg must be in [0, 180]"
    return None


def delay_settings(params: dict[str, Any]) -> dict[str, Any] | None:
    """Effective delay of an already checked field, or None when it has no delay."""
    delay = params.get("delay")
    if delay is None or delay.get("max_lag", 0) <= 0:
        return None
    return {**_DELAY_DEFAULTS, **delay, "hold_prob": float(delay.get("hold_prob", 0.0))}


def misalignment_deg(params: dict[str, Any]) -> float:
    value = params.get("max_misalignment_deg")
    return IMU_DEFAULT_MAX_MISALIGNMENT_DEG if value is None else float(value)


def foot_dim(ctype: str, sensors: Any) -> int | None:
    """Observation width of a foot component from ``scene.sensors``, or None if unresolvable."""
    sensor_name, key, per_name = FOOT_COMPONENTS[ctype]
    sensor = sensors.get(sensor_name) if isinstance(sensors, dict) else None
    names = sensor.get(key) if isinstance(sensor, dict) else None
    return per_name * len(names) if isinstance(names, (list, tuple)) and names else None


def check_observation_contracts(contracts: list[dict[str, Any]], *, sensors: Any) -> tuple[str, str] | None:
    """First ORW-80 problem across resolved contracts as ``(target, message)``, or None."""
    for index, contract in enumerate(contracts):
        if not isinstance(contract, dict):
            continue
        role = str(contract.get("role") or "")
        angles: dict[str, float] = {}
        for field in contract.get("fields") or []:
            if not isinstance(field, dict):
                continue
            ctype = str(field.get("component_type") or "")
            params = field.get("params")
            params = params if isinstance(params, dict) else {}
            target = f"observation_contracts[{index}].{field.get('name') or ctype}"
            problem = check_observation_params(ctype, params)
            if problem is not None:
                return f"{target}.params.{problem[0]}", problem[1]
            if role not in CORRUPTIBLE_ROLES:
                corrupting = [key for key in ("noise", "delay") if params.get(key) is not None]
                if ctype in IMU_COMPONENTS:
                    corrupting.append(ctype)
                if corrupting:
                    return target, (
                        f"{', '.join(corrupting)} is only allowed on student and teacher contracts, "
                        f"not {role!r}; declare observation_contracts with a clean one"
                    )
            if ctype in IMU_COMPONENTS:
                body = str(params.get("body_name") or "")
                if angles.setdefault(body, misalignment_deg(params)) != misalignment_deg(params):
                    return f"{target}.params.max_misalignment_deg", (
                        "the IMU terms of one body share a mounting error and must use the same "
                        "max_misalignment_deg"
                    )
            if ctype in FOOT_COMPONENTS and foot_dim(ctype, sensors) is None:
                sensor_name = FOOT_COMPONENTS[ctype][0]
                return f"scene.sensors.{sensor_name}", f"{ctype} requires scene.sensors.{sensor_name}"
    return None


def nominal_field(field: dict[str, Any]) -> dict[str, Any]:
    """The field without randomness: no noise or mounting error; a constant lag is kept.

    A random lag collapses to ``min_lag``. A constant lag (``min_lag == max_lag``) is sensor
    latency the policy was trained with, so it stays. ``joint_pos.biased`` is untouched: it is an
    explicit setting, and evaluation leaves it to the ORW-83 ``domain_randomization`` flag.
    """
    out = copy.deepcopy(field)
    ctype = str(out.get("component_type") or "")
    params = out.get("params")
    if not isinstance(params, dict):
        params = {}
    params.pop("noise", None)
    delay = params.get("delay")
    if isinstance(delay, dict) and check_observation_params(ctype, {"delay": delay}) is None:
        low = delay.get("min_lag", 0)
        if low <= 0:
            params.pop("delay")
        else:
            params["delay"] = {**delay, "max_lag": low}
    if ctype in IMU_COMPONENTS:
        params["max_misalignment_deg"] = 0.0
    out["params"] = params
    return out


def corruption_enabled(scene: Any, flag: str) -> bool:
    randomization = scene.get("randomization") if isinstance(scene, dict) else None
    return isinstance(randomization, dict) and randomization.get(flag) is True


def _has_corruption(field: Any) -> bool:
    if not isinstance(field, dict):
        return False
    params = field.get("params")
    params = params if isinstance(params, dict) else {}
    return (
        str(field.get("component_type") or "") in IMU_COMPONENTS
        or params.get("noise") is not None
        or params.get("delay") is not None
    )


def nominal_fields(fields: list[Any]) -> list[Any]:
    """``nominal_field`` for each field that has something to remove; others are untouched."""
    return [nominal_field(field) if _has_corruption(field) else field for field in fields]


def privileged_fields(fields: list[Any]) -> list[Any]:
    """Fields as a privileged group reads them: true state, so no noise, delay, bias or mounting error."""
    out: list[Any] = []
    for field in fields:
        params = field.get("params") if isinstance(field, dict) else None
        params = params if isinstance(params, dict) else {}
        ctype = str(field.get("component_type") or "") if isinstance(field, dict) else ""
        if ctype not in IMU_COMPONENTS and not {"noise", "delay", "biased"} & set(params):
            out.append(field)
            continue
        clean = {k: v for k, v in params.items() if k not in ("noise", "delay", "biased")}
        if ctype in IMU_COMPONENTS:
            clean["max_misalignment_deg"] = 0.0
        out.append({**field, "params": clean})
    return out


def nominal_observations(task: dict[str, Any]) -> dict[str, Any]:
    """The task with clean observations for evaluation and export.

    ``scene.randomization.observation_corruption: true`` keeps the configured inputs.
    """
    if corruption_enabled(task.get("scene"), EVALUATION_CORRUPTION_FLAG):
        return task
    nominal = copy.deepcopy(task)
    if isinstance(nominal.get("observations"), list):
        nominal["observations"] = nominal_fields(nominal["observations"])
    for contract in nominal.get("observation_contracts") or []:
        if isinstance(contract, dict) and isinstance(contract.get("fields"), list):
            contract["fields"] = nominal_fields(contract["fields"])
    return nominal


def _comparable(field: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    ctype = str(field.get("component_type") or "")
    params = semantic_params(field.get("params"))
    rest = {k: v for k, v in params.items() if k != "biased" and v is not None}
    return str(field.get("name") or ctype), semantic_type(ctype), rest


def teacher_reads_student_group(task: dict[str, Any], teacher_fields: Any, student_fields: Any) -> bool:
    """Whether a distillation teacher should be fed the student's (corrupted) actor tensor.

    Replica labels actions from the observations the student collected. That needs
    ``teacher_observation_corruption`` and a teacher contract with the student's fields in the
    same order, ignoring the corruption params themselves.
    """
    if not corruption_enabled(task.get("scene"), TEACHER_CORRUPTION_FLAG):
        return False
    teacher = [item for item in teacher_fields or [] if isinstance(item, dict)]
    student = [item for item in student_fields or [] if isinstance(item, dict)]
    return bool(teacher) and [_comparable(f) for f in teacher] == [_comparable(f) for f in student]


def semantic_type(ctype: str) -> str:
    """The quantity a field observes: ``imu_*`` components map to their clean component."""
    return IMU_COMPONENTS.get(ctype, ctype)


def semantic_params(params: Any) -> dict[str, Any]:
    """Field params that define what is observed; sensor errors are compared by ``sensor_mismatch``."""
    params = params if isinstance(params, dict) else {}
    return {k: v for k, v in params.items() if k not in TRAINING_ONLY_PARAMS and k != "biased"}


def _sensor_errors(field: dict[str, Any]) -> dict[str, Any]:
    """The persistent sensor errors of a field: lag range, mounting error angle and encoder bias."""
    params = field.get("params")
    params = params if isinstance(params, dict) else {}
    delay = params.get("delay")
    lag = (0, 0)
    if isinstance(delay, dict):
        lag = (delay.get("min_lag", 0), delay.get("max_lag", 0))
    imu = str(field.get("component_type") or "") in IMU_COMPONENTS
    return {
        "delay": lag,
        "max_misalignment_deg": misalignment_deg(params) if imu else 0.0,
        "biased": params.get("biased") is True,
    }


def sensor_mismatch(trained: dict[str, Any], other: dict[str, Any]) -> str | None:
    """Why ``other`` cannot reuse weights trained on ``trained``, or None.

    A lag, mounting error or encoder bias that ``trained`` declares must be the same on ``other``:
    it records how the weights were trained. An undeclared one makes no claim, because teacher
    contracts usually describe the signal only (exported manifests carry no noise, delay or
    mounting error). Noise is zero-mean per step and never compared.
    """
    declared, actual = _sensor_errors(trained), _sensor_errors(other)
    for key, value in declared.items():
        if value not in ((0, 0), 0.0, False) and value != actual[key]:
            return f"{key} {value!r} vs {actual[key]!r}"
    return None


def export_contract(contract: dict[str, Any]) -> dict[str, Any]:
    """A policy input contract without the training-only params."""
    fields = contract.get("fields")
    if not isinstance(fields, list):
        return contract
    return {**contract, "fields": [export_field(field) for field in fields]}


def export_field(field: Any) -> Any:
    """A policy-contract field without the training-only params."""
    if not isinstance(field, dict) or not isinstance(field.get("params"), dict):
        return field
    params = {k: v for k, v in field["params"].items() if k not in TRAINING_ONLY_PARAMS}
    return field if len(params) == len(field["params"]) else {**field, "params": params}


__all__ = [
    "CORRUPTIBLE_ROLES",
    "CORRUPTION_FLAGS",
    "EVALUATION_CORRUPTION_FLAG",
    "FOOT_COMPONENTS",
    "IMU_COMPONENTS",
    "IMU_DEFAULT_MAX_MISALIGNMENT_DEG",
    "PRIVILEGED_ROLES",
    "TEACHER_CORRUPTION_FLAG",
    "TRAINING_ONLY_PARAMS",
    "check_observation_contracts",
    "check_observation_params",
    "corruption_enabled",
    "delay_settings",
    "export_contract",
    "export_field",
    "foot_dim",
    "misalignment_deg",
    "nominal_field",
    "nominal_fields",
    "nominal_observations",
    "privileged_fields",
    "semantic_params",
    "semantic_type",
    "sensor_mismatch",
    "teacher_reads_student_group",
]
