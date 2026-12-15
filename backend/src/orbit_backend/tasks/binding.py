"""Task role bindings: map abstract MDP roles onto model structure names (PET-55).

Bindings are stored on ``TaskRevision``. Existence / type / dimension checks run
against an ``extract_structure`` catalog — never by re-parsing MJCF.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import Field, field_validator

from orbit_backend.domain import DomainModel, TaskRevision

BindingStatus = Literal["unbound", "valid", "invalid"]

_BASE_BODY_HINTS = ("base", "trunk", "pelvis", "torso", "root")


class TaskRoleBinding(DomainModel):
    """Concrete model entity names filling abstract task roles."""

    model_revision_id: str | None = None
    base_body: str | None = None
    controlled_joints: list[str] = Field(default_factory=list)
    actuators: list[str] = Field(default_factory=list)
    contact_bodies: list[str] = Field(default_factory=list)
    pose_sensors: list[str] = Field(default_factory=list)
    target_sites: list[str] = Field(default_factory=list)

    @field_validator(
        "controlled_joints",
        "actuators",
        "contact_bodies",
        "pose_sensors",
        "target_sites",
        mode="before",
    )
    @classmethod
    def _coerce_name_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("role binding name lists must be arrays of strings")
        names: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("role binding names must be non-empty strings")
            names.append(item.strip())
        if len(names) != len(set(names)):
            raise ValueError("role binding name lists must not contain duplicates")
        return names

    @field_validator("base_body", mode="before")
    @classmethod
    def _coerce_base_body(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("base_body must be a string or null")
        cleaned = value.strip()
        return cleaned or None


@dataclass(frozen=True)
class BindingDiagnostic:
    level: Literal["ERROR", "WARNING"]
    code: str
    message: str
    target: str

    def as_dict(self) -> dict[str, str]:
        return {
            "level": self.level,
            "code": self.code,
            "message": self.message,
            "target": self.target,
        }


@dataclass(frozen=True)
class BindingEvaluation:
    status: BindingStatus
    diagnostics: list[BindingDiagnostic] = field(default_factory=list)
    suggestions: dict[str, Any] = field(default_factory=dict)
    observation_dim: int | None = None
    action_dim: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "diagnostics": [item.as_dict() for item in self.diagnostics],
            "suggestions": dict(self.suggestions),
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
        }


class BindingValidationError(Exception):
    """Raised when a role binding cannot be saved against a model revision."""

    code = "ROLE_BINDING_INVALID"
    http_status = 422

    def __init__(self, evaluation: BindingEvaluation) -> None:
        messages = [item.message for item in evaluation.diagnostics if item.level == "ERROR"]
        message = "; ".join(messages) if messages else "role binding invalid"
        self.evaluation = evaluation
        self.diagnostics = [item.as_dict() for item in evaluation.diagnostics]
        Exception.__init__(self, message)


def default_task_role_binding() -> TaskRoleBinding:
    return TaskRoleBinding()


def binding_to_hash_dict(binding: TaskRoleBinding) -> dict[str, Any]:
    return binding.model_dump(mode="json")


def is_binding_empty(binding: TaskRoleBinding) -> bool:
    return (
        binding.base_body is None
        and not binding.controlled_joints
        and not binding.actuators
        and not binding.contact_bodies
        and not binding.pose_sensors
        and not binding.target_sites
    )


def suggest_role_binding(model_structure: dict[str, Any]) -> dict[str, Any]:
    """Name/type heuristics for the binding UI — caller may override."""
    bodies = _named_list(model_structure.get("bodies"))
    joints = [
        str(item.get("name") or "")
        for item in model_structure.get("joints") or []
        if isinstance(item, dict) and item.get("name") and item.get("type") == "hinge"
    ]
    actuators = _named_list(model_structure.get("actuators"))
    sensors = _named_list(model_structure.get("sensors"))
    sites = _named_list(model_structure.get("sites"))
    contact_bodies = bodies[:]  # bodies that can participate in contact roles

    base_body: str | None = None
    lowered = {name: name.lower() for name in bodies}
    for hint in _BASE_BODY_HINTS:
        for name, low in lowered.items():
            if hint in low:
                base_body = name
                break
        if base_body is not None:
            break
    if base_body is None and bodies:
        base_body = bodies[0]

    pose_sensors = [
        name
        for name in sensors
        if any(token in name.lower() for token in ("pos", "quat", "orient", "frame", "pose"))
    ]
    if not pose_sensors:
        pose_sensors = sensors[:]

    return {
        "base_body": base_body,
        "controlled_joints": joints,
        "actuators": actuators,
        "contact_bodies": contact_bodies,
        "pose_sensors": pose_sensors,
        "target_sites": sites,
    }


def evaluate_role_binding(
    binding: TaskRoleBinding,
    model_structure: dict[str, Any],
    *,
    task: TaskRevision | None = None,
    observation_dim: int | None = None,
    action_dim: int | None = None,
) -> BindingEvaluation:
    """Check existence, type, and obs/action dimension consistency."""
    suggestions = suggest_role_binding(model_structure)
    if is_binding_empty(binding):
        return BindingEvaluation(
            status="unbound",
            diagnostics=[],
            suggestions=suggestions,
            observation_dim=observation_dim,
            action_dim=action_dim,
        )

    diagnostics: list[BindingDiagnostic] = []
    bodies = set(_named_list(model_structure.get("bodies")))
    joints = set(_named_list(model_structure.get("joints")))
    hinge_joints = {
        str(item.get("name") or "")
        for item in model_structure.get("joints") or []
        if isinstance(item, dict) and item.get("name") and item.get("type") == "hinge"
    }
    actuators = set(_named_list(model_structure.get("actuators")))
    sensors = set(_named_list(model_structure.get("sensors")))
    sites = set(_named_list(model_structure.get("sites")))

    if binding.base_body is not None:
        if binding.base_body not in bodies:
            diagnostics.append(
                BindingDiagnostic(
                    level="ERROR",
                    code="unknown_body",
                    message=f"body {binding.base_body!r} does not exist on the bound ModelRevision",
                    target="role_binding.base_body",
                )
            )

    for name in binding.controlled_joints:
        if name not in joints:
            diagnostics.append(
                BindingDiagnostic(
                    level="ERROR",
                    code="unknown_joint",
                    message=f"joint {name!r} does not exist on the bound ModelRevision",
                    target="role_binding.controlled_joints",
                )
            )
        elif name not in hinge_joints:
            diagnostics.append(
                BindingDiagnostic(
                    level="ERROR",
                    code="joint_type_mismatch",
                    message=f"joint {name!r} is not a hinge joint",
                    target="role_binding.controlled_joints",
                )
            )

    for name in binding.actuators:
        if name not in actuators:
            diagnostics.append(
                BindingDiagnostic(
                    level="ERROR",
                    code="unknown_actuator",
                    message=f"actuator {name!r} does not exist on the bound ModelRevision",
                    target="role_binding.actuators",
                )
            )

    for name in binding.contact_bodies:
        if name not in bodies:
            diagnostics.append(
                BindingDiagnostic(
                    level="ERROR",
                    code="unknown_body",
                    message=f"body {name!r} does not exist on the bound ModelRevision",
                    target="role_binding.contact_bodies",
                )
            )

    if binding.pose_sensors:
        for name in binding.pose_sensors:
            if name not in sensors:
                diagnostics.append(
                    BindingDiagnostic(
                        level="ERROR",
                        code="unknown_sensor",
                        message=(
                            f"sensor {name!r} does not exist on the bound ModelRevision "
                            "(missing pose sensor — do not pad observation dimensions)"
                        ),
                        target="role_binding.pose_sensors",
                    )
                )
    # Explicit empty pose_sensors while other roles are set is allowed (not all tasks need them).

    for name in binding.target_sites:
        if name not in sites:
            diagnostics.append(
                BindingDiagnostic(
                    level="ERROR",
                    code="unknown_site",
                    message=f"site {name!r} does not exist on the bound ModelRevision",
                    target="role_binding.target_sites",
                )
            )

    if (
        action_dim is not None
        and action_dim > 0
        and binding.actuators
        and len(binding.actuators) != action_dim
    ):
        diagnostics.append(
            BindingDiagnostic(
                level="ERROR",
                code="action_dim_mismatch",
                message=(
                    f"bound actuator count {len(binding.actuators)} does not match "
                    f"task action dimension {action_dim}"
                ),
                target="role_binding.actuators",
            )
        )

    if (
        observation_dim is not None
        and binding.pose_sensors
        and task is not None
        and _task_requires_pose_sensors(task)
        and len(binding.pose_sensors) == 0
    ):
        diagnostics.append(
            BindingDiagnostic(
                level="ERROR",
                code="missing_pose_sensors",
                message="task expects pose sensors but role_binding.pose_sensors is empty",
                target="role_binding.pose_sensors",
            )
        )

    if (
        binding.controlled_joints
        and binding.actuators
        and len(binding.controlled_joints) != len(binding.actuators)
    ):
        diagnostics.append(
            BindingDiagnostic(
                level="ERROR",
                code="joint_actuator_count_mismatch",
                message=(
                    f"controlled joint count {len(binding.controlled_joints)} does not match "
                    f"actuator count {len(binding.actuators)}"
                ),
                target="role_binding",
            )
        )

    errors = [item for item in diagnostics if item.level == "ERROR"]
    status: BindingStatus = "invalid" if errors else "valid"
    return BindingEvaluation(
        status=status,
        diagnostics=diagnostics,
        suggestions=suggestions,
        observation_dim=observation_dim,
        action_dim=action_dim,
    )


def _task_requires_pose_sensors(task: TaskRevision) -> bool:
    for component in task.observations:
        if "sensor" in component.component_type or "pose" in component.component_type:
            return True
        params = component.params
        if any(key.endswith("sensor_names") or key.endswith("sensor_name") for key in params):
            return True
    return False


def _named_list(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    names: list[str] = []
    for item in items:
        if isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]))
    return names
