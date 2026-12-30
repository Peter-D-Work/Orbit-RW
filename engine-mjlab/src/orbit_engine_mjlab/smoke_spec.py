"""Smoke / train JSON spec parsing and rejection (no mjlab / torch / warp)."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

# Mirrored from backend ``BUILTIN_COMPONENTS`` component_type keys (PET-40/56).
BUILTIN_COMPONENT_TYPES: frozenset[str] = frozenset(
    {
        "uniform_velocity",
        "uniform_vector",
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "imu_ang_vel",
        "imu_projected_gravity",
        "foot_height",
        "foot_air_time",
        "foot_contact",
        "foot_contact_forces",
        "joint_pos",
        "joint_vel",
        "last_action",
        "velocity_commands",
        "vector_commands",
        "contact",
        "sensor_reading",
        "joint_position",
        "joint_effort",
        "track_lin_vel_xy",
        "track_ang_vel_z",
        "flat_orientation_l2",
        "action_rate_l2",
        "action_over_limit",
        "joint_torques_l2",
        "undesired_contacts",
        "termination_penalty",
        "constant_reward",
        "bad_orientation",
        "illegal_contact",
        "time_out",
        "reset_joints",
        "reset_root_state",
        "joint_friction_randomize",
        "actuator_gain_randomize",
        "actuator_dynamics_randomize",
        "action_scale_randomize",
        "reward_weight_curriculum",
        "reward_weight_stage_curriculum",
        "command_param_curriculum",
        "reset_pose_mixture",
        "push_root_velocity",
        "geom_friction_randomize",
        "encoder_bias_randomize",
        "body_com_randomize",
        "joint_armature_randomize",
        "body_mass_inertia_randomize",
        "event_param_curriculum",
        "orientation_progress",
        "height_progress",
        "upward_velocity",
        "state_condition_penalty",
        "recovery_success_bonus",
        "upright_gaussian",
        "posture_by_speed",
        "body_ang_vel_xy_l2",
        "angular_momentum_l2",
        "joint_pos_limits",
        "feet_air_time",
        "feet_clearance",
        "feet_swing_height",
        "feet_slip",
        "self_collision",
        "command_joint_pos_tracking",
        "command_joint_bias",
        "nan_state",
        "joint_target_gaussian",
        "joint_target_l1",
        "base_height_gaussian",
        "base_height_l1",
        "base_vertical_accel_l1",
        "upright_cos",
        "upright_cos_gaussian",
        "standing_composite",
        "body_pose_command_tracking",
        "joint_torque_rate_l2",
    }
)

TASK_SECTIONS: tuple[str, ...] = (
    "commands",
    "observations",
    "actions",
    "rewards",
    "terminations",
    "events",
    "randomization",
    "curriculum",
)


class SpecRejected(Exception):
    """Spec validation failed before GPU training starts."""

    def __init__(self, code: str, message: str, target: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.target = target

    def as_error(self) -> dict[str, str | None]:
        return {"code": self.code, "message": self.message, "target": self.target}


@dataclass(frozen=True)
class SmokeSpec:
    workspace_root: Path
    compiled_mjcf_path: Path
    task_revision: dict[str, Any]
    num_envs: int
    max_iterations: int
    seed: int
    resume_checkpoint: Path | None
    output_dir: Path
    plugin_hashes: dict[str, str] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict, repr=False)
    algorithm: dict[str, Any] | None = None
    save_interval: int | None = None
    model_assets_dir: Path | None = None
    load_mode: str = "train"
    warm_start_checkpoint: Path | None = None


def build_launch_argv(
    *,
    project_dir: str | Path,
    spec_path: str | Path,
    output_dir: str | Path,
) -> list[str]:
    """Argv list for the process contract (never shell=True)."""
    return [
        "uv",
        "run",
        "--frozen",
        "--no-sync",
        "--offline",
        "--project",
        str(project_dir),
        "python",
        "-m",
        "orbit_engine_mjlab.smoke",
        "--spec",
        str(spec_path),
        "--output-dir",
        str(output_dir),
    ]


def _resolve_absolute(path_value: Any, *, field_name: str) -> Path:
    if not isinstance(path_value, str) or not path_value.strip():
        raise SpecRejected("PATH_ESCAPE", f"{field_name} must be a non-empty absolute path", field_name)
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        raise SpecRejected("PATH_ESCAPE", f"{field_name} must be absolute", field_name)
    return path.resolve()


def ensure_within_root(path: Path, root: Path, *, field_name: str) -> Path:
    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise SpecRejected(
            "PATH_ESCAPE",
            f"{field_name} escapes workspace_root",
            str(resolved),
        ) from exc
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_plugin_ref(component_type: str) -> str | None:
    if not component_type.startswith("plugin://"):
        return None
    parsed = urlparse(component_type)
    # plugin://relative/path.py → path starts with /
    rel = unquote(parsed.path.lstrip("/"))
    if parsed.netloc:
        rel = f"{parsed.netloc}/{rel}" if rel else parsed.netloc
    return rel


@dataclass(frozen=True)
class MjcfNameCatalog:
    bodies: set[str]
    joints: set[str]
    actuators: set[str]
    sensors: set[str]
    sites: set[str]
    actuator_targets: dict[str, str]
    root_body: str | None = None
    non_scalar_joints: frozenset[str] = frozenset()
    free_joint_count: int = 0
    free_joint_bodies: tuple[str | None, ...] = ()
    geoms: frozenset[str] = frozenset()


def extract_mjcf_names(compiled_mjcf_path: Path) -> MjcfNameCatalog:
    """Collect body / joint / actuator / sensor / site names from compiled MJCF."""
    tree = ET.parse(compiled_mjcf_path)
    root = tree.getroot()
    bodies: set[str] = set()
    joints: set[str] = set()
    actuators: set[str] = set()
    sensors: set[str] = set()
    sites: set[str] = set()
    actuator_targets: dict[str, str] = {}
    root_body: str | None = None

    worldbody = root.find("worldbody")
    if worldbody is not None:
        for child in list(worldbody):
            if child.tag == "body":
                name = child.get("name")
                if name:
                    root_body = name
                break

    for body in root.iter("body"):
        name = body.get("name")
        if name:
            bodies.add(name)
    non_scalar_joints: set[str] = set()
    free_joint_bodies: list[str | None] = []
    for body in root.iter("body"):
        for child in body:
            if child.tag == "freejoint" or (child.tag == "joint" and child.get("type") == "free"):
                free_joint_bodies.append(body.get("name"))
    for joint in root.iter("joint"):
        name = joint.get("name")
        if name:
            joints.add(name)
            if joint.get("type", "hinge") not in ("hinge", "slide"):
                non_scalar_joints.add(name)
    for freejoint in root.iter("freejoint"):
        name = freejoint.get("name")
        if name:
            joints.add(name)
            non_scalar_joints.add(name)
    for site in root.iter("site"):
        name = site.get("name")
        if name:
            sites.add(name)

    sensor_parent = root.find("sensor")
    if sensor_parent is not None:
        for child in list(sensor_parent):
            name = child.get("name")
            if name:
                sensors.add(name)

    actuator_parent = root.find("actuator")
    if actuator_parent is not None:
        for child in list(actuator_parent):
            name = child.get("name")
            if not name:
                continue
            actuators.add(name)
            target = child.get("joint") or child.get("site") or child.get("tendon")
            if target:
                actuator_targets[name] = target

    return MjcfNameCatalog(
        bodies=bodies,
        joints=joints,
        actuators=actuators,
        sensors=sensors,
        sites=sites,
        actuator_targets=actuator_targets,
        non_scalar_joints=frozenset(non_scalar_joints),
        free_joint_count=len(free_joint_bodies),
        free_joint_bodies=tuple(free_joint_bodies),
        root_body=root_body,
        geoms=frozenset(g.get("name") for g in root.iter("geom") if g.get("name")),
    )


def _iter_components(task_revision: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    found: list[tuple[str, dict[str, Any]]] = []
    for section in TASK_SECTIONS:
        items = task_revision.get(section, [])
        if items is None:
            continue
        if not isinstance(items, list):
            raise SpecRejected(
                "UNKNOWN_COMPONENT",
                f"task_revision.{section} must be a list",
                section,
            )
        for item in items:
            if not isinstance(item, dict):
                raise SpecRejected(
                    "UNKNOWN_COMPONENT",
                    f"component in {section} must be an object",
                    section,
                )
            ctype = item.get("component_type")
            if not isinstance(ctype, str) or not ctype.strip():
                raise SpecRejected(
                    "UNKNOWN_COMPONENT",
                    f"component in {section} missing component_type",
                    section,
                )
            found.append((section, item))
    contracts = task_revision.get("observation_contracts") or []
    if contracts:
        if not isinstance(contracts, list):
            raise SpecRejected(
                "UNKNOWN_COMPONENT",
                "task_revision.observation_contracts must be a list",
                "observation_contracts",
            )
        for contract in contracts:
            if not isinstance(contract, dict):
                raise SpecRejected(
                    "UNKNOWN_COMPONENT",
                    "observation contract must be an object",
                    "observation_contracts",
                )
            fields = contract.get("fields") or []
            if not isinstance(fields, list):
                raise SpecRejected(
                    "UNKNOWN_COMPONENT",
                    "observation contract fields must be a list",
                    "observation_contracts",
                )
            for item in fields:
                if not isinstance(item, dict):
                    raise SpecRejected(
                        "UNKNOWN_COMPONENT",
                        "component in observation contract must be an object",
                        "observation_contracts",
                    )
                ctype = item.get("component_type")
                if not isinstance(ctype, str) or not ctype.strip():
                    raise SpecRejected(
                        "UNKNOWN_COMPONENT",
                        "component in observation contract missing component_type",
                        "observation_contracts",
                    )
                found.append(("observations", item))
    return found


def validate_components(
    task_revision: dict[str, Any],
    *,
    workspace_root: Path,
    plugin_hashes: dict[str, str],
) -> None:
    plugins_root = (workspace_root / "plugins").resolve()
    for _section, item in _iter_components(task_revision):
        ctype = str(item["component_type"])
        plugin_rel = _parse_plugin_ref(ctype)
        if plugin_rel is not None:
            plugin_path = (plugins_root / plugin_rel).resolve()
            try:
                plugin_path.relative_to(plugins_root)
            except ValueError as exc:
                raise SpecRejected(
                    "PLUGIN_REJECTED",
                    "plugin path escapes workspace_root/plugins/",
                    ctype,
                ) from exc
            if not plugin_path.is_file():
                raise SpecRejected(
                    "PLUGIN_REJECTED",
                    f"plugin file missing: {plugin_path}",
                    ctype,
                )
            expected = plugin_hashes.get(ctype) or plugin_hashes.get(plugin_rel)
            if expected is None:
                raise SpecRejected(
                    "PLUGIN_REJECTED",
                    "plugin_hashes missing entry for plugin component",
                    ctype,
                )
            actual = _sha256_file(plugin_path)
            if actual.lower() != str(expected).lower():
                raise SpecRejected(
                    "PLUGIN_REJECTED",
                    "plugin SHA-256 does not match plugin_hashes",
                    ctype,
                )
            continue
        if ctype not in BUILTIN_COMPONENT_TYPES:
            raise SpecRejected(
                "UNKNOWN_COMPONENT",
                f"component_type not in builtin registry: {ctype}",
                ctype,
            )


def validate_role_binding(task_revision: dict[str, Any], catalog: MjcfNameCatalog) -> None:
    binding = task_revision.get("role_binding") or {}
    if not isinstance(binding, dict):
        raise SpecRejected("BINDING_INCOMPLETE", "role_binding must be an object", "role_binding")

    base_body = binding.get("base_body")
    actuators = binding.get("actuators") or []
    if not isinstance(base_body, str) or not base_body.strip():
        raise SpecRejected("BINDING_INCOMPLETE", "base_body is required", "base_body")
    if not isinstance(actuators, list) or len(actuators) == 0:
        raise SpecRejected("BINDING_INCOMPLETE", "actuators must be a non-empty list", "actuators")

    if base_body not in catalog.bodies:
        raise SpecRejected("NAME_MISSING", f"base_body not in compiled model: {base_body}", base_body)

    for name in binding.get("controlled_joints") or []:
        if name not in catalog.joints:
            raise SpecRejected("NAME_MISSING", f"controlled joint not in compiled model: {name}", name)
    for name in actuators:
        if name not in catalog.actuators:
            raise SpecRejected("NAME_MISSING", f"actuator not in compiled model: {name}", name)
    for name in binding.get("contact_bodies") or []:
        if name not in catalog.bodies:
            raise SpecRejected("NAME_MISSING", f"contact body not in compiled model: {name}", name)
    for name in binding.get("pose_sensors") or []:
        if name not in catalog.sensors:
            raise SpecRejected("NAME_MISSING", f"pose sensor not in compiled model: {name}", name)
    for name in binding.get("target_sites") or []:
        if name not in catalog.sites:
            raise SpecRejected("NAME_MISSING", f"target site not in compiled model: {name}", name)


def load_smoke_spec(spec_path: str | Path) -> SmokeSpec:
    path = Path(spec_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SpecRejected("PATH_ESCAPE", "spec root must be a JSON object", "spec")

    workspace_root = _resolve_absolute(raw.get("workspace_root"), field_name="workspace_root")
    compiled = ensure_within_root(
        _resolve_absolute(raw.get("compiled_mjcf_path"), field_name="compiled_mjcf_path"),
        workspace_root,
        field_name="compiled_mjcf_path",
    )
    output_dir = ensure_within_root(
        _resolve_absolute(raw.get("output_dir"), field_name="output_dir"),
        workspace_root,
        field_name="output_dir",
    )

    resume_raw = raw.get("resume_checkpoint")
    resume: Path | None
    if resume_raw is None:
        resume = None
    else:
        resume_path = _resolve_absolute(resume_raw, field_name="resume_checkpoint")
        # Resume must stay inside output_dir (not merely workspace_root).
        resume = ensure_within_root(resume_path, output_dir, field_name="resume_checkpoint")
        if resume.suffix != ".pt":
            raise SpecRejected("PATH_ESCAPE", "resume_checkpoint must be a .pt file", str(resume))

    warm_raw = raw.get("warm_start_checkpoint")
    warm_start: Path | None
    if warm_raw is None:
        warm_start = None
    else:
        warm_path = _resolve_absolute(warm_raw, field_name="warm_start_checkpoint")
        warm_start = ensure_within_root(warm_path, output_dir, field_name="warm_start_checkpoint")
        if warm_start.suffix != ".pt":
            raise SpecRejected(
                "PATH_ESCAPE",
                "warm_start_checkpoint must be a .pt file",
                str(warm_start),
            )
    if resume is not None and warm_start is not None:
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "resume_checkpoint and warm_start_checkpoint cannot both be set",
            "load_mode",
        )
    load_mode_raw = raw.get("load_mode")
    if load_mode_raw is None:
        load_mode = "warm_start" if warm_start is not None else "resume" if resume is not None else "train"
    elif load_mode_raw in {"train", "resume", "warm_start"}:
        load_mode = str(load_mode_raw)
    else:
        raise SpecRejected("INVALID_CHECKPOINT", "load_mode must be train, resume, or warm_start", "load_mode")
    if load_mode == "resume" and resume is None:
        raise SpecRejected("INVALID_CHECKPOINT", "resume load_mode requires resume_checkpoint", "resume_checkpoint")
    warm_teacher = raw.get("warm_start_teacher")
    if warm_teacher is not None:
        if not isinstance(warm_teacher, dict) or not warm_teacher.get("checkpoint_path"):
            raise SpecRejected(
                "INVALID_CHECKPOINT",
                "warm_start_teacher must be an object with checkpoint_path",
                "warm_start_teacher",
            )
        if resume is not None or warm_start is not None or load_mode != "warm_start":
            raise SpecRejected(
                "INVALID_CHECKPOINT",
                "warm_start_teacher requires load_mode warm_start and no resume or student warm start checkpoint",
                "warm_start_teacher",
            )
    if load_mode == "warm_start" and warm_start is None and warm_teacher is None:
        raise SpecRejected(
            "INVALID_CHECKPOINT",
            "warm_start load_mode requires warm_start_checkpoint",
            "warm_start_checkpoint",
        )
    if load_mode == "train" and (resume is not None or warm_start is not None):
        raise SpecRejected("INVALID_CHECKPOINT", "train load_mode cannot include a checkpoint", "load_mode")

    assets_dir_raw = raw.get("model_assets_dir")
    model_assets_dir: Path | None
    if assets_dir_raw is None:
        model_assets_dir = None
    else:
        assets_dir_path = ensure_within_root(
            _resolve_absolute(assets_dir_raw, field_name="model_assets_dir"),
            workspace_root,
            field_name="model_assets_dir",
        )
        if not assets_dir_path.is_dir():
            raise SpecRejected(
                "PATH_ESCAPE",
                f"model_assets_dir missing: {assets_dir_path}",
                str(assets_dir_path),
            )
        model_assets_dir = assets_dir_path

    task_revision = raw.get("task_revision")
    if not isinstance(task_revision, dict):
        raise SpecRejected("BINDING_INCOMPLETE", "task_revision must be an object", "task_revision")

    plugin_hashes_raw = raw.get("plugin_hashes") or {}
    if not isinstance(plugin_hashes_raw, dict):
        raise SpecRejected("PLUGIN_REJECTED", "plugin_hashes must be an object", "plugin_hashes")
    plugin_hashes = {str(k): str(v) for k, v in plugin_hashes_raw.items()}

    validate_components(task_revision, workspace_root=workspace_root, plugin_hashes=plugin_hashes)

    if not compiled.is_file():
        raise SpecRejected("PATH_ESCAPE", f"compiled_mjcf_path missing: {compiled}", str(compiled))

    catalog = extract_mjcf_names(compiled)
    validate_role_binding(task_revision, catalog)

    try:
        num_envs = int(raw["num_envs"])
        max_iterations = int(raw["max_iterations"])
        seed = int(raw["seed"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SpecRejected(
            "BINDING_INCOMPLETE",
            "num_envs, max_iterations, and seed must be integers",
            "num_envs",
        ) from exc

    from orbit_engine_mjlab.ppo_config import (
        validate_algorithm_profile,
        validate_save_interval,
    )

    raw_algorithm = raw.get("algorithm")
    algorithm_kind = None
    if isinstance(raw_algorithm, dict):
        algorithm_kind = raw_algorithm.get("algorithm")
    if algorithm_kind == "distillation":
        from orbit_engine_mjlab.distillation_config import validate_distillation_config

        resolved_algorithm = validate_distillation_config(raw_algorithm)
    else:
        profile = validate_algorithm_profile(raw_algorithm)
        resolved_algorithm = {
            "id": profile.profile_id,
            "algorithm": profile.algorithm,
            "hyperparameters": {
                "learning_rate": profile.learning_rate,
                "num_steps_per_env": profile.num_steps_per_env,
                "clip_param": profile.clip_param,
                **profile.network,
                **profile.ppo,
            },
        }
    if warm_teacher is not None and algorithm_kind != "distillation":
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            "warm_start_teacher is only supported by distillation runs",
            "warm_start_teacher",
        )
    if (
        dict(resolved_algorithm.get("hyperparameters") or {}).get("warm_start") == "teacher_fold"
        and warm_teacher is None
    ):
        raise SpecRejected(
            "WARM_START_TEACHER_INCOMPATIBLE",
            "algorithm warm_start 'teacher_fold' requires warm_start_teacher",
            "warm_start_teacher",
        )
    save_interval = validate_save_interval(
        raw.get("save_interval"),
        max_iterations=max_iterations,
    )

    return SmokeSpec(
        workspace_root=workspace_root,
        compiled_mjcf_path=compiled,
        task_revision=task_revision,
        num_envs=num_envs,
        max_iterations=max_iterations,
        seed=seed,
        resume_checkpoint=resume,
        output_dir=output_dir,
        plugin_hashes=plugin_hashes,
        raw=raw,
        algorithm=resolved_algorithm,
        save_interval=save_interval,
        model_assets_dir=model_assets_dir,
        load_mode=load_mode,
        warm_start_checkpoint=warm_start,
    )


def actuator_to_joint_map(compiled_mjcf_path: Path) -> dict[str, str]:
    return dict(extract_mjcf_names(compiled_mjcf_path).actuator_targets)
