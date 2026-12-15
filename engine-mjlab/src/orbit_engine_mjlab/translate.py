"""Translate TaskRevision + compiled MJCF into mjlab ManagerBasedRlEnvCfg."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import torch

from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import time_out
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from orbit_engine_mjlab.smoke_spec import (
    BUILTIN_COMPONENT_TYPES,
    SpecRejected,
    SmokeSpec,
    actuator_to_joint_map,
)

# First-wave translator: smoke components + empty optional sections.
_SUPPORTED_TYPES: frozenset[str] = frozenset(
    {
        "joint_pos",
        "joint_position",
        "constant_reward",
        "time_out",
    }
)

_ROBOT_ENTITY = "robot"


def joint_pos(
    env: Any,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Absolute joint positions for selected joints."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_pos[:, asset_cfg.joint_ids]


def constant_reward(env: Any, value: float = 0.0) -> torch.Tensor:
    """Constant scalar reward (smoke / debugger probe)."""
    return torch.full((env.num_envs,), float(value), device=env.device, dtype=torch.float32)


def _scene_dict(task_revision: dict[str, Any]) -> dict[str, Any]:
    scene = task_revision.get("scene") or {}
    return scene if isinstance(scene, dict) else {}


def _binding(task_revision: dict[str, Any]) -> dict[str, Any]:
    binding = task_revision.get("role_binding") or {}
    if not isinstance(binding, dict):
        raise SpecRejected("BINDING_INCOMPLETE", "role_binding must be an object", "role_binding")
    return binding


def _string_list(value: Any, *, default: list[str]) -> list[str]:
    if value is None:
        return list(default)
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise SpecRejected("UNKNOWN_COMPONENT", "expected string list params", "params")
    if value == ["*"]:
        return list(default)
    return list(value)


def _component_items(task_revision: dict[str, Any], section: str) -> list[dict[str, Any]]:
    items = task_revision.get(section) or []
    if not isinstance(items, list):
        raise SpecRejected("UNKNOWN_COMPONENT", f"{section} must be a list", section)
    return [item for item in items if isinstance(item, dict)]


def _require_supported(component_type: str) -> None:
    if component_type.startswith("plugin://"):
        # Validated earlier; smoke translator does not execute plugins.
        raise SpecRejected(
            "UNKNOWN_COMPONENT",
            "plugin components are not executed by the smoke translator",
            component_type,
        )
    if component_type not in BUILTIN_COMPONENT_TYPES:
        raise SpecRejected(
            "UNKNOWN_COMPONENT",
            f"component_type not in builtin registry: {component_type}",
            component_type,
        )
    if component_type not in _SUPPORTED_TYPES:
        raise SpecRejected(
            "UNKNOWN_COMPONENT",
            f"mjlab translator does not support component_type: {component_type}",
            component_type,
        )


def _robot_entity_cfg(spec: SmokeSpec) -> EntityCfg:
    mjcf_path = spec.compiled_mjcf_path
    binding = _binding(spec.task_revision)
    controlled = list(binding.get("controlled_joints") or [])
    if not controlled:
        # Fall back to joints targeted by bound actuators.
        act_map = actuator_to_joint_map(mjcf_path)
        controlled = [act_map[a] for a in binding.get("actuators") or [] if a in act_map]
    if not controlled:
        raise SpecRejected("BINDING_INCOMPLETE", "controlled_joints empty", "controlled_joints")

    scene = _scene_dict(spec.task_revision)
    robot_init = scene.get("robot_init") or {}
    position = robot_init.get("position") or {}
    orientation = robot_init.get("orientation") or {}
    joint_positions = robot_init.get("joint_positions") or {}
    if not isinstance(joint_positions, dict):
        joint_positions = {}

    init_joint_pos: dict[str, float]
    if joint_positions:
        init_joint_pos = {str(k): float(v) for k, v in joint_positions.items()}
    else:
        init_joint_pos = {".*": 0.0}

    def spec_fn() -> mujoco.MjSpec:
        return mujoco.MjSpec.from_file(str(mjcf_path))

    return EntityCfg(
        spec_fn=spec_fn,
        init_state=EntityCfg.InitialStateCfg(
            pos=(
                float(position.get("x", 0.0)),
                float(position.get("y", 0.0)),
                float(position.get("z", 0.0)),
            ),
            rot=(
                float(orientation.get("w", 1.0)),
                float(orientation.get("x", 0.0)),
                float(orientation.get("y", 0.0)),
                float(orientation.get("z", 0.0)),
            ),
            joint_pos=init_joint_pos,
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=tuple(controlled)),),
            soft_joint_pos_limit_factor=1.0,
        ),
        collisions=(),
    )


def _box_obstacle_entity(obstacle: dict[str, Any]) -> EntityCfg:
    name = str(obstacle.get("name") or "obstacle")
    position = obstacle.get("position") or {}
    half = obstacle.get("half_extents") or {}
    orientation = obstacle.get("orientation") or {}
    pos = (
        float(position.get("x", 0.0)),
        float(position.get("y", 0.0)),
        float(position.get("z", 0.0)),
    )
    size = (
        float(half.get("x", 0.25)),
        float(half.get("y", 0.25)),
        float(half.get("z", 0.25)),
    )
    quat = (
        float(orientation.get("w", 1.0)),
        float(orientation.get("x", 0.0)),
        float(orientation.get("y", 0.0)),
        float(orientation.get("z", 0.0)),
    )

    def spec_fn() -> mujoco.MjSpec:
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name=name, pos=pos, quat=quat)
        body.add_geom(
            name=f"{name}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=size,
        )
        return spec

    return EntityCfg(spec_fn=spec_fn)


def build_env_cfg(spec: SmokeSpec) -> ManagerBasedRlEnvCfg:
    """Build a ManagerBasedRlEnvCfg for the smoke / train entrypoint."""
    task = spec.task_revision
    binding = _binding(task)
    scene = _scene_dict(task)
    act_map = actuator_to_joint_map(spec.compiled_mjcf_path)
    controlled_joints = list(binding.get("controlled_joints") or [])
    if not controlled_joints:
        controlled_joints = [act_map[a] for a in binding.get("actuators") or [] if a in act_map]

    # Observations
    obs_terms: dict[str, ObservationTermCfg] = {}
    for item in _component_items(task, "observations"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        if ctype == "joint_pos":
            joint_names = _string_list(params.get("joint_names"), default=controlled_joints)
            scale = float(params.get("scale", 1.0))
            asset_cfg = SceneEntityCfg(_ROBOT_ENTITY, joint_names=tuple(joint_names))
            obs_terms[name] = ObservationTermCfg(
                func=joint_pos,
                params={"asset_cfg": asset_cfg},
                scale=scale,
            )
        else:
            raise SpecRejected("UNKNOWN_COMPONENT", f"unsupported observation: {ctype}", ctype)

    if not obs_terms:
        raise SpecRejected("UNKNOWN_COMPONENT", "observations must not be empty", "observations")

    observations = {
        "actor": ObservationGroupCfg(terms=obs_terms, concatenate_terms=True, enable_corruption=False),
        "critic": ObservationGroupCfg(
            terms=dict(obs_terms), concatenate_terms=True, enable_corruption=False
        ),
    }

    # Actions — mjlab JointPositionActionCfg.actuator_names matches joint names.
    actions: dict[str, ActionTermCfg] = {}
    for item in _component_items(task, "actions"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        if ctype == "joint_position":
            actuator_names = _string_list(
                params.get("actuator_names"),
                default=list(binding.get("actuators") or []),
            )
            joint_targets: list[str] = []
            for act_name in actuator_names:
                if act_name in act_map:
                    joint_targets.append(act_map[act_name])
                elif act_name in controlled_joints:
                    joint_targets.append(act_name)
                else:
                    raise SpecRejected("NAME_MISSING", f"actuator/joint missing: {act_name}", act_name)
            scale = float(params.get("scale", 0.5))
            use_default_offset = bool(params.get("use_default_offset", True))
            actions[name] = JointPositionActionCfg(
                entity_name=_ROBOT_ENTITY,
                actuator_names=tuple(joint_targets),
                scale=scale,
                use_default_offset=use_default_offset,
            )
        else:
            raise SpecRejected("UNKNOWN_COMPONENT", f"unsupported action: {ctype}", ctype)

    if not actions:
        raise SpecRejected("UNKNOWN_COMPONENT", "actions must not be empty", "actions")

    # Rewards
    rewards: dict[str, RewardTermCfg] = {}
    for item in _component_items(task, "rewards"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        weight = float(item.get("weight", 1.0))
        if ctype == "constant_reward":
            value = float(params.get("value", 0.0))
            rewards[name] = RewardTermCfg(
                func=constant_reward,
                weight=weight,
                params={"value": value},
            )
        else:
            raise SpecRejected("UNKNOWN_COMPONENT", f"unsupported reward: {ctype}", ctype)

    if not rewards:
        # Keep training numerically alive even if caller omitted rewards.
        rewards["constant"] = RewardTermCfg(func=constant_reward, weight=1.0, params={"value": 1.0})

    # Terminations
    terminations: dict[str, TerminationTermCfg] = {}
    max_episode_steps = 200
    for item in _component_items(task, "terminations"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        if ctype == "time_out":
            if "max_episode_steps" in params:
                max_episode_steps = int(params["max_episode_steps"])
            terminations[name] = TerminationTermCfg(func=time_out, time_out=True)
        else:
            raise SpecRejected("UNKNOWN_COMPONENT", f"unsupported termination: {ctype}", ctype)

    if not terminations:
        terminations["time_out"] = TerminationTermCfg(func=time_out, time_out=True)

    # Reject unsupported non-empty optional sections early.
    for section in ("commands", "events", "randomization", "curriculum"):
        for item in _component_items(task, section):
            _require_supported(str(item["component_type"]))

    physics = scene.get("physics") or {}
    gravity = physics.get("gravity") or {}
    timestep = float(physics.get("timestep", 0.005))
    decimation = 4
    episode_length_s = float(max_episode_steps) * timestep * float(decimation)

    entities: dict[str, EntityCfg] = {_ROBOT_ENTITY: _robot_entity_cfg(spec)}
    obstacles = scene.get("obstacles") or []
    if isinstance(obstacles, list):
        for idx, obstacle in enumerate(obstacles[:8]):
            if not isinstance(obstacle, dict):
                continue
            key = str(obstacle.get("name") or f"obstacle_{idx}")
            entities[key] = _box_obstacle_entity(obstacle)

    ground = scene.get("ground") or {}
    env_spacing = max(float(ground.get("size_x", 10.0)), float(ground.get("size_y", 10.0))) / 4.0
    env_spacing = max(env_spacing, 2.0)

    base_body = str(binding.get("base_body") or "base")

    return ManagerBasedRlEnvCfg(
        decimation=decimation,
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane", env_spacing=env_spacing),
            entities=entities,
            num_envs=int(spec.num_envs),
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        rewards=rewards,
        terminations=terminations,
        commands={},
        curriculum={},
        seed=int(spec.seed),
        episode_length_s=episode_length_s,
        sim=SimulationCfg(
            nconmax=64,
            njmax=128,
            mujoco=MujocoCfg(
                timestep=timestep,
                gravity=(
                    float(gravity.get("x", 0.0)),
                    float(gravity.get("y", 0.0)),
                    float(gravity.get("z", -9.81)),
                ),
            ),
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name=_ROBOT_ENTITY,
            body_name=base_body,
            distance=2.0,
            elevation=-20.0,
            azimuth=120.0,
        ),
    )
