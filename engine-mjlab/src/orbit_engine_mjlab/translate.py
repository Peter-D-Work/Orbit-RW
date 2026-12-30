"""Translate TaskRevision + compiled MJCF into mjlab ManagerBasedRlEnvCfg."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import mujoco
import torch
import warp as wp

from mjlab.actuator.xml_actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import (
    action_rate_l2,
    bad_orientation,
    base_ang_vel,
    base_lin_vel,
    dr,
    flat_orientation_l2,
    generated_commands,
    is_terminated,
    joint_torques_l2,
    last_action,
    projected_gravity,
    reset_joints_by_offset,
    reset_root_state_uniform,
    root_height_below_minimum,
    time_out,
)
from mjlab.envs.mdp.actions import JointEffortActionCfg, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    BuiltinSensorCfg,
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    SensorCfg,
    TerrainHeightSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import foot_air_time as velocity_foot_air_time
from mjlab.tasks.velocity.mdp import foot_contact as velocity_foot_contact
from mjlab.tasks.velocity.mdp import foot_contact_forces as velocity_foot_contact_forces
from mjlab.tasks.velocity.mdp import foot_height as velocity_foot_height
from mjlab.tasks.velocity.mdp import (
    UniformVelocityCommandCfg,
    illegal_contact,
    track_angular_velocity,
    track_linear_velocity,
)
from mjlab.terrains import (
    BoxRandomGridTerrainCfg,
    HfPerlinNoiseTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfWaveTerrainCfg,
    TerrainEntityCfg,
    TerrainGeneratorCfg,
)
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_angle_axis
from mjlab.utils.mujoco import detect_command_field
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.spec_config import CollisionCfg
from mjlab.viewer import ViewerConfig

from orbit_engine_mjlab import gait_terms, pose_terms
from orbit_engine_mjlab.action_terms import (
    HardwareAlignedJointPositionActionCfg,
    action_over_limit_penalty,
)
from orbit_engine_mjlab.gait_params import (
    GAIT_DEFAULTS,
    GAIT_REWARD_PARAMS,
    check_gait_component,
)
from orbit_engine_mjlab.pose_params import (
    POSE_DEFAULTS,
    POSE_REWARD_PARAMS,
    check_pose_component,
)
from orbit_engine_mjlab.mdp_terms import (
    event_param_curriculum,
    height_progress,
    orientation_progress,
    push_root_velocity,
    reset_pose_mixture,
    state_condition,
    upward_velocity,
)
from orbit_engine_mjlab.recovery_checks import (
    check_free_joint_count,
    check_recovery_task_graph,
    parse_event_param_curriculum,
    parse_height_progress,
    parse_orientation_progress,
    parse_push_root_velocity,
    parse_recovery_success_bonus,
    parse_reset_pose_mixture,
    parse_state_condition_penalty,
    parse_upward_velocity,
)
from orbit_engine_mjlab.terrain_height import terrain_relative_height_below_minimum
from orbit_engine_mjlab.actuators import (
    actuator_dynamics_randomize,
    build_actuator_cfgs,
)
from orbit_engine_mjlab.capabilities import (
    load_engine_capabilities,
    require_supported_component,
)
from orbit_engine_mjlab.observation_contracts import (
    observation_group_name,
    validate_observation_bundle,
)
from orbit_engine_mjlab.ppo_config import validate_algorithm_profile
from orbit_engine_mjlab.observation_params import (
    CORRUPTIBLE_ROLES,
    TEACHER_CORRUPTION_FLAG,
    corruption_enabled,
    delay_settings,
    misalignment_deg,
    nominal_fields,
    privileged_fields,
)
from orbit_engine_mjlab.curriculum_params import (
    VELOCITY_MIX_PARAMS,
    check_command_params,
    check_curriculum_component,
    check_curriculum_set,
)
from orbit_engine_mjlab.curriculum_terms import (
    TurnInPlaceVelocityCommandCfg,
    command_param_curriculum,
    reward_weight_stage_curriculum,
)
from orbit_engine_mjlab.dr_params import (
    DR_DEFAULTS,
    DR_EVENT_PARAMS,
    check_dr_component,
    check_dr_conflicts,
    check_pose_range,
)
from orbit_engine_mjlab.smoke_spec import (
    SmokeSpec,
    SpecRejected,
    actuator_to_joint_map,
    extract_mjcf_names,
)
from orbit_engine_mjlab.translate_checks import (
    ActuatorModelSpec,
    check_collision_geoms,
    check_constant_reward_gpu_params,
    collect_mjcf_assets,
    compute_curriculum_weight,
    float_pair,
    parse_action_over_limit,
    parse_action_runtime_scale_range,
    parse_action_scale_randomize,
    parse_actuator_dynamics_randomize,
    parse_finite_float,
    parse_limit_angle,
    parse_positive_float,
    parse_quat,
    parse_reward_weight_curriculum,
    parse_scene_foundations,
    parse_scale_range,
    TerrainSpec,
    parse_scene_actuator_models,
    parse_scene_terrain,
    terrain_random_uniform_coarse_scale,
    parse_scene_randomization,
    parse_uniform_vector_params,
    parse_vec3,
    relative_joint_pos_values,
    reject_unsupported_scene_fields,
    resolve_action_clip,
    resolve_decimation,
    resolve_max_episode_steps,
    resolve_reset_root_body,
    resolve_target_body,
    resolve_vector_command_name,
    validate_joint_pos_params,
)

_SUPPORTED_TYPES: frozenset[str] = load_engine_capabilities().components

_ROBOT_ENTITY = "robot"


@dataclass(kw_only=True)
class UniformVectorCommandCfg(CommandTermCfg):
    """Configuration for a generic bounded continuous vector command."""

    dimension: int
    low: tuple[float, ...]
    high: tuple[float, ...]

    zero_command_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.dimension < 1:
            raise ValueError(f"dimension must be >= 1, got {self.dimension}")
        if len(self.low) != self.dimension or len(self.high) != self.dimension:
            raise ValueError(
                f"low ({len(self.low)}) and high ({len(self.high)}) lengths "
                f"must equal dimension ({self.dimension})"
            )
        for idx, (lo, hi) in enumerate(zip(self.low, self.high, strict=True)):
            if lo > hi:
                raise ValueError(f"low[{idx}] ({lo}) must be <= high[{idx}] ({hi})")

    def build(self, env: Any) -> UniformVectorCommand:
        return UniformVectorCommand(self, env)


class UniformVectorCommand(CommandTerm):
    """Generic bounded continuous vector command sampled uniformly per element."""

    cfg: UniformVectorCommandCfg

    def __init__(self, cfg: UniformVectorCommandCfg, env: Any) -> None:
        super().__init__(cfg, env)
        self._low = torch.tensor(cfg.low, device=self.device, dtype=torch.float32)
        self._high = torch.tensor(cfg.high, device=self.device, dtype=torch.float32)
        self._span = self._high - self._low
        self._command = self._low.unsqueeze(0).expand(self.num_envs, -1).clone()

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self) -> None:
        pass

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        u = torch.rand(
            (len(env_ids), self.cfg.dimension),
            device=self.device,
            dtype=torch.float32,
        )
        sampled = self._low + u * self._span
        self._command[env_ids] = torch.clamp(sampled, min=self._low, max=self._high)
        if self.cfg.zero_command_prob > 0.0:
            zero = torch.rand(len(env_ids), device=self.device) < self.cfg.zero_command_prob
            self._command[env_ids[zero]] = 0.0

    def set_ranges(self, low: list[float], high: list[float]) -> None:
        """Curriculum hook; applies from the next resample."""
        self._low = torch.tensor(low, device=self.device, dtype=torch.float32)
        self._high = torch.tensor(high, device=self.device, dtype=torch.float32)
        self._span = self._high - self._low

    def _update_command(self) -> None:
        pass


def _resolve_env_ids(env: Any, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    return env_ids.to(env.device, dtype=torch.int)


def _single_body_slice(tensor: torch.Tensor, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Select the single target body slice ``[num_envs, D]`` from ``[num_envs, num_bodies, D]``."""
    selected = tensor[:, asset_cfg.body_ids, :]
    if selected.ndim == 3:
        if selected.shape[1] != 1:
            raise ValueError(
                f"Expected exactly 1 body for {asset_cfg.body_names!r}, got {selected.shape[1]}"
            )
        return selected.squeeze(1)
    return selected


def body_lin_vel(
    env: Any,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Target body linear velocity in its local link frame ``[num_envs, 3]``."""
    asset: Entity = env.scene[asset_cfg.name]
    quat_w = _single_body_slice(asset.data.body_link_quat_w, asset_cfg)
    lin_vel_w = _single_body_slice(asset.data.body_link_lin_vel_w, asset_cfg)
    return quat_apply_inverse(quat_w, lin_vel_w)


def body_ang_vel(
    env: Any,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Target body angular velocity in its local link frame ``[num_envs, 3]``."""
    asset: Entity = env.scene[asset_cfg.name]
    quat_w = _single_body_slice(asset.data.body_link_quat_w, asset_cfg)
    ang_vel_w = _single_body_slice(asset.data.body_link_ang_vel_w, asset_cfg)
    return quat_apply_inverse(quat_w, ang_vel_w)


def body_projected_gravity(
    env: Any,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Gravity unit vector projected into the target body's link frame ``[num_envs, 3]``."""
    asset: Entity = env.scene[asset_cfg.name]
    quat_w = _single_body_slice(asset.data.body_link_quat_w, asset_cfg)
    return quat_apply_inverse(quat_w, asset.data.gravity_vec_w)


def body_track_linear_velocity(
    env: Any,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Track commanded planar linear velocity using the target body's local frame."""
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    actual = body_lin_vel(env, asset_cfg)
    xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
    z_error = torch.square(actual[:, 2])
    lin_vel_error = xy_error + z_error
    return torch.exp(-lin_vel_error / std**2)


def body_track_angular_velocity(
    env: Any,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Track commanded yaw rate using the target body's local frame."""
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    actual = body_ang_vel(env, asset_cfg)
    z_error = torch.square(command[:, 2] - actual[:, 2])
    xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
    ang_vel_error = z_error + xy_error
    return torch.exp(-ang_vel_error / std**2)


def body_flat_orientation_l2(
    env: Any,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Penalize non-flat orientation of the target body."""
    proj_g = body_projected_gravity(env, asset_cfg)
    return torch.sum(torch.square(proj_g[:, :2]), dim=1)


def body_bad_orientation(
    env: Any,
    limit_angle: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Terminate when the target body's tilt angle exceeds ``limit_angle``."""
    proj_g = body_projected_gravity(env, asset_cfg)
    cos_tilt = torch.clamp(-proj_g[:, 2], -1.0, 1.0)
    return torch.acos(cos_tilt).abs() > limit_angle


def body_height_below_minimum(
    env: Any,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Terminate when the target body's world Z height is below ``minimum_height``."""
    asset: Entity = env.scene[asset_cfg.name]
    pos_w = _single_body_slice(asset.data.body_link_pos_w, asset_cfg)
    return pos_w[:, 2] < minimum_height


def joint_pos(
    env: Any,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
    biased: bool = False,
) -> torch.Tensor:
    """Absolute joint positions for selected joints (``biased`` adds the encoder bias)."""
    asset: Entity = env.scene[asset_cfg.name]
    values = asset.data.joint_pos[:, asset_cfg.joint_ids]
    if biased:
        values = values + asset.data.encoder_bias[:, asset_cfg.joint_ids]
    return values


def joint_pos_rel(
    env: Any,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
    biased: bool = False,
) -> torch.Tensor:
    """Joint positions relative to the default (HOME) pose for selected joints."""
    asset: Entity = env.scene[asset_cfg.name]
    values = relative_joint_pos_values(asset.data, asset_cfg.joint_ids)
    if biased:
        values = values + asset.data.encoder_bias[:, asset_cfg.joint_ids]
    return values


def joint_vel(
    env: Any,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> torch.Tensor:
    """Absolute joint velocities for selected joints."""
    asset: Entity = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids]


def _imu_mounting_quat(env: Any, asset_cfg: SceneEntityCfg, max_misalignment_deg: float) -> torch.Tensor:
    """Per-env constant IMU mounting error, shared by every term that reads the same body.

    Ported from microduck-replica ``_imu_misalignment_quat``: a uniform axis and an angle
    ``U(0, max)``, sampled on first use and never resampled. Axis and unit angle are cached
    rather than the quaternion, so a clean group (``max = 0``) does not disturb a corrupted one.
    """
    cache = getattr(env, "_orbit_imu_mounting", None)
    if cache is None:
        cache = env._orbit_imu_mounting = {}
    key = str(asset_cfg.body_names or "")
    if key not in cache:
        axis = torch.randn(env.num_envs, 3, device=env.device)
        axis = axis / (torch.norm(axis, dim=-1, keepdim=True) + 1e-8)
        cache[key] = (axis, torch.rand(env.num_envs, device=env.device))
    axis, unit = cache[key]
    return quat_from_angle_axis(unit * math.radians(max_misalignment_deg), axis)


def imu_ang_vel(
    env: Any, asset_cfg: SceneEntityCfg, max_misalignment_deg: float, root: bool = True
) -> torch.Tensor:
    """Body angular velocity (root link state, not the gyro) seen through the mounting error."""
    values = (base_ang_vel if root else body_ang_vel)(env, asset_cfg=asset_cfg)
    return quat_apply(_imu_mounting_quat(env, asset_cfg, max_misalignment_deg), values)


def imu_projected_gravity(
    env: Any, asset_cfg: SceneEntityCfg, max_misalignment_deg: float, root: bool = True
) -> torch.Tensor:
    """Projected gravity seen through the mounting error."""
    values = (projected_gravity if root else body_projected_gravity)(env, asset_cfg=asset_cfg)
    return quat_apply(_imu_mounting_quat(env, asset_cfg, max_misalignment_deg), values)


def _finite(values: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def foot_height_obs(env: Any, sensor_name: str) -> torch.Tensor:
    """NaN-safe mjlab ``foot_height`` (microduck-replica ``foot_height_safe``)."""
    return _finite(velocity_foot_height(env, sensor_name))


def foot_air_time_obs(env: Any, sensor_name: str) -> torch.Tensor:
    return _finite(velocity_foot_air_time(env, sensor_name))


def foot_contact_forces_obs(env: Any, sensor_name: str) -> torch.Tensor:
    return _finite(velocity_foot_contact_forces(env, sensor_name))


def contact_obs(env: Any, sensor_name: str) -> torch.Tensor:
    """Binary per-body contact indicator ``[num_envs, num_bodies]`` from a ContactSensor."""
    sensor = env.scene[sensor_name]
    found = sensor.data.found
    assert found is not None
    return (found > 0).to(dtype=torch.float32)


class sensor_reading:
    """Read raw named MuJoCo sensor slices as a 2D ``[num_envs, dim]`` float tensor."""

    def __init__(self, cfg: ObservationTermCfg, env: Any) -> None:
        sensor_names = tuple(cfg.params["sensor_names"])
        entity_name = str(cfg.params.get("entity_name", _ROBOT_ENTITY))
        mj_model = env.sim.mj_model
        slices: list[tuple[int, int]] = []
        for sname in sensor_names:
            prefixed = f"{entity_name}/{sname}"
            sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, prefixed)
            if sid < 0:
                sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, sname)
            if sid < 0:
                raise SpecRejected("NAME_MISSING", f"sensor not in compiled model: {sname}", sname)
            start = int(mj_model.sensor_adr[sid])
            dim = int(mj_model.sensor_dim[sid])
            slices.append((start, start + dim))
        self._slices = tuple(slices)

    def __call__(
        self,
        env: Any,
        sensor_names: tuple[str, ...],
        entity_name: str = _ROBOT_ENTITY,
    ) -> torch.Tensor:
        del sensor_names, entity_name
        sensordata = env.sim.data.sensordata
        chunks = [sensordata[:, start:end] for start, end in self._slices]
        out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=-1)
        if out.ndim == 1:
            out = out.unsqueeze(-1)
        return out.to(dtype=torch.float32)


def undesired_contacts(
    env: Any,
    sensor_name: str,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Count monitored bodies experiencing contact above ``force_threshold``."""
    sensor = env.scene[sensor_name]
    data = sensor.data
    if data.force_history is not None:
        force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
        in_contact = (force_mag > force_threshold).any(dim=-1)  # [B, N]
        return in_contact.to(dtype=torch.float32).sum(dim=-1)
    assert data.found is not None
    return (data.found > 0).to(dtype=torch.float32).sum(dim=-1)


@requires_model_fields("actuator_gainprm", "actuator_biasprm")
def actuator_gain_randomize(
    env: Any,
    env_ids: torch.Tensor | slice | None,
    gain_scale: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg(_ROBOT_ENTITY),
) -> None:
    """Scale ``actuator_gainprm[..., 0]`` and ``actuator_biasprm[..., 1:3]`` for XML actuators."""
    asset: Entity = env.scene[asset_cfg.name]
    resolved_env_ids = _resolve_env_ids(env, env_ids)
    assert asset.indexing.ctrl_ids is not None
    ctrl_ids = asset.indexing.ctrl_ids[asset_cfg.actuator_ids]
    if ctrl_ids.ndim == 0:
        ctrl_ids = ctrl_ids.unsqueeze(0)
    low, high = float(gain_scale[0]), float(gain_scale[1])
    samples = low + (high - low) * torch.rand(
        (len(resolved_env_ids), len(ctrl_ids)),
        device=env.device,
        dtype=torch.float32,
    )
    default_gainprm = env.sim.get_default_field("actuator_gainprm")
    default_biasprm = env.sim.get_default_field("actuator_biasprm")
    env_grid, act_grid = torch.meshgrid(resolved_env_ids, ctrl_ids, indexing="ij")
    env.sim.model.actuator_gainprm[env_grid, act_grid, 0] = (
        default_gainprm[ctrl_ids, 0].unsqueeze(0) * samples
    )
    env.sim.model.actuator_biasprm[env_grid, act_grid, 1] = (
        default_biasprm[ctrl_ids, 1].unsqueeze(0) * samples
    )
    env.sim.model.actuator_biasprm[env_grid, act_grid, 2] = (
        default_biasprm[ctrl_ids, 2].unsqueeze(0) * samples
    )


@requires_model_fields("dof_frictionloss", "dof_damping")
def actuator_bam_m6_friction_fields(
    env: Any,
    env_ids: torch.Tensor | slice | None,
) -> None:
    """Startup no-op: require per-world dof_frictionloss/dof_damping for M6 friction.

    ``parametric_servo`` with ``friction_shape='bam_m6'`` writes the per-env friction
    budget into those model fields every physics step; mjlab expands them in
    ``load_managers`` when an event term declares ``requires_model_fields``.
    """
    del env, env_ids


@requires_model_fields("geom_friction")
def scene_friction_randomize(
    env: Any,
    env_ids: torch.Tensor | slice | None,
    friction_range: tuple[float, float],
) -> None:
    """Randomize tangential contact friction per environment across scene geoms."""
    resolved_env_ids = _resolve_env_ids(env, env_ids)
    low, high = float(friction_range[0]), float(friction_range[1])
    samples = low + (high - low) * torch.rand(
        (len(resolved_env_ids),),
        device=env.device,
        dtype=torch.float32,
    )
    env.sim.model.geom_friction[resolved_env_ids, :, 0] = samples.unsqueeze(1)


class scene_gravity_z_randomize:
    """Randomize per-environment gravity Z while preserving CUDA graph safety."""

    def __init__(self, cfg: EventTermCfg, env: Any) -> None:
        del cfg
        self._ensure_per_world_gravity(env)

    @staticmethod
    def _ensure_per_world_gravity(env: Any) -> None:
        wp_opt = env.sim.wp_model.opt
        cur = wp_opt.gravity
        if cur.shape[0] == env.num_envs and cur.strides[0] != 0:
            return
        base_g = env.sim.mj_model.opt.gravity
        with wp.ScopedDevice(env.sim.wp_device):
            expanded = wp.array(
                [wp.vec3(float(base_g[0]), float(base_g[1]), float(base_g[2]))] * env.num_envs,
                dtype=wp.vec3,
                device=env.sim.wp_device,
            )
        wp_opt.gravity = expanded
        env.sim._model_bridge.clear_cache()
        env.sim.create_graph()

    def __call__(
        self,
        env: Any,
        env_ids: torch.Tensor | slice | None,
        gravity_z_range: tuple[float, float],
    ) -> None:
        self._ensure_per_world_gravity(env)
        resolved_env_ids = _resolve_env_ids(env, env_ids)
        low, high = float(gravity_z_range[0]), float(gravity_z_range[1])
        gz = low + (high - low) * torch.rand(
            (len(resolved_env_ids),),
            device=env.device,
            dtype=torch.float32,
        )
        env.sim.model.opt.gravity[resolved_env_ids, 2] = gz


class action_scale_randomize:
    """Resample the action-term scale multiplier for the environments being reset.

    The base action scale is captured once (lazily, because the EventManager is built before the
    ActionManager) and converted to a per-env tensor; each reset multiplies the base scale by a
    fresh uniform sample only for ``env_ids`` so non-reset environments are untouched.
    """

    def __init__(self, cfg: EventTermCfg, env: Any) -> None:
        del cfg, env
        self._base_scale: torch.Tensor | None = None

    def _prepare(self, env: Any, term: Any) -> torch.Tensor:
        if self._base_scale is None:
            base = term._scale
            if isinstance(base, torch.Tensor):
                base_t = base.detach().clone().to(dtype=torch.float32)
            else:
                base_t = torch.full(
                    (env.num_envs, term.action_dim), float(base), device=env.device, dtype=torch.float32
                )
            self._base_scale = base_t
            term._scale = base_t.clone()
        return self._base_scale

    def __call__(
        self,
        env: Any,
        env_ids: torch.Tensor | slice | None,
        action_name: str,
        scale_range: tuple[float, float],
        per_joint: bool = False,
    ) -> None:
        term = env.action_manager.get_term(action_name)
        base = self._prepare(env, term)
        resolved_env_ids = _resolve_env_ids(env, env_ids)
        low, high = float(scale_range[0]), float(scale_range[1])
        width = term.action_dim if per_joint else 1
        samples = low + (high - low) * torch.rand(
            (len(resolved_env_ids), width), device=env.device, dtype=torch.float32
        )
        term._scale[resolved_env_ids] = base[resolved_env_ids] * samples


class reward_weight_curriculum:
    """Linearly schedule a reward term's weight over ``[start_step, end_step]``."""

    def __init__(self, cfg: CurriculumTermCfg, env: Any) -> None:
        target_name = str(cfg.params["target_name"])
        self._term_cfg = env.reward_manager.get_term_cfg(target_name)
        self._term_cfg.weight = compute_curriculum_weight(
            int(env.common_step_counter),
            start_weight=float(cfg.params["start_weight"]),
            end_weight=float(cfg.params["end_weight"]),
            start_step=int(cfg.params["start_step"]),
            end_step=int(cfg.params["end_step"]),
        )

    def __call__(
        self,
        env: Any,
        env_ids: torch.Tensor | slice | None,
        target_name: str,
        start_weight: float,
        end_weight: float,
        start_step: int,
        end_step: int,
    ) -> torch.Tensor:
        del env_ids, target_name
        weight = compute_curriculum_weight(
            int(env.common_step_counter),
            start_weight=float(start_weight),
            end_weight=float(end_weight),
            start_step=int(start_step),
            end_step=int(end_step),
        )
        self._term_cfg.weight = weight
        return torch.tensor(weight, device=env.device, dtype=torch.float32)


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


def _validate_names_present(names: list[str], *, allowed: set[str], kind: str) -> None:
    for item_name in names:
        if item_name not in allowed:
            raise SpecRejected("NAME_MISSING", f"{kind} not in compiled model: {item_name}", item_name)


def _resolve_actuator_joint_targets(
    actuator_names: list[str],
    *,
    act_map: dict[str, str],
    controlled_joints: list[str],
) -> list[str]:
    joint_targets: list[str] = []
    for act_name in actuator_names:
        if act_name in act_map:
            joint_targets.append(act_map[act_name])
        elif act_name in controlled_joints:
            joint_targets.append(act_name)
        else:
            raise SpecRejected("NAME_MISSING", f"actuator/joint missing: {act_name}", act_name)
    return joint_targets


def _action_clip_cfg(
    value: Any, joint_targets: list[str], *, name: str
) -> dict[str, tuple[float, float]] | None:
    """Translate an ORBIT ``clip`` param to the mjlab ``clip`` dict (regex key -> (low, high))."""
    resolved = resolve_action_clip(
        value, joint_names=list(joint_targets), field_name=f"actions.{name}.clip"
    )
    if resolved is None:
        return None
    return {re.escape(joint): bounds for joint, bounds in resolved.items()}


def _unique_key(mapping: dict[str, Any], preferred: str, *, prefix: str | None = None) -> str:
    candidate = preferred if preferred not in mapping else (f"{prefix}__{preferred}" if prefix else preferred)
    if candidate not in mapping:
        return candidate
    idx = 2
    while f"{candidate}__{idx}" in mapping:
        idx += 1
    return f"{candidate}__{idx}"


def _unique_sensor_name(used: set[str], preferred: str) -> str:
    candidate = preferred
    idx = 2
    while candidate in used:
        candidate = f"{preferred}__{idx}"
        idx += 1
    used.add(candidate)
    return candidate


def _component_items(task_revision: dict[str, Any], section: str) -> list[dict[str, Any]]:
    items = task_revision.get(section) or []
    if not isinstance(items, list):
        raise SpecRejected("UNKNOWN_COMPONENT", f"{section} must be a list", section)
    return [item for item in items if isinstance(item, dict)]


def _require_supported(component_type: str) -> None:
    require_supported_component(component_type)


def _body_name_pattern(body_name: str) -> str:
    if re.search(r"[.^$*+?{}\[\]\\|()]", body_name):
        return re.escape(body_name)
    return body_name


def _dr_event_term(ctype: str, params: dict[str, Any], catalog: Any, *, field_name: str) -> EventTermCfg:
    """ORW-83 domain randomization events, each one mjlab ``dr`` term.

    Using mjlab's functions directly keeps their model-field expansion and constant
    recomputation declarations.
    """
    problem = check_dr_component(ctype, params)
    if problem is not None:
        where, message = problem
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{ctype} {field_name}: {message}",
            f"{field_name}.params.{where}" if where else f"{field_name}.params",
        )
    values = {**DR_DEFAULTS[ctype], **{k: v for k, v in params.items() if v is not None}}

    def names(key: str, allowed: Any) -> tuple[str, ...] | None:
        selected = values.get(key)
        if selected is None:
            return None
        missing = [n for n in selected if n not in allowed]
        if missing:
            raise SpecRejected(
                "NAME_MISSING",
                f"{ctype} {key} not found in the compiled model: {missing}",
                f"{field_name}.params.{key}",
            )
        return tuple(_body_name_pattern(n) for n in selected)

    scalar_joints = catalog.joints - catalog.non_scalar_joints
    selection: dict[str, Any] = {}
    for key, allowed in (
        ("geom_names", catalog.geoms),
        ("body_names", catalog.bodies),
        ("joint_names", scalar_joints),
    ):
        selected = names(key, allowed)
        if selected is not None:
            selection[key] = selected
    asset_cfg = SceneEntityCfg(_ROBOT_ENTITY, **selection)

    def pair(key: str) -> tuple[float, float]:
        return (float(values[key][0]), float(values[key][1]))

    if ctype == "geom_friction_randomize":
        func, kwargs = dr.geom_friction, {
            "ranges": pair("range"),
            "operation": values["operation"],
            "shared_random": values["shared"],
        }
    elif ctype == "encoder_bias_randomize":
        func, kwargs = dr.encoder_bias, {"bias_range": pair("range")}
    elif ctype == "body_com_randomize":
        func, kwargs = dr.body_com_offset, {"ranges": pair("range"), "operation": "add"}
    elif ctype == "joint_armature_randomize":
        func, kwargs = dr.joint_armature, {"ranges": pair("scale_range"), "operation": "scale"}
    elif ctype == "body_mass_inertia_randomize":
        # pseudo-inertia scales mass and inertia by exp(2 * alpha)
        low, high = pair("scale_range")
        func, kwargs = dr.pseudo_inertia, {"alpha_range": (0.5 * math.log(low), 0.5 * math.log(high))}
    else:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported event: {ctype}", ctype)
    return EventTermCfg(func=func, mode=values["mode"], params={"asset_cfg": asset_cfg, **kwargs})


def _robot_asset_cfg(
    *,
    body_name: str | None = None,
    joint_names: list[str] | None = None,
    preserve_order: bool = False,
) -> SceneEntityCfg:
    if body_name is not None and joint_names is not None:
        return SceneEntityCfg(
            _ROBOT_ENTITY,
            body_names=(_body_name_pattern(body_name),),
            joint_names=tuple(joint_names),
        )
    if body_name is not None:
        return SceneEntityCfg(_ROBOT_ENTITY, body_names=(_body_name_pattern(body_name),))
    if joint_names is not None:
        return SceneEntityCfg(
            _ROBOT_ENTITY, joint_names=tuple(joint_names), preserve_order=preserve_order
        )
    return SceneEntityCfg(_ROBOT_ENTITY)


def _require_free_joint_root(catalog: Any, component_type: str, root_body: str | None) -> None:
    """Root-only events need exactly one free joint, and it must sit on the robot root body."""
    issue = check_free_joint_count(component_type, int(catalog.free_joint_count))
    if issue is not None:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", issue.message, f"{component_type}.{issue.path}")
    if root_body is not None and tuple(catalog.free_joint_bodies) != (root_body,):
        raise SpecRejected(
            "UNSUPPORTED_BY_ENGINE",
            f"{component_type} requires the free joint on the robot root body {root_body!r} "
            f"(it is on {catalog.free_joint_bodies[0]!r})",
            f"{component_type}.body_name",
        )


def _recovery_reward_term(
    ctype: str,
    params: dict[str, Any],
    *,
    name: str,
    weight: float,
    base_body: str,
    bodies: Any,
) -> RewardTermCfg:
    """Build one of the recovery rewards (ORW-59); params are validated by ``recovery_checks``."""
    field = f"rewards.{name}"
    if ctype == "orientation_progress":
        spec: Any = parse_orientation_progress(params, field_name=field)
        extra: dict[str, Any] = {
            "active_below_upright": spec.active_below_upright,
            "max_delta": spec.max_delta,
        }
        func: Any = orientation_progress
    elif ctype == "height_progress":
        spec = parse_height_progress(params, field_name=field)
        extra = {
            "target_height": spec.target_height,
            "min_height": spec.min_height,
            "max_delta": spec.max_delta,
        }
        func = height_progress
    elif ctype == "upward_velocity":
        spec = parse_upward_velocity(params, field_name=field)
        extra = {
            "max_height": spec.max_height,
            "min_tilt_rad": spec.min_tilt_rad,
            "max_velocity": spec.max_velocity,
        }
        func = upward_velocity
    else:
        parser = parse_state_condition_penalty if ctype == "state_condition_penalty" else parse_recovery_success_bonus
        spec = parser(params, field_name=field)
        extra = {
            "upright_below": spec.upright_below,
            "upright_above": spec.upright_above,
            "height_below": spec.height_below,
            "height_above": spec.height_above,
            "hold_steps": spec.hold_steps,
            "mode": "continuous" if ctype == "state_condition_penalty" else spec.mode,
        }
        func = state_condition
    target_body = resolve_target_body(
        params,
        base_body=base_body,
        bodies=bodies,
        component_type=ctype,
    )
    return RewardTermCfg(
        func=func,
        weight=weight,
        params={"asset_cfg": _robot_asset_cfg(body_name=target_body), **extra},
    )


def _first_velocity_command_name(commands: dict[str, Any]) -> str | None:
    for name, cfg in commands.items():
        if isinstance(cfg, UniformVelocityCommandCfg):
            return name
    return None


def _check_gait_params(
    ctype: str,
    params: dict[str, Any],
    *,
    name: str,
    scene: dict[str, Any],
    command_items: list[dict[str, Any]],
) -> None:
    check = check_pose_component if ctype in POSE_REWARD_PARAMS else check_gait_component
    problem = check(ctype, params, sensors=scene.get("sensors"), commands=command_items)
    if problem is None:
        return
    target, message = problem
    if not target.startswith("scene."):
        target = f"rewards.{name}.{target}" if target else f"rewards.{name}"
    raise SpecRejected("UNSUPPORTED_BY_ENGINE", message, target)


def _gait_reward_term(
    ctype: str,
    params: dict[str, Any],
    *,
    weight: float,
    scene: dict[str, Any],
    command_items: list[dict[str, Any]],
    catalog: Any,
    base_body: str,
) -> RewardTermCfg:
    """Build one ORW-81 gait reward from params already accepted by ``_check_gait_params``."""
    values = {
        **GAIT_DEFAULTS.get(ctype, {}),
        **{key: value for key, value in params.items() if value is not None},
    }
    sensors = scene.get("sensors") or {}

    def joints(names: list[str]) -> SceneEntityCfg:
        _validate_names_present(names, allowed=catalog.joints, kind="joint")
        return _robot_asset_cfg(
            joint_names=[_body_name_pattern(n) for n in names], preserve_order=True
        )

    def sites(names: list[str]) -> SceneEntityCfg:
        _validate_names_present(names, allowed=catalog.sites, kind="site")
        return SceneEntityCfg(
            _ROBOT_ENTITY,
            site_names=tuple(_body_name_pattern(n) for n in names),
            preserve_order=True,
        )

    def body() -> SceneEntityCfg:
        target = resolve_target_body(
            values, base_body=base_body, bodies=catalog.bodies, component_type=ctype
        )
        return _robot_asset_cfg(body_name=target)

    def twist() -> str:
        if "command_name" in values:
            return values["command_name"]
        return next(
            str(item.get("name") or item["component_type"])
            for item in command_items
            if item.get("component_type") == "uniform_velocity"
        )

    def gated_by_command() -> dict[str, Any]:
        return {"command_name": twist(), "command_threshold": values["command_threshold"]}

    func: Any
    kwargs: dict[str, Any]
    if ctype == "upright_gaussian":
        func, kwargs = gait_terms.upright, {"std": values["std"], "asset_cfg": body()}
    elif ctype == "posture_by_speed":
        _validate_names_present(values["joint_names"], allowed=catalog.joints, kind="joint")
        func, kwargs = gait_terms.variable_posture, {
            # Model order (no preserve_order): mjlab matches the std tables in model order.
            "asset_cfg": _robot_asset_cfg(
                joint_names=[_body_name_pattern(n) for n in values["joint_names"]]
            ),
            "command_name": twist(),
            "std_standing": values["std_standing"],
            "std_walking": values["std_walking"],
            "std_running": values["std_running"],
            "walking_threshold": values["walking_threshold"],
            "running_threshold": values["running_threshold"],
        }
    elif ctype == "body_ang_vel_xy_l2":
        if "gate_height_low" in values:
            func = pose_terms.body_ang_vel_xy_l2_gated
            kwargs = {key: value for key, value in values.items() if key.startswith("gate_")}
            kwargs["asset_cfg"] = body()
        else:
            func, kwargs = gait_terms.body_angular_velocity_penalty, {"asset_cfg": body()}
    elif ctype == "angular_momentum_l2":
        func, kwargs = gait_terms.angular_momentum_penalty, {"sensor_name": ANGULAR_MOMENTUM_SENSOR}
    elif ctype == "joint_pos_limits":
        names = values.get("joint_names")
        asset_cfg = _robot_asset_cfg() if names in (None, ["*"]) else joints(names)
        func, kwargs = gait_terms.joint_pos_limits, {"asset_cfg": asset_cfg}
    elif ctype == "feet_air_time":
        func, kwargs = gait_terms.feet_air_time, {
            "sensor_name": FEET_CONTACT_SENSOR,
            "threshold_min": values["threshold_min"],
            "threshold_max": values["threshold_max"],
            **gated_by_command(),
        }
    elif ctype == "feet_clearance":
        func, kwargs = gait_terms.feet_clearance, {
            "height_sensor_name": FOOT_HEIGHT_SENSOR,
            "target_height": values["target_height"],
            "asset_cfg": sites(list(sensors["foot_height"]["site_names"])),
            **gated_by_command(),
        }
    elif ctype == "feet_swing_height":
        func, kwargs = gait_terms.feet_swing_height, {
            "sensor_name": FEET_CONTACT_SENSOR,
            "height_sensor_name": FOOT_HEIGHT_SENSOR,
            "target_height": values["target_height"],
            **gated_by_command(),
        }
    elif ctype == "feet_slip":
        func, kwargs = gait_terms.feet_slip, {
            "sensor_name": FEET_CONTACT_SENSOR,
            "asset_cfg": sites(values["foot_site_names"]),
            **gated_by_command(),
        }
    elif ctype == "self_collision":
        func, kwargs = gait_terms.self_collision_cost, {"sensor_name": SELF_COLLISION_SENSOR}
    elif ctype == "command_joint_pos_tracking":
        func, kwargs = gait_terms.command_joint_pos_tracking, {
            "command_name": values["command_name"],
            "std": values["std"],
            "asset_cfg": joints(values["joint_names"]),
        }
    else:
        assert ctype == "command_joint_bias", ctype
        func = gait_terms.command_joint_bias
        kwargs = {key: value for key, value in values.items() if key != "joint_names"}
        kwargs["joint_order"] = tuple(values["joint_names"])
        kwargs["asset_cfg"] = joints(values["joint_names"])
    return RewardTermCfg(func=func, weight=weight, params=kwargs)


def _pose_reward_term(
    ctype: str,
    params: dict[str, Any],
    *,
    weight: float,
    catalog: Any,
    base_body: str,
) -> RewardTermCfg:
    """Build one ORW-82 reward from params already accepted by ``_check_gait_params``."""
    values = {
        **POSE_DEFAULTS.get(ctype, {}),
        **{key: value for key, value in params.items() if value is not None},
    }

    def body() -> SceneEntityCfg:
        target = resolve_target_body(
            values, base_body=base_body, bodies=catalog.bodies, component_type=ctype
        )
        return _robot_asset_cfg(body_name=target)

    def joints() -> dict[str, Any]:
        names = values["joint_names"]
        _validate_names_present(names, allowed=catalog.joints, kind="joint")
        overrides = values.get("target_overrides") or {}
        return {
            "asset_cfg": _robot_asset_cfg(
                joint_names=[_body_name_pattern(n) for n in names], preserve_order=True
            ),
            "target_overrides": tuple(
                (names.index(name), float(angle)) for name, angle in overrides.items()
            ),
        }

    def pick(*keys: str) -> dict[str, Any]:
        return {key: values[key] for key in keys}

    func: Any
    kwargs: dict[str, Any]
    if ctype == "joint_target_gaussian":
        func, kwargs = pose_terms.joint_target_gaussian, {**pick("std"), **joints()}
    elif ctype == "joint_target_l1":
        func, kwargs = pose_terms.joint_target_l1, joints()
    elif ctype == "base_height_gaussian":
        func = pose_terms.base_height_gaussian
        kwargs = {**pick("target_height", "std"), "asset_cfg": body()}
    elif ctype == "base_height_l1":
        func, kwargs = pose_terms.base_height_l1, {**pick("target_height"), "asset_cfg": body()}
    elif ctype == "base_vertical_accel_l1":
        func, kwargs = pose_terms.base_vertical_accel_l1, {"asset_cfg": body()}
    elif ctype == "upright_cos":
        func, kwargs = pose_terms.upright_cos, {"asset_cfg": body()}
    elif ctype == "upright_cos_gaussian":
        gate = pick("gate_height_low", "gate_height_high") if "gate_height_low" in values else {}
        func, kwargs = pose_terms.upright_cos_gaussian, {**pick("std"), **gate, "asset_cfg": body()}
    elif ctype == "standing_composite":
        func = pose_terms.standing_composite
        kwargs = {
            **pick("target_height", "height_std", "upright_std", "pose_std"),
            **joints(),
            "body_cfg": body(),
        }
    elif ctype == "body_pose_command_tracking":
        func = pose_terms.body_pose_command_tracking
        kwargs = {
            **pick("command_name", "nominal_height", "z_std", "angle_std"),
            "axis_weights": tuple(values["axis_weights"]),
            "asset_cfg": body(),
        }
    else:
        assert ctype == "joint_torque_rate_l2", ctype
        func, kwargs = pose_terms.joint_torque_rate_l2, {}
    return RewardTermCfg(func=func, weight=weight, params=kwargs)


def _robot_entity_cfg(
    spec: SmokeSpec,
    *,
    actuator_models: tuple[ActuatorModelSpec, ...] | None = None,
    decimation: int = 4,
    extra_max_delay_by_model: dict[str, int] | None = None,
    global_extra_max_delay: int = 0,
    extra_max_half_gap_by_model: dict[str, float] | None = None,
    global_extra_max_half_gap: float = 0.0,
    soft_joint_pos_limit_factor: float = 1.0,
    collisions: tuple[CollisionCfg, ...] = (),
) -> EntityCfg:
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
        init_joint_pos = {
            str(k): parse_finite_float(
                v,
                default=0.0,
                field_name=f"scene.robot_init.joint_positions.{k}",
            )
            for k, v in joint_positions.items()
        }
    else:
        init_joint_pos = {".*": 0.0}

    init_pos = parse_vec3(
        position,
        default=(0.0, 0.0, 0.0),
        field_name="scene.robot_init.position",
    )
    init_rot = parse_quat(
        orientation,
        field_name="scene.robot_init.orientation",
    )

    assets = collect_mjcf_assets(
        mjcf_path,
        workspace_root=spec.workspace_root,
        model_assets_dir=spec.model_assets_dir,
    )

    def spec_fn() -> mujoco.MjSpec:
        if assets:
            return mujoco.MjSpec.from_file(str(mjcf_path), assets=assets)
        return mujoco.MjSpec.from_file(str(mjcf_path))

    if actuator_models is None:
        actuator_cfgs = (XmlActuatorCfg(target_names_expr=tuple(controlled)),)
    else:
        actuator_cfgs = build_actuator_cfgs(
            actuator_models,
            decimation=decimation,
            extra_max_delay_by_model=extra_max_delay_by_model,
            global_extra_max_delay=global_extra_max_delay,
            extra_max_half_gap_by_model=extra_max_half_gap_by_model,
            global_extra_max_half_gap=global_extra_max_half_gap,
        )

    return EntityCfg(
        spec_fn=spec_fn,
        init_state=EntityCfg.InitialStateCfg(
            pos=init_pos,
            rot=init_rot,
            joint_pos=init_joint_pos,
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=actuator_cfgs,
            soft_joint_pos_limit_factor=soft_joint_pos_limit_factor,
        ),
        collisions=collisions,
    )


# Scene sensor names are fixed; reward / critic terms look them up in ``env.scene``.
FEET_CONTACT_SENSOR = "feet_contact"
SELF_COLLISION_SENSOR = "self_collision"
FOOT_HEIGHT_SENSOR = "foot_height"
# mjlab keys builtin sensors by "<entity>/<name>". Prefixed so it cannot clash with a
# subtreeangmom sensor the MJCF already declares.
_ANGULAR_MOMENTUM_NAME = "orbit_angular_momentum"
ANGULAR_MOMENTUM_SENSOR = f"{_ROBOT_ENTITY}/{_ANGULAR_MOMENTUM_NAME}"


def _foundation_sensors(params: dict[str, Any], catalog: Any) -> list[SensorCfg]:
    def present(names: tuple[str, ...], allowed: Any, kind: str, field: str) -> None:
        missing = [name for name in names if name not in allowed]
        if missing:
            raise SpecRejected(
                "NAME_MISSING", f"{field}: {kind} not in model: {', '.join(missing)}", field
            )

    out: list[SensorCfg] = []
    feet = params.get("feet_contact")
    if feet:
        present(feet["geom_names"], catalog.geoms, "geom", "scene.sensors.feet_contact.geom_names")
        out.append(
            ContactSensorCfg(
                name=FEET_CONTACT_SENSOR,
                # No ``entity``: mjlab would reorder the geoms into model order.
                primary=ContactMatch(
                    mode="geom",
                    pattern=tuple(f"{_ROBOT_ENTITY}/{g}" for g in feet["geom_names"]),
                ),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"),
                reduce="netforce",
                num_slots=1,
                track_air_time=True,
            )
        )
    self_collision = params.get("self_collision")
    if self_collision:
        body = self_collision["body_name"]
        present((body,), catalog.bodies, "body", "scene.sensors.self_collision.body_name")
        match = ContactMatch(mode="subtree", pattern=body, entity=_ROBOT_ENTITY)
        out.append(
            ContactSensorCfg(
                name=SELF_COLLISION_SENSOR,
                primary=match,
                secondary=match,
                fields=("found",),
                # Not "none": MuJoCo 4.1 (ORBIT's) compiles a found-only, unreduced sensor to
                # the position stage, which mujoco_warp never evaluates (it reads 0 forever).
                # MuJoCo 3.10 (Replica's) does not, so Replica's "none" sensor works. With one slot,
                # ``found`` is the match count under either reduction.
                reduce="maxforce",
                num_slots=1,
            )
        )
    height = params.get("foot_height")
    if height:
        present(height["site_names"], catalog.sites, "site", "scene.sensors.foot_height.site_names")
        out.append(
            TerrainHeightSensorCfg(
                name=FOOT_HEIGHT_SENSOR,
                frame=tuple(
                    ObjRef(type="site", name=s, entity=_ROBOT_ENTITY) for s in height["site_names"]
                ),
                pattern=RingPatternCfg(
                    rings=(RingPatternCfg.Ring(height["ring_radius"], height["ring_samples"]),),
                    include_center=True,
                    direction=(0.0, 0.0, -1.0),
                ),
                ray_alignment="yaw",
                max_distance=height["max_distance"],
                include_geom_groups=(0,),
                reduction="min",
            )
        )
    momentum = params.get("angular_momentum")
    if momentum:
        body = momentum["body_name"]
        present((body,), catalog.bodies, "body", "scene.sensors.angular_momentum.body_name")
        # Added even when the MJCF declares its own subtreeangmom, so the name is stable.
        out.append(
            BuiltinSensorCfg(
                name=_ANGULAR_MOMENTUM_NAME,
                sensor_type="subtreeangmom",
                obj=ObjRef(type="body", name=body, entity=_ROBOT_ENTITY),
            )
        )
    return out


def _collision_cfgs(params: dict[str, Any] | None) -> tuple[CollisionCfg, ...]:
    if params is None:
        return ()
    overrides = params["overrides"]

    def value(key: str) -> Any:
        # mjlab resolves dicts first-match-wins, so overrides go before the catch-all base.
        by_pattern = {
            pattern: item[key]
            for item in overrides
            if item.get(key) is not None
            for pattern in item["geom_names"]
        }
        if not by_pattern:
            return params[key]
        if params[key] is not None:
            by_pattern.setdefault(".*", params[key])
        return by_pattern

    return (
        CollisionCfg(
            geom_names_expr=params["geom_names"],
            contype=value("contype"),
            conaffinity=value("conaffinity"),
            condim=value("condim"),
            priority=value("priority"),
            friction=value("friction"),
            disable_other_geoms=params["disable_other_geoms"],
        ),
    )


def _box_obstacle_entity(obstacle: dict[str, Any]) -> EntityCfg:
    name = str(obstacle.get("name") or "obstacle")
    position = obstacle.get("position") or {}
    half = obstacle.get("half_extents") or {}
    orientation = obstacle.get("orientation") or {}
    pos = parse_vec3(position, default=(0.0, 0.0, 0.0), field_name=f"scene.obstacles.{name}.position")
    size = parse_vec3(
        half,
        default=(0.25, 0.25, 0.25),
        field_name=f"scene.obstacles.{name}.half_extents",
        positive=True,
    )
    quat = parse_quat(orientation, field_name=f"scene.obstacles.{name}.orientation")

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


class _WarpMujocoCfg(MujocoCfg):
    def apply(self, model: mujoco.MjModel) -> None:
        super().apply(model)
        # Warp rejects nonzero margins for box/mesh CCD. Inspect the assembled
        # scene (including inherited defaults) and keep the MJCF margins intact.
        box = model.geom_type == mujoco.mjtGeom.mjGEOM_BOX
        convex = box | (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
        flags = mujoco.mjtDisableBit
        explicit = {
            (min(i, j), max(i, j)): margin
            for i, j, margin in zip(model.pair_geom1, model.pair_geom2, model.pair_margin, strict=True)
        }
        if not explicit and not (convex & (model.geom_margin != 0)).any():
            return
        weld = model.body_weldid[model.geom_bodyid]
        parent = model.body_weldid[model.body_parentid[weld]]
        filter_parent = not (model.opt.disableflags & flags.mjDSBL_FILTERPARENT)
        excluded = set(model.exclude_signature)
        candidates = convex & ((model.geom_contype | model.geom_conaffinity) != 0)
        for i, j in explicit:
            candidates[i], candidates[j] = convex[i], convex[j]
        indices = candidates.nonzero()[0]
        for offset, i in enumerate(indices):
            for j in indices[offset + 1:]:
                # Explicit pairs override both automatic filtering and geom margins.
                if (i, j) in explicit:
                    if not explicit[i, j]:
                        continue
                else:
                    if not (model.geom_margin[i] or model.geom_margin[j]):
                        continue
                    if weld[i] == weld[j] or (
                        filter_parent and weld[i] and weld[j]
                        and (weld[i] == parent[j] or weld[j] == parent[i])
                    ):
                        continue
                    if not ((model.geom_contype[i] & model.geom_conaffinity[j])
                            or (model.geom_contype[j] & model.geom_conaffinity[i])):
                        continue
                    if (int(model.geom_bodyid[i]) << 16) + model.geom_bodyid[j] in excluded:
                        continue
                model.opt.disableflags |= flags.mjDSBL_MULTICCD
                if box[i] and box[j]:
                    model.opt.disableflags |= flags.mjDSBL_NATIVECCD
                    return


_SURFACE_SAFE_SUB_TERRAINS: dict[type, type] = {}


def _surface_safe(base: type) -> type:
    """Subclass an mjlab heightfield sub-terrain so its spawn origin sits on the surface top.

    mjlab 1.3.0 places some heightfield origins below the local surface (``hf_random_uniform``
    uses ``mean(noise_range)`` although the field is shifted so its minimum is z=0;
    ``hf_wave`` uses z=0 although the field spans ``[-h/2, +h/2]``). The wrapper raises the
    origin z to the top of the generated heightfield's bounding box (geom z + hfield max
    height), which is at or above every surface point of the patch, including spline overshoot.
    """
    cached = _SURFACE_SAFE_SUB_TERRAINS.get(base)
    if cached is not None:
        return cached

    @dataclass(kw_only=True)
    class _SurfaceSafe(base):  # type: ignore[misc, valid-type]
        def function(self, difficulty, spec, rng):  # type: ignore[no-untyped-def]
            output = super().function(difficulty, spec, rng)
            tops = [
                float(geom.geom.pos[2]) + float(geom.hfield.size[2])
                for geom in output.geometries
                if geom.geom is not None and geom.hfield is not None
            ]
            if tops and float(output.origin[2]) < max(tops):
                origin = output.origin.copy()
                origin[2] = max(tops)
                output.origin = origin
            return output

    _SurfaceSafe.__name__ = _SurfaceSafe.__qualname__ = f"SurfaceSafe{base.__name__}"
    _SURFACE_SAFE_SUB_TERRAINS[base] = _SurfaceSafe
    return _SurfaceSafe


def _build_terrain_entity_cfg(terrain: TerrainSpec | None, *, env_spacing: float) -> TerrainEntityCfg:
    """Translate ``scene.terrain`` into a TerrainEntityCfg (flat plane when unset/"plane").

    The generator centers the patch grid on the world origin and returns one spawn origin per
    patch at the patch center. Heightfield origins are raised to the top of the patch's
    heightfield (see ``_surface_safe``); ``box_random_grid`` origins are on the center platform.
    Robots are only placed on these origins by a root reset event, which ``build_env_cfg``
    always adds for non-plane terrain, and ``scene.robot_init.position`` is applied relative to
    the origin.
    """
    if terrain is None:
        return TerrainEntityCfg(terrain_type="plane", env_spacing=env_spacing)

    sub: Any
    if terrain.kind == "hf_random_uniform":
        assert terrain.amplitude_range is not None
        sub = _surface_safe(HfRandomUniformTerrainCfg)(
            noise_range=terrain.amplitude_range,
            noise_step=max(0.005, terrain.vertical_scale),
            downsampled_scale=terrain_random_uniform_coarse_scale(
                terrain.size_x, terrain.size_y, terrain.border_width, terrain.horizontal_scale
            ),
            horizontal_scale=terrain.horizontal_scale,
            vertical_scale=terrain.vertical_scale,
            border_width=terrain.border_width,
        )
    elif terrain.kind == "hf_pyramid_sloped":
        assert terrain.slope_range is not None
        sub = _surface_safe(HfPyramidSlopedTerrainCfg)(
            slope_range=terrain.slope_range,
            platform_width=terrain.platform_width,
            border_width=terrain.border_width,
            horizontal_scale=terrain.horizontal_scale,
            vertical_scale=terrain.vertical_scale,
        )
    elif terrain.kind == "hf_perlin_noise":
        assert terrain.amplitude_range is not None
        sub = _surface_safe(HfPerlinNoiseTerrainCfg)(
            height_range=terrain.amplitude_range,
            horizontal_scale=terrain.horizontal_scale,
            resolution=terrain.horizontal_scale,
            border_width=terrain.border_width,
        )
    elif terrain.kind == "hf_wave":
        assert terrain.amplitude_range is not None
        sub = _surface_safe(HfWaveTerrainCfg)(
            amplitude_range=terrain.amplitude_range,
            num_waves=terrain.num_waves,
            horizontal_scale=terrain.horizontal_scale,
            vertical_scale=terrain.vertical_scale,
            border_width=terrain.border_width,
        )
    elif terrain.kind == "box_random_grid":
        assert terrain.amplitude_range is not None
        sub = BoxRandomGridTerrainCfg(
            grid_width=terrain.grid_width,
            grid_height_range=terrain.amplitude_range,
            platform_width=terrain.platform_width,
            border_width=terrain.border_width if terrain.border_width > 0 else 0.25,
        )
    else:  # pragma: no cover - parse_scene_terrain rejects unknown kinds
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported terrain kind {terrain.kind!r}", "scene.terrain.kind")

    generator = TerrainGeneratorCfg(
        seed=terrain.seed,
        size=(terrain.size_x, terrain.size_y),
        num_rows=terrain.num_rows,
        num_cols=terrain.num_cols,
        difficulty_range=terrain.difficulty_range,
        curriculum=False,
        sub_terrains={terrain.kind: sub},
    )
    return TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=generator,
        env_spacing=env_spacing,
    )
def _backlash_source_model_names(
    task_revision: dict[str, Any],
    actuator_models: tuple[ActuatorModelSpec, ...],
) -> set[str]:
    """Model names receiving backlash from static config or DR ``half_gap_range``.

    DR sources include an explicit ``actuator_model_name`` and global DR (no name),
    which applies to every configured model.
    """
    all_names = {m.name for m in actuator_models}
    names = {m.name for m in actuator_models if m.backlash is not None}
    for item in _component_items(task_revision, "randomization"):
        if item.get("component_type") != "actuator_dynamics_randomize":
            continue
        params = item.get("params")
        if not isinstance(params, dict) or params.get("half_gap_range") is None:
            continue
        target_name = params.get("actuator_model_name")
        if isinstance(target_name, str) and target_name:
            names.add(target_name)
        else:
            names.update(all_names)
    return names


def _check_xml_backlash_command_fields(
    spec: SmokeSpec,
    task_revision: dict[str, Any],
    actuator_models: tuple[ActuatorModelSpec, ...] | None,
) -> None:
    """Reject backlash (static or DR half_gap_range) on non-position XML actuators.

    Only consulted when an ``xml`` actuator model ends up with backlash, so legacy tasks
    never load the MJCF here.
    """
    if not actuator_models:
        return
    backlash_names = _backlash_source_model_names(task_revision, actuator_models)
    xml_models = [
        m for m in actuator_models if m.kind == "xml" and m.name in backlash_names
    ]
    if not xml_models:
        return
    assets = collect_mjcf_assets(
        spec.compiled_mjcf_path,
        workspace_root=spec.workspace_root,
        model_assets_dir=spec.model_assets_dir,
    )
    if assets:
        mj_spec = mujoco.MjSpec.from_file(str(spec.compiled_mjcf_path), assets=assets)
    else:
        mj_spec = mujoco.MjSpec.from_file(str(spec.compiled_mjcf_path))
    field_by_target: dict[str, str] = {}
    for actuator in mj_spec.actuators:
        try:
            field_by_target.setdefault(str(actuator.target), detect_command_field(actuator))
        except ValueError:
            field_by_target.setdefault(str(actuator.target), "unsupported")
    for model in xml_models:
        for joint in model.matched_joints:
            field = field_by_target.get(joint)
            if field is None or field == "position":
                continue
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"scene.actuator_models[{model.name}].backlash requires a position command; "
                f"joint {joint!r} XML actuator resolves to command_field {field!r}",
                f"scene.actuator_models.{model.name}.backlash",
            )


def build_env_cfg(spec: SmokeSpec) -> ManagerBasedRlEnvCfg:
    """Build a ManagerBasedRlEnvCfg for the smoke / train entrypoint."""
    task = spec.task_revision
    binding = _binding(task)
    scene = _scene_dict(task)
    reject_unsupported_scene_fields(scene)
    scene_rand = parse_scene_randomization(scene)

    physics = scene.get("physics") or {}
    gravity = parse_vec3(
        physics.get("gravity"),
        default=(0.0, 0.0, -9.81),
        field_name="scene.physics.gravity",
    )
    timestep = parse_positive_float(
        physics.get("timestep"),
        default=0.005,
        field_name="scene.physics.timestep",
    )
    decimation = resolve_decimation(task, timestep=timestep)

    catalog = extract_mjcf_names(spec.compiled_mjcf_path)
    act_map = dict(catalog.actuator_targets)
    controlled_joints = list(binding.get("controlled_joints") or [])
    if not controlled_joints:
        controlled_joints = [act_map[a] for a in binding.get("actuators") or [] if a in act_map]
    terrain_spec = parse_scene_terrain(scene)
    actuator_models = parse_scene_actuator_models(scene, controlled_joints=controlled_joints)
    _check_xml_backlash_command_fields(spec, task, actuator_models)
    actuator_model_names = frozenset(m.name for m in actuator_models) if actuator_models else frozenset()
    extra_max_delay_by_model: dict[str, int] = {}
    global_extra_max_delay = 0
    extra_max_half_gap_by_model: dict[str, float] = {}
    global_extra_max_half_gap = 0.0
    base_body = str(binding.get("base_body") or "")
    root_body = catalog.root_body

    def _resolve_body_binding(
        params: dict[str, Any],
        *,
        component_type: str,
    ) -> tuple[bool, SceneEntityCfg]:
        target_body = resolve_target_body(
            params,
            base_body=base_body,
            bodies=catalog.bodies,
            component_type=component_type,
        )
        if root_body is not None and target_body == root_body:
            return True, _robot_asset_cfg()
        return False, _robot_asset_cfg(body_name=target_body)

    foundations = parse_scene_foundations(scene)
    sensors: list[SensorCfg] = _foundation_sensors(foundations.get("sensors") or {}, catalog)
    used_sensor_names: set[str] = {sensor.name for sensor in sensors}
    contact_sensor_by_bodies: dict[tuple[str, ...], str] = {}

    # Commands
    commands: dict[str, Any] = {}
    command_types: dict[str, str] = {}
    for item in _component_items(task, "commands"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        if name in commands:
            raise SpecRejected(
                "UNSUPPORTED_BY_ENGINE",
                f"duplicate command name: {name}",
                f"commands.{name}",
            )
        command_types[name] = ctype
        if ctype == "uniform_velocity":
            heading_command = bool(params.get("heading_command", False))
            ranges = UniformVelocityCommandCfg.Ranges(
                lin_vel_x=float_pair(params.get("lin_vel_x"), default=(-1.0, 1.0), field_name="lin_vel_x"),
                lin_vel_y=float_pair(params.get("lin_vel_y"), default=(-0.5, 0.5), field_name="lin_vel_y"),
                ang_vel_z=float_pair(params.get("ang_vel_z"), default=(-1.0, 1.0), field_name="ang_vel_z"),
                heading=(-3.141592653589793, 3.141592653589793) if heading_command else None,
            )
            problem = check_command_params(ctype, params)
            if problem is not None:
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", problem[1], f"commands.{name}.{problem[0]}")
            mix = {
                key: float(params[key])
                for key in VELOCITY_MIX_PARAMS
                if key != "resampling_time_range" and params.get(key) is not None
            }
            times = params.get("resampling_time_range")
            command_cls = UniformVelocityCommandCfg
            if mix.get("rel_turn_in_place_envs", 0.0) > 0.0:
                command_cls = TurnInPlaceVelocityCommandCfg
            else:
                mix.pop("rel_turn_in_place_envs", None)
            commands[name] = command_cls(
                entity_name=_ROBOT_ENTITY,
                resampling_time_range=(10.0, 10.0) if times is None else (float(times[0]), float(times[1])),
                heading_command=heading_command,
                debug_vis=False,
                ranges=ranges,
                **mix,
            )
        elif ctype == "uniform_vector":
            vec_params = parse_uniform_vector_params(
                params,
                field_prefix=f"commands.{name}",
            )
            problem = check_command_params(ctype, params)
            if problem is not None:
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", problem[1], f"commands.{name}.{problem[0]}")
            commands[name] = UniformVectorCommandCfg(
                zero_command_prob=float(params.get("zero_command_prob") or 0.0),
                dimension=vec_params.dimension,
                low=vec_params.low,
                high=vec_params.high,
                resampling_time_range=vec_params.resampling_time_range,
                debug_vis=False,
            )
        else:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported command: {ctype}", ctype)

    velocity_command_name = _first_velocity_command_name(commands)

    # Observations — each policy contract becomes its own mjlab group.
    contracts = validate_observation_bundle(task)

    def _build_obs_terms(items: list[dict[str, Any]], *, group_name: str) -> dict[str, ObservationTermCfg]:
        obs_terms: dict[str, ObservationTermCfg] = {}
        for item in items:
            ctype = str(item["component_type"])
            _require_supported(ctype)
            params = item.get("params") or {}
            name = str(item.get("name") or ctype)
            scale = parse_finite_float(
                params.get("scale"),
                default=1.0,
                field_name=f"observations.{group_name}.{name}.scale",
            )
            corruption: dict[str, Any] = {}
            if params.get("noise") is not None:
                low, high = params["noise"]
                corruption["noise"] = UniformNoiseCfg(n_min=float(low), n_max=float(high))
            delay = delay_settings(params)
            if delay is not None:
                corruption.update({f"delay_{key}": value for key, value in delay.items()})
            if ctype == "joint_pos":
                joint_names = _string_list(params.get("joint_names"), default=controlled_joints)
                robot_init = scene.get("robot_init") or {}
                home_positions = (
                    robot_init.get("joint_positions") if isinstance(robot_init, dict) else {}
                )
                available_joint_names = sorted(catalog.joints - catalog.non_scalar_joints)
                relative_to = validate_joint_pos_params(
                    params,
                    robot_init_joint_positions=home_positions,
                    field_prefix=f"observations.{group_name}.{name}",
                    available_joint_names=available_joint_names,
                )
                biased = params.get("biased")
                if biased is not None and not isinstance(biased, bool):
                    raise SpecRejected(
                        "UNSUPPORTED_BY_ENGINE",
                        f"observations.{group_name}.{name}.biased must be a boolean",
                        f"observations.{group_name}.{name}.biased",
                    )
                obs_terms[name] = ObservationTermCfg(
                    func=joint_pos_rel if relative_to == "default" else joint_pos,
                    params={
                        "asset_cfg": _robot_asset_cfg(
                            joint_names=joint_names,
                            preserve_order=relative_to == "default",
                        ),
                        **({"biased": True} if biased else {}),
                    },
                    scale=scale,
                )
            elif ctype == "joint_vel":
                joint_names = _string_list(params.get("joint_names"), default=controlled_joints)
                obs_terms[name] = ObservationTermCfg(
                    func=joint_vel,
                    params={"asset_cfg": _robot_asset_cfg(joint_names=joint_names)},
                    scale=scale,
                )
            elif ctype == "base_lin_vel":
                is_root, asset_cfg = _resolve_body_binding(params, component_type=ctype)
                obs_terms[name] = ObservationTermCfg(
                    func=base_lin_vel if is_root else body_lin_vel,
                    params={"asset_cfg": asset_cfg},
                    scale=scale,
                )
            elif ctype == "base_ang_vel":
                is_root, asset_cfg = _resolve_body_binding(params, component_type=ctype)
                obs_terms[name] = ObservationTermCfg(
                    func=base_ang_vel if is_root else body_ang_vel,
                    params={"asset_cfg": asset_cfg},
                    scale=scale,
                )
            elif ctype == "projected_gravity":
                is_root, asset_cfg = _resolve_body_binding(params, component_type=ctype)
                obs_terms[name] = ObservationTermCfg(
                    func=projected_gravity if is_root else body_projected_gravity,
                    params={"asset_cfg": asset_cfg},
                    scale=scale,
                )
            elif ctype == "imu_ang_vel":
                is_root, asset_cfg = _resolve_body_binding(params, component_type=ctype)
                obs_terms[name] = ObservationTermCfg(
                    func=imu_ang_vel,
                    params={
                        "asset_cfg": asset_cfg,
                        "max_misalignment_deg": misalignment_deg(params),
                        "root": is_root,
                    },
                    scale=scale,
                )
            elif ctype == "imu_projected_gravity":
                is_root, asset_cfg = _resolve_body_binding(params, component_type=ctype)
                obs_terms[name] = ObservationTermCfg(
                    func=imu_projected_gravity,
                    params={
                        "asset_cfg": asset_cfg,
                        "max_misalignment_deg": misalignment_deg(params),
                        "root": is_root,
                    },
                    scale=scale,
                )
            elif ctype == "foot_height":
                obs_terms[name] = ObservationTermCfg(
                    func=foot_height_obs, params={"sensor_name": FOOT_HEIGHT_SENSOR}, scale=scale
                )
            elif ctype == "foot_air_time":
                obs_terms[name] = ObservationTermCfg(
                    func=foot_air_time_obs, params={"sensor_name": FEET_CONTACT_SENSOR}, scale=scale
                )
            elif ctype == "foot_contact":
                obs_terms[name] = ObservationTermCfg(
                    func=velocity_foot_contact, params={"sensor_name": FEET_CONTACT_SENSOR}, scale=scale
                )
            elif ctype == "foot_contact_forces":
                obs_terms[name] = ObservationTermCfg(
                    func=foot_contact_forces_obs, params={"sensor_name": FEET_CONTACT_SENSOR}, scale=scale
                )
            elif ctype == "last_action":
                obs_terms[name] = ObservationTermCfg(func=last_action, scale=scale)
            elif ctype == "velocity_commands":
                if velocity_command_name is None:
                    raise SpecRejected(
                        "UNSUPPORTED_BY_ENGINE",
                        "velocity_commands requires a uniform_velocity command",
                        ctype,
                    )
                obs_terms[name] = ObservationTermCfg(
                    func=generated_commands,
                    params={"command_name": velocity_command_name},
                    scale=scale,
                )
            elif ctype == "vector_commands":
                command_name = resolve_vector_command_name(
                    params,
                    command_types=command_types,
                    field_prefix=f"observations.{group_name}.{name}",
                )
                obs_terms[name] = ObservationTermCfg(
                    func=generated_commands,
                    params={"command_name": command_name},
                    scale=scale,
                )
            elif ctype == "contact":
                default_bodies = list(binding.get("contact_bodies") or []) or sorted(catalog.bodies)
                body_names = _string_list(params.get("body_names"), default=default_bodies)
                if not body_names:
                    raise SpecRejected(
                        "BINDING_INCOMPLETE",
                        "contact observation requires body_names or model bodies",
                        ctype,
                    )
                _validate_names_present(body_names, allowed=catalog.bodies, kind="body")
                body_key = tuple(body_names)
                sensor_name = contact_sensor_by_bodies.get(body_key)
                if sensor_name is None:
                    preferred = (
                        f"obs_contact__{name}"
                        if group_name == "actor"
                        else f"obs_contact__{group_name}__{name}"
                    )
                    sensor_name = _unique_sensor_name(used_sensor_names, preferred)
                    sensors.append(
                        ContactSensorCfg(
                            name=sensor_name,
                            primary=ContactMatch(
                                mode="body",
                                pattern=body_key,
                                entity=_ROBOT_ENTITY,
                            ),
                            secondary=None,
                            fields=("found",),
                            reduce="maxforce",
                            num_slots=1,
                        )
                    )
                    contact_sensor_by_bodies[body_key] = sensor_name
                obs_terms[name] = ObservationTermCfg(
                    func=contact_obs,
                    params={"sensor_name": sensor_name},
                    scale=scale,
                )
            elif ctype == "sensor_reading":
                default_sensors = list(binding.get("pose_sensors") or []) or sorted(catalog.sensors)
                sensor_names = _string_list(params.get("sensor_names"), default=default_sensors)
                if not sensor_names:
                    raise SpecRejected(
                        "BINDING_INCOMPLETE",
                        "sensor_reading requires sensor_names or compiled model sensors",
                        ctype,
                    )
                _validate_names_present(sensor_names, allowed=catalog.sensors, kind="sensor")
                obs_terms[name] = ObservationTermCfg(
                    func=sensor_reading,
                    params={"sensor_names": tuple(sensor_names), "entity_name": _ROBOT_ENTITY},
                    scale=scale,
                )
            else:
                raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported observation: {ctype}", ctype)
            for key, value in corruption.items():
                setattr(obs_terms[name], key, value)
        return obs_terms

    observations: dict[str, ObservationGroupCfg] = {}
    actor_fields: list[dict[str, Any]] = []
    for contract in contracts:
        group_name = observation_group_name(contract)
        fields = [item for item in (contract.get("fields") or []) if isinstance(item, dict)]
        # Distillation teachers read clean inputs unless the scene opts in. An explicit
        # ``joint_pos.biased`` is kept: removing it would change what a resumed run feeds them.
        if contract.get("role") == "teacher" and not corruption_enabled(scene, TEACHER_CORRUPTION_FLAG):
            fields = nominal_fields(fields)
        elif contract.get("role") not in CORRUPTIBLE_ROLES:
            fields = privileged_fields(fields)
        if group_name == "actor":
            actor_fields = fields
        terms = _build_obs_terms(fields, group_name=group_name)
        if not terms:
            raise SpecRejected(
                "UNKNOWN_COMPONENT",
                f"observation contract {contract.get('contract_id')!r} must not be empty",
                "observation_contracts",
            )
        observations[group_name] = ObservationGroupCfg(
            terms=terms,
            concatenate_terms=True,
            enable_corruption=any(term.noise is not None for term in terms.values()),
        )

    if "actor" not in observations:
        raise SpecRejected("UNKNOWN_COMPONENT", "observations must not be empty", "observations")
    if "critic" not in observations:
        clean = privileged_fields(actor_fields)
        observations["critic"] = ObservationGroupCfg(
            terms=(
                dict(observations["actor"].terms)
                if clean == actor_fields
                else _build_obs_terms(clean, group_name="critic")
            ),
            concatenate_terms=True,
            enable_corruption=False,
        )

    # Actions — mjlab JointPositionActionCfg / JointEffortActionCfg actuator_names match joint names.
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
            joint_targets = _resolve_actuator_joint_targets(
                actuator_names,
                act_map=act_map,
                controlled_joints=controlled_joints,
            )
            if not joint_targets:
                raise SpecRejected("BINDING_INCOMPLETE", "joint_position requires actuators", ctype)
            scale = parse_finite_float(
                params.get("scale"),
                default=0.5,
                field_name=f"actions.{name}.scale",
            )
            use_default_offset = bool(params.get("use_default_offset", True))
            clip_cfg = _action_clip_cfg(params.get("clip"), joint_targets, name=name)
            runtime_scale_range = parse_action_runtime_scale_range(
                params.get("runtime_scale_range"),
                field_name=f"actions.{name}.runtime_scale_range",
            )
            target_limits = resolve_action_clip(
                params.get("joint_target_limits"),
                joint_names=list(joint_targets),
                field_name=f"actions.{name}.joint_target_limits",
            )
            if runtime_scale_range is not None or target_limits is not None:
                actions[name] = HardwareAlignedJointPositionActionCfg(
                    entity_name=_ROBOT_ENTITY,
                    actuator_names=tuple(joint_targets),
                    scale=scale,
                    use_default_offset=use_default_offset,
                    clip=clip_cfg,
                    runtime_scale_range=(
                        runtime_scale_range if runtime_scale_range is not None else (1.0, 1.0)
                    ),
                    joint_target_limits_rad=dict(target_limits or {}),
                )
            else:
                actions[name] = JointPositionActionCfg(
                    entity_name=_ROBOT_ENTITY,
                    actuator_names=tuple(joint_targets),
                    scale=scale,
                    use_default_offset=use_default_offset,
                    clip=clip_cfg,
                )
        elif ctype == "joint_effort":
            actuator_names = _string_list(
                params.get("actuator_names"),
                default=list(binding.get("actuators") or []),
            )
            joint_targets = _resolve_actuator_joint_targets(
                actuator_names,
                act_map=act_map,
                controlled_joints=controlled_joints,
            )
            if not joint_targets:
                raise SpecRejected("BINDING_INCOMPLETE", "joint_effort requires actuators", ctype)
            scale = parse_finite_float(
                params.get("scale"),
                default=1.0,
                field_name=f"actions.{name}.scale",
            )
            clip_cfg = _action_clip_cfg(params.get("clip"), joint_targets, name=name)
            actions[name] = JointEffortActionCfg(
                entity_name=_ROBOT_ENTITY,
                actuator_names=tuple(joint_targets),
                scale=scale,
                clip=clip_cfg,
            )
        else:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported action: {ctype}", ctype)

    if not actions:
        raise SpecRejected("UNKNOWN_COMPONENT", "actions must not be empty", "actions")

    # Rewards
    command_items = _component_items(task, "commands")
    rewards: dict[str, RewardTermCfg] = {}
    for item in _component_items(task, "rewards"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        weight = parse_finite_float(
            item.get("weight"),
            default=1.0,
            field_name=f"rewards.{name}.weight",
        )
        if ctype == "constant_reward":
            value = check_constant_reward_gpu_params(params)
            rewards[name] = RewardTermCfg(
                func=constant_reward,
                weight=weight,
                params={"value": value},
            )
        elif ctype == "track_lin_vel_xy":
            if velocity_command_name is None:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    "track_lin_vel_xy requires a uniform_velocity command",
                    ctype,
                )
            std = parse_positive_float(
                params.get("std"),
                default=0.5,
                field_name="track_lin_vel_xy.std",
            )
            is_root, asset_cfg = _resolve_body_binding(params, component_type=ctype)
            rewards[name] = RewardTermCfg(
                func=track_linear_velocity if is_root else body_track_linear_velocity,
                weight=weight,
                params={
                    "command_name": velocity_command_name,
                    "std": std,
                    "asset_cfg": asset_cfg,
                },
            )
        elif ctype == "track_ang_vel_z":
            if velocity_command_name is None:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    "track_ang_vel_z requires a uniform_velocity command",
                    ctype,
                )
            std = parse_positive_float(
                params.get("std"),
                default=0.5,
                field_name="track_ang_vel_z.std",
            )
            is_root, asset_cfg = _resolve_body_binding(params, component_type=ctype)
            rewards[name] = RewardTermCfg(
                func=track_angular_velocity if is_root else body_track_angular_velocity,
                weight=weight,
                params={
                    "command_name": velocity_command_name,
                    "std": std,
                    "asset_cfg": asset_cfg,
                },
            )
        elif ctype == "flat_orientation_l2":
            is_root, asset_cfg = _resolve_body_binding(params, component_type=ctype)
            rewards[name] = RewardTermCfg(
                func=flat_orientation_l2 if is_root else body_flat_orientation_l2,
                weight=weight,
                params={"asset_cfg": asset_cfg},
            )
        elif ctype == "action_rate_l2":
            rewards[name] = RewardTermCfg(func=action_rate_l2, weight=weight)
        elif ctype == "action_over_limit":
            limit_params = parse_action_over_limit(params, field_name=f"rewards.{name}")
            target_action = (
                limit_params.action_name if limit_params.action_name is not None else next(iter(actions))
            )
            if target_action not in actions:
                raise SpecRejected(
                    "NAME_MISSING",
                    f"action_over_limit action_name not found: {target_action}",
                    target_action,
                )
            if not isinstance(actions[target_action], JointPositionActionCfg):
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"action_over_limit requires a joint_position action (got {target_action!r})",
                    f"rewards.{name}.action_name",
                )
            if limit_params.use_hardware_limits:
                target_cfg = actions[target_action]
                if not (
                    isinstance(target_cfg, HardwareAlignedJointPositionActionCfg)
                    and target_cfg.joint_target_limits_rad
                ):
                    raise SpecRejected(
                        "UNSUPPORTED_BY_ENGINE",
                        f"action_over_limit use_hardware_limits requires action {target_action!r} "
                        "to declare joint_target_limits",
                        f"rewards.{name}.use_hardware_limits",
                    )
            rewards[name] = RewardTermCfg(
                func=action_over_limit_penalty,
                weight=weight,
                params={
                    "action_name": target_action,
                    "overshoot": limit_params.overshoot,
                    "use_hardware_limits": limit_params.use_hardware_limits,
                },
            )
        elif ctype == "joint_torques_l2":
            default_actuators = list(binding.get("actuators") or []) or sorted(catalog.actuators)
            actuator_names = _string_list(params.get("actuator_names"), default=default_actuators)
            if not actuator_names:
                raise SpecRejected(
                    "BINDING_INCOMPLETE",
                    "joint_torques_l2 requires actuator_names or role_binding.actuators",
                    ctype,
                )
            _validate_names_present(actuator_names, allowed=catalog.actuators, kind="actuator")
            rewards[name] = RewardTermCfg(
                func=joint_torques_l2,
                weight=weight,
                params={
                    "asset_cfg": SceneEntityCfg(
                        _ROBOT_ENTITY,
                        actuator_names=list(actuator_names),
                    ),
                },
            )
        elif ctype == "undesired_contacts":
            body_names = _string_list(
                params.get("body_names"),
                default=list(binding.get("contact_bodies") or []),
            )
            if not body_names:
                raise SpecRejected(
                    "BINDING_INCOMPLETE",
                    "undesired_contacts requires body_names or role_binding.contact_bodies",
                    ctype,
                )
            _validate_names_present(body_names, allowed=catalog.bodies, kind="body")
            sensor_name = _unique_sensor_name(used_sensor_names, f"undesired_contacts__{name}")
            sensors.append(
                ContactSensorCfg(
                    name=sensor_name,
                    primary=ContactMatch(
                        mode="body",
                        pattern=tuple(body_names),
                        entity=_ROBOT_ENTITY,
                    ),
                    secondary=None,
                    fields=("found", "force"),
                    reduce="maxforce",
                    num_slots=1,
                    history_length=decimation,
                )
            )
            force_threshold = parse_positive_float(
                params.get("force_threshold"),
                default=1.0,
                field_name="undesired_contacts.force_threshold",
            )
            rewards[name] = RewardTermCfg(
                func=undesired_contacts,
                weight=weight,
                params={
                    "sensor_name": sensor_name,
                    "force_threshold": force_threshold,
                },
            )
        elif ctype == "termination_penalty":
            rewards[name] = RewardTermCfg(func=is_terminated, weight=weight)
        elif ctype == "orientation_progress":
            rewards[name] = _recovery_reward_term(
                ctype,
                params,
                name=name,
                weight=weight,
                base_body=base_body,
                bodies=catalog.bodies,
            )
        elif ctype == "height_progress":
            rewards[name] = _recovery_reward_term(
                ctype,
                params,
                name=name,
                weight=weight,
                base_body=base_body,
                bodies=catalog.bodies,
            )
        elif ctype == "upward_velocity":
            rewards[name] = _recovery_reward_term(
                ctype,
                params,
                name=name,
                weight=weight,
                base_body=base_body,
                bodies=catalog.bodies,
            )
        elif ctype == "state_condition_penalty":
            rewards[name] = _recovery_reward_term(
                ctype,
                params,
                name=name,
                weight=weight,
                base_body=base_body,
                bodies=catalog.bodies,
            )
        elif ctype == "recovery_success_bonus":
            rewards[name] = _recovery_reward_term(
                ctype,
                params,
                name=name,
                weight=weight,
                base_body=base_body,
                bodies=catalog.bodies,
            )
        elif ctype in GAIT_REWARD_PARAMS:
            _check_gait_params(ctype, params, name=name, scene=scene, command_items=command_items)
            rewards[name] = _gait_reward_term(
                ctype,
                params,
                weight=weight,
                scene=scene,
                command_items=command_items,
                catalog=catalog,
                base_body=base_body,
            )
        elif ctype in POSE_REWARD_PARAMS:
            _check_gait_params(ctype, params, name=name, scene=scene, command_items=command_items)
            rewards[name] = _pose_reward_term(
                ctype, params, weight=weight, catalog=catalog, base_body=base_body
            )
        else:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported reward: {ctype}", ctype)

    if not rewards:
        # Keep training numerically alive even if caller omitted rewards.
        rewards["constant"] = RewardTermCfg(func=constant_reward, weight=1.0, params={"value": 1.0})

    # Terminations + contact sensors for illegal_contact
    terminations: dict[str, TerminationTermCfg] = {}
    max_episode_steps = resolve_max_episode_steps(task)
    for item in _component_items(task, "terminations"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        if ctype == "time_out":
            terminations[name] = TerminationTermCfg(func=time_out, time_out=True)
        elif ctype == "bad_orientation":
            limit_angle = parse_limit_angle(
                params.get("limit_angle"),
                default=1.0,
                field_name="bad_orientation.limit_angle",
            )
            is_root, asset_cfg = _resolve_body_binding(params, component_type=ctype)
            terminations[name] = TerminationTermCfg(
                func=bad_orientation if is_root else body_bad_orientation,
                params={
                    "limit_angle": limit_angle,
                    "asset_cfg": asset_cfg,
                },
            )
        elif ctype == "illegal_contact":
            body_names = _string_list(
                params.get("body_names"),
                default=list(binding.get("contact_bodies") or []),
            )
            if not body_names:
                raise SpecRejected(
                    "BINDING_INCOMPLETE",
                    "illegal_contact requires body_names or role_binding.contact_bodies",
                    ctype,
                )
            _validate_names_present(body_names, allowed=catalog.bodies, kind="body")
            import logging
            logging.getLogger(__name__).info("illegal_contact %s monitors terrain contacts only", name)
            sensor_name = _unique_sensor_name(used_sensor_names, f"illegal_contact__{name}")
            sensors.append(
                ContactSensorCfg(
                    name=sensor_name,
                    primary=ContactMatch(
                        mode="body",
                        pattern=tuple(body_names),
                        entity=_ROBOT_ENTITY,
                    ),
                    secondary=ContactMatch(mode="body", pattern="terrain"),
                    fields=("found", "force"),
                    reduce="maxforce",
                    num_slots=1,
                    history_length=4,
                )
            )
            terminations[name] = TerminationTermCfg(
                func=illegal_contact,
                params={"sensor_name": sensor_name, "force_threshold": 1.0},
            )
        elif ctype == "nan_state":
            _check_gait_params(ctype, params, name=name, scene=scene, command_items=command_items)
            has_feet = bool((scene.get("sensors") or {}).get("feet_contact"))
            terminations[name] = TerminationTermCfg(
                func=gait_terms.robot_state_is_nan,
                params={"sensor_names": (FEET_CONTACT_SENSOR,) if has_feet else ()},
            )
        else:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported termination: {ctype}", ctype)

    reset = scene.get("reset") or {}
    if isinstance(reset, dict) and reset.get("fall_height") is not None:
        fall_height = parse_finite_float(
            reset["fall_height"],
            default=-0.5,
            field_name="scene.reset.fall_height",
        )
        is_root, fall_asset_cfg = _resolve_body_binding({}, component_type="fall_height")
        if terrain_spec is not None:
            # Procedural terrain: height above the local ground, not absolute world Z.
            fall_term = TerminationTermCfg(
                func=terrain_relative_height_below_minimum,
                params={
                    "minimum_height": fall_height,
                    "asset_cfg": fall_asset_cfg,
                    "use_root": is_root,
                },
            )
        else:
            fall_term = TerminationTermCfg(
                func=root_height_below_minimum if is_root else body_height_below_minimum,
                params={
                    "minimum_height": fall_height,
                    "asset_cfg": fall_asset_cfg,
                },
            )
        terminations.setdefault("fall_height", fall_term)

    has_time_out = any(term.time_out for term in terminations.values())
    if isinstance(reset, dict) and reset.get("max_episode_steps") is not None and not has_time_out:
        terminations[_unique_key(terminations, "time_out")] = TerminationTermCfg(
            func=time_out,
            time_out=True,
        )

    if not terminations:
        terminations["time_out"] = TerminationTermCfg(func=time_out, time_out=True)

    # Events
    check_recovery_task_graph(
        _component_items(task, "events"),
        robot_xy_range_set=scene_rand.robot_xy_range is not None,
    )
    events: dict[str, EventTermCfg] = {}
    has_reset_root_state = False
    root_xy_pose_range: dict[str, tuple[float, float]] = (
        {"x": scene_rand.robot_xy_range, "y": scene_rand.robot_xy_range}
        if scene_rand.robot_xy_range is not None
        else {}
    )
    conflict = check_dr_conflicts(
        _component_items(task, "events"), _component_items(task, "randomization"), scene
    )
    if conflict is not None:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", conflict[1], conflict[0])
    for item in _component_items(task, "events"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        if ctype in DR_EVENT_PARAMS:
            events[name] = _dr_event_term(ctype, params, catalog, field_name=f"events.{name}")
        elif ctype == "reset_root_state":
            resolve_reset_root_body(
                params,
                base_body=base_body,
                root_body=root_body,
                bodies=catalog.bodies,
            )
            problem = check_pose_range(params.get("pose_range"))
            if problem is not None:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"events.{name}: {problem[1]}",
                    f"events.{name}.params.{problem[0]}",
                )
            pose_range = {
                axis: (float(low), float(high))
                for axis, (low, high) in (params.get("pose_range") or {}).items()
            }
            has_reset_root_state = True
            events[name] = EventTermCfg(
                func=reset_root_state_uniform,
                mode="reset",
                params={
                    "pose_range": {**root_xy_pose_range, **pose_range},
                    "velocity_range": {},
                    "asset_cfg": _robot_asset_cfg(),
                },
            )
        elif ctype == "reset_joints":
            joint_names = _string_list(params.get("joint_names"), default=controlled_joints)
            position_range = float_pair(
                params.get("position_range"),
                default=(-0.1, 0.1),
                field_name="position_range",
            )
            events[name] = EventTermCfg(
                func=reset_joints_by_offset,
                mode="reset",
                params={
                    "position_range": position_range,
                    "velocity_range": (0.0, 0.0),
                    "asset_cfg": _robot_asset_cfg(joint_names=joint_names),
                },
            )
        elif ctype == "reset_pose_mixture":
            mixture = parse_reset_pose_mixture(params, field_name=f"events.{name}")
            resolve_reset_root_body(
                params,
                base_body=base_body,
                root_body=root_body,
                bodies=catalog.bodies,
                component_type="reset_pose_mixture",
            )
            _require_free_joint_root(catalog, ctype, root_body)
            for mode in mixture.modes:
                for joint_name, _ in mode.joint_offsets:
                    if joint_name not in catalog.joints or joint_name in catalog.non_scalar_joints:
                        raise SpecRejected(
                            "NAME_MISSING",
                            f"reset_pose_mixture mode {mode.name!r} joint_position_offset joint is not a "
                            f"hinge/slide joint in the compiled model: {joint_name}",
                            f"events.{name}.params.modes",
                        )
            has_reset_root_state = True
            events[name] = EventTermCfg(
                func=reset_pose_mixture,
                mode="reset",
                params={
                    "modes": mixture.modes,
                    "asset_cfg": _robot_asset_cfg(),
                    "clamp_joint_positions": mixture.clamp_joint_positions,
                },
            )
        elif ctype == "push_root_velocity":
            push = parse_push_root_velocity(params, field_name=f"events.{name}")
            resolve_reset_root_body(
                params,
                base_body=base_body,
                root_body=root_body,
                bodies=catalog.bodies,
                component_type="push_root_velocity",
            )
            _require_free_joint_root(catalog, ctype, root_body)
            events[name] = EventTermCfg(
                func=push_root_velocity,
                mode="interval",
                interval_range_s=push.interval_range_s,
                params={"velocity_range": push.velocity_range, "asset_cfg": _robot_asset_cfg()},
            )
        elif ctype == "action_scale_randomize":
            asr = parse_action_scale_randomize(params, field_name=f"events.{name}")
            target_action = asr.action_name if asr.action_name is not None else next(iter(actions))
            if target_action not in actions:
                raise SpecRejected(
                    "NAME_MISSING",
                    f"action_scale_randomize action_name not found: {target_action}",
                    target_action,
                )
            events[name] = EventTermCfg(
                func=action_scale_randomize,
                mode="reset",
                params={
                    "action_name": target_action,
                    "scale_range": asr.scale_range,
                    "per_joint": asr.per_joint,
                },
            )
            if isinstance(actions[target_action], HardwareAlignedJointPositionActionCfg):
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE",
                    f"action_scale_randomize cannot target action {target_action!r}: "
                    "it declares runtime_scale_range (use one per-episode action scale source)",
                    f"events.{name}.params.action_name",
                )
        else:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported event: {ctype}", ctype)

    # Randomization (mapped to EventManager reset terms)
    for item in _component_items(task, "randomization"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        if ctype == "joint_friction_randomize":
            joint_names = _string_list(params.get("joint_names"), default=controlled_joints)
            if not joint_names:
                raise SpecRejected(
                    "BINDING_INCOMPLETE",
                    "joint_friction_randomize requires joint_names or controlled_joints",
                    ctype,
                )
            _validate_names_present(joint_names, allowed=catalog.joints, kind="joint")
            friction_scale = parse_scale_range(
                params.get("friction_scale"),
                default=(0.5, 1.5),
                field_name="friction_scale",
            )
            event_key = _unique_key(events, name, prefix="rand")
            events[event_key] = EventTermCfg(
                func=dr.joint_friction,
                mode="reset",
                params={
                    "ranges": friction_scale,
                    "operation": "scale",
                    "distribution": "uniform",
                    "asset_cfg": _robot_asset_cfg(joint_names=joint_names),
                },
            )
        elif ctype == "actuator_gain_randomize":
            default_actuators = list(binding.get("actuators") or []) or sorted(catalog.actuators)
            actuator_names = _string_list(params.get("actuator_names"), default=default_actuators)
            if not actuator_names:
                raise SpecRejected(
                    "BINDING_INCOMPLETE",
                    "actuator_gain_randomize requires actuator_names or role_binding.actuators",
                    ctype,
                )
            _validate_names_present(actuator_names, allowed=catalog.actuators, kind="actuator")
            gain_scale = parse_scale_range(
                params.get("gain_scale"),
                default=(0.8, 1.2),
                field_name="gain_scale",
            )
            event_key = _unique_key(events, name, prefix="rand")
            events[event_key] = EventTermCfg(
                func=actuator_gain_randomize,
                mode="reset",
                params={
                    "gain_scale": gain_scale,
                    "asset_cfg": SceneEntityCfg(
                        _ROBOT_ENTITY,
                        actuator_names=list(actuator_names),
                    ),
                },
            )
        elif ctype == "actuator_dynamics_randomize":
            dr_spec = parse_actuator_dynamics_randomize(
                params,
                model_names=actuator_model_names,
                field_name=f"randomization.{name}",
            )
            if dr_spec.half_gap_range is not None:
                for model in actuator_models or ():
                    if dr_spec.actuator_model_name not in (None, model.name):
                        continue
                    if model.backlash is not None and model.backlash.half_gap_by_joint:
                        raise SpecRejected(
                            "UNSUPPORTED_BY_ENGINE",
                            f"randomization.{name}.half_gap_range cannot be combined with "
                            f"half_gap_by_joint on actuator model {model.name!r} "
                            "(per-joint gaps are not sampled per episode)",
                            f"randomization.{name}.half_gap_range",
                        )
            if dr_spec.delay_steps_range is not None:
                for model in actuator_models or ():
                    if dr_spec.actuator_model_name not in (None, model.name):
                        continue
                    if (
                        model.delay_physics_steps is not None
                        or model.delay_physics_steps_range is not None
                    ):
                        raise SpecRejected(
                            "UNSUPPORTED_BY_ENGINE",
                            f"randomization.{name}.delay_steps_range (control steps) cannot be "
                            f"combined with physics-step delay on actuator model {model.name!r}",
                            f"randomization.{name}.delay_steps_range",
                        )
                if dr_spec.actuator_model_name is not None:
                    prev = extra_max_delay_by_model.get(dr_spec.actuator_model_name, 0)
                    extra_max_delay_by_model[dr_spec.actuator_model_name] = max(
                        prev, dr_spec.delay_steps_range[1]
                    )
                else:
                    global_extra_max_delay = max(global_extra_max_delay, dr_spec.delay_steps_range[1])
            if dr_spec.half_gap_range is not None:
                if dr_spec.actuator_model_name is not None:
                    prev_gap = extra_max_half_gap_by_model.get(dr_spec.actuator_model_name, 0.0)
                    extra_max_half_gap_by_model[dr_spec.actuator_model_name] = max(
                        prev_gap, dr_spec.half_gap_range[1]
                    )
                else:
                    global_extra_max_half_gap = max(
                        global_extra_max_half_gap, dr_spec.half_gap_range[1]
                    )
            event_key = _unique_key(events, name, prefix="rand")
            events[event_key] = EventTermCfg(
                func=actuator_dynamics_randomize,
                mode="reset",
                params={
                    "actuator_model_name": dr_spec.actuator_model_name,
                    "kp_scale_range": dr_spec.kp_scale_range,
                    "kd_scale_range": dr_spec.kd_scale_range,
                    "voltage_range": dr_spec.voltage_range,
                    "friction_scale_range": dr_spec.friction_scale_range,
                    "delay_steps_range": dr_spec.delay_steps_range,
                    "half_gap_range": dr_spec.half_gap_range,
                    "entity_name": _ROBOT_ENTITY,
                    "friction_shared": dr_spec.friction_shared,
                    "scale_viscous": dr_spec.scale_viscous,
                },
            )
        else:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported randomization: {ctype}", ctype)

    # Scene-level randomization (only active when corresponding range is non-null)
    if scene_rand.robot_xy_range is not None and not has_reset_root_state:
        has_reset_root_state = True
        events[_unique_key(events, "scene_robot_xy_randomize")] = EventTermCfg(
            func=reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": dict(root_xy_pose_range),
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg(_ROBOT_ENTITY),
            },
        )
    # Procedural terrain: robots must be placed on their per-patch env_origins (which carry the
    # terrain surface height). Only reset_root_state_uniform applies env_origins, so add a
    # zero-range one when the task declared none. Plane/unset terrain keeps legacy behavior.
    if terrain_spec is not None and not has_reset_root_state:
        events[_unique_key(events, "terrain_root_origin_reset")] = EventTermCfg(
            func=reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {},
                "velocity_range": {},
                "asset_cfg": SceneEntityCfg(_ROBOT_ENTITY),
            },
        )
    if scene_rand.friction_range is not None:
        events[_unique_key(events, "scene_friction_randomize")] = EventTermCfg(
            func=scene_friction_randomize,
            mode="reset",
            params={"friction_range": scene_rand.friction_range},
        )
    if scene_rand.gravity_z_range is not None:
        events[_unique_key(events, "scene_gravity_z_randomize")] = EventTermCfg(
            func=scene_gravity_z_randomize,
            mode="reset",
            params={"gravity_z_range": scene_rand.gravity_z_range},
        )
    if actuator_models is not None and any(
        model.friction_shape == "bam_m6" for model in actuator_models
    ):
        events[_unique_key(events, "actuator_bam_m6_friction_fields")] = EventTermCfg(
            func=actuator_bam_m6_friction_fields,
            mode="startup",
            params={},
        )

    # Curriculum
    curriculum: dict[str, CurriculumTermCfg] = {}
    steps_per_iteration = validate_algorithm_profile(spec.algorithm).num_steps_per_env
    conflict = check_curriculum_set(_component_items(task, "curriculum"))
    if conflict is not None:
        raise SpecRejected("UNSUPPORTED_BY_ENGINE", conflict[1], f"curriculum[{conflict[0]}]")
    for item in _component_items(task, "curriculum"):
        ctype = str(item["component_type"])
        _require_supported(ctype)
        params = item.get("params") or {}
        name = str(item.get("name") or ctype)
        if ctype == "reward_weight_curriculum":
            schedule = parse_reward_weight_curriculum(
                params,
                reward_names=set(rewards.keys()),
                steps_per_iteration=steps_per_iteration,
            )
            curriculum[name] = CurriculumTermCfg(
                func=reward_weight_curriculum,
                params={
                    "target_name": schedule.target_name,
                    "start_weight": schedule.start_weight,
                    "end_weight": schedule.end_weight,
                    "start_step": schedule.start_step,
                    "end_step": schedule.end_step,
                },
            )
        elif ctype == "event_param_curriculum":
            curriculum_spec = parse_event_param_curriculum(
                params,
                events=_component_items(task, "events") + _component_items(task, "randomization"),
                steps_per_iteration=steps_per_iteration,
                field_name=f"curriculum.{name}",
            )
            if curriculum_spec.target_event not in events:
                raise SpecRejected(
                    "NAME_MISSING",
                    f"event_param_curriculum target_event not translated: {curriculum_spec.target_event}",
                    f"curriculum.{name}.params.target_event",
                )
            curriculum[name] = CurriculumTermCfg(
                func=event_param_curriculum,
                params={
                    "target_event": curriculum_spec.target_event,
                    "parameter": curriculum_spec.parameter,
                    "interpolation": curriculum_spec.interpolation,
                    "stages": curriculum_spec.stages,
                    "mode_names": curriculum_spec.mode_names,
                    "boundary": curriculum_spec.boundary,
                },
            )
        elif ctype == "reward_weight_stage_curriculum" or ctype == "command_param_curriculum":
            problem = check_curriculum_component(
                ctype,
                params,
                commands=_component_items(task, "commands"),
                reward_names=set(rewards),
            )
            if problem is not None:
                raise SpecRejected(
                    "UNSUPPORTED_BY_ENGINE", f"{ctype}: {problem[1]}", f"curriculum.{name}.params.{problem[0]}"
                )
            curriculum[name] = CurriculumTermCfg(
                func=(
                    reward_weight_stage_curriculum
                    if ctype == "reward_weight_stage_curriculum"
                    else command_param_curriculum
                ),
                params={
                    **params,
                    "boundary": params.get("boundary") or "at",
                    "steps_per_iteration": steps_per_iteration,
                },
            )
        else:
            raise SpecRejected("UNSUPPORTED_BY_ENGINE", f"unsupported curriculum: {ctype}", ctype)

    episode_length_s = float(max_episode_steps) * timestep * float(decimation)

    entities: dict[str, EntityCfg] = {
        _ROBOT_ENTITY: _robot_entity_cfg(
            spec,
            actuator_models=actuator_models,
            decimation=decimation,
            extra_max_delay_by_model=extra_max_delay_by_model,
            global_extra_max_delay=global_extra_max_delay,
            extra_max_half_gap_by_model=extra_max_half_gap_by_model,
            global_extra_max_half_gap=global_extra_max_half_gap,
            soft_joint_pos_limit_factor=foundations.get("soft_joint_pos_limit_factor", 1.0),
            collisions=_collision_cfgs(foundations.get("collisions")),
        )
    }
    if "collisions" in foundations or (foundations.get("sensors") or {}).get("feet_contact"):
        # The MjSpec carries the effective (default-class resolved) contype/conaffinity.
        check_collision_geoms(
            foundations,
            {
                g.name: (int(g.contype), int(g.conaffinity))
                for g in entities[_ROBOT_ENTITY].spec_fn().geoms
                if g.name
            },
        )
    obstacles = scene.get("obstacles") or []
    if isinstance(obstacles, list):
        for idx, obstacle in enumerate(obstacles[:8]):
            if not isinstance(obstacle, dict):
                continue
            key = str(obstacle.get("name") or f"obstacle_{idx}")
            entities[key] = _box_obstacle_entity(obstacle)

    ground = scene.get("ground") or {}
    size_x = parse_positive_float(
        ground.get("size_x"),
        default=10.0,
        field_name="scene.ground.size_x",
    )
    size_y = parse_positive_float(
        ground.get("size_y"),
        default=10.0,
        field_name="scene.ground.size_y",
    )
    env_spacing = max(size_x, size_y) / 4.0
    env_spacing = max(env_spacing, 2.0)

    base_body = str(binding.get("base_body") or "base")

    solver = {k: v for k, v in (foundations.get("solver") or {}).items() if v is not None}
    sim_solver = {
        k: solver.pop(k) for k in ("nconmax", "njmax", "contact_sensor_maxmatch") if k in solver
    }

    return ManagerBasedRlEnvCfg(
        decimation=decimation,
        scene=SceneCfg(
            terrain=_build_terrain_entity_cfg(terrain_spec, env_spacing=env_spacing),
            entities=entities,
            sensors=tuple(sensors),
            num_envs=int(spec.num_envs),
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        rewards=rewards,
        terminations=terminations,
        commands=commands,
        events=events,
        curriculum=curriculum,
        seed=int(spec.seed),
        episode_length_s=episode_length_s,
        sim=SimulationCfg(
            **{"nconmax": 64, "njmax": 128, **sim_solver},
            mujoco=_WarpMujocoCfg(
                timestep=timestep,
                gravity=gravity,
                **solver,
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
