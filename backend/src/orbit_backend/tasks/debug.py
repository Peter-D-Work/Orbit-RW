"""Single-environment CPU task debugger (PET-56).

Rolls out one MuJoCo env using TaskRevision scene + role_binding. Each step
exposes commands, observations (+dims), actions/actuator mapping, per-reward
terms, and termination reasons. Non-finite task fields stop the session and
name the offending component — this is not GPU smoke or training.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Literal

import mujoco
import numpy as np

from orbit_backend.domain import TaskComponentRef, TaskRevision
from orbit_backend.ids import new_id
from orbit_backend.tasks.binding import TaskRoleBinding, is_binding_empty
from orbit_backend.tasks.joint_pos import (
    JointPosParamError,
    parse_joint_pos_relative_to,
    resolve_joint_patterns,
    resolve_joint_pos_home,
    validate_relative_home,
)
from orbit_backend.tasks.observations import student_observation_fields
from orbit_backend.tasks.registry import get_component
from orbit_backend.tasks.scene import TaskScene

MAX_DEBUG_STEPS = 64
DEFAULT_MAX_EPISODE_STEPS = 1000
MAX_UNIFORM_VECTOR_DIM = 64
DebugStatus = Literal["running", "terminated", "stopped"]


class TaskDebugError(Exception):
    code = "TASK_DEBUG_ERROR"
    http_status = 400

    def __init__(self, message: str) -> None:
        Exception.__init__(self, message)


class TaskDebugNotFound(TaskDebugError):
    code = "TASK_DEBUG_NOT_FOUND"
    http_status = 404


class TaskDebugRejected(TaskDebugError):
    code = "TASK_DEBUG_REJECTED"
    http_status = 422


@dataclass
class TaskDebugStore:
    """Process-local debug sessions."""

    _lock: threading.Lock = field(default_factory=threading.Lock)
    _sessions: dict[str, TaskDebugSession] = field(default_factory=dict)

    def put(self, session: TaskDebugSession) -> TaskDebugSession:
        with self._lock:
            self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> TaskDebugSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise TaskDebugNotFound(f"no task debug session {session_id}")
        return session


@dataclass
class TaskDebugSession:
    model_id: str
    model_revision_id: str
    task_id: str
    task_revision_id: str
    task: TaskRevision
    scene: TaskScene
    binding: TaskRoleBinding
    model: mujoco.MjModel
    max_steps: int = MAX_DEBUG_STEPS
    session_id: str = field(default_factory=lambda: new_id("tdbg"))
    _data: mujoco.MjData | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _status: DebugStatus = field(default="running", init=False)
    _step: int = field(default=0, init=False)
    _last_action: list[float] = field(default_factory=list, init=False)
    _command_values: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0], init=False)
    _vector_commands: dict[str, list[float]] = field(default_factory=dict, init=False)
    _stop_reason: str | None = field(default=None, init=False)
    _non_finite_field: str | None = field(default=None, init=False)
    _last_snapshot: dict[str, Any] = field(default_factory=dict, init=False)
    _max_episode_steps: int = field(default=DEFAULT_MAX_EPISODE_STEPS, init=False)

    def __post_init__(self) -> None:
        if self.max_steps < 1 or self.max_steps > MAX_DEBUG_STEPS:
            raise TaskDebugRejected(f"max_steps must be in [1, {MAX_DEBUG_STEPS}]")
        if is_binding_empty(self.binding):
            raise TaskDebugRejected("role_binding is required before single-environment debug")
        self._max_episode_steps = self._resolve_max_episode_steps()
        self.model.opt.timestep = float(self.scene.physics.timestep)
        self.model.opt.gravity[:] = [
            float(self.scene.physics.gravity.x),
            float(self.scene.physics.gravity.y),
            float(self.scene.physics.gravity.z),
        ]
        self._data = mujoco.MjData(self.model)
        self.reset()

    @property
    def status(self) -> DebugStatus:
        return self._status

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_snapshot)

    def reset(self) -> dict[str, Any]:
        with self._lock:
            assert self._data is not None
            mujoco.mj_resetData(self.model, self._data)
            self._apply_scene_init(self._data)
            mujoco.mj_forward(self.model, self._data)
            self._status = "running"
            self._step = 0
            self._last_action = []
            self._command_values = self._sample_commands()
            self._vector_commands = self._sample_vector_commands()
            self._stop_reason = None
            self._non_finite_field = None
            self._last_snapshot = self._build_snapshot(actions=self._zero_actions(), stepped=False)
            return dict(self._last_snapshot)

    def step(self, *, steps: int = 1, actions: list[float] | None = None) -> dict[str, Any]:
        with self._lock:
            if self._status == "stopped":
                raise TaskDebugRejected("debug session stopped; reset to continue")
            if self._status == "terminated":
                raise TaskDebugRejected("episode terminated; reset to continue")
            if steps < 1 or steps > self.max_steps:
                raise TaskDebugRejected(f"steps must be in [1, {self.max_steps}]")

            assert self._data is not None
            latest: dict[str, Any] | None = None
            for _ in range(steps):
                if self._step >= self.max_steps:
                    self._status = "stopped"
                    self._stop_reason = f"reached max_steps={self.max_steps}"
                    latest = self._build_snapshot(actions=self._last_action or self._zero_actions(), stepped=False)
                    self._last_snapshot = latest
                    break

                action_vec = self._resolve_actions(actions)
                self._apply_actions(action_vec)
                try:
                    mujoco.mj_step(self.model, self._data)
                except Exception as exc:  # noqa: BLE001
                    self._status = "stopped"
                    self._stop_reason = f"physics_error: {exc}"
                    self._non_finite_field = "mj_step"
                    latest = self._build_snapshot(actions=action_vec, stepped=False)
                    self._last_snapshot = latest
                    break

                self._step += 1
                self._last_action = list(action_vec)
                latest = self._build_snapshot(actions=action_vec, stepped=True)
                self._last_snapshot = latest
                if self._status in {"stopped", "terminated"}:
                    break
                actions = None  # only first sub-step may use explicit actions

            return dict(latest or self._last_snapshot)

    def _apply_scene_init(self, data: mujoco.MjData) -> None:
        init = self.scene.robot_init
        if self.model.nq >= 7:
            data.qpos[0] = float(init.position.x)
            data.qpos[1] = float(init.position.y)
            data.qpos[2] = float(init.position.z)
            data.qpos[3] = float(init.orientation.w)
            data.qpos[4] = float(init.orientation.x)
            data.qpos[5] = float(init.orientation.y)
            data.qpos[6] = float(init.orientation.z)
        joint_names = self._all_movable_joints()
        try:
            home_values = resolve_joint_pos_home(
                joint_names,
                dict(init.joint_positions),
                round_home=False,
            )
        except JointPosParamError as exc:
            raise TaskDebugRejected(exc.message) from exc
        for joint_name, position in zip(joint_names, home_values, strict=True):
            joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
            if joint_id < 0:
                continue
            qpos_adr = int(self.model.jnt_qposadr[joint_id])
            if 0 <= qpos_adr < int(self.model.nq):
                data.qpos[qpos_adr] = float(position)

    def _sample_commands(self) -> list[float]:
        for component in self.task.commands:
            if component.component_type == "uniform_velocity":
                return [
                    _mid_range(component.params.get("lin_vel_x"), 0.0),
                    _mid_range(component.params.get("lin_vel_y"), 0.0),
                    _mid_range(component.params.get("ang_vel_z"), 0.0),
                ]
        return [0.0, 0.0, 0.0]

    def _sample_vector_commands(self) -> dict[str, list[float]]:
        result: dict[str, list[float]] = {}
        for component in self.task.commands:
            if component.component_type != "uniform_vector":
                continue
            params = component.params
            raw_dim = params.get("dimension")
            if isinstance(raw_dim, bool) or not isinstance(raw_dim, int) or not (1 <= raw_dim <= MAX_UNIFORM_VECTOR_DIM):
                raise TaskDebugRejected(
                    f"uniform_vector {component.name!r} dimension must be an int in [1, {MAX_UNIFORM_VECTOR_DIM}]"
                )
            raw_low = params.get("low")
            raw_high = params.get("high")
            low = [0.0] * raw_dim if raw_low is None else _parse_finite_vector(raw_low, dim=raw_dim, label=f"{component.name}.low")
            high = [0.0] * raw_dim if raw_high is None else _parse_finite_vector(raw_high, dim=raw_dim, label=f"{component.name}.high")
            values: list[float] = []
            for idx, (lo, hi) in enumerate(zip(low, high, strict=True)):
                if lo > hi:
                    raise TaskDebugRejected(
                        f"uniform_vector {component.name!r} low[{idx}] ({lo}) > high[{idx}] ({hi})"
                    )
                values.append((lo + hi) / 2.0)
            raw_rtr = params.get("resampling_time_range")
            if raw_rtr is not None:
                rtr = _parse_finite_vector(raw_rtr, dim=2, label=f"{component.name}.resampling_time_range")
                if rtr[0] <= 0.0 or rtr[0] > rtr[1]:
                    raise TaskDebugRejected(
                        f"uniform_vector {component.name!r} resampling_time_range must satisfy 0 < low <= high"
                    )
            result[component.name] = values
        return result

    def _zero_actions(self) -> list[float]:
        names = self._action_actuator_names()
        return [0.0 for _ in names] if names else [0.0]

    def _resolve_actions(self, actions: list[float] | None) -> list[float]:
        expected = self._action_actuator_names()
        dim = len(expected) if expected else 1
        if actions is None:
            if self._last_action and len(self._last_action) == dim:
                return list(self._last_action)
            return [0.0] * dim
        if len(actions) != dim:
            raise TaskDebugRejected(f"actions length {len(actions)} does not match action dim {dim}")
        values = [float(item) for item in actions]
        for index, value in enumerate(values):
            if not math.isfinite(value):
                raise TaskDebugRejected(f"action[{index}] is not finite")
        return values

    def _apply_actions(self, actions: list[float]) -> None:
        assert self._data is not None
        names = self._action_actuator_names()
        if not names:
            return
        for name, value in zip(names, actions, strict=True):
            actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if actuator_id < 0:
                raise TaskDebugRejected(f"unknown actuator {name!r}")
            low = float(self.model.actuator_ctrlrange[actuator_id][0])
            high = float(self.model.actuator_ctrlrange[actuator_id][1])
            clipped = min(max(value, low), high) if high > low else value
            self._data.ctrl[actuator_id] = clipped

    def _action_actuator_names(self) -> list[str]:
        for component in self.task.actions:
            names = self._resolve_name_list(
                component.params.get("actuator_names"),
                fallback=list(self.binding.actuators),
                kind="actuator",
            )
            if names:
                return names
        return list(self.binding.actuators)

    def _build_snapshot(self, *, actions: list[float], stepped: bool) -> dict[str, Any]:
        assert self._data is not None
        commands = self._eval_commands()
        observations, obs_values = self._eval_observations(actions)
        action_rows = self._eval_actions(actions)
        rewards = self._eval_rewards(actions)
        terminations = self._eval_terminations()

        non_finite = _first_non_finite(
            [("commands", commands), ("observations", observations), ("actions", action_rows), ("rewards", rewards)]
        )
        if non_finite is not None:
            self._status = "stopped"
            self._stop_reason = f"non_finite:{non_finite}"
            self._non_finite_field = non_finite

        triggered = [item for item in terminations if item.get("triggered")]
        if stepped and triggered and self._status == "running":
            self._status = "terminated"
            self._stop_reason = "; ".join(
                f"{item['name']}: {item.get('reason') or item['component_type']}" for item in triggered
            )

        obs_dim = sum(int(item["dim"]) for item in observations)
        return {
            "session_id": self.session_id,
            "task_id": self.task_id,
            "task_revision_id": self.task_revision_id,
            "model_id": self.model_id,
            "model_revision_id": self.model_revision_id,
            "status": self._status,
            "step": self._step,
            "sim_time": float(self._data.time),
            "max_steps": self.max_steps,
            "commands": commands,
            "observations": observations,
            "observation_dim": obs_dim,
            "observation_vector": obs_values,
            "actions": action_rows,
            "rewards": rewards,
            "terminations": terminations,
            "terminated": self._status == "terminated",
            "stop_reason": self._stop_reason,
            "non_finite_field": self._non_finite_field,
        }

    def _eval_commands(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for component in self.task.commands:
            if component.component_type == "uniform_velocity":
                values = list(self._command_values)
            elif component.component_type == "uniform_vector":
                values = list(self._vector_commands.get(component.name, []))
            else:
                values = []
            rows.append(_component_row(component, values=values, dim=len(values)))
        return rows

    def _eval_observations(self, actions: list[float]) -> tuple[list[dict[str, Any]], list[float]]:
        assert self._data is not None
        rows: list[dict[str, Any]] = []
        vector: list[float] = []
        for component in student_observation_fields(self.task):
            values = self._observation_values(component, actions)
            rows.append(_component_row(component, values=values, dim=len(values)))
            vector.extend(values)
        return rows, vector

    def _observation_values(self, component: TaskComponentRef, actions: list[float]) -> list[float]:
        assert self._data is not None
        ctype = component.component_type
        raw_scale = component.params.get("scale")
        scale = 1.0 if raw_scale is None else float(raw_scale)
        if ctype == "base_lin_vel":
            body = str(component.params.get("body_name") or self.binding.base_body or "")
            return [scale * v for v in self._body_vel_local(body)[:3]]
        if ctype == "base_ang_vel":
            body = str(component.params.get("body_name") or self.binding.base_body or "")
            return [scale * v for v in self._body_ang_vel(body)]
        if ctype == "projected_gravity":
            body = str(component.params.get("body_name") or self.binding.base_body or "")
            return self._projected_gravity(body)
        if ctype == "joint_pos":
            raw_names = component.params.get("joint_names")
            fallback = list(self.binding.controlled_joints)
            try:
                relative_to = parse_joint_pos_relative_to(
                    component.params, field_prefix=f"joint_pos.{component.name}"
                )
                if relative_to == "default":
                    names = self._resolve_relative_joint_names(
                        raw_names,
                        fallback=fallback,
                    )
                    home_pose = validate_relative_home(
                        self.scene.robot_init.joint_positions,
                        available_joint_names=self._all_movable_joints(),
                    )
                    home = resolve_joint_pos_home(names, home_pose)
                    return [
                        scale * (self._joint_pos(name) - offset)
                        for name, offset in zip(names, home, strict=True)
                    ]
            except JointPosParamError as exc:
                raise TaskDebugRejected(exc.message) from exc
            names = self._resolve_name_list(raw_names, fallback=fallback, kind="joint")
            return [scale * self._joint_pos(name) for name in names]
        if ctype == "joint_vel":
            names = self._resolve_name_list(
                component.params.get("joint_names"),
                fallback=list(self.binding.controlled_joints),
                kind="joint",
            )
            return [scale * self._joint_vel(name) for name in names]
        if ctype == "last_action":
            return list(actions)
        if ctype == "velocity_commands":
            return list(self._command_values)
        if ctype == "vector_commands":
            command_name = component.params.get("command_name")
            if not isinstance(command_name, str) or command_name not in self._vector_commands:
                raise TaskDebugRejected(
                    f"vector_commands {component.name!r} references unknown uniform_vector command {command_name!r}"
                )
            return [scale * v for v in self._vector_commands[command_name]]
        if ctype == "contact":
            names = self._resolve_name_list(
                component.params.get("body_names"),
                fallback=list(self.binding.contact_bodies),
                kind="body",
            )
            return [1.0 if self._body_in_contact(name) else 0.0 for name in names]
        if ctype == "sensor_reading":
            names = self._resolve_name_list(
                component.params.get("sensor_names"),
                fallback=list(self.binding.pose_sensors),
                kind="sensor",
            )
            values: list[float] = []
            for name in names:
                values.extend(self._sensor_values(name))
            return values
        # Unknown / plugin: emit empty vector with declared fixed dim when possible.
        builtin = get_component(ctype)
        if builtin is not None and builtin.dim_mode == "fixed" and builtin.dim_fixed:
            return [0.0] * int(builtin.dim_fixed)
        return []

    def _eval_actions(self, actions: list[float]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        names = self._action_actuator_names()
        for component in self.task.actions:
            mapped = self._resolve_name_list(
                component.params.get("actuator_names"),
                fallback=names,
                kind="actuator",
            )
            values = list(actions[: len(mapped)]) if mapped else list(actions)
            row = _component_row(component, values=values, dim=len(values))
            row["actuator_names"] = mapped
            rows.append(row)
        if not rows:
            rows.append(
                {
                    "name": "bound_actuators",
                    "component_type": "binding",
                    "values": list(actions),
                    "dim": len(actions),
                    "actuator_names": names,
                    "weight": None,
                }
            )
        return rows

    def _eval_rewards(self, actions: list[float]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for component in self.task.rewards:
            value = self._reward_value(component, actions)
            weight = float(component.weight) if component.weight is not None else 1.0
            rows.append(
                {
                    "name": component.name,
                    "component_type": component.component_type,
                    "value": value,
                    "weight": weight,
                    "weighted": value * weight if math.isfinite(value) and math.isfinite(weight) else value,
                    "dim": 1,
                    "values": [value],
                }
            )
        return rows

    def _reward_value(self, component: TaskComponentRef, actions: list[float]) -> float:
        ctype = component.component_type
        if ctype == "constant_reward":
            if bool(component.params.get("inject_non_finite")):
                return float("nan")
            return float(component.params.get("value", 0.0))
        if ctype == "action_rate_l2":
            if not self._last_action or len(self._last_action) != len(actions):
                return 0.0
            delta = np.asarray(actions, dtype=float) - np.asarray(self._last_action, dtype=float)
            return float(-np.sum(delta * delta))
        if ctype == "flat_orientation_l2":
            body = str(component.params.get("body_name") or self.binding.base_body or "")
            grav = self._projected_gravity(body)
            # Penalize xy components of projected gravity.
            return float(-(grav[0] ** 2 + grav[1] ** 2))
        if ctype == "track_lin_vel_xy":
            body = str(component.params.get("body_name") or self.binding.base_body or "")
            vel = self._body_vel_local(body)
            cmd = self._command_values
            err = (vel[0] - cmd[0]) ** 2 + (vel[1] - cmd[1]) ** 2
            std = float(component.params.get("std", 0.5)) or 0.5
            return float(math.exp(-err / (std * std)))
        if ctype == "track_ang_vel_z":
            body = str(component.params.get("body_name") or self.binding.base_body or "")
            ang = self._body_ang_vel(body)[2]
            err = (ang - self._command_values[2]) ** 2
            std = float(component.params.get("std", 0.5)) or 0.5
            return float(math.exp(-err / (std * std)))
        if ctype == "joint_torques_l2":
            names = self._resolve_name_list(
                component.params.get("actuator_names"),
                fallback=list(self.binding.actuators),
                kind="actuator",
            )
            total = 0.0
            for name in names:
                actuator_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
                if actuator_id >= 0:
                    total += float(self._data.actuator_force[actuator_id]) ** 2  # type: ignore[union-attr]
            return float(-total)
        if ctype == "undesired_contacts":
            names = self._resolve_name_list(
                component.params.get("body_names"),
                fallback=list(self.binding.contact_bodies),
                kind="body",
            )
            return float(-sum(1.0 for name in names if self._body_in_contact(name)))
        if ctype == "termination_penalty":
            return 0.0
        return 0.0

    def _resolve_max_episode_steps(self) -> int:
        scene_steps = self.scene.reset.max_episode_steps
        if scene_steps is not None and (isinstance(scene_steps, bool) or not isinstance(scene_steps, int) or scene_steps < 1):
            raise TaskDebugRejected(f"scene.reset.max_episode_steps must be a positive integer (got {scene_steps!r})")

        timeout_steps: int | None = None
        for component in self.task.terminations:
            if component.component_type != "time_out":
                continue
            raw_steps = component.params.get("max_episode_steps")
            if raw_steps is None:
                continue
            if isinstance(raw_steps, bool) or not isinstance(raw_steps, int) or raw_steps < 1:
                raise TaskDebugRejected(
                    f"time_out.params.max_episode_steps must be a positive integer (got {raw_steps!r})"
                )
            if timeout_steps is not None and timeout_steps != raw_steps:
                raise TaskDebugRejected(
                    f"conflicting time_out.params.max_episode_steps values: {timeout_steps} != {raw_steps}"
                )
            timeout_steps = raw_steps

        if scene_steps is not None and timeout_steps is not None and scene_steps != timeout_steps:
            raise TaskDebugRejected(
                f"conflicting max_episode_steps: scene.reset.max_episode_steps={scene_steps} "
                f"!= time_out.params.max_episode_steps={timeout_steps}"
            )
        if scene_steps is not None:
            return scene_steps
        if timeout_steps is not None:
            return timeout_steps
        return DEFAULT_MAX_EPISODE_STEPS

    def _eval_terminations(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        has_time_out = False
        for component in self.task.terminations:
            triggered = False
            reason = ""
            if component.component_type == "time_out":
                has_time_out = True
                limit = self._max_episode_steps
                triggered = self._step >= limit
                reason = f"step {self._step} >= max_episode_steps {limit}" if triggered else ""
            elif component.component_type == "bad_orientation":
                body = str(component.params.get("body_name") or self.binding.base_body or "")
                limit = float(component.params.get("limit_angle", 1.0))
                tilt = self._tilt_angle(body)
                triggered = tilt > limit
                reason = f"tilt {tilt:.4f} rad > limit {limit}" if triggered else ""
            elif component.component_type == "illegal_contact":
                names = self._resolve_name_list(
                    component.params.get("body_names"),
                    fallback=list(self.binding.contact_bodies),
                    kind="body",
                )
                hits = [name for name in names if self._body_in_contact(name)]
                triggered = bool(hits)
                reason = f"contact on {', '.join(hits)}" if hits else ""
            rows.append(
                {
                    "name": component.name,
                    "component_type": component.component_type,
                    "triggered": triggered,
                    "reason": reason,
                }
            )

        if not has_time_out and self.scene.reset.max_episode_steps is not None:
            limit = self._max_episode_steps
            triggered = self._step >= limit
            reason = f"step {self._step} >= max_episode_steps {limit}" if triggered else ""
            rows.append(
                {
                    "name": "time_out",
                    "component_type": "time_out",
                    "triggered": triggered,
                    "reason": reason,
                }
            )

        if self.scene.reset.fall_height is not None and not any(row["name"] == "fall_height" for row in rows):
            min_height = float(self.scene.reset.fall_height)
            body = str(self.binding.base_body or "")
            height = self._body_height(body)
            triggered = height < min_height
            reason = f"height {height:.4f} < fall_height {min_height}" if triggered else ""
            rows.append(
                {
                    "name": "fall_height",
                    "component_type": "fall_height",
                    "triggered": triggered,
                    "reason": reason,
                }
            )
        return rows

    def _resolve_name_list(self, raw: Any, *, fallback: list[str], kind: str) -> list[str]:
        if raw is None:
            return list(fallback)
        if isinstance(raw, list) and raw == ["*"]:
            if kind == "joint":
                return list(fallback) if fallback else self._all_hinge_joints()
            if kind == "actuator":
                return list(fallback) if fallback else self._all_actuators()
            if kind == "body":
                return list(fallback) if fallback else self._all_bodies()
            if kind == "sensor":
                return list(fallback) if fallback else self._all_sensors()
            return list(fallback)
        if isinstance(raw, list):
            return [str(item) for item in raw if str(item)]
        if isinstance(raw, str) and raw:
            return [raw]
        return list(fallback)

    def _resolve_relative_joint_names(self, raw: Any, *, fallback: list[str]) -> list[str]:
        if raw is None:
            patterns = list(fallback)
        elif isinstance(raw, list) and raw == ["*"]:
            patterns = list(fallback) if fallback else self._all_hinge_joints()
        elif isinstance(raw, list):
            patterns = [str(item) for item in raw if str(item)]
        elif isinstance(raw, str) and raw:
            patterns = [raw]
        else:
            patterns = list(fallback)
        try:
            return resolve_joint_patterns(
                patterns,
                self._all_movable_joints(),
                preserve_order=True,
            )
        except JointPosParamError as exc:
            raise TaskDebugRejected(exc.message) from exc

    def _all_movable_joints(self) -> list[str]:
        names: list[str] = []
        for index in range(self.model.njnt):
            if int(self.model.jnt_type[index]) == int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, index)
            if name:
                names.append(name)
        return names

    def _all_hinge_joints(self) -> list[str]:
        names: list[str] = []
        for index in range(self.model.njnt):
            if int(self.model.jnt_type[index]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                continue
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, index)
            if name:
                names.append(name)
        return names

    def _all_actuators(self) -> list[str]:
        return [
            name
            for index in range(self.model.nu)
            if (name := mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, index))
        ]

    def _all_bodies(self) -> list[str]:
        return [
            name
            for index in range(1, self.model.nbody)
            if (name := mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, index))
            and name != "world"
        ]

    def _all_sensors(self) -> list[str]:
        return [
            name
            for index in range(self.model.nsensor)
            if (name := mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, index))
        ]

    def _body_id(self, name: str) -> int:
        return int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))

    def _body_height(self, name: str) -> float:
        assert self._data is not None
        body_id = self._body_id(name)
        if body_id < 0:
            return 0.0
        return float(self._data.xpos[body_id][2])

    def _body_vel_local(self, name: str) -> list[float]:
        assert self._data is not None
        body_id = self._body_id(name)
        if body_id < 0:
            return [0.0, 0.0, 0.0]
        # cvel is 6D: rot(3) + lin(3) in body frame for MuJoCo subtree.
        cvel = self._data.cvel[body_id]
        return [float(cvel[3]), float(cvel[4]), float(cvel[5])]

    def _body_ang_vel(self, name: str) -> list[float]:
        assert self._data is not None
        body_id = self._body_id(name)
        if body_id < 0:
            return [0.0, 0.0, 0.0]
        cvel = self._data.cvel[body_id]
        return [float(cvel[0]), float(cvel[1]), float(cvel[2])]

    def _projected_gravity(self, name: str) -> list[float]:
        assert self._data is not None
        body_id = self._body_id(name)
        if body_id < 0:
            return [0.0, 0.0, -1.0]
        # xmat is 3x3 row-major; gravity in body frame ≈ R^T * g_world_unit
        mat = np.asarray(self._data.xmat[body_id], dtype=float).reshape(3, 3)
        g_world = np.array([0.0, 0.0, -1.0], dtype=float)
        local = mat.T @ g_world
        return [float(local[0]), float(local[1]), float(local[2])]

    def _tilt_angle(self, name: str) -> float:
        grav = self._projected_gravity(name)
        # angle between body up and world up approximated via projected gravity z
        z = max(-1.0, min(1.0, grav[2]))
        return float(math.acos(abs(z)))

    def _joint_pos(self, name: str) -> float:
        assert self._data is not None
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            return 0.0
        adr = int(self.model.jnt_qposadr[joint_id])
        return float(self._data.qpos[adr])

    def _joint_vel(self, name: str) -> float:
        assert self._data is not None
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            return 0.0
        adr = int(self.model.jnt_dofadr[joint_id])
        return float(self._data.qvel[adr])

    def _sensor_values(self, name: str) -> list[float]:
        assert self._data is not None
        sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        if sensor_id < 0:
            return [0.0]
        adr = int(self.model.sensor_adr[sensor_id])
        dim = int(self.model.sensor_dim[sensor_id])
        return [float(self._data.sensordata[adr + offset]) for offset in range(dim)]

    def _body_in_contact(self, name: str) -> bool:
        assert self._data is not None
        body_id = self._body_id(name)
        if body_id < 0:
            return False
        for contact in self._data.contact[: self._data.ncon]:
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            b1 = int(self.model.geom_bodyid[geom1]) if geom1 >= 0 else -1
            b2 = int(self.model.geom_bodyid[geom2]) if geom2 >= 0 else -1
            if body_id in {b1, b2}:
                return True
        return False


def _component_row(
    component: TaskComponentRef,
    *,
    values: list[float],
    dim: int,
) -> dict[str, Any]:
    return {
        "name": component.name,
        "component_type": component.component_type,
        "values": values,
        "dim": dim,
        "weight": component.weight,
    }


def _mid_range(raw: Any, default: float) -> float:
    if isinstance(raw, list) and len(raw) == 2:
        return float((float(raw[0]) + float(raw[1])) / 2.0)
    return float(default)


def _parse_finite_vector(raw: Any, *, dim: int, label: str) -> list[float]:
    if not isinstance(raw, list) or len(raw) != dim:
        raise TaskDebugRejected(f"{label} must be a list of length {dim}")
    values: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(float(item)):
            raise TaskDebugRejected(f"{label} must contain only finite numbers")
        values.append(float(item))
    return values


def _first_non_finite(sections: list[tuple[str, list[dict[str, Any]]]]) -> str | None:
    for section, rows in sections:
        for row in rows:
            target_name = str(row.get("name") or row.get("component_type") or "item")
            if "value" in row and not _is_finite_number(row.get("value")):
                return f"rewards.{target_name}"
            if "weighted" in row and not _is_finite_number(row.get("weighted")):
                return f"rewards.{target_name}"
            values = row.get("values")
            if isinstance(values, list):
                for index, item in enumerate(values):
                    if not _is_finite_number(item):
                        prefix = "rewards" if section == "rewards" else section
                        return f"{prefix}.{target_name}[{index}]"
    return None


def _is_finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
