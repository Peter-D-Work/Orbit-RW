"""One CPU MuJoCo session bound to a model revision."""

from __future__ import annotations

import math
import threading
from typing import Any, Literal

import mujoco
import numpy as np

from orbit_backend.ids import new_id
from orbit_backend.sim.errors import SimulationControlRejected, SimulationStopped

MAX_EXTERNAL_FORCE = 1000.0
MAX_EXTERNAL_TORQUE = 500.0
MIN_SPEED = 0.25
MAX_SPEED = 16.0

Status = Literal["paused", "playing", "stopped"]


def _public_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        return 0.0
    return number


def _magnitude(values: list[float]) -> float:
    return math.sqrt(sum(item * item for item in values))


class SimulationSession:
    """Play, pause, reset, and step a compiled model without a training task."""

    def __init__(self, *, model_id: str, revision_id: str, model: mujoco.MjModel) -> None:
        self.session_id = new_id("sim")
        self.model_id = model_id
        self.revision_id = revision_id
        self._model = model
        self._data = mujoco.MjData(model)
        self._lock = threading.Lock()
        self._status: Status = "paused"
        self._speed = 1.0
        self._diagnostics: list[dict[str, str]] = []
        mujoco.mj_resetData(model, self._data)
        mujoco.mj_forward(model, self._data)

    @property
    def status(self) -> Status:
        return self._status

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot()

    def reset(self) -> dict[str, Any]:
        with self._lock:
            mujoco.mj_resetData(self._model, self._data)
            mujoco.mj_forward(self._model, self._data)
            self._status = "paused"
            self._diagnostics = []
            if not self._state_is_finite():
                self._stop(
                    "NON_FINITE_STATE",
                    "Simulation stopped because the reset state was non-finite",
                    "reset",
                )
                raise SimulationStopped(
                    "simulation stopped: non-finite state",
                    diagnostics=list(self._diagnostics),
                )
            return self._snapshot()

    def play(self, speed: float | None = None) -> dict[str, Any]:
        with self._lock:
            self._require_running()
            if speed is not None:
                self._speed = _checked_speed(speed)
            self._status = "playing"
            return self._snapshot()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if self._status == "playing":
                self._status = "paused"
            return self._snapshot()

    def step(self, steps: int = 1) -> dict[str, Any]:
        with self._lock:
            self._require_running()
            if steps < 1 or steps > 64:
                raise SimulationControlRejected(f"steps {steps} is outside [1, 64]")
            if not self._state_is_finite():
                self._stop(
                    "NON_FINITE_STATE",
                    "Simulation stopped because a joint, sensor, or body value was non-finite",
                    "state",
                )
                raise SimulationStopped(
                    "simulation stopped: non-finite state",
                    diagnostics=list(self._diagnostics),
                )
            try:
                for _ in range(steps):
                    mujoco.mj_step(self._model, self._data)
            except Exception as exc:
                self._stop("PHYSICS_ERROR", f"Physics step failed: {exc}", "mj_step")
                raise SimulationStopped(
                    f"simulation stopped: {exc}",
                    diagnostics=list(self._diagnostics),
                ) from exc
            if not self._state_is_finite():
                self._stop(
                    "NON_FINITE_STATE",
                    "Simulation stopped because a joint, sensor, or body value was non-finite",
                    "state",
                )
                raise SimulationStopped(
                    "simulation stopped: non-finite state",
                    diagnostics=list(self._diagnostics),
                )
            return self._snapshot()

    def control(
        self,
        *,
        actuators: list[dict[str, Any]] | None = None,
        forces: list[dict[str, Any]] | None = None,
        speed: float | None = None,
    ) -> dict[str, Any]:
        """Apply bounded actuator targets and external wrenches without stepping."""
        with self._lock:
            self._require_running()
            planned_ctrl: dict[int, float] = {}
            for command in actuators or []:
                actuator_id = self._actuator_id(str(command["name"]))
                low, high = self._actuator_bounds(actuator_id)
                value = float(command["ctrl"])
                if not math.isfinite(value) or value < low - 1e-9 or value > high + 1e-9:
                    raise SimulationControlRejected(
                        f"actuator {command['name']!r} ctrl {value} is outside [{low}, {high}]"
                    )
                planned_ctrl[actuator_id] = value

            planned_forces: list[tuple[int, list[float], list[float]]] = []
            if forces is not None:
                for command in forces:
                    body_id = self._body_id(str(command["body"]))
                    force = [float(item) for item in command["force"]]
                    torque = [float(item) for item in command.get("torque", (0.0, 0.0, 0.0))]
                    _reject_wrench(force, torque)
                    planned_forces.append((body_id, force, torque))

            checked_speed = _checked_speed(speed) if speed is not None else None
            for actuator_id, value in planned_ctrl.items():
                self._data.ctrl[actuator_id] = value
            if forces is not None:
                self._data.xfrc_applied[:, :] = 0.0
                for body_id, force, torque in planned_forces:
                    self._data.xfrc_applied[body_id, 0:3] = force
                    self._data.xfrc_applied[body_id, 3:6] = torque
            if checked_speed is not None:
                self._speed = checked_speed
            return self._snapshot()

    def _require_running(self) -> None:
        if self._status == "stopped":
            raise SimulationStopped(
                "simulation stopped; reset to continue",
                diagnostics=list(self._diagnostics),
            )

    def _stop(self, code: str, message: str, target: str) -> None:
        self._status = "stopped"
        self._diagnostics.append(
            {"level": "ERROR", "code": code, "message": message, "target": target}
        )

    def _state_is_finite(self) -> bool:
        data = self._data
        for values in (data.qpos, data.qvel, data.ctrl, data.sensordata, data.xpos, data.xquat, data.subtree_com):
            if values.size and not bool(np.isfinite(values).all()):
                return False
        return True

    def _actuator_id(self, name: str) -> int:
        actuator_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator_id < 0:
            raise SimulationControlRejected(f"unknown actuator {name!r}")
        return int(actuator_id)

    def _body_id(self, name: str) -> int:
        body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise SimulationControlRejected(f"unknown body {name!r}")
        return int(body_id)

    def _actuator_bounds(self, actuator_id: int) -> tuple[float, float]:
        low = float(self._model.actuator_ctrlrange[actuator_id][0])
        high = float(self._model.actuator_ctrlrange[actuator_id][1])
        limited = bool(self._model.actuator_ctrllimited[actuator_id])
        if limited or high > low:
            return low, high
        return -1.0, 1.0

    def _named(self, obj_type: mujoco.mjtObj, index: int) -> str:
        return mujoco.mj_id2name(self._model, obj_type, index) or ""

    def _snapshot(self) -> dict[str, Any]:
        model = self._model
        data = self._data
        joints: list[dict[str, Any]] = []
        for index in range(model.njnt):
            qpos_adr = int(model.jnt_qposadr[index])
            dof_adr = int(model.jnt_dofadr[index])
            velocity = _public_float(data.qvel[dof_adr]) if 0 <= dof_adr < int(model.nv) else 0.0
            joints.append(
                {
                    "name": self._named(mujoco.mjtObj.mjOBJ_JOINT, index),
                    "position": _public_float(data.qpos[qpos_adr]) if 0 <= qpos_adr < int(model.nq) else 0.0,
                    "velocity": velocity,
                }
            )

        bodies: list[dict[str, Any]] = []
        for index in range(model.nbody):
            bodies.append(
                {
                    "name": self._named(mujoco.mjtObj.mjOBJ_BODY, index),
                    "pos": [_public_float(data.xpos[index][axis]) for axis in range(3)],
                    "quat": [_public_float(data.xquat[index][axis]) for axis in range(4)],
                    "com": [_public_float(data.xipos[index][axis]) for axis in range(3)],
                }
            )

        sensors: list[dict[str, Any]] = []
        for index in range(model.nsensor):
            address = int(model.sensor_adr[index])
            width = int(model.sensor_dim[index])
            sensors.append(
                {
                    "name": self._named(mujoco.mjtObj.mjOBJ_SENSOR, index),
                    "value": [_public_float(data.sensordata[address + offset]) for offset in range(width)],
                }
            )

        contacts: list[dict[str, Any]] = []
        wrench = np.zeros(6, dtype=float)
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            mujoco.mj_contactForce(model, data, index, wrench)
            contacts.append(
                {
                    "geom1": self._named(mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)),
                    "geom2": self._named(mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)),
                    "pos": [_public_float(contact.pos[axis]) for axis in range(3)],
                    "force": [_public_float(wrench[axis]) for axis in range(3)],
                }
            )

        actuators: list[dict[str, Any]] = []
        for index in range(model.nu):
            low, high = self._actuator_bounds(index)
            actuators.append(
                {
                    "name": self._named(mujoco.mjtObj.mjOBJ_ACTUATOR, index),
                    "ctrl": _public_float(data.ctrl[index]),
                    "ctrlrange": [low, high],
                }
            )

        return {
            "session_id": self.session_id,
            "model_id": self.model_id,
            "revision_id": self.revision_id,
            "status": self._status,
            "time": _public_float(data.time),
            "speed": self._speed,
            "joints": joints,
            "bodies": bodies,
            "sensors": sensors,
            "contacts": contacts,
            "com": [_public_float(data.subtree_com[0][axis]) for axis in range(3)],
            "actuators": actuators,
            "diagnostics": list(self._diagnostics),
        }


def _checked_speed(speed: float) -> float:
    value = float(speed)
    if not math.isfinite(value) or value < MIN_SPEED or value > MAX_SPEED:
        raise SimulationControlRejected(f"speed {speed} is outside [{MIN_SPEED}, {MAX_SPEED}]")
    return value


def _reject_wrench(force: list[float], torque: list[float]) -> None:
    if len(force) != 3 or len(torque) != 3:
        raise SimulationControlRejected("external force and torque must have 3 components")
    if any(not math.isfinite(item) for item in (*force, *torque)):
        raise SimulationControlRejected("external wrench must be finite")
    force_magnitude = _magnitude(force)
    torque_magnitude = _magnitude(torque)
    if force_magnitude > MAX_EXTERNAL_FORCE:
        raise SimulationControlRejected(
            f"external force magnitude {force_magnitude} exceeds {MAX_EXTERNAL_FORCE}"
        )
    if torque_magnitude > MAX_EXTERNAL_TORQUE:
        raise SimulationControlRejected(
            f"external torque magnitude {torque_magnitude} exceeds {MAX_EXTERNAL_TORQUE}"
        )
