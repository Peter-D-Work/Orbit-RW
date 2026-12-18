"""HTTP routes for the CPU physics sandbox."""

from __future__ import annotations

from typing import Any, Literal

import mujoco
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from orbit_backend.db.engine import session_scope
from orbit_backend.mjcf.service import ModelImportService
from orbit_backend.sim.session import MAX_SPEED, MIN_SPEED, SimulationSession
from orbit_backend.sim.store import SimulationSessionStore
from orbit_backend.storage.artifacts import ArtifactStore

router = APIRouter(tags=["simulation"])


class ActuatorControlIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1)
    ctrl: float


class ExternalForceIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    body: str = Field(min_length=1)
    force: list[float] = Field(min_length=3, max_length=3)
    torque: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0], min_length=3, max_length=3)


class ControlIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    actuators: list[ActuatorControlIn] | None = None
    forces: list[ExternalForceIn] | None = None
    speed: float | None = Field(default=None, ge=MIN_SPEED, le=MAX_SPEED)


class SpeedIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    speed: float | None = Field(default=None, ge=MIN_SPEED, le=MAX_SPEED)


class SimStepIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: int = Field(default=1, ge=1, le=64)


class JointStateOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    position: float
    velocity: float


class BodyStateOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    pos: list[float]
    quat: list[float]
    com: list[float]


class SensorStateOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    value: list[float]


class ContactStateOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    geom1: str
    geom2: str
    pos: list[float]
    force: list[float]


class ActuatorStateOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    ctrl: float
    ctrlrange: list[float]


class SimulationStateOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    model_id: str
    revision_id: str
    status: Literal["paused", "playing", "stopped"]
    time: float
    speed: float
    joints: list[JointStateOut]
    bodies: list[BodyStateOut]
    sensors: list[SensorStateOut]
    contacts: list[ContactStateOut]
    com: list[float]
    actuators: list[ActuatorStateOut]
    diagnostics: list[dict[str, Any]]


def _sessions(request: Request) -> SimulationSessionStore:
    return request.app.state.sim_sessions


def _compile(request: Request, model_id: str, revision_id: str) -> mujoco.MjModel:
    store: ArtifactStore = request.app.state.artifact_store
    with session_scope(request.app.state.session_factory) as session:
        service = ModelImportService(session, store)
        try:
            model = service.compile_for_simulation(model_id=model_id, revision_id=revision_id)
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=f"revision not found: {revision_id}") from exc
    return model


def _state(snapshot: dict[str, Any]) -> SimulationStateOut:
    return SimulationStateOut.model_validate(snapshot)


@router.post(
    "/api/v1/models/{model_id}/revisions/{revision_id}/sim",
    response_model=SimulationStateOut,
)
def create_simulation(model_id: str, revision_id: str, request: Request) -> SimulationStateOut:
    model = _compile(request, model_id, revision_id)
    session = SimulationSession(model_id=model_id, revision_id=revision_id, model=model)
    _sessions(request).put(session)
    return _state(session.snapshot())


@router.get(
    "/api/v1/models/{model_id}/revisions/{revision_id}/sim",
    response_model=SimulationStateOut,
)
def get_simulation(model_id: str, revision_id: str, request: Request) -> SimulationStateOut:
    return _state(_sessions(request).get(model_id, revision_id).snapshot())


@router.post(
    "/api/v1/models/{model_id}/revisions/{revision_id}/sim/reset",
    response_model=SimulationStateOut,
)
def reset_simulation(model_id: str, revision_id: str, request: Request) -> SimulationStateOut:
    return _state(_sessions(request).get(model_id, revision_id).reset())


@router.post(
    "/api/v1/models/{model_id}/revisions/{revision_id}/sim/play",
    response_model=SimulationStateOut,
)
def play_simulation(
    model_id: str,
    revision_id: str,
    request: Request,
    body: SpeedIn | None = None,
) -> SimulationStateOut:
    speed = body.speed if body is not None else None
    return _state(_sessions(request).get(model_id, revision_id).play(speed))


@router.post(
    "/api/v1/models/{model_id}/revisions/{revision_id}/sim/pause",
    response_model=SimulationStateOut,
)
def pause_simulation(model_id: str, revision_id: str, request: Request) -> SimulationStateOut:
    return _state(_sessions(request).get(model_id, revision_id).pause())


@router.post(
    "/api/v1/models/{model_id}/revisions/{revision_id}/sim/step",
    response_model=SimulationStateOut,
)
def step_simulation(
    model_id: str,
    revision_id: str,
    request: Request,
    body: SimStepIn | None = None,
) -> SimulationStateOut:
    steps = body.steps if body is not None else 1
    return _state(_sessions(request).get(model_id, revision_id).step(steps=steps))


@router.post(
    "/api/v1/models/{model_id}/revisions/{revision_id}/sim/control",
    response_model=SimulationStateOut,
)
def control_simulation(
    model_id: str,
    revision_id: str,
    body: ControlIn,
    request: Request,
) -> SimulationStateOut:
    actuators = [item.model_dump() for item in body.actuators] if body.actuators is not None else None
    forces = [item.model_dump() for item in body.forces] if body.forces is not None else None
    return _state(
        _sessions(request)
        .get(model_id, revision_id)
        .control(actuators=actuators, forces=forces, speed=body.speed)
    )
