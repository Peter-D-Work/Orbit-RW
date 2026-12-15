"""Simulation sandbox errors mapped to stable HTTP codes."""

from __future__ import annotations


class SimulationError(Exception):
    code: str = "SIMULATION_ERROR"
    http_status: int = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)


class SimulationNotFound(SimulationError):
    code = "SIMULATION_NOT_FOUND"
    http_status = 404


class SimulationControlRejected(SimulationError):
    """Actuator or external-force command outside the allowed bounds."""

    code = "SIMULATION_CONTROL_REJECTED"
    http_status = 422


class SimulationStopped(SimulationError):
    """Session halted after a non-finite state or physics failure."""

    code = "SIMULATION_STOPPED"
    http_status = 409

    def __init__(self, message: str, *, diagnostics: list[dict[str, str]] | None = None) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics or []
