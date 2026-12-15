"""CPU physics sandbox on a selected model revision (PET-53)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"


@pytest.fixture
def project_id(client: TestClient) -> str:
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        project = Repository(session, Project).add(Project(name="physics-sandbox"))
        return project.id


def _post_model(client: TestClient, project_id: str, *, filename: str, data: bytes, name: str):  # type: ignore[no-untyped-def]
    return client.post(
        f"/api/v1/projects/{project_id}/models",
        data={"created_by": "gui", "name": name},
        files={"file": (filename, data, "application/octet-stream")},
    )


def _import_arm(client: TestClient, project_id: str) -> tuple[str, str]:
    imported = _post_model(
        client,
        project_id,
        filename="robot.xml",
        data=(FIXTURES / "arm" / "robot.xml").read_bytes(),
        name="arm",
    )
    assert imported.status_code == 201, imported.text
    body = imported.json()
    return body["model_id"], body["revision_id"]


def _sim(model_id: str, revision_id: str, action: str = "") -> str:
    suffix = f"/{action}" if action else ""
    return f"/api/v1/models/{model_id}/revisions/{revision_id}/sim{suffix}"


def _joint(state: dict[str, Any], name: str) -> dict[str, Any]:
    return next(item for item in state["joints"] if item["name"] == name)


def _ctrl(state: dict[str, Any], name: str) -> float:
    return float(next(item["ctrl"] for item in state["actuators"] if item["name"] == name))


def _assert_finite(value: Any, path: str = "state") -> None:
    if isinstance(value, float):
        assert math.isfinite(value), path
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")


def test_arm_reset_then_step_changes_finite_state(client: TestClient, project_id: str) -> None:
    model_id, revision_id = _import_arm(client, project_id)
    created = client.post(_sim(model_id, revision_id))
    assert created.status_code == 200, created.text
    assert created.json()["status"] == "paused"

    scene = client.get(f"/api/v1/models/{model_id}/revisions/{revision_id}/scene")
    assert scene.status_code == 200, scene.text
    assert scene.json()["bodies"]

    reset = client.post(_sim(model_id, revision_id, "reset"))
    assert reset.status_code == 200, reset.text
    reset_state = reset.json()
    assert reset_state["time"] == pytest.approx(0.0)
    _assert_finite(reset_state)

    stepped = client.post(_sim(model_id, revision_id, "step"))
    assert stepped.status_code == 200, stepped.text
    state = stepped.json()
    _assert_finite(state)
    assert state["time"] > reset_state["time"]
    elbow_moved = _joint(state, "elbow")["position"] != pytest.approx(
        _joint(reset_state, "elbow")["position"]
    )
    shoulder_moved = _joint(state, "shoulder")["position"] != pytest.approx(
        _joint(reset_state, "shoulder")["position"]
    )
    body_moved = any(
        body["pos"] != pytest.approx(
            next(item["pos"] for item in reset_state["bodies"] if item["name"] == body["name"])
        )
        for body in state["bodies"]
        if body["name"]
    )
    assert elbow_moved or shoulder_moved or body_moved
    assert state["sensors"]
    assert len(state["com"]) == 3
    assert any(body["name"] == "link2" for body in state["bodies"])
    assert state["diagnostics"] == []


def test_pause_then_read_does_not_advance_time(client: TestClient, project_id: str) -> None:
    model_id, revision_id = _import_arm(client, project_id)
    assert client.post(_sim(model_id, revision_id)).status_code == 200
    assert client.post(_sim(model_id, revision_id, "reset")).status_code == 200
    assert client.post(_sim(model_id, revision_id, "play"), json={"speed": 1}).status_code == 200

    stepped = client.post(_sim(model_id, revision_id, "step"))
    assert stepped.status_code == 200, stepped.text
    paused = client.post(_sim(model_id, revision_id, "pause"))
    assert paused.status_code == 200, paused.text
    assert paused.json()["status"] == "paused"
    assert paused.json()["time"] == pytest.approx(stepped.json()["time"])

    first = client.get(_sim(model_id, revision_id))
    second = client.get(_sim(model_id, revision_id))
    assert first.status_code == 200 and second.status_code == 200
    assert first.json()["time"] == pytest.approx(paused.json()["time"])
    assert second.json()["time"] == pytest.approx(paused.json()["time"])
    assert second.json()["status"] == "paused"


def test_out_of_range_actuator_and_force_do_not_advance(client: TestClient, project_id: str) -> None:
    model_id, revision_id = _import_arm(client, project_id)
    assert client.post(_sim(model_id, revision_id)).status_code == 200
    reset = client.post(_sim(model_id, revision_id, "reset"))
    assert reset.status_code == 200, reset.text
    before = reset.json()

    actuator = client.post(
        _sim(model_id, revision_id, "control"),
        json={"actuators": [{"name": "shoulder_motor", "ctrl": 5.0}]},
    )
    assert actuator.status_code == 422, actuator.text
    assert actuator.json()["error"]["code"] == "SIMULATION_CONTROL_REJECTED"
    after_actuator = client.get(_sim(model_id, revision_id)).json()
    assert after_actuator["time"] == pytest.approx(before["time"])
    assert _joint(after_actuator, "shoulder")["position"] == pytest.approx(_joint(before, "shoulder")["position"])
    assert _ctrl(after_actuator, "shoulder_motor") == pytest.approx(0.0)

    force = client.post(
        _sim(model_id, revision_id, "control"),
        json={"forces": [{"body": "link2", "force": [0.0, 0.0, 1001.0], "torque": [0.0, 0.0, 0.0]}]},
    )
    assert force.status_code == 422, force.text
    assert force.json()["error"]["code"] == "SIMULATION_CONTROL_REJECTED"

    torque = client.post(
        _sim(model_id, revision_id, "control"),
        json={"forces": [{"body": "link2", "force": [0.0, 0.0, 0.0], "torque": [0.0, 0.0, 501.0]}]},
    )
    assert torque.status_code == 422, torque.text
    assert torque.json()["error"]["code"] == "SIMULATION_CONTROL_REJECTED"

    after = client.get(_sim(model_id, revision_id)).json()
    assert after["time"] == pytest.approx(before["time"])
    assert _joint(after, "elbow")["position"] == pytest.approx(_joint(before, "elbow")["position"])

    # Rejected commands must not have been applied; ctrl stays at zero.
    assert _ctrl(after, "shoulder_motor") == pytest.approx(0.0)
    assert _ctrl(after, "elbow_motor") == pytest.approx(0.0)
    stepped = client.post(_sim(model_id, revision_id, "step"))
    assert stepped.status_code == 200, stepped.text
    assert stepped.json()["time"] > before["time"]
    assert _ctrl(stepped.json(), "shoulder_motor") == pytest.approx(0.0)


def test_non_finite_state_stops_session(client: TestClient, project_id: str) -> None:
    model_id, revision_id = _import_arm(client, project_id)
    created = client.post(_sim(model_id, revision_id))
    assert created.status_code == 200, created.text
    started = created.json()

    session = client.app.state.sim_sessions.get(model_id, revision_id)
    with session._lock:
        session._data.qpos[0] = float("nan")

    stepped = client.post(_sim(model_id, revision_id, "step"))
    assert stepped.status_code == 409, stepped.text
    assert stepped.json()["error"]["code"] == "SIMULATION_STOPPED"
    assert stepped.json()["error"]["details"]

    current = client.get(_sim(model_id, revision_id))
    assert current.status_code == 200, current.text
    assert current.json()["status"] == "stopped"
    assert current.json()["time"] == pytest.approx(started["time"])
    assert current.json()["diagnostics"]

    again = client.post(_sim(model_id, revision_id, "step"))
    assert again.status_code == 409
    reread = client.get(_sim(model_id, revision_id))
    assert reread.json()["time"] == pytest.approx(started["time"])
    assert reread.json()["status"] == "stopped"


def test_missing_session_is_not_found(client: TestClient, project_id: str) -> None:
    model_id, revision_id = _import_arm(client, project_id)
    missing = client.get(_sim(model_id, revision_id))
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "SIMULATION_NOT_FOUND"
