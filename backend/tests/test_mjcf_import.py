"""Integration tests for MJCF import, diagnostics and path/XXE safety."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import Project, RobotModel
from orbit_backend.mjcf.package import MAX_FILE_BYTES, MAX_TOTAL_BYTES

FIXTURES = Path(__file__).parent / "fixtures" / "mjcf"


@pytest.fixture
def project_id(client: TestClient) -> str:
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        project = Repository(session, Project).add(Project(name="mjcf-import"))
        return project.id


def _post_model(
    client: TestClient,
    project_id: str,
    *,
    filename: str,
    data: bytes,
    name: str | None = None,
    created_by: str = "gui",
):  # type: ignore[no-untyped-def]
    form: dict[str, object] = {"created_by": created_by}
    if name is not None:
        form["name"] = name
    return client.post(
        f"/api/v1/projects/{project_id}/models",
        data=form,
        files={"file": (filename, data, "application/octet-stream")},
    )


def _count_models(client: TestClient) -> int:
    factory = client.app.state.session_factory
    with session_scope(factory) as session:
        return len(Repository(session, RobotModel).find(limit=1000))


def test_import_three_topology_fixtures(client: TestClient, project_id: str) -> None:
    expectations = {
        "arm": {"hinge": 2, "free": 0},
        "quadruped": {"hinge": 5, "free": 1},
        "biped": {"hinge": 2, "free": 1},
    }
    for folder, counts in expectations.items():
        xml_path = FIXTURES / folder / "robot.xml"
        data = xml_path.read_bytes()
        response = _post_model(client, project_id, filename="robot.xml", data=data, name=folder)
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["validation_status"] == "valid"
        joint_types = [joint["type"] for joint in body["structure"]["joints"]]
        assert joint_types.count("hinge") >= counts["hinge"]
        assert joint_types.count("free") == counts["free"]
        assert body["structure"]["bodies"]
        assert body["structure"]["geoms"]
        assert body["structure"]["actuators"]
        assert body["structure"]["sensors"]

        root_meta = next(item for item in body["files"] if item["relative_path"].endswith("/original/robot.xml"))
        assert root_meta["sha256"] == hashlib.sha256(data).hexdigest()
        assert body["content_sha256"] == root_meta["sha256"]
        on_disk = client.app.state.artifact_store.root / root_meta["relative_path"]
        assert on_disk.read_bytes() == data
        assert hashlib.sha256(on_disk.read_bytes()).hexdigest() == root_meta["sha256"]

        get_response = client.get(f"/api/v1/models/{body['model_id']}/revisions/{body['revision_id']}")
        assert get_response.status_code == 200
        got = get_response.json()
        assert got["validation_status"] == "valid"
        assert [j["type"] for j in got["structure"]["joints"]].count("hinge") >= counts["hinge"]
        assert [j["type"] for j in got["structure"]["joints"]].count("free") == counts["free"]


def test_mesh_zip_import_and_collision_mesh_warning(client: TestClient, project_id: str) -> None:
    bundle_dir = FIXTURES / "mesh_bundle"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for path in bundle_dir.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(bundle_dir).as_posix())
    response = _post_model(client, project_id, filename="mesh_bundle.zip", data=buffer.getvalue())
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["validation_status"] == "valid"
    codes = {item["code"] for item in body["diagnostics"]}
    assert "collision_mesh" in codes
    assert any(item["relative_path"].endswith("/original/assets/link.stl") for item in body["files"])


def test_path_traversal_zip_is_rejected(client: TestClient, project_id: str, tmp_path: Path) -> None:
    before = _count_models(client)
    outside = tmp_path / "outside"
    outside.mkdir()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("robot.xml", b'<mujoco model="t"><worldbody/></mujoco>')
        archive.writestr("../escape.txt", b"nope")
    response = _post_model(client, project_id, filename="evil.zip", data=buffer.getvalue())
    assert response.status_code in (400, 403), response.text
    assert response.json()["error"]["code"] in {"INVALID_PATH", "PATH_CONTAINMENT_VIOLATION"}
    assert _count_models(client) == before
    assert list(outside.iterdir()) == []
    # Nothing written under the artifacts root for a new model prefix beyond existing imports.
    root = client.app.state.artifact_store.root
    leaked = list(root.rglob("escape.txt"))
    assert leaked == []


def test_xxe_xml_is_rejected(client: TestClient, project_id: str) -> None:
    before = _count_models(client)
    data = (FIXTURES / "xxe" / "evil.xml").read_bytes()
    response = _post_model(client, project_id, filename="evil.xml", data=data)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "XXE_REJECTED"
    assert _count_models(client) == before
    assert b"root:" not in data  # fixture does not embed expanded secrets


def test_compile_failure_archives_invalid_revision(client: TestClient, project_id: str) -> None:
    data = (FIXTURES / "compile_fail" / "robot.xml").read_bytes()
    response = _post_model(client, project_id, filename="robot.xml", data=data, name="compile-fail")
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["validation_status"] == "invalid"
    assert any(item["code"] == "compile_failed" for item in body["diagnostics"])
    assert any(item["relative_path"].endswith("/original/robot.xml") for item in body["files"])
    assert not any(item["relative_path"].endswith("/compiled.xml") for item in body["files"])


def test_warning_and_unsupported_diagnostics(client: TestClient, project_id: str) -> None:
    warning_xml = (FIXTURES / "warnings" / "robot.xml").read_bytes()
    response = _post_model(client, project_id, filename="robot.xml", data=warning_xml, name="warnings")
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["validation_status"] == "valid"
    codes = {item["code"]: item["level"] for item in body["diagnostics"]}
    assert codes.get("ball_joint") == "WARNING"
    assert codes.get("tendon_present") == "WARNING"

    unsupported = (FIXTURES / "unsupported" / "robot.xml").read_bytes()
    response = _post_model(client, project_id, filename="robot.xml", data=unsupported, name="unsupported")
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["validation_status"] == "invalid"
    assert any(
        item["code"] == "unsupported_mjlab_feature" and item["level"] == "ERROR"
        for item in body["diagnostics"]
    )


def test_oversized_upload_returns_413(client: TestClient, project_id: str) -> None:
    before = _count_models(client)
    data = b"x" * (MAX_FILE_BYTES + 1)
    response = _post_model(client, project_id, filename="huge.xml", data=data)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "ARTIFACT_TOO_LARGE"
    assert _count_models(client) == before


def test_oversized_zip_total_returns_413(client: TestClient, project_id: str) -> None:
    before = _count_models(client)
    buffer = io.BytesIO()
    # Many medium files: declared total exceeds 64 MiB while staying under per-file limit.
    chunk = b"a" * (1024 * 1024)  # 1 MiB
    file_count = (MAX_TOTAL_BYTES // len(chunk)) + 2
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("robot.xml", b'<mujoco model="t"><worldbody/></mujoco>')
        for index in range(file_count):
            archive.writestr(f"assets/blob_{index}.bin", chunk)
    response = _post_model(client, project_id, filename="huge.zip", data=buffer.getvalue())
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "ARTIFACT_TOO_LARGE"
    assert _count_models(client) == before


def test_missing_project_returns_404(client: TestClient) -> None:
    response = _post_model(
        client,
        "prj_01ARZ3NDEKTSV4RRFFQ69G5FAV",
        filename="robot.xml",
        data=(FIXTURES / "arm" / "robot.xml").read_bytes(),
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


def test_import_records_real_sensor_dimensions_and_types(client: TestClient, project_id: str) -> None:
    xml = b"""<mujoco model="multi_sensor">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <freejoint name="root"/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="base_col" type="box" size="0.1 0.1 0.05"/>
      <site name="imu_site" pos="0 0 0" size="0.01"/>
      <site name="foot_site" pos="0 0 -0.05" size="0.02"/>
    </body>
  </worldbody>
  <sensor>
    <framequat name="orientation" objtype="site" objname="imu_site"/>
    <gyro name="imu_ang_vel" site="imu_site"/>
    <accelerometer name="imu_lin_acc" site="imu_site"/>
    <touch name="foot_touch" site="foot_site"/>
  </sensor>
</mujoco>
"""
    response = _post_model(client, project_id, filename="robot.xml", data=xml, name="multi-sensor")
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["validation_status"] == "valid"

    expected = {
        "orientation": ("framequat", 4),
        "imu_ang_vel": ("gyro", 3),
        "imu_lin_acc": ("accelerometer", 3),
        "foot_touch": ("touch", 1),
    }
    sensors_by_name = {item["name"]: (item["type"], item["dim"]) for item in body["structure"]["sensors"]}
    assert sensors_by_name == expected

    got = client.get(f"/api/v1/models/{body['model_id']}/revisions/{body['revision_id']}")
    assert got.status_code == 200, got.text
    got_sensors = {item["name"]: (item["type"], item["dim"]) for item in got.json()["structure"]["sensors"]}
    assert got_sensors == expected

    import mujoco
    from orbit_backend.mjcf.structure import extract_structure

    spec = mujoco.MjSpec.from_string(xml.decode("utf-8"))
    uncompiled = extract_structure(spec)
    assert all(item["dim"] is None for item in uncompiled["sensors"])
    compiled = extract_structure(spec, model=spec.compile())
    assert {item["name"]: (item["type"], item["dim"]) for item in compiled["sensors"]} == expected
