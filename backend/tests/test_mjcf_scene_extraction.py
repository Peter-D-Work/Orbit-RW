"""Scene extraction parity with compiled MuJoCo models (PET-184)."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import mujoco
import numpy as np
import pytest

from orbit_backend.mjcf.scene import extract_scene

ORIENTATION_XML = """<mujoco model="orientations">
  <compiler angle="radian"/>
  <worldbody>
    <body name="euler_body" pos="0.1 0.2 0.3" euler="0 0 1.5707963267948966">
      <geom name="euler_geom" type="box" size="0.05 0.06 0.07" pos="0.01 0.02 0.03" euler="0 1.5707963267948966 0"/>
      <geom name="axisangle_geom" type="box" size="0.05 0.06 0.07" axisangle="0 0 1 1.5707963267948966"/>
      <body name="axisangle_body" axisangle="1 0 0 1.5707963267948966">
        <geom name="xyaxes_geom" type="box" size="0.05 0.06 0.07" xyaxes="0 1 0 -1 0 0"/>
      </body>
      <body name="xyaxes_body" xyaxes="0 1 0 -1 0 0">
        <geom name="zaxis_geom" type="capsule" size="0.02 0.1" zaxis="0 1 0"/>
        <geom name="fromto_geom" type="capsule" size="0.02" fromto="0.1 0 0 0.1 0.2 0.3"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def _euler_quat(euler: list[float], seq: str = "xyz") -> list[float]:
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.array(euler), seq)
    return [float(value) for value in quat]


def _rotation(quat: list[float]) -> np.ndarray:
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _assert_quat_close(actual: list[float], expected: list[float]) -> None:
    np.testing.assert_allclose(actual, expected, atol=1e-9)


def _write_binary_stl(path: Path, vertices: list[tuple[float, float, float]], faces: list[tuple[int, int, int]]) -> None:
    with path.open("wb") as handle:
        handle.write(b"\0" * 80)
        handle.write(struct.pack("<I", len(faces)))
        for face in faces:
            points = [np.array(vertices[index], dtype=float) for index in face]
            normal = np.cross(points[1] - points[0], points[2] - points[0])
            normal = normal / np.linalg.norm(normal)
            handle.write(struct.pack("<3f", *normal))
            for point in points:
                handle.write(struct.pack("<3f", *point))
            handle.write(struct.pack("<H", 0))


def test_orientation_forms_match_compiled_model(tmp_path: Path) -> None:
    xml_path = tmp_path / "robot.xml"
    xml_path.write_text(ORIENTATION_XML, encoding="utf-8")
    spec = mujoco.MjSpec.from_file(str(xml_path))
    compiled = spec.compile()
    scene = extract_scene(spec, model=compiled)
    # Compiling from the spec alone must produce the same scene.
    assert extract_scene(spec) == scene

    bodies = {body["name"]: body for body in scene["bodies"]}
    geoms = {geom["name"]: geom for geom in scene["geoms"]}

    quarter_turn = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    _assert_quat_close(bodies["euler_body"]["quat"], quarter_turn)
    _assert_quat_close(bodies["axisangle_body"]["quat"], [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])
    _assert_quat_close(bodies["xyaxes_body"]["quat"], quarter_turn)
    _assert_quat_close(geoms["euler_geom"]["quat"], [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])
    _assert_quat_close(geoms["axisangle_geom"]["quat"], quarter_turn)
    _assert_quat_close(geoms["xyaxes_geom"]["quat"], quarter_turn)
    # zaxis rotates the capsule's local +Z onto +Y.
    zaxis_rotation = _rotation(geoms["zaxis_geom"]["quat"])
    np.testing.assert_allclose(zaxis_rotation @ np.array([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0], atol=1e-9)
    # fromto places the capsule at the midpoint with half-length from the endpoints.
    assert geoms["fromto_geom"]["pos"] == pytest.approx([0.1, 0.1, 0.15])
    assert geoms["fromto_geom"]["size"][1] == pytest.approx(0.5 * math.sqrt(0.13))
    fromto_axis = _rotation(geoms["fromto_geom"]["quat"]) @ np.array([0.0, 0.0, 1.0])
    # A capsule is symmetric, so its local +Z may point along either segment direction.
    np.testing.assert_allclose(
        np.abs(fromto_axis), np.abs([0.0, 0.2 / math.sqrt(0.13), 0.3 / math.sqrt(0.13)]), atol=1e-9
    )

    for body in scene["bodies"]:
        body_id = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_BODY, body["name"])
        assert body_id >= 0
        np.testing.assert_allclose(body["pos"], compiled.body_pos[body_id], atol=1e-9)
        np.testing.assert_allclose(body["quat"], compiled.body_quat[body_id], atol=1e-9)
    for geom in scene["geoms"]:
        geom_id = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_GEOM, geom["name"])
        assert geom_id >= 0
        np.testing.assert_allclose(geom["pos"], compiled.geom_pos[geom_id], atol=1e-9)
        np.testing.assert_allclose(geom["quat"], compiled.geom_quat[geom_id], atol=1e-9)
        np.testing.assert_allclose(geom["size"], compiled.geom_size[geom_id], atol=1e-9)
        assert geom["scale"] == [1.0, 1.0, 1.0]


def test_mesh_centering_and_scale_are_exposed(tmp_path: Path) -> None:
    stl_path = tmp_path / "tet.stl"
    vertices = [
        (0.2, 0.1, 0.8),
        (0.6, 0.1, 0.8),
        (0.2, 0.4, 0.8),
        (0.2, 0.1, 1.4),
    ]
    faces = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
    _write_binary_stl(stl_path, vertices, faces)
    xml_path = tmp_path / "robot.xml"
    xml_path.write_text(
        """<mujoco model="mesh_orient">
  <compiler angle="radian"/>
  <asset>
    <mesh name="tet" file="tet.stl" scale="2 3 4"/>
    <mesh name="tet_small" file="tet.stl" scale="0.5 1.5 0.25"/>
  </asset>
  <worldbody>
    <body name="base" pos="0.3 -0.2 0.5" euler="0.1 0.2 0.3">
      <geom name="mesh_a" type="mesh" mesh="tet" pos="0.1 0.2 0.3" euler="0.3 0.4 0.5" contype="0" conaffinity="0"/>
      <geom name="mesh_b" type="mesh" mesh="tet_small" pos="-0.1 0.05 0.2" axisangle="1 0 0 0.7" contype="0" conaffinity="0"/>
      <geom name="prim" type="capsule" size="0.02" fromto="0 0 0 0.1 0 0" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    spec = mujoco.MjSpec.from_file(str(xml_path))
    compiled = spec.compile()
    scene = extract_scene(spec, model=compiled)
    geoms = {geom["name"]: geom for geom in scene["geoms"]}

    mesh_a = geoms["mesh_a"]
    mesh_b = geoms["mesh_b"]
    assert mesh_a["mesh"] == "tet.stl"
    assert mesh_a["pos"] == pytest.approx([0.1, 0.2, 0.3], abs=1e-9)
    _assert_quat_close(mesh_a["quat"], _euler_quat([0.3, 0.4, 0.5]))
    assert mesh_a["scale"] == pytest.approx([2.0, 3.0, 4.0])

    assert mesh_b["mesh"] == "tet.stl"
    assert mesh_b["pos"] == pytest.approx([-0.1, 0.05, 0.2], abs=1e-9)
    _assert_quat_close(mesh_b["quat"], [math.cos(0.35), math.sin(0.35), 0.0, 0.0])
    assert mesh_b["scale"] == pytest.approx([0.5, 1.5, 0.25])

    assert geoms["prim"]["scale"] == [1.0, 1.0, 1.0]
    assert geoms["prim"]["size"][1] == pytest.approx(0.05)
    assert geoms["prim"]["pos"] == pytest.approx([0.05, 0.0, 0.0])

    # Rendering raw STL vertices with scale + declared pose must match the
    # compiled model's recentred vertices placed at its compiled geom pose.
    raw = np.array(vertices)
    for name, mesh_name in (("mesh_a", "tet"), ("mesh_b", "tet_small")):
        geom = geoms[name]
        geom_id = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_GEOM, name)
        mesh_id = mujoco.mj_name2id(compiled, mujoco.mjtObj.mjOBJ_MESH, mesh_name)
        assert geom_id >= 0 and mesh_id >= 0
        rendered = (raw * np.array(geom["scale"])) @ _rotation(geom["quat"]).T + np.array(geom["pos"])
        vert_adr = int(compiled.mesh_vertadr[mesh_id])
        vert_num = int(compiled.mesh_vertnum[mesh_id])
        compiled_verts = np.array(compiled.mesh_vert[vert_adr : vert_adr + vert_num])
        expected = compiled_verts @ _rotation([float(v) for v in compiled.geom_quat[geom_id]]).T + np.array(
            compiled.geom_pos[geom_id]
        )
        for point in rendered:
            distances = np.linalg.norm(expected - point, axis=1)
            assert distances.min() < 1e-5, f"{name} vertex {point} does not match compiled mesh"
