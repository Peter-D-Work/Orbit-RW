"""Evaluation twist override + command trajectory recording (PET-200)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from orbit_backend.db.engine import session_scope
from orbit_backend.db.repository import Repository
from orbit_backend.domain import TaskComponentRef, TaskRevision
from orbit_backend.evaluation.errors import EvaluationConfigError
from orbit_backend.evaluation.protocol import validate_protocol_payload
from orbit_backend.evaluation.twist import (
    find_twist_command_name,
    normalize_twist_override,
    validate_twist_override,
)
from test_evaluation_api import _fake_eval_worker, _seed_checkpoint, _wait_status
from test_evaluation_protocol import _protocol_body

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="process control tests need Linux")


def _add_twist_command(client, task_revision_id: str, *, name: str = "twist") -> None:  # type: ignore[no-untyped-def]
    with session_scope(client.app.state.session_factory) as session:
        Repository(session, TaskRevision).update(
            task_revision_id,
            commands=[
                TaskComponentRef(
                    name=name,
                    component_type="uniform_velocity",
                    params={"lin_vel_x": [-1.0, 1.0]},
                ).model_dump(mode="json")
            ],
        )


def test_normalize_twist_override_presets_and_custom() -> None:
    assert normalize_twist_override(None) is None
    assert normalize_twist_override("straight") == {
        "preset": "straight",
        "vx": 0.2,
        "vy": 0.0,
        "wz": 0.0,
    }
    assert normalize_twist_override({"preset": "turn_in_place"}) == {
        "preset": "turn_in_place",
        "vx": 0.0,
        "vy": 0.0,
        "wz": 0.5,
    }
    custom = normalize_twist_override({"vx": 0.3, "vy": -0.1, "wz": 0.4})
    assert custom == {
        "preset": "custom",
        "vx": 0.3,
        "vy": -0.1,
        "wz": 0.4,
    }
    # Canonical persisted values validate idempotently.
    assert normalize_twist_override(custom) == custom
    assert normalize_twist_override(normalize_twist_override("straight")) == normalize_twist_override("straight")
    for bad in (
        {"preset": "nope"},
        {"vx": 0.2},
        {"vx": float("nan"), "vy": 0.0, "wz": 0.0},
        {"vx": 0.2, "vy": 0.0, "wz": 0.0, "extra": 1},
        {"preset": "straight", "vx": 0.9},
        {"preset": "custom", "vx": 0.2},
    ):
        with pytest.raises(ValueError):
            normalize_twist_override(bad)


def test_validate_twist_override_rejects_task_without_twist_command() -> None:
    task = {"commands": [{"name": "aux", "component_type": "uniform_vector", "params": {}}]}
    assert find_twist_command_name(task) is None
    assert validate_twist_override(None, task=task) is None
    with pytest.raises(ValueError, match="twist"):
        validate_twist_override({"preset": "straight"}, task=task)


def test_single_evaluation_twist_override_is_passed_and_recorded(
    client,
    tmp_path: Path,
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    _add_twist_command(client, ids["task_revision_id"])
    script = _fake_eval_worker(tmp_path)
    captured: list[dict] = []

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
            json={
                "num_episodes": 1,
                "seed": 3,
                "max_steps": 8,
                "prefer_gpu": False,
                "record_video": False,
                "twist_override": {"vx": 0.3, "vy": -0.1, "wz": 0.4},
            },
        )
        assert response.status_code == 201, response.text
        detail = _wait_status(
            lambda: client.get(f"/api/v1/evaluations/{response.json()['id']}").json(),
            want="completed",
        )
        rejected = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
            json={"prefer_gpu": False, "record_video": False, "twist_override": {"preset": "bad"}},
        )
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    expected = {"preset": "custom", "vx": 0.3, "vy": -0.1, "wz": 0.4}
    assert captured[0]["twist_override"] == expected
    assert detail["evaluation"]["summary_metrics"]["twist_override"] == expected
    assert rejected.status_code == 400
    assert rejected.json()["error"]["code"] == "EVALUATION_CONFIG"


def test_twist_override_rejected_for_task_without_twist(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    response = client.post(
        f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
        json={
            "num_episodes": 1,
            "prefer_gpu": False,
            "record_video": False,
            "twist_override": {"preset": "straight"},
        },
    )
    assert response.status_code == 400, response.text
    assert "twist" in response.json()["error"]["message"]


def test_protocol_twist_override_persists_changes_hash_and_reaches_spec_and_forensics(
    client,
    tmp_path: Path,
) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    _add_twist_command(client, ids["task_revision_id"])
    plain = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids),
    )
    assert plain.status_code == 201, plain.text
    created = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids, twist_override={"preset": "straight"}),
    )
    assert created.status_code == 201, created.text
    protocol = created.json()
    expected = {"preset": "straight", "vx": 0.2, "vy": 0.0, "wz": 0.0}
    assert protocol["twist_override"] == expected
    assert protocol["content_sha256"] != plain.json()["content_sha256"]
    loaded = client.get(f"/api/v1/evaluation-protocols/{protocol['id']}").json()
    assert loaded["twist_override"] == expected

    script = tmp_path / "fake_protocol_eval.py"
    script.write_text(
        """
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    out / "trajectory.npz",
    joint_pos=np.zeros((4, 2), dtype=np.float32),
    joint_vel=np.zeros((4, 2), dtype=np.float32),
    imu=np.zeros((4, 3), dtype=np.float32),
    contact=np.zeros((4, 2), dtype=np.float32),
    reward_terms=np.ones((4, 1), dtype=np.float32),
    body_pos=np.zeros((4, 1, 3), dtype=np.float32),
    body_quat=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (4, 1, 1)),
    body_names=np.asarray(["base"]),
    dt=np.asarray([0.02], dtype=np.float32),
)
spec = json.loads(Path(sys.argv[sys.argv.index("--spec") + 1]).read_text())
proto = spec["protocol"]
cells = [
    {"seed": seed, "scene_id": scene["scene_id"], "metrics": {"locomotion_return": 1.0, "recovery_success": 0.5}}
    for seed in proto["seeds"] for scene in proto["scenes"]
]
result = {
    "protocol_id": proto["id"], "target": spec["target"], "status": "completed",
    "cells": cells, "aggregates": {"locomotion_return": 1.0, "recovery_success": 0.5}, "pass": None,
}
(out / "summary.json").write_text(json.dumps({
    "steps": 8, "episodes": 1, "mean_reward": 1.0, "terminated_episodes": 0,
    "protocol_result": result, "cells": cells, "aggregates": result["aggregates"],
}), encoding="utf-8")
print(json.dumps({"ok": True}))
""",
        encoding="utf-8",
    )
    captured: list[dict] = []

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        captured.append(json.loads(spec_path.read_text(encoding="utf-8")))
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        started = client.post(
            f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
            json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
        )
        assert started.status_code == 201, started.text
        detail = _wait_status(
            lambda: client.get(f"/api/v1/evaluations/{started.json()['id']}").json(),
            want="completed",
        )
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    assert captured[0]["twist_override"] == expected
    assert detail["evaluation"]["summary_metrics"]["twist_override"] == expected
    forensics = client.get(detail["forensics_url"]).json()
    assert forensics["twist_override"] == expected

    rejected = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids, twist_override={"preset": "straight"}),
    )
    assert rejected.status_code == 201  # task has a twist command


def test_protocol_twist_override_rejected_without_command(client) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    task = TaskRevision(
        task_id="tsk_01AAAAAAAAAAAAAAAAAAAAAAAA",
        revision_number=1,
        control_dt=0.02,
        decimation=4,
        content_sha256="a" * 64,
        commands=[],
    )
    with pytest.raises(EvaluationConfigError, match="twist"):
        validate_protocol_payload(
            _protocol_body(ids, twist_override={"preset": "straight"}),
            task=task,
        )


def test_trajectory_json_exposes_commands_and_keeps_old_trajectories(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    script = tmp_path / "fake_eval_commands.py"
    script.write_text(
        """
import json, sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[sys.argv.index("--output-dir") + 1])
out.mkdir(parents=True, exist_ok=True)
n = 3
np.savez_compressed(
    out / "trajectory.npz",
    joint_pos=np.zeros((n, 2), dtype=np.float32),
    joint_vel=np.zeros((n, 2), dtype=np.float32),
    imu=np.zeros((n, 3), dtype=np.float32),
    contact=np.zeros((n, 2), dtype=np.float32),
    reward_terms=np.ones((n, 1), dtype=np.float32),
    body_pos=np.zeros((n, 1, 3), dtype=np.float32),
    body_quat=np.tile(np.array([1, 0, 0, 0], dtype=np.float32), (n, 1, 1)),
    body_names=np.asarray(["base"]),
    dt=np.asarray([0.02], dtype=np.float32),
    twist=np.tile(np.array([0.2, 0.0, 0.0], dtype=np.float32), (n, 1)),
    head_pose=np.tile(np.array([0.1, -0.1, 0.0, 0.0], dtype=np.float32), (n, 1)),
    body_pose=np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1)),
)
(out / "summary.json").write_text(json.dumps({
    "steps": n, "episodes": 1, "mean_reward": 1.0, "terminated_episodes": 0,
}), encoding="utf-8")
print(json.dumps({"ok": True}))
""",
        encoding="utf-8",
    )

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
            json={"num_episodes": 1, "max_steps": 3, "prefer_gpu": False, "record_video": False},
        )
        assert response.status_code == 201, response.text
        evl_id = response.json()["id"]
        _wait_status(lambda: client.get(f"/api/v1/evaluations/{evl_id}").json(), want="completed")
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    payload = client.get(f"/api/v1/evaluations/{evl_id}/trajectory").json()
    assert payload["frames"][0]["twist"] == pytest.approx([0.2, 0.0, 0.0])
    assert payload["frames"][0]["head_pose"] == pytest.approx([0.1, -0.1, 0.0, 0.0])
    assert payload["frames"][0]["body_pose"] == pytest.approx([0.0] * 6)

    (tmp_path / "old").mkdir(exist_ok=True)
    old_script = _fake_eval_worker(tmp_path / "old")

    def _old_argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        return [sys.executable, str(old_script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    service_mod.EvaluationService._build_engine_argv = _old_argv  # type: ignore[method-assign]
    try:
        old_response = client.post(
            f"/api/v1/checkpoints/{ids['checkpoint_id']}/evaluations",
            json={"num_episodes": 1, "max_steps": 3, "prefer_gpu": False, "record_video": False},
        )
        assert old_response.status_code == 201, old_response.text
        old_id = old_response.json()["id"]
        _wait_status(lambda: client.get(f"/api/v1/evaluations/{old_id}").json(), want="completed")
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    old_payload = client.get(f"/api/v1/evaluations/{old_id}/trajectory").json()
    assert "twist" not in old_payload["frames"][0]
    assert old_payload["frames"][0]["joint_pos"]


def test_custom_twist_override_protocol_start_and_resume(client, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    from test_evaluation_resume_and_inheritance import _write_cell_worker

    ids = _seed_checkpoint(client, client.app.state.settings.workspace)
    _add_twist_command(client, ids["task_revision_id"])
    created = client.post(
        f"/api/v1/projects/{ids['project_id']}/evaluation-protocols",
        json=_protocol_body(ids, twist_override={"vx": 0.3, "vy": -0.1, "wz": 0.4}),
    )
    assert created.status_code == 201, created.text
    protocol = created.json()
    expected = {"preset": "custom", "vx": 0.3, "vy": -0.1, "wz": 0.4}
    assert protocol["twist_override"] == expected

    counter = tmp_path / "computed.log"
    script = _write_cell_worker(tmp_path, counter, crash_once=True)
    captured: list[dict] = []

    from orbit_backend.evaluation import service as service_mod

    def _argv(self, *, module: str, spec_path: Path, output_dir: Path) -> list[str]:  # noqa: ANN001
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        captured.append(spec)
        return [sys.executable, str(script), "--spec", str(spec_path), "--output-dir", str(output_dir)]

    original = service_mod.EvaluationService._build_engine_argv
    service_mod.EvaluationService._build_engine_argv = _argv  # type: ignore[method-assign]
    try:
        first = client.post(
            f"/api/v1/evaluation-protocols/{protocol['id']}/evaluations",
            json={"checkpoint_id": ids["checkpoint_id"], "prefer_gpu": False},
        )
        assert first.status_code == 201, first.text
        first_id = first.json()["id"]
        _wait_status(lambda: client.get(f"/api/v1/evaluations/{first_id}").json(), want="failed")
        resumed = client.post(f"/api/v1/evaluations/{first_id}/resume", json={"prefer_gpu": False})
        assert resumed.status_code == 201, resumed.text
        detail = _wait_status(
            lambda: client.get(f"/api/v1/evaluations/{resumed.json()['id']}").json(),
            want="completed",
        )
    finally:
        service_mod.EvaluationService._build_engine_argv = original  # type: ignore[method-assign]

    assert len(captured) == 2
    assert captured[0]["twist_override"] == expected
    assert captured[1]["twist_override"] == expected
    assert detail["evaluation"]["summary_metrics"]["twist_override"] == expected
    forensics = client.get(detail["forensics_url"]).json()
    assert forensics["twist_override"] == expected
